//! The simulation engine: agents, messages, and the tick loop.
//!
//! On a tick, every unfinished agent with mail decides from its inbox, all of them concurrently
//! since no decision can see another's in the same tick: one wait or finish, or one or more sends
//! to different neighbors. Decisions are then validated and committed in agent order, so a run is
//! deterministic whatever order the decisions arrive in, and messages sent during a tick are
//! delivered on the next one. An agent's history holds what it received and what it sent.
//!
//! Only the goal agent may finish, and only once it has heard from every unfinished neighbor. A
//! rejected decision comes back to the agent as a system notice, so it can correct itself next
//! tick instead of going quiet.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Message {
    pub sender: String,
    pub receiver: String,
    pub content: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Action {
    Send { target: String, content: String },
    Wait,
    Finish { content: String },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EventKind {
    Receive,
    Send,
    Wait,
    Finish,
    Error,
}

/// Something that happened in a tick, in the order it happened.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Event {
    pub tick: u32,
    pub agent: String,
    pub kind: EventKind,
    /// The other side of a message (or "user"/"system"); for an error, its kind.
    pub peer: Option<String>,
    pub content: String,
}

#[derive(Clone, Debug)]
pub struct Agent {
    pub id: String,
    pub title: String,
    pub role: String,
    pub context: String,
    pub inbox: VecDeque<Message>,
    pub history: Vec<Message>,
    pub done: bool,
    /// Leading inbox messages already logged as received: mail kept for a retry is not logged twice.
    announced: usize,
    /// Turns in a row that were rejected or failed; past `MAX_RETRIES` the mail is let go.
    failures: u32,
}

impl Agent {
    pub fn new(id: &str, title: &str, role: &str, context: &str) -> Self {
        Self {
            id: id.into(),
            title: title.into(),
            role: role.into(),
            context: context.into(),
            inbox: VecDeque::new(),
            history: Vec::new(),
            done: false,
            announced: 0,
            failures: 0,
        }
    }
}

/// Why a decision was turned down. `NotReady` is the goal finishing early.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Rejection {
    Invalid(String),
    NotReady(String),
}

impl std::fmt::Display for Rejection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Rejection::Invalid(why) | Rejection::NotReady(why) => f.write_str(why),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RunError {
    Stalled,
    TickLimit,
    /// Someone set `World::stop`.
    Stopped,
}

impl std::fmt::Display for RunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            RunError::Stalled => "stalled without a result",
            RunError::TickLimit => "tick limit reached",
            RunError::Stopped => "stopped",
        })
    }
}

/// What an agent sees when it decides: itself, its new mail, and who it may message.
pub struct Turn<'a> {
    pub agent: &'a Agent,
    pub messages: &'a [Message],
    pub peers: &'a BTreeSet<String>,
    pub can_finish: bool,
    /// False once the deadline has passed for the goal: it may only finish.
    pub can_send: bool,
    /// False with unanswered mail from another agent, and for the goal when nobody else is
    /// working: waiting then only stalls the run.
    pub can_wait: bool,
    pub tick: u32,
    /// Ticks left before the goal must finish.
    pub ticks_left: u32,
    /// For the goal: unfinished neighbors it has not heard from yet.
    pub waiting_on: Vec<String>,
}

/// Messages this similar (shared words over all words) say nothing new.
pub const REPEAT_SIMILARITY: f32 = 0.6;

fn words(text: &str) -> BTreeSet<String> {
    text.split(|c: char| !c.is_alphanumeric()).filter(|w| w.len() > 2).map(str::to_lowercase).collect()
}

/// Whether `a` mostly repeats `b`. Short messages (under four content words) never count.
pub fn repeats(a: &str, b: &str) -> bool {
    let (a, b) = (words(a), words(b));
    if a.len() < 4 || b.len() < 4 {
        return false;
    }
    a.intersection(&b).count() as f32 / a.union(&b).count() as f32 >= REPEAT_SIMILARITY
}

/// A decision maker. `Err` is a failure to decide at all (the model errored), not an invalid
/// decision; it is logged and the agent is left alone.
pub trait Decide: Sync {
    fn decide(&self, turn: &Turn<'_>) -> Result<Vec<Action>, String>;
}

impl<F: Fn(&Turn<'_>) -> Result<Vec<Action>, String> + Sync> Decide for F {
    fn decide(&self, turn: &Turn<'_>) -> Result<Vec<Action>, String> {
        self(turn)
    }
}

const MAX_NUDGES: u32 = 2;
/// Times an agent retries a turn with the same unanswered mail before it is filed unanswered.
const MAX_RETRIES: u32 = 1;
/// Ticks before the goal must finish, unless the caller sets another.
pub const DEADLINE: u32 = 12;
/// Ticks the goal gets for follow-up questions once every neighbor has answered.
pub const FOLLOW_UP: u32 = 3;
const READY: &str = "Everyone you work with has now answered. Ask a last follow-up question only if you truly need it; otherwise finish now with your decision.";
const TIME_UP: &str = "Time is up. This is your last turn: finish now with your final decision, based only on what you have actually been told.";
const NUDGE: &str = "Nobody else is doing anything right now, so nothing will reach you by waiting. \
Ask a follow-up question, or finish with your final result.";

pub struct World {
    pub agents: Vec<Agent>,
    index: HashMap<String, usize>,
    pub peers: HashMap<String, BTreeSet<String>>,
    pub events: Vec<Event>,
    pub results: HashMap<String, String>,
    pub steps: u32,
    pub goal: Option<String>,
    /// The tick on which the goal must finish: it may then only finish, heard from everyone
    /// or not.
    pub deadline: u32,
    /// Set from any thread to end the run. The tick in progress is dropped.
    pub stop: Arc<AtomicBool>,
}

impl World {
    pub fn new(agents: Vec<Agent>, edges: &[(String, String)]) -> Result<Self, String> {
        let mut index = HashMap::new();
        for (i, a) in agents.iter().enumerate() {
            if index.insert(a.id.clone(), i).is_some() {
                return Err(format!("duplicate agent id {:?}", a.id));
            }
        }
        let mut peers: HashMap<String, BTreeSet<String>> =
            agents.iter().map(|a| (a.id.clone(), BTreeSet::new())).collect();
        for (sender, receiver) in edges {
            if !index.contains_key(sender) || !index.contains_key(receiver) {
                return Err(format!("edge {sender:?} -> {receiver:?} has an unknown endpoint"));
            }
            peers.get_mut(sender).map(|p| p.insert(receiver.clone()));
        }
        Ok(Self { agents, index, peers, events: Vec::new(), results: HashMap::new(), steps: 0, goal: None, deadline: DEADLINE, stop: Arc::default() })
    }

    pub fn agent(&self, id: &str) -> Option<&Agent> {
        self.index.get(id).map(|&i| &self.agents[i])
    }

    pub fn agent_mut(&mut self, id: &str) -> Option<&mut Agent> {
        self.index.get(id).map(|&i| &mut self.agents[i])
    }

    pub fn deliver(&mut self, message: Message) {
        if let Some(agent) = self.agent_mut(&message.receiver) {
            agent.inbox.push_back(message);
        }
    }

    fn past_deadline(&self, agent: &Agent) -> bool {
        self.goal.as_deref() == Some(agent.id.as_str()) && self.steps >= self.deadline
    }

    /// Unfinished neighbors of `agent` it has not heard from.
    fn silent(&self, agent: &Agent) -> Vec<String> {
        let heard: BTreeSet<&str> = agent.history.iter().chain(agent.inbox.iter()).map(|m| m.sender.as_str()).collect();
        self.peers[&agent.id]
            .iter()
            .filter(|p| !heard.contains(p.as_str()) && !self.agent(p).is_some_and(|a| a.done))
            .cloned()
            .collect()
    }

    /// Mail from another agent (not the user or the system) that this agent must answer.
    fn has_peer_mail(&self, agent: &Agent) -> bool {
        agent.inbox.iter().any(|m| self.index.contains_key(&m.sender))
    }

    /// The earlier message `content` repeats, if any.
    fn repeat_of<'a>(agent: &'a Agent, content: &str) -> Option<&'a Message> {
        agent.history.iter().chain(agent.inbox.iter()).filter(|m| m.sender != "system").find(|m| repeats(content, &m.content))
    }

    fn repeat_notice(&self, agent: &Agent, target: &str, earlier: &Message) -> String {
        let quote: String = earlier.content.chars().take(80).collect();
        format!(
            "your message to {target} repeats \"{quote}…\"; say something new (a fact you know, your position, a decision, or a direct question){}",
            if self.goal.as_deref() == Some(agent.id.as_str()) { ", or finish if you can decide" } else { "" }
        )
    }

    fn validate(&self, agent: &Agent, actions: &[Action]) -> Result<(), Rejection> {
        let invalid = |why: &str| Err(Rejection::Invalid(why.into()));
        if actions.is_empty() {
            return invalid("expected an action");
        }
        if self.past_deadline(agent) && !matches!(actions, [Action::Finish { .. }]) {
            return invalid("time is up, so you can only finish");
        }
        if self.goal.as_deref() == Some(agent.id.as_str()) && actions.iter().any(|a| matches!(a, Action::Send { .. })) {
            // The goal decides for everyone, so it must consult everyone: a send must include
            // each neighbor it has neither heard from nor written to yet.
            let targets: BTreeSet<&str> =
                actions.iter().filter_map(|a| if let Action::Send { target, .. } = a { Some(target.as_str()) } else { None }).collect();
            let unasked: Vec<String> = self
                .silent(agent)
                .into_iter()
                .filter(|p| !targets.contains(p.as_str()) && !agent.history.iter().any(|m| m.sender == agent.id && &m.receiver == p))
                .collect();
            if !unasked.is_empty() {
                return Err(Rejection::Invalid(format!("you have not asked {} yet; include them in your messages", unasked.join(", "))));
            }
        }
        if actions.len() > 1 {
            if actions.iter().any(|a| !matches!(a, Action::Send { .. })) {
                return invalid("only sends can be combined");
            }
            let targets: BTreeSet<_> =
                actions.iter().filter_map(|a| if let Action::Send { target, .. } = a { Some(target) } else { None }).collect();
            if targets.len() < actions.len() {
                return invalid("one message per recipient");
            }
        }
        for action in actions {
            match action {
                Action::Send { target, content } => {
                    if !self.peers[&agent.id].contains(target) {
                        return invalid("recipient is not a neighbor");
                    }
                    if self.agent(target).is_some_and(|t| t.done) {
                        return invalid("recipient has finished");
                    }
                    if content.trim().is_empty() {
                        return invalid("empty message");
                    }
                    if let Some(earlier) = Self::repeat_of(agent, content) {
                        return Err(Rejection::Invalid(self.repeat_notice(agent, target, earlier)));
                    }
                }
                Action::Wait => {
                    if self.has_peer_mail(agent) {
                        return invalid("you have unanswered messages; reply to them instead of waiting");
                    }
                }
                Action::Finish { content } => {
                    if content.trim().is_empty() {
                        return invalid("finish requires a result");
                    }
                    if let Some(goal) = &self.goal {
                        if &agent.id != goal {
                            return Err(Rejection::Invalid(format!("only {goal} can finish; report to it or wait instead")));
                        }
                        let silent = self.silent(agent);
                        if !silent.is_empty() && !self.past_deadline(agent) {
                            return Err(Rejection::NotReady(format!("you have not heard from {} yet", silent.join(", "))));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Turn down a whole turn. The agent keeps its unanswered mail (minus old system notices,
    /// which it has now seen) so it answers it on the retry instead of losing it, and gets
    /// `notice` after it. An agent that keeps failing has its mail filed unanswered instead,
    /// so one broken agent cannot hold the run.
    fn reject(&mut self, i: usize, messages: Vec<Message>, kind: &str, why: String, notice: String) {
        let agent = &mut self.agents[i];
        log::warn!("agent {} {kind}: {why}", agent.id);
        self.events.push(Event { tick: self.steps, agent: agent.id.clone(), kind: EventKind::Error, peer: Some(kind.into()), content: why });
        agent.failures += 1;
        let giving_up = agent.failures > MAX_RETRIES;
        let (keep, seen): (Vec<Message>, Vec<Message>) = if giving_up {
            agent.failures = 0;
            (Vec::new(), messages)
        } else {
            messages.into_iter().partition(|m| m.sender != "system")
        };
        agent.history.extend(seen.into_iter().filter(|m| m.sender != "system"));
        agent.announced = keep.len();
        agent.inbox = keep.into();
        // A model that cannot produce a decision is left idle once it gives up, not re-prompted
        // every tick; a rejected decision is always explained, since the agent can fix it.
        if !(giving_up && kind == "DecisionError") {
            agent.inbox.push_back(Message { sender: "system".into(), receiver: agent.id.clone(), content: notice });
        }
    }

    fn stopped(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }

    /// One tick: everyone with mail decides in parallel, then decisions commit in agent order.
    /// If the run is stopped meanwhile, nothing is committed and the tick leaves no trace.
    pub fn tick(&mut self, decide: &dyn Decide) {
        let events_before = self.events.len();
        self.steps += 1;
        let active: Vec<(usize, Vec<Message>)> = self
            .agents
            .iter()
            .enumerate()
            .filter(|(_, a)| !a.done && !a.inbox.is_empty())
            .map(|(i, a)| (i, a.inbox.iter().cloned().collect()))
            .collect();
        for (i, messages) in &active {
            for m in &messages[self.agents[*i].announced.min(messages.len())..] {
                self.events.push(Event {
                    tick: self.steps,
                    agent: self.agents[*i].id.clone(),
                    kind: EventKind::Receive,
                    peer: Some(m.sender.clone()),
                    content: m.content.clone(),
                });
            }
        }

        let others_busy = |id: &str| active.iter().any(|(j, _)| self.agents[*j].id != id);
        let outcomes: Vec<Result<Vec<Action>, String>> = std::thread::scope(|scope| {
            let handles: Vec<_> = active
                .iter()
                .map(|(i, messages)| {
                    let agent = &self.agents[*i];
                    let is_goal = self.goal.as_deref() == Some(agent.id.as_str());
                    let late = self.past_deadline(agent);
                    let turn = Turn {
                        agent,
                        messages,
                        peers: &self.peers[&agent.id],
                        can_finish: self.goal.as_deref().is_none_or(|g| g == agent.id),
                        can_send: !late,
                        can_wait: !late && !self.has_peer_mail(agent) && (!is_goal || others_busy(&agent.id)),
                        tick: self.steps,
                        ticks_left: self.deadline.saturating_sub(self.steps),
                        waiting_on: if is_goal { self.silent(agent) } else { Vec::new() },
                    };
                    scope.spawn(move || decide.decide(&turn))
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("decision panicked".into()))).collect()
        });

        if self.stopped() {
            self.events.truncate(events_before);
            self.steps -= 1;
            return;
        }

        let mut staged = Vec::new();
        for ((i, messages), outcome) in active.into_iter().zip(outcomes) {
            match outcome {
                Err(why) => {
                    self.reject(i, messages, "DecisionError", why, "Your last reply could not be used, so nothing was sent. Decide again.".into())
                }
                Ok(mut actions) => {
                    // A repeated message among fresh ones is dropped alone, so the others still go out.
                    let mut dropped = Vec::new();
                    if actions.len() > 1 {
                        let agent = &self.agents[i];
                        let (keep, cut): (Vec<Action>, Vec<Action>) = actions.into_iter().partition(|a| match a {
                            Action::Send { content, .. } => Self::repeat_of(agent, content).is_none(),
                            _ => true,
                        });
                        if keep.is_empty() {
                            actions = cut; // all repeats: rejected whole below
                        } else {
                            dropped = cut
                                .iter()
                                .filter_map(|a| match a {
                                    Action::Send { target, content } => Some(self.repeat_notice(agent, target, Self::repeat_of(agent, content)?)),
                                    _ => None,
                                })
                                .collect();
                            actions = keep;
                        }
                    }
                    match self.validate(&self.agents[i], &actions) {
                        Err(Rejection::NotReady(why)) => {
                            let notice = format!("You cannot finish yet: {why}.");
                            self.reject(i, messages, "NotReady", why, notice);
                        }
                        Err(Rejection::Invalid(why)) => {
                            let notice = format!("Your last decision was rejected, so nothing was sent: {why}. Decide again.");
                            self.reject(i, messages, "Invalid", why, notice);
                        }
                        Ok(()) => staged.push((i, messages, actions, dropped)),
                    }
                }
            }
        }

        let mut outgoing = Vec::new();
        let mut notices = Vec::new();
        for (i, messages, actions, dropped) in staged {
            let id = self.agents[i].id.clone();
            let agent = &mut self.agents[i];
            agent.inbox.clear();
            agent.announced = 0;
            agent.failures = 0;
            // System notices have been read; kept in history they would crowd out the conversation.
            agent.history.extend(messages.into_iter().filter(|m| m.sender != "system"));
            for why in dropped {
                self.events.push(Event { tick: self.steps, agent: id.clone(), kind: EventKind::Error, peer: Some("Invalid".into()), content: why.clone() });
                notices.push(Message { sender: "system".into(), receiver: id.clone(), content: format!("Not sent: {why}.") });
            }
            for action in actions {
                let (kind, peer, content) = match &action {
                    Action::Send { target, content } => (EventKind::Send, Some(target.clone()), content.clone()),
                    Action::Wait => (EventKind::Wait, None, String::new()),
                    Action::Finish { content } => (EventKind::Finish, None, content.clone()),
                };
                self.events.push(Event { tick: self.steps, agent: id.clone(), kind, peer, content });
                match action {
                    Action::Send { target, content } => {
                        let message = Message { sender: id.clone(), receiver: target, content };
                        self.agents[i].history.push(message.clone());
                        outgoing.push(message);
                    }
                    Action::Finish { content } => {
                        self.agents[i].done = true;
                        self.results.insert(id.clone(), content);
                    }
                    Action::Wait => {}
                }
            }
        }
        for message in outgoing {
            if self.agent(&message.receiver).is_some_and(|a| a.done) {
                // finished in this same tick; the message can no longer be read
                self.events.push(Event {
                    tick: self.steps,
                    agent: message.sender,
                    kind: EventKind::Error,
                    peer: Some("Invalid".into()),
                    content: "recipient has finished".into(),
                });
                continue;
            }
            self.deliver(message);
        }
        for notice in notices {
            self.deliver(notice);
        }
    }

    /// Tick until the goal agent finishes; `after_tick` runs after every tick.
    pub fn run(
        &mut self,
        decide: &dyn Decide,
        goal: &str,
        max_ticks: u32,
        mut after_tick: impl FnMut(&World),
    ) -> Result<String, RunError> {
        self.goal = Some(goal.into());
        let mut nudges = 0;
        let mut ready = false;
        for _ in 0..max_ticks {
            if let Some(result) = self.results.get(goal) {
                return Ok(result.clone());
            }
            if self.stopped() {
                return Err(RunError::Stopped);
            }
            if self.steps + 1 == self.deadline && self.agent(goal).is_some_and(|a| !a.done) {
                self.deliver(Message { sender: "system".into(), receiver: goal.into(), content: TIME_UP.into() });
            }
            if !self.agents.iter().any(|a| !a.done && !a.inbox.is_empty()) {
                // Everyone is idle: a goal that waited after hearing back would otherwise end
                // the run without a result, so tell it to move things along.
                if nudges == MAX_NUDGES || self.agent(goal).is_none_or(|a| a.done) {
                    return Err(RunError::Stalled);
                }
                nudges += 1;
                self.deliver(Message { sender: "system".into(), receiver: goal.into(), content: NUDGE.into() });
            }
            let before = self.steps;
            self.tick(decide);
            if self.steps == before {
                return Err(RunError::Stopped);
            }
            after_tick(self);
            // Once the goal has heard from everyone, give it a short window to wrap up.
            if !ready && self.agent(goal).is_some_and(|a| !a.done && self.silent(a).is_empty()) {
                ready = true;
                self.deadline = self.deadline.min(self.steps + FOLLOW_UP);
                if self.steps + 1 < self.deadline {
                    self.deliver(Message { sender: "system".into(), receiver: goal.into(), content: READY.into() });
                }
            }
        }
        self.results.get(goal).cloned().ok_or(RunError::TickLimit)
    }
}
