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
}

impl std::fmt::Display for RunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            RunError::Stalled => "stalled without a result",
            RunError::TickLimit => "tick limit reached",
        })
    }
}

/// What an agent sees when it decides: itself, its new mail, and who it may message.
pub struct Turn<'a> {
    pub agent: &'a Agent,
    pub messages: &'a [Message],
    pub peers: &'a BTreeSet<String>,
    pub can_finish: bool,
    /// False for the goal when nobody else is working: waiting would only stall the run.
    pub can_wait: bool,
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
        Ok(Self { agents, index, peers, events: Vec::new(), results: HashMap::new(), steps: 0, goal: None })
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

    fn validate(&self, agent: &Agent, actions: &[Action]) -> Result<(), Rejection> {
        let invalid = |why: &str| Err(Rejection::Invalid(why.into()));
        if actions.is_empty() {
            return invalid("expected an action");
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
                }
                Action::Wait => {}
                Action::Finish { content } => {
                    if content.trim().is_empty() {
                        return invalid("finish requires a result");
                    }
                    if let Some(goal) = &self.goal {
                        if &agent.id != goal {
                            return Err(Rejection::Invalid(format!("only {goal} can finish; report to it or wait instead")));
                        }
                        let heard: BTreeSet<&str> =
                            agent.history.iter().chain(agent.inbox.iter()).map(|m| m.sender.as_str()).collect();
                        let silent: Vec<&str> = self.peers[&agent.id]
                            .iter()
                            .filter(|p| !heard.contains(p.as_str()) && !self.agent(p).is_some_and(|a| a.done))
                            .map(String::as_str)
                            .collect();
                        if !silent.is_empty() {
                            return Err(Rejection::NotReady(format!("you have not heard from {} yet", silent.join(", "))));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn reject(&mut self, i: usize, messages: Vec<Message>, kind: &str, why: String, notice: Option<String>) {
        let agent = &mut self.agents[i];
        log::warn!("agent {} {kind}: {why}", agent.id);
        self.events.push(Event { tick: self.steps, agent: agent.id.clone(), kind: EventKind::Error, peer: Some(kind.into()), content: why });
        agent.inbox.clear();
        agent.history.extend(messages);
        if let Some(notice) = notice {
            agent.inbox.push_back(Message { sender: "system".into(), receiver: agent.id.clone(), content: notice });
        }
    }

    /// One tick: everyone with mail decides in parallel, then decisions commit in agent order.
    pub fn tick(&mut self, decide: &dyn Decide) {
        self.steps += 1;
        let active: Vec<(usize, Vec<Message>)> = self
            .agents
            .iter()
            .enumerate()
            .filter(|(_, a)| !a.done && !a.inbox.is_empty())
            .map(|(i, a)| (i, a.inbox.iter().cloned().collect()))
            .collect();
        for (i, messages) in &active {
            for m in messages {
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
                    let turn = Turn {
                        agent,
                        messages,
                        peers: &self.peers[&agent.id],
                        can_finish: self.goal.as_deref().is_none_or(|g| g == agent.id),
                        can_wait: !is_goal || others_busy(&agent.id),
                    };
                    scope.spawn(move || decide.decide(&turn))
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("decision panicked".into()))).collect()
        });

        let mut staged = Vec::new();
        for ((i, messages), outcome) in active.into_iter().zip(outcomes) {
            match outcome {
                Err(why) => self.reject(i, messages, "DecisionError", why, None),
                Ok(actions) => match self.validate(&self.agents[i], &actions) {
                    Err(Rejection::NotReady(why)) => {
                        let notice = format!("You cannot finish yet: {why}.");
                        self.reject(i, messages, "NotReady", why, Some(notice));
                    }
                    Err(Rejection::Invalid(why)) => {
                        let notice = format!("Your last decision was rejected, so nothing was sent: {why}. Decide again.");
                        self.reject(i, messages, "Invalid", why, Some(notice));
                    }
                    Ok(()) => staged.push((i, messages, actions)),
                },
            }
        }

        let mut outgoing = Vec::new();
        for (i, messages, actions) in staged {
            let id = self.agents[i].id.clone();
            self.agents[i].inbox.clear();
            self.agents[i].history.extend(messages);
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
        for _ in 0..max_ticks {
            if let Some(result) = self.results.get(goal) {
                return Ok(result.clone());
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
            self.tick(decide);
            after_tick(self);
        }
        self.results.get(goal).cloned().ok_or(RunError::TickLimit)
    }
}
