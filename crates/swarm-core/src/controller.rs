//! The controller: has the model design a swarm from the user's documents, then drives the world
//! with one constrained model call per active agent per tick, scores each message's sentiment,
//! and narrates every tick for the viewer. Narration never reaches the agents.

use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::grammar;
use crate::project::{AgentSpec, Project};
use crate::world::{Action, Event, EventKind, Message, RunError, Turn, World, repeats};

pub const MAX_DOCUMENT_CHARS: usize = 24_000; // the planner's share of a 16k-token context
/// A safety stop; the goal must finish by the world's deadline (12 ticks) well before this.
pub const MAX_TICKS: u32 = 20;
const HISTORY: usize = 20;
const MAX_NARRATED_CHARS: usize = 600;
/// Longest decision, in tokens: at least the first, and enough for a full message (80 words plus
/// its JSON) to every neighbor, since the goal has to write to all of them at once.
const MIN_DECISION_TOKENS: u32 = 700;
const TOKENS_PER_MESSAGE: u32 = 150;

/// A language model that answers within a grammar. Implemented by swarm-llm's Gemma engine,
/// and by fakes in tests.
pub trait Model: Send + Sync {
    /// The model's reply to `user` under `system`, constrained to `grammar` (GBNF).
    fn complete(&self, system: &str, user: &str, grammar: &str, max_tokens: u32) -> Result<String, String>;
    /// How likely each label is as the reply's first token, normalized over `labels`.
    fn choose(&self, system: &str, user: &str, labels: &[&str]) -> Result<Vec<f32>, String>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mood {
    Negative,
    Neutral,
    Positive,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sentiment {
    pub label: Mood,
    pub score: f32,
}

/// A world event plus the sentiment of its message (sends, receives and finishes only).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    #[serde(flatten)]
    pub event: Event,
    pub sentiment: Option<Sentiment>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TickSummary {
    pub tick: u32,
    pub happened: String,
    pub situation: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Status {
    Planning,
    Running,
    Finished,
    Failed,
    /// Ended by the user; the finished ticks are kept.
    Stopped,
}

/// Everything the UI shows about a run, sent whole on every change.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunView {
    pub goal: String,
    pub status: Status,
    pub project: Option<Project>,
    pub ticks: u32,
    pub events: Vec<Entry>,
    pub summaries: Vec<TickSummary>,
    /// Agents waiting on the model right now.
    pub thinking: BTreeSet<String>,
    pub result: Option<String>,
    pub error: Option<String>,
}

const PLANNER: &str = "You design multi-agent simulations. Read the user's goal and documents, then reply with the swarm as JSON.

- Create 3 to 7 agents whose ids are short lowercase names that fit the material (like \"alvarez\" or \"risk_manager\"), never generic names like alpha or agent1.
- title: a two to four word label. role: the agent's responsibilities, its stance and priors, who it reports to, and when its part is done.
- context: only what that agent would plausibly know at the start, quoted or closely paraphrased from the documents. Never invent facts.
- Keep information where it lives. Leave out other people's private thoughts, events the agent did not witness or hear about, and narrator-only material (summaries of the whole situation, hidden motives, possible outcomes). Agents learn what others know by messaging them; leaking it breaks the simulation. Roles and the prompt must not leak hidden facts either.
- Cast the actual people or organizations in the documents who make, influence or live with the decision (the officials who vote, the executives who sign, the people affected), each with their own interests. Never invent analysts, researchers, advisors or observers to study or report on the situation unless the documents name them.
- coordinator: the id of the agent who would realistically be responsible for the goal (whoever has the authority to make the decision the goal asks for, such as a principal, a board, an executive or a committee chair; never the person the decision is about, a victim, a bystander, or a coordinator invented for the purpose). It receives the prompt, consults the others, and finishes with the final result once it has heard from all of them. It must be one of the agents.
- edges: [sender, receiver] pairs using the ids above, for agents who would talk to each other directly besides the coordinator. The coordinator is always connected to everyone.
- prompt: the opening message delivered to the coordinator.";

const ACTOR: &str = "You are {id}, one agent in a simulation. Each turn you reply with one JSON decision.

Your role and priors:
{role}

Your starting context:
{context}

You know only your starting context and what you have been told. Your history shows messages you received and sent.
Messages are the conversation itself: say what you would say in person. Never propose meetings, calls or times to talk.
Nobody can look anything up, gather data or produce documents, logs or reports: everyone works only from what they already know. Never ask for those. If you are asked something you do not know, say so and give your view anyway.
Every message must add something new (a fact you know, your position, a decision, or a direct question); never repeat or paraphrase a message. When someone writes to you, answer them.
Others know only their own context, not yours: when you raise something (an incident, a note, a decision), say plainly what it is and the key facts, never just \"this\" or \"it\".
Decisions:
- {\"action\":\"send\",\"messages\":[{\"to\":\"<id>\",\"content\":\"...\"}]} sends one message to each listed agent; message several at once to work in parallel. Only agents in connected_agents can be messaged.{wait}{finish}
Keep each message under 80 words, specific, and in character.";

const NARRATOR: &str = "You narrate a multi-agent simulation for a human watching it. You get the previous situation and the events of one tick (who messaged whom and what they said). Reply with JSON.

- happened: one or two short sentences about this tick only.
- situation: two or three sentences on the whole picture so far: decisions, disagreements, new facts, and anyone stuck.
- Write plainly, name agents by id, and never invent events that are not in the input.";

const SENTIMENT: &str = "Classify the tone of the message as positive, neutral or negative. Answer with one word.";

fn truncate(text: &str, max: usize) -> &str {
    match text.char_indices().nth(max) {
        Some((i, _)) => &text[..i],
        None => text,
    }
}

#[derive(Deserialize)]
struct PlanJson {
    name: String,
    description: String,
    agents: Vec<AgentSpec>,
    #[serde(default)]
    coordinator: String,
    edges: Vec<(String, String)>,
    prompt: String,
}

impl PlanJson {
    /// The coordinator is the goal, matched exactly, then loosely ("chen" for "principal_chen"),
    /// then the first agent. Drop edges naming unknown agents or self-loops, and connect
    /// the goal both ways to everyone, so a small model's sloppy graph still runs.
    fn into_project(self) -> Project {
        let c = self.coordinator.as_str();
        let goal = (self.agents.iter().find(|a| a.id == c))
            .or_else(|| (!c.is_empty()).then(|| self.agents.iter().find(|a| a.id.contains(c) || c.contains(a.id.as_str()))).flatten())
            .or(self.agents.first())
            .map(|a| a.id.clone())
            .unwrap_or_default();
        let ids: BTreeSet<&str> = self.agents.iter().map(|a| a.id.as_str()).collect();
        let mut edges: Vec<(String, String)> = Vec::new();
        let mut add = |s: &str, r: &str| {
            let edge = (s.to_owned(), r.to_owned());
            if s != r && ids.contains(s) && ids.contains(r) && !edges.contains(&edge) {
                edges.push(edge);
            }
        };
        for a in &self.agents {
            add(&goal, &a.id);
            add(&a.id, &goal);
        }
        for (s, r) in &self.edges {
            add(s, r);
        }
        Project { name: self.name, description: self.description, agents: self.agents, edges, goal, prompt: self.prompt }
    }
}

#[derive(Deserialize)]
struct Outgoing {
    to: String,
    content: String,
}

#[derive(Deserialize)]
#[serde(tag = "action", rename_all = "lowercase")]
enum DecisionJson {
    Send { messages: Vec<Outgoing> },
    Wait,
    Finish { decision: String, who_does_what: Vec<Step>, input: Vec<Input>, disagreement: String },
}

#[derive(Deserialize)]
struct Step {
    who: String,
    does: String,
}

#[derive(Deserialize)]
struct Input {
    from: String,
    said: String,
}

/// Section titles of the result text; the UI splits the text on them.
pub const NEXT_STEPS: &str = "Next steps";
pub const HEARD: &str = "What shaped it";
pub const DISSENT: &str = "Dissent";
/// Longest quoted input, in characters, before it is cut at a sentence or word.
const MAX_SAID_CHARS: usize = 180;

/// Collapse whitespace and cut `text` to about `max` characters, at a sentence end if one is
/// near, else at a word, with an ellipsis.
fn clip(text: &str, max: usize) -> String {
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if text.chars().count() <= max {
        return text;
    }
    let head = truncate(&text, max);
    if let Some(end) = head.rfind(['.', '!', '?']).filter(|&i| i >= max / 2) {
        return head[..=end].to_owned();
    }
    let cut = head.rfind(' ').unwrap_or(head.len());
    format!("{}…", head[..cut].trim_end_matches([',', ';', ':', ' ']))
}

/// Words shared over all words, for telling whose message a quote came from.
fn overlap(a: &str, b: &str) -> f32 {
    let w = |t: &str| t.split(|c: char| !c.is_alphanumeric()).filter(|w| w.len() > 2).map(str::to_lowercase).collect::<BTreeSet<_>>();
    let (a, b) = (w(a), w(b));
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    a.intersection(&b).count() as f32 / a.len().min(b.len()) as f32
}

/// A "disagreement" that only says there was none ("", "none", "empty string", "Nobody disagreed.").
fn no_dissent(text: &str) -> bool {
    let t = text.trim().trim_matches(['"', '\'', '.', ' ']).to_lowercase();
    t.is_empty()
        || ["none", "n/a", "na", "null", "empty", "empty string", "no disagreement", "no disagreements", "no one", "nobody"].contains(&t.as_str())
        || ["nobody disagreed", "no one disagreed", "no one has disagreed", "nobody has disagreed", "there was no disagreement", "there were no disagreements", "everyone agreed", "all agreed"]
            .iter()
            .any(|p| t.starts_with(p))
}

/// A step about the conversation itself ("send a message to all connected agents"), not the world.
fn meta_step(does: &str) -> bool {
    let d = does.to_lowercase();
    ["connected agent", "the simulation", "all agents", "the swarm", "system notice"].iter().any(|p| d.contains(p))
        || (d.starts_with("send a message") || d.starts_with("message ")) && (d.contains("everyone") || d.contains("all "))
}

/// The goal's structured finish, as the run's result text: the decision, then titled lists.
/// `me` is the goal and `heard` what others actually sent it, so credited input is checked
/// against real messages: one entry per agent, only agents that spoke, nothing repeated, and
/// no quote that plainly came from someone else.
fn result_text(me: &str, heard: &[&Message], decision: &str, who_does_what: &[Step], input: &[Input], disagreement: &str) -> String {
    let mut out = clip(decision, usize::MAX);
    let list = |title: &str, items: Vec<String>| {
        if items.is_empty() { String::new() } else { format!("\n\n{title}:\n{}", items.iter().map(|i| format!("- {i}")).collect::<Vec<_>>().join("\n")) }
    };

    let mut steps: Vec<String> = Vec::new();
    for s in who_does_what {
        let (who, does) = (s.who.trim(), clip(&s.does, MAX_SAID_CHARS));
        if does.is_empty() || meta_step(&does) || steps.iter().any(|t| repeats(t, &does)) {
            continue;
        }
        steps.push(if who.is_empty() { does } else { format!("{who}: {does}") });
    }
    out += &list(NEXT_STEPS, steps);

    let mut seen: Vec<(&str, String)> = Vec::new();
    for i in input {
        let from = i.from.trim();
        let said = clip(i.said.trim().trim_matches('"'), MAX_SAID_CHARS);
        let theirs: Vec<&str> = heard.iter().filter(|m| m.sender == from).map(|m| m.content.as_str()).collect();
        let fit = |msgs: &[&str]| msgs.iter().map(|m| overlap(&said, m)).fold(0.0, f32::max);
        let others: Vec<&str> = heard.iter().filter(|m| m.sender != from).map(|m| m.content.as_str()).collect();
        let misattributed = fit(&others) >= 0.6 && fit(&others) > fit(&theirs);
        if said.is_empty() || from == me || theirs.is_empty() || misattributed || seen.iter().any(|(f, s)| *f == from || repeats(s, &said)) {
            continue;
        }
        seen.push((from, said));
    }
    out += &list(HEARD, seen.into_iter().map(|(f, s)| format!("{f}: {s}")).collect());

    if !no_dissent(disagreement) {
        out += &format!("\n\n{DISSENT}: {}", clip(disagreement, 400));
    }
    out
}

pub struct Controller<'m> {
    pub model: &'m dyn Model,
    sentiments: Mutex<HashMap<String, Sentiment>>,
    stop: Arc<AtomicBool>,
}

impl<'m> Controller<'m> {
    pub fn new(model: &'m dyn Model) -> Self {
        Self { model, sentiments: Mutex::new(HashMap::new()), stop: Arc::default() }
    }

    /// End the run early once `stop` is set, from any thread. Give the model the same flag if it
    /// can abandon a reply, so the run doesn't wait for the ones in progress.
    pub fn with_stop(mut self, stop: Arc<AtomicBool>) -> Self {
        self.stop = stop;
        self
    }

    /// Have the model design the swarm; retry once with the validation error.
    pub fn plan(&self, goal: &str, documents: &str) -> Result<Project, String> {
        let user = json!({"goal": goal, "documents": truncate(documents, MAX_DOCUMENT_CHARS)}).to_string();
        let mut error: Option<String> = None;
        for _ in 0..2 {
            let prompt = match &error {
                None => user.clone(),
                Some(e) => format!("{user}\n\nYour previous design was invalid: {e}. Fix it."),
            };
            let reply = self.model.complete(PLANNER, &prompt, &grammar::plan(), 3_000)?;
            let attempt = serde_json::from_str::<PlanJson>(&reply).map_err(|e| format!("bad JSON: {e}")).and_then(|p| {
                let project = p.into_project();
                project.validate().map(|()| project)
            });
            match attempt {
                Ok(project) => return Ok(project),
                Err(e) => error = Some(e),
            }
        }
        Err(format!("the model produced an invalid swarm: {}", error.unwrap_or_default()))
    }

    /// One agent's turn, as a grammar-constrained JSON decision.
    pub fn decide(&self, turn: &Turn<'_>) -> Result<Vec<Action>, String> {
        let agent = turn.agent;
        let wait = if turn.can_wait { "\n- {\"action\":\"wait\"} does nothing this turn." } else { "" };
        let finish = if turn.can_finish {
            "\n- {\"action\":\"finish\",\"decision\":\"...\",\"who_does_what\":[{\"who\":\"...\",\"does\":\"...\"}],\"input\":[{\"from\":\"<id>\",\"said\":\"...\"}],\"disagreement\":\"...\"} ends the simulation with your final decision, once every connected agent has answered (not_heard_from_yet is empty). Finish as soon as you can decide; you need not use every tick. decision: the concrete choice in one or two plain sentences, never a plan to decide later, gather more information or ask more questions. who_does_what: the real-world steps that carry the decision out and who takes each (not messages in this conversation). input: at most one entry per agent who messaged you, a short paraphrase (under 25 words) of the point they made that shaped the decision; credit each point only to the agent who actually said it. disagreement: who disagreed and how, in one sentence, or \"\" if nobody did. Never claim input you did not receive, and never mention the simulation, system notices or rejected decisions."
        } else {
            ""
        };
        let system = ACTOR
            .replace("{id}", &agent.id)
            .replace("{role}", &agent.role)
            .replace("{context}", &agent.context)
            .replace("{wait}", wait)
            .replace("{finish}", finish);
        let recent = &agent.history[agent.history.len().saturating_sub(HISTORY)..];
        let mut state = json!({
            "tick": turn.tick,
            "ticks_left": turn.ticks_left,
            "connected_agents": turn.peers,
            "recent_history": recent,
            "new_messages": turn.messages,
        });
        if turn.can_finish {
            state["not_heard_from_yet"] = json!(turn.waiting_on);
        }
        let max_tokens = MIN_DECISION_TOKENS.max(turn.peers.len() as u32 * TOKENS_PER_MESSAGE);
        let reply = self.model.complete(&system, &state.to_string(), &grammar::decision_with(turn.peers, turn.can_send, turn.can_finish, turn.can_wait), max_tokens)?;
        let decision: DecisionJson = serde_json::from_str(&reply).map_err(|e| format!("bad decision JSON: {e}"))?;
        Ok(match decision {
            DecisionJson::Send { messages } => {
                messages.into_iter().map(|m| Action::Send { target: m.to, content: m.content }).collect()
            }
            DecisionJson::Wait => vec![Action::Wait],
            DecisionJson::Finish { decision, who_does_what, input, disagreement } => {
                let heard: Vec<&Message> = (agent.history.iter().chain(turn.messages))
                    .filter(|m| m.receiver == agent.id && turn.peers.contains(&m.sender))
                    .collect();
                vec![Action::Finish { content: result_text(&agent.id, &heard, &decision, &who_does_what, &input, &disagreement) }]
            }
        })
    }

    /// Summarize one tick for the viewer.
    pub fn narrate(&self, view: &RunView, tick: u32, events: &[Event]) -> Result<TickSummary, String> {
        let previous = view.summaries.last().map_or(view.project.as_ref().map_or("", |p| &p.description), |s| &s.situation);
        let events: Vec<Value> = events
            .iter()
            .filter(|e| e.kind != EventKind::Receive) // every receive repeats a send
            .map(|e| json!({"agent": e.agent, "kind": e.kind, "to": e.peer, "content": truncate(&e.content, MAX_NARRATED_CHARS)}))
            .collect();
        let user = json!({"previous_situation": previous, "tick": tick, "events": events}).to_string();
        #[derive(Deserialize)]
        struct S {
            happened: String,
            situation: String,
        }
        let reply = self.model.complete(NARRATOR, &user, &grammar::summary(), 400)?;
        let s: S = serde_json::from_str(&reply).map_err(|e| format!("bad summary JSON: {e}"))?;
        Ok(TickSummary { tick, happened: s.happened, situation: s.situation })
    }

    /// The tone of a message, cached by its text.
    pub fn sentiment(&self, text: &str) -> Option<Sentiment> {
        if let Some(s) = self.sentiments.lock().ok()?.get(text) {
            return Some(*s);
        }
        let probs = match self.model.choose(SENTIMENT, truncate(text, 2_000), &["positive", "neutral", "negative"]) {
            Ok(p) => p,
            Err(e) => {
                log::warn!("sentiment failed: {e}");
                return None;
            }
        };
        let (i, &score) = probs.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))?;
        let s = Sentiment { label: [Mood::Positive, Mood::Neutral, Mood::Negative][i], score };
        self.sentiments.lock().ok()?.insert(text.to_owned(), s);
        Some(s)
    }

    fn entries(&self, world: &World) -> Vec<Entry> {
        let cache = self.sentiments.lock().map(|c| c.clone()).unwrap_or_default();
        world
            .events
            .iter()
            .map(|e| Entry {
                sentiment: match e.kind {
                    EventKind::Send | EventKind::Receive | EventKind::Finish => cache.get(&e.content).copied(),
                    _ => None,
                },
                event: e.clone(),
            })
            .collect()
    }

    /// Plan and run to the end, reporting every change through `observe`.
    pub fn execute(&self, goal: &str, documents: &str, observe: &(dyn Fn(&RunView) + Sync)) -> RunView {
        let view = Mutex::new(RunView {
            goal: goal.into(),
            status: Status::Planning,
            project: None,
            ticks: 0,
            events: Vec::new(),
            summaries: Vec::new(),
            thinking: BTreeSet::new(),
            result: None,
            error: None,
        });
        let update = |f: &dyn Fn(&mut RunView)| {
            if let Ok(mut v) = view.lock() {
                f(&mut v);
                observe(&v);
            }
        };
        let project = match self.plan(goal, documents) {
            Ok(p) => p,
            Err(e) => {
                let stopped = self.stop.load(Ordering::Relaxed);
                update(&|v| {
                    if stopped {
                        v.status = Status::Stopped;
                    } else {
                        v.status = Status::Failed;
                        v.error = Some(e.clone());
                    }
                });
                return view.into_inner().unwrap_or_else(|e| e.into_inner());
            }
        };
        let mut world = match project.build_world() {
            Ok(w) => w,
            Err(e) => {
                update(&|v| {
                    v.status = Status::Failed;
                    v.error = Some(e.clone());
                });
                return view.into_inner().unwrap_or_else(|e| e.into_inner());
            }
        };
        world.stop = self.stop.clone();
        update(&|v| {
            v.project = Some(project.clone());
            v.status = Status::Running;
        });

        let decide = |turn: &Turn<'_>| {
            let id = turn.agent.id.clone();
            update(&|v| {
                v.thinking.insert(id.clone());
            });
            let result = self.decide(turn);
            update(&|v| {
                v.thinking.remove(&id);
            });
            result
        };
        // Narration runs on its own thread, a tick behind, so its model call overlaps the next
        // tick's decisions (and is batched with them) instead of holding the run up.
        let (narrate, narration) = std::sync::mpsc::channel::<(u32, Vec<Event>)>();
        let update = &update;
        let view_ref = &view;
        let outcome = std::thread::scope(|scope| {
            scope.spawn(move || {
                for (tick, fresh) in narration {
                    let Ok(snapshot) = view_ref.lock().map(|v| v.clone()) else { continue };
                    match self.narrate(&snapshot, tick, &fresh) {
                        Ok(summary) => update(&|v| v.summaries.push(summary.clone())),
                        Err(e) => log::warn!("summary of tick {tick} failed: {e}"),
                    }
                }
            });
            let outcome = world.run(&decide, &project.goal, MAX_TICKS, |w| {
                let tick = w.steps;
                let fresh: Vec<Event> = w.events.iter().filter(|e| e.tick == tick).cloned().collect();
                // score the tick's messages concurrently, so the engine batches them
                std::thread::scope(|s| {
                    for e in fresh.iter().filter(|e| matches!(e.kind, EventKind::Send | EventKind::Finish)) {
                        s.spawn(|| self.sentiment(&e.content));
                    }
                });
                let entries = self.entries(w);
                update(&|v| {
                    v.ticks = tick;
                    v.events = entries.clone();
                });
                let _ = narrate.send((tick, fresh));
            });
            drop(narrate);
            outcome
        });
        let entries = self.entries(&world);
        update(&|v| {
            v.events = entries.clone();
            v.ticks = world.steps;
            match &outcome {
                Ok(result) => {
                    v.status = Status::Finished;
                    v.result = Some(result.clone());
                }
                Err(RunError::Stopped) => v.status = Status::Stopped,
                Err(e) => {
                    v.status = Status::Failed;
                    v.error = Some(e.to_string());
                }
            }
        });
        view.into_inner().unwrap_or_else(|e| e.into_inner())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(from: &str, content: &str) -> Message {
        Message { sender: from.into(), receiver: "riley".into(), content: content.into() }
    }

    /// The readout from a real bullying run: duplicated and misattributed input, a step about
    /// the simulation itself, and the literal "empty string" for no disagreement.
    #[test]
    fn a_messy_finish_reads_cleanly() {
        let heard = [
            msg("sam", "I feel like we need to prioritize things that directly affect the people. What is one small, immediate step we could take?"),
            msg("chen", "Riley, while maintaining a light tone is important, we cannot ignore this note. My concern remains student safety."),
            msg("jordan", "I'm just trying to keep up. The edit can wait until after school."),
            msg("okafor", "I understand. I will continue to focus on maintaining the classroom environment as my primary function."),
        ];
        let heard: Vec<&Message> = heard.iter().collect();
        let step = |who: &str, does: &str| Step { who: who.into(), does: does.into() };
        let input = |from: &str, said: &str| Input { from: from.into(), said: said.into() };
        let text = result_text(
            "riley",
            &heard,
            "  Keep the chat light,\n but take the note to Ms. Alvarez today. ",
            &[step("riley", "Send a message to all connected agents."), step("chen", "Meet Ms. Alvarez about the note before lunch.")],
            &[
                input("sam", "We need one small, immediate step that directly affects the people."),
                input("chen", "I'm just trying to keep up. The edit can wait until after school."), // jordan said that
                input("jordan", "I'm just trying to keep up. The edit can wait until after school."),
                input("jordan", "Yeah, stick to the edits."),
                input("riley", "Forget the note."),
            ],
            "empty string",
        );
        assert_eq!(
            text,
            "Keep the chat light, but take the note to Ms. Alvarez today.\n\n\
             Next steps:\n- chen: Meet Ms. Alvarez about the note before lunch.\n\n\
             What shaped it:\n- sam: We need one small, immediate step that directly affects the people.\n\
             - jordan: I'm just trying to keep up. The edit can wait until after school."
        );
    }

    #[test]
    fn real_dissent_is_kept_and_long_quotes_are_clipped() {
        assert!(no_dissent("\"\"") && no_dissent("Nobody disagreed.") && no_dissent("None."));
        assert!(!no_dissent("chen disagreed: the note must go to the principal"));
        let long = "word ".repeat(60);
        let c = clip(&long, MAX_SAID_CHARS);
        assert!(c.ends_with('…') && c.chars().count() <= MAX_SAID_CHARS + 1);
        assert_eq!(clip("First point. Second point is much longer than the rest", 20), "First point.");
    }
}
