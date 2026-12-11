//! The controller: has the model design a swarm from the user's documents, then drives the world
//! with one constrained model call per active agent per tick, scores each message's sentiment,
//! and narrates every tick for the viewer. Narration never reaches the agents.

use std::collections::{BTreeSet, HashMap};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::grammar;
use crate::project::{AgentSpec, Project};
use crate::world::{Action, Event, EventKind, Turn, World};

pub const MAX_DOCUMENT_CHARS: usize = 24_000; // the planner's share of a 16k-token context
/// A safety stop; the goal must finish by the world's deadline (12 ticks) well before this.
pub const MAX_TICKS: u32 = 20;
const HISTORY: usize = 20;
const MAX_NARRATED_CHARS: usize = 600;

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

/// The goal's structured finish, as the run's result text.
fn result_text(decision: &str, who_does_what: &[Step], input: &[Input], disagreement: &str) -> String {
    let mut out = decision.trim().to_owned();
    let list = |title: &str, items: Vec<String>| {
        let items: Vec<String> = items.into_iter().filter(|i| !i.trim().is_empty()).map(|i| format!("- {}", i.trim())).collect();
        if items.is_empty() { String::new() } else { format!("\n\n{title}:\n{}", items.join("\n")) }
    };
    out += &list("Who does what", who_does_what.iter().filter(|s| !s.does.trim().is_empty()).map(|s| format!("{}: {}", s.who.trim(), s.does.trim())).collect());
    out += &list("Input", input.iter().map(|i| format!("{}: {}", i.from, i.said.trim())).collect());
    let none = ["", "empty", "none", "n/a", "no disagreement", "none."];
    if !none.contains(&disagreement.trim().to_lowercase().as_str()) {
        out += &format!("\n\nDisagreement: {}", disagreement.trim());
    }
    out
}

pub struct Controller<'m> {
    pub model: &'m dyn Model,
    sentiments: Mutex<HashMap<String, Sentiment>>,
}

impl<'m> Controller<'m> {
    pub fn new(model: &'m dyn Model) -> Self {
        Self { model, sentiments: Mutex::new(HashMap::new()) }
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
            "\n- {\"action\":\"finish\",\"decision\":\"...\",\"who_does_what\":[{\"who\":\"...\",\"does\":\"...\"}],\"input\":[{\"from\":\"<id>\",\"said\":\"...\"}],\"disagreement\":\"...\"} ends the simulation with your final decision, once every connected agent has answered (not_heard_from_yet is empty). Finish as soon as you can decide; you need not use every tick. decision: the concrete choice in one or two sentences, never a plan to decide later, gather more information or ask more questions. who_does_what: each concrete step and who takes it. disagreement: empty string if nobody disagreed. input: what each agent actually told you that shaped it (one entry per agent). disagreement: who disagreed and how. Never claim input you did not receive, and never mention the simulation, system notices or rejected decisions."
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
        let reply = self.model.complete(&system, &state.to_string(), &grammar::decision_with(turn.peers, turn.can_send, turn.can_finish, turn.can_wait), 700)?;
        let decision: DecisionJson = serde_json::from_str(&reply).map_err(|e| format!("bad decision JSON: {e}"))?;
        Ok(match decision {
            DecisionJson::Send { messages } => {
                messages.into_iter().map(|m| Action::Send { target: m.to, content: m.content }).collect()
            }
            DecisionJson::Wait => vec![Action::Wait],
            DecisionJson::Finish { decision, who_does_what, input, disagreement } => {
                vec![Action::Finish { content: result_text(&decision, &who_does_what, &input, &disagreement) }]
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
                update(&|v| {
                    v.status = Status::Failed;
                    v.error = Some(e.clone());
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
                Err(e) => {
                    v.status = Status::Failed;
                    v.error = Some(e.to_string());
                }
            }
        });
        view.into_inner().unwrap_or_else(|e| e.into_inner())
    }
}
