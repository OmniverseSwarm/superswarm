use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};
use swarm_core::{Controller, EventKind, Model, Mood, Status};

/// Plays the bridge scenario: designs a two-agent swarm, then the warden asks and finishes.
#[derive(Default)]
struct Fake {
    plans: Mutex<Vec<Value>>,
    calls: Mutex<Vec<(String, String, String)>>, // (system, user, grammar)
}

fn plan() -> Value {
    json!({
        "name": "Bridge review",
        "description": "Assess the bridge before reopening it.",
        "agents": [
            {"id": "warden", "title": "lead engineer", "role": "Coordinate and decide.", "context": "Goal owner."},
            {"id": "surveyor", "title": "field surveyor", "role": "Inspect and report to warden.", "context": "The bridge is unstable."}
        ],
        "edges": [["surveyor", "nobody"]],
        "prompt": "Can the bridge reopen?"
    })
}

impl Model for Fake {
    fn complete(&self, system: &str, user: &str, grammar: &str, _: u32) -> Result<String, String> {
        self.calls.lock().unwrap().push((system.into(), user.into(), grammar.into()));
        if system.starts_with("You design") {
            let mut plans = self.plans.lock().unwrap();
            return Ok(if plans.len() > 1 { plans.remove(0) } else { plans[0].clone() }.to_string());
        }
        if system.starts_with("You narrate") {
            let tick = serde_json::from_str::<Value>(user).unwrap()["tick"].clone();
            return Ok(json!({"happened": format!("Tick {tick} happened."), "situation": format!("State after tick {tick}.")}).to_string());
        }
        let state: Value = serde_json::from_str(user).unwrap();
        let last = state["new_messages"].as_array().unwrap().iter().filter(|m| m["sender"] != "system").last().unwrap().clone();
        Ok(if system.starts_with("You are surveyor") {
            json!({"action": "send", "messages": [{"to": "warden", "content": "Cracks in two piers."}]})
        } else if last["sender"] == "user" {
            json!({"action": "send", "messages": [{"to": "surveyor", "content": "Inspect the piers."}]})
        } else {
            json!({"action": "finish", "decision": format!("Keep it closed: {}", last["content"].as_str().unwrap()), "who_does_what": [], "input": [], "disagreement": ""})
        }
        .to_string())
    }

    fn choose(&self, _: &str, user: &str, _: &[&str]) -> Result<Vec<f32>, String> {
        Ok(if user.contains("Cracks") { vec![0.05, 0.15, 0.8] } else { vec![0.1, 0.8, 0.1] })
    }
}

fn fake() -> Fake {
    Fake { plans: Mutex::new(vec![plan()]), ..Default::default() }
}

#[test]
fn designs_runs_scores_and_narrates_the_swarm() {
    let model = fake();
    let updates = Mutex::new(0);
    let view = Controller::new(&model).execute("Decide whether to reopen", "# notes\nThe bridge is unstable.", &|_| {
        *updates.lock().unwrap() += 1;
    });

    assert_eq!(view.status, Status::Finished, "{:?}", view.error);
    assert_eq!(view.result.as_deref(), Some("Keep it closed: Cracks in two piers."));
    let project = view.project.as_ref().unwrap();
    assert_eq!(project.goal, "warden", "the first agent coordinates");
    let edges: Vec<(&str, &str)> = project.edges.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
    assert_eq!(edges, [("warden", "surveyor"), ("surveyor", "warden")], "unknown ids dropped, goal linked both ways");
    assert!(view.thinking.is_empty());
    assert!(*updates.lock().unwrap() > 5, "the UI hears about every step");

    // sends and their receives carry the sender's sentiment; the user's prompt is unscored
    let mood = |agent: &str, kind: EventKind| {
        view.events.iter().find(|e| e.event.agent == agent && e.event.kind == kind && e.event.peer.as_deref() != Some("user")).unwrap().sentiment
    };
    assert_eq!(mood("surveyor", EventKind::Send).unwrap().label, Mood::Negative);
    assert_eq!(mood("warden", EventKind::Receive).unwrap().label, Mood::Negative);
    assert_eq!(mood("warden", EventKind::Send).unwrap().label, Mood::Neutral);

    // one summary per tick, chained, never shown to agents
    assert_eq!(view.summaries.iter().map(|s| s.tick).collect::<Vec<_>>(), (1..=view.ticks).collect::<Vec<_>>());
    let calls = model.calls.lock().unwrap();
    assert!(calls.iter().filter(|c| c.0.starts_with("You are")).all(|c| !c.1.contains("State after tick")));
}

#[test]
fn decision_grammar_lists_only_neighbors_and_finish_only_for_the_goal() {
    let model = fake();
    Controller::new(&model).execute("Decide", "notes", &|_| {});
    let calls = model.calls.lock().unwrap();
    let grammar_for = |who: &str| calls.iter().find(|c| c.0.starts_with(&format!("You are {who}"))).unwrap().2.clone();
    let surveyor = grammar_for("surveyor");
    assert!(surveyor.contains(r#"peer ::= "\"warden\"""#));
    assert!(!surveyor.contains("finish"));
    assert!(grammar_for("warden").contains("finish ::="));
}

#[test]
fn an_invalid_design_is_retried_with_the_error_then_fails_clearly() {
    let bad = {
        let mut p = plan();
        p["agents"][1]["id"] = json!("warden");
        p
    };
    let model = Fake { plans: Mutex::new(vec![bad.clone(), plan()]), ..Default::default() };
    assert_eq!(Controller::new(&model).execute("Decide", "notes", &|_| {}).status, Status::Finished);
    let retry = &model.calls.lock().unwrap()[1].1;
    assert!(retry.contains("Your previous design was invalid: duplicate agent id \"warden\""));

    let model = Fake { plans: Mutex::new(vec![bad]), ..Default::default() };
    let view = Controller::new(&model).execute("Decide", "notes", &|_| {});
    assert_eq!(view.status, Status::Failed);
    assert!(view.error.unwrap().contains("duplicate agent id"));
}

/// Sets `stop` during the model call whose system prompt starts with `at`, then fails that call,
/// as swarm-llm does when its flag is set.
struct StopsAt {
    inner: Fake,
    at: &'static str,
    stop: Arc<AtomicBool>,
}

impl Model for StopsAt {
    fn complete(&self, system: &str, user: &str, grammar: &str, max_tokens: u32) -> Result<String, String> {
        if system.starts_with(self.at) {
            self.stop.store(true, Ordering::Relaxed);
        }
        if self.stop.load(Ordering::Relaxed) { Err("stopped".into()) } else { self.inner.complete(system, user, grammar, max_tokens) }
    }

    fn choose(&self, system: &str, user: &str, labels: &[&str]) -> Result<Vec<f32>, String> {
        self.inner.choose(system, user, labels)
    }
}

#[test]
fn stopping_mid_tick_keeps_the_finished_ticks_only() {
    let stop = Arc::new(AtomicBool::new(false));
    let model = StopsAt { inner: fake(), at: "You are surveyor", stop: stop.clone() }; // tick 2
    let view = Controller::new(&model).with_stop(stop).execute("Decide", "notes", &|_| {});
    assert_eq!(view.status, Status::Stopped);
    assert_eq!((view.error, view.result), (None, None));
    assert_eq!(view.ticks, 1);
    assert!(view.thinking.is_empty());
    assert!(view.events.iter().any(|e| e.event.kind == EventKind::Send));
    assert!(view.events.iter().all(|e| e.event.tick == 1 && e.event.kind != EventKind::Error), "the dropped tick leaves no trace");
}

#[test]
fn stopping_while_planning_is_not_a_failure() {
    let stop = Arc::new(AtomicBool::new(false));
    let model = StopsAt { inner: fake(), at: "You design", stop: stop.clone() };
    let view = Controller::new(&model).with_stop(stop).execute("Decide", "notes", &|_| {});
    assert_eq!(view.status, Status::Stopped);
    assert_eq!(view.error, None);
    assert!(view.project.is_none() && model.inner.calls.lock().unwrap().is_empty());
}

#[test]
fn ids_the_engine_uses_itself_are_sent_back_to_the_planner() {
    for id in ["system", "user"] {
        let mut bad = plan();
        bad["agents"][1]["id"] = json!(id);
        let model = Fake { plans: Mutex::new(vec![bad, plan()]), ..Default::default() };
        assert_eq!(Controller::new(&model).execute("Decide", "notes", &|_| {}).status, Status::Finished);
        let retry = &model.calls.lock().unwrap()[1].1;
        assert!(retry.contains(&format!("agent id \"{id}\" is reserved")), "{retry}");
    }
}

/// Fails every decision, recording the token limit each agent was given.
struct Limits {
    plan: Value,
    seen: Mutex<Vec<(String, u32)>>,
}

impl Model for Limits {
    fn complete(&self, system: &str, _: &str, _: &str, max_tokens: u32) -> Result<String, String> {
        if system.starts_with("You design") {
            return Ok(self.plan.to_string());
        }
        self.seen.lock().unwrap().push((system.into(), max_tokens));
        Err("no reply".into())
    }

    fn choose(&self, _: &str, _: &str, _: &[&str]) -> Result<Vec<f32>, String> {
        Err("no reply".into())
    }
}

#[test]
fn the_reply_limit_fits_a_message_to_every_neighbor() {
    let limit = |others: usize| {
        let mut plan = plan();
        let agents = plan["agents"].as_array_mut().unwrap();
        agents.truncate(1);
        agents.extend((0..others).map(|i| json!({"id": format!("surveyor{i}"), "title": "surveyor", "role": "Inspect.", "context": "Saw cracks."})));
        let model = Limits { plan, seen: Mutex::default() };
        Controller::new(&model).execute("Decide", "notes", &|_| {});
        let seen = model.seen.into_inner().unwrap();
        seen.iter().find(|(system, _)| system.starts_with("You are warden")).unwrap().1
    };
    assert_eq!(limit(1), 700);
    assert_eq!(limit(7), 1050);
}
