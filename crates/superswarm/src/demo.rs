//! A canned run for `--demo` and headless snapshots, so the UI can be seen without the model.

use swarm_core::{AgentSpec, Entry, Event, EventKind, Mood, Project, RunView, Sentiment, Status, TickSummary};

use crate::State;

fn agent(id: &str, title: &str, role: &str, context: &str) -> AgentSpec {
    AgentSpec { id: id.into(), title: title.into(), role: role.into(), context: context.into() }
}

pub fn run() -> RunView {
    let project = Project {
        name: "Bullying response at Westfield".into(),
        description: "A counselor coordinates the school's response to a student being bullied online and in the hallway.".into(),
        agents: vec![
            agent("alvarez", "school counselor", "Coordinates the response and decides next steps.", "Has noticed Jordan's attendance dropping."),
            agent("chen", "principal", "Responsible for policy and parent communication.", "Worried about safety and fairness."),
            agent("okafor", "teacher", "Teaches Jordan's homeroom.", "Overheard a hallway insult last week."),
            agent("sam", "bystander", "Has seen several incidents.", "Fears becoming the next target."),
            agent("riley", "student", "Popular, runs the group chat.", "Thinks it's just jokes."),
        ],
        edges: ["chen", "okafor", "sam", "riley"].iter().flat_map(|a| [("alvarez".to_string(), a.to_string()), (a.to_string(), "alvarez".to_string())]).chain([("sam".into(), "chen".into())]).collect(),
        goal: "alvarez".into(),
        prompt: "Decide how the school should respond to the bullying.".into(),
    };
    let m = |label, score| Some(Sentiment { label, score });
    let mut events = Vec::new();
    let mut push = |tick: u32, agent: &str, kind: EventKind, peer: Option<&str>, content: &str, sentiment: Option<Sentiment>| {
        events.push(Entry { event: Event { tick, agent: agent.into(), kind, peer: peer.map(Into::into), content: content.into() }, sentiment });
        if kind == EventKind::Send {
            events.push(Entry { event: Event { tick: tick + 1, agent: peer.unwrap_or_default().into(), kind: EventKind::Receive, peer: Some(agent.into()), content: content.into() }, sentiment });
        }
    };
    push(1, "alvarez", EventKind::Receive, Some("user"), "Decide how the school should respond to the bullying.", None);
    push(1, "alvarez", EventKind::Send, Some("okafor"), "What exactly did you overhear in the hallway last week?", m(Mood::Neutral, 0.9));
    push(1, "alvarez", EventKind::Send, Some("sam"), "You're not in trouble. Can you tell me what you've seen?", m(Mood::Positive, 0.7));
    push(1, "alvarez", EventKind::Send, Some("riley"), "I'd like to talk about the group chat posts about Jordan.", m(Mood::Neutral, 0.8));
    push(2, "okafor", EventKind::Send, Some("alvarez"), "Two boys called Jordan a loser by the lockers. I thought it was a one-off.", m(Mood::Negative, 0.8));
    push(2, "sam", EventKind::Send, Some("alvarez"), "They post edited photos of Jordan every day. I'm scared to say anything.", m(Mood::Negative, 0.9));
    push(2, "sam", EventKind::Send, Some("chen"), "Please don't tell anyone it was me.", m(Mood::Negative, 0.6));
    push(2, "riley", EventKind::Send, Some("alvarez"), "It's just jokes. Everyone does it.", m(Mood::Neutral, 0.6));
    push(3, "chen", EventKind::Send, Some("alvarez"), "I'll call Jordan's parents today and suspend chat access on school devices.", m(Mood::Positive, 0.6));
    push(3, "alvarez", EventKind::Send, Some("chen"), "Agreed. I'll hold a restorative meeting with Riley's group on Friday.", m(Mood::Positive, 0.8));
    push(3, "alvarez", EventKind::Error, Some("NotReady"), "you have not heard from chen yet", None);
    push(4, "alvarez", EventKind::Finish, None, "Call Jordan's parents, protect Sam's anonymity, suspend the chat on school devices, and hold a restorative meeting Friday.", m(Mood::Positive, 0.7));
    events.retain(|e| e.event.tick <= 4);
    events.sort_by_key(|e| (e.event.tick, e.event.kind != EventKind::Receive));
    let summaries = vec![
        TickSummary { tick: 1, happened: "Alvarez asked Okafor, Sam and Riley what they know.".into(), situation: "Alvarez has started gathering accounts from staff and students.".into() },
        TickSummary { tick: 2, happened: "Okafor and Sam described repeated bullying; Riley dismissed it as jokes.".into(), situation: "The bullying is ongoing and organised through Riley's group chat. Sam fears retaliation.".into() },
        TickSummary { tick: 3, happened: "Chen will call Jordan's parents; Alvarez plans a restorative meeting.".into(), situation: "Staff agree on a plan. Alvarez tried to finish before hearing back from Chen.".into() },
        TickSummary { tick: 4, happened: "Alvarez finished with a four-part plan.".into(), situation: "The school will contact parents, protect Sam, restrict the chat and hold a restorative meeting.".into() },
    ];
    RunView {
        goal: project.prompt.clone(),
        status: Status::Finished,
        project: Some(project),
        ticks: 4,
        events,
        summaries,
        thinking: Default::default(),
        result: Some(
            "Call Jordan's parents, protect Sam's anonymity, suspend the chat on school devices, and hold a restorative meeting Friday.\n\n\
             Next steps:\n- chen: Call Jordan's parents today and suspend the chat on school devices.\n- okafor: Watch the hallway between classes this week.\n\n\
             What shaped it:\n- sam: Has seen several incidents and fears becoming the next target if named.\n- okafor: Overheard a hallway insult aimed at Jordan last week.\n\n\
             Dissent: riley thinks it is just jokes and that suspending the chat is an overreaction."
                .into(),
        ),
        error: None,
    }
}

pub fn load(s: &mut State) {
    s.run = Some(run());
    s.started = true;
    s.pos = 1.6;
    s.playing = false;
    s.follow = false;
    s.time = 0.8;
    s.selected = Some("sam".into());
    crate::graph::step(s, 0.0);
    for _ in 0..240 {
        crate::graph::step(s, 1.0 / 60.0);
        s.time += 1.0 / 60.0;
    }
}

/// The demo at its last tick, where the result card shows.
pub fn result_scene(s: &mut State) {
    load(s);
    s.pos = s.ticks() as f32;
}

/// The demo as if it were still going, where the Stop button shows.
pub fn running_scene(s: &mut State) {
    load(s);
    if let Some(run) = &mut s.run {
        run.status = Status::Running;
        run.result = None;
    }
}

/// A run whose agents are still being designed.
pub fn planning_scene(s: &mut State) {
    s.started = true;
}

pub fn setup_scene(s: &mut State) {
    s.goal = rune::TextEdit::new("Decide how the school should respond to the bullying.");
    s.docs.push(crate::Doc { name: "bullying.md".into(), text: "x".repeat(4200) });
}

/// More text than the planner reads, where the warning shows.
pub fn long_scene(s: &mut State) {
    setup_scene(s);
    s.docs.push(crate::Doc { name: "district_report.md".into(), text: "x".repeat(27_000) });
}

pub fn download_scene(s: &mut State) {
    setup_scene(s);
    s.requests = Some(std::sync::mpsc::channel().0);
    s.model = crate::engine::ModelStatus::Downloading { done: 1_120_000_000, total: crate::engine::MODEL_BYTES };
}

pub fn missing_scene(s: &mut State) {
    setup_scene(s);
    s.requests = Some(std::sync::mpsc::channel().0);
    s.model = crate::engine::ModelStatus::Missing;
}
