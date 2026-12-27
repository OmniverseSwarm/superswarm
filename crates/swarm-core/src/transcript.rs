//! A run written out for comparing runs: what each agent knew, who said what on which tick, the
//! notices and errors that steered it, and how it ended. `markdown` is for reading side by side;
//! `json` carries the whole [`RunView`] for diffing or scripts.

use serde_json::{Value, json};

use crate::{EventKind, RunView, Status};

/// Facts about how the run was made (model file, sampling, export time), as label/value pairs.
pub type Meta = [(&'static str, String)];

fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn quote(text: &str) -> String {
    text.lines().map(|l| if l.is_empty() { ">".to_owned() } else { format!("> {l}") }).collect::<Vec<_>>().join("\n")
}

pub fn json(view: &RunView, meta: &Meta) -> Value {
    let meta: serde_json::Map<String, Value> = meta.iter().map(|(k, v)| ((*k).to_owned(), json!(v))).collect();
    json!({"meta": meta, "run": view})
}

pub fn markdown(view: &RunView, meta: &Meta) -> String {
    let project = view.project.as_ref();
    let mut out = format!("# {}\n\n", project.map_or("SuperSwarm run", |p| p.name.as_str()));
    out += &format!("- **Goal:** {}\n", one_line(&view.goal));
    let status = match view.status {
        Status::Planning => "planning",
        Status::Running => "running (exported mid-run)",
        Status::Finished => "finished",
        Status::Failed => "failed",
        Status::Stopped => "stopped by the user",
    };
    out += &format!("- **Status:** {status} after {} ticks\n", view.ticks);
    for (k, v) in meta {
        out += &format!("- **{k}:** {v}\n");
    }

    if let Some(result) = &view.result {
        out += &format!("\n## Result\n\n{}\n", result.trim());
    }
    if let Some(error) = &view.error {
        out += &format!("\n## Error\n\n{}\n", error.trim());
    }

    if let Some(p) = project {
        out += &format!("\n## Cast\n\n{}\n\n", one_line(&p.description));
        for a in &p.agents {
            let lead = if a.id == p.goal { ", coordinator" } else { "" };
            out += &format!("- **{}** ({}{lead}): {}\n  - Knows at the start: {}\n", a.id, a.title, one_line(&a.role), one_line(&a.context));
        }
        let side: Vec<String> =
            p.edges.iter().filter(|(s, r)| *s != p.goal && *r != p.goal).map(|(s, r)| format!("{s} → {r}")).collect();
        out += &format!(
            "\n**Connections:** {} talks with everyone{}.\n",
            p.goal,
            if side.is_empty() { String::new() } else { format!("; also {}", side.join(", ")) }
        );
        out += &format!("\n**Opening prompt:**\n\n{}\n", quote(p.prompt.trim()));
    }

    out += "\n## Ticks\n";
    for tick in 1..=view.ticks {
        out += &format!("\n### Tick {tick}\n\n");
        if let Some(s) = view.summaries.iter().find(|s| s.tick == tick) {
            out += &format!("{}\n\n*Situation:* {}\n\n", one_line(&s.happened), one_line(&s.situation));
        }
        for e in view.events.iter().filter(|e| e.event.tick == tick) {
            let ev = &e.event;
            let peer = ev.peer.as_deref().unwrap_or("");
            let mood = e.sentiment.map_or(String::new(), |s| format!(" _({:?} {:.2})_", s.label, s.score).to_lowercase());
            out += &match ev.kind {
                // Every peer message is already listed as its send; only outside input is new.
                EventKind::Receive if peer == "user" || peer == "system" => format!("- {peer} → **{}**: {}\n", ev.agent, one_line(&ev.content)),
                EventKind::Receive => continue,
                EventKind::Send => format!("- **{}** → **{peer}**{mood}: {}\n", ev.agent, one_line(&ev.content)),
                EventKind::Wait => format!("- **{}** waited\n", ev.agent),
                EventKind::Error => format!("- ⚠ **{}** {peer}: {}\n", ev.agent, one_line(&ev.content)),
                EventKind::Finish => format!("- **{}** finished{mood}:\n\n{}\n\n", ev.agent, quote(ev.content.trim())),
            };
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Entry, Event, Project, TickSummary};

    #[test]
    fn a_run_reads_tick_by_tick() {
        let ev = |tick, agent: &str, kind, peer: &str, content: &str| Entry {
            event: Event { tick, agent: agent.into(), kind, peer: Some(peer.into()), content: content.into() },
            sentiment: None,
        };
        let view = RunView {
            goal: "Decide".into(),
            status: Status::Finished,
            project: Some(Project {
                name: "Bridge".into(),
                description: "Reopen it?".into(),
                agents: vec![
                    crate::AgentSpec { id: "warden".into(), title: "engineer".into(), role: "Decides.".into(), context: "Owns it.".into() },
                    crate::AgentSpec { id: "surveyor".into(), title: "surveyor".into(), role: "Inspects.".into(), context: "Saw cracks.".into() },
                ],
                edges: vec![("warden".into(), "surveyor".into()), ("surveyor".into(), "warden".into())],
                goal: "warden".into(),
                prompt: "Can it reopen?".into(),
            }),
            ticks: 2,
            events: vec![
                ev(1, "warden", EventKind::Receive, "user", "Can it reopen?"),
                ev(1, "warden", EventKind::Send, "surveyor", "Inspect the piers."),
                ev(2, "surveyor", EventKind::Receive, "warden", "Inspect the piers."),
                ev(2, "surveyor", EventKind::Error, "Invalid", "recipient is not a neighbor"),
                ev(2, "warden", EventKind::Finish, "", "Keep it closed.\n\nNext steps:\n- surveyor: Fence it."),
            ],
            summaries: vec![TickSummary { tick: 1, happened: "Warden asked.".into(), situation: "Waiting.".into() }],
            thinking: Default::default(),
            result: Some("Keep it closed.".into()),
            error: None,
        };
        let md = markdown(&view, &[("Model", "gemma.gguf".into())]);
        assert!(md.starts_with("# Bridge\n"));
        assert!(md.contains("- **Model:** gemma.gguf"));
        assert!(md.contains("- **warden** (engineer, coordinator): Decides."));
        assert!(md.contains("- user → **warden**: Can it reopen?"));
        assert!(md.contains("- **warden** → **surveyor**: Inspect the piers."));
        assert!(!md.contains("surveyor** → "), "peer receives are not listed twice");
        assert!(md.contains("- ⚠ **surveyor** Invalid: recipient is not a neighbor"));
        assert!(md.contains("> Next steps:\n> - surveyor: Fence it."));
        assert_eq!(json(&view, &[("Model", "g".into())])["run"]["ticks"], 2);
    }
}
