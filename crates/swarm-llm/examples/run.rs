//! Run a whole swarm headless and print it:
//! `cargo run --release -p swarm-llm --features cuda --example run -- <scenario.md> "<goal>"`
use std::time::Instant;

use swarm_core::{Controller, EventKind, Status};
use swarm_llm::Gemma;

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let doc = std::fs::read_to_string(args.next().expect("scenario path"))?;
    let goal = args.next().unwrap_or_else(|| "Simulate how the people involved handle this situation.".into());
    let gemma = Gemma::load("models/gemma-4-E2B-it-Q4_0.gguf".as_ref())?;
    let t = Instant::now();
    let printed = std::sync::Mutex::new((0usize, 0usize, false));
    let view = Controller::new(&gemma).execute(&goal, &doc, &|v| {
        let mut p = printed.lock().unwrap();
        if !p.2 && let Some(project) = &v.project {
            p.2 = true;
            println!("[{:>5.1}s] swarm {:?}, goal {}", t.elapsed().as_secs_f32(), project.name, project.goal);
            for a in &project.agents {
                println!("    {} ({}): {}", a.id, a.title, a.context.chars().take(110).collect::<String>());
            }
            println!("    edges {:?}", project.edges);
        }
        for e in &v.events[p.0..] {
            if e.event.kind == EventKind::Receive {
                continue;
            }
            let mood = e.sentiment.map_or(String::new(), |s| format!(" [{:?} {:.2}]", s.label, s.score));
            println!("[{:>5.1}s] t{} {} {:?} {}{mood}: {}", t.elapsed().as_secs_f32(), e.event.tick, e.event.agent, e.event.kind,
                e.event.peer.clone().unwrap_or_default(), e.event.content.chars().take(160).collect::<String>());
        }
        p.0 = v.events.len();
        for s in &v.summaries[p.1..] {
            println!("    ~ tick {}: {}", s.tick, s.happened);
        }
        p.1 = v.summaries.len();
    });
    println!("\n{:?} after {} ticks in {:.0}s", view.status, view.ticks, t.elapsed().as_secs_f32());
    match view.status {
        Status::Finished => println!("RESULT: {}", view.result.unwrap_or_default()),
        _ => println!("ERROR: {}", view.error.unwrap_or_default()),
    }
    Ok(())
}
