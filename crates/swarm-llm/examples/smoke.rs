//! Load Gemma and exercise every kind of call the app makes:
//! `cargo run --release -p swarm-llm --features cuda --example smoke`
use std::collections::BTreeSet;
use std::time::Instant;

use swarm_core::{Model, grammar};
use swarm_llm::Gemma;

fn main() -> anyhow::Result<()> {
    let path = std::env::args().nth(1).unwrap_or_else(|| "models/gemma-4-E2B-it-Q4_0.gguf".into());
    let t = Instant::now();
    let gemma = Gemma::load(path.as_ref())?;
    println!("loaded in {:.1}s", t.elapsed().as_secs_f32());

    let peers: BTreeSet<String> = ["counselor", "teacher"].map(String::from).into();
    let system = "You are principal_chen, a school principal. Each turn you reply with one JSON decision.\n\
        - {\"action\":\"send\",\"messages\":[{\"to\":\"<id>\",\"content\":\"...\"}]} sends one message to each listed agent.\n\
        - {\"action\":\"wait\"} does nothing.\n- {\"action\":\"finish\",\"result\":\"...\"} ends with your final result.";
    let user = r#"{"connected_agents":["counselor","teacher"],"recent_history":[],"new_messages":[{"sender":"user","receiver":"principal_chen","content":"A student reported being bullied in the cafeteria. Find out what happened and decide on next steps."}]}"#;
    for _ in 0..2 {
        let t = Instant::now();
        let reply = gemma.complete(system, user, &grammar::decision(&peers, true, true), 700).map_err(anyhow::Error::msg)?;
        let v: serde_json::Value = serde_json::from_str(&reply)?;
        println!("decision {:.1}s: {v}", t.elapsed().as_secs_f32());
    }

    let t = Instant::now();
    let reply = gemma
        .complete(
            "You narrate a simulation. Reply with JSON: happened (one sentence), situation (two sentences).",
            r#"{"tick":1,"events":[{"agent":"principal_chen","kind":"send","to":"counselor","content":"Please talk to Maya today."}]}"#,
            &grammar::summary(),
            400,
        )
        .map_err(anyhow::Error::msg)?;
    println!("summary {:.1}s: {}", t.elapsed().as_secs_f32(), serde_json::from_str::<serde_json::Value>(&reply)?);

    let t = Instant::now();
    let reply = gemma
        .complete(
            "You design multi-agent simulations. Reply with the swarm as JSON: 3 to 4 agents with short lowercase ids, a title, role and context each; edges as [sender, receiver] pairs connecting the goal agent both ways to every agent; goal is the coordinating agent's id; prompt is its opening message.",
            r#"{"goal":"Decide whether to recall a faulty batch of bike helmets","documents":"QA found cracked shells in 3 of 200 helmets from batch 7. Sales already shipped 4,000 units. Legal warns of liability. The CEO wants a decision by Friday."}"#,
            &grammar::plan(),
            3000,
        )
        .map_err(anyhow::Error::msg)?;
    let plan: serde_json::Value = serde_json::from_str(&reply)?;
    println!("plan {:.1}s:\n{}", t.elapsed().as_secs_f32(), serde_json::to_string_pretty(&plan)?);

    let labels = ["positive", "neutral", "negative"];
    let system = "Classify the tone of the message as positive, neutral or negative. Answer with one word.";
    for text in [
        "Great news, Maya is doing much better and thanked everyone for the support!",
        "The meeting is at 3pm in room 204.",
        "This is unacceptable. Nobody told me and now the whole team is furious.",
        "I can't believe they ignored the cracks. People could get hurt.",
        "Sales shipped 4,000 units of batch 7 last week.",
    ] {
        let t = Instant::now();
        let p = gemma.choose(system, text, &labels).map_err(anyhow::Error::msg)?;
        println!("sentiment {:>4.0}ms {:?} <- {text}", t.elapsed().as_secs_f32() * 1000.0, p.iter().map(|x| (x * 100.0).round() / 100.0).collect::<Vec<_>>());
    }
    Ok(())
}
