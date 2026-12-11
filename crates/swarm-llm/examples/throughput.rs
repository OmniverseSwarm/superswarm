//! How long does a tick take when k agents decide at once? Sends k concurrent decision requests
//! (as `World::tick` does) and reports wall time and aggregate generation speed.
//! `cargo run --release -p swarm-llm --features cuda --example throughput`
use std::collections::BTreeSet;
use std::time::Instant;

use swarm_core::{Model, grammar};
use swarm_llm::Gemma;

fn main() -> anyhow::Result<()> {
    let gemma = Gemma::load("models/gemma-4-E2B-it-Q4_0.gguf".as_ref())?;
    let peers: BTreeSet<String> = ["counselor", "teacher", "nurse"].map(String::from).into();
    let g = grammar::decision(&peers, false, true);
    let system = "You are an agent in a school simulation. Reply with one JSON decision. Send a detailed message (about 60 words) to each of counselor, teacher and nurse.";
    // warm up
    gemma.complete(system, "{\"new_messages\":[]}", &g, 400).map_err(anyhow::Error::msg)?;
    for k in [1, 2, 4, 8] {
        let before = swarm_llm::stats();
        let t = Instant::now();
        let replies: Vec<Result<String, String>> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..k)
                .map(|i| {
                    let (gemma, g) = (&gemma, &g);
                    let user = format!(
                        r#"{{"new_messages":[{{"sender":"user","content":"Agent {i}: a student reported being bullied near locker {}. Find out what happened."}}]}}"#,
                        100 + i
                    );
                    s.spawn(move || gemma.complete(system, &user, g, 600))
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let secs = t.elapsed().as_secs_f64();
        let ok = replies.iter().filter(|r| r.as_ref().is_ok_and(|s| serde_json::from_str::<serde_json::Value>(s).is_ok())).count();
        let after = swarm_llm::stats();
        let generated = after.generated_tokens - before.generated_tokens;
        println!(
            "{k} agents: {secs:5.2}s wall, {generated:4} tokens generated = {:6.1} tok/s aggregate, {ok}/{k} valid JSON",
            generated as f64 / secs
        );
    }
    Ok(())
}
