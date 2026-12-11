//! Benchmark the swarm against real events with known outcomes.
//!
//! `cargo run --release -p swarm-llm --features cuda --example bench -- [runs] [event-id ...]`
//!
//! Each `bench/events/*.md` holds a briefing written as of a date before the outcome, plus a
//! multiple-choice question and the real answer. For each event this runs:
//! - `memory`: Gemma alone with no briefing (did it memorize the outcome?)
//! - `direct`: Gemma with the briefing, scored from its answer-letter probabilities
//! - `reasoned`: one call with the briefing that reasons, then answers (`runs` samples)
//! - `swarm`: the full multi-agent simulation (`runs` samples)
//!
//! One JSON line per measurement goes to `bench/results/<unix time>.jsonl`.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write as _;
use std::time::Instant;

use serde_json::{Value, json};
use swarm_core::{Controller, EventKind, Model, RunView};
use swarm_llm::Gemma;

const LETTERS: [&str; 4] = ["A", "B", "C", "D"];

struct Event {
    id: String,
    cutoff: String,
    question: String,
    options: Vec<String>,
    answer: usize,
    briefing: String,
}

fn parse(text: &str) -> Event {
    let rest = text.strip_prefix("---\n").expect("front matter");
    let (front, briefing) = rest.split_once("\n---\n").expect("front matter end");
    let field: BTreeMap<&str, &str> = front.lines().filter_map(|l| l.split_once(": ")).collect();
    Event {
        id: field["id"].into(),
        cutoff: field["cutoff"].into(),
        question: field["question"].into(),
        options: LETTERS.iter().map(|l| field[l].to_string()).collect(),
        answer: LETTERS.iter().position(|l| *l == field["answer"]).expect("answer letter"),
        briefing: briefing.trim().into(),
    }
}

fn mcq(e: &Event) -> String {
    let opts: Vec<String> = LETTERS.iter().zip(&e.options).map(|(l, o)| format!("{l}) {o}")).collect();
    format!("{}\n{}", e.question, opts.join("\n"))
}

fn argmax(p: &[f32]) -> usize {
    p.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i)
}

fn words(s: &str) -> BTreeSet<String> {
    s.split(|c: char| !c.is_alphanumeric()).filter(|w| w.len() > 2).map(str::to_lowercase).collect()
}

fn jaccard(a: &BTreeSet<String>, b: &BTreeSet<String>) -> f32 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    a.intersection(b).count() as f32 / a.union(b).count() as f32
}

/// Figures with at least two digits ("5.25", "42", "1,048"), commas removed.
fn figures(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in s.chars().chain([' ']) {
        if c.is_ascii_digit() || (!cur.is_empty() && (c == '.' || c == ',')) {
            cur.push(c);
        } else if !cur.is_empty() {
            let f: String = cur.trim_end_matches(['.', ',']).replace(',', "");
            if f.chars().filter(char::is_ascii_digit).count() >= 2 {
                out.push(f);
            }
            cur.clear();
        }
    }
    out
}

const ACKS: [&str; 10] =
    ["acknowledged", "understood", "thank you", "thanks", "noted", "will keep you", "keep me updated", "keep me informed", "got it", "i agree"];

/// How the conversation went, from the run's events.
fn process(view: &RunView, briefing: &str) -> Value {
    let sends: Vec<_> = view.events.iter().filter(|e| e.event.kind == EventKind::Send).collect();
    let brief = briefing.replace(',', "");
    let (mut echoes, mut acks, mut figs, mut grounded, mut with_fig) = (0, 0, 0, 0, 0);
    for (i, s) in sends.iter().enumerate() {
        let w = words(&s.event.content);
        // repeats something the sender received, or something already said by anyone
        let received = view.events.iter().filter(|e| {
            e.event.kind == EventKind::Receive && e.event.agent == s.event.agent && e.event.tick <= s.event.tick
        });
        let earlier = sends[..i].iter().map(|e| &e.event);
        if received.map(|e| &e.event).chain(earlier).any(|e| jaccard(&w, &words(&e.content)) >= 0.6) {
            echoes += 1;
        }
        let lower = s.event.content.to_lowercase();
        if s.event.content.split_whitespace().count() <= 45 && ACKS.iter().any(|a| lower.contains(a)) {
            acks += 1;
        }
        let f = figures(&s.event.content);
        if !f.is_empty() {
            with_fig += 1;
        }
        figs += f.len();
        grounded += f.iter().filter(|x| brief.contains(x.as_str())).count();
    }
    let n = sends.len().max(1) as f32;
    let count = |k: EventKind| view.events.iter().filter(|e| e.event.kind == k).count();
    let agents = view.project.as_ref().map_or(0, |p| p.agents.len());
    json!({
        "agents": agents,
        "ticks": view.ticks,
        "sends": sends.len(),
        "waits": count(EventKind::Wait),
        "errors": count(EventKind::Error),
        "echo_rate": echoes as f32 / n,
        "ack_rate": acks as f32 / n,
        "evidence_rate": with_fig as f32 / n,
        "figures": figs,
        "ungrounded_figures": figs - grounded,
        "summaries": view.summaries.len(),
    })
}

fn stats_delta(before: swarm_llm::Stats) -> Value {
    let a = swarm_llm::stats();
    json!({
        "calls": a.calls - before.calls,
        "prompt_tokens": a.prompt_tokens - before.prompt_tokens,
        "generated_tokens": a.generated_tokens - before.generated_tokens,
        "prefill_secs": a.prefill_secs - before.prefill_secs,
        "decode_secs": a.decode_secs - before.decode_secs,
    })
}

const PICK: &str = "You read a forecast and report which option it chose. Answer with the option letter only.";
const ANSWER: &str = "You are a careful forecaster. Read the briefing, think about what the people involved are likely to do, and answer the question. Reply with JSON: reasoning (under 150 words), then answer (the option letter).";
const REASONED_GRAMMAR: &str = r#"root ::= "{" ws "\"reasoning\"" ws ":" ws string ws "," ws "\"answer\"" ws ":" ws ("\"A\"" | "\"B\"" | "\"C\"" | "\"D\"") ws "}"
ws ::= "" | " " | "\n" [ ]{0,8}
string ::= "\"" char* "\""
char ::= [^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F])
"#;

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1).peekable();
    let runs: usize = args.next_if(|a| a.parse::<usize>().is_ok()).map_or(3, |a| a.parse().unwrap());
    let only: Vec<String> = args.collect();
    let mut events: Vec<Event> = std::fs::read_dir("bench/events")?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "md"))
        .map(|p| parse(&std::fs::read_to_string(p).unwrap()))
        .filter(|e| only.is_empty() || only.contains(&e.id))
        .collect();
    events.sort_by(|a, b| a.id.cmp(&b.id));

    std::fs::create_dir_all("bench/results")?;
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
    let path = format!("bench/results/{stamp}.jsonl");
    let mut out = std::fs::File::create(&path)?;
    let mut emit = |v: Value| {
        writeln!(out, "{v}").unwrap();
        out.flush().unwrap();
    };
    println!("writing {path}; {} events, {runs} runs each", events.len());

    let gemma = Gemma::load("models/gemma-4-E2B-it-Q4_0.gguf".as_ref())?;
    let ctl = Controller::new(&gemma);
    let all = Instant::now();
    for e in &events {
        let q = mcq(e);
        let base = json!({"event": e.id, "cutoff": e.cutoff, "answer": LETTERS[e.answer]});
        let tag = |v: Value| {
            let mut b = base.clone();
            b.as_object_mut().unwrap().extend(v.as_object().unwrap().clone());
            b
        };

        let system = "Answer the multiple-choice question about a real event with the option letter only.";
        let p = gemma.choose(system, &q, &LETTERS).map_err(anyhow::Error::msg)?;
        emit(tag(json!({"condition": "memory", "pick": LETTERS[argmax(&p)], "correct": argmax(&p) == e.answer, "p_correct": p[e.answer], "probs": p})));
        let p = gemma.choose(system, &format!("Briefing:\n{}\n\nQuestion:\n{q}", e.briefing), &LETTERS).map_err(anyhow::Error::msg)?;
        emit(tag(json!({"condition": "direct", "pick": LETTERS[argmax(&p)], "correct": argmax(&p) == e.answer, "p_correct": p[e.answer], "probs": p})));

        for run in 0..runs {
            let before = swarm_llm::stats();
            let t = Instant::now();
            let reply = gemma.complete(ANSWER, &format!("Briefing:\n{}\n\nQuestion:\n{q}", e.briefing), REASONED_GRAMMAR, 900);
            let (pick, reasoning) = match reply.as_deref().map(serde_json::from_str::<Value>) {
                Ok(Ok(v)) => (v["answer"].as_str().unwrap_or("?").to_string(), v["reasoning"].as_str().unwrap_or("").to_string()),
                other => ("?".into(), format!("{other:?}")),
            };
            emit(tag(json!({"condition": "reasoned", "run": run, "pick": pick, "correct": pick == LETTERS[e.answer],
                "secs": t.elapsed().as_secs_f32(), "cost": stats_delta(before), "reasoning": reasoning})));
        }

        let goal = format!(
            "Forecast this real situation as the people involved would actually handle it.\n{q}\nThe final result must name the single most likely option letter (A, B, C or D) and explain why."
        );
        for run in 0..runs {
            let before = swarm_llm::stats();
            let t = Instant::now();
            let view = ctl.execute(&goal, &e.briefing, &|_| {});
            let secs = t.elapsed().as_secs_f32();
            let cost = stats_delta(before);
            let (pick, p_correct) = match &view.result {
                Some(result) => {
                    let p = gemma.choose(PICK, &format!("Options:\n{q}\n\nForecast:\n{result}"), &LETTERS).map_err(anyhow::Error::msg)?;
                    (LETTERS[argmax(&p)].to_string(), p[e.answer])
                }
                None => ("?".into(), 0.0),
            };
            println!(
                "[{:>6.0}s] {} swarm {run}: {:?} pick {pick} (answer {}) in {:.0}s, {} ticks",
                all.elapsed().as_secs_f32(), e.id, view.status, LETTERS[e.answer], secs, view.ticks
            );
            emit(tag(json!({"condition": "swarm", "run": run, "pick": pick, "correct": pick == LETTERS[e.answer], "p_correct": p_correct,
                "status": view.status, "error": view.error, "secs": secs, "cost": cost, "process": process(&view, &e.briefing),
                "result": view.result, "agents": view.project.as_ref().map(|p| p.agents.iter().map(|a| json!({"id": a.id, "title": a.title})).collect::<Vec<_>>()),
                "goal_agent": view.project.as_ref().map(|p| p.goal.clone()),
                "transcript": view.events.iter().filter(|x| x.event.kind != EventKind::Receive).map(|x| json!([x.event.tick, x.event.agent, x.event.kind, x.event.peer, x.event.content])).collect::<Vec<_>>()})));
        }
    }
    println!("done in {:.0}s -> {path}", all.elapsed().as_secs_f32());
    Ok(())
}
