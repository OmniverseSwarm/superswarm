//! Where does generation time go? Times the same decision prompt three ways:
//! no grammar, the grammar applied to the whole vocabulary first (what swarm-llm does), and
//! llama.cpp's fast path (sample freely, check that one token against the grammar, and only
//! resample under the grammar when it is rejected).
//! `cargo run --release -p swarm-llm --features cuda --example decode_speed`
use std::collections::BTreeSet;
use std::num::NonZeroU32;
use std::time::Instant;

use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::data::LlamaTokenData;
use llama_cpp_2::token::data_array::LlamaTokenDataArray;

fn main() -> anyhow::Result<()> {
    llama_cpp_2::send_logs_to_tracing(llama_cpp_2::LogOptions::default().with_logs_enabled(false));
    let backend = LlamaBackend::init()?;
    let model = LlamaModel::load_from_file(&backend, "models/gemma-4-E2B-it-Q4_0.gguf", &LlamaModelParams::default().with_n_gpu_layers(999))?;
    let mut ctx = model.new_context(&backend, LlamaContextParams::default().with_n_ctx(NonZeroU32::new(8192)).with_n_batch(2048))?;
    println!("vocabulary: {} tokens", model.n_vocab());

    let peers: BTreeSet<String> = ["counselor", "teacher", "nurse"].map(String::from).into();
    let grammar = swarm_core::grammar::decision(&peers, true, true);
    let prompt = swarm_llm::prompt(
        "You are principal_chen, a school principal. Reply with one JSON decision. Send a detailed message (about 80 words) to each of counselor, teacher and nurse.",
        r#"{"new_messages":[{"sender":"user","content":"A student reported being bullied in the cafeteria. Find out what happened."}]}"#,
    );
    let tokens = model.vocab().tokenize(prompt.as_bytes(), true, true);

    for mode in ["no grammar", "grammar first (current)", "fast path", "no grammar", "grammar first (current)", "fast path"] {
        ctx.clear_kv_cache();
        let mut batch = LlamaBatch::new(2048, 1);
        for (i, &t) in tokens.iter().enumerate() {
            batch.add(t, i as i32, &[0], i == tokens.len() - 1)?;
        }
        ctx.decode(&mut batch)?;
        let base = || [LlamaSampler::top_k(64), LlamaSampler::top_p(0.95, 1), LlamaSampler::temp(0.7), LlamaSampler::dist(42)];
        let mut free = LlamaSampler::chain_simple(base());
        let mut gram = LlamaSampler::grammar(&model, &grammar, "root").map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let mut constrained = LlamaSampler::chain_simple(
            std::iter::once(LlamaSampler::grammar(&model, &grammar, "root").map_err(|e| anyhow::anyhow!("{e:?}"))?).chain(base()),
        );
        let (mut n, mut resampled, mut pos) = (0, 0, tokens.len() as i32);
        let t = Instant::now();
        while n < 400 {
            let token = match mode {
                "no grammar" => free.sample(&ctx, -1),
                "grammar first (current)" => constrained.sample(&ctx, -1),
                _ => {
                    let token = free.sample(&ctx, -1);
                    let mut one = LlamaTokenDataArray::new(vec![LlamaTokenData::new(token, 0.0, 0.0)], false);
                    gram.apply(&mut one);
                    if one.data[0].logit().is_finite() {
                        gram.accept(token);
                        token
                    } else {
                        resampled += 1;
                        let mut all = ctx.token_data_array_ith(-1);
                        gram.apply(&mut all);
                        let mut rest = LlamaSampler::chain_simple(base());
                        rest.apply(&mut all);
                        let token = all.selected_token().expect("a token");
                        gram.accept(token);
                        token
                    }
                }
            };
            if model.vocab().is_eog(token) {
                break;
            }
            batch.clear();
            batch.add(token, pos, &[0], true)?;
            ctx.decode(&mut batch)?;
            pos += 1;
            n += 1;
        }
        let secs = t.elapsed().as_secs_f64();
        println!("{mode:<26} {n:>4} tokens in {secs:5.2}s = {:6.1} tok/s  (resampled {resampled})", n as f64 / secs);
    }
    Ok(())
}
