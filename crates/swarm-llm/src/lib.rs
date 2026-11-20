//! Local Gemma inference with llama.cpp (llama-cpp-2), implementing swarm-core's `Model`.
//!
//! A llama.cpp context borrows its model, so both live on one engine thread that owns them for
//! the app's lifetime; `Gemma` sends it requests over a channel. That also queues GPU work when
//! several agents decide in the same tick.

use std::num::NonZeroU32;
use std::path::Path;
use std::sync::mpsc;
use std::sync::Mutex;

use anyhow::{Context as _, anyhow};
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;
use swarm_core::Model;

const N_CTX: u32 = 16_384;
const N_BATCH: u32 = 2_048;

enum Request {
    Complete { system: String, user: String, grammar: String, max_tokens: u32, reply: mpsc::Sender<Result<String, String>> },
    Choose { system: String, user: String, labels: Vec<String>, reply: mpsc::Sender<Result<Vec<f32>, String>> },
}

/// Gemma 4's turn format, from the chat template in the GGUF (no thinking channel).
pub fn prompt(system: &str, user: &str) -> String {
    format!("<|turn>system\n{}<turn|>\n<|turn>user\n{}<turn|>\n<|turn>model\n", system.trim(), user.trim())
}

pub struct Gemma {
    requests: Mutex<Option<mpsc::Sender<Request>>>,
    engine: Option<std::thread::JoinHandle<()>>,
}

impl Drop for Gemma {
    /// Free the model on its own thread before the process exits; CUDA's teardown at exit
    /// aborts if a context is still alive.
    fn drop(&mut self) {
        if let Ok(mut requests) = self.requests.lock() {
            requests.take();
        }
        if let Some(engine) = self.engine.take() {
            let _ = engine.join();
        }
    }
}

impl Gemma {
    /// Load the GGUF on a new engine thread; returns once the model is ready (or failed).
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let path = path.to_owned();
        let (requests, inbox) = mpsc::channel::<Request>();
        let (ready, loaded) = mpsc::channel::<Result<(), String>>();
        let engine = std::thread::Builder::new()
            .name("gemma".into())
            .spawn(move || {
                llama_cpp_2::send_logs_to_tracing(llama_cpp_2::LogOptions::default().with_logs_enabled(false));
                let setup = || -> anyhow::Result<(LlamaBackend, LlamaModel)> {
                    let backend = LlamaBackend::init()?;
                    let params = LlamaModelParams::default().with_n_gpu_layers(999); // all layers when built with `cuda`
                    let model = LlamaModel::load_from_file(&backend, &path, &params)
                        .with_context(|| format!("loading {}", path.display()))?;
                    Ok((backend, model))
                };
                let (backend, model) = match setup() {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = ready.send(Err(format!("{e:#}")));
                        return;
                    }
                };
                let params = LlamaContextParams::default()
                    .with_n_ctx(NonZeroU32::new(N_CTX))
                    .with_n_batch(N_BATCH)
                    .with_n_ubatch(512);
                let mut ctx = match model.new_context(&backend, params) {
                    Ok(c) => c,
                    Err(e) => {
                        let _ = ready.send(Err(format!("creating context: {e}")));
                        return;
                    }
                };
                let _ = ready.send(Ok(()));
                for request in inbox {
                    match request {
                        Request::Complete { system, user, grammar, max_tokens, reply } => {
                            let _ = reply.send(complete(&model, &mut ctx, &system, &user, &grammar, max_tokens).map_err(|e| format!("{e:#}")));
                        }
                        Request::Choose { system, user, labels, reply } => {
                            let _ = reply.send(choose(&model, &mut ctx, &system, &user, &labels).map_err(|e| format!("{e:#}")));
                        }
                    }
                }
            })?;
        loaded.recv().map_err(|_| anyhow!("engine thread exited"))?.map_err(|e| anyhow!(e))?;
        Ok(Self { requests: Mutex::new(Some(requests)), engine: Some(engine) })
    }

    fn send(&self, request: Request) -> Result<(), String> {
        let requests = self.requests.lock().map_err(|_| "engine lock poisoned".to_string())?;
        requests.as_ref().ok_or("engine stopped")?.send(request).map_err(|_| "engine stopped".to_string())
    }
}

impl Model for Gemma {
    fn complete(&self, system: &str, user: &str, grammar: &str, max_tokens: u32) -> Result<String, String> {
        let (reply, answer) = mpsc::channel();
        self.send(Request::Complete { system: system.into(), user: user.into(), grammar: grammar.into(), max_tokens, reply })?;
        answer.recv().map_err(|_| "engine stopped".to_string())?
    }

    fn choose(&self, system: &str, user: &str, labels: &[&str]) -> Result<Vec<f32>, String> {
        let (reply, answer) = mpsc::channel();
        self.send(Request::Choose { system: system.into(), user: user.into(), labels: labels.iter().map(|l| (*l).to_owned()).collect(), reply })?;
        answer.recv().map_err(|_| "engine stopped".to_string())?
    }
}

/// Clear the cache and evaluate the prompt; returns its length (the next position).
fn ingest(model: &LlamaModel, ctx: &mut LlamaContext<'_>, system: &str, user: &str) -> anyhow::Result<i32> {
    ctx.clear_kv_cache();
    let tokens = model.vocab().tokenize(prompt(system, user).as_bytes(), true, true);
    let limit = N_CTX as usize - 1_024; // leave room to answer
    if tokens.len() > limit {
        return Err(anyhow!("prompt is {} tokens; the limit is {limit}", tokens.len()));
    }
    let mut batch = LlamaBatch::new(N_BATCH as usize, 1);
    let last = tokens.len() as i32 - 1;
    for (chunk_start, chunk) in (0_i32..).step_by(N_BATCH as usize).zip(tokens.chunks(N_BATCH as usize)) {
        batch.clear();
        for (i, &token) in (chunk_start..).zip(chunk) {
            batch.add(token, i, &[0], i == last)?;
        }
        ctx.decode(&mut batch)?;
    }
    Ok(last + 1)
}

fn complete(model: &LlamaModel, ctx: &mut LlamaContext<'_>, system: &str, user: &str, grammar: &str, max_tokens: u32) -> anyhow::Result<String> {
    let mut pos = ingest(model, ctx, system, user)?;
    let grammar = LlamaSampler::grammar(model, grammar, "root").map_err(|e| anyhow!("grammar: {e:?}"))?;
    let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.subsec_nanos());
    // Gemma's own defaults (top_k 64, top_p 0.95), a little cooler than its temperature of 1.0.
    let mut sampler = LlamaSampler::chain_simple([
        grammar,
        LlamaSampler::top_k(64),
        LlamaSampler::top_p(0.95, 1),
        LlamaSampler::temp(0.7),
        LlamaSampler::dist(seed),
    ]);
    let mut batch = LlamaBatch::new(1, 1);
    let mut out = Vec::new();
    for _ in 0..max_tokens {
        let token = sampler.sample(ctx, -1); // the last evaluated position; also advances the grammar
        if model.vocab().is_eog(token) {
            return String::from_utf8(out).map_err(|e| anyhow!("reply is not UTF-8: {e}"));
        }
        out.extend(model.vocab().token_to_piece(token, false, None));
        batch.clear();
        batch.add(token, pos, &[0], true)?;
        ctx.decode(&mut batch)?;
        pos += 1;
    }
    Err(anyhow!("reply exceeded {max_tokens} tokens"))
}

fn first_token(model: &LlamaModel, text: &str) -> Option<LlamaToken> {
    model.vocab().tokenize(text.as_bytes(), false, false).first().copied()
}

/// Softmax over the logits of each label's first token (in lower and Title case) at the reply's
/// first position: the model's own odds of answering with each label, with no sampling.
fn choose(model: &LlamaModel, ctx: &mut LlamaContext<'_>, system: &str, user: &str, labels: &[String]) -> anyhow::Result<Vec<f32>> {
    ingest(model, ctx, system, user)?;
    let logits = ctx.get_logits_ith(-1);
    let mut firsts = Vec::new();
    let mut scores = Vec::new();
    for label in labels {
        let mut variants = Vec::new();
        for form in [label.clone(), title_case(label)] {
            let token = first_token(model, &form).ok_or_else(|| anyhow!("label {label:?} has no tokens"))?;
            if !variants.contains(&token) {
                variants.push(token);
            }
        }
        if variants.iter().any(|t| firsts.contains(t)) {
            return Err(anyhow!("labels share a first token"));
        }
        firsts.extend(&variants);
        // log-sum-exp of the variants' logits
        let ls: Vec<f32> = variants.iter().map(|t| logits[t.0 as usize]).collect();
        let max = ls.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        scores.push(max + ls.iter().map(|l| (l - max).exp()).sum::<f32>().ln());
    }
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
    let total: f32 = exp.iter().sum();
    Ok(exp.into_iter().map(|e| e / total).collect())
}

fn title_case(s: &str) -> String {
    let mut c = s.chars();
    c.next().map_or_else(String::new, |f| f.to_uppercase().chain(c).collect())
}
