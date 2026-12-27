//! Local Gemma inference with llama.cpp (llama-cpp-2), implementing swarm-core's `Model`.
//!
//! A llama.cpp context borrows its model, so both live on one engine thread that owns them for
//! the app's lifetime; `Gemma` sends it requests over a channel.
//!
//! The engine batches continuously. Each request gets its own sequence in one shared KV cache,
//! and every step is a single forward pass that carries the next token of every generating
//! request plus chunks of newly arrived prompts. Requests join and leave between steps, so the
//! agents deciding in one tick share the GPU instead of queueing for it: generating one token
//! for eight sequences costs little more than generating it for one.

use std::num::NonZeroU32;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context as _, anyhow};
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;
use llama_cpp_2::token::data::LlamaTokenData;
use llama_cpp_2::token::data_array::LlamaTokenDataArray;
use swarm_core::Model;

/// Requests decoded together. A tick rarely has more agents than this; extra requests wait.
const SLOTS: usize = 8;
/// KV cache shared by all slots (unified), in tokens. Gemma 4 E2B's cache is small: most layers
/// share KV and the rest use a 512-token sliding window.
const N_CTX: u32 = 65_536;
/// Most tokens in one forward pass; long prompts are fed over several steps.
const N_BATCH: usize = 2_048;
/// Longest prompt one request may have, leaving room for its reply.
const MAX_PROMPT: usize = 15_360;
/// Sampling: Gemma's own top_k 64 and top_p 0.95, a little cooler than its temperature of 1.0.
pub const TOP_K: usize = 64;
pub const TOP_P: f32 = 0.95;
pub const TEMPERATURE: f32 = 0.7;

/// Running totals for every model call in this process, for benchmarks and profiling.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stats {
    pub calls: u64,
    pub prompt_tokens: u64,
    pub generated_tokens: u64,
    /// Seconds of forward passes that mostly carried prompt tokens, and that mostly carried
    /// generated ones. With batching this is engine time shared by concurrent calls.
    pub prefill_secs: f64,
    pub decode_secs: f64,
}

static STATS: Mutex<Stats> = Mutex::new(Stats { calls: 0, prompt_tokens: 0, generated_tokens: 0, prefill_secs: 0.0, decode_secs: 0.0 });

/// Totals since the process started.
pub fn stats() -> Stats {
    STATS.lock().map(|s| *s).unwrap_or_default()
}

fn record(f: impl FnOnce(&mut Stats)) {
    if let Ok(mut s) = STATS.lock() {
        f(&mut s);
    }
}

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
        Self::load_with_stop(path, Arc::default())
    }

    /// `load`, with a flag that makes every request fail at once for as long as it is set,
    /// including the ones being answered.
    pub fn load_with_stop(path: &Path, stop: Arc<AtomicBool>) -> anyhow::Result<Self> {
        let path = path.to_owned();
        let (requests, inbox) = mpsc::channel::<Request>();
        let (ready, loaded) = mpsc::channel::<Result<(), String>>();
        let engine = std::thread::Builder::new()
            .name("gemma".into())
            .spawn(move || {
                llama_cpp_2::send_logs_to_tracing(llama_cpp_2::LogOptions::default().with_logs_enabled(false));
                let setup = || -> anyhow::Result<(LlamaBackend, LlamaModel)> {
                    let backend = LlamaBackend::init()?;
                    let params = LlamaModelParams::default().with_n_gpu_layers(999); // all layers on the GPU (CUDA or Metal)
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
                    .with_n_batch(N_BATCH as u32)
                    .with_n_ubatch(512)
                    .with_n_seq_max(SLOTS as u32)
                    .with_kv_unified(true);
                let mut ctx = match model.new_context(&backend, params) {
                    Ok(c) => c,
                    Err(e) => {
                        let _ = ready.send(Err(format!("creating context: {e}")));
                        return;
                    }
                };
                let _ = ready.send(Ok(()));
                Engine::new(&model, stop).run(&mut ctx, &inbox);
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

/// What a slot does with its logits at the end of its prompt and after each generated token.
enum Job {
    Complete {
        grammar: LlamaSampler,
        rng: u64,
        out: Vec<u8>,
        generated: u32,
        max_tokens: u32,
        reply: mpsc::Sender<Result<String, String>>,
    },
    Choose {
        labels: Vec<String>,
        reply: mpsc::Sender<Result<Vec<f32>, String>>,
    },
}

impl Job {
    fn fail(self, why: String) {
        match self {
            Job::Complete { reply, .. } => drop(reply.send(Err(why))),
            Job::Choose { reply, .. } => drop(reply.send(Err(why))),
        }
    }
}

/// One request in flight, decoding as sequence `seq` (its index in `Engine::slots`).
struct Slot {
    job: Job,
    prompt: Vec<LlamaToken>,
    /// Prompt tokens already in the KV cache.
    fed: usize,
    /// Position of the next token in this sequence.
    pos: i32,
    /// The token generated last step, to feed this step.
    next: Option<LlamaToken>,
    /// Where this slot's logits sit in the current batch, if it gets any this step.
    row: Option<i32>,
}

enum Done {
    Text(Result<String, String>),
    Probs(Result<Vec<f32>, String>),
}

struct Engine<'m> {
    model: &'m LlamaModel,
    slots: Vec<Option<Slot>>,
    seed: u32,
    stop: Arc<AtomicBool>,
}

impl<'m> Engine<'m> {
    fn new(model: &'m LlamaModel, stop: Arc<AtomicBool>) -> Self {
        let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.subsec_nanos());
        Self { model, slots: (0..SLOTS).map(|_| None).collect(), seed, stop }
    }

    fn busy(&self) -> bool {
        self.slots.iter().any(Option::is_some)
    }

    /// Fail every request in flight and free its sequence.
    fn fail_all(&mut self, ctx: &mut LlamaContext<'_>, why: &str) {
        for seq in 0..SLOTS {
            if let Some(slot) = self.slots[seq].take() {
                slot.job.fail(why.to_owned());
                let _ = ctx.clear_kv_cache_seq(Some(seq as u32), None, None);
            }
        }
    }

    fn run(&mut self, ctx: &mut LlamaContext<'_>, inbox: &mpsc::Receiver<Request>) {
        let mut batch = LlamaBatch::new(N_BATCH, 1);
        let mut open = true;
        loop {
            // Admit new requests into free slots; block only when there is nothing to do.
            while open && self.slots.iter().any(Option::is_none) {
                let next = if self.busy() {
                    match inbox.try_recv() {
                        Ok(r) => Some(r),
                        Err(mpsc::TryRecvError::Empty) => break,
                        Err(mpsc::TryRecvError::Disconnected) => None,
                    }
                } else {
                    inbox.recv().ok()
                };
                match next {
                    Some(request) => self.admit(request),
                    None => open = false,
                }
            }
            if !self.busy() {
                if open {
                    continue;
                }
                return;
            }
            if self.stop.load(Ordering::Relaxed) {
                self.fail_all(ctx, "stopped");
                continue;
            }
            if let Err(e) = self.step(ctx, &mut batch) {
                // A failed forward pass leaves every in-flight sequence unusable.
                self.fail_all(ctx, &format!("{e:#}"));
            }
        }
    }

    fn admit(&mut self, request: Request) {
        let (system, user) = match &request {
            Request::Complete { system, user, .. } | Request::Choose { system, user, .. } => (system, user),
        };
        let prompt = self.model.vocab().tokenize(prompt(system, user).as_bytes(), true, true);
        let job = match request {
            Request::Complete { grammar, max_tokens, reply, .. } => {
                let grammar = match LlamaSampler::grammar(self.model, &grammar, "root") {
                    Ok(g) => g,
                    Err(e) => return drop(reply.send(Err(format!("grammar: {e:?}")))),
                };
                self.seed = self.seed.wrapping_add(0x9E37_79B9);
                let rng = u64::from(self.seed) << 32 | 0x2545_F491;
                Job::Complete { grammar, rng, out: Vec::new(), generated: 0, max_tokens, reply }
            }
            Request::Choose { labels, reply, .. } => Job::Choose { labels, reply },
        };
        if prompt.is_empty() || prompt.len() > MAX_PROMPT {
            return job.fail(format!("prompt is {} tokens; the limit is {MAX_PROMPT}", prompt.len()));
        }
        let n = prompt.len() as u64;
        record(|s| {
            s.calls += 1;
            s.prompt_tokens += n;
        });
        let free = self.slots.iter().position(Option::is_none).expect("a free slot");
        self.slots[free] = Some(Slot { job, prompt, fed: 0, pos: 0, next: None, row: None });
    }

    /// One forward pass: every generating slot's next token first, then as much prompt as fits.
    fn step(&mut self, ctx: &mut LlamaContext<'_>, batch: &mut LlamaBatch) -> anyhow::Result<()> {
        batch.clear();
        let (mut prompt_tokens, mut gen_tokens) = (0usize, 0usize);
        for (seq, slot) in self.slots.iter_mut().enumerate() {
            let Some(slot) = slot else { continue };
            slot.row = None;
            if let Some(token) = slot.next.take() {
                slot.row = Some(batch.n_tokens());
                batch.add(token, slot.pos, &[seq as i32], true)?;
                slot.pos += 1;
                gen_tokens += 1;
            }
        }
        for (seq, slot) in self.slots.iter_mut().enumerate() {
            let Some(slot) = slot else { continue };
            let room = N_BATCH - batch.n_tokens() as usize;
            if slot.fed == slot.prompt.len() || room == 0 {
                continue;
            }
            let end = (slot.fed + room).min(slot.prompt.len());
            for i in slot.fed..end {
                let last = i + 1 == slot.prompt.len();
                if last {
                    slot.row = Some(batch.n_tokens());
                }
                batch.add(slot.prompt[i], slot.pos, &[seq as i32], last)?;
                slot.pos += 1;
            }
            prompt_tokens += end - slot.fed;
            slot.fed = end;
        }
        let started = Instant::now();
        ctx.decode(batch)?;
        // The one full-vocabulary scan per sequence: its top candidates, found in parallel.
        let rows: Vec<(usize, i32)> = (0..SLOTS)
            .filter_map(|seq| match &self.slots[seq] {
                Some(Slot { row: Some(row), job: Job::Complete { .. }, .. }) => Some((seq, *row)),
                _ => None,
            })
            .collect();
        let mut shortlists: Vec<Option<Vec<(i32, f32)>>> = (0..SLOTS).map(|_| None).collect();
        let logits: Vec<(usize, &[f32])> = rows.iter().map(|&(seq, row)| (seq, ctx.get_logits_ith(row))).collect();
        std::thread::scope(|scope| {
            let handles: Vec<_> = logits.iter().map(|&(seq, l)| (seq, scope.spawn(move || top_k(l, TOP_K)))).collect();
            for (seq, h) in handles {
                shortlists[seq] = h.join().ok();
            }
        });
        for seq in 0..SLOTS {
            let Some(row) = self.slots[seq].as_ref().and_then(|s| s.row) else { continue };
            if let Some(done) = self.advance(ctx, seq, row, shortlists[seq].take()) {
                let slot = self.slots[seq].take().expect("slot");
                match (slot.job, done) {
                    (Job::Complete { reply, .. }, Done::Text(r)) => drop(reply.send(r)),
                    (Job::Choose { reply, .. }, Done::Probs(r)) => drop(reply.send(r)),
                    (job, _) => job.fail("internal error: mismatched reply".into()),
                }
                ctx.clear_kv_cache_seq(Some(seq as u32), None, None)?;
            }
        }
        let secs = started.elapsed().as_secs_f64();
        record(|s| {
            s.generated_tokens += gen_tokens as u64;
            if prompt_tokens > gen_tokens {
                s.prefill_secs += secs;
            } else {
                s.decode_secs += secs;
            }
        });
        Ok(())
    }

    /// Use slot `seq`'s logits at batch row `row` (and its top candidates, for a completion);
    /// returns its reply once it is finished.
    fn advance(&mut self, ctx: &LlamaContext<'_>, seq: usize, row: i32, shortlist: Option<Vec<(i32, f32)>>) -> Option<Done> {
        let model = self.model;
        let slot = self.slots[seq].as_mut()?;
        match &mut slot.job {
            Job::Choose { labels, .. } => Some(Done::Probs(choose(model, ctx.get_logits_ith(row), labels).map_err(|e| format!("{e:#}")))),
            Job::Complete { grammar, rng, out, generated, max_tokens, .. } => {
                // The grammar vetoes candidates from the shortlist; only if it rejects all of them
                // (rare) does it scan the whole vocabulary.
                let mut cands = constrain(grammar, shortlist.unwrap_or_default());
                if cands.is_empty() {
                    let all: Vec<(i32, f32)> = ctx.get_logits_ith(row).iter().enumerate().map(|(i, &l)| (i as i32, l)).collect();
                    let mut allowed = constrain(grammar, all);
                    allowed.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                    allowed.truncate(TOP_K);
                    cands = allowed;
                }
                let Some(token) = sample(&cands, rng) else {
                    return Some(Done::Text(Err("the grammar allows no token here".into())));
                };
                grammar.accept(token);
                if model.vocab().is_eog(token) {
                    let text = std::mem::take(out);
                    return Some(Done::Text(String::from_utf8(text).map_err(|e| format!("reply is not UTF-8: {e}"))));
                }
                out.extend(model.vocab().token_to_piece(token, false, None));
                *generated += 1;
                if *generated >= *max_tokens {
                    return Some(Done::Text(Err(format!("reply exceeded {max_tokens} tokens"))));
                }
                slot.next = Some(token);
                None
            }
        }
    }
}

/// The `k` highest logits as (token, logit), highest first.
fn top_k(logits: &[f32], k: usize) -> Vec<(i32, f32)> {
    let mut best: Vec<(i32, f32)> = Vec::with_capacity(k + 1);
    let mut floor = f32::NEG_INFINITY;
    for (i, &l) in logits.iter().enumerate() {
        if l > floor || best.len() < k {
            let at = best.partition_point(|&(_, b)| b >= l);
            best.insert(at, (i as i32, l));
            if best.len() > k {
                best.pop();
            }
            if best.len() == k {
                floor = best[k - 1].1;
            }
        }
    }
    best
}

/// The candidates the grammar allows, in their original order.
fn constrain(grammar: &mut LlamaSampler, cands: Vec<(i32, f32)>) -> Vec<(i32, f32)> {
    let mut array = LlamaTokenDataArray::new(cands.into_iter().map(|(t, l)| LlamaTokenData::new(LlamaToken(t), l, 0.0)).collect(), false);
    grammar.apply(&mut array);
    array.data.iter().filter(|d| d.logit().is_finite()).map(|d| (d.id().0, d.logit())).collect()
}

/// Top-p over the candidates (highest first), then a temperature-scaled draw, as llama.cpp's
/// top_k -> top_p -> temp -> dist chain does.
fn sample(cands: &[(i32, f32)], rng: &mut u64) -> Option<LlamaToken> {
    let max = cands.first()?.1;
    let p: Vec<f32> = cands.iter().map(|&(_, l)| (l - max).exp()).collect();
    let total: f32 = p.iter().sum();
    let (mut kept, mut mass) = (0, 0.0);
    while kept < cands.len() {
        mass += p[kept] / total;
        kept += 1;
        if mass >= TOP_P {
            break;
        }
    }
    let w: Vec<f32> = cands[..kept].iter().map(|&(_, l)| ((l - max) / TEMPERATURE).exp()).collect();
    // xorshift64*: plenty for picking among a few dozen tokens
    *rng ^= *rng >> 12;
    *rng ^= *rng << 25;
    *rng ^= *rng >> 27;
    let r = (rng.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u64 << 24) as f32;
    let mut target = r * w.iter().sum::<f32>();
    for (i, wi) in w.iter().enumerate() {
        target -= wi;
        if target <= 0.0 {
            return Some(LlamaToken(cands[i].0));
        }
    }
    Some(LlamaToken(cands[kept - 1].0))
}

fn first_token(model: &LlamaModel, text: &str) -> Option<LlamaToken> {
    model.vocab().tokenize(text.as_bytes(), false, false).first().copied()
}

/// Softmax over the logits of each label's first token (in lower and Title case) at the reply's
/// first position: the model's own odds of answering with each label, with no sampling.
fn choose(model: &LlamaModel, logits: &[f32], labels: &[String]) -> anyhow::Result<Vec<f32>> {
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
