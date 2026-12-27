//! The model thread: finds Gemma (or downloads it on request), loads it once, then runs each
//! requested swarm, publishing every change to shared state and waking the UI.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;

use sha2::{Digest, Sha256};
use swarm_core::{Controller, RunView};
use swarm_llm::Gemma;

#[derive(Clone, Debug, PartialEq)]
pub enum ModelStatus {
    /// Looking for the file, or loading it onto the GPU.
    Loading,
    /// Not on disk: the start screen offers to download it.
    Missing,
    Downloading { done: u64, total: u64 },
    Ready,
    Busy,
    Failed(String),
}

pub struct Shared {
    pub model: ModelStatus,
    pub view: Option<RunView>,
    pub version: u64,
}

impl Default for Shared {
    fn default() -> Self {
        Shared { model: ModelStatus::Loading, view: None, version: 0 }
    }
}

pub enum Command {
    Download,
    Run { goal: String, documents: String },
}

pub const MODEL_FILE: &str = "gemma-4-E2B-it-Q4_0.gguf";
/// ggml-org/gemma-4-E2B-it-GGUF, pinned to a commit so the file can't change under us.
pub const MODEL_URL: &str =
    "https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/resolve/2a8538c2e2d4687953a86c422c7c623cfd022880/gemma-4-E2B-it-Q4_0.gguf";
pub const MODEL_SHA256: &str = "8e30dff3ac4c8434c49a7036fa15564bdbb6044e42bf04550bf1a096ad7e6a52";
pub const MODEL_BYTES: u64 = 2_841_481_184;

/// `SUPERSWARM_MODEL`, else `models/` under the working directory if it's there, else the
/// repo's `models/` (where a download goes).
pub fn model_path() -> PathBuf {
    if let Some(p) = std::env::var_os("SUPERSWARM_MODEL") {
        return p.into();
    }
    let local = PathBuf::from("models").join(MODEL_FILE);
    if local.exists() {
        return local;
    }
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models")).join(MODEL_FILE)
}

fn publish(shared: &Mutex<Shared>, wake: &rune::Waker, f: impl FnOnce(&mut Shared)) {
    if let Ok(mut s) = shared.lock() {
        f(&mut s);
        s.version += 1;
    }
    wake();
}

/// Fetch the model to `<path>.part`, resuming a partial download, check its SHA-256, then
/// move it into place.
fn download(path: &Path, progress: &dyn Fn(u64, u64)) -> anyhow::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let part = path.with_extension("gguf.part");
    let have = std::fs::metadata(&part).map_or(0, |m| m.len());
    let mut request = ureq::get(MODEL_URL);
    if have > 0 && have < MODEL_BYTES {
        request = request.header("Range", &format!("bytes={have}-"));
    }
    let response = request.call()?;
    let resumed = response.status() == 206;
    let mut file = std::fs::OpenOptions::new().create(true).write(true).append(resumed).truncate(!resumed).open(&part)?;
    let mut done = if resumed { have } else { 0 };
    let mut reader = response.into_body().into_reader();
    let mut buf = vec![0u8; 1 << 20];
    let mut last = Instant::now();
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        done += n as u64;
        if last.elapsed().as_millis() >= 200 {
            last = Instant::now();
            progress(done, MODEL_BYTES);
        }
    }
    file.flush()?;
    drop(file);
    progress(done, MODEL_BYTES);
    if done != MODEL_BYTES {
        anyhow::bail!("download stopped at {done} of {MODEL_BYTES} bytes; try again to resume");
    }
    let mut hasher = Sha256::new();
    std::io::copy(&mut std::fs::File::open(&part)?, &mut hasher)?;
    let hash = format!("{:x}", hasher.finalize());
    if hash != MODEL_SHA256 {
        std::fs::remove_file(&part)?;
        anyhow::bail!("the download is corrupt (SHA-256 {hash}); try again");
    }
    std::fs::rename(&part, path)?;
    Ok(())
}

/// Start the engine; send it commands to download the model or run a swarm. Setting `stop` ends
/// the current run; clear it before the next one.
pub fn spawn(shared: Arc<Mutex<Shared>>, stop: Arc<AtomicBool>, wake: rune::Waker) -> mpsc::Sender<Command> {
    let (commands, inbox) = mpsc::channel::<Command>();
    std::thread::Builder::new()
        .name("swarm".into())
        .spawn(move || {
            let path = model_path();
            let load = |path: &Path| match Gemma::load_with_stop(path, stop.clone()) {
                Ok(g) => {
                    publish(&shared, &wake, |s| s.model = ModelStatus::Ready);
                    Some(g)
                }
                Err(e) => {
                    publish(&shared, &wake, |s| s.model = ModelStatus::Failed(format!("{e:#}")));
                    None
                }
            };
            let mut gemma = if path.exists() {
                load(&path)
            } else {
                publish(&shared, &wake, |s| s.model = ModelStatus::Missing);
                None
            };
            for command in inbox {
                match command {
                    Command::Download if gemma.is_none() => {
                        publish(&shared, &wake, |s| s.model = ModelStatus::Downloading { done: 0, total: MODEL_BYTES });
                        let progress = |done, total| publish(&shared, &wake, |s| s.model = ModelStatus::Downloading { done, total });
                        match download(&path, &progress) {
                            Ok(()) => {
                                publish(&shared, &wake, |s| s.model = ModelStatus::Loading);
                                gemma = load(&path);
                            }
                            Err(e) => publish(&shared, &wake, |s| s.model = ModelStatus::Failed(format!("Download failed: {e:#}"))),
                        }
                    }
                    Command::Download => {}
                    Command::Run { goal, documents } => {
                        let Some(model) = &gemma else { continue };
                        publish(&shared, &wake, |s| {
                            s.model = ModelStatus::Busy;
                            s.view = None;
                        });
                        let controller = Controller::new(model).with_stop(stop.clone());
                        let observe = |v: &RunView| publish(&shared, &wake, |s| s.view = Some(v.clone()));
                        let last = controller.execute(&goal, &documents, &observe);
                        publish(&shared, &wake, |s| {
                            s.view = Some(last);
                            s.model = ModelStatus::Ready;
                        });
                    }
                }
            }
        })
        .expect("spawn the swarm thread");
    commands
}

#[cfg(test)]
mod tests {
    /// Network test: resumes a seeded partial download and checks the hash.
    /// `SUPERSWARM_TEST_MODEL=<dir>/x.gguf cargo test -p superswarm -- --ignored resume`
    #[test]
    #[ignore]
    fn resume_download() {
        let path = std::path::PathBuf::from(std::env::var("SUPERSWARM_TEST_MODEL").expect("SUPERSWARM_TEST_MODEL"));
        let calls = std::sync::atomic::AtomicUsize::new(0);
        super::download(&path, &|_, _| {
            calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        })
        .unwrap();
        assert_eq!(std::fs::metadata(&path).unwrap().len(), super::MODEL_BYTES);
        assert!(calls.into_inner() > 0);
    }
}
