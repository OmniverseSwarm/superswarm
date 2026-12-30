//! SuperSwarm: one native window that plans a swarm from your documents with a local Gemma,
//! runs it, and replays it as a floating graph, a timeline and a narrated sidebar.
//!
//! `cargo run --release --features cuda` opens the app. `-- --demo` opens a canned run without
//! loading the model; `-- --snap out.png --scene demo` renders it headless.

mod demo;
mod engine;
mod graph;
mod setup;
mod sidebar;
mod style;
mod timeline;

use std::cell::Cell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};

use rune::tok::type_;
use rune::{AppSpec, Cx, El, Key, KeyEvent, PointerButton, TextEdit, Tx, col, el, row, text};
use swarm_core::{Entry, EventKind, RunView, Status};

use engine::{ModelStatus, Shared};
use style::{Palette, button};

/// Seconds of playback per tick.
pub const SECONDS_PER_TICK: f32 = 2.0;

pub struct Doc {
    pub name: String,
    pub text: String,
}

/// A node floating in the graph, in graph-area points.
#[derive(Clone, Copy)]
pub struct Node {
    pub pos: [f32; 2],
    pub vel: [f32; 2],
}

pub struct State {
    // setup
    pub goal: TextEdit,
    pub docs: Vec<Doc>,
    pub notice: Option<String>,
    pub drop_over: bool,
    // engine
    pub shared: Arc<Mutex<Shared>>,
    pub seen: u64,
    pub model: ModelStatus,
    pub requests: Option<mpsc::Sender<engine::Command>>,
    /// Set to end the current run; the model and the simulation both watch it.
    pub stop: Arc<AtomicBool>,
    pub run: Option<RunView>,
    pub started: bool,
    // playback, in ticks: tick k plays while `pos` goes from k-1 to k
    pub pos: f32,
    pub playing: bool,
    /// Keep up with a live run (and keep the timeline scrolled to the playhead).
    pub follow: bool,
    pub time: f32,
    last_t: Option<f64>,
    // graph
    pub nodes: HashMap<String, Node>,
    pub graph_size: Cell<[f32; 2]>,
    pub selected: Option<String>,
    // timeline
    pub pan: f32,
    pub track_w: Cell<f32>,
    pub drag_button: PointerButton,
    /// Where the last export went, or why it failed.
    pub exported: Option<String>,
}

impl State {
    fn new() -> Self {
        State {
            goal: TextEdit::new(""),
            docs: Vec::new(),
            notice: None,
            drop_over: false,
            shared: Arc::new(Mutex::new(Shared::default())),
            seen: 0,
            model: ModelStatus::Loading,
            requests: None,
            stop: Arc::default(),
            run: None,
            started: false,
            pos: 0.0,
            playing: true,
            follow: true,
            time: 0.0,
            last_t: None,
            nodes: HashMap::new(),
            graph_size: Cell::new([900.0, 560.0]),
            selected: None,
            pan: 0.0,
            track_w: Cell::new(700.0),
            drag_button: PointerButton::Primary,
            exported: None,
        }
    }

    pub fn ticks(&self) -> u32 {
        self.run.as_ref().map_or(0, |r| r.ticks)
    }

    /// The tick on screen: the one the playhead is inside, or the last one reached.
    pub fn tick(&self) -> u32 {
        let ticks = self.ticks();
        if ticks == 0 { 0 } else { (self.pos.ceil() as u32).clamp(1, ticks) }
    }

    /// How far the current tick has played, 0 to 1.
    pub fn phase(&self) -> f32 {
        let t = self.tick();
        if t == 0 { 0.0 } else { (self.pos - (t - 1) as f32).clamp(0.0, 1.0) }
    }

    pub fn events(&self) -> &[Entry] {
        self.run.as_ref().map_or(&[], |r| &r.events)
    }

    /// Agent ids in plan order (the goal first).
    pub fn agent_ids(&self) -> Vec<String> {
        self.run.as_ref().and_then(|r| r.project.as_ref()).map_or_else(Vec::new, |p| p.agents.iter().map(|a| a.id.clone()).collect())
    }

    pub fn palette(&self, dark: bool) -> Palette {
        Palette::new(dark, &self.agent_ids())
    }

    pub fn seek(&mut self, tick: u32) {
        self.pos = tick.min(self.ticks()) as f32;
        self.playing = false;
        self.follow = false;
    }

    /// Play or pause; playing from the end starts over.
    pub fn toggle_play(&mut self) {
        if self.ticks() == 0 {
            return;
        }
        if self.playing {
            self.playing = false;
            self.follow = false;
        } else {
            if self.pos >= self.ticks() as f32 {
                self.pos = 0.0;
            }
            self.playing = true;
        }
    }

    /// All documents joined into the one text the planner reads.
    pub fn documents(&self) -> String {
        self.docs.iter().map(|d| format!("# {}\n\n{}", d.name, d.text)).collect::<Vec<_>>().join("\n\n---\n\n")
    }

    pub fn start_run(&mut self) {
        let goal = self.goal.text.trim().to_owned();
        if goal.is_empty() || self.docs.is_empty() {
            self.notice = Some("Add a goal and at least one document.".into());
            return;
        }
        // Return in the goal box gets here without the Start button's check, and the engine
        // drops a run it has no model for.
        if self.model != ModelStatus::Ready {
            self.notice = Some("The model isn't ready yet.".into());
            return;
        }
        let documents = self.documents();
        let Some(requests) = &self.requests else {
            self.notice = Some("The model isn't running.".into());
            return;
        };
        self.stop.store(false, Ordering::Relaxed);
        if requests.send(engine::Command::Run { goal, documents }).is_err() {
            self.notice = Some("The model stopped.".into());
            return;
        }
        self.started = true;
        self.notice = None;
        self.exported = None;
        self.run = None;
        self.nodes.clear();
        self.selected = None;
        (self.pos, self.playing, self.follow, self.pan) = (0.0, true, true, 0.0);
    }

    /// Whether a run is being planned or simulated right now.
    pub fn live(&self) -> bool {
        self.started && self.run.as_ref().is_none_or(|r| matches!(r.status, Status::Running | Status::Planning))
    }

    /// End the current run, keeping the ticks it finished.
    pub fn stop_run(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    /// Write the run to `transcripts/<unix time>-<name>.md` and `.json`, to compare runs later.
    pub fn export(&mut self) {
        self.export_to(&PathBuf::from("transcripts"), &engine::model_path());
    }

    fn export_to(&mut self, dir: &Path, model: &Path) {
        let Some(run) = &self.run else { return };
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let name = run.project.as_ref().map_or(run.goal.as_str(), |p| p.name.as_str());
        let slug: String = name.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).take(6).collect::<Vec<_>>().join("-");
        let meta = [
            ("Model", model.file_name().unwrap_or(model.as_os_str()).to_string_lossy().into_owned()),
            ("Sampling", format!("temperature {}, top_k {}, top_p {}, unseeded", swarm_llm::TEMPERATURE, swarm_llm::TOP_K, swarm_llm::TOP_P)),
            ("Exported", format!("unix {now}")),
        ];
        let base = dir.join(format!("{now}-{}", if slug.is_empty() { "run" } else { &slug }));
        let write = || -> std::io::Result<()> {
            std::fs::create_dir_all(dir)?;
            std::fs::write(base.with_extension("md"), swarm_core::transcript::markdown(run, &meta))?;
            std::fs::write(base.with_extension("json"), serde_json::to_string_pretty(&swarm_core::transcript::json(run, &meta))?)
        };
        self.exported = Some(match write() {
            Ok(()) => format!("Saved {}.md and .json", base.display()),
            Err(e) => format!("Export failed: {e}"),
        });
    }

    pub fn download_model(&mut self) {
        match &self.requests {
            Some(r) if r.send(engine::Command::Download).is_ok() => self.notice = None,
            _ => self.notice = Some("The model thread isn't running.".into()),
        }
    }

    pub fn add_files(&mut self, files: &[PathBuf]) {
        let mut errors = Vec::new();
        for path in files {
            match std::fs::read_to_string(path) {
                Ok(text) => {
                    let name = path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned());
                    self.docs.retain(|d| d.name != name);
                    self.docs.push(Doc { name, text });
                }
                Err(e) => errors.push(format!("Couldn't read {}: {e}", path.display())),
            }
        }
        self.notice = (!errors.is_empty()).then(|| errors.join("\n"));
    }
}

/// Events of `tick` an agent was part of.
pub fn involved(events: &[Entry], tick: u32, agent: &str) -> bool {
    events.iter().any(|e| e.event.tick == tick && (e.event.agent == agent || e.event.peer.as_deref() == Some(agent)))
}

/// One line describing an event, as the sidebar and tooltips show it.
pub fn describe(e: &Entry) -> String {
    let peer = e.event.peer.clone().unwrap_or_default();
    match e.event.kind {
        EventKind::Receive => format!("Received from {peer}: {}", e.event.content),
        EventKind::Send => format!("Sent to {peer}: {}", e.event.content),
        EventKind::Wait => "Waited: no new input".into(),
        EventKind::Finish => format!("Finished: {}", e.event.content),
        EventKind::Error => format!("Error: {}", e.event.content),
    }
}

fn header(s: &State, p: &Palette) -> El {
    let run = s.run.as_ref();
    let name = run.and_then(|r| r.project.as_ref()).map_or("SuperSwarm".to_owned(), |p| p.name.clone());
    let live = s.live();
    let stopping = live && s.stop.load(Ordering::Relaxed);
    let status = match run.map(|r| r.status) {
        _ if stopping => "Stopping…".to_owned(),
        None => "Planning the swarm…".to_owned(),
        Some(Status::Planning) => "Planning the swarm…".into(),
        Some(Status::Running) => format!("Running · tick {}", s.ticks()),
        Some(Status::Finished) => format!("Finished in {} ticks", s.ticks()),
        Some(Status::Failed) => "Failed".into(),
        Some(Status::Stopped) => match s.ticks() {
            1 => "Stopped after 1 tick".into(),
            n => format!("Stopped after {n} ticks"),
        },
    };
    let thinking = run.map_or_else(String::new, |r| {
        if r.thinking.is_empty() {
            s.exported.clone().unwrap_or_default()
        } else {
            let names: Vec<&str> = r.thinking.iter().map(String::as_str).collect();
            format!("{} thinking…", names.join(", "))
        }
    });
    let ticks = s.ticks();
    let tick = s.tick();
    row()
        .key("header")
        .w_full()
        .h(52.0)
        .px(16.0)
        .gap(12.0)
        .center_y()
        .border_sides([0.0, 0.0, 1.0, 0.0], p.border)
        .child(text(name).key("title").font(crate::style::sized(type_::TITLE, 15.0)).color(p.text).truncate().max_w(320.0))
        .child(
            el().key("status").px(8.0).py(3.0).radius(10.0).fill(if live { p.accent.alpha(0.16) } else { p.chip })
                .child(text(status).font(type_::LABEL).color(if live { p.accent } else { p.text_secondary })),
        )
        // beside the status, not with the playback buttons: a narrow window cuts those off
        .children(live.then(|| button(p, "stop", "Stop", !stopping, |s: &mut State| s.stop_run())))
        .child(text(thinking).key("thinking").font(type_::LABEL).color(p.text_secondary).truncate().grow(1.0))
        .child(text(if ticks == 0 { String::new() } else { format!("Tick {tick} / {ticks}") }).key("pos").font(type_::LABEL).color(p.text_secondary))
        .child(button(p, "back", "‹ Back", tick > 1, |s: &mut State| s.seek(s.tick().saturating_sub(1).max(1))))
        .child(button(p, "play", if s.playing { "Pause" } else { "Play" }, ticks > 0, |s: &mut State| s.toggle_play()))
        .child(button(p, "forward", "Forward ›", tick < ticks, |s: &mut State| s.seek(s.tick() + 1)))
        .child(button(p, "live", "Live", ticks > 0 && !s.follow, |s: &mut State| {
            s.follow = true;
            s.playing = true;
        }))
        .child(button(p, "export", "Export", run.is_some_and(|r| r.ticks > 0), |s: &mut State| s.export()))
        .children((!live).then(|| button(p, "new", "New run", true, |s: &mut State| {
            s.started = false;
            s.run = None;
        })))
}

fn view(s: &State, cx: &mut Cx<State>) -> El {
    let dark = cx.system_dark();
    let p = s.palette(dark);
    if !s.started && s.run.is_none() {
        return setup::view(s, &p);
    }
    if let Some(size) = cx.layout_size("graph") {
        s.graph_size.set(size);
    }
    if let Some([w, _]) = cx.layout_size("track") {
        s.track_w.set(w);
    }
    let main = col()
        .key("main")
        .grow(1.0)
        .h_full()
        .min_w(0.0)
        .child(header(s, &p))
        .child(graph::view(s, &p))
        .child(timeline::view(s, &p));
    row().key("root").w_full().h_full().fill(p.bg).child(main).child(sidebar::view(s, &p))
}

fn poll(s: &mut State, t: f64, tx: &mut Tx) -> bool {
    let mut changed = false;
    if let Ok(shared) = s.shared.lock() {
        if shared.version != s.seen {
            s.seen = shared.version;
            s.model = shared.model.clone();
            if s.started && let Some(view) = &shared.view {
                s.run = Some(view.clone());
            }
            changed = true;
        }
    }
    let dt = s.last_t.map_or(0.0, |last| (t - last) as f32).clamp(0.0, 0.1);
    s.last_t = Some(t);
    if s.run.is_none() {
        return changed;
    }
    s.time += dt;
    let ticks = s.ticks() as f32;
    if s.playing {
        s.pos = (s.pos + dt / SECONDS_PER_TICK).min(ticks);
        if s.pos >= ticks && !s.live() {
            s.playing = false;
        }
    }
    if s.follow {
        s.pan = timeline::auto_pan(s);
    }
    graph::step(s, dt);
    // The graph floats, packets travel and playback advances from the frame clock, so ask for
    // the next frame ourselves instead of waiting for input or an engine wake to bring one.
    // rune paces this to the display and slows it while the window is hidden.
    tx.wake_after(std::time::Duration::ZERO);
    true
}

fn on_key(s: &mut State, e: &KeyEvent, tx: &mut Tx) -> bool {
    if tx.focused().is_some() || s.run.is_none() {
        return false;
    }
    match &e.key {
        Key::Left => s.seek(s.tick().saturating_sub(1).max(1)),
        Key::Right => s.seek(s.tick() + 1),
        Key::Text(t) if t == " " => s.toggle_play(),
        _ => return false,
    }
    true
}

fn headless() -> bool {
    std::env::args().any(|a| matches!(a.as_str(), "--snap" | "--trace" | "--tree" | "--frames" | "--strip" | "--first-pixels" | "--list-scenes"))
}

fn init() -> State {
    let mut s = State::new();
    if std::env::args().any(|a| a == "--demo") {
        demo::load(&mut s);
    }
    s
}

fn setup_engine(s: &mut State, wake: rune::Waker) {
    if headless() || std::env::args().any(|a| a == "--demo") {
        return;
    }
    s.requests = Some(engine::spawn(s.shared.clone(), s.stop.clone(), wake));
}

fn main() {
    rune::run(AppSpec::<State> {
        min_size: Some((960.0, 640.0)),
        scenes: &[("demo", demo::load), ("result", demo::result_scene), ("running", demo::running_scene), ("planning", demo::planning_scene), ("setup", demo::setup_scene), ("long", demo::long_scene), ("missing", demo::missing_scene), ("download", demo::download_scene)],
        setup: Some(setup_engine),
        poll: Some(poll),
        on_key: Some(on_key),
        ..AppSpec::new("SuperSwarm", (1440.0, 900.0), init, view)
    });
}

#[cfg(test)]
mod tests {
    use super::engine::{Command, ModelStatus};

    #[test]
    fn a_run_starts_only_once_the_model_is_ready() {
        let (requests, inbox) = std::sync::mpsc::channel();
        let mut s = super::State::new();
        s.requests = Some(requests);
        s.goal = rune::TextEdit::new("Decide");
        s.docs.push(super::Doc { name: "a.md".into(), text: "notes".into() });
        for model in [ModelStatus::Missing, ModelStatus::Loading, ModelStatus::Busy, ModelStatus::Failed("no GPU".into())] {
            s.model = model;
            s.start_run();
            assert!(!s.started && s.notice.is_some(), "{:?}", s.model);
            assert!(inbox.try_recv().is_err());
        }
        s.model = ModelStatus::Ready;
        s.start_run();
        assert!(s.started && s.notice.is_none());
        assert!(matches!(inbox.try_recv(), Ok(Command::Run { .. })));
    }

    #[test]
    fn an_unreadable_file_is_reported_even_if_a_later_one_loads() {
        let dir = std::env::temp_dir().join(format!("superswarm-files-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (bad, good) = (dir.join("scan.pdf"), dir.join("notes.md"));
        std::fs::write(&bad, [0xff, 0xfe]).unwrap(); // not UTF-8
        std::fs::write(&good, "notes").unwrap();
        let mut s = super::State::new();
        s.add_files(&[bad, good.clone()]);
        assert_eq!(s.docs.len(), 1);
        assert!(s.notice.as_deref().is_some_and(|n| n.contains("scan.pdf")), "{:?}", s.notice);
        s.add_files(&[good]);
        assert_eq!(s.notice, None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn playing_from_the_end_starts_over() {
        let mut s = super::State::new();
        super::demo::result_scene(&mut s);
        s.toggle_play();
        assert_eq!((s.pos, s.playing), (0.0, true));
        s.pos = 1.5;
        s.toggle_play();
        assert_eq!((s.pos, s.playing, s.follow), (1.5, false, false));
    }

    #[test]
    fn export_writes_a_readable_and_a_machine_transcript() {
        let dir = std::env::temp_dir().join(format!("superswarm-export-{}", std::process::id()));
        let mut s = super::State::new();
        super::demo::load(&mut s);
        s.export_to(&dir, "elsewhere/other-model.gguf".as_ref());
        assert!(s.exported.as_deref().unwrap().starts_with("Saved"), "{:?}", s.exported);
        let files: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
        let md = std::fs::read_to_string(files.iter().find(|p| p.extension().unwrap() == "md").unwrap()).unwrap();
        let json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(files.iter().find(|p| p.extension().unwrap() == "json").unwrap()).unwrap()).unwrap();
        assert!(md.starts_with("# Bullying response at Westfield"));
        assert!(md.contains("### Tick 4"));
        assert!(md.contains("- **Model:** other-model.gguf"), "names the model in use, not the default");
        assert_eq!(json["run"]["ticks"], 4);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
