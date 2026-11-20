//! The timeline under the graph: a lane per agent, a slot per tick, a chip per event. Pan with
//! the middle mouse button or a sideways (or Shift) wheel; click a tick to jump to it.

use rune::tok::type_;
use rune::{Color, Cursor, El, Phase, PointerButton, col, el, row, text};
use swarm_core::{Entry, EventKind};

use crate::State;
use crate::style::{Palette, initials, sentiment_color};

const TRACK_LEFT: f32 = 188.0;
const TRACK_RIGHT: f32 = 52.0;
const LANES_TOP: f32 = 40.0;
const LANE_HEIGHT: f32 = 34.0;
const LANE_STEP: f32 = 40.0;
const PAD: f32 = 16.0;
const CHIP_STEP: f32 = 38.0;
const CHIP_W: f32 = 34.0;
const MIN_TICK: f32 = 56.0;

/// Events of one agent in one tick: what it received, then what it did.
fn cell<'a>(events: &'a [Entry], agent: &str, tick: u32) -> Vec<&'a Entry> {
    let mut v: Vec<&Entry> = events.iter().filter(|e| e.event.tick == tick && e.event.agent == agent).collect();
    v.sort_by_key(|e| e.event.kind != EventKind::Receive);
    v
}

pub fn slot_width(s: &State) -> f32 {
    let ticks = s.ticks().max(1);
    let busiest = s.agent_ids().iter()
        .flat_map(|a| (1..=ticks).map(move |t| (a.clone(), t)))
        .map(|(a, t)| cell(s.events(), &a, t).len())
        .max()
        .unwrap_or(1);
    (s.track_w.get() / ticks as f32).max(MIN_TICK).max(busiest as f32 * CHIP_STEP + 12.0)
}

fn max_pan(s: &State) -> f32 {
    (s.ticks() as f32 * slot_width(s) - s.track_w.get()).max(0.0)
}

/// Keep the playhead three quarters across.
pub fn auto_pan(s: &State) -> f32 {
    (s.pos * slot_width(s) - s.track_w.get() * 0.75).clamp(0.0, max_pan(s))
}

fn chip(p: &Palette, e: &Entry, x: f32, y: f32, key: String) -> El {
    let peer = e.event.peer.clone().unwrap_or_default();
    let agent = p.agent(&e.event.agent);
    let (label, fill, border, ink) = match e.event.kind {
        EventKind::Send => (format!("→{}", initials(&peer)), agent, agent, Color::WHITE),
        EventKind::Receive => {
            let from = if peer == "user" { "you".to_owned() } else if peer == "system" { "!".to_owned() } else { initials(&peer) };
            let c = if peer == "user" || peer == "system" { p.text_secondary } else { p.agent(&peer) };
            (format!("←{from}"), Color::TRANSPARENT, c, c)
        }
        EventKind::Wait => ("·".into(), Color::TRANSPARENT, p.edge, p.text_secondary),
        EventKind::Finish => ("done".into(), p.ink, p.ink, if p.dark { Color::BLACK } else { Color::WHITE }),
        EventKind::Error => ("!".into(), p.error, p.error, Color::WHITE),
    };
    let mut c = el()
        .key(key)
        .absolute(x, y)
        .size(CHIP_W, LANE_HEIGHT - 10.0)
        .radius(6.0)
        .center()
        .fill(fill)
        .border(1.5, border)
        .child(text(label).font(crate::style::sized(type_::LABEL, 11.0)).color(ink))
        .help(crate::describe(e));
    if let Some(m) = sentiment_color(e.sentiment) {
        c = c.child(el().pin(None, Some(-3.0), Some(-3.0), None).size(8.0, 8.0).radius(4.0).fill(m).border(1.5, p.panel));
    }
    c
}

pub fn view(s: &State, p: &Palette) -> El {
    let ids = s.agent_ids();
    let height = LANES_TOP + ids.len().max(1) as f32 * LANE_STEP + PAD;
    let ticks = s.ticks();
    let tick = s.tick();
    let slot = slot_width(s);
    let pan = s.pan;

    let mut labels = col().key("lanes").w(TRACK_LEFT).h_full().pt(LANES_TOP).px(16.0);
    for id in &ids {
        labels = labels.child(
            row().key(format!("lane-{id}")).h(LANE_STEP).gap(8.0).center_y()
                .child(el().size(10.0, 10.0).radius(5.0).fill(p.agent(id)))
                .child(text(id.clone()).font(type_::LABEL).color(p.text).truncate()),
        );
    }

    let mut track = el().key("track").grow(1.0).min_w(0.0).h_full().clip_rounded(0.0);
    // the current tick's window, then tick numbers and gridlines
    if tick > 0 {
        track = track.child(el().key("window").absolute((tick - 1) as f32 * slot - pan, 0.0).size(slot, height).fill(p.accent.alpha(0.07)));
    }
    for t in 1..=ticks {
        let x = (t - 1) as f32 * slot - pan;
        if x + slot < -1.0 || x > s.track_w.get() + 1.0 {
            continue;
        }
        track = track
            .child(el().key(format!("grid-{t}")).absolute(x, 28.0).size(1.0, height - 28.0).fill(p.border))
            .child(el().key(format!("num-{t}")).absolute(x, 10.0).w(slot).center()
                .child(text(t.to_string()).font(type_::LABEL).color(if t == tick { p.accent } else { p.text_secondary })));
        for (lane, id) in ids.iter().enumerate() {
            let y = LANES_TOP + lane as f32 * LANE_STEP + (LANE_STEP - LANE_HEIGHT) / 2.0 + 5.0;
            for (j, e) in cell(s.events(), id, t).into_iter().enumerate() {
                track = track.child(chip(p, e, x + 6.0 + j as f32 * CHIP_STEP, y, format!("chip-{t}-{lane}-{j}")));
            }
        }
    }
    // the veil over what hasn't played yet, and the playhead
    let head = s.pos * slot - pan;
    if ticks > 0 {
        track = track
            .child(el().key("veil").absolute(head.max(0.0), 0.0).size((ticks as f32 * slot - pan - head).max(0.0), height).fill(p.panel.alpha(0.6)))
            .child(el().key("playhead").absolute(head - 1.0, 4.0).size(2.0, height - 8.0).radius(1.0).fill(p.accent));
    }
    let track = track
        .cursor(Cursor::Default)
        .pointer_buttons([PointerButton::Middle])
        .on_drag(move |s: &mut State, d, tx| match d.phase {
            Phase::Down => {
                s.drag_button = tx.button();
                d.data = s.pan;
            }
            Phase::Move => {
                if s.drag_button == PointerButton::Middle {
                    s.follow = false;
                    s.pan = (d.data - d.dx).clamp(0.0, max_pan(s));
                }
            }
            Phase::Up => {
                if s.drag_button == PointerButton::Primary && d.dx.abs() < 4.0 && s.ticks() > 0 {
                    let at = (d.x + s.pan) / slot_width(s);
                    s.seek(((at - 0.2).ceil().max(1.0)) as u32);
                }
            }
        })
        .on_wheel(|s: &mut State, e, _| {
            let d = if e.dx.abs() > e.dy.abs() { e.dx } else if e.mods.shift { e.dy } else { return false };
            s.follow = false;
            s.pan = (s.pan - d).clamp(0.0, max_pan(s));
            true
        });

    let hint = text("Middle-drag or Shift-scroll to pan · click a tick to jump").font(crate::style::sized(type_::LABEL, 11.0)).color(p.text_secondary);
    col().key("timeline").w_full().h(height + 22.0).fill(p.panel).border_sides([1.0, 0.0, 0.0, 0.0], p.border)
        .child(row().w_full().h(height).child(labels).child(track).child(el().w(TRACK_RIGHT)))
        .child(row().px(16.0).h(22.0).center_y().child(hint))
}
