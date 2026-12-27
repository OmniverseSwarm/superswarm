//! The agent graph: nodes float, kept apart by an elliptical minimum-distance field; edges are
//! quadratic Béziers; this tick's messages fly along them as packets coloured by sentiment.

use std::collections::BTreeSet;

use rune::tok::type_;
use rune::{Color, Cursor, El, LineCap, Path, Shape, canvas, col, el, row, text};
use swarm_core::{EventKind, Mood, Sentiment, Status};

use crate::State;
use crate::style::{Palette, dot, initials, mood_color, sentiment_color};

const NODE_RADIUS: f32 = 28.0;
const MIN_X: f32 = 180.0;
const MIN_Y: f32 = 115.0;
const HEADER: f32 = 70.0;
const LABEL: f32 = 80.0;
const SIDE: f32 = 90.0;
const WANDER: f32 = 6.0;
const PUSH: f32 = 5.0;
const DAMPING: f32 = 2.5;
const TRAVEL: f32 = 1.4;
const PERIOD: f32 = 2.4;
const PULSE: f32 = 0.6;

fn hash(s: &str) -> f32 {
    s.bytes().fold(7u32, |h, b| h.wrapping_mul(31).wrapping_add(b as u32)) as f32 % 1000.0
}

/// Place new agents (goal at the centre, the rest on an ellipse) and integrate one step.
pub fn step(s: &mut State, dt: f32) {
    let ids = s.agent_ids();
    let [w, h] = s.graph_size.get();
    let center = [w / 2.0, HEADER + (h - HEADER - LABEL) / 2.0];
    let others = ids.len().saturating_sub(1).max(1) as f32;
    for (i, id) in ids.iter().enumerate() {
        s.nodes.entry(id.clone()).or_insert_with(|| {
            let pos = if i == 0 {
                center
            } else {
                let a = (i - 1) as f32 / others * std::f32::consts::TAU - std::f32::consts::FRAC_PI_2;
                [center[0] + a.cos() * (w * 0.32).max(MIN_X), center[1] + a.sin() * (h * 0.3).max(MIN_Y * 0.9)]
            };
            crate::Node { pos, vel: [0.0, 0.0] }
        });
    }
    if dt <= 0.0 {
        return;
    }
    let snapshot: Vec<(String, [f32; 2])> = ids.iter().filter_map(|id| s.nodes.get(id).map(|n| (id.clone(), n.pos))).collect();
    let (lo, hi) = ([SIDE, HEADER], [w - SIDE, h - LABEL]);
    for (id, pos) in &snapshot {
        let seed = hash(id);
        let t = s.time * 0.35 + seed;
        let mut a = [WANDER * (t.sin() + (t * 1.7).cos() * 0.5), WANDER * ((t * 0.8).cos() + (t * 1.3).sin() * 0.5)];
        for (other, q) in &snapshot {
            if other == id {
                continue;
            }
            let (dx, dy) = ((pos[0] - q[0]) / MIN_X, (pos[1] - q[1]) / MIN_Y);
            let d = (dx * dx + dy * dy).sqrt().max(1e-3);
            if d < 1.0 {
                a[0] += dx / d * (1.0 - d) * PUSH * MIN_X;
                a[1] += dy / d * (1.0 - d) * PUSH * MIN_Y;
            }
        }
        for k in 0..2 {
            if pos[k] < lo[k] {
                a[k] += (lo[k] - pos[k]) * 4.0;
            }
            if pos[k] > hi[k].max(lo[k]) {
                a[k] += (hi[k].max(lo[k]) - pos[k]) * 4.0;
            }
        }
        if let Some(n) = s.nodes.get_mut(id) {
            let damp = (-DAMPING * dt).exp();
            for k in 0..2 {
                n.vel[k] = (n.vel[k] + a[k] * dt) * damp;
                n.pos[k] += n.vel[k] * dt;
            }
        }
    }
}

fn circle(c: [f32; 2], r: f32) -> Vec<[f32; 2]> {
    (0..=28).map(|i| {
        let a = i as f32 / 28.0 * std::f32::consts::TAU;
        [c[0] + a.cos() * r, c[1] + a.sin() * r]
    }).collect()
}

/// Rim-to-rim quadratic curve from a to b, bowed to the left by `bend` of its length.
fn curve(a: [f32; 2], b: [f32; 2], bend: f32) -> ([f32; 2], [f32; 2], [f32; 2]) {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let len = (dx * dx + dy * dy).sqrt().max(1.0);
    let (ux, uy) = (dx / len, dy / len);
    let mid = [(a[0] + b[0]) / 2.0 + uy * len * bend, (a[1] + b[1]) / 2.0 - ux * len * bend];
    let rim = NODE_RADIUS + 4.0;
    let toward = |from: [f32; 2], to: [f32; 2]| {
        let (x, y) = (to[0] - from[0], to[1] - from[1]);
        let l = (x * x + y * y).sqrt().max(1.0);
        [from[0] + x / l * rim, from[1] + y / l * rim]
    };
    (toward(a, mid), mid, toward(b, mid))
}

fn bezier((p0, c, p1): ([f32; 2], [f32; 2], [f32; 2]), t: f32) -> [f32; 2] {
    let u = 1.0 - t;
    [u * u * p0[0] + 2.0 * u * t * c[0] + t * t * p1[0], u * u * p0[1] + 2.0 * u * t * c[1] + t * t * p1[1]]
}

fn ease(t: f32) -> f32 {
    if t < 0.5 { 4.0 * t * t * t } else { 1.0 - (-2.0 * t + 2.0).powi(3) / 2.0 }
}

/// The agent's mood: its last send or finish up to `tick`.
pub fn agent_sentiment(s: &State, id: &str, tick: u32) -> Option<Sentiment> {
    s.events().iter().rev()
        .find(|e| e.event.tick <= tick && e.event.agent == id && matches!(e.event.kind, EventKind::Send | EventKind::Finish))
        .and_then(|e| e.sentiment)
}

fn shapes(s: &State, p: &Palette) -> Shape {
    let [w, h] = s.graph_size.get();
    let tick = s.tick();
    let pos = |id: &str| s.nodes.get(id).map(|n| n.pos);
    let mut shape = Shape::new();
    let Some(project) = s.run.as_ref().and_then(|r| r.project.as_ref()) else { return shape.view_box(w, h) };

    // base edges, one per connected pair
    let mut pairs = BTreeSet::new();
    for (a, b) in &project.edges {
        pairs.insert(if a < b { (a.clone(), b.clone()) } else { (b.clone(), a.clone()) });
    }
    for (a, b) in &pairs {
        if let (Some(pa), Some(pb)) = (pos(a), pos(b)) {
            let (p0, c, p1) = curve(pa, pb, 0.15);
            shape = shape.stroke_path(&Path::new().move_to(p0).quad_to(c, p1), 1.0, LineCap::Round, p.edge);
        }
    }

    // halos: agents waiting on the model, pulsing
    if let Some(run) = &s.run {
        for id in &run.thinking {
            if let Some(c) = pos(id) {
                let k = 0.5 + 0.5 * (s.time * 4.0).sin();
                shape = shape.fill(circle(c, NODE_RADIUS + 8.0 + 3.0 * k), p.agent(id).alpha(0.10 + 0.10 * k));
            }
        }
    }

    // this tick's sends, as curves with packets
    let looping = !s.playing || s.pos >= s.ticks() as f32;
    let progress = if looping { s.time % PERIOD } else { s.phase() * SECONDS_PER_TICK_F };
    let travel = (progress / TRAVEL).clamp(0.0, 1.0);
    let arrived = ((progress - TRAVEL) / PULSE).clamp(0.0, 1.0);
    for e in s.events().iter().filter(|e| e.event.tick == tick && e.event.kind == EventKind::Send) {
        let Some(to) = e.event.peer.as_deref() else { continue };
        let (Some(a), Some(b)) = (pos(&e.event.agent), pos(to)) else { continue };
        let c = curve(a, b, 0.22);
        let color = p.agent(&e.event.agent);
        shape = shape.stroke_path(&Path::new().move_to(c.0).quad_to(c.1, c.2), 2.0, LineCap::Round, color.alpha(0.45));
        let mood = sentiment_color(e.sentiment).unwrap_or(mood_color(Mood::Neutral));
        if travel < 1.0 {
            let t = ease(travel);
            for k in (1..=4).rev() {
                let tt = (t - k as f32 * 0.035).max(0.0);
                shape = shape.fill(circle(bezier(c, tt), 5.0 - k as f32 * 0.8), mood.alpha(0.5 - k as f32 * 0.1));
            }
            shape = shape.fill(circle(bezier(c, t), 5.0), mood);
        } else if arrived < 1.0 {
            let ring = circle(b, NODE_RADIUS + 4.0 + arrived * 14.0);
            shape = shape.stroke(ring, 2.0, mood.alpha(1.0 - arrived));
        }
    }
    shape.view_box(w, h)
}

const SECONDS_PER_TICK_F: f32 = crate::SECONDS_PER_TICK;

fn node(s: &State, p: &Palette, id: &str, title: &str, role: &str) -> El {
    let Some(n) = s.nodes.get(id) else { return el() };
    let tick = s.tick();
    let mood = sentiment_color(agent_sentiment(s, id, tick));
    let active = tick == 0 || crate::involved(s.events(), tick, id) || s.run.as_ref().is_some_and(|r| r.thinking.contains(id));
    let selected = s.selected.as_deref() == Some(id);
    let goal = s.run.as_ref().and_then(|r| r.project.as_ref()).is_some_and(|pr| pr.goal == id);
    let color = p.agent(id);
    let owned = id.to_owned();
    let circle = el()
        .key("dot")
        .size(NODE_RADIUS * 2.0, NODE_RADIUS * 2.0)
        .radius(NODE_RADIUS)
        .center()
        .fill(color)
        .border(if mood.is_some() { 3.0 } else if selected { 2.0 } else { 0.0 }, mood.unwrap_or(p.ink))
        .child(text(initials(id)).font(crate::style::sized(type_::TITLE, 14.0)).color(Color::WHITE));
    let label = col()
        .key("label")
        .w(150.0)
        .items_center()
        .child(text(if goal { format!("{id} ★") } else { id.to_owned() }).font(type_::TITLE).color(if selected { p.accent } else { p.text }).truncate())
        .child(text(title.to_owned()).font(type_::LABEL).color(p.text_secondary).truncate());
    col()
        .key(format!("node-{id}"))
        .absolute(n.pos[0] - 75.0, n.pos[1] - NODE_RADIUS)
        .w(150.0)
        .gap(6.0)
        .items_center()
        .opacity(if active { 1.0 } else { 0.45 })
        .child(circle)
        .child(label)
        .cursor(Cursor::Pointer)
        .help(format!("{title}\n{role}"))
        .on_press(move |s: &mut State| s.selected = if s.selected.as_deref() == Some(&owned) { None } else { Some(owned.clone()) })
}

fn legend(p: &Palette) -> El {
    let item = |m: Mood, label: &str| row().gap(6.0).center_y().child(dot(mood_color(m), 8.0)).child(text(label.to_owned()).font(type_::LABEL).color(p.text_secondary));
    row().key("legend").pin(Some(16.0), None, None, Some(12.0)).gap(14.0).center_y()
        .child(item(Mood::Positive, "Positive"))
        .child(item(Mood::Neutral, "Neutral"))
        .child(item(Mood::Negative, "Negative"))
        .child(text("· ring = latest message tone, ★ = coordinator").font(type_::LABEL).color(p.text_secondary))
}

pub fn view(s: &State, p: &Palette) -> El {
    let [w, h] = s.graph_size.get();
    let mut g = el().key("graph").w_full().grow(1.0).min_h(240.0).clip_rounded(0.0)
        .child(canvas(shapes(s, p)).key("edges").absolute(0.0, 0.0).size(w, h));
    if let Some(project) = s.run.as_ref().and_then(|r| r.project.as_ref()) {
        for a in &project.agents {
            g = g.child(node(s, p, &a.id, &a.title, &a.role));
        }
        g = g.child(legend(p));
    } else {
        let msg = match s.run.as_ref().map(|r| r.status) {
            Some(Status::Failed) => "The swarm couldn't be planned.",
            Some(Status::Stopped) => "Stopped before the agents were ready.",
            _ => "Gemma is reading the documents and casting the agents…",
        };
        g = g.child(col().key("planning").w_full().h_full().center().child(text(msg).font(type_::BODY).color(p.text_secondary)));
    }
    g
}
