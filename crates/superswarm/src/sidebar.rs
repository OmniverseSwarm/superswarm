//! The full-height sidebar: the narrated world summary, then the selected agent's history.

use rune::tok::type_;
use rune::{Cursor, El, ScrollSpec, col, el, row, text};
use swarm_core::{EventKind, Status};

use crate::State;
use crate::style::{Palette, dot, section, sentiment_color};

fn world(s: &State, p: &Palette) -> El {
    let tick = s.tick();
    let run = s.run.as_ref();
    let summaries: Vec<_> = run.map_or_else(Vec::new, |r| r.summaries.iter().filter(|x| x.tick <= tick).collect());
    let situation = summaries.last().map(|x| x.situation.clone())
        .or_else(|| run.and_then(|r| r.project.as_ref()).map(|p| p.description.clone()))
        .unwrap_or_else(|| if s.live() { "Planning the swarm…" } else { "No agents were designed." }.into());
    let now = summaries.iter().find(|x| x.tick == tick).map(|x| x.happened.clone());

    let mut c = col().key("world").gap(10.0)
        .child(section(p, "World"))
        .child(text(situation).key("situation").font(type_::BODY).color(p.text).wrap());
    let now_text = match now {
        Some(h) => h,
        None if tick > 0 && tick == s.ticks() && run.is_some_and(|r| r.status == Status::Running) => "Narrating…".into(),
        None if tick == 0 => "Nothing has happened yet.".into(),
        None => "No summary for this tick.".into(),
    };
    c = c.child(
        col().key("now").padding(12.0).gap(6.0).radius(8.0).fill(p.accent.alpha(0.08)).border(1.0, p.accent.alpha(0.25))
            .child(text(if tick > 0 { format!("THIS TICK · {tick}") } else { "THIS TICK".into() }).font(type_::SECTION).color(p.accent))
            .child(text(now_text).font(type_::BODY).color(p.text).wrap()),
    );
    let earlier: Vec<_> = summaries.iter().rev().filter(|x| x.tick < tick).collect();
    if !earlier.is_empty() {
        let mut list = col().key("earlier").gap(6.0).child(section(p, "Earlier"));
        for x in earlier {
            let t = x.tick;
            list = list.child(
                row().key(format!("earlier-{t}")).gap(8.0).items_start()
                    .child(el().key("jump").w(34.0).h(20.0).center().radius(5.0).fill(p.chip).hover(p.hover).cursor(Cursor::Pointer)
                        .child(text(format!("T{t}")).font(crate::style::sized(type_::LABEL, 11.0)).color(p.text_secondary))
                        .on_press(move |s: &mut State| s.seek(t)))
                    .child(text(x.happened.clone()).font(type_::LABEL).color(p.text_secondary).wrap().grow(1.0).min_w(0.0)),
            );
        }
        c = c.child(list);
    }
    c
}

fn agent(s: &State, p: &Palette) -> El {
    let Some(project) = s.run.as_ref().and_then(|r| r.project.as_ref()) else { return el() };
    let id = s.selected.clone().unwrap_or_else(|| project.goal.clone());
    let Some(a) = project.agents.iter().find(|a| a.id == id) else { return el() };
    let tick = s.tick();
    let c = col().key("agent").gap(10.0)
        .child(section(p, if s.selected.is_some() { "Agent" } else { "Coordinator · click a node for another agent" }))
        .child(row().gap(8.0).center_y().child(dot(p.agent(&a.id), 12.0))
            .child(text(a.id.clone()).font(crate::style::sized(type_::TITLE, 15.0)).color(p.text))
            .child(text(a.title.clone()).font(type_::LABEL).color(p.text_secondary).truncate()))
        .child(text(a.role.clone()).key("role").font(type_::LABEL).color(p.text_secondary).wrap())
        .child(col().key("context").padding(10.0).radius(8.0).fill(p.chip)
            .child(text(format!("Knows at the start: {}", a.context)).font(type_::LABEL).color(p.text).wrap()));
    let history: Vec<_> = s.events().iter().filter(|e| e.event.agent == a.id && e.event.tick <= tick).collect();
    let mut list = col().key("history").gap(8.0).child(section(p, &format!("History · {}", history.len())));
    for (i, e) in history.iter().rev().enumerate() {
        let color = match e.event.kind {
            EventKind::Error => p.error,
            EventKind::Receive => p.text_secondary,
            _ => p.text,
        };
        let mut r = row().key(format!("h-{i}")).gap(8.0).items_start()
            .child(text(format!("T{}", e.event.tick)).font(crate::style::sized(type_::LABEL, 11.0)).color(p.text_secondary).w(26.0));
        r = r.child(match sentiment_color(e.sentiment) {
            Some(m) => el().mt(4.0).child(dot(m, 7.0)),
            None => el().w(7.0),
        });
        list = list.child(r.child(text(crate::describe(e)).font(type_::LABEL).color(color).wrap().grow(1.0).min_w(0.0)));
    }
    c.child(list)
}

/// The result text laid out: the decision, then each titled list (see `swarm_core::controller`)
/// as rows led by the agent's color and name, so who said or does what reads at a glance.
fn result(text_: &str, agents: &[String], p: &Palette) -> El {
    use swarm_core::controller::{DISSENT, HEARD, NEXT_STEPS};
    let mut blocks = text_.split("\n\n");
    let mut c = col().gap(14.0).child(text(blocks.next().unwrap_or_default().to_owned()).font(type_::TITLE).color(p.text).wrap());
    for (b, block) in blocks.enumerate() {
        let (title, body) = block.split_once(':').unwrap_or(("", block));
        if ![NEXT_STEPS, HEARD, DISSENT].contains(&title) {
            c = c.child(text(block.to_owned()).font(type_::BODY).color(p.text).wrap());
            continue;
        }
        let mut list = col().key(format!("result-{b}")).gap(6.0).child(section(p, title));
        if title == DISSENT {
            list = list.child(text(body.trim().to_owned()).font(type_::BODY).color(p.text).wrap());
        }
        for (i, line) in body.lines().filter_map(|l| l.strip_prefix("- ")).enumerate() {
            let (who, what) = match line.split_once(": ") {
                Some((who, what)) if who.len() <= 32 => (Some(who), what),
                _ => (None, line),
            };
            let mut r = row().key(format!("r-{i}")).gap(8.0).items_start();
            r = match who {
                Some(w) if agents.iter().any(|a| a == w) => r.child(el().mt(5.0).child(dot(p.agent(w), 7.0))),
                _ => r.child(el().w(7.0)),
            };
            let mut line_ = col().gap(1.0).grow(1.0).min_w(0.0);
            if let Some(w) = who {
                line_ = line_.child(text(w.to_owned()).font(type_::LABEL).color(p.text_secondary));
            }
            list = list.child(r.child(line_.child(text(what.to_owned()).font(type_::BODY).color(p.text).wrap())));
        }
        c = c.child(list);
    }
    c
}

fn outcome(s: &State, p: &Palette) -> Option<El> {
    let run = s.run.as_ref()?;
    match run.status {
        Status::Finished if s.tick() == s.ticks() => Some(
            col().key("result").padding(12.0).gap(6.0).radius(8.0).fill(crate::style::rgb(0x16A34A).alpha(0.10))
                .border(1.0, crate::style::rgb(0x16A34A).alpha(0.4))
                .child(section(p, "Result"))
                .child(result(run.result.as_deref().unwrap_or_default(), &run.project.as_ref().map_or_else(Vec::new, |p| p.agents.iter().map(|a| a.id.clone()).collect()), p)),
        ),
        Status::Failed => Some(
            col().key("error").padding(12.0).gap(6.0).radius(8.0).fill(p.error.alpha(0.10)).border(1.0, p.error.alpha(0.4))
                .child(section(p, "Run failed"))
                .child(text(run.error.clone().unwrap_or_default()).font(type_::BODY).color(p.text).wrap()),
        ),
        _ => None,
    }
}

pub fn view(s: &State, p: &Palette) -> El {
    let mut c = col().key("sidebar-content").w_full().padding(18.0).gap(22.0);
    if let Some(o) = outcome(s, p) {
        c = c.child(o);
    }
    c = c.child(world(s, p)).child(el().h(1.0).w_full().fill(p.border)).child(agent(s, p));
    col().key("sidebar").w(384.0).h_full().fill(p.panel).border_sides([0.0, 0.0, 0.0, 1.0], p.border)
        .child(col().key("sidebar-scroll").w_full().grow(1.0).min_h(0.0).scroll(ScrollSpec { stick_bottom: false }).child(c))
}
