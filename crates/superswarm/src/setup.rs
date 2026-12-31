//! The start screen: a goal, the documents the swarm is built from, and the model's status.

use std::path::PathBuf;

use rune::tok::type_;
use rune::{El, FileDialogOptions, ScrollSpec, col, el, row, text, text_input};

use swarm_core::controller::MAX_DOCUMENT_CHARS;

use crate::engine::{self, ModelStatus};
use crate::style::{Palette, button, primary_button, section};
use crate::State;

/// Bundled scenario documents, wherever this checkout keeps them.
pub fn scenarios() -> Vec<PathBuf> {
    let root = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."));
    let dirs = [PathBuf::from("scenarios"), root.join("scenarios"), root.join("archive/backend/superswarm/scenarios"), root.join("backend/superswarm/scenarios")];
    for dir in dirs {
        if let Ok(entries) = std::fs::read_dir(&dir) {
            let mut files: Vec<PathBuf> = entries.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "md")).collect();
            if !files.is_empty() {
                files.sort();
                return files;
            }
        }
    }
    Vec::new()
}

fn gb(bytes: u64) -> String {
    format!("{:.2} GB", bytes as f64 / 1e9)
}

/// 24000 → "24,000".
fn thousands(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// A warning when the planner won't see all of `documents`.
fn limit_warning(documents: &str) -> Option<String> {
    let chars = documents.chars().count();
    (chars > MAX_DOCUMENT_CHARS).then(|| format!("Only the first {} of {} characters will be read.", thousands(MAX_DOCUMENT_CHARS), thousands(chars)))
}

fn model_line(s: &State, p: &Palette) -> El {
    let download = |label: &str| {
        el().key("download").self_start().px(10.0).h(26.0).center().radius(6.0).fill(p.accent).cursor(rune::Cursor::Pointer)
            .child(text(label.to_owned()).font(type_::LABEL).color(rune::Color::WHITE))
            .on_press(|s: &mut State| s.download_model())
    };
    let (label, color) = match &s.model {
        ModelStatus::Loading if s.requests.is_none() => ("Model off (demo or headless)".to_owned(), p.text_secondary),
        ModelStatus::Loading => (format!("Loading Gemma 4 E2B from {}…", engine::model_path().display()), p.text_secondary),
        ModelStatus::Missing => (format!("Gemma 4 E2B isn't downloaded yet ({}, saved to {}).", gb(engine::MODEL_BYTES), engine::model_path().display()), p.text_secondary),
        ModelStatus::Downloading { done, total } => (format!("Downloading Gemma 4 E2B… {} of {}", gb(*done), gb(*total)), p.accent),
        ModelStatus::Ready | ModelStatus::Busy => ("Gemma 4 E2B ready".to_owned(), crate::style::rgb(0x16A34A)),
        ModelStatus::Failed(e) => (format!("Model unavailable: {e}"), p.error),
    };
    let mut c = col().key("model").gap(8.0).w_full()
        .child(row().gap(8.0).center_y().child(crate::style::dot(color, 8.0)).child(text(label).font(type_::LABEL).color(p.text_secondary).wrap().grow(1.0).min_w(0.0)));
    match &s.model {
        ModelStatus::Missing => c = c.child(download(&format!("Download model ({})", gb(engine::MODEL_BYTES)))),
        ModelStatus::Failed(_) if !engine::model_path().exists() => c = c.child(download("Retry download")),
        ModelStatus::Downloading { done, total } => {
            let frac = (*done as f32 / (*total).max(1) as f32).clamp(0.0, 1.0);
            c = c.child(el().key("progress").w(240.0).h(4.0).radius(2.0).fill(p.chip)
                .child(el().w(240.0 * frac).h(4.0).radius(2.0).fill(p.accent)));
        }
        _ => {}
    }
    c
}

pub fn view(s: &State, p: &Palette) -> El {
    let goal = text_input(&s.goal, type_::BODY)
        .color(p.text) // rune's input text defaults to white, unreadable on the light theme
        .key("goal")
        .on_edit(|s: &mut State| &mut s.goal)
        .on_submit(|s: &mut State, _| s.start_run())
        .placeholder("What should the swarm work out? e.g. Decide how the school should respond.", p.text_secondary)
        .caret(p.accent, p.accent.alpha(0.3))
        .w_full()
        .min_h(60.0)
        .padding(10.0)
        .radius(8.0)
        .fill(p.bg)
        .border(1.0, p.border);

    let mut docs = col().key("docs").gap(6.0);
    for (i, d) in s.docs.iter().enumerate() {
        let name = d.name.clone();
        docs = docs.child(
            row().key(format!("doc-{i}")).h(32.0).px(10.0).gap(8.0).center_y().radius(6.0).fill(p.chip)
                .child(text(d.name.clone()).font(type_::LABEL).color(p.text).grow(1.0).truncate())
                .child(text(format!("{} chars", thousands(d.text.chars().count()))).font(type_::LABEL).color(p.text_secondary))
                .child(text("Remove").key("remove").font(type_::LABEL).color(p.text_secondary).cursor(rune::Cursor::Pointer)
                    .on_press(move |s: &mut State| s.docs.retain(|d| d.name != name))),
        );
    }

    if let Some(warning) = limit_warning(&s.documents()) {
        docs = docs.child(text(warning).key("limit").font(type_::LABEL).color(p.error).wrap());
    }

    let drop = col()
        .key("drop")
        .w_full()
        .h(84.0)
        .center()
        .gap(8.0)
        .radius(8.0)
        .border(if s.drop_over { 2.0 } else { 1.0 }, if s.drop_over { p.accent } else { p.border })
        .fill(if s.drop_over { p.accent.alpha(0.08) } else { p.bg })
        .child(text("Drop Markdown or text files here").font(type_::BODY).color(p.text_secondary))
        .child(
            el().key("choose").px(10.0).h(26.0).center().radius(6.0).fill(p.chip).hover(p.hover).cursor(rune::Cursor::Pointer)
                .child(text("Choose file…").font(type_::LABEL).color(p.text))
                .on_press(|_: &mut State, tx: &mut rune::Tx| {
                    let options = FileDialogOptions { title: "Add a document".into(), ..Default::default() }.filter("Documents", &["md", "txt", "markdown"]);
                    tx.open_file(options, |s: &mut State, answer, _| match answer {
                        Ok(Some(path)) => s.add_files(&[path]),
                        Ok(None) => {}
                        Err(e) => s.notice = Some(format!("File dialog failed: {e:?}")),
                    });
                }),
        )
        .on_drop_files(|s: &mut State, files, _| {
            s.drop_over = false;
            s.add_files(files);
        })
        .on_drop_hover(|s: &mut State, over, _| s.drop_over = over);

    let mut picks = row().key("scenarios").gap(6.0).flex_wrap();
    for path in scenarios() {
        let name = path.file_stem().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
        let key = format!("scenario-{name}");
        picks = picks.child(button(p, &key, &name, true, move |s: &mut State| s.add_files(std::slice::from_ref(&path))));
    }

    let ready = matches!(s.model, ModelStatus::Ready);
    let can_start = ready && !s.goal.text.trim().is_empty() && !s.docs.is_empty();
    let mut card = col()
        .key("card")
        .w_full()
        .max_w(680.0)
        .padding(28.0)
        .gap(14.0)
        .radius(14.0)
        .fill(p.panel)
        .border(1.0, p.border)
        .child(text("SuperSwarm").key("brand").font(crate::style::sized(type_::TITLE, 22.0)).color(p.text))
        .child(text("Gemma reads your documents, casts the people in them as agents, and lets them message each other until the coordinator has an answer. Everything runs on this machine.").font(type_::BODY).color(p.text_secondary).wrap())
        .child(section(p, "Goal"))
        .child(goal)
        .child(section(p, "Documents"))
        .child(docs)
        .child(drop);
    if !scenarios().is_empty() {
        card = card.child(section(p, "Or add a bundled scenario")).child(picks);
    }
    if let Some(n) = &s.notice {
        card = card.child(text(n.clone()).key("notice").font(type_::LABEL).color(p.error).wrap());
    }
    card = card.child(
        row().key("footer").w_full().gap(12.0).center_y()
            .child(el().grow(1.0).min_w(0.0).child(model_line(s, p)))
            .child(primary_button(p, "start", "Start simulation", can_start, |s: &mut State| s.start_run())),
    );
    col().key("setup").w_full().h_full().fill(p.bg).scroll(ScrollSpec { stick_bottom: false })
        .child(col().w_full().padding(40.0).center().child(card))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thousands_are_separated_by_commas() {
        for (n, shown) in [(0, "0"), (999, "999"), (4_200, "4,200"), (27_000, "27,000"), (1_234_567, "1,234,567")] {
            assert_eq!(thousands(n), shown);
        }
    }

    #[test]
    fn warns_only_when_the_documents_pass_the_limit() {
        // two bytes each: the limit counts characters
        assert_eq!(limit_warning(&"é".repeat(MAX_DOCUMENT_CHARS)), None);
        assert_eq!(limit_warning(&"é".repeat(31_250)).as_deref(), Some("Only the first 24,000 of 31,250 characters will be read."));
    }
}
