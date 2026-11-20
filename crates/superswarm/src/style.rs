//! Colours and small shared widgets.

use rune::tok::{self, type_};
use rune::{Color, El, el, text};
use swarm_core::{Mood, Sentiment};

use crate::State;

/// sRGB hex (0xRRGGBB) to rune's linear colour.
pub fn rgb(hex: u32) -> Color {
    let d = |v: u32| {
        let c = v as f32 / 255.0;
        if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    };
    Color { r: d(hex >> 16 & 0xff), g: d(hex >> 8 & 0xff), b: d(hex & 0xff), a: 1.0 }
}

const AGENTS: [u32; 6] = [0x0077FF, 0xFFA500, 0x12A594, 0x8E4EC6, 0xD6409F, 0x5B5BD6];

#[derive(Clone)]
pub struct Palette {
    pub dark: bool,
    pub bg: Color,
    pub panel: Color,
    pub card: Color,
    pub chip: Color,
    pub border: Color,
    pub edge: Color,
    pub text: Color,
    pub text_secondary: Color,
    pub accent: Color,
    pub hover: Color,
    pub error: Color,
    pub ink: Color,
    ids: Vec<String>,
}

impl Palette {
    pub fn new(dark: bool, ids: &[String]) -> Self {
        let t = tok::theme(dark);
        Palette {
            dark,
            bg: if dark { rgb(0x111214) } else { rgb(0xFAFAFA) },
            panel: if dark { rgb(0x17181B) } else { rgb(0xFFFFFF) },
            card: t.card,
            chip: if dark { rgb(0x26272B) } else { rgb(0xF0F0F2) },
            border: if dark { rgb(0x2A2B30) } else { rgb(0xE4E4E7) },
            edge: if dark { rgb(0x3A3B40) } else { rgb(0xD4D4D8) },
            text: t.text,
            text_secondary: t.text_secondary,
            accent: rgb(0x0077FF),
            hover: t.hover,
            error: rgb(0xDC2626),
            ink: if dark { rgb(0xF4F4F5) } else { rgb(0x18181B) },
            ids: ids.to_vec(),
        }
    }

    pub fn agent(&self, id: &str) -> Color {
        let i = self.ids.iter().position(|a| a == id).unwrap_or(self.ids.len());
        rgb(AGENTS[i % AGENTS.len()])
    }
}

pub fn mood_color(mood: Mood) -> Color {
    match mood {
        Mood::Positive => rgb(0x16A34A),
        Mood::Neutral => rgb(0xA1A1AA),
        Mood::Negative => rgb(0xDC2626),
    }
}

pub fn sentiment_color(s: Option<Sentiment>) -> Option<Color> {
    s.map(|s| mood_color(s.label))
}

/// Two-letter initials of an id: "principal_chen" → "PC", "alvarez" → "AL".
pub fn initials(id: &str) -> String {
    let parts: Vec<&str> = id.split(['_', '-']).filter(|p| !p.is_empty()).collect();
    let s: String = if parts.len() > 1 {
        parts.iter().take(2).filter_map(|p| p.chars().next()).collect()
    } else {
        id.chars().take(2).collect()
    };
    s.to_uppercase()
}

pub fn button(p: &Palette, key: &str, label: &str, enabled: bool, f: impl Fn(&mut State) + 'static) -> El {
    let b = el()
        .key(key.to_owned())
        .px(10.0)
        .h(28.0)
        .center()
        .radius(6.0)
        .fill(p.chip)
        .child(text(label.to_owned()).font(type_::LABEL).color(if enabled { p.text } else { p.text_secondary.alpha(0.5) }));
    if enabled { b.hover(p.hover).cursor(rune::Cursor::Pointer).on_press(f) } else { b.opacity(0.6) }
}

pub fn primary_button(p: &Palette, key: &str, label: &str, enabled: bool, f: impl Fn(&mut State) + 'static) -> El {
    let b = el()
        .key(key.to_owned())
        .px(16.0)
        .h(34.0)
        .center()
        .radius(8.0)
        .fill(if enabled { p.accent } else { p.chip })
        .child(text(label.to_owned()).font(type_::TITLE).color(if enabled { Color::WHITE } else { p.text_secondary }));
    if enabled { b.cursor(rune::Cursor::Pointer).on_press(f) } else { b }
}

pub fn dot(c: Color, size: f32) -> El {
    el().size(size, size).radius(size / 2.0).fill(c)
}

pub fn section(p: &Palette, label: &str) -> El {
    text(label.to_uppercase()).font(type_::SECTION).color(p.text_secondary)
}

pub fn sized(style: rune::TextStyle, size: f32) -> rune::TextStyle {
    rune::TextStyle { size, ..style }
}
