//! GBNF grammars (llama.cpp's format) that pin each model call to the JSON we parse. A small
//! model can't then invent a recipient, call `finish` when it isn't the goal, or break the JSON.

use std::collections::BTreeSet;

const COMMON: &str = r#"
ws ::= "" | " " | "\n" [ ]{0,8}
string ::= "\"" char* "\""
char ::= [^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F])
"#;

fn quoted_alternatives(values: impl IntoIterator<Item = impl AsRef<str>>) -> String {
    values.into_iter().map(|v| format!(r#""\"{}\"""#, v.as_ref())).collect::<Vec<_>>().join(" | ")
}

/// {"action":"send","messages":[{"to":<peer>,"content":"…"}, …]} | {"action":"wait"} | {"action":"finish","result":"…"}
pub fn decision(peers: &BTreeSet<String>, can_finish: bool, can_wait: bool) -> String {
    let mut actions = Vec::new();
    if !peers.is_empty() {
        actions.push("send");
    }
    if can_wait || actions.is_empty() && !can_finish {
        actions.push("wait");
    }
    if can_finish {
        actions.push("finish");
    }
    let mut g = format!(r#"root ::= "{{" ws "\"action\"" ws ":" ws ({}) ws "}}""#, actions.join(" | "));
    if actions.contains(&"wait") {
        g += "\nwait ::= \"\\\"wait\\\"\"";
    }
    if !peers.is_empty() {
        g += r#"
send ::= "\"send\"" ws "," ws "\"messages\"" ws ":" ws "[" ws msg (ws "," ws msg)* ws "]"
msg ::= "{" ws "\"to\"" ws ":" ws peer ws "," ws "\"content\"" ws ":" ws string ws "}""#;
        g += &format!("\npeer ::= {}", quoted_alternatives(peers));
    }
    if can_finish {
        g += r#"
finish ::= "\"finish\"" ws "," ws "\"result\"" ws ":" ws string"#;
    }
    g + COMMON
}

/// The planner's swarm design, in a fixed key order. `coordinator` comes first so the model
/// commits to who runs the simulation before listing everyone; it is matched to an agent after.
pub fn plan() -> String {
    r#"root ::= "{" ws "\"name\"" ws ":" ws string ws "," ws "\"description\"" ws ":" ws string ws "," ws "\"coordinator\"" ws ":" ws id ws "," ws "\"agents\"" ws ":" ws agents ws "," ws "\"edges\"" ws ":" ws edges ws "," ws "\"prompt\"" ws ":" ws string ws "}"
agents ::= "[" ws agent (ws "," ws agent){1,7} ws "]"
agent ::= "{" ws "\"id\"" ws ":" ws id ws "," ws "\"title\"" ws ":" ws string ws "," ws "\"role\"" ws ":" ws string ws "," ws "\"context\"" ws ":" ws string ws "}"
edges ::= "[" ws edge (ws "," ws edge)* ws "]"
edge ::= "[" ws id ws "," ws id ws "]"
id ::= "\"" [a-z] [a-z0-9_]{0,23} "\""
"#
    .to_owned()
        + COMMON
}

/// {"happened":"…","situation":"…"}
pub fn summary() -> String {
    r#"root ::= "{" ws "\"happened\"" ws ":" ws string ws "," ws "\"situation\"" ws ":" ws string ws "}""#.to_owned() + COMMON
}
