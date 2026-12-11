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

/// {"action":"send","messages":[{"to":<peer>,"content":"…"}, …]} | {"action":"wait"} |
/// {"action":"finish","decision":"…","who_does_what":["…"],"input":[{"from":<peer>,"said":"…"}],"disagreement":"…"}
pub fn decision(peers: &BTreeSet<String>, can_finish: bool, can_wait: bool) -> String {
    decision_with(peers, true, can_finish, can_wait)
}

/// `decision`, optionally without `send` (a goal past its deadline may only finish).
pub fn decision_with(peers: &BTreeSet<String>, can_send: bool, can_finish: bool, can_wait: bool) -> String {
    let mut actions = Vec::new();
    if can_send && !peers.is_empty() {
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
    if actions.contains(&"send") {
        g += r#"
send ::= "\"send\"" ws "," ws "\"messages\"" ws ":" ws "[" ws msg (ws "," ws msg)* ws "]"
msg ::= "{" ws "\"to\"" ws ":" ws peer ws "," ws "\"content\"" ws ":" ws string ws "}""#;
    }
    if !peers.is_empty() {
        g += &format!("\npeer ::= {}", quoted_alternatives(peers));
    }
    if can_finish {
        // Structured, so a small model states an actual decision and credits only real input.
        g += r#"
finish ::= "\"finish\"" ws "," ws "\"decision\"" ws ":" ws string ws "," ws "\"who_does_what\"" ws ":" ws "[" ws step (ws "," ws step){0,5} ws "]" ws "," ws "\"input\"" ws ":" ws "[" ws (input (ws "," ws input)*)? ws "]" ws "," ws "\"disagreement\"" ws ":" ws string"#;
        g += "\nstep ::= \"{\" ws \"\\\"who\\\"\" ws \":\" ws string ws \",\" ws \"\\\"does\\\"\" ws \":\" ws string ws \"}\"";
        g += if peers.is_empty() {
            "\ninput ::= \"{\" ws \"\\\"from\\\"\" ws \":\" ws string ws \",\" ws \"\\\"said\\\"\" ws \":\" ws string ws \"}\""
        } else {
            "\ninput ::= \"{\" ws \"\\\"from\\\"\" ws \":\" ws peer ws \",\" ws \"\\\"said\\\"\" ws \":\" ws string ws \"}\""
        };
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
