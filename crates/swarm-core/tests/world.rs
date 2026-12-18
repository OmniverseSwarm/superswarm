use std::collections::BTreeSet;
use std::sync::Barrier;
use std::time::Duration;

use swarm_core::{Action, Agent, EventKind, Message, Turn, World};

fn star() -> World {
    let ids = ["hub", "a", "b", "c"];
    let mut edges = Vec::new();
    for p in &ids[1..] {
        edges.push(("hub".to_string(), p.to_string()));
        edges.push((p.to_string(), "hub".to_string()));
    }
    let mut world = World::new(ids.iter().map(|i| Agent::new(i, i, "role", "context")).collect(), &edges).unwrap();
    world.deliver(Message { sender: "user".into(), receiver: "hub".into(), content: "go".into() });
    world
}

fn send(to: &str, content: &str) -> Action {
    Action::Send { target: to.into(), content: content.into() }
}

fn heard(turn: &Turn<'_>) -> BTreeSet<String> {
    turn.agent.history.iter().chain(turn.messages).map(|m| m.sender.clone()).collect()
}

fn errors(world: &World) -> Vec<(u32, String, String)> {
    world.events.iter().filter(|e| e.kind == EventKind::Error).map(|e| (e.tick, e.agent.clone(), e.content.clone())).collect()
}

#[test]
fn hub_fans_out_and_finishes_after_everyone_reports() {
    let decide = |t: &Turn<'_>| -> Result<Vec<Action>, String> {
        if t.agent.id == "hub" {
            if t.messages.last().unwrap().sender == "user" {
                return Ok(t.peers.iter().map(|p| send(p, "report")).collect());
            }
            let peers: BTreeSet<String> = t.peers.iter().cloned().collect();
            return Ok(vec![if heard(t).is_superset(&peers) { Action::Finish { content: "plan".into() } } else { Action::Wait }]);
        }
        Ok(vec![send("hub", &format!("{} report", t.agent.id))])
    };
    let mut world = star();
    assert_eq!(world.run(&decide, "hub", 10, |_| {}).unwrap(), "plan");
    assert_eq!(world.steps, 3);
    assert!(errors(&world).is_empty());
    // the hub remembers the three messages it sent, not only what it received
    let sent = world.agent("hub").unwrap().history.iter().filter(|m| m.sender == "hub").count();
    assert_eq!(sent, 3);
}

#[test]
fn early_finish_is_rejected_with_a_notice_and_the_goal_recovers() {
    let decide = |t: &Turn<'_>| -> Result<Vec<Action>, String> {
        if t.agent.id != "hub" {
            return Ok(vec![send("hub", "r")]);
        }
        if t.messages.last().unwrap().content.starts_with("You cannot finish") {
            return Ok(t.peers.iter().map(|p| send(p, "q")).collect());
        }
        Ok(vec![Action::Finish { content: "plan".into() }])
    };
    let mut world = star();
    assert_eq!(world.run(&decide, "hub", 10, |_| {}).unwrap(), "plan");
    assert_eq!(errors(&world), vec![(1, "hub".into(), "you have not heard from a, b, c yet".into())]);
}

#[test]
fn only_the_goal_may_finish() {
    let decide = |t: &Turn<'_>| -> Result<Vec<Action>, String> {
        assert_eq!(t.can_finish, t.agent.id == "hub");
        if t.agent.id == "hub" {
            return Ok(t.peers.iter().map(|p| send(p, "q")).collect());
        }
        Ok(vec![Action::Finish { content: "mine".into() }])
    };
    let mut world = star();
    let _ = world.run(&decide, "hub", 2, |_| {});
    assert_eq!(errors(&world)[0].2, "only hub can finish; report to it or wait instead");
    // and it hears why on its next turn, with the hub's question still there to answer
    let inbox: Vec<&str> = world.agent("a").unwrap().inbox.iter().map(|m| m.sender.as_str()).collect();
    assert_eq!(inbox, ["hub", "system"]);
}

#[test]
fn invalid_combinations_are_refused() {
    let world = star();
    let cases: Vec<(Vec<Action>, &str)> = vec![
        (vec![], "expected an action"),
        (vec![send("a", "x"), Action::Wait], "only sends can be combined"),
        (vec![send("a", "x"), send("a", "y")], "one message per recipient"),
        (vec![send("nobody", "x")], "recipient is not a neighbor"),
        (vec![send("a", "  ")], "empty message"),
    ];
    for (actions, why) in cases {
        let mut w = star();
        let decide = move |t: &Turn<'_>| -> Result<Vec<Action>, String> {
            Ok(if t.agent.id == "hub" { actions.clone() } else { vec![Action::Wait] })
        };
        w.tick(&decide);
        assert_eq!(errors(&w)[0].2, why);
    }
    drop(world);
}

#[test]
fn agents_in_a_tick_decide_concurrently() {
    let barrier = Barrier::new(3); // only passes if a, b and c are deciding at once
    let decide = |t: &Turn<'_>| -> Result<Vec<Action>, String> {
        if t.agent.id == "hub" {
            if t.messages.last().unwrap().sender == "user" {
                return Ok(t.peers.iter().map(|p| send(p, "report")).collect());
            }
            return Ok(vec![Action::Finish { content: "done".into() }]);
        }
        barrier.wait();
        Ok(vec![send("hub", "ok")])
    };
    let mut world = star();
    assert_eq!(world.run(&decide, "hub", 10, |_| {}).unwrap(), "done");
}

#[test]
fn events_stay_in_agent_order_whatever_finishes_first() {
    let decide = |t: &Turn<'_>| -> Result<Vec<Action>, String> {
        if t.agent.id == "hub" {
            if t.messages.last().unwrap().sender == "user" {
                return Ok(t.peers.iter().map(|p| send(p, "report")).collect());
            }
            return Ok(vec![Action::Finish { content: "done".into() }]);
        }
        let delay = match t.agent.id.as_str() { "a" => 60, "b" => 30, _ => 0 };
        std::thread::sleep(Duration::from_millis(delay)); // c answers first, a last
        Ok(vec![send("hub", &format!("{} ok", t.agent.id))])
    };
    let mut world = star();
    world.run(&decide, "hub", 10, |_| {}).unwrap();
    let tick2: Vec<&str> =
        world.events.iter().filter(|e| e.tick == 2 && e.kind == EventKind::Send).map(|e| e.agent.as_str()).collect();
    assert_eq!(tick2, ["a", "b", "c"]);
}

#[test]
fn a_failing_decision_is_logged_and_the_run_stalls_cleanly() {
    // the goal fails on the prompt and on both nudges, retrying each once before giving up
    let decide = |_: &Turn<'_>| -> Result<Vec<Action>, String> { Err("model offline".into()) };
    let mut world = star();
    let err = world.run(&decide, "hub", 20, |_| {}).unwrap_err();
    assert_eq!(err.to_string(), "stalled without a result");
    assert_eq!(errors(&world).iter().map(|e| e.0).collect::<Vec<_>>(), [1, 2, 3, 4, 5, 6]);
    // the prompt is logged as received once, not again on the retry
    let prompts = world.events.iter().filter(|e| e.kind == EventKind::Receive && e.peer.as_deref() == Some("user")).count();
    assert_eq!(prompts, 1);
}

#[test]
fn an_idle_goal_is_nudged_before_the_run_counts_as_stalled() {
    let decide = |t: &Turn<'_>| -> Result<Vec<Action>, String> {
        if t.agent.id != "hub" {
            return Ok(vec![send("hub", "r")]);
        }
        let last = t.messages.last().unwrap();
        Ok(vec![match last.sender.as_str() {
            "user" => return Ok(t.peers.iter().map(|p| send(p, "q")).collect()),
            "system" => Action::Finish { content: "plan".into() },
            _ => Action::Wait, // heard everyone, then idles
        }])
    };
    let mut world = star();
    assert_eq!(world.run(&decide, "hub", 10, |_| {}).unwrap(), "plan");
}

#[test]
fn a_message_that_repeats_an_earlier_one_is_rejected() {
    let line = "Please tell me what you saw in the cafeteria on Monday afternoon";
    let decide = |t: &Turn<'_>| -> Result<Vec<Action>, String> {
        if t.agent.id == "hub" {
            return Ok(t.peers.iter().map(|p| send(p, line)).collect());
        }
        Ok(vec![send("hub", "I saw Riley push Jordan near the lockers")])
    };
    let mut world = star();
    world.goal = Some("hub".into());
    world.tick(&decide);
    world.tick(&decide);
    world.tick(&decide);
    let errs = errors(&world);
    assert_eq!(errs.len(), 1, "{errs:?}");
    assert_eq!(errs[0].1, "hub");
    assert!(errs[0].2.contains("repeats"));
}

#[test]
fn waiting_on_unanswered_mail_from_a_peer_is_rejected() {
    let decide = |t: &Turn<'_>| -> Result<Vec<Action>, String> {
        if t.agent.id == "hub" {
            return Ok(t.peers.iter().map(|p| send(p, "What happened at lunch?")).collect());
        }
        assert!(!t.can_wait, "unanswered mail, so wait is not offered");
        Ok(vec![Action::Wait])
    };
    let mut world = star();
    world.goal = Some("hub".into());
    world.tick(&decide);
    world.tick(&decide);
    let errs = errors(&world);
    assert_eq!(errs.len(), 3);
    assert!(errs.iter().all(|e| e.0 == 2 && e.2.contains("unanswered")), "{errs:?}");
}

#[test]
fn at_the_deadline_the_goal_must_finish_and_may_skip_silent_peers() {
    // a never answers, so without a deadline the goal could never finish
    let decide = |t: &Turn<'_>| -> Result<Vec<Action>, String> {
        match t.agent.id.as_str() {
            "hub" if !t.can_send => {
                assert_eq!(t.ticks_left, 0);
                Ok(vec![Action::Finish { content: "best guess".into() }])
            }
            "hub" => {
                assert!(t.waiting_on.contains(&"a".to_string()), "a never answers");
                let fresh = format!("question number {} about the incident timeline details", t.tick);
                Ok(t.peers.iter().filter(|p| *p != "a").map(|p| send(p, &fresh)).collect())
            }
            "a" => Ok(vec![Action::Wait]),
            id => Ok(vec![send("hub", &format!("{id} answer {} with new specific details", t.tick))]),
        }
    };
    let mut world = star();
    world.deadline = 4;
    assert_eq!(world.run(&decide, "hub", 20, |_| {}).unwrap(), "best guess");
    assert!(world.steps <= 4, "finished at tick {}", world.steps);
}

#[test]
fn the_goal_must_include_peers_it_has_not_asked_yet() {
    let decide = |t: &Turn<'_>| -> Result<Vec<Action>, String> {
        if t.agent.id == "hub" {
            return Ok(vec![send("a", &format!("what do you know, round {}", t.tick))]);
        }
        Ok(vec![send("hub", "here is what I know")])
    };
    let mut world = star();
    world.goal = Some("hub".into());
    world.tick(&decide);
    let errs = errors(&world);
    assert_eq!(errs.len(), 1);
    assert!(errs[0].2.contains("not asked b, c"), "{}", errs[0].2);
}

/// Messages with no words in common, so none counts as a repeat of another.
const TOPICS: [&str; 12] = [
    "zero none nothing empty", "alpha beta gamma delta", "epsilon zeta theta iota", "kappa lambda sigma omega",
    "north south east west", "red green blue yellow", "apple pear plum cherry", "oak elm ash birch",
    "iron copper zinc lead", "lion tiger bear wolf", "rain snow hail sleet", "violin cello flute drum",
];

#[test]
fn once_everyone_has_answered_the_goal_gets_a_short_follow_up_window() {
    // the goal never chooses to finish on its own; the window forces it
    let decide = |t: &Turn<'_>| -> Result<Vec<Action>, String> {
        if t.agent.id == "hub" {
            if !t.can_send {
                return Ok(vec![Action::Finish { content: "decided".into() }]);
            }
            return Ok(t.peers.iter().map(|p| send(p, TOPICS[t.tick as usize])).collect());
        }
        Ok(vec![send("hub", TOPICS[t.tick as usize + 5])])
    };
    let mut world = star();
    assert_eq!(world.run(&decide, "hub", 20, |_| {}).unwrap(), "decided");
    // everyone answered at tick 2, so the goal must finish by tick 2 + FOLLOW_UP
    assert_eq!(world.steps, 2 + swarm_core::world::FOLLOW_UP);
    let notices = world.events.iter().filter(|e| e.agent == "hub" && e.kind == EventKind::Receive && e.peer.as_deref() == Some("system")).count();
    assert_eq!(notices, 2, "one 'everyone has answered' notice and one 'time is up'");
    // read notices are not kept in history, where they would crowd out the conversation
    assert!(world.agent("hub").unwrap().history.iter().all(|m| m.sender != "system"));
}

#[test]
fn a_rejected_turn_keeps_the_unanswered_mail_for_the_retry() {
    // a answers hub with an invalid wait-and-send combo first, then properly
    let decide = |t: &Turn<'_>| -> Result<Vec<Action>, String> {
        if t.agent.id == "hub" {
            return Ok(if t.tick == 1 { t.peers.iter().map(|p| send(p, "What happened at lunch?")).collect() } else { vec![Action::Wait] });
        }
        if t.agent.id == "a" && t.messages.last().unwrap().sender != "system" {
            return Ok(vec![send("hub", "x"), Action::Wait]);
        }
        assert!(t.messages.iter().any(|m| m.sender == "hub"), "{} lost the question it must answer", t.agent.id);
        Ok(vec![send("hub", &format!("{} saw nothing", t.agent.id))])
    };
    let mut world = star();
    world.goal = Some("hub".into());
    for _ in 0..3 {
        world.tick(&decide);
    }
    assert_eq!(errors(&world).iter().filter(|e| e.1 == "a").count(), 1);
    let replies = world.agent("hub").unwrap().inbox.iter().chain(&world.agent("hub").unwrap().history).filter(|m| m.sender == "a").count();
    assert_eq!(replies, 1, "a answered on its retry");
}

#[test]
fn one_repeated_message_is_dropped_and_the_rest_are_sent() {
    let line = "Please tell me what you saw in the cafeteria on Monday afternoon";
    let decide = |t: &Turn<'_>| -> Result<Vec<Action>, String> {
        if t.agent.id == "hub" {
            return Ok(match t.tick {
                1 => t.peers.iter().map(|p| send(p, line)).collect(),
                3 => vec![send("a", line), send("b", "Did anyone film the fight near the lockers yesterday")],
                _ => vec![Action::Wait],
            });
        }
        Ok(vec![send("hub", &format!("{} has nothing more", t.agent.id))])
    };
    let mut world = star();
    world.goal = Some("hub".into());
    for _ in 0..3 {
        world.tick(&decide);
    }
    let errs = errors(&world);
    assert_eq!(errs.len(), 1, "{errs:?}");
    assert!(errs[0].2.contains("to a repeats"));
    assert!(world.agent("b").unwrap().inbox.iter().any(|m| m.content.contains("film")), "the fresh message still went out");
    assert!(world.agent("hub").unwrap().inbox.iter().any(|m| m.sender == "system" && m.content.starts_with("Not sent")));
}
