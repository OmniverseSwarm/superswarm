"""Tests for the take-home activity. Parts 2 and 3 start out failing; make them pass."""

import pytest

from superswarm import Action, Agent, Message, World
from superswarm.tools import decision_tools, to_action


def hub_world():
    """hub can message x and y; x and y can only reply to hub."""
    agents = [Agent("hub", "coordinator", "ctx"), Agent("x", "worker", "ctx"), Agent("y", "worker", "ctx")]
    edges = [("hub", "x"), ("hub", "y"), ("x", "hub"), ("y", "hub")]
    world = World(agents, edges)
    world.agents["hub"].inbox.append(Message("user", "hub", "go"))
    return world


def errors(world):
    return [e for e in world.events if e[1] == "error"]


# Part 2: broadcast


def test_broadcast_reaches_every_peer():
    world = hub_world()
    world.tick(lambda agent, messages, peers: Action(kind="broadcast", content="status?"))

    assert [m.content for m in world.agents["x"].inbox] == ["status?"]
    assert [m.content for m in world.agents["y"].inbox] == ["status?"]
    assert [m.sender for m in world.agents["y"].inbox] == ["hub"]
    assert (1, "hub", "broadcast", None, "status?") in world.events
    assert not errors(world)


def test_broadcast_skips_finished_peers():
    world = hub_world()
    world.agents["y"].done = True
    world.tick(lambda agent, messages, peers: Action(kind="broadcast", content="status?"))

    assert len(world.agents["x"].inbox) == 1
    assert len(world.agents["y"].inbox) == 0
    assert not errors(world)


@pytest.mark.parametrize(
    "fields",
    [
        dict(kind="broadcast", content=""),
        dict(kind="broadcast", target="x", content="hi"),
    ],
)
def test_bad_broadcasts_are_rejected(fields):
    world = hub_world()
    world.tick(lambda agent, messages, peers: Action(**fields))

    assert len(errors(world)) == 1
    assert not world.agents["x"].inbox and not world.agents["y"].inbox


def test_broadcast_is_offered_to_the_model():
    names = [tool["name"] for tool in decision_tools({"x", "y"})]

    assert "broadcast" in names
    assert "broadcast" not in [tool["name"] for tool in decision_tools(set())]
    assert to_action("broadcast", {"content": "hi"}) == Action(kind="broadcast", content="hi")


# Part 3: a message to an agent that finishes in the same tick


def test_message_to_agent_finishing_same_tick_is_dropped_not_fatal():
    world = World([Agent("a", "r", "c"), Agent("b", "r", "c")], [("a", "b"), ("b", "a")])
    world.agents["a"].inbox.append(Message("user", "a", "ping b"))
    world.agents["b"].inbox.append(Message("user", "b", "wrap up"))

    def decide(agent, messages, peers):
        if agent.id == "a":
            return Action(kind="send", target="b", content="one more thing")
        return Action(kind="finish", content="done")

    world.tick(decide)  # used to raise RuntimeError

    assert world.results == {"b": "done"}
    assert not world.agents["b"].inbox
    assert errors(world) == [(1, "error", "a", "ValueError", "recipient finished during tick")]
