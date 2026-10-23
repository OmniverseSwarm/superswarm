from superswarm.decide import scripted
from superswarm.scenarios import build_seal_world


def test_agent_flow():
    world = build_seal_world()
    result = world.run(scripted, goal="alpha")

    assert result == "Contain the hazard before recovery. Herbal stocks are low."
    assert not [e for e in world.events if e[1] == "error"]
    senders = {e[1] for e in world.events if e[2] == "send"}
    assert senders == {"alpha", "beta", "gamma"}


def test_get_context_does_not_consume_inbox():
    world = build_seal_world()
    snapshot = world.get_context("alpha")

    assert snapshot["peers"] == ["beta", "gamma"]
    assert [m["sender"] for m in snapshot["inbox"]] == ["user"]
    assert len(world.agents["alpha"].inbox) == 1
