import pytest

from superswarm import Action
from superswarm import llm
from superswarm.controller import APIController
from superswarm.scenarios import build_bullying_world

SAFETY_REPORT = "Beta: give Jordan a safe lunch space, check in daily, watch for retaliation."
EVIDENCE_REPORT = "Gamma: document incidents, talk to Sam privately, plan restorative steps with Riley."


def scripted(agent, messages, peers):
    """Each agent plays its sector from the scenario's directives."""
    last = messages[-1]
    if agent.id == "alpha":
        if last.sender == "user":
            return Action(kind="send", target="beta", content="Assess Jordan's safety and attendance.")
        if last.sender == "beta":
            return Action(kind="send", target="gamma", content="Gather evidence without exposing Jordan.")
        reports = [m.content for m in agent.history + messages if m.sender not in ("user", agent.id)]
        return Action(kind="finish", content="\n".join(reports))
    if agent.id == "beta":
        return Action(kind="send", target="alpha", content=SAFETY_REPORT)
    return Action(kind="send", target="alpha", content=EVIDENCE_REPORT)


def sends(world):
    return [(e[1], e[3]) for e in world.events if e[2] == "send"]


def errors(world):
    return [e for e in world.events if e[1] == "error"]


def test_coordinator_combines_both_sector_reports():
    world = build_bullying_world()
    result = world.run(scripted, goal="alpha")

    assert result == f"{SAFETY_REPORT}\n{EVIDENCE_REPORT}"
    assert sends(world) == [
        ("alpha", "beta"),
        ("beta", "alpha"),
        ("alpha", "gamma"),
        ("gamma", "alpha"),
    ]
    assert not errors(world)
    assert world.agents["alpha"].done
    assert world.steps == 5


def test_every_agent_sees_the_scenario():
    seen = {}

    def recording(agent, messages, peers):
        seen[agent.id] = agent.context
        return scripted(agent, messages, peers)

    build_bullying_world().run(recording, goal="alpha")

    assert set(seen) == {"alpha", "beta", "gamma"}
    assert all("Maplewood Middle School" in context for context in seen.values())


def test_sectors_cannot_bypass_the_coordinator():
    def leaky(agent, messages, peers):
        if agent.id == "beta":
            return Action(kind="send", target="gamma", content="Jordan is the target.")
        return scripted(agent, messages, peers)

    world = build_bullying_world()
    with pytest.raises(RuntimeError, match="tick limit"):  # beta is told why and keeps trying
        world.run(leaky, goal="alpha")

    assert errors(world)[0] == (2, "error", "beta", "ValueError", "recipient is not a neighbor")
    assert world.agents["gamma"].history == []


def test_silent_sector_stalls_the_swarm():
    def silent_beta(agent, messages, peers):
        if agent.id == "beta":
            return Action(kind="wait")
        return scripted(agent, messages, peers)

    world = build_bullying_world()
    with pytest.raises(RuntimeError, match="stalled"):
        world.run(silent_beta, goal="alpha")
    assert "alpha" not in world.results


@pytest.mark.skipif(
    not llm.configured(),
    reason="needs OPENAI_API_KEY, MODEL_NAME and OPENAI_BASE_URL in backend/.env",
)
def test_live_model_produces_a_plan():
    world = build_bullying_world()
    result = world.run(APIController().decide, goal="alpha", max_ticks=12)

    assert result.strip()
    assert {sender for sender, _ in sends(world)} >= {"alpha", "beta", "gamma"}
