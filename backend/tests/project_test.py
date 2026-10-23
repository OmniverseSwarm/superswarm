import pytest
from pydantic import ValidationError

from superswarm import Project
from superswarm.decide import scripted
from superswarm.scenarios import BULLYING, PROJECTS, SEAL


def make(**overrides):
    fields = dict(
        name="pair",
        context="A shared world.",
        agents=[{"id": "a", "role": "Ask b."}, {"id": "b", "role": "Answer a."}],
        edges=[("a", "b"), ("b", "a")],
        goal="a",
        prompt="Start.",
    )
    return Project(**(fields | overrides))


def test_build_world_seeds_goal_with_prompt():
    world = make().build_world()

    assert set(world.agents) == {"a", "b"}
    assert world.peers == {"a": {"b"}, "b": {"a"}}
    assert [m.content for m in world.agents["a"].inbox] == ["Start."]
    assert world.agents["b"].context == "A shared world."


def test_each_world_is_fresh():
    project = make()
    first, second = project.build_world(), project.build_world()
    first.agents["a"].inbox.clear()

    assert len(second.agents["a"].inbox) == 1


@pytest.mark.parametrize(
    "overrides, error",
    [
        (dict(goal="c"), "goal 'c' is not an agent"),
        (dict(edges=[("a", "c")]), "unknown endpoint"),
        (dict(agents=[{"id": "a", "role": "x"}, {"id": "a", "role": "y"}], edges=[]), "duplicate agent ID"),
        (dict(agents=[]), "at least 1 item"),
        (dict(prompt=""), "at least 1 character"),
    ],
)
def test_invalid_projects_are_rejected(overrides, error):
    with pytest.raises(ValidationError, match=error):
        make(**overrides)


def test_round_trips_through_json():
    restored = Project.model_validate_json(BULLYING.model_dump_json())

    assert restored == BULLYING
    assert "Maplewood" in restored.context


def test_run_returns_result_and_world():
    result, world = SEAL.run(scripted)

    assert result == "Contain the hazard before recovery. Herbal stocks are low."
    assert world.agents["alpha"].done


def test_builtin_projects_are_registered():
    assert PROJECTS == {"seal": SEAL, "bullying": BULLYING}
