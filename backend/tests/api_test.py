import json

import pytest
from fastapi.testclient import TestClient

from superswarm.api import create_app
from superswarm.controller import APIController
from superswarm.tools import DEFINE_SWARM, decision_tools

PLAN = {
    "name": "Bridge review",
    "description": "Assess the bridge before reopening it.",
    "agents": [
        {"id": "warden", "title": "lead engineer", "role": "Coordinate and decide. Skeptical of optimism.", "context": "Goal owner."},
        {"id": "surveyor", "title": "field surveyor", "role": "Inspect and report to warden.", "context": "The bridge is unstable."},
    ],
    "edges": [{"sender": "warden", "receiver": "surveyor"}, {"sender": "surveyor", "receiver": "warden"}],
    "goal": "warden",
    "prompt": "Can the bridge reopen?",
}


class FakeModel:
    """Stands in for the LLM: designs PLAN, then plays it out with tool calls."""

    def __init__(self, plans=None):
        self.plans = list(plans or [PLAN])
        self.calls = []

    def __call__(self, system, user, tools):
        names = [t["name"] for t in tools]
        self.calls.append((system, json.loads(user.split("\n\n")[0]), names))
        if names == ["define_swarm"]:
            return "define_swarm", self.plans.pop(0) if len(self.plans) > 1 else self.plans[0]
        if names == ["summarize"]:
            tick = json.loads(user)["tick"]
            return "summarize", {"happened": f"Tick {tick} happened.", "situation": f"State after tick {tick}."}
        state = json.loads(user)
        last = state["new_messages"][-1]
        if "You are surveyor" in system:
            return "send_message", {"messages": [{"target": "warden", "content": "Cracks in two piers."}]}
        if last["sender"] == "user":
            return "send_message", {"messages": [{"target": "surveyor", "content": "Inspect the piers."}]}
        return "finish", {"result": f"Keep it closed: {last['content']}"}


def make_app(controller):
    """Runs execute inline, so each test sees the finished run."""
    return create_app(controller, launch=lambda fn, *args: fn(*args))


def upload(client, goal="Decide whether to reopen the bridge"):
    return client.post(
        "/api/projects",
        data={"goal": goal},
        files=[
            ("files", ("notes.md", b"# Notes\nThe bridge is unstable.", "text/markdown")),
            ("files", ("data.csv", b"item,count\nrope,3", "text/csv")),
        ],
    )


@pytest.fixture
def model():
    return FakeModel()


@pytest.fixture
def client(model):
    return TestClient(make_app(APIController(call_tool=model, ready=lambda: True)))


def test_model_designs_and_runs_the_swarm(client, model):
    response = upload(client)

    assert response.status_code == 202
    assert response.json()["status"] == "planning"
    run = client.get(f"/api/projects/{response.json()['id']}").json()
    assert run["status"] == "finished"
    assert run["name"] == "Bridge review"
    assert [(a["id"], a["title"]) for a in run["agents"]] == [("warden", "lead engineer"), ("surveyor", "field surveyor")]
    assert run["agents"][1]["context"] == "The bridge is unstable."
    assert run["goal"] == "warden"
    assert run["prompt"] == "Can the bridge reopen?"
    assert run["result"] == "Keep it closed: Cracks in two piers."
    assert run["files"] == [{"name": "notes.md", "size": 31}, {"name": "data.csv", "size": 17}]
    assert {(e["agent"], e["kind"]) for e in run["events"]} >= {("warden", "send"), ("surveyor", "send"), ("warden", "finish")}

    planner_input = model.calls[0][1]
    assert planner_input["goal"] == "Decide whether to reopen the bridge"
    assert "The bridge is unstable." in planner_input["documents"]


def test_each_agent_acts_from_its_own_planned_context(client, model):
    upload(client)
    surveyor_prompt = next(system for system, _, _ in model.calls if "You are surveyor" in system)

    assert "Inspect and report to warden." in surveyor_prompt
    assert "The bridge is unstable." in surveyor_prompt
    assert "Goal owner." not in surveyor_prompt


def test_invalid_design_is_retried_with_the_error():
    bad = PLAN | {"goal": "nobody"}
    model = FakeModel(plans=[bad, PLAN])
    client = TestClient(make_app(APIController(call_tool=model, ready=lambda: True)))
    run = client.get(f"/api/projects/{upload(client).json()['id']}").json()

    assert run["status"] == "finished"
    planner_calls = [c for c in model.calls if c[2] == ["define_swarm"]]
    assert len(planner_calls) == 2


def test_design_that_stays_invalid_fails_the_run():
    model = FakeModel(plans=[PLAN | {"goal": "nobody"}])
    client = TestClient(make_app(APIController(call_tool=model, ready=lambda: True)))
    run = client.get(f"/api/projects/{upload(client).json()['id']}").json()

    assert run["status"] == "failed"
    assert "goal 'nobody' is not an agent" in run["error"]
    assert run["agents"] == []


def test_send_tool_only_offers_connected_agents():
    send = next(t for t in decision_tools({"surveyor", "clerk"}) if t["name"] == "send_message")

    target = send["parameters"]["properties"]["messages"]["items"]["properties"]["target"]
    assert target["enum"] == ["clerk", "surveyor"]
    assert [t["name"] for t in decision_tools(set())] == ["wait", "finish"]
    assert "$defs" not in json.dumps(DEFINE_SWARM)


def test_create_requires_a_model():
    client = TestClient(make_app(APIController(call_tool=FakeModel(), ready=lambda: False)))
    response = upload(client)

    assert response.status_code == 503


@pytest.mark.parametrize(
    "goal, files, error",
    [
        ("  ", [("files", ("a.md", b"text", "text/markdown"))], "goal is required"),
        ("Go", [("files", ("a.exe", b"MZ", "application/octet-stream"))], "a.exe: unsupported file type"),
        ("Go", [("files", ("a.txt", b"\xff\xfe\x00", "text/plain"))], "a.txt: not UTF-8 text"),
        ("Go", [("files", ("a.md", b"   ", "text/markdown"))], "files contain no text"),
    ],
)
def test_create_project_rejects_bad_input(client, goal, files, error):
    response = client.post("/api/projects", data={"goal": goal}, files=files)

    assert response.status_code == 400
    assert response.json()["detail"] == error


def test_nothing_is_preloaded_and_unknown_is_404(client):
    assert client.get("/api/projects").json() == []
    assert client.get("/api/projects/nope").status_code == 404


def test_progress_is_visible_while_the_run_is_in_progress():
    snapshots = []
    controller = None

    class Observer(FakeModel):
        def __call__(self, system, user, tools):
            if "You are surveyor" in system:
                snapshots.append(controller.get(run_id))
            return super().__call__(system, user, tools)

    controller = APIController(call_tool=Observer(), ready=lambda: True)
    run_id = controller.create("Decide", [])["id"]
    controller.execute(run_id, "Decide", "# notes\nThe bridge is unstable.")

    live = snapshots[0]
    assert live["status"] == "running"
    assert live["thinking"] == ["surveyor"]
    assert live["ticks"] == 2
    assert [a["id"] for a in live["agents"]] == ["warden", "surveyor"]
    assert ("warden", "send") in {(e["agent"], e["kind"]) for e in live["events"]}
    done = controller.get(run_id)
    assert done["status"] == "finished"
    assert done["thinking"] == []
    assert len(done["events"]) > len(live["events"])


def test_messages_carry_the_sentiment_of_their_text(client):
    run = client.get(f"/api/projects/{upload(client).json()['id']}").json()
    mood = {(e["agent"], e["kind"], e["peer"]): e["sentiment"] for e in run["events"]}
    negative, neutral = {"label": "negative", "score": 0.9}, {"label": "neutral", "score": 0.9}

    assert mood[("surveyor", "send", "warden")] == negative
    assert mood[("warden", "receive", "surveyor")] == negative  # a received message keeps its sender's score
    assert mood[("warden", "send", "surveyor")] == neutral
    assert mood[("warden", "receive", "user")] is None  # the user's prompt is not scored
    assert all(e["sentiment"] is None for e in run["events"] if e["kind"] == "error")


def test_a_failing_sentiment_model_does_not_fail_the_run(model):
    def broken(texts):
        raise OSError("model unavailable")

    client = TestClient(make_app(APIController(call_tool=model, ready=lambda: True, classify=broken)))
    run = client.get(f"/api/projects/{upload(client).json()['id']}").json()

    assert run["status"] == "finished"
    assert all(e["sentiment"] is None for e in run["events"])


def test_every_tick_is_summarized_for_the_viewer(client, model):
    run = client.get(f"/api/projects/{upload(client).json()['id']}").json()

    assert [s["tick"] for s in run["summaries"]] == list(range(1, run["ticks"] + 1))
    assert run["summaries"][-1] == {"tick": run["ticks"], "happened": f"Tick {run['ticks']} happened.", "situation": f"State after tick {run['ticks']}."}
    narrator_inputs = [user for system, user, names in model.calls if names == ["summarize"]]
    assert narrator_inputs[1]["previous_situation"] == "State after tick 1."
    assert all(e["kind"] != "receive" for i in narrator_inputs for e in i["events"])
    # agents never see the narration
    assert not any("State after tick" in system or "State after tick" in json.dumps(user) for system, user, names in model.calls if names != ["summarize"])


def test_only_the_goal_agent_is_offered_finish(client, model):
    upload(client)
    tools = {system.split(",")[0]: names for system, _, names in model.calls if names != ["define_swarm"] and names != ["summarize"]}

    assert "finish" in tools["You are warden"]
    assert "finish" not in tools["You are surveyor"]
