"""
APIController: the single server-side owner of every run.

It asks the model to design a swarm from the user's files, then drives the world
with one tool call per active agent per tick.
"""

import json
import logging
import uuid
from dataclasses import asdict

from pydantic import ValidationError

from . import llm
from .tools import DEFINE_SWARM, SwarmPlan, decision_tools, to_action

log = logging.getLogger(__name__)

MAX_DOCUMENT_CHARS = 120_000  # what the planner reads; agents get the excerpts it writes for them
MAX_TICKS = 40

PLANNER = """You design multi-agent swarms. Read the user's goal and documents, then call define_swarm.

- Create 2 to 8 agents whose names and responsibilities fit the material. Never use generic names like alpha or agent1.
- Give each agent a role: its responsibilities, its priors (assumptions, stance, what it should be skeptical of), who it reports to, and when it should finish.
- Give each agent its own starting context: the facts and excerpts from the documents it needs, not the whole corpus.
- Agents can only message agents they have an edge to. Make sure every agent can reach the goal agent.
- The goal agent receives the prompt, coordinates, and must eventually finish with the final result."""

ACTOR = """You are {id}, one agent in a swarm. Each tick you choose exactly one tool call.

Your role and priors:
{role}

Your starting context:
{context}

Message only the agents you are connected to. Finish when your task is complete."""


def describe_event(event):
    if event[1] == "error":
        tick, _, agent, _, content = event
        return {"tick": tick, "agent": agent, "kind": "error", "peer": None, "content": content}
    tick, agent, kind, peer, content = event
    return {"tick": tick, "agent": agent, "kind": kind, "peer": peer, "content": content}


class APIController:
    def __init__(self, call_tool=llm.call_tool, ready=llm.configured):
        self.call_tool = call_tool
        self.ready = ready
        self.runs: dict[str, dict] = {}
        self.worlds = {}  # worlds still running, read live by get()

    # Planning

    def plan(self, goal: str, documents: str):
        """Have the model design the swarm; retry once with the validation error."""
        user = json.dumps({"goal": goal, "documents": documents[:MAX_DOCUMENT_CHARS]})
        error = None
        for _ in range(2):
            prompt = user if error is None else f"{user}\n\nYour previous design was invalid: {error}"
            name, args = self.call_tool(PLANNER, prompt, [DEFINE_SWARM])
            try:
                if name != "define_swarm":
                    raise ValueError(f"expected define_swarm, got {name}")
                return SwarmPlan.model_validate(args).to_project(documents)
            except (ValidationError, ValueError) as exc:
                error = str(exc)
        raise RuntimeError(f"model produced an invalid swarm: {error}")

    # One tool call per agent per tick

    def decide(self, agent, messages, peers):
        state = {
            "connected_agents": sorted(peers),
            "recent_history": [asdict(m) for m in agent.history[-8:]],
            "new_messages": [asdict(m) for m in messages],
        }
        system = ACTOR.format(id=agent.id, role=agent.role, context=agent.context)
        name, args = self.call_tool(system, json.dumps(state), decision_tools(peers))
        return to_action(name, args)

    # Runs

    def create(self, goal: str, files: list[dict]) -> dict:
        run_id = uuid.uuid4().hex[:8]
        self.runs[run_id] = {
            "id": run_id,
            "name": goal[:60],
            "description": "",
            "goal": None,
            "prompt": goal,
            "status": "planning",
            "result": None,
            "error": None,
            "ticks": 0,
            "agents": [],
            "edges": [],
            "events": [],
            "thinking": None,
            "files": files,
        }
        return self.runs[run_id]

    def execute(self, run_id: str, goal: str, documents: str):
        """Plan and run in the background, updating the stored run as it goes."""
        run = self.runs[run_id]
        try:
            project = self.plan(goal, documents)
            run.update(
                name=project.name,
                description=project.description,
                goal=project.goal,
                prompt=project.prompt,
                agents=[a.model_dump() for a in project.agents],
                edges=project.edges,
                status="running",
            )
            world = project.build_world()

            def decide(agent, messages, peers):
                run["thinking"] = agent.id
                try:
                    return self.decide(agent, messages, peers)
                finally:
                    run["thinking"] = None

            self.worlds[run_id] = world
            try:
                run["result"] = world.run(decide, goal=project.goal, max_ticks=MAX_TICKS)
                run["status"] = "finished"
            except RuntimeError as exc:
                run.update(status="failed", error=str(exc))
            finally:
                run.update(ticks=world.steps, events=[describe_event(e) for e in list(world.events)])
                self.worlds.pop(run_id, None)
        except Exception as exc:
            log.exception("run %s failed", run_id)
            run.update(status="failed", error=str(exc))

    def list(self):
        return [
            {k: run[k] for k in ("id", "name", "description", "status", "ticks")}
            for run in self.runs.values()
        ]

    def get(self, run_id: str):
        """The stored run; while it is running, its ticks and events so far."""
        run = self.runs.get(run_id)
        world = self.worlds.get(run_id)
        if run is None or world is None:
            return run
        events = [describe_event(e) for e in list(world.events)]
        return run | {"ticks": world.steps, "events": events}
