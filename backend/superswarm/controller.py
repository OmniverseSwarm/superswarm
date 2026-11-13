"""
APIController: the single server-side owner of every run.

It asks the model to design a swarm from the user's files, then drives the world
with one tool call per active agent per tick.
"""

import json
import logging
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

from pydantic import ValidationError

from . import llm, sentiment
from .tools import DEFINE_SWARM, SUMMARIZE, SwarmPlan, WorldSummary, decision_tools, to_action

log = logging.getLogger(__name__)

MAX_DOCUMENT_CHARS = 120_000  # what the planner reads; agents get the excerpts it writes for them
MAX_TICKS = 40

PLANNER = """You design multi-agent swarms. Read the user's goal and documents, then call define_swarm.

- Create 2 to 8 agents whose names and responsibilities fit the material. Never use generic names like alpha or agent1.
- Give each agent a role: its responsibilities, its priors (assumptions, stance, what it should be skeptical of), who it reports to, and when it should finish.
- Give each agent its own starting context: only what that agent would plausibly know at the start, quoted or closely paraphrased from the documents. Never invent facts.
- Keep information where it lives. Leave out other people's private thoughts, events the agent did not witness or hear about, and the documents' narrator-only material (summaries of the whole situation, hidden motives, possible outcomes). Agents must learn what others know by messaging them; leaking it breaks the simulation.
- Roles and the opening prompt must not leak hidden facts either.
- Agents can only message agents they have an edge to. Make sure every agent can reach the goal agent and the goal agent can reach every agent, directly or through others.
- The goal agent receives the prompt, coordinates, and must eventually finish with the final result. It can only finish after hearing from every agent it is connected to, so connect it to the agents it should consult."""

ACTOR = """You are {id}, one agent in a swarm. Each tick you choose exactly one tool call. One send_message call can message several agents at once.

Your role and priors:
{role}

Your starting context:
{context}

You know only your starting context and what you have been told. Your history shows messages you received and sent.
Message only the agents you are connected to. Finish when your task is complete."""


NARRATOR = """You narrate a multi-agent swarm for a human watching it. Each call gives you the previous
situation and the events of one tick (who messaged whom and what they said). Call summarize.

- Write plainly for someone who has not read the messages. Name agents by their id.
- `happened` covers only this tick. `situation` is the whole picture so far, updated with this tick.
- Note disagreements, decisions, new facts that surfaced, and anyone stuck or erroring.
- Never invent events that are not in the input."""

MAX_NARRATED_CHARS = 1_200  # per message, so one long reply cannot crowd out the rest

MESSAGE_KINDS = {"send", "receive", "finish"}


def describe_event(event, sentiments=None):
    if event[1] == "error":
        tick, _, agent, _, content = event
        return {"tick": tick, "agent": agent, "kind": "error", "peer": None, "content": content, "sentiment": None}
    tick, agent, kind, peer, content = event
    mood = (sentiments or {}).get(content) if kind in MESSAGE_KINDS else None
    return {"tick": tick, "agent": agent, "kind": kind, "peer": peer, "content": content, "sentiment": mood}


class APIController:
    def __init__(self, call_tool=llm.call_tool, ready=llm.configured, classify=None):
        self.call_tool = call_tool
        self.ready = ready
        self.classify = classify or sentiment.classify
        self.sentiments: dict[str, dict] = {}  # message text -> {"label", "score"}
        self.sentiment_lock = threading.Lock()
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

    def decide(self, agent, messages, peers, can_finish=True):
        state = {
            "connected_agents": sorted(peers),
            "recent_history": [asdict(m) for m in agent.history[-20:]],
            "new_messages": [asdict(m) for m in messages],
        }
        system = ACTOR.format(id=agent.id, role=agent.role, context=agent.context)
        name, args = self.call_tool(system, json.dumps(state), decision_tools(peers, can_finish))
        return to_action(name, args)

    def score(self, actions):
        """Classify new outgoing messages; a failing model only means no sentiment is shown."""
        with self.sentiment_lock:
            texts = list({a.content for a in actions if a.kind in ("send", "finish")} - self.sentiments.keys())
        if not texts:
            return
        try:
            scores = self.classify(texts)
        except Exception:
            log.exception("sentiment scoring failed")
            return
        with self.sentiment_lock:
            self.sentiments.update(zip(texts, scores))

    def narrate(self, run, tick, events):
        """Summarize one tick for the viewer; summaries never reach the agents."""
        previous = run["summaries"][-1]["situation"] if run["summaries"] else run["description"]
        user = json.dumps({
            "goal": run["prompt"],
            "agents": [{"id": a["id"], "title": a["title"]} for a in run["agents"]],
            "previous_situation": previous,
            "tick": tick,
            "events": [
                {"agent": e["agent"], "kind": e["kind"], "to": e["peer"], "content": e["content"][:MAX_NARRATED_CHARS]}
                for e in events
                if e["kind"] != "receive"  # every receive repeats a send
            ],
        })
        try:
            name, args = self.call_tool(NARRATOR, user, [SUMMARIZE])
            if name != "summarize":
                raise ValueError(f"expected summarize, got {name}")
            summary = WorldSummary.model_validate(args)
            run["summaries"].append({"tick": tick, **summary.model_dump()})
        except Exception:
            log.exception("summary of tick %s failed", tick)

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
            "thinking": [],  # agents waiting on the model right now
            "summaries": [],  # {"tick", "happened", "situation"} per tick, written as the run goes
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

            thinking, lock = set(), threading.Lock()

            def mark(agent_id, busy):
                with lock:
                    (thinking.add if busy else thinking.discard)(agent_id)
                    run["thinking"] = sorted(thinking)

            def decide(agent, messages, peers):  # called from several threads at once
                mark(agent.id, True)
                try:
                    actions = self.decide(agent, messages, peers, can_finish=agent.id == project.goal)
                    self.score(actions if isinstance(actions, list) else [actions])
                    return actions
                finally:
                    mark(agent.id, False)

            # One narrator thread, so summaries are written in tick order without holding up the agents.
            narrator = ThreadPoolExecutor(max_workers=1)

            def after_tick(world):
                tick = world.steps
                events = [describe_event(e) for e in list(world.events) if e[0] == tick]
                narrator.submit(self.narrate, run, tick, events)

            self.worlds[run_id] = world
            try:
                result, error = world.run(decide, goal=project.goal, max_ticks=MAX_TICKS, after_tick=after_tick), None
            except RuntimeError as exc:
                result, error = None, str(exc)
            finally:
                narrator.shutdown(wait=True)  # the run reads as done only once its summaries are in
                events = [describe_event(e, self.sentiments) for e in list(world.events)]
                run.update(ticks=world.steps, events=events)
                self.worlds.pop(run_id, None)
            if error is None:
                run.update(result=result, status="finished")
            else:
                run.update(status="failed", error=error)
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
        events = [describe_event(e, self.sentiments) for e in list(world.events)]
        return run | {"ticks": world.steps, "events": events}
