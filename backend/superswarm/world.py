import logging
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Message:
    sender: str
    receiver: str
    content: str


class Action(BaseModel):
    kind: Literal["send", "wait", "finish"]
    target: str | None = None
    content: str = ""


class NotReady(ValueError):
    """The goal agent tried to finish before hearing from every agent it can reach."""


@dataclass
class Agent:
    id: str
    role: str
    context: str
    inbox: deque = field(default_factory=deque)
    history: list = field(default_factory=list)
    done: bool = False


class World:
    """
    Simulates a multi-agent environment tick by tick.

    On tick, every unfinished agent with mail decides from its inbox, all of them
    concurrently since no decision can see another's in the same tick: one wait or
    finish, or one or more sends to different neighbors. Invalid decisions are logged
    and dropped. Valid ones are committed together, so messages sent during a tick
    are delivered on the next one. An agent's history holds what it received and sent.

    Only the goal agent may finish, and only once it has heard from every unfinished
    neighbor. A rejected decision comes back to the agent as a system notice, so it can
    correct itself next tick instead of going quiet.
    """

    def __init__(self, agents, edges):
        self.agents = {a.id: a for a in agents}
        if len(self.agents) != len(agents):
            raise ValueError("duplicate agent ID")
        self.peers = {a.id: set() for a in agents}
        for sender, receiver in edges:
            if sender not in self.agents or receiver not in self.agents:
                raise ValueError("unknown endpoint")
            self.peers[sender].add(receiver)
        self.events, self.results = [], {}
        self.steps = 0
        self.goal = None

    def validate(self, agent, actions):
        if not actions:
            raise ValueError("expected an action")
        if len(actions) > 1:
            if any(not isinstance(a, Action) or a.kind != "send" for a in actions):
                raise ValueError("only sends can be combined")
            if len({a.target for a in actions}) < len(actions):
                raise ValueError("one message per recipient")
        for action in actions:
            self.validate_one(agent, action)

    def validate_one(self, agent, action):
        if not isinstance(action, Action):
            raise ValueError("expected Action")
        if action.kind == "send":
            if action.target not in self.peers[agent.id]:
                raise ValueError("recipient is not a neighbor")
            if self.agents[action.target].done:
                raise ValueError("recipient has finished")
            if not action.content.strip():
                raise ValueError("empty message")
        elif action.target is not None:
            raise ValueError("only send accepts a target")
        if action.kind == "finish" and not action.content.strip():
            raise ValueError("finish requires a result")
        if action.kind == "finish" and self.goal is not None and agent.id != self.goal:
            raise ValueError(f"only {self.goal} can finish; report to it or wait instead")
        if action.kind == "finish" and agent.id == self.goal:
            heard = {m.sender for m in [*agent.history, *agent.inbox]}
            silent = sorted(
                p for p in self.peers[agent.id] if p not in heard and not self.agents[p].done
            )
            if silent:
                raise NotReady(f"you have not heard from {', '.join(silent)} yet")

    def get_context(self, agent_id):
        """Snapshot of what an agent can see, without consuming its inbox."""
        agent = self.agents[agent_id]
        return {
            "id": agent.id,
            "role": agent.role,
            "context": agent.context,
            "peers": sorted(self.peers[agent.id]),
            "inbox": [vars(m) for m in agent.inbox],
            "history": [vars(m) for m in agent.history],
            "done": agent.done,
        }

    def reject(self, agent, messages, error, notice=None):
        """Log a failed decision; with a notice, the agent hears why on its next tick."""
        self.events.append((self.steps, "error", agent.id, type(error).__name__, str(error)))
        log.warning("Error in agent %s: %s", agent.id, error)
        agent.inbox.clear()
        agent.history.extend(messages)
        if notice:
            agent.inbox.append(Message("system", agent.id, notice))

    def tick(self, decide):
        staged = []
        self.steps += 1
        active = [(a, list(a.inbox)) for a in self.agents.values() if not a.done and a.inbox]
        for agent, messages in active:
            for message in messages:
                self.events.append(
                    (self.steps, agent.id, "receive", message.sender, message.content)
                )

        def attempt(agent, messages):
            try:
                return decide(agent, messages, self.peers[agent.id]), None
            except Exception as error:
                return None, error

        # Decide in parallel, then validate and commit in agent order so runs stay deterministic.
        with ThreadPoolExecutor(max_workers=max(len(active), 1)) as pool:
            outcomes = list(pool.map(lambda pair: attempt(*pair), active))

        for (agent, messages), (actions, error) in zip(active, outcomes):
            if error is not None:
                self.reject(agent, messages, error)
                continue
            if not isinstance(actions, list):
                actions = [actions]
            try:
                self.validate(agent, actions)
            except NotReady as error:
                self.reject(agent, messages, error, f"You cannot finish yet: {error}.")
                continue
            except ValueError as error:
                notice = f"Your last decision was rejected, so nothing was sent: {error}. Decide again."
                self.reject(agent, messages, error, notice)
                continue
            staged.append((agent, messages, actions))
        outgoing = []
        for agent, messages, actions in staged:
            agent.inbox.clear()
            agent.history.extend(messages)
            for action in actions:
                self.events.append(
                    (self.steps, agent.id, action.kind, action.target, action.content)
                )
                if action.kind == "send":
                    message = Message(agent.id, action.target, action.content)
                    agent.history.append(message)
                    outgoing.append(message)
                elif action.kind == "finish":
                    agent.done = True
                    self.results[agent.id] = action.content
        for message in outgoing:
            if self.agents[message.receiver].done:
                # finished in this same tick; the message can no longer be read
                self.events.append(
                    (self.steps, "error", message.sender, "ValueError", "recipient has finished")
                )
                continue
            self.agents[message.receiver].inbox.append(message)

    def run(self, decide, goal, max_ticks=12, after_tick=None):
        """Tick until the goal agent finishes; `after_tick(world)` is called after every tick."""
        self.goal = goal
        for _ in range(max_ticks):
            if goal in self.results:
                return self.results[goal]
            if not any(a.inbox for a in self.agents.values() if not a.done):
                raise RuntimeError("stalled without a result")
            self.tick(decide)
            if after_tick:
                after_tick(self)
        if goal in self.results:
            return self.results[goal]
        raise RuntimeError("tick limit reached")
