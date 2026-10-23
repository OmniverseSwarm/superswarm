import logging
from collections import deque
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

    On tick, every unfinished agent with mail decides one action from its inbox.
    Invalid actions are logged and dropped. Valid actions are committed together,
    so messages sent during a tick are delivered on the next one.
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

    def validate(self, agent, action):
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

    def tick(self, decide):
        staged = []
        self.steps += 1
        for agent in self.agents.values():
            if agent.done or not agent.inbox:
                continue
            messages = list(agent.inbox)
            for message in messages:
                self.events.append(
                    (self.steps, agent.id, "receive", message.sender, message.content)
                )
            try:
                action = decide(agent, messages, self.peers[agent.id])
                self.validate(agent, action)
            except Exception as error:
                self.events.append(
                    (self.steps, "error", agent.id, type(error).__name__, str(error))
                )
                log.warning("Error in agent %s: %s", agent.id, error)
                agent.inbox.clear()
                agent.history.extend(messages)
                continue
            staged.append((agent, messages, action))
        outgoing = []
        for agent, messages, action in staged:
            agent.inbox.clear()
            agent.history.extend(messages)
            self.events.append(
                (self.steps, agent.id, action.kind, action.target, action.content)
            )
            if action.kind == "send":
                outgoing.append(Message(agent.id, action.target, action.content))
            elif action.kind == "finish":
                agent.done = True
                self.results[agent.id] = action.content
        for message in outgoing:
            if self.agents[message.receiver].done:
                raise RuntimeError("recipient finished during tick")
            self.agents[message.receiver].inbox.append(message)

    def run(self, decide, goal, max_ticks=12):
        for _ in range(max_ticks):
            if goal in self.results:
                return self.results[goal]
            if not any(a.inbox for a in self.agents.values() if not a.done):
                raise RuntimeError("stalled without a result")
            self.tick(decide)
        if goal in self.results:
            return self.results[goal]
        raise RuntimeError("tick limit reached")
