import queue
from openai import OpenAI

from collections import deque
from dataclasses import dataclass, field
from typing import Literal
from pydantic import BaseModel
from dotenv import load_dotenv

import time

import json
import os
from dataclasses import asdict
from openai import OpenAI


load_dotenv()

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
    World class for simulating multi-agent environment tick by tick
    
    On tick:
    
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

    def tick(self, decide):
        staged = []
        self.steps += 1
        for agent in self.agents.values():
            if agent.done or not agent.inbox:
                continue
            messages = list(agent.inbox)
            action = decide(agent, messages, self.peers[agent.id])
            try:
                
                self.validate(agent, action)
            except Exception as error:
                self.events.append(
                    (self.steps, "error", agent.id, type(error).__name__, str(error))
                )
                print(f"Error in agent {agent.id}: {error}")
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


def scripted(agent, messages, peers):
    """
    Hardcoded decision for testing purposes.
    
    """
    content = messages[-1].content

    if agent.id == "alpha" and messages[-1].sender == "user":
            return Action(
                kind="send", target="alpha", content=content
            )
    if agent.id == "beta" and messages[-1].sender == "alpha":
        return Action(
            kind="send", target="alpha", content="Contain the hazard before recovery."
        )
        
    return Action(kind="finish", content=content)


client = OpenAI(timeout=30.0, max_retries=0,base_url="https://api.deepseek.com")


def model_decide(agent, messages, peers):
    state = {
        "role": agent.role,
        "context": agent.context,
        "allowed_recipients:": sorted(peers),
        "history": [asdict(m) for m in agent.history[-8:]],
        "messages": [asdict(m) for m in messages],
    }
    response = client.responses.parse(
        model = os.environ.get("MODEL_NAME"),
        
        instructions=("Choose one action. Send relevant work to an"
            "allowed recipient. Finish with the final result "
            "when your assigned task is complete."),
        input=json.dumps(state),
        text_format=Action,
        max_output_tokens=4096,
    )

    

    print(response)
    if response.output_parsed is None:
        raise RuntimeError("no usable action returned")
    return response.output_parsed

context = open("superswarm/test.md").read()
alpha = Agent(
    "alpha",
    "coordinator: delegate hazards to beta and supplies to gamma. Finish after both reports.",
    context,
)
beta = Agent("beta", "Assess hazards. Send findings to alpha.", context)
gamma = Agent("gamma", "Assess suplies. Send findings to alpha.", context)
edges = [("alpha", "beta"), ("alpha", "gamma"), ("beta", "alpha"), ("gamma", "alpha")]
world = World([alpha, beta, gamma], edges)
alpha.inbox.append(
    Message("user", "alpha", "Coordinate a response to the failing seal.")
)
result = world.run(scripted, goal="alpha")
print(result)
