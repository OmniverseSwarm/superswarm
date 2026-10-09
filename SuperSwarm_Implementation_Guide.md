# SuperSwarm: implementation guide

Build a runtime that accepts a task, lets agents exchange messages, and returns a final result within a fixed number of ticks.

This guide converts the technical presentation into a complete reference implementation and a model adapter. These are proposed changes. The project's Python source has not been modified.

## 1. What needs to change

The current execution path cannot deliver messages reliably:

- `AgentGraph` stores `Agent` objects as dictionary keys, while `World.get_agent_by_id()` expects an integer ID.
- Assigning `graph[agent1] = agent2` replaces an existing destination. Receiving agents do not automatically enter a registry.
- `main.py` generates context before registering agents.
- `World.think()` calls `Agent.send_message()`, which does not exist.
- `Agent` ignores the supplied context window. `ContextWindow.clear()` calls `Queue.empty()`, which only checks whether the queue is empty.
- No initial task enters the queues, and the main loop has no completion condition.
- The existing test imports `World` from the wrong module, calls a mismatched method signature, and uses a membership assertion on `queue.Queue`.

Fix these contracts together rather than patching one failing call at a time.

## 2. Runtime design

Use string IDs for agents and messages. Keep a registry separate from the connection map:

```python
agents = {"alpha": alpha, "beta": beta}
peers = {"alpha": {"beta"}, "beta": {"alpha"}}
```

Each agent holds its role, world context, inbox, and consumed-message history. The runtime validates and executes decisions. An agent returns one `Action`: `send`, `wait`, or `finish`.

A tick has two phases:

1. Read ready inboxes, request decisions, and validate them without delivering anything.
2. Consume successfully processed inputs, record events, and deliver outgoing messages after every decision has finished.

A receiver processes a newly delivered message on the **next tick**. Agent iteration order therefore cannot make a receiver react earlier.

`wait` consumes the current input and leaves the agent available for future messages. If every agent waits and no work remains, the run reports a stall. A failed decision preserves its inbox for retry.

## 3. Complete deterministic reference

Save this example as `swarm_reference.py` when you are ready to implement. It contains the contracts, scheduler, routing validation, stopping logic, and a complete two-agent demonstration.

The reference folds registry and adjacency into `World` to keep the first implementation small. You can move those responsibilities into `AgentGraph` later without changing the message or decision contracts.

```python
from collections import deque
from dataclasses import dataclass, field
from typing import Literal
from pydantic import BaseModel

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
            try:
                action = decide(agent, messages, self.peers[agent.id])
                self.validate(agent, action)
            except Exception as error:
                self.events.append((self.steps, "error", agent.id,
                                    type(error).__name__))
                continue
            staged.append((agent, messages, action))

        outgoing = []
        for agent, messages, action in staged:
            agent.inbox.clear()
            agent.history.extend(messages)
            self.events.append((self.steps, agent.id, action.kind,
                                action.target, action.content))
            if action.kind == "send":
                outgoing.append(Message(agent.id, action.target,
                                        action.content))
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
            if not any(a.inbox for a in self.agents.values()
                       if not a.done):
                raise RuntimeError("stalled without a result")
            self.tick(decide)
        if goal in self.results:
            return self.results[goal]
        raise RuntimeError("tick limit reached")

def scripted(agent, messages, peers):
    content = messages[-1].content
    if agent.id == "alpha" and messages[-1].sender == "user":
        return Action(kind="send", target="beta", content=content)
    if agent.id == "beta":
        return Action(kind="send", target="alpha",
                      content="Contain the hazard before recovery.")
    return Action(kind="finish", content=content)

alpha = Agent("alpha", "coordinator", "Aethelgard crisis")
beta = Agent("beta", "hazard analyst", "Aethelgard crisis")
world = World([alpha, beta], [("alpha", "beta"), ("beta", "alpha")])
alpha.inbox.append(Message("user", "alpha", "Assess the seal."))

result = world.run(scripted, goal="alpha")
assert result == "Contain the hazard before recovery."
assert world.steps == 3
assert [e[2] for e in world.events] == ["send", "send", "finish"]
assert not alpha.inbox and not beta.inbox
print(result)
```

### Run it

From a directory containing the example:

```bash
uv run --with pydantic python swarm_reference.py
```

Expected output:

```text
Contain the hazard before recovery.
```

Expected execution:

1. **Tick 1:** Alpha receives the user task and sends it to Beta.
2. **Tick 2:** Beta receives the task and sends its recommendation to Alpha.
3. **Tick 3:** Alpha receives the recommendation and finishes. `run()` returns Alpha's result.

The assertions check the result, tick count, action sequence, and consumed inboxes. The recommendation is deliberately scripted to isolate runtime behavior from model behavior.

### Boundary of this reference

The code assumes a synchronous runtime and decision functions that do not mutate agent state. It keeps history in memory and permits one action per agent per tick.

A recipient can finish during the same tick that another agent sends to it. This minimal implementation fails that run explicitly. It does not provide transactional rollback after the commit phase. Decide on rejection or rerouting before extending it to independent concurrent tasks.

## 4. Replace the scripted policy with model decisions

Keep the imports, `Message`, `Action`, `Agent`, and `World` from the reference. Replace everything beginning with `def scripted(...)` with the following code. This gives a complete model entry point rather than leaving an undefined adapter function.

The model receives the role, world document, allowed recipient IDs, recent consumed messages, and current inputs. The SDK parses its output into `Action`; `World.validate()` still enforces routing and action semantics.

```python
import json
import os
from dataclasses import asdict
from openai import OpenAI

client = OpenAI(timeout=30.0, max_retries=0)

def model_decide(agent, messages, peers):
    state = {"role": agent.role, "context": agent.context,
             "allowed_recipients": sorted(peers),
             "history": [asdict(m) for m in agent.history[-8:]],
             "messages": [asdict(m) for m in messages]}
    response = client.responses.parse(
        model=os.environ["MODEL_NAME"],
        instructions=("Choose one action. Send relevant work to an "
                      "allowed recipient. Finish with the final result "
                      "when your assigned task is complete."),
        input=json.dumps(state),
        text_format=Action,
        max_output_tokens=800,
    )
    if response.output_parsed is None:
        raise RuntimeError("no usable action returned")
    return response.output_parsed

context = open("superswarm/test.md").read()
alpha = Agent("alpha", "Coordinator: delegate hazards to beta and "
              "supplies to gamma. Finish after both report.", context)
beta = Agent("beta", "Assess hazards. Send findings to alpha.", context)
gamma = Agent("gamma", "Assess supplies. Send findings to alpha.", context)
edges = [("alpha", "beta"), ("alpha", "gamma"),
         ("beta", "alpha"), ("gamma", "alpha")]
world = World([alpha, beta, gamma], edges)
alpha.inbox.append(Message("user", "alpha",
                           "Coordinate a response to the failing seal."))
result = world.run(model_decide, goal="alpha", max_ticks=12)
print(result)
```

### Configure and run

Set `OPENAI_API_KEY` in your environment. Set `MODEL_NAME` to a model available to your account that supports Structured Outputs. This reference reads environment variables directly and does not load a `.env` file.

Save the combined runtime and adapter as `swarm_model.py`. Run from the repository root so that `superswarm/test.md` resolves correctly:

```bash
uv run --with openai --with pydantic python swarm_model.py
```

Alpha coordinates the work. Beta reports hazards; Gamma reports supplies. Because the action contract permits one send per decision, Alpha can delegate sequentially, keeping earlier findings in history before producing the final response.

The example follows the official [OpenAI Structured Outputs documentation](https://developers.openai.com/api/docs/guides/structured-outputs). The API path is documentation-checked but has not been executed against a live model. Unlike the scripted run, a model run may end with a stall or limit error if its decisions fail to complete the task.

## 5. Failure behavior and limits

- **Unknown or disallowed recipient:** validation fails before inbox consumption. The runtime records an error and retries on a later tick.
- **Empty message or empty final result:** validation rejects the action.
- **API exception, refusal, or missing parsed output:** the decision fails and its input remains queued.
- **No pending work and no result:** `run()` raises `RuntimeError("stalled without a result")`.
- **No completion within the tick limit:** `run()` raises `RuntimeError("tick limit reached")`.

For the three-agent example, 12 ticks permit at most 36 decision calls. The adapter disables SDK retries, sets a 30-second request timeout, and caps each response at 800 output tokens. These bounds do not establish a monetary budget or an overall wall-clock deadline. Track actual usage and enforce a spending limit before longer runs.

The event log records decisions and error types. For troubleshooting model behavior, also record bounded error details and usage metadata. Never interpret a partial exchange as a successful final result.

## 6. Verification before model integration

First prove the deterministic run above. Then verify these behaviors independently:

### Invalid routing preserves input

Use the same runtime definitions:

```python
a = Agent("a", "coordinator", "context")
b = Agent("b", "worker", "context")
world = World([a, b], [("a", "b")])
message = Message("user", "a", "task")
a.inbox.append(message)

world.tick(
    lambda *args: Action(kind="send", target="unknown", content="x")
)

assert list(a.inbox) == [message]
assert world.events[0][1] == "error"
```

### Delivery happens after decisions

```python
a = Agent("a", "coordinator", "context")
b = Agent("b", "worker", "context")
world = World([a, b], [("a", "b")])
a.inbox.append(Message("user", "a", "task"))
called = []


def decide(agent, messages, peers):
    called.append(agent.id)
    return Action(kind="send", target="b", content="x")


world.tick(decide)

assert called == ["a"]
assert len(b.inbox) == 1
assert not b.history
```

### Repeated failures stop

```python
try:
    world.run(
        lambda *args: Action(kind="send", target="unknown", content="x"),
        goal="b",
        max_ticks=2,
    )
except RuntimeError as error:
    assert str(error) == "tick limit reached"
else:
    raise AssertionError("Expected the run to hit its tick limit")
```

Also cover duplicate IDs, unknown edge endpoints, multiple neighbors, completed recipients, and missing final results when moving this reference into the project.

## 7. Apply the design to this repository

- **`superswarm/context.py`:** define the ID-based `Message` record. Remove the ambiguous mixture of `context`, `window`, and queue-only history.
- **`superswarm/agent.py`:** store explicit IDs, roles, world context, inboxes, and consumed-message history.
- **`superswarm/agent_graph.py`:** maintain the registry and adjacency map, or remove the duplicate abstraction if `World` owns them.
- **`superswarm/world.py`:** implement validation, staged ticks, event recording, and a bounded run that returns a result.
- **`superswarm/tools.py`:** replace the schema requiring undefined `sign` with the `Action` contract. The reference uses structured decisions rather than function tools.
- **`main.py`:** register agents, define edges, load context, seed one task, run the chosen decision policy, and print the returned result.
- **`tests/`:** use correct imports and assertions on actual inbox contents. Cover completion and failure paths.
- **`pyproject.toml`:** declare `pydantic` directly and add `pytest` as a development dependency. Remove the unused `dotenv` import or declare `python-dotenv` directly if you retain it.

After applying those changes:

```bash
uv sync
uv run python -m pytest
uv run python main.py
```

## 8. Done means a returned result

The first working version should demonstrate all of the following:

- The scripted exchange returns its expected result in three ticks.
- Messages reach only permitted recipients and become available on the next tick.
- Failed decisions preserve their input and record an error.
- The model-backed coordinator returns a final result or an explicit failure within configured limits.
- The execution log explains how the result was produced.

The deterministic completion, invalid-routing, next-tick-delivery, and tick-limit examples were executed successfully while preparing this guide. Project source files remain unchanged.
