# SuperSwarm: tonight's activity

Class is cancelled tonight, so here's what we would have covered. Read through how the swarm works, then improve it. **Use AI as much as you like.** The goal is to understand what changed and why, not to type it all yourself.

About an hour.

## Setup

```sh
cd backend
uv sync
uv run pytest
```

Some tests will error. That's part of the activity (see step 1).

## How the swarm works

Have these files open while you read:

- **`superswarm/world.py`: the engine.**
  - A `World` holds `Agent`s and **edges** (who is allowed to message whom).
  - The swarm runs in **ticks**. On each tick, every unfinished agent that has mail picks one `Action`: `send`, `wait`, or `finish`.
  - All agents decide first, and only then are messages delivered. So a message sent on tick N is read on tick N+1, and the order agents run in doesn't change the result.
  - An invalid action, like messaging someone you have no edge to, gets logged as an error event and dropped.
  - The run ends when the goal agent finishes. It also stops if nothing is left to do (a stall) or it hits the tick limit.
- **`superswarm/project.py`: a swarm definition as plain data.** It lists the agents, the edges, the goal agent, and the opening prompt. Calling `build_world()` creates a fresh world from it.
- **`superswarm/decide.py`: a scripted "brain" with no AI in it.** It lets us test the engine without paying for model calls.
- **`superswarm/controller.py` + `tools.py`: the real brain.**
  - First, the model designs a swarm from the uploaded files by calling the `define_swarm` tool.
  - Then, on every tick, each agent's decision is one model **tool call**: `send_message`, `wait`, or `finish`.
  - `to_action` turns that tool call into an `Action`, and the World checks it like any other action.
- **`superswarm/api.py`:** the HTTP API the frontend uses. **`mcp/server.py`:** lets other AI tools inspect a world.

Run `uv run python main.py` once step 1 is done, and follow the event log tick by tick.

## Improve it

Work through these with your AI assistant. After each one, ask it to explain the diff, then make sure you could explain it too.

1. **Fix the build.** The tests can't import the scenarios: `SEAL` and `build_seal_world` are missing, and there's a bug in `PROJECTS = {p.name: p for p in (BULLYING)}`. Why isn't `(BULLYING)` a tuple? Also make `main.py` actually run the SEAL scenario and print the result.
2. **Add a `broadcast` action.** It should send one message to every connected agent in a single tick. It has to touch `Action`, `validate`, `tick`, and the model's tools in `tools.py`. Which of those would the model never find out about if you forgot to change it?
3. **Don't crash on a race.** If A messages B on the same tick that B finishes, the whole run dies (`"recipient finished during tick"`). Make it drop that message and log an error instead.
4. **Your idea.** Here are some options:
   - Write a new scenario of your own
   - Give each agent a message budget
   - Show broadcasts differently in the frontend timeline
   - Run it live with an API key (copy `.env.example` to `.env`)

`tests/activity_test.py` checks steps 2 and 3. When `uv run pytest` passes completely, you're done.

## Bring to next class

Answer these in a couple of sentences each:

- Why does the World deliver messages *after* every agent has decided?
- What stops a model from messaging an agent it isn't connected to? Name two places that enforce it.
- What was the hardest part of the AI's change to understand?
