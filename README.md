# SuperSwarm

SuperSwarm is a desktop app that turns documents into a simulation of the people in them. Give it one or more text files and a goal. A local Gemma model casts the people involved as agents, gives each one only what they would know at the start, and lets them message each other until the coordinator reaches a decision. You can watch the run live and replay it afterwards.

The model runs on your machine. After the one-time model download, your documents and runs stay local.

![A SuperSwarm run: the agent graph, the timeline below it, and the sidebar on the right](docs/screenshots/replay.png)

## Quick start

You need:

- [Rust](https://rustup.rs/) through `rustup`, which installs the version pinned in `rust-toolchain.toml`
- A C++ compiler, Clang and CMake, to build llama.cpp (on macOS: `xcode-select --install`, plus CMake)
- About 3 GB of free disk space for the model, plus room for the build

On a Mac:

```sh
cargo run --release -p superswarm
```

On Linux with an NVIDIA GPU and the CUDA toolkit:

```sh
cargo run --release -p superswarm --features cuda
```

> **CUDA settings:** `.cargo/config.toml` is set up for an RTX 3060 (`CUDAARCHS = "86"`) and GCC 15 at `/usr/bin/g++-15`. Change both to match your machine before building.

The first build takes several minutes because it compiles llama.cpp and the UI renderer.

To look around without the model, open the sample run:

```sh
cargo run --release -p superswarm -- --demo
```

### The model

SuperSwarm uses Gemma 4 E2B (`gemma-4-E2B-it-Q4_0.gguf`, 2.84 GB). If it isn't on disk, the start screen offers to download it to `models/`. An interrupted download can be resumed, and the finished file is checked before use.

To use a copy stored elsewhere, set its path:

```sh
SUPERSWARM_MODEL=/path/to/gemma-4-E2B-it-Q4_0.gguf cargo run --release -p superswarm
```

## Using the app

The screenshots show the built-in sample run, except for the start screen.

### 1. Start a run

<img src="docs/screenshots/start.png" width="640" alt="The start screen with a goal, one document, the bundled scenarios and the Start simulation button">

1. Write a goal, such as "Decide how the school should respond to the bullying."
2. Add documents by dropping them on the window or choosing a file, or pick a bundled scenario.
3. When the model shows as ready, select **Start simulation**. The model designs the agents first, then the run plays live.

### 2. Follow the conversation

The image at the top of this page shows a run paused on tick 2.

| Area | What it shows |
| --- | --- |
| Graph | The agents and the messages moving between them. A ring shows the tone of an agent's latest message (green positive, grey neutral, red negative), and ★ marks the coordinator. |
| Timeline | What each agent did on every tick. `←` is a message received, `→` a message sent, `·` a wait, `!` an error or rejected decision, and `done` the final decision. Point at a chip to read it. |
| Sidebar | A summary of the situation, what happened on this tick, and the selected agent's history. |

- Click an agent in the graph to select it.
- Click a tick in the timeline to jump to it. Middle-drag or Shift+scroll to pan.
- Press Space to play or pause, and the left and right arrow keys to step through ticks.
- Select **Stop** to end a run early. The finished ticks stay on screen, and you can still replay or export them.

### 3. Read the result

![The end of a run, with the result card at the top of the sidebar](docs/screenshots/result.png)

When the run ends, the sidebar shows the coordinator's decision. It can also list the next steps, the input that shaped the decision, and any dissent.

**Export** saves the run to `transcripts/` as Markdown for reading and JSON for scripts. Runs are not saved automatically.

## How it works

A run moves in rounds called ticks:

1. **Plan.** The model reads the goal and documents, then designs the agents, who can message whom, and which agent coordinates.
2. **Decide.** Every agent with new messages decides at the same time: send messages or wait. Only the coordinator can finish the run.
3. **Check.** The engine validates each decision. A rejected one goes back to the agent with the reason, so it can try again.
4. **Deliver.** Accepted messages arrive on the next tick, and steps 2 to 4 repeat.
5. **Finish.** The coordinator gives a final decision after hearing from everyone it is connected to, or when its deadline arrives.

The model also scores the tone of each message and narrates each tick. Both are for the viewer only; agents never see them.

Every model reply is constrained by a grammar, so it has to be valid JSON and can only address agents the sender is connected to. Agents deciding on the same tick are batched together on the GPU.

## Limits

- Documents must be plain text, such as Markdown or `.txt`. PDFs are not supported.
- The model sees only the first 24,000 characters of all documents combined. The rest is ignored, and the start screen warns you when that will happen.
- A swarm has 2 to 8 agents. The coordinator must finish by tick 12, and a run stops after 20 ticks at most.
- Results vary between runs, even with the same input.
- Gemma 4 E2B is a small model. It can misread documents or reach weak conclusions, so don't treat a result as advice or a prediction.

## Project layout

| Path | Contents |
| --- | --- |
| [`crates/superswarm`](crates/superswarm) | The desktop app: start screen, graph, timeline, sidebar and model download |
| [`crates/swarm-core`](crates/swarm-core) | The simulation: tick loop, rules, prompts, grammars and transcripts. It does not depend on a particular model. |
| [`crates/swarm-llm`](crates/swarm-llm) | Gemma inference through llama.cpp, with batching |
| [`scenarios`](scenarios) | The bundled scenario documents shown on the start screen |
| [`bench`](bench) | Real events with known outcomes, for comparing the swarm with single model calls |

To use another model, implement the `Model` trait in [`controller.rs`](crates/swarm-core/src/controller.rs).

## Development

Run the simulation tests, which don't need the model:

```sh
cargo test -p swarm-core
```

The commands below load the model from `models/`. Add `--features cuda` after `-p swarm-llm` on an NVIDIA machine.

Run a swarm in the terminal, without the app:

```sh
cargo run --release -p swarm-llm --example run -- path/to/document.md "Your goal"
```

Run the benchmark once per event, then summarize the newest results (needs Python 3):

```sh
cargo run --release -p swarm-llm --example bench -- 1
python3 bench/analyze.py
```

## License

MIT
