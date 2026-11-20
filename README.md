# SuperSwarm

SuperSwarm turns a scenario document into a simulation of AI agents. You upload one or more files and state a goal. A model designs a set of agents from the files, gives each agent only what it would know at the start, and connects them. The agents then message each other tick by tick until the coordinating agent finishes with a result. The web app replays the run as a live graph, a pannable timeline, a per-tick world summary, and the sentiment of each message.

- [`backend/`](backend/README.md): the Python simulation engine, the HTTP API (FastAPI) and an MCP server.
- [`frontend/`](frontend/README.md): the Next.js app for creating and replaying runs.

## Prerequisites

| Tool | Used for | Notes |
| --- | --- | --- |
| [uv](https://docs.astral.sh/uv/) | Backend | Installs Python 3.14 for you (see `backend/.python-version`) |
| [Bun](https://bun.sh/) 1.4+ | Installing frontend dependencies | |
| Node.js 24+ | Running the Next.js dev server | `scripts/run.sh` starts it with `npx` |
| An OpenAI-compatible model API | Designing agents, agent decisions, summaries | OpenAI, DeepSeek, or any provider with tool calling |

The sentiment model runs locally on CPU. The first run downloads about 540 MB of model weights from Hugging Face.

## Setup (once)

```sh
# 1. Model settings: the backend reads these only from backend/.env, never from your shell
cp backend/.env.example backend/.env
$EDITOR backend/.env          # set OPENAI_API_KEY, MODEL_NAME, OPENAI_BASE_URL

# 2. Dependencies
(cd backend && uv sync)       # Python packages, including CPU-only torch
(cd frontend && bun install)  # JavaScript packages
```

Example `backend/.env` for DeepSeek:

```ini
OPENAI_API_KEY=sk-...
MODEL_NAME=deepseek-flash
OPENAI_BASE_URL=https://api.deepseek.com
```

## Run

```sh
./scripts/run.sh
```

This starts both servers:

- Frontend: <http://localhost:3000>. Open this one.
- Backend API: <http://localhost:8000>. The frontend forwards `/api/*` requests here.

Press **Ctrl+C** once to stop both. To use other ports, set environment variables:

```sh
BACKEND_PORT=8100 FRONTEND_PORT=3100 ./scripts/run.sh
```

To run the servers in separate terminals instead:

```sh
cd backend && uv run uvicorn superswarm.api:app --port 8000
cd frontend && bun dev        # uses BACKEND_URL, default http://127.0.0.1:8000
```

The backend does not reload when code changes, so restart it after editing Python files. The frontend dev server reloads on its own.

## Using it

1. Open <http://localhost:3000>.
2. Upload one or more context files (`.md`, `.txt`, `.csv`, `.json` or `.pdf`, up to 25 MB each) and describe the goal. To try it out, use one of the scenarios in `backend/superswarm/scenarios/`:
   - `bullying.md`: a middle school responds to a bullying case.
   - `nvidia_earnings.md`: an investment committee decides what to do with its NVIDIA position after the CEO resigns, using real market data as of November 12, 2026.
3. The page shows "Designing agents…" while the model plans the swarm, then the run plays live.
4. Reading the replay:
   - **Graph:** agents drift apart. A coloured dot travels along a curve for each message sent in the current tick. Each agent's ring shows the sentiment of the last message it sent (green positive, grey neutral, red negative).
   - **Timeline:** each event is a chip. Click or drag to move the playhead. Middle-drag (or Shift+scroll) pans.
   - **Sidebar:** the world summary at the playhead, then the selected agent's history. Click an agent in the graph or timeline to select it.

Runs are kept in memory only, so restarting the backend clears them.

## Tests

```sh
cd backend && uv run pytest tests/api_test.py tests/llm_test.py tests/parallel_test.py
cd frontend && bunx tsc --noEmit && bun run lint
```

The tests never call a real model, and they use a fake sentiment classifier.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| Creating a project fails with *503 no model configured* | Fill in all three values in `backend/.env`, then restart the backend. |
| The first message of a run takes 15–25 s longer | The sentiment model loads once per backend process. This is expected. |
| `Address already in use` | Another server is using the port. Stop it, or set `BACKEND_PORT`/`FRONTEND_PORT`. |
| Runs fail with *tick limit reached* | The coordinating agent did not finish within 40 ticks (`MAX_TICKS` in `backend/superswarm/controller.py`). Try a clearer goal or a stronger model. |
| Model errors (e.g. 429) shown as error chips in the timeline | Each tick sends one request per active agent at the same time. Your provider may be rate-limiting you. |

## Known issue

`backend/superswarm/scenarios/__init__.py` currently fails to import (`PROJECTS = {... for p in (BULLYING)}`, and `SEAL` is missing). Until it is fixed, `uv run pytest` with no arguments, `uv run python main.py` and the MCP server will fail at import. The web app does not use that module and is unaffected.


## Running the new version

`cargo run --release -p superswarm`
