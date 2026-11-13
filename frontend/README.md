# SuperSwarm frontend

Next.js app built from the Penpot design:

- `/` creates a project from context files and a goal (`components/CreateProject.tsx`).
- `/projects/[id]` replays a run: agent graph, per-agent history and a scrubbable timeline
  (`components/SwarmReplay.tsx`, `AgentGraph.tsx`, `AgentHistory.tsx`, `Timeline.tsx`).

`/api/*` is proxied to the backend (`BACKEND_URL`, default `http://127.0.0.1:8000`).

The easiest way to run both servers is `./scripts/run.sh` from the repository root (see the
[root README](../README.md)). To run them separately:

```sh
cd ../backend && uv run uvicorn superswarm.api:app --port 8000   # in one terminal
bun install && bun dev                                           # in another
```

Creating a project needs a model: set `OPENAI_API_KEY`, `MODEL_NAME` and `OPENAI_BASE_URL`
in `backend/.env` (see `backend/.env.example`). The replay page polls while the
model designs the agents and runs the swarm.
