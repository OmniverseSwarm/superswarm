# SuperSwarm

Tick-based multi-agent swarm. Agents exchange messages along allowed edges. Each tick,
every agent with mail decides at the same time, in parallel. An agent either sends messages
(to one or more neighbors), waits, or, for the goal agent only, finishes. For setup and running
the full app, see the [root README](../README.md).

```
superswarm/
  world.py        Message, Action, Agent, World (the engine)
  project.py      Project, AgentSpec: validated, JSON-serializable swarm definitions
  decide.py       model-free scripted policy for tests and the CLI demo
  scenarios/      scenario documents (bullying.md, nvidia_earnings.md, seal.md) and built-in projects
  api.py          FastAPI app for the frontend (one APIController instance)
  controller.py   APIController: model designs the swarm from files, then one tool call per agent per tick
  tools.py        tool schemas: define_swarm, send_message, wait, finish, summarize
  sentiment.py    local message sentiment (finiteautomata/bertweet-base-sentiment-analysis)
  llm.py          OpenAI-compatible tool-calling client (OPENAI_API_KEY, MODEL_NAME, OPENAI_BASE_URL)
  mcp/server.py   FastMCP server exposing list_agents and read_context
main.py           runs the seal scenario with the scripted policy
server.py         fastmcp CLI entry point
```

```sh
cd backend
uv sync                                        # install dependencies (once)
uv run uvicorn superswarm.api:app --port 8000  # HTTP API used by the frontend
uv run pytest tests/api_test.py tests/llm_test.py tests/parallel_test.py   # tests that import today

# These need superswarm/scenarios/__init__.py fixed first (see the root README's known issue):
uv run python main.py                          # scripted demo run
uv run pytest                                  # whole suite
uv run python -m superswarm.mcp.server         # MCP server over stdio
uv run fastmcp inspect server.py:mcp
```

Model settings come only from `backend/.env` (copy `.env.example`). The backend does not
reload when code changes, so restart it after editing.
