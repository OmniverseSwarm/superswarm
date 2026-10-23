# SuperSwarm

Tick-based multi-agent swarm. Agents exchange messages along allowed edges; each tick
every agent with mail picks one action (`send`, `wait`, `finish`).

```
superswarm/
  world.py        Message, Action, Agent, World (the engine)
  project.py      Project, AgentSpec: validated, JSON-serializable swarm definitions
  decide.py       model-free scripted policy for tests and the CLI demo
  scenarios/      built-in projects (SEAL, BULLYING) and their markdown contexts
  api.py          FastAPI app for the frontend (one APIController instance)
  controller.py   APIController: model designs the swarm from files, then one tool call per agent per tick
  tools.py        tool schemas: define_swarm, send_message, wait, finish
  llm.py          OpenAI-compatible tool-calling client (OPENAI_API_KEY, MODEL_NAME, OPENAI_BASE_URL)
  mcp/server.py   FastMCP server exposing list_agents and read_context
main.py           runs the seal scenario with the scripted policy
server.py         fastmcp CLI entry point
```

```sh
cd backend
uv run python main.py                 # scripted demo run
uv run uvicorn superswarm.api:app --port 8000  # HTTP API used by the frontend
uv run pytest                         # tests (live model test needs OPENAI_API_KEY and MODEL_NAME)
uv run python -m superswarm.mcp.server  # MCP server over stdio
uv run fastmcp inspect server.py:mcp
```
