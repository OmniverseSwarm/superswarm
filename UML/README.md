# SuperSwarm UML

Simple proposed production design, authored directly in PlantUML. These are
interfaces to implement, not documentation of an existing FastAPI server.
Domain names follow the demo in `main.py`.

## Tools

[Tool interface source](tools/tool-interface.puml) · [PNG](tools/png/tool-interface.png)

[Tool interface sequence source](tools/tool-interface-sequence.puml) · [PNG](tools/png/tool-interface-sequence.png)

A dispatcher resolves a tool name, validates its JSON arguments, and invokes a
Tool implementation against a World. Start with send_message, read_context, and
finish. World owns graph and action validation. Read context returns a snapshot
without consuming messages. Mutations are staged and committed at tick boundaries
so messages remain available on the next tick, as in the demo.

## FastAPI

[Server structure source](fastapi/server-structure.puml) · [PNG](fastapi/png/server-structure.png)

[Tool call flow source](fastapi/tool-call-flow.puml) · [PNG](fastapi/png/tool-call-flow.png)

WorldService looks up worlds and serializes operations per world. Both HTTP
callers and agent decisions use the same tool dispatcher. The HTTP boundary
validates request bodies and authenticates and authorizes the caller's world and
agent access before dispatch. The initial storage is an in-process world map;
persistence and background execution can be modeled later.

Tool, ToolDispatcher, WorldService, and the HTTP routes are proposed additions.
World methods shown here describe the target interface: action staging and
context reading must be extracted from or added to the current demo runtime.
This change only adds modeling artifacts.

## Render

Run `./UML/render.sh` from the repository root with PlantUML and Graphviz installed.
Each `.puml` renders into a sibling `png/` directory. Styling is shared through
`style.iuml`. The existing empty `projects.puml` is left untouched.
