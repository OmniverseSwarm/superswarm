# orchestration tool

from dataclassses import dataclass

class Tool:
    def __init__(self, name: str, json_schema: dict):
        self.name = name
        self.json_schema = json_schema

    def execute(self, world: World, agent_id: str):

        raise NotImplementedError("Tool execution not implemented yet.")

@dataclass
class ToolResult:
    ok: bool
    data: dict
    error: str = None

class ToolDispatcher:
    def __init__(self):
        self.tools = {} # {name: Tool instance}

    def dispatch(self, call: ToolCall, context: ToolContext, world: World) -> ToolResult:
        pass