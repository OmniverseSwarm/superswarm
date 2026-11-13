"""Tool definitions the model calls: one to design a swarm, three to act on each tick, one to narrate it."""

from pydantic import BaseModel, Field

from .project import AgentSpec, Project
from .world import Action


class Outgoing(BaseModel):
    target: str = Field(description="ID of the agent to message")
    content: str = Field(min_length=1, description="The message")


class SendMessage(BaseModel):
    messages: list[Outgoing] = Field(
        min_length=1, description="One message per recipient; message several agents at once to work in parallel"
    )


class Wait(BaseModel):
    pass


class Finish(BaseModel):
    result: str = Field(min_length=1, description="The final result of your task")


class AgentPlan(BaseModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9_-]{0,23}$", description="Short unique lowercase name")
    title: str = Field(min_length=1, description="Two or three word label, e.g. 'risk analyst'")
    role: str = Field(
        min_length=1,
        description="Instructions and priors: responsibilities, assumptions, stance, "
        "who to report to, and when to finish",
    )
    context: str = Field(
        min_length=1,
        description="Only what this agent would know at the start, taken from the documents. "
        "Leave out facts held by others, so it must learn them through messages",
    )


class EdgePlan(BaseModel):
    sender: str
    receiver: str


class SwarmPlan(BaseModel):
    name: str = Field(min_length=1, description="Short project name")
    description: str = Field(description="One sentence summary")
    agents: list[AgentPlan] = Field(min_length=2, max_length=8)
    edges: list[EdgePlan] = Field(min_length=1, description="Directed: who may message whom")
    goal: str = Field(description="ID of the agent that receives the prompt and must finish with the result")
    prompt: str = Field(min_length=1, description="Opening message delivered to the goal agent")

    def to_project(self, documents: str) -> Project:
        return Project(
            name=self.name,
            description=self.description,
            context=documents,
            agents=[AgentSpec(**a.model_dump()) for a in self.agents],
            edges=[(e.sender, e.receiver) for e in self.edges],
            goal=self.goal,
            prompt=self.prompt,
        )


def inline(schema: dict) -> dict:
    """Resolve $defs references; function-calling schemas are safest without them."""
    defs = schema.pop("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(dict(defs[node["$ref"].split("/")[-1]]))
            return {k: walk(v) for k, v in node.items() if k != "title"}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)


def function(name: str, description: str, model: type[BaseModel]) -> dict:
    return {"name": name, "description": description, "parameters": inline(model.model_json_schema())}


DEFINE_SWARM = function(
    "define_swarm",
    "Design the agents, their starting contexts and priors, and the communication graph.",
    SwarmPlan,
)


class WorldSummary(BaseModel):
    happened: str = Field(min_length=1, description="One or two sentences: what happened in this tick")
    situation: str = Field(
        min_length=1,
        description="Two to four sentences: where things stand overall now, open questions, and what is likely next",
    )


SUMMARIZE = function(
    "summarize",
    "Summarize the latest tick and the overall situation for a human watching the swarm.",
    WorldSummary,
)


def decision_tools(peers, can_finish=True) -> list[dict]:
    tools = []
    if peers:
        send = function("send_message", "Send messages to agents you are connected to.", SendMessage)
        send["parameters"]["properties"]["messages"]["items"]["properties"]["target"]["enum"] = sorted(peers)
        tools.append(send)
    tools.append(function("wait", "Do nothing this tick.", Wait))
    if can_finish:
        tools.append(function("finish", "Finish your task with its final result.", Finish))
    return tools


def to_action(name: str, args: dict) -> Action | list[Action]:
    if name == "send_message":
        call = SendMessage.model_validate(args)
        return [Action(kind="send", target=m.target, content=m.content) for m in call.messages]
    if name == "wait":
        return Action(kind="wait")
    if name == "finish":
        return Action(kind="finish", content=Finish.model_validate(args).result)
    raise ValueError(f"unknown tool: {name}")
