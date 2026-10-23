"""Tool definitions the model calls: one to design a swarm, three to act on each tick."""

from pydantic import BaseModel, Field

from .project import AgentSpec, Project
from .world import Action


class SendMessage(BaseModel):
    target: str = Field(description="ID of the agent to message")
    content: str = Field(min_length=1, description="The message")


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
        description="What this agent knows at the start: the facts and excerpts from the "
        "documents it needs, written for this agent",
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


def decision_tools(peers) -> list[dict]:
    tools = []
    if peers:
        send = function("send_message", "Send one message to an agent you are connected to.", SendMessage)
        send["parameters"]["properties"]["target"]["enum"] = sorted(peers)
        tools.append(send)
    tools.append(function("wait", "Do nothing this tick.", Wait))
    tools.append(function("finish", "Finish your task with its final result.", Finish))
    return tools


def to_action(name: str, args: dict) -> Action:
    if name == "send_message":
        call = SendMessage.model_validate(args)
        return Action(kind="send", target=call.target, content=call.content)
    if name == "wait":
        return Action(kind="wait")
    if name == "finish":
        return Action(kind="finish", content=Finish.model_validate(args).result)
    raise ValueError(f"unknown tool: {name}")
