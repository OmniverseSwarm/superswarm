from typing import Self

from pydantic import BaseModel, Field, model_validator

from .world import Agent, Message, World


class AgentSpec(BaseModel):
    id: str = Field(min_length=1)
    role: str = Field(min_length=1)
    title: str = ""  # short display label, e.g. "coordinator"
    context: str = ""  # this agent's starting knowledge; falls back to the project context


class Project(BaseModel):
    """
    A swarm definition: who the agents are, who may message whom, and what to ask.

    A project is plain data (JSON-serializable) and can build any number of fresh
    worlds. It is validated on creation, so a bad definition fails before it runs.
    """

    name: str = Field(min_length=1)
    description: str = ""
    context: str = Field(min_length=1)
    agents: list[AgentSpec] = Field(min_length=1)
    edges: list[tuple[str, str]] = []
    goal: str
    prompt: str = Field(min_length=1)

    @model_validator(mode="after")
    def check(self) -> Self:
        if self.goal not in {a.id for a in self.agents}:
            raise ValueError(f"goal {self.goal!r} is not an agent")
        self.build_world()  # World rejects duplicate IDs and unknown edge endpoints
        return self

    def build_world(self):
        """Create a fresh world with the prompt waiting in the goal agent's inbox."""
        world = World(
            [Agent(a.id, a.role, a.context or self.context) for a in self.agents], self.edges
        )
        world.agents[self.goal].inbox.append(Message("user", self.goal, self.prompt))
        return world

    def run(self, decide, max_ticks=12):
        """Run a fresh world to completion and return (result, world)."""
        world = self.build_world()
        return world.run(decide, goal=self.goal, max_ticks=max_ticks), world
