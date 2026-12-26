"""Built-in projects: a markdown context shared by an alpha coordinator and two sector agents."""

from pathlib import Path

from ..project import AgentSpec, Project

SCENARIOS = Path(__file__).resolve().parents[3] / "scenarios"  # shared, at the repository root
EDGES = [("alpha", "beta"), ("alpha", "gamma"), ("beta", "alpha"), ("gamma", "alpha")]


def load(name):
    return (SCENARIOS / f"{name}.md").read_text()


def coordinated(name, description, roles, prompt):
    return Project(
        name=name,
        description=description,
        context=load(name),
        agents=[
            AgentSpec(id=agent_id, title=title, role=role)
            for agent_id, (title, role) in roles.items()
        ],
        edges=EDGES,
        goal="alpha",
        prompt=prompt,
    )


BULLYING = coordinated(
    "bullying",
    "Maplewood Middle School: respond to a bullying case fairly and safely.",
    {
        "alpha": ("coordinator", "Coordinator: send Jordan's safety to beta and evidence to gamma. Finish with a response plan after both reports."),
        "beta": ("safety lead", "Safety and wellbeing: assess Jordan's safety. Report to alpha."),
        "gamma": ("evidence lead", "Evidence and intervention: gather facts. Report to alpha."),
    },
    "Ms. Alvarez received Sam's anonymous note. Coordinate a response.",
)

PROJECTS = {p.name: p for p in (BULLYING)}


def build_bullying_world():
    return BULLYING.build_world()
