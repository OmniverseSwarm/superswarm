import asyncio

from fastmcp import Client

from superswarm.mcp.server import create_server
from superswarm.scenarios import build_bullying_world, build_seal_world


def call(server, tool, args=None):
    async def go():
        async with Client(server) as client:
            return (await client.call_tool(tool, args or {})).data

    return asyncio.run(go())


def test_list_agents_reports_the_world():
    agents = call(create_server(build_seal_world()), "list_agents")["agents"]

    assert [a["id"] for a in agents] == ["alpha", "beta", "gamma"]
    assert not any(a["done"] for a in agents)


def test_read_context_returns_snapshot():
    world = build_bullying_world()
    context = call(create_server(world), "read_context", {"agent_id": "alpha"})

    assert "Maplewood Middle School" in context["context"]
    assert context["peers"] == ["beta", "gamma"]
    assert context["inbox"][0]["sender"] == "user"
    assert len(world.agents["alpha"].inbox) == 1


def test_servers_are_bound_to_their_own_world():
    seal, bullying = build_seal_world(), build_bullying_world()
    seal_ctx = call(create_server(seal), "read_context", {"agent_id": "beta"})
    bullying_ctx = call(create_server(bullying), "read_context", {"agent_id": "beta"})

    assert "Aethelgard" in seal_ctx["context"]
    assert "Maplewood" in bullying_ctx["context"]
