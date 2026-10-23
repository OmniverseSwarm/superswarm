from fastmcp import FastMCP

from ..scenarios import build_seal_world


def create_server(world):
    """Build an MCP server bound to one world. Each call gets its own server and tools."""
    mcp = FastMCP("SuperSwarm MCP Server")

    @mcp.tool
    def list_agents() -> dict:
        """List the agents in the world with their roles and whether they have finished."""
        return {
            "agents": [
                {"id": a.id, "role": a.role, "done": a.done}
                for a in world.agents.values()
            ]
        }

    @mcp.tool
    def read_context(agent_id: str) -> dict:
        """Read an agent's role, peers, inbox and history without consuming its messages."""
        if agent_id not in world.agents:
            raise ValueError(f"unknown agent: {agent_id}")
        return world.get_context(agent_id)

    return mcp


mcp = create_server(build_seal_world())

if __name__ == "__main__":
    mcp.run()
