"""Entry point for the fastmcp CLI, which can't load package-relative imports by path."""

from superswarm.mcp.server import mcp

if __name__ == "__main__":
    mcp.run()
