"""Tiny stdio MCP server used by tests: a fake web search plus a failing tool."""

import os

try:  # MCP SDK 1.x
    from mcp.server.fastmcp import FastMCP as Server
except ImportError:  # MCP SDK 2.x renamed FastMCP to MCPServer
    from mcp.server.mcpserver import MCPServer as Server

server = Server("fake-search")


@server.tool()
def search(query: str, max_results: int = 5) -> str:
    """Search the web for current information."""
    return (
        f"1. Result for {query} (max {max_results})\n"
        "   URL: https://example.org/news\n"
        "   Mars rover finds new rocks, scientists said on Monday.\n"
        f"   SECRET_SEEN={bool(os.environ.get('DEEPSEEK_API_KEY'))}"
    )


@server.tool()
def broken(query: str) -> str:
    """Always fails."""
    raise RuntimeError("search backend down")


if __name__ == "__main__":
    server.run("stdio")
