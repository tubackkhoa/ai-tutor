import asyncio
import json
import sys
from pathlib import Path

import pytest

from tutor.adapters.mcp import MCPServerConfig, MCPToolClient, load_mcp_servers
from tutor.ports.errors import ToolUnavailableError

SERVER = Path(__file__).parents[1] / "fixtures" / "fake_mcp_search_server.py"


def _client() -> MCPToolClient:
    return MCPToolClient(
        MCPServerConfig(name="fake", command=sys.executable, args=(str(SERVER),))
    )


def test_stdio_mcp_server_lists_and_calls_tools(monkeypatch) -> None:
    # Provider secrets in this process must not reach the MCP server.
    monkeypatch.setenv("DEEPSEEK_API_KEY", "should-not-leak")

    async def scenario() -> None:
        client = _client()
        try:
            tools = {tool.name: tool for tool in await client.list_tools()}
            assert set(tools) == {"search", "broken"}
            assert "query" in tools["search"].parameters["properties"]

            results = await asyncio.gather(
                *(
                    client.call_tool("search", {"query": f"q{i}"}, timeout_seconds=10)
                    for i in range(3)
                )
            )
            assert [r.splitlines()[0] for r in results] == [
                f"1. Result for q{i} (max 5)" for i in range(3)
            ]
            assert "SECRET_SEEN=False" in results[0]

            with pytest.raises(
                ToolUnavailableError, match="Error executing tool broken"
            ):
                await client.call_tool("broken", {"query": "x"}, timeout_seconds=10)
            # A tool error does not break the connection.
            assert "Result for again" in await client.call_tool(
                "search", {"query": "again"}, timeout_seconds=10
            )
        finally:
            await client.close()

    asyncio.run(scenario())


def test_missing_server_command_is_a_tool_error() -> None:
    async def scenario() -> None:
        client = MCPToolClient(
            MCPServerConfig(name="ghost", command="/nonexistent/mcp-server"),
            connect_timeout_seconds=10,
        )
        with pytest.raises(ToolUnavailableError):
            await client.list_tools()
        await client.close()

    asyncio.run(scenario())


def test_config_expands_variables_and_skips_unusable_servers(tmp_path: Path) -> None:
    path = tmp_path / "mcp_servers.json"
    path.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "search": {"command": "ddg-mcp", "args": ["--safe"]},
                    "exa": {"url": "https://mcp.example/mcp?key=${EXA_API_KEY}"},
                    "needs_key": {
                        "url": "https://x.example/mcp",
                        "headers": {"Authorization": "Bearer ${MISSING_KEY}"},
                    },
                    "off": {"command": "x", "disabled": True},
                }
            }
        )
    )

    servers = load_mcp_servers(path, {"EXA_API_KEY": "k123"})

    assert [(s.name, s.transport) for s in servers] == [
        ("search", "stdio"),
        ("exa", "http"),
    ]
    assert servers[0].args == ("--safe",)
    assert servers[1].url == "https://mcp.example/mcp?key=k123"


def test_missing_config_file_means_no_tools(tmp_path: Path) -> None:
    assert load_mcp_servers(tmp_path / "absent.json") == []


def test_server_needs_exactly_one_transport(tmp_path: Path) -> None:
    path = tmp_path / "mcp_servers.json"
    path.write_text(json.dumps({"mcpServers": {"bad": {"url": "u", "command": "c"}}}))

    with pytest.raises(ValueError, match="exactly one"):
        load_mcp_servers(path, {})


def test_api_keys_from_env_are_tracked_and_redacted(tmp_path: Path) -> None:
    path = tmp_path / "mcp_servers.json"
    path.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "exa": {
                        # Port 9 refuses connections, so the call fails.
                        "url": "http://127.0.0.1:9/mcp?exaApiKey=${EXA_API_KEY}",
                        "headers": {"x-api-key": "${EXA_API_KEY}"},
                    }
                }
            }
        )
    )
    secret = "exa-secret-123456"
    (server,) = load_mcp_servers(path, {"EXA_API_KEY": secret})

    assert server.headers == {"x-api-key": secret}
    assert server.secrets == (secret,)
    assert secret not in repr(server)

    async def scenario() -> str:
        client = MCPToolClient(server, connect_timeout_seconds=10)
        try:
            await client.list_tools()
        except ToolUnavailableError as exc:
            return str(exc) + repr(exc.__cause__)
        finally:
            await client.close()
        return ""

    message = asyncio.run(scenario())
    assert message
    assert secret not in message
