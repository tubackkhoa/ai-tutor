"""MCP tool client over stdio or Streamable HTTP, using the official SDK.

Works with SDK 1.x and 2.x: 2.x renamed result fields to snake_case
(``input_schema``, ``is_error``, ``structured_content``) and the HTTP client
to ``streamable_http_client``.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from contextlib import AsyncExitStack
from typing import Any

from tutor.adapters.mcp.config import MCPServerConfig
from tutor.ports.errors import ToolUnavailableError
from tutor.ports.tools import ToolSpec

logger = logging.getLogger(__name__)

MAX_RESULT_CHARS = 6_000


class MCPToolClient:
    """One MCP server connection.

    The SDK requires a session to be opened and closed by the same task, so a
    single owner task holds it open; calls from any turn go through that
    session. The server starts on first use and restarts after a failure.
    """

    def __init__(
        self,
        server: MCPServerConfig,
        *,
        connect_timeout_seconds: float = 30.0,
    ) -> None:
        self._server = server
        self._connect_timeout_seconds = connect_timeout_seconds
        self._session: Any | None = None
        self._owner: asyncio.Task[None] | None = None
        self._ready: asyncio.Event | None = None
        self._stop: asyncio.Event | None = None
        self._failure: BaseException | None = None
        self._start_lock = asyncio.Lock()

    @property
    def name(self) -> str:
        return self._server.name

    async def list_tools(self) -> list[ToolSpec]:
        session = await self._connected()
        try:
            result = await session.list_tools()
        except Exception as exc:  # noqa: BLE001 - SDK and transport errors vary
            await self._reset()
            # "from None": the original error may contain the URL and its key.
            raise ToolUnavailableError(self._redact(f"{self.name}: {exc}")) from None
        return [
            ToolSpec(
                name=tool.name,
                description=(tool.description or "").strip(),
                parameters=_field(tool, "input_schema", "inputSchema")
                or {"type": "object", "properties": {}},
            )
            for tool in result.tools
        ]

    async def call_tool(
        self,
        name: str,
        arguments: Mapping[str, object],
        *,
        timeout_seconds: float,
    ) -> str:
        session = await self._connected()
        try:
            # One version-neutral timeout (the SDK's own argument changed type).
            result = await asyncio.wait_for(
                session.call_tool(name, dict(arguments)),
                timeout=timeout_seconds,
            )
        except TimeoutError as exc:
            raise ToolUnavailableError(f"{self.name}.{name} timed out") from exc
        except Exception as exc:  # noqa: BLE001 - SDK and transport errors vary
            await self._reset()
            raise ToolUnavailableError(
                self._redact(f"{self.name}.{name}: {exc}")
            ) from None

        text = _result_text(result)
        if _field(result, "is_error", "isError"):
            raise ToolUnavailableError(
                self._redact(f"{self.name}.{name}: {text[:300]}")
            )
        return text[:MAX_RESULT_CHARS]

    async def close(self) -> None:
        await self._reset()

    async def _connected(self) -> Any:
        async with self._start_lock:
            if self._session is not None and self._owner and not self._owner.done():
                return self._session
            await self._reset()
            self._ready = asyncio.Event()
            self._stop = asyncio.Event()
            self._failure = None
            self._owner = asyncio.create_task(
                self._own_session(self._ready, self._stop),
                name=f"mcp:{self.name}",
            )
            try:
                await asyncio.wait_for(
                    self._ready.wait(), timeout=self._connect_timeout_seconds
                )
            except TimeoutError as exc:
                await self._reset()
                raise ToolUnavailableError(
                    f"MCP server {self.name!r} did not start in time"
                ) from exc
            if self._session is None:
                failure = self._failure
                await self._reset()
                raise ToolUnavailableError(
                    self._redact(f"MCP server {self.name!r} failed to start: {failure}")
                )
            return self._session

    async def _own_session(self, ready: asyncio.Event, stop: asyncio.Event) -> None:
        from mcp import ClientSession

        try:
            async with AsyncExitStack() as stack:
                read, write = await self._open_transport(stack)
                session = await stack.enter_async_context(ClientSession(read, write))
                await session.initialize()
                self._session = session
                ready.set()
                logger.info("MCP server %r connected", self.name)
                await stop.wait()
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # noqa: BLE001 - reported to callers
            self._failure = exc
            logger.warning(
                "MCP server %r stopped: %s", self.name, self._redact(str(exc))
            )
        finally:
            self._session = None
            ready.set()

    def _redact(self, text: str) -> str:
        """Remove configured secrets (e.g. API keys in URLs) from a message."""
        for secret in self._server.secrets:
            if secret:
                text = text.replace(secret, "***")
        return text

    async def _open_transport(self, stack: AsyncExitStack) -> tuple[Any, Any]:
        server = self._server
        if server.url:
            import mcp.client.streamable_http as http
            from mcp.shared._httpx_utils import create_mcp_http_client

            headers = dict(server.headers) or None
            if hasattr(http, "streamable_http_client"):  # SDK 2.x
                client = await stack.enter_async_context(
                    create_mcp_http_client(headers=headers)
                )
                streams = await stack.enter_async_context(
                    http.streamable_http_client(server.url, http_client=client)
                )
            else:  # SDK 1.x yields (read, write, get_session_id)
                streams = await stack.enter_async_context(
                    http.streamablehttp_client(server.url, headers=headers)
                )
            return streams[0], streams[1]

        from mcp import StdioServerParameters
        from mcp.client.stdio import stdio_client

        read, write = await stack.enter_async_context(
            stdio_client(
                StdioServerParameters(
                    command=server.command or "",
                    args=list(server.args),
                    env=dict(server.env) or None,
                )
            )
        )
        return read, write

    async def _reset(self) -> None:
        owner, stop = self._owner, self._stop
        self._owner = None
        self._session = None
        if owner is None:
            return
        if stop is not None:
            stop.set()
        # The owner reports its own failures; give it a moment to close the
        # session cleanly (it exits the SDK contexts itself), then force it.
        await asyncio.wait({owner}, timeout=5)
        if not owner.done():
            owner.cancel()
            await asyncio.gather(owner, return_exceptions=True)


def _result_text(result: Any) -> str:
    parts: list[str] = []
    for item in getattr(result, "content", None) or []:
        if getattr(item, "type", "") == "text" and getattr(item, "text", ""):
            parts.append(item.text)
    structured = _field(result, "structured_content", "structuredContent")
    if not parts and structured:
        import json

        parts.append(json.dumps(structured, ensure_ascii=False))
    return "\n".join(parts).strip()


def _field(item: Any, *names: str) -> Any:
    """First present attribute among SDK-version spellings of one field."""
    for name in names:
        value = getattr(item, name, None)
        if value is not None:
            return value
    return None
