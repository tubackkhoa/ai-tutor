"""Provider-neutral tool interfaces (MCP servers sit behind ToolClient)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """A callable tool: a name, a description, and a JSON Schema for arguments."""

    name: str
    description: str
    parameters: Mapping[str, object] = field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A model's request to run one tool; ``arguments`` is raw JSON text."""

    id: str
    name: str
    arguments: str


# "required" forces a call (for a stage that must act, e.g. a transfer).
ToolChoice = Literal["auto", "none", "required"]


class ToolCallingChatModel(Protocol):
    """A chat model that can stream text and request tool calls in one reply."""

    @property
    def name(self) -> str: ...

    def stream_with_tools(
        self,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[ToolSpec],
        *,
        tool_choice: ToolChoice = "auto",
    ) -> AsyncIterator[str | ToolCall]: ...


class ToolClient(Protocol):
    """One tool server (for example an MCP server)."""

    @property
    def name(self) -> str: ...

    async def list_tools(self) -> list[ToolSpec]: ...

    async def call_tool(
        self,
        name: str,
        arguments: Mapping[str, object],
        *,
        timeout_seconds: float,
    ) -> str: ...

    async def close(self) -> None: ...
