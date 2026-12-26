from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

import httpx

from tutor.adapters.openai_compatible.common import (
    OpenAICompatibleBase,
    _choice_content,
)
from tutor.ports.tools import ToolCall, ToolChoice, ToolSpec


class OpenAICompatibleChatModel(OpenAICompatibleBase):
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str,
        timeout_seconds: float,
        temperature: float,
        max_tokens: int | None = None,
        thinking_mode: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            base_url=base_url,
            model=model,
            api_key=api_key,
            timeout_seconds=timeout_seconds,
            client=client,
        )
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._thinking_mode = thinking_mode

    async def stream(
        self,
        messages: Sequence[Mapping[str, str]],
    ) -> AsyncIterator[str]:
        async for content in self._stream_content(self._payload(messages)):
            yield content

    async def stream_with_tools(
        self,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[ToolSpec],
        *,
        tool_choice: ToolChoice = "auto",
    ) -> AsyncIterator[str | ToolCall]:
        """Stream reply text; yield complete tool calls once the reply ends."""
        payload = self._payload(messages)
        if tools:
            payload["tools"] = [_tool_definition(tool) for tool in tools]
            payload["tool_choice"] = tool_choice
        pending: dict[int, dict[str, str]] = {}
        async for choice in self._stream_choices(payload):
            for content in _choice_content(choice):
                yield content
            delta = choice.get("delta")
            if isinstance(delta, dict):
                _merge_tool_call_deltas(pending, delta.get("tool_calls"))
        for index in sorted(pending):
            call = pending[index]
            if call["name"]:
                yield ToolCall(
                    id=call["id"] or f"call_{index}",
                    name=call["name"],
                    arguments=call["arguments"] or "{}",
                )

    def _payload(self, messages: Sequence[Mapping[str, object]]) -> dict[str, object]:
        payload: dict[str, object] = {
            "model": self.name,
            "messages": list(messages),
            "stream": True,
            "temperature": self._temperature,
        }
        if self._max_tokens is not None:
            payload["max_tokens"] = self._max_tokens
        if self._thinking_mode:
            payload["thinking"] = {"type": self._thinking_mode}
        return payload


def _tool_definition(tool: ToolSpec) -> dict[str, object]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": json.loads(json.dumps(tool.parameters)),
        },
    }


def _merge_tool_call_deltas(
    pending: dict[int, dict[str, str]],
    deltas: Any,
) -> None:
    """Join streamed tool-call fragments by index (OpenAI SSE format)."""
    if not isinstance(deltas, list):
        return
    for fragment in deltas:
        if not isinstance(fragment, dict):
            continue
        index = fragment.get("index", 0)
        if not isinstance(index, int):
            continue
        call = pending.setdefault(index, {"id": "", "name": "", "arguments": ""})
        if isinstance(fragment.get("id"), str):
            call["id"] = fragment["id"]
        function = fragment.get("function")
        if isinstance(function, dict):
            if isinstance(function.get("name"), str):
                call["name"] += function["name"]
            if isinstance(function.get("arguments"), str):
                call["arguments"] += function["arguments"]
