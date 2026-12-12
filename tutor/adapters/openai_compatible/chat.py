from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence

import httpx

from tutor.adapters.openai_compatible.common import OpenAICompatibleBase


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

        async for content in self._stream_content(payload):
            yield content
