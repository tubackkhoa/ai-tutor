from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence

import httpx

from tutor.adapters.openai_compatible.common import OpenAICompatibleBase
from tutor.ports.errors import ProviderUnavailableError
from tutor.ports.vision import VisionImage


class OpenAICompatibleVisionProvider(OpenAICompatibleBase):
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
        messages: Sequence[Mapping[str, object]],
        images: Sequence[VisionImage],
    ) -> AsyncIterator[str]:
        payload: dict[str, object] = {
            "model": self.name,
            "messages": _vision_messages(messages, images),
            "stream": True,
            "temperature": self._temperature,
        }
        if self._max_tokens is not None:
            payload["max_tokens"] = self._max_tokens
        if self._thinking_mode:
            payload["thinking"] = {"type": self._thinking_mode}

        async for content in self._stream_content(payload):
            yield content


def _vision_messages(
    messages: Sequence[Mapping[str, object]],
    images: Sequence[VisionImage],
) -> list[dict[str, object]]:
    prepared = [dict(message) for message in messages]
    last_user = next(
        (message for message in reversed(prepared) if message.get("role") == "user"),
        None,
    )
    if last_user is None:
        raise ProviderUnavailableError("Vision request has no user message")

    text = last_user.get("content")
    if not isinstance(text, str):
        raise ProviderUnavailableError(
            "OpenAI-compatible vision messages require text user content"
        )

    parts: list[dict[str, object]] = [{"type": "text", "text": text}]
    parts.extend(
        {
            "type": "image_url",
            "image_url": {
                "url": f"data:{image.mime_type};base64,{image.data}",
                "detail": "auto",
            },
        }
        for image in images
    )
    last_user["content"] = parts
    return prepared
