from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

import httpx

from tutor.ports.errors import ProviderUnavailableError
from tutor.ports.vision import VisionImage


class OllamaVisionProvider:
    """Ollama multimodal chat adapter using image-aware chat messages."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        timeout_seconds: float,
        temperature: float,
        max_tokens: int,
        context_size: int,
        keep_alive: str,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout_seconds = timeout_seconds
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._context_size = context_size
        self._keep_alive = keep_alive
        self._client = client
        self._owns_client = client is None

    @property
    def name(self) -> str:
        return self._model

    async def stream(
        self,
        messages: Sequence[Mapping[str, object]],
        images: Sequence[VisionImage],
    ) -> AsyncIterator[str]:
        try:
            async with self._get_client().stream(
                "POST",
                f"{self._base_url}/api/chat",
                json=self._payload(messages, images),
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    content = data.get("message", {}).get("content", "")
                    if content:
                        yield content
                    if data.get("done"):
                        break
        except httpx.HTTPError as exc:
            raise ProviderUnavailableError(str(exc)) from exc
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ProviderUnavailableError(
                f"Vision model returned an invalid response: {exc}"
            ) from exc

    async def is_available(self) -> bool:
        try:
            response = await self._get_client().get(f"{self._base_url}/api/tags")
            if response.status_code != 200:
                return False
            names = {
                model.get("name")
                for model in response.json().get("models", [])
                if isinstance(model, dict)
            }
            return any(
                name == self._model
                or (
                    isinstance(name, str)
                    and name.startswith((f"{self._model}:", f"{self._model}-"))
                )
                for name in names
            )
        except (httpx.HTTPError, ValueError, TypeError):
            return False

    async def close(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
        self._client = None

    def _payload(
        self,
        messages: Sequence[Mapping[str, object]],
        images: Sequence[VisionImage],
    ) -> dict[str, Any]:
        prepared = [dict(message) for message in messages]
        last_user = next(
            (
                message
                for message in reversed(prepared)
                if message.get("role") == "user"
            ),
            None,
        )
        if last_user is None:
            raise ProviderUnavailableError("Vision request has no user message")
        last_user["images"] = [image.data for image in images]

        return {
            "model": self._model,
            "messages": prepared,
            "stream": True,
            "keep_alive": self._keep_alive,
            "options": {
                "temperature": self._temperature,
                "num_predict": self._max_tokens,
                "num_ctx": self._context_size,
            },
        }

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._timeout_seconds)
            self._owns_client = True
        return self._client
