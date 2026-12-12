from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Mapping
from typing import Any

import httpx

from tutor.ports.errors import ProviderUnavailableError

logger = logging.getLogger(__name__)


class OpenAICompatibleBase:
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str,
        timeout_seconds: float,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key = api_key
        self._timeout_seconds = timeout_seconds
        self._client = client
        self._owns_client = client is None

    @property
    def name(self) -> str:
        return self._model

    async def is_available(self) -> bool:
        client = self._get_client()
        try:
            response = await client.get(
                _models_url(self._base_url),
                headers=self._headers(),
            )
            if response.status_code == 200:
                return True
            if response.status_code == 404:
                response = await client.get(
                    self._base_url,
                    headers=self._headers(),
                )
                return response.status_code < 400
            return False
        except httpx.HTTPError:
            return False

    async def close(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
        self._client = None

    async def _stream_content(
        self,
        payload: Mapping[str, object],
    ) -> AsyncIterator[str]:
        try:
            async with self._get_client().stream(
                "POST",
                _chat_completions_url(self._base_url),
                headers=self._headers(),
                json=payload,
            ) as response:
                response.raise_for_status()
                async for content in _iter_sse_content(response):
                    yield content
        except httpx.HTTPError as exc:
            raise ProviderUnavailableError(str(exc)) from exc

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._timeout_seconds)
            self._owns_client = True
        return self._client


async def _iter_sse_content(
    response: httpx.Response,
) -> AsyncIterator[str]:
    try:
        async for raw_line in response.aiter_lines():
            line = raw_line.strip()
            if not line or line.startswith(":"):
                continue
            if line.startswith(("event:", "id:", "retry:")):
                continue

            data = line[5:].strip() if line.startswith("data:") else line
            if data == "[DONE]":
                break

            payload: Any = json.loads(data)
            if isinstance(payload, dict) and payload.get("error"):
                raise ProviderUnavailableError(
                    f"Provider stream error: {payload['error']}"
                )

            choices = payload.get("choices", []) if isinstance(payload, dict) else []
            if not choices:
                continue
            choice = choices[0]
            if not isinstance(choice, dict):
                continue
            if choice.get("finish_reason") == "length":
                # The reply hit max_tokens and ends mid-sentence.
                logger.warning(
                    "Model reply was cut off by max_tokens; raise or unset LLM_MAX_TOKENS."
                )
            delta = choice.get("delta", {})
            content = delta.get("content") if isinstance(delta, dict) else None
            if content is None:
                message = choice.get("message", {})
                content = message.get("content") if isinstance(message, dict) else None
            if isinstance(content, str) and content:
                yield content
            elif isinstance(content, list):
                for part in content:
                    if (
                        isinstance(part, dict)
                        and part.get("type") == "text"
                        and isinstance(part.get("text"), str)
                    ):
                        yield part["text"]
    except json.JSONDecodeError as exc:
        raise ProviderUnavailableError(
            f"Provider returned an invalid stream event: {exc}"
        ) from exc


def _chat_completions_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/chat/completions"


def _models_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    base = base.removesuffix("/chat/completions")
    return f"{base}/models"
