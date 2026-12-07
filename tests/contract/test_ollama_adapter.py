import asyncio

import httpx

from tutor.adapters.llm.ollama import OllamaChatModel


def test_ollama_adapter_streams_ndjson_content() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        return httpx.Response(
            200,
            content=(
                b'{"message":{"content":"Hello "},"done":false}\n'
                b'{"message":{"content":"there"},"done":true}\n'
            ),
        )

    async def collect() -> list[str]:
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        adapter = OllamaChatModel(
            base_url="http://ollama",
            model="test-model",
            timeout_seconds=5,
            temperature=0.55,
            max_tokens=120,
            context_size=2048,
            keep_alive="30m",
            client=client,
        )
        try:
            return [
                delta
                async for delta in adapter.stream(
                    [{"role": "user", "content": "Hello"}]
                )
            ]
        finally:
            await client.aclose()

    assert asyncio.run(collect()) == ["Hello ", "there"]
