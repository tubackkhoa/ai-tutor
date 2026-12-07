import asyncio
import json

import httpx

from tutor.adapters.vision.ollama import OllamaVisionProvider
from tutor.ports.vision import VisionImage


def test_vision_adapter_attaches_images_to_last_user_message() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(
            200,
            content=(
                b'{"message":{"content":"A red cup."},"done":false}\n'
                b'{"message":{"content":""},"done":true}\n'
            ),
        )

    async def collect() -> list[str]:
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = OllamaVisionProvider(
            base_url="http://ollama",
            model="vision-test",
            timeout_seconds=5,
            temperature=0.2,
            max_tokens=100,
            context_size=2048,
            keep_alive="30m",
            client=client,
        )
        try:
            return [
                delta
                async for delta in provider.stream(
                    [{"role": "user", "content": "What is this?"}],
                    [VisionImage(data="encoded-image", mime_type="image/png")],
                )
            ]
        finally:
            await client.aclose()

    assert asyncio.run(collect()) == ["A red cup."]
    assert captured["model"] == "vision-test"
    assert captured["messages"][-1]["images"] == ["encoded-image"]
