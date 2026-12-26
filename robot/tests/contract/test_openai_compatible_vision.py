import asyncio
import json

import httpx

from tutor.adapters.openai_compatible.vision import (
    OpenAICompatibleVisionProvider,
)
from tutor.ports.vision import VisionImage


def test_openai_compatible_vision_uses_data_url_content_parts() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=(
                b'data: {"choices":[{"delta":{"content":"A blue cup."}}]}\n\n'
                b"data: [DONE]\n\n"
            ),
        )

    async def collect() -> list[str]:
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = OpenAICompatibleVisionProvider(
            base_url="https://vision.example/v1",
            model="vision-model",
            api_key="",
            timeout_seconds=5,
            temperature=0.2,
            max_tokens=100,
            thinking_mode="disabled",
            client=client,
        )
        try:
            return [
                content
                async for content in provider.stream(
                    [{"role": "user", "content": "What is this?"}],
                    [VisionImage(data="encoded", mime_type="image/png")],
                )
            ]
        finally:
            await client.aclose()

    assert asyncio.run(collect()) == ["A blue cup."]
    content = captured["messages"][-1]["content"]
    assert content[0] == {"type": "text", "text": "What is this?"}
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"] == "data:image/png;base64,encoded"
    assert captured["thinking"] == {"type": "disabled"}
