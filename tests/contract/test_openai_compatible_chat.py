import asyncio
import json

import httpx

from tutor.adapters.openai_compatible.chat import OpenAICompatibleChatModel


def test_openai_compatible_chat_streams_sse_and_uses_bearer_auth() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["authorization"] = request.headers.get("Authorization")
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=(
                b'data: {"choices":[{"delta":{"reasoning_content":"private"}}]}\n\n'
                b'data: {"choices":[{"delta":{"content":"Hello "}}]}\n\n'
                b'data: {"choices":[{"delta":{"content":"there"}}]}\n\n'
                b"data: [DONE]\n\n"
            ),
        )

    async def collect() -> list[str]:
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = OpenAICompatibleChatModel(
            base_url="https://api.deepseek.com",
            model="deepseek-flash",
            api_key="test-secret",
            timeout_seconds=5,
            temperature=0.5,
            max_tokens=100,
            thinking_mode="disabled",
            client=client,
        )
        try:
            return [
                content
                async for content in provider.stream(
                    [
                        {"role": "system", "content": "Be helpful."},
                        {"role": "user", "content": "Hello"},
                    ]
                )
            ]
        finally:
            await client.aclose()

    assert asyncio.run(collect()) == ["Hello ", "there"]
    assert captured["url"] == "https://api.deepseek.com/chat/completions"
    assert captured["authorization"] == "Bearer test-secret"
    assert captured["payload"]["model"] == "deepseek-flash"
    assert captured["payload"]["stream"] is True
    assert captured["payload"]["thinking"] == {"type": "disabled"}


def test_reply_cut_off_by_max_tokens_is_logged(caplog) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=(
                b'data: {"choices":[{"delta":{"content":"Once upon a"}}]}\n\n'
                b'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\n'
                b"data: [DONE]\n\n"
            ),
        )

    async def collect() -> list[str]:
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = OpenAICompatibleChatModel(
            base_url="https://api.deepseek.com",
            model="deepseek-flash",
            api_key="test-secret",
            timeout_seconds=5,
            temperature=0.5,
            max_tokens=3,
            client=client,
        )
        try:
            return [
                content
                async for content in provider.stream(
                    [{"role": "user", "content": "Hi"}]
                )
            ]
        finally:
            await client.aclose()

    with caplog.at_level("WARNING"):
        assert asyncio.run(collect()) == ["Once upon a"]

    assert "LLM_MAX_TOKENS" in caplog.text
    assert "test-secret" not in caplog.text


def test_no_token_cap_omits_max_tokens() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\ndata: [DONE]\n\n',
        )

    async def collect() -> list[str]:
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = OpenAICompatibleChatModel(
            base_url="https://api.deepseek.com",
            model="deepseek-flash",
            api_key="",
            timeout_seconds=5,
            temperature=0.5,
            client=client,
        )
        try:
            return [
                c async for c in provider.stream([{"role": "user", "content": "Hi"}])
            ]
        finally:
            await client.aclose()

    assert asyncio.run(collect()) == ["Hi"]
    assert "max_tokens" not in captured["payload"]


def test_stream_with_tools_joins_streamed_tool_call_fragments() -> None:
    from tutor.ports.tools import ToolCall, ToolSpec

    captured: dict = {}
    events = [
        {"choices": [{"delta": {"content": "Let me look"}}]},
        {"choices": [{"delta": {"content": " that up!"}}]},
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_7",
                                "type": "function",
                                "function": {"name": "web_search", "arguments": ""},
                            }
                        ]
                    }
                }
            ]
        },
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "function": {"arguments": '{"query"'}}
                        ]
                    }
                }
            ]
        },
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "function": {"arguments": ': "Mars"}'}}
                        ]
                    }
                }
            ]
        },
        {"choices": [{"delta": {"content": ""}, "finish_reason": "tool_calls"}]},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        body = b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=body + b"data: [DONE]\n\n",
        )

    async def collect() -> list[object]:
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = OpenAICompatibleChatModel(
            base_url="https://api.deepseek.com",
            model="deepseek-flash",
            api_key="k",
            timeout_seconds=5,
            temperature=0.5,
            client=client,
        )
        try:
            return [
                item
                async for item in provider.stream_with_tools(
                    [{"role": "user", "content": "Mars news?"}],
                    [ToolSpec("web_search", "Search.", {"type": "object"})],
                )
            ]
        finally:
            await client.aclose()

    assert asyncio.run(collect()) == [
        "Let me look",
        " that up!",
        ToolCall(id="call_7", name="web_search", arguments='{"query": "Mars"}'),
    ]
    assert captured["payload"]["tool_choice"] == "auto"
    assert captured["payload"]["tools"][0]["function"]["name"] == "web_search"
