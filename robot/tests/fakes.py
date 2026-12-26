from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path

from tutor.domain.name_call import NAME_REPLIES
from tutor.ports.vision import VisionImage


class FakeAudioProcessor:
    def __init__(self) -> None:
        self.calls: list[tuple[bytes, str]] = []

    def prepare(
        self,
        audio_bytes: bytes,
        suffix: str,
        workdir: Path,
    ) -> Path:
        self.calls.append((audio_bytes, suffix))
        path = workdir / f"input{suffix}"
        path.write_bytes(audio_bytes)
        return path


class FakeSTT:
    def __init__(self, transcript: str = "Hello tutor") -> None:
        self.transcript = transcript
        self.warmed_up = False
        self.calls = 0

    def warmup(self) -> None:
        self.warmed_up = True

    async def transcribe(self, wav_path: Path) -> str:
        self.calls += 1
        return self.transcript


class FakeLLM:
    name = "fake-llm"

    def __init__(self, deltas: Sequence[str]) -> None:
        self.deltas = deltas
        self.messages: list[Mapping[str, str]] = []
        self.warmed_up = False
        self.closed = False

    async def stream(
        self,
        messages: Sequence[Mapping[str, str]],
    ) -> AsyncIterator[str]:
        self.messages = list(messages)
        for delta in self.deltas:
            yield delta

    async def is_available(self) -> bool:
        return True

    async def close(self) -> None:
        self.closed = True


class FakeTTS:
    name = "fake-tts"

    def __init__(
        self,
        chunks: Sequence[bytes] = (b"\x00\x00", b"\x01\x00"),
    ) -> None:
        self.chunks = chunks
        self.sample_rate = 24_000
        self.texts: list[str] = []
        self.warmed_up = False

    def warmup(self) -> None:
        self.warmed_up = True

    async def stream_pcm16(self, text: str):
        # The name replies are prepared at startup, whatever a test is about.
        if text not in NAME_REPLIES:
            self.texts.append(text)
        for chunk in self.chunks:
            yield chunk


class FakeVision:
    name = "fake-vision"

    def __init__(self, response: str = "I can see a test scene.") -> None:
        self.response = response
        self.requests: list[tuple[list[Mapping[str, object]], list[VisionImage]]] = []
        self.closed = False

    async def stream(
        self,
        messages: Sequence[Mapping[str, object]],
        images: Sequence[VisionImage],
    ) -> AsyncIterator[str]:
        self.requests.append((list(messages), list(images)))
        yield self.response

    async def is_available(self) -> bool:
        return True

    async def close(self) -> None:
        self.closed = True


class FakeProviders:
    def __init__(
        self,
        *,
        transcript: str = "Hello tutor",
        deltas: Sequence[str] = (
            "Hello my friend. ",
            "How are you today?",
        ),
        memory_replies: Sequence[str] | None = None,
    ) -> None:
        self.audio = FakeAudioProcessor()
        self.stt = FakeSTT(transcript)
        self.llm = FakeLLM(deltas)
        self.tts = FakeTTS()
        self.vision = FakeVision()
        self.memory_llm = (
            FakeLLM(memory_replies) if memory_replies is not None else None
        )
        self.safety_llm: FakeLLM | None = None
        self.tools: list[object] = []
        self.closed = False

    async def warmup(self) -> None:
        self.stt.warmup()
        self.tts.warmup()

    async def close(self) -> None:
        self.closed = True
        await self.llm.close()
        await self.vision.close()


class FakeToolLLM(FakeLLM):
    """Scripted tool-calling model: each round yields text and/or ToolCalls."""

    def __init__(self, rounds: Sequence[Sequence[object]]) -> None:
        super().__init__(deltas=())
        self.rounds = list(rounds)
        self.calls: list[dict[str, object]] = []

    async def stream_with_tools(self, messages, tools, *, tool_choice="auto"):
        self.calls.append(
            {
                "messages": [dict(message) for message in messages],
                "tools": [tool.name for tool in tools],
                "tool_choice": tool_choice,
            }
        )
        script = self.rounds.pop(0) if self.rounds else ("(no more script)",)
        for item in script:
            yield item


class FakeToolClient:
    """In-memory MCP server stand-in."""

    def __init__(self, name: str = "fake", *, result: str = "", fail: bool = False):
        from tutor.ports.tools import ToolSpec

        self.name = name
        self.result = result or "Mars rover finds new rocks (example.org, Monday)."
        self.fail = fail
        self.calls: list[tuple[str, dict[str, object]]] = []
        self.closed = False
        self.specs = [
            ToolSpec(
                name="search",
                description="Search the web.",
                parameters={
                    "type": "object",
                    "properties": {
                        "q": {"type": "string"},
                        "num_results": {"type": "integer"},
                    },
                    "required": ["q"],
                },
            )
        ]

    async def list_tools(self):
        return list(self.specs)

    async def call_tool(self, name, arguments, *, timeout_seconds):
        from tutor.ports.errors import ToolUnavailableError

        self.calls.append((name, dict(arguments)))
        if self.fail:
            raise ToolUnavailableError("search backend down")
        return self.result

    async def close(self):
        self.closed = True
