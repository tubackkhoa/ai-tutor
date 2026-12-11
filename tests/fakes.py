from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path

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

    def warmup(self) -> None:
        self.warmed_up = True

    async def transcribe(self, wav_path: Path) -> str:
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
        self.closed = False

    async def warmup(self) -> None:
        self.stt.warmup()
        self.tts.warmup()

    async def close(self) -> None:
        self.closed = True
        await self.llm.close()
        await self.vision.close()
