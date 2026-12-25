from collections.abc import AsyncIterator
from enum import Enum
from typing import Protocol


class VoiceStyle(str, Enum):
    """How a sentence is said. There is no tired, bored, pained or sad voice."""

    NORMAL = "normal"
    HAPPY = "happy"
    EXCITED = "excited"
    CURIOUS = "curious"
    GENTLE = "gentle"
    SERIOUS = "serious"


class StreamingTextToSpeech(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def sample_rate(self) -> int: ...

    def warmup(self) -> None: ...

    def stream_pcm16(self, text: str) -> AsyncIterator[bytes]: ...


class StyledTextToSpeech(StreamingTextToSpeech, Protocol):
    """An engine whose voice can follow a style; the others stay as they are."""

    @property
    def speaks_styles(self) -> bool: ...

    def stream_pcm16(
        self, text: str, *, style: VoiceStyle = VoiceStyle.NORMAL
    ) -> AsyncIterator[bytes]: ...


def speak(
    tts: StreamingTextToSpeech | StyledTextToSpeech, text: str, style: VoiceStyle
) -> AsyncIterator[bytes]:
    """Speak in ``style`` if the engine can, else in its only voice."""
    if style is VoiceStyle.NORMAL or not getattr(tts, "speaks_styles", False):
        return tts.stream_pcm16(text)
    return tts.stream_pcm16(text, style=style)  # type: ignore[call-arg]
