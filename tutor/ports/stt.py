from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True, slots=True)
class ScoredTranscript:
    """A transcript with the decoder's own confidence in it."""

    text: str
    language: str | None = None
    # Mean token log-probability (<= 0); None when the engine cannot say.
    confidence: float | None = None
    language_confidence: float | None = None


class SpeechToText(Protocol):
    def warmup(self) -> None: ...

    async def transcribe(self, wav_path: Path) -> str: ...


class ScoredSpeechToText(SpeechToText, Protocol):
    async def transcribe_scored(self, wav_path: Path) -> ScoredTranscript: ...
