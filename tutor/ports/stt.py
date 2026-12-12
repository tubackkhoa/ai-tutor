from pathlib import Path
from typing import Protocol, runtime_checkable


class SpeechToText(Protocol):
    def warmup(self) -> None: ...

    async def transcribe(self, wav_path: Path) -> str: ...


@runtime_checkable
class LanguageHintedSpeechToText(Protocol):
    """An STT that can skip language identification when the language is known."""

    async def transcribe_as(self, wav_path: Path, language: str) -> str: ...
