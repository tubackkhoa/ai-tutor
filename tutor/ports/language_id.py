from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True, slots=True)
class LanguageIdentification:
    """A supported language and the identifier's share of belief in it (0-1)."""

    language: str
    confidence: float


class LanguageIdentifier(Protocol):
    def warmup(self) -> None: ...

    async def identify(self, wav_path: Path) -> LanguageIdentification: ...
