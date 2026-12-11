from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True, slots=True)
class LanguageIdentification:
    language: str
    confidence: float


class LanguageIdentifier(Protocol):
    def warmup(self) -> None: ...

    async def identify(self, wav_path: Path) -> LanguageIdentification: ...
