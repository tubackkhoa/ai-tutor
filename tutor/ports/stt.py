from pathlib import Path
from typing import Protocol


class SpeechToText(Protocol):
    def warmup(self) -> None: ...

    def transcribe(self, wav_path: Path) -> str: ...
