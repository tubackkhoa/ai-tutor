from pathlib import Path
from typing import Protocol


class AudioProcessor(Protocol):
    def prepare(
        self,
        audio_bytes: bytes,
        suffix: str,
        workdir: Path,
    ) -> Path: ...
