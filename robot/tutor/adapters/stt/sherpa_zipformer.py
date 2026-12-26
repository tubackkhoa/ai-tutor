"""Vietnamese Zipformer (Gipformer) STT; see ``sherpa_offline`` for the adapter."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from tutor.adapters.stt.sherpa_offline import SherpaOfflineSTT


class SherpaZipformerSTT(SherpaOfflineSTT):
    """Offline Vietnamese Zipformer transducer through sherpa-onnx."""

    def __init__(
        self,
        model_dir: Path,
        *,
        num_threads: int = 2,
        recognizer_factory: Callable[[Path, int], Any] | None = None,
    ) -> None:
        super().__init__(
            model_dir,
            kind="zipformer",
            language="vi",
            num_threads=num_threads,
            recognizer_factory=recognizer_factory,
        )
