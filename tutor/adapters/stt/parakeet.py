from __future__ import annotations

import threading
from pathlib import Path
from typing import Any


class ParakeetSTT:
    """Lazy Parakeet MLX speech-to-text adapter."""

    def __init__(self, model_id: str) -> None:
        self._model_id = model_id
        self._model: Any | None = None
        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()

    def warmup(self) -> None:
        self._get_model()

    def transcribe(self, wav_path: Path) -> str:
        with self._inference_lock:
            result = self._get_model().generate(str(wav_path))
        return result.text.strip()

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model

        with self._load_lock:
            if self._model is None:
                from mlx_audio.stt.utils import load

                self._model = load(self._model_id)
        return self._model
