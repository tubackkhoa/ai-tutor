from __future__ import annotations

import threading
from pathlib import Path
from typing import Any


class MLXWhisperSTT:
    """Lazy multilingual MLX Whisper speech-to-text adapter."""

    def __init__(
        self,
        model_id: str,
        *,
        language: str = "auto",
    ) -> None:
        self._model_id = model_id
        self._language = None if language == "auto" else language
        self._inference_lock = threading.Lock()

    def warmup(self) -> None:
        with self._inference_lock:
            self._get_model()

    def transcribe(self, wav_path: Path) -> str:
        import mlx_whisper

        with self._inference_lock:
            result = mlx_whisper.transcribe(
                str(wav_path),
                path_or_hf_repo=self._model_id,
                language=self._language,
                task="transcribe",
                verbose=False,
                temperature=0.0,
                condition_on_previous_text=False,
                fp16=True,
            )
        return str(result.get("text", "")).strip()

    def _get_model(self) -> Any:
        import mlx.core as mx
        from mlx_whisper.transcribe import ModelHolder

        return ModelHolder.get_model(self._model_id, mx.float16)
