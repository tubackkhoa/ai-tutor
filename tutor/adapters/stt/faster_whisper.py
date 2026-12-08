from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any


class FasterWhisperSTT:
    """Cross-platform CTranslate2 Whisper speech-to-text adapter."""

    def __init__(
        self,
        model_id: str,
        *,
        device: str = "cpu",
        compute_type: str = "int8",
        language: str = "auto",
        hotwords: Sequence[str] = (),
    ) -> None:
        self._model_id = model_id
        self._device = device
        self._compute_type = compute_type
        self._language = None if language == "auto" else language
        self._initial_prompt = ", ".join(hotwords) or None
        self._model: Any | None = None
        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()

    def warmup(self) -> None:
        with self._inference_lock:
            self._get_model()

    def transcribe(self, wav_path: Path) -> str:
        with self._inference_lock:
            segments, _ = self._get_model().transcribe(
                str(wav_path),
                language=self._language,
                task="transcribe",
                beam_size=5,
                temperature=0.0,
                condition_on_previous_text=False,
                initial_prompt=self._initial_prompt,
                vad_filter=False,
            )
            text = " ".join(segment.text.strip() for segment in segments)
        return text.strip()

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model

        with self._load_lock:
            if self._model is None:
                from faster_whisper import WhisperModel

                self._model = WhisperModel(
                    self._model_id,
                    device=self._device,
                    compute_type=self._compute_type,
                )
        return self._model
