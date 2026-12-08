from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar


class Qwen3ASR:
    """Lazy multilingual Qwen3-ASR adapter for Apple Silicon."""

    _LANGUAGE_NAMES: ClassVar[dict[str, str]] = {
        "ar": "Arabic",
        "de": "German",
        "en": "English",
        "es": "Spanish",
        "fr": "French",
        "it": "Italian",
        "ja": "Japanese",
        "ko": "Korean",
        "pt": "Portuguese",
        "ru": "Russian",
        "th": "Thai",
        "vi": "Vietnamese",
        "zh": "Chinese",
    }

    def __init__(
        self,
        model_id: str,
        *,
        language: str = "auto",
        hotwords: Sequence[str] = (),
    ) -> None:
        self._model_id = model_id
        normalized = language.strip()
        self._language = (
            None
            if normalized.lower() == "auto"
            else self._LANGUAGE_NAMES.get(normalized.lower(), normalized)
        )
        self._hotwords = tuple(word.strip() for word in hotwords if word.strip())
        self._model: Any | None = None
        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()

    def warmup(self) -> None:
        with self._inference_lock:
            self._get_model()

    def transcribe(self, wav_path: Path) -> str:
        with self._inference_lock:
            result = self._get_model().generate(
                str(wav_path),
                language=self._language,
                temperature=0.0,
                verbose=False,
                hotwords=list(self._hotwords) or None,
            )
        return str(result.text).strip()

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model

        with self._load_lock:
            if self._model is None:
                from mlx_audio.stt import load

                self._model = load(self._model_id)
        return self._model
