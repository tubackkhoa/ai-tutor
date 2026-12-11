from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from tutor.adapters.stt.wav import read_16khz_pcm16
from tutor.ports.errors import ProviderUnavailableError
from tutor.ports.language_id import LanguageIdentification


class WhisperLanguageIdentifier:
    """Fast local language identification using a dedicated Whisper Tiny model."""

    def __init__(
        self,
        model_path: Path,
        *,
        device: str = "cpu",
        compute_type: str = "int8",
        model_factory: Callable[[Path, str, str], Any] | None = None,
    ) -> None:
        self._model_path = model_path
        self._device = device
        self._compute_type = compute_type
        self._model_factory = model_factory
        self._model: Any | None = None
        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()

    def warmup(self) -> None:
        self._get_model()

    async def identify(self, wav_path: Path) -> LanguageIdentification:
        audio = await asyncio.to_thread(read_16khz_pcm16, wav_path)
        waveform = np.frombuffer(audio, dtype="<i2").astype(np.float32) / 32768.0
        model = self._model or await asyncio.to_thread(self._get_model)

        def detect():
            with self._inference_lock:
                return model.detect_language(waveform, vad_filter=False)

        language, probability, _ = await asyncio.to_thread(detect)
        return LanguageIdentification(
            language=str(language).strip().lower(),
            confidence=float(probability),
        )

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model

        with self._load_lock:
            if self._model is None:
                if not self._model_path.exists():
                    raise ProviderUnavailableError(
                        "Missing language identification model: " f"{self._model_path}"
                    )
                if self._model_factory is not None:
                    self._model = self._model_factory(
                        self._model_path,
                        self._device,
                        self._compute_type,
                    )
                else:
                    from faster_whisper import WhisperModel

                    self._model = WhisperModel(
                        str(self._model_path),
                        device=self._device,
                        compute_type=self._compute_type,
                    )
        return self._model
