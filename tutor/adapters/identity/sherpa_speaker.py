from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np

from tutor.adapters.stt.wav import read_16khz_pcm16
from tutor.ports.errors import ProviderUnavailableError
from tutor.ports.identity import Embedding

SAMPLE_RATE = 16_000


class SherpaVoiceEmbedder:
    """CAM++ speaker embeddings (28 MB, ~65 ms per clip on a Mac core)."""

    def __init__(self, model_path: Path, *, threads: int = 1) -> None:
        self._model_path = model_path
        self._threads = threads
        self._extractor: Any | None = None
        self._lock = threading.Lock()

    def embed(self, wav_path: Path) -> Embedding:
        samples = np.frombuffer(read_16khz_pcm16(wav_path), dtype="<i2")
        with self._lock:
            extractor = self._load()
            stream = extractor.create_stream()
            stream.accept_waveform(SAMPLE_RATE, samples.astype(np.float32) / 32768.0)
            stream.input_finished()
            return tuple(float(value) for value in extractor.compute(stream))

    def _load(self) -> Any:
        if self._extractor is None:
            if not self._model_path.exists():
                raise ProviderUnavailableError(
                    f"Missing speaker model {self._model_path}"
                )
            import sherpa_onnx

            self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
                sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                    model=str(self._model_path), num_threads=self._threads
                )
            )
        return self._extractor
