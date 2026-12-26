from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np

from tutor.adapters.stt.wav import read_16khz_pcm16
from tutor.ports.errors import ProviderUnavailableError
from tutor.ports.identity import Embedding

SAMPLE_RATE = 16_000
# More speech barely helps, and every second costs ~0.17 s on a small server.
MAX_SECONDS = 3.0
_STEP = SAMPLE_RATE // 20


class OnnxVoiceEmbedder:
    """ReDimNet2-B3 voice embeddings (19 MB); see ``assets/speaker/README.md``."""

    model_id = "redimnet2-b3-vi-1"

    def __init__(self, model_path: Path, *, threads: int = 1) -> None:
        self._model_path = model_path
        self._threads = threads
        self._session: Any | None = None
        self._lock = threading.Lock()

    def embed(self, wav_path: Path) -> Embedding:
        samples = np.frombuffer(read_16khz_pcm16(wav_path), dtype="<i2")
        speech = loudest_part(samples.astype(np.float32) / 32768.0)
        with self._lock:
            if self._session is None:
                self._session = self._load()
            vector = self._session.run(None, {"audio": speech[None]})[0][0]
        return tuple(float(value) for value in vector)

    def _load(self) -> Any:
        if not self._model_path.exists():
            raise ProviderUnavailableError(f"Missing speaker model {self._model_path}")
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = self._threads
        options.inter_op_num_threads = 1
        return onnxruntime.InferenceSession(
            str(self._model_path), options, providers=["CPUExecutionProvider"]
        )


def loudest_part(samples: np.ndarray, seconds: float = MAX_SECONDS) -> np.ndarray:
    """The ``seconds`` with the most sound, so silence is not what gets judged."""
    size = int(seconds * SAMPLE_RATE)
    if len(samples) <= size:
        return samples
    total = np.concatenate(([0.0], np.cumsum(np.square(samples, dtype=np.float64))))
    starts = np.arange(0, len(samples) - size + 1, _STEP)
    start = int(starts[np.argmax(total[starts + size] - total[starts])])
    return samples[start : start + size]
