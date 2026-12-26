"""Silero: how likely 32 ms of sound hold a voice."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

MODEL = Path(__file__).resolve().parents[2] / "assets" / "vad" / "silero_vad.onnx"
CONTEXT = 64


class VoiceModel:
    def __init__(self, path: Path = MODEL) -> None:
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self._session: Any = onnxruntime.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"]
        )
        self._rate = np.array(16_000, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(CONTEXT, dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        samples = np.concatenate((self._context, frame)).astype(np.float32)
        self._context = samples[-CONTEXT:]
        output, self._state = self._session.run(
            None, {"input": samples[None], "state": self._state, "sr": self._rate}
        )
        return float(output[0][0])
