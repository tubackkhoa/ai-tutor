"""The robot's microphone. Open only between ``open`` and ``close``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from body.errors import DeviceError

SAMPLE_RATE = 16_000
# What the voice model reads at once: 32 ms.
FRAME_SAMPLES = 512


class Microphone:
    def __init__(self) -> None:
        self._stream: Any = None

    def open(self, on_frame: Callable[[np.ndarray, float], None]) -> None:
        """``on_frame`` gets float samples and when the first of them was heard.

        It runs on the sound card's thread.
        """
        self.close()
        try:
            import sounddevice

            stream = sounddevice.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=FRAME_SAMPLES,
                latency="low",
                callback=lambda data, frames, when, status: on_frame(
                    data[:, 0].copy(), when.inputBufferAdcTime
                ),
            )
            stream.start()
        except Exception as exc:  # PortAudio is missing or refuses
            raise DeviceError(
                "Robot không mở được micro. Kiểm tra micro và quyền dùng micro."
            ) from exc
        self._stream = stream

    def close(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            stream.close()
