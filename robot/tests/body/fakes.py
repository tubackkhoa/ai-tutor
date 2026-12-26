from __future__ import annotations

import numpy as np

from body.audio.echo import Heard
from body.audio.speaker import Speaker


class FakeSpeaker(Speaker):
    """No sound card: time passes only while somebody waits for the end."""

    def __init__(self) -> None:
        super().__init__()
        self.heard = 0
        self.waits = False

    def _open(self, sample_rate: int) -> None:
        self._rate = sample_rate
        self._taken = self._last_sound = 0

    async def drained(self) -> None:
        import asyncio

        while self.is_playing:
            if not self.waits:
                block = np.zeros(240, dtype=np.int16)
                self.fill(block)
                self.heard += 240
            await asyncio.sleep(0)


class FakeMicrophone:
    def __init__(self) -> None:
        self.on_frame = None
        self.opened = 0

    def open(self, on_frame) -> None:
        self.on_frame = on_frame
        self.opened += 1

    def close(self) -> None:
        self.on_frame = None

    def hear(self, seconds: float, level: float) -> None:
        for _ in range(round(seconds / 0.032)):
            if self.on_frame is not None:
                self.on_frame(np.full(512, level, dtype=np.float32), 0.0)


class LoudIsVoice:
    def __call__(self, frame: np.ndarray) -> float:
        return 0.9 if frame[0] > 0.05 else 0.05

    def reset(self) -> None:
        pass


class PerfectCanceller:
    is_ready = True

    def clean(self, frame: np.ndarray, at: float) -> Heard:
        return Heard(frame, frame, True)
