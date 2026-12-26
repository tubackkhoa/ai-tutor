"""DORA's voice through the loudspeaker, with a clock the face can follow."""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import numpy as np

from body.audio.echo import PlayedSound
from body.errors import DeviceError

# RMS of clear speech; louder counts as a fully open mouth.
FULL_LEVEL_RMS = 0.18
BLOCK_SECONDS = 0.01
# How loud DORA goes on while somebody may be starting to speak.
SOFT = 0.2


class Speaker:
    """Plays the 16-bit mono sound of one reply at a time.

    The clock counts what the sound card has taken, silence included, so it runs
    on between replies; it stands still while a reply is held. ``fill`` is called on
    the sound card's thread.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stream: Any = None
        self._rate = 0
        self._waiting = np.zeros(0, dtype=np.int16)
        self._taken = 0
        # Where the last sound ended, counted like ``_taken``.
        self._last_sound = 0
        self._latency = 0.0
        self._level = 0.0
        self._volume = 1.0
        self._total = 0
        self._gain = 1.0
        self._held = False
        self.soft = False
        self.finished = True
        self.played = PlayedSound()

    @property
    def volume(self) -> float:
        return self._volume

    @volume.setter
    def volume(self, value: float) -> None:
        self._volume = min(1.0, max(0.0, value))

    def start(self, sample_rate: int) -> None:
        """A new reply; whatever still played of the last one is dropped."""
        self.stop()
        if self._stream is None or sample_rate != self._rate:
            self.close()
            self._open(sample_rate)
        with self._lock:
            self._total = 0
            self.finished = False

    def push(self, pcm16: bytes) -> None:
        samples = np.frombuffer(pcm16, dtype="<i2")
        with self._lock:
            self._waiting = np.concatenate((self._waiting, samples))
            self._total += len(samples)

    def finish(self) -> None:
        """No more sound will be pushed for this reply."""
        self.finished = True

    def stop(self) -> None:
        with self._lock:
            self._waiting = self._waiting[:0]
            self._level = 0.0
            self._held = False
        self.soft = False

    def hold(self) -> None:
        """Fall silent in the middle of a word, to go on from there or be stopped."""
        self._held = True

    def go_on(self) -> None:
        self._held = self.soft = False

    def close(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            stream.close()

    def clock(self) -> float | None:
        return self._taken / self._rate - self._latency if self._rate else None

    @property
    def next_start(self) -> float:
        with self._lock:
            return (self._taken + len(self._waiting)) / (self._rate or 1)

    @property
    def total_seconds(self) -> float:
        return self._total / (self._rate or 1)

    @property
    def heard_seconds(self) -> float:
        """How much of this reply has left the loudspeaker."""
        with self._lock:
            waiting = len(self._waiting) / (self._rate or 1)
            since = (self._taken - self._last_sound) / (self._rate or 1)
        late = max(0.0, self._latency - (0.0 if waiting else since))
        return max(0.0, self.total_seconds - waiting - late)

    @property
    def is_playing(self) -> bool:
        clock = self.clock()
        return clock is not None and self._total > 0 and clock < self._sound_until

    @property
    def _sound_until(self) -> float:
        with self._lock:
            if len(self._waiting):
                return (self._taken + len(self._waiting)) / self._rate
        return self._last_sound / self._rate

    def level(self) -> float:
        """Loudness 0 to 1 of what is heard now, for the mouth."""
        return min(1.0, self._level / FULL_LEVEL_RMS)

    async def drained(self) -> None:
        while self.is_playing:
            await asyncio.sleep(0.02)

    def fill(self, output: np.ndarray, at: float | None = None) -> None:
        """Next samples for the sound card, quiet where there are none.

        ``at`` is when the first of them will be heard, on the sound card's clock.
        """
        self._fill(output)
        if at is not None:
            self.played.write(output, at)

    def _fill(self, output: np.ndarray) -> None:
        with self._lock:
            if self._held and self._gain == 0.0:
                output[:] = 0
                self._level = 0.0
                return
            count = min(len(output), len(self._waiting))
            output[:count] = self._waiting[:count]
            output[count:] = 0
            self._waiting = self._waiting[count:]
            self._taken += len(output)
            if count:
                self._last_sound = self._taken
        # The mouth follows the voice, not the volume.
        loud = output[:count].astype(np.float32) / 32768
        self._level = float(np.sqrt(np.mean(loud * loud))) if count else 0.0
        wanted = 0.0 if self._held else self._volume * (SOFT if self.soft else 1.0)
        if self._gain != 1.0 or wanted != 1.0:
            # Within this block, so that no change is heard as a click.
            gains = np.linspace(self._gain, wanted, len(output), dtype=np.float32)
            output[:] = (output * gains).astype(np.int16)
            self._gain = wanted

    def _open(self, sample_rate: int) -> None:
        self._rate = sample_rate
        self._taken = self._last_sound = 0
        self.played.restart(sample_rate)
        try:
            import sounddevice

            stream = sounddevice.OutputStream(
                samplerate=sample_rate,
                channels=1,
                dtype="int16",
                blocksize=int(sample_rate * BLOCK_SECONDS),
                latency="low",
                callback=lambda data, frames, when, status: self.fill(
                    data[:, 0], when.outputBufferDacTime
                ),
            )
            stream.start()
        except Exception as exc:  # PortAudio is missing or refuses
            raise DeviceError("Robot không mở được loa.") from exc
        self._latency = float(stream.latency)
        self._stream = stream
