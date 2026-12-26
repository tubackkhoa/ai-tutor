"""Takes DORA's own voice out of what the microphone hears.

Two steps. ``EchoFilter`` learns how the loudspeaker sounds at the microphone and
subtracts it. Some echo is left, but a person speaking at the same time is not
harmed, so these are the words to understand. WebRTC's canceller then mutes the
rest, and people with it; it only helps to tell whether anybody speaks at all.

Both must be told what was played at the moment each piece of sound was recorded.
The sound card's own times say so.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from typing import Any, NamedTuple

import numpy as np

from body.audio.microphone import SAMPLE_RATE

logger = logging.getLogger(__name__)

KEPT_S = 2.0
# The canceller wants the sound before its echo, even if a clock is a little off.
LEAD_S = 0.045
# Beyond this the times are right and the count is wrong, such as after a gap.
JUMP_S = 0.03
# WebRTC works in steps of 10 ms.
STEP_SAMPLES = SAMPLE_RATE // 100
# Until it has heard this much of DORA's voice the filter leaves too much of it.
LEARNING_S = 3.0
REACH = 16
# The filter: this many blocks of 8 ms are 190 ms of loudspeaker and room.
BLOCK = 128
BLOCKS = 24
# How sure it stays of what it knows from one block to the next.
MEMORY = 0.998
# Sound beside the echo stands out if it is louder than this share of the echo, and
# than twice what is usually left here; a small loudspeaker leaves more.
LEFT_AT_LEAST = 0.3
LEFT_USUAL_TIMES = 2.0
LEFT_FRAMES = 120
AUDIBLE_RMS = 0.004


class PlayedSound:
    """The last seconds given to the loudspeaker, to be read by time.

    Written on the loudspeaker's thread, read where the microphone is heard. The two
    may run at different rates, and on two devices even drift apart.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.restart(SAMPLE_RATE)

    def restart(self, rate: int) -> None:
        with self._lock:
            self._rate = rate
            self._kept = np.zeros(int(rate * KEPT_S), dtype=np.float32)
            # Counts every sample written; the newest one was heard at ``_end_at``.
            self._end = 0
            self._end_at = 0.0
            self._next: float | None = None
            # Lets through what 16 kHz can hold.
            self._cutoff = min(0.5, 0.45 * SAMPLE_RATE / rate)

    def write(self, samples: np.ndarray, at: float) -> None:
        """``at``: when the first sample leaves the loudspeaker, in seconds."""
        seconds = len(samples) / self._rate
        with self._lock:
            places = np.arange(self._end, self._end + len(samples)) % len(self._kept)
            self._kept[places] = samples / 32768
            self._end += len(samples)
            expected = self._end_at + seconds
            off = at + seconds - expected
            # The card's times tremble by a millisecond or so; the count does not.
            self._end_at = expected + (off if abs(off) > JUMP_S else off * 0.05)

    def read(self, at: float, count: int) -> np.ndarray:
        """What was heard from ``at`` on, at 16 kHz, silence where nothing was."""
        with self._lock:
            wanted = self._end - (self._end_at - at) * self._rate
            off = 0.0 if self._next is None else (wanted - self._next) / self._rate
            if self._next is None or abs(off) > JUMP_S:
                self._next, off = wanted, 0.0
            # Follow a slow drift, but not the trembling of the times: half a sample of
            # wobble is enough to spoil what the canceller has learned.
            step = self._rate / SAMPLE_RATE * (1 + min(3e-4, max(-3e-4, off * 0.02)))
            places = self._next + np.arange(count) * step
            self._next += count * step
            return self._between(places)

    def seek(self) -> None:
        """The next ``read`` starts at its time, wherever the last one ended."""
        self._next = None

    def ahead_of(self, at: float) -> float:
        """How much sound is known after ``at``, in seconds."""
        with self._lock:
            return self._end_at - at

    def _between(self, places: np.ndarray) -> np.ndarray:
        whole = np.floor(places).astype(np.int64)
        near = whole[:, None] + np.arange(1 - REACH, REACH + 1)
        known = (near >= max(0, self._end - len(self._kept))) & (near < self._end)
        if not known.any():
            return np.zeros(len(places), dtype=np.float32)
        away = near - places[:, None]
        weights = (
            2
            * self._cutoff
            * np.sinc(2 * self._cutoff * away)
            * np.cos(np.pi / 2 * np.clip(away / REACH, -1, 1)) ** 2
        )
        sound = np.where(known, self._kept[near % len(self._kept)], 0)
        return np.sum(sound * weights, axis=1).astype(np.float32)


class EchoFilter:
    """A frequency-domain Kalman filter with a long tail in short blocks.

    It weighs by itself how much to learn from each block, and so does not unlearn
    the loudspeaker while a person talks over it (Enzner and Vary, 2006).
    """

    def __init__(self) -> None:
        self._last = np.zeros(BLOCK)
        self._played = np.zeros((BLOCKS, BLOCK + 1), dtype=complex)
        self._beside = np.zeros(BLOCK + 1)
        self._forget()

    def _forget(self) -> None:
        self._path = np.zeros((BLOCKS, BLOCK + 1), dtype=complex)
        # Lately with and without the filter.
        self._energy = np.zeros(2)
        ages = np.arange(BLOCKS) * BLOCK / SAMPLE_RATE
        # How wrong the path may be; the late part of an echo is weak.
        self._doubt = np.repeat(np.exp(-ages / 0.05)[:, None], BLOCK + 1, axis=1)

    def remove(self, heard: np.ndarray, played: np.ndarray) -> tuple[np.ndarray, float]:
        """One block without its echo, and the energy of that echo."""
        self._played = np.roll(self._played, 1, axis=0)
        self._played[0] = np.fft.rfft(np.concatenate((self._last, played)))
        self._last = played
        echo = np.fft.irfft((self._played * self._path).sum(axis=0))[BLOCK:]
        left = heard - echo
        power = np.abs(self._played) ** 2
        if power.sum() > 1e-3:
            self._energy = 0.97 * self._energy + (np.sum(left**2), np.sum(heard**2))
            if self._energy[0] > 2 * self._energy[1] + 1e-3:
                # Worse than doing nothing for a quarter of a second: the robot was
                # moved, or the loudspeaker changed.
                self._forget()
                return heard, 0.0
            self._learn(left, power)
        return left, float(np.sum(echo**2))

    def _learn(self, left: np.ndarray, power: np.ndarray) -> None:
        error = np.fft.rfft(np.concatenate((np.zeros(BLOCK), left)))
        self._beside = 0.8 * self._beside + 0.2 * np.abs(error) ** 2
        expected = 0.5 * (self._doubt * power).sum(axis=0) + self._beside + 1e-6
        gain = self._doubt * np.conj(self._played) / expected
        change = np.fft.irfft(gain * error, axis=1)
        change[:, BLOCK:] = 0
        self._path = MEMORY * (self._path + np.fft.rfft(change, axis=1))
        learned = np.clip(1 - 0.5 * np.real(gain * self._played), 0, 1)
        self._doubt = (
            MEMORY**2 * learned * self._doubt
            + (1 - MEMORY**2) * np.abs(self._path) ** 2
        )


class Heard(NamedTuple):
    # Without DORA, for understanding words.
    sound: np.ndarray
    # Without anything that could be DORA, for noticing a voice; up to 10 ms late.
    strict: np.ndarray
    # More is left than DORA's own voice would leave.
    stands_out: bool


class EchoCanceller:
    def __init__(self, played: PlayedSound) -> None:
        from pywebrtc_audio import EchoCanceller as WebRtcEchoCanceller

        self._played = played
        self._filter = EchoFilter()
        self._webrtc: Any = WebRtcEchoCanceller(
            sample_rate=SAMPLE_RATE, stream_delay_ms=round(LEAD_S * 1000)
        )
        self._waiting = np.zeros((2, 0), dtype=np.float32)
        self._strict = np.zeros(STEP_SAMPLES, dtype=np.float32)
        self._usually_left: deque[float] = deque(maxlen=LEFT_FRAMES)
        self._lead = LEAD_S
        self._learned_s = 0.0

    @property
    def is_ready(self) -> bool:
        return self._learned_s >= LEARNING_S

    def clean(self, frame: np.ndarray, at: float) -> Heard:
        """``at``: when the first sample of the frame was recorded, in seconds."""
        seconds = len(frame) / SAMPLE_RATE
        known = self._played.ahead_of(at + seconds)
        if 0 < known < self._lead:
            # A sound card this quick is told less in advance.
            self._lead = max(0.0, known - 0.005)
            self._played.seek()
        played = self._played.read(at + self._lead, len(frame))
        if np.any(played):
            was_ready = self.is_ready
            self._learned_s += seconds
            if self.is_ready and not was_ready and self._usually_left:
                share = float(np.median(self._usually_left))
                logger.info(
                    "DORA can be interrupted now; %.0f%% echo left", share * 100
                )
        parts, energy = [], 0.0
        for start in range(0, len(frame), BLOCK):
            block = slice(start, start + BLOCK)
            part, echo = self._filter.remove(frame[block], played[block])
            parts.append(part)
            energy += echo
        sound = np.concatenate(parts).astype(np.float32)
        return Heard(sound, self._mute(sound, played), self._is_more(sound, energy))

    def _mute(self, sound: np.ndarray, played: np.ndarray) -> np.ndarray:
        both = np.concatenate((self._waiting, np.stack((sound, played))), axis=1)
        count = both.shape[1] // STEP_SAMPLES * STEP_SAMPLES
        self._waiting = both[:, count:]
        muted = self._webrtc.process(both[0, :count].copy(), both[1, :count].copy())
        self._strict = np.concatenate((self._strict, muted))
        strict = self._strict[: len(sound)]
        self._strict = self._strict[len(sound) :]
        return strict

    def _is_more(self, sound: np.ndarray, energy: float) -> bool:
        echo = (energy / len(sound)) ** 0.5
        share = float(np.sqrt(np.mean(sound**2))) / (echo + 1e-4)
        usual = LEFT_AT_LEAST
        if len(self._usually_left) > 20:
            usual = min(
                1.0, max(usual, LEFT_USUAL_TIMES * float(np.median(self._usually_left)))
            )
        if echo > AUDIBLE_RMS:
            self._usually_left.append(min(share, 2.0))
        return share > usual
