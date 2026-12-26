"""Cuts what the microphone hears into utterances."""

from __future__ import annotations

import io
import math
import wave
from collections import deque
from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 16_000
VOICE_STARTS = 0.5
VOICE_GOES_ON = 0.35
# Background kept before the first word; the noise measurement needs it too.
PRE_ROLL_S = 0.4
# Over DORA a voice is noticed later, sometimes only at its second or third word.
PRE_ROLL_OVER_DORA_S = 0.9
MIN_START_S = 0.09
MIN_VOICED_S = 0.25
# After this much silence the words so far are worth understanding already.
PAUSE_S = 0.35
END_SILENCE_S = 0.8
MAX_UTTERANCE_S = 45.0
# While DORA speaks, some of her voice may be left. One frame like this could be a
# person; so many of the last ones are.
MAYBE_VOICE = 0.5
CLEAR_VOICE = 0.7
CLEAR_FRAMES = 4
CLEAR_OUT_OF = 6


@dataclass(frozen=True, slots=True)
class Started:
    pass


@dataclass(frozen=True, slots=True)
class Paused:
    """Maybe the end. ``wav`` is the whole utterance if nothing more is said."""

    wav: bytes


@dataclass(frozen=True, slots=True)
class Resumed:
    """The speaker went on after a pause."""


@dataclass(frozen=True, slots=True)
class Ended:
    wav: bytes
    # The last pause already held all of it.
    known: bool


@dataclass(frozen=True, slots=True)
class Dropped:
    """Too short to be words."""


UtteranceEvent = Started | Paused | Resumed | Ended | Dropped


class UtteranceCutter:
    def __init__(self) -> None:
        # RMS of the room while nobody speaks.
        self.noise_floor = 0.006
        self.reset()

    def reset(self) -> None:
        self.speaking = False
        self._before: deque[np.ndarray] = deque()
        self._chunks: list[np.ndarray] = []
        self._length_s = 0.0
        self._voiced_s = 0.0
        self._silence_s = 0.0
        self._paused = False
        self._recent: deque[float] = deque(maxlen=CLEAR_OUT_OF)

    def feed(
        self, frame: np.ndarray, voice: float, *, over_dora: bool = False
    ) -> UtteranceEvent | None:
        """``over_dora``: she is speaking too, so a voice may be her own."""
        seconds = len(frame) / SAMPLE_RATE
        if not self.speaking:
            return self._wait_for_voice(frame, voice, seconds, over_dora)
        self._chunks.append(frame)
        self._length_s += seconds
        if voice >= VOICE_GOES_ON:
            self._voiced_s += seconds
            self._silence_s = 0.0
            if self._paused:
                self._paused = False
                return Resumed()
        else:
            self._silence_s += seconds
        if self._silence_s >= END_SILENCE_S or self._length_s >= MAX_UTTERANCE_S:
            return self._end()
        if (
            not self._paused
            and self._silence_s >= PAUSE_S
            and self._voiced_s >= MIN_VOICED_S
        ):
            self._paused = True
            return Paused(self._wav())
        return None

    def _wait_for_voice(
        self, frame: np.ndarray, voice: float, seconds: float, over_dora: bool
    ) -> Started | None:
        self._before.append(frame)
        self._recent.append(voice)
        if voice >= VOICE_STARTS:
            self._voiced_s += seconds
        else:
            self._voiced_s = 0.0
        if voice < VOICE_STARTS and not over_dora:
            self.noise_floor = self.noise_floor * 0.97 + rms(frame) * 0.03
        before_s = PRE_ROLL_OVER_DORA_S if over_dora else PRE_ROLL_S
        kept = math.ceil((before_s + self._voiced_s) / seconds)
        while len(self._before) > kept:
            self._before.popleft()
        if over_dora:
            clear = sum(likely >= CLEAR_VOICE for likely in self._recent)
            if clear < CLEAR_FRAMES:
                return None
            self._voiced_s = clear * seconds
        elif self._voiced_s < MIN_START_S:
            return None
        self.speaking = True
        self._recent.clear()
        self._chunks = list(self._before)
        self._length_s = len(self._chunks) * seconds
        self._before.clear()
        return Started()

    def _end(self) -> Ended | Dropped:
        event: Ended | Dropped = (
            Ended(self._wav(), known=self._paused)
            if self._voiced_s >= MIN_VOICED_S
            else Dropped()
        )
        self.reset()
        return event

    def _wav(self) -> bytes:
        samples = np.clip(np.concatenate(self._chunks), -1, 1)
        target = io.BytesIO()
        with wave.open(target, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(SAMPLE_RATE)
            wav.writeframes((samples * 32767).astype("<i2").tobytes())
        return target.getvalue()


def rms(frame: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(frame))))
