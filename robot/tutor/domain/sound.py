"""How noisy a spoken turn was, measured from the turn's own audio.

The browser sends a little background before and after the words, so the
quietest frames show the noise and the loudest show the voice on top of it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_FRAME_SECONDS = 0.03
_MIN_FRAMES = 24
_EDGE_FRAMES = 9


@dataclass(frozen=True, slots=True)
class SoundLevels:
    # Background level divided by the voice level: 0 = silent room, 1 = as loud.
    noise_ratio: float
    # Time during which someone was clearly louder than the background.
    voiced_seconds: float


def measure_sound(samples: np.ndarray, sample_rate: int) -> SoundLevels | None:
    """Levels of mono float samples, or None when the clip is too short."""
    size = int(sample_rate * _FRAME_SECONDS)
    count = len(samples) // size
    if count < _MIN_FRAMES:
        return None
    frames = np.asarray(samples[: count * size], dtype=np.float32).reshape(count, size)
    levels = np.sqrt(np.square(frames).mean(axis=1))
    quiet, loud = (float(value) for value in np.percentile(levels, [10, 85]))
    if loud < 1e-4:
        return None
    # The edges hold background only. If a word was cut off there, the quietest
    # frames bound the estimate (a crowd's quiet moments sit near 0.6 of it).
    power = np.square(levels)
    edges = min(power[:_EDGE_FRAMES].mean(), power[-_EDGE_FRAMES:].mean())
    noise = float(np.clip(np.sqrt(edges), quiet, quiet * 1.8))
    spoken = power[_EDGE_FRAMES:-_EDGE_FRAMES].mean()
    voice = float(np.sqrt(max(spoken - noise**2, 0.0)))
    ratio = noise / voice if voice > noise / 4 else 4.0
    voiced = np.count_nonzero(levels > max(noise * 1.5, loud * 0.25))
    return SoundLevels(noise_ratio=ratio, voiced_seconds=float(voiced) * _FRAME_SECONDS)
