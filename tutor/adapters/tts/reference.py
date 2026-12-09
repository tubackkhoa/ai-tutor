from __future__ import annotations

import numpy as np


def prepare_reference_audio(
    audio: np.ndarray,
    sample_rate: int,
    *,
    max_seconds: float,
) -> np.ndarray:
    """Trim silence, bound duration, and normalize cloned-voice conditioning."""

    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    samples = np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0)
    if samples.size == 0 or sample_rate <= 0 or max_seconds <= 0:
        return samples

    frame_size = max(1, sample_rate // 50)
    frame_count = samples.size // frame_size
    if frame_count:
        frames = samples[: frame_count * frame_size].reshape(frame_count, frame_size)
        energy = np.sqrt(np.mean(frames**2, axis=1))
        threshold = max(0.004, float(np.max(energy)) * 0.12)
        active = np.flatnonzero(energy >= threshold)
        if active.size:
            leading_pad = int(0.25 * sample_rate)
            trailing_pad = int(0.25 * sample_rate)
            start = max(0, int(active[0]) * frame_size - leading_pad)
            end = min(
                samples.size,
                (int(active[-1]) + 1) * frame_size + trailing_pad,
            )
            samples = samples[start:end]

    samples = samples[: int(max_seconds * sample_rate)]
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak > 0:
        samples = samples * (0.9 / peak)
    return np.clip(samples, -1.0, 1.0).astype(np.float32)
