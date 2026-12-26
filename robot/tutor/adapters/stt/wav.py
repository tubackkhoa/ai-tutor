from __future__ import annotations

import wave
from pathlib import Path

import numpy as np


def read_16khz_mono(path: Path) -> np.ndarray:
    """Read the normalized browser audio contract as float32 PCM."""

    with wave.open(str(path), "rb") as wav_file:
        if (
            wav_file.getnchannels() != 1
            or wav_file.getsampwidth() != 2
            or wav_file.getframerate() != 16_000
        ):
            raise ValueError("STT requires a 16 kHz mono PCM16 WAV.")
        samples = np.frombuffer(
            wav_file.readframes(wav_file.getnframes()),
            dtype="<i2",
        )
    return samples.astype(np.float32) / 32768.0


def read_16khz_pcm16(path: Path) -> bytes:
    """Read the browser audio contract as raw little-endian PCM16 bytes."""

    with wave.open(str(path), "rb") as wav_file:
        if (
            wav_file.getnchannels() != 1
            or wav_file.getsampwidth() != 2
            or wav_file.getframerate() != 16_000
        ):
            raise ValueError("STT requires a 16 kHz mono PCM16 WAV.")
        audio = wav_file.readframes(wav_file.getnframes())
    if len(audio) % 2:
        raise ValueError("STT PCM16 audio must contain complete samples.")
    return audio
