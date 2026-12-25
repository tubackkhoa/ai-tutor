"""Make the placeholder sounds of the test page: static/audio/sim/.

Everything is computed here, so there is no license to respect. Replace a file
with a real recording (CC0 or free for commercial use) and update its manifest
entry when one is found.

    python scripts/make_sim_sounds.py
"""

from __future__ import annotations

import json
from pathlib import Path

import av
import numpy as np

RATE = 16_000
OUTPUT = Path(__file__).parents[1] / "static" / "audio" / "sim"
# One seamless period of a lasting sound, and what surrounds it in the file.
LOOP_SECONDS = 20
LOOP_MARGIN_SECONDS = 0.5
ACTIVE_RMS = 0.1


def _sweep(start: float, middle: float, end: float, seconds: float) -> np.ndarray:
    """Phase of a tone gliding through three pitches."""
    t = np.linspace(0, 1, int(RATE * seconds), endpoint=False)
    pitch = np.interp(t, [0, 0.35, 1], [start, middle, end])
    return 2 * np.pi * np.cumsum(pitch) / RATE


def _envelope(length: int, attack: float, release: float) -> np.ndarray:
    t = np.arange(length) / RATE
    left = length / RATE - t
    return np.clip(t / attack, 0, 1) * np.clip(left / release, 0, 1)


def _harmonics(phase: np.ndarray, weights: list[float]) -> np.ndarray:
    return sum(w * np.sin((n + 1) * phase) for n, w in enumerate(weights))


def _join(parts: list[np.ndarray], gap: float) -> np.ndarray:
    silence = np.zeros(int(RATE * gap))
    joined = [silence[: RATE // 50]]
    for part in parts:
        joined += [part, silence]
    return np.concatenate(joined)


def dog(rng: np.random.Generator, pitch: float, barks: int) -> np.ndarray:
    parts = []
    for _ in range(barks):
        p = pitch * rng.uniform(0.95, 1.05)
        phase = _sweep(p, p * 1.7, p * 0.8, 0.19)
        tone = _harmonics(phase, [0.6, 1, 0.8, 0.5, 0.3, 0.2])
        rough = rng.normal(0, 0.5, len(phase))
        parts.append((tone + rough) * _envelope(len(phase), 0.012, 0.11))
    return _join(parts, 0.22)


def cat(rng: np.random.Generator, pitch: float, seconds: float) -> np.ndarray:
    phase = _sweep(pitch, pitch * 1.5, pitch * 0.85, seconds)
    vibrato = 0.35 * np.sin(2 * np.pi * 6 * np.arange(len(phase)) / RATE)
    tone = _harmonics(phase + vibrato, [1, 0.7, 0.5, 0.25, 0.1])
    return _join([tone * _envelope(len(phase), 0.12, 0.3)], 0.1)


def bird(rng: np.random.Generator, pitch: float, chirps: int) -> np.ndarray:
    parts = []
    for index in range(chirps):
        p = pitch * rng.uniform(0.92, 1.08)
        rises = index % 2 == 0
        phase = _sweep(p, p * (1.35 if rises else 0.8), p, rng.uniform(0.08, 0.16))
        parts.append(np.sin(phase) * _envelope(len(phase), 0.01, 0.04))
    return _join(parts, 0.07)


def _periodic_noise(rng: np.random.Generator, shape) -> np.ndarray:
    """Noise that repeats without a seam; shape gives its level per frequency."""
    count = RATE * LOOP_SECONDS
    frequencies = np.fft.rfftfreq(count, 1 / RATE)
    spectrum = shape(np.maximum(frequencies, 20.0))
    spectrum = spectrum * np.exp(2j * np.pi * rng.random(len(frequencies)))
    spectrum[0] = 0
    noise = np.fft.irfft(spectrum, count)
    return noise / np.sqrt(np.mean(noise**2))


def fan(rng: np.random.Generator, hum: float) -> np.ndarray:
    # Pink noise as a small microphone hears it: little below 150 Hz.
    t = np.arange(RATE * LOOP_SECONDS) / RATE
    air = _periodic_noise(rng, lambda f: f**-0.5 / (1 + (150 / f) ** 4))
    return air + 0.1 * np.sin(2 * np.pi * hum * t)


def tv(rng: np.random.Generator, tempo: float) -> np.ndarray:
    """Babble with the rhythm of speech, over a faint tune. No words in it."""
    t = np.arange(RATE * LOOP_SECONDS) / RATE
    babble = np.zeros(len(t))
    for formant in (500, 1400, 2500):
        band = _periodic_noise(
            rng, lambda f, c=formant: np.exp(-(((f - c) / (0.25 * c)) ** 2))
        )
        syllables = np.sin(np.pi * tempo * t + rng.uniform(0, np.pi)) ** 2
        babble += band * syllables * 500 / formant
    notes = rng.choice([262, 294, 330, 392, 440], size=LOOP_SECONDS * 2)
    tune = np.concatenate(
        [
            np.sin(2 * np.pi * note * t[: RATE // 2]) * _envelope(RATE // 2, 0.02, 0.2)
            for note in notes
        ]
    )
    return babble + 0.4 * tune


def _level(samples: np.ndarray) -> np.ndarray:
    frames = samples[: len(samples) // 480 * 480].reshape(-1, 480)
    power = np.square(frames).mean(axis=1)
    active = power[power >= power.max() / 16].mean()
    samples = samples * ACTIVE_RMS / np.sqrt(active)
    return np.clip(samples, -0.95, 0.95)


def _write_mp3(path: Path, samples: np.ndarray) -> None:
    with av.open(str(path), "w", format="mp3") as container:
        stream = container.add_stream("libmp3lame", rate=RATE)
        stream.layout = "mono"
        stream.bit_rate = 32_000
        pcm = (samples * 32767).astype(np.int16)
        size = stream.codec_context.frame_size or 576
        for start in range(0, len(pcm), size):
            frame = av.AudioFrame.from_ndarray(
                pcm[None, start : start + size], format="s16p", layout="mono"
            )
            frame.sample_rate = RATE
            frame.pts = start
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))


def main() -> None:
    rng = np.random.default_rng(20261225)
    short = {
        "dog": [dog(rng, 330, 2), dog(rng, 210, 3), dog(rng, 480, 2)],
        "cat": [cat(rng, 520, 0.8), cat(rng, 430, 1.2), cat(rng, 640, 0.6)],
        "bird": [bird(rng, 3100, 6), bird(rng, 2500, 9), bird(rng, 4000, 5)],
    }
    # The hum and the rhythm must fit the loop a whole number of times.
    lasting = {
        "tv": [tv(rng, 4), tv(rng, 5), tv(rng, 3)],
        "fan": [fan(rng, 180), fan(rng, 145), fan(rng, 220)],
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sounds = []
    for kind, group in (("short", short), ("background", lasting)):
        for name, versions in group.items():
            for number, samples in enumerate(versions, start=1):
                samples = _level(samples)
                entry = {
                    "id": name,
                    "file": f"{name}_{number}.mp3",
                    "kind": kind,
                    "source_url": "",
                    "author": "scripts/make_sim_sounds.py",
                    "license": "generated",
                }
                if kind == "background":
                    margin = int(RATE * LOOP_MARGIN_SECONDS)
                    samples = np.concatenate([samples, samples[:margin]])
                    entry["loop_seconds"] = LOOP_SECONDS
                _write_mp3(OUTPUT / entry["file"], samples)
                sounds.append(entry)
    manifest = json.dumps({"sounds": sounds}, ensure_ascii=False, indent=2)
    (OUTPUT / "manifest.json").write_text(manifest + "\n", encoding="utf-8")
    print(f"{len(sounds)} sounds in {OUTPUT}")


if __name__ == "__main__":
    main()
