from __future__ import annotations

import argparse
import sys
import wave
from pathlib import Path

import av
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tutor.adapters.tts.reference import prepare_reference_audio

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_RATE = 24_000


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create a short, normalized TTS voice-cloning reference."
    )
    parser.add_argument(
        "source",
        nargs="?",
        type=Path,
        default=PROJECT_ROOT / "voice/reference.wav",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "voice/reference-clone.wav",
    )
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--seconds", type=float, default=15.0)
    args = parser.parse_args()

    if not args.source.exists():
        raise SystemExit(f"Missing source recording: {args.source}")
    if args.start < 0 or not 5 <= args.seconds <= 30:
        raise SystemExit("--start must be >= 0 and --seconds between 5 and 30")

    samples = _decode_mono(
        args.source,
        start=args.start,
        seconds=args.seconds,
    )
    audio = prepare_reference_audio(
        samples.astype(np.float32) / 32768.0,
        SAMPLE_RATE,
        max_seconds=args.seconds,
    )
    _write_wav(args.output, (audio * 32767).astype(np.int16))
    print(args.output)
    return 0


def _decode_mono(source: Path, *, start: float, seconds: float) -> np.ndarray:
    target_samples = int(seconds * SAMPLE_RATE)
    chunks: list[np.ndarray] = []
    collected = 0

    with av.open(str(source)) as container:
        stream = next(
            (candidate for candidate in container.streams if candidate.type == "audio"),
            None,
        )
        if stream is None:
            raise SystemExit("Input contains no audio stream")
        if start > 0:
            container.seek(int(start * av.time_base), backward=True)

        resampler = av.AudioResampler(
            format="s16",
            layout="mono",
            rate=SAMPLE_RATE,
        )
        for frame in container.decode(stream):
            for converted in resampler.resample(frame):
                chunk = converted.to_ndarray().reshape(-1).astype(np.int16)
                chunks.append(chunk)
                collected += chunk.size
            if collected >= target_samples:
                break
        for converted in resampler.resample(None):
            chunk = converted.to_ndarray().reshape(-1).astype(np.int16)
            chunks.append(chunk)
            collected += chunk.size

    if not chunks:
        raise SystemExit("No decoded samples available")
    return np.concatenate(chunks)[:target_samples]


def _write_wav(path: Path, samples: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(SAMPLE_RATE)
        output.writeframes(samples.tobytes())


if __name__ == "__main__":
    raise SystemExit(main())
