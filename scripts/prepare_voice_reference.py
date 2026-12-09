from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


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
    if not 5 <= args.seconds <= 30:
        raise SystemExit("--seconds must be between 5 and 30")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-ss",
            str(args.start),
            "-t",
            str(args.seconds),
            "-i",
            str(args.source),
            "-ac",
            "1",
            "-ar",
            "24000",
            "-sample_fmt",
            "s16",
            "-af",
            "highpass=f=70,lowpass=f=10000,loudnorm=I=-20:TP=-2:LRA=7",
            str(args.output),
        ],
        check=True,
    )
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
