from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tutor.config import Settings
from tutor.runtime.providers import build_stt


def main() -> int:
    parser = argparse.ArgumentParser(description="Run an OpenVINO STT smoke test.")
    parser.add_argument("wav", type=Path, help="16 kHz mono PCM16 WAV file")
    args = parser.parse_args()

    settings = Settings.from_env()
    adapter = build_stt(settings)

    started = time.perf_counter()
    adapter.warmup()
    load_seconds = time.perf_counter() - started
    started = time.perf_counter()
    transcript = adapter.transcribe(args.wav)
    inference_seconds = time.perf_counter() - started

    print(f"model={settings.stt_model}")
    print(f"engine={settings.stt_engine}")
    print(f"language={settings.stt_language}")
    print(f"load_seconds={load_seconds:.3f}")
    print(f"inference_seconds={inference_seconds:.3f}")
    print(f"transcript={transcript}")
    return 0 if transcript else 1


if __name__ == "__main__":
    raise SystemExit(main())
