from __future__ import annotations

import argparse
import asyncio
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tutor.config import Settings
from tutor.runtime.providers import build_stt


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the configured STT smoke test.")
    parser.add_argument("wav", type=Path, help="16 kHz mono PCM16 WAV file")
    args = parser.parse_args()

    settings = Settings.from_env()
    adapter = build_stt(settings)

    started = time.perf_counter()
    adapter.warmup()
    load_seconds = time.perf_counter() - started
    started = time.perf_counter()
    transcript = asyncio.run(adapter.transcribe(args.wav))
    inference_seconds = time.perf_counter() - started

    print(f"lid_model={settings.lid_model}")
    print(f"lid_min_confidence={settings.lid_min_confidence}")
    print(f"stt_engine_en={settings.stt_engine_en}")
    print(f"stt_engine_vi={settings.stt_engine_vi}")
    print(f"stt_model_en={settings.stt_model_en}")
    print(f"stt_model_vi={settings.stt_model_vi}")
    print(f"stt_compute_type={settings.stt_compute_type}")
    print(f"sherpa_num_threads={settings.sherpa_num_threads}")
    print(f"load_seconds={load_seconds:.3f}")
    print(f"inference_seconds={inference_seconds:.3f}")
    print(f"max_rss_mb={_peak_rss_mb():.1f}")
    print(f"transcript={transcript}")
    return 0 if transcript else 1


def _peak_rss_mb() -> float:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024 * 1024 if sys.platform == "darwin" else 1024
    return value / divisor


if __name__ == "__main__":
    raise SystemExit(main())
