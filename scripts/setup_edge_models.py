from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
FASTER_WHISPER_DIR = MODELS_DIR / "faster-whisper" / "large-v3"
PIPER_DIR = MODELS_DIR / "piper"


def main() -> int:
    parser = argparse.ArgumentParser(description="Download local edge models.")
    parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PIPER_DIR.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id="Systran/faster-whisper-large-v3",
        local_dir=FASTER_WHISPER_DIR,
    )
    for voice in ("en_US-lessac-high", "vi_VN-vais1000-medium"):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "piper.download_voices",
                voice,
                "--data-dir",
                str(PIPER_DIR),
            ],
            check=True,
        )
    required = (
        FASTER_WHISPER_DIR / "model.bin",
        FASTER_WHISPER_DIR / "config.json",
        FASTER_WHISPER_DIR / "tokenizer.json",
        PIPER_DIR / "en_US-lessac-high.onnx",
        PIPER_DIR / "vi_VN-vais1000-medium.onnx",
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        print("Missing downloaded models:", *missing, sep="\n- ")
        return 1

    print(f"faster-whisper model: {FASTER_WHISPER_DIR}")
    print(f"Piper voices: {PIPER_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
