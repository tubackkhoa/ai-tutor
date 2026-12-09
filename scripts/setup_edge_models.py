from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
OPENVINO_MODEL_DIR = MODELS_DIR / "openvino" / "whisper-base-int8-ov"
FASTER_WHISPER_DIR = MODELS_DIR / "faster-whisper" / "base.en"
PIPER_DIR = MODELS_DIR / "piper"


def main() -> int:
    parser = argparse.ArgumentParser(description="Download local edge models.")
    parser.add_argument(
        "--with-openvino",
        action="store_true",
        help="also download the OpenVINO Whisper benchmark model",
    )
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OPENVINO_MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
    PIPER_DIR.mkdir(parents=True, exist_ok=True)

    if args.with_openvino:
        snapshot_download(
            repo_id="OpenVINO/whisper-base-int8-ov",
            local_dir=OPENVINO_MODEL_DIR,
        )
    snapshot_download(
        repo_id="Systran/faster-whisper-base.en",
        local_dir=FASTER_WHISPER_DIR,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "piper.download_voices",
            "en_US-lessac-medium",
            "--data-dir",
            str(PIPER_DIR),
        ],
        check=True,
    )
    required = (
        FASTER_WHISPER_DIR / "model.bin",
        FASTER_WHISPER_DIR / "config.json",
        FASTER_WHISPER_DIR / "tokenizer.json",
        PIPER_DIR / "en_US-lessac-medium.onnx",
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        print("Missing downloaded models:", *missing, sep="\n- ")
        return 1

    if args.with_openvino:
        print(f"OpenVINO model: {OPENVINO_MODEL_DIR}")
    print(f"faster-whisper model: {FASTER_WHISPER_DIR}")
    print(f"Piper voices: {PIPER_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
