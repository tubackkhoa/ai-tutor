from __future__ import annotations

import argparse
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from huggingface_hub import snapshot_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
PIPER_DIR = MODELS_DIR / "piper"
SHERPA_DIR = MODELS_DIR / "sherpa-onnx"
SHERPA_VI_MODEL = "sherpa-onnx-zipformer-vi-30M-int8-2026-02-09"
SHERPA_VI_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    f"{SHERPA_VI_MODEL}.tar.bz2"
)
WHISPER_MODELS = (
    ("Systran/faster-whisper-tiny", MODELS_DIR / "faster-whisper" / "tiny"),
    ("Systran/faster-whisper-base.en", MODELS_DIR / "faster-whisper" / "base.en"),
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download local edge models.")
    parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PIPER_DIR.mkdir(parents=True, exist_ok=True)
    SHERPA_DIR.mkdir(parents=True, exist_ok=True)

    for repo_id, local_dir in WHISPER_MODELS:
        snapshot_download(repo_id=repo_id, local_dir=local_dir)
    _download_sherpa_model()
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
    required = tuple(
        local_dir / filename
        for _, local_dir in WHISPER_MODELS
        for filename in ("model.bin", "config.json", "tokenizer.json")
    ) + (
        SHERPA_DIR / SHERPA_VI_MODEL / "encoder.int8.onnx",
        SHERPA_DIR / SHERPA_VI_MODEL / "decoder.onnx",
        SHERPA_DIR / SHERPA_VI_MODEL / "joiner.int8.onnx",
        SHERPA_DIR / SHERPA_VI_MODEL / "tokens.txt",
        PIPER_DIR / "en_US-lessac-high.onnx",
        PIPER_DIR / "vi_VN-vais1000-medium.onnx",
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        print("Missing downloaded models:", *missing, sep="\n- ")
        return 1

    print("faster-whisper models:")
    for _, local_dir in WHISPER_MODELS:
        print(f"- {local_dir}")
    print(f"Sherpa Vietnamese model: {SHERPA_DIR / SHERPA_VI_MODEL}")
    print(f"Piper voices: {PIPER_DIR}")
    return 0


def _download_sherpa_model() -> None:
    target = SHERPA_DIR / SHERPA_VI_MODEL
    if (target / "tokens.txt").exists():
        return

    with tempfile.TemporaryDirectory() as temp_dir:
        archive = Path(temp_dir) / "sherpa-vi.tar.bz2"
        urllib.request.urlretrieve(SHERPA_VI_URL, archive)
        with tarfile.open(archive, "r:bz2") as tar:
            tar.extractall(SHERPA_DIR, filter="data")


if __name__ == "__main__":
    raise SystemExit(main())
