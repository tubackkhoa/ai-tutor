from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
OPENVINO_MODEL_DIR = MODELS_DIR / "openvino" / "whisper-base-int8-ov"
FASTER_WHISPER_DIR = MODELS_DIR / "faster-whisper" / "base"
SHERPA_MOONSHINE_DIR = MODELS_DIR / "sherpa-onnx" / "moonshine-tiny-en-int8"
SHERPA_POCKET_DIR = MODELS_DIR / "sherpa-onnx" / "pocket-tts-int8-2026-01-26"
PIPER_DIR = MODELS_DIR / "piper"


def main() -> int:
    parser = argparse.ArgumentParser(description="Download local edge models.")
    parser.add_argument(
        "--with-faster-whisper",
        action="store_true",
        help="also download the faster-whisper Base compatibility model",
    )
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
    if args.with_faster_whisper:
        snapshot_download(
            repo_id="Systran/faster-whisper-base",
            local_dir=FASTER_WHISPER_DIR,
        )
    snapshot_download(
        repo_id="csukuangfj/sherpa-onnx-moonshine-tiny-en-int8",
        local_dir=SHERPA_MOONSHINE_DIR,
        allow_patterns=[
            "LICENSE",
            "README.md",
            "preprocess.onnx",
            "encode.int8.onnx",
            "uncached_decode.int8.onnx",
            "cached_decode.int8.onnx",
            "tokens.txt",
        ],
    )
    snapshot_download(
        repo_id="csukuangfj2/sherpa-onnx-pocket-tts-int8-2026-01-26",
        local_dir=SHERPA_POCKET_DIR,
        allow_patterns=[
            "LICENSE",
            "README.md",
            "lm_flow.int8.onnx",
            "lm_main.int8.onnx",
            "encoder.onnx",
            "decoder.int8.onnx",
            "text_conditioner.onnx",
            "vocab.json",
            "token_scores.json",
        ],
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
        SHERPA_MOONSHINE_DIR / "preprocess.onnx",
        SHERPA_MOONSHINE_DIR / "encode.int8.onnx",
        SHERPA_MOONSHINE_DIR / "uncached_decode.int8.onnx",
        SHERPA_MOONSHINE_DIR / "cached_decode.int8.onnx",
        SHERPA_MOONSHINE_DIR / "tokens.txt",
        SHERPA_POCKET_DIR / "lm_flow.int8.onnx",
        SHERPA_POCKET_DIR / "lm_main.int8.onnx",
        SHERPA_POCKET_DIR / "encoder.onnx",
        SHERPA_POCKET_DIR / "decoder.int8.onnx",
        SHERPA_POCKET_DIR / "text_conditioner.onnx",
        SHERPA_POCKET_DIR / "vocab.json",
        SHERPA_POCKET_DIR / "token_scores.json",
        PIPER_DIR / "en_US-lessac-medium.onnx",
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        print("Missing downloaded models:", *missing, sep="\n- ")
        return 1

    if args.with_openvino:
        print(f"OpenVINO model: {OPENVINO_MODEL_DIR}")
    if args.with_faster_whisper:
        print(f"faster-whisper model: {FASTER_WHISPER_DIR}")
    print(f"sherpa-onnx Moonshine model: {SHERPA_MOONSHINE_DIR}")
    print(f"sherpa-onnx Pocket TTS model: {SHERPA_POCKET_DIR}")
    print(f"Piper voices: {PIPER_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
