from __future__ import annotations

import argparse
import hashlib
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
GIPFORMER_REPO = "g-group-ai-lab/gipformer1.5-68M-rnnt"
GIPFORMER_REVISION = "dd9227dcd8705c13f33bdbe59728d546ab94480f"
GIPFORMER_DIR = SHERPA_DIR / "gipformer1.5-68M-rnnt-int8"
PARAKEET_MODEL = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
LEGACY_VI_MODEL = "sherpa-onnx-zipformer-vi-30M-int8-2026-02-09"
SHERPA_RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"
SHERPA_TRANSDUCER_FILES = (
    "encoder.int8.onnx",
    "decoder.onnx",
    "joiner.int8.onnx",
    "tokens.txt",
)
# Apache-2.0. The quint8 file runs on both x86 and ARM.
MINILM_REPO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MINILM_REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
MINILM_DIR = MODELS_DIR / "embedding" / "paraphrase-multilingual-MiniLM-L12-v2-quint8"
# Name here: (name in the repo, SHA-256)
MINILM_FILES = {
    "model.onnx": (
        "onnx/model_quint8_avx2.onnx",
        "98a01d88b7de996cdea58c32ca71208c09968d143798814b2ea09d3439dc334f",
    ),
    "tokenizer.json": (
        "tokenizer.json",
        "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8",
    ),
}
WHISPER_MODELS = (
    ("Systran/faster-whisper-tiny", MODELS_DIR / "faster-whisper" / "tiny"),
    ("Systran/faster-whisper-base.en", MODELS_DIR / "faster-whisper" / "base.en"),
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download local edge models.")
    parser.add_argument(
        "--with-legacy-vi-30m",
        action="store_true",
        help="Also download the previous 30M Vietnamese Zipformer for comparison.",
    )
    parser.add_argument(
        "--with-parakeet",
        action="store_true",
        help="Also download NVIDIA Parakeet TDT 0.6B v3 (English STT_ENGINE_EN="
        "sherpa_parakeet; ~1.5 GB RAM, for boards with 4 GB or more).",
    )
    parser.add_argument(
        "--with-memory-embedding",
        action="store_true",
        help="Also download MiniLM for MEMORY_EMBEDDING=minilm (127 MB on disk, "
        "~430 MB RAM).",
    )
    parser.add_argument(
        "--only-memory-embedding",
        action="store_true",
        help="Download MiniLM for MEMORY_EMBEDDING=minilm and nothing else.",
    )
    args = parser.parse_args()

    if args.only_memory_embedding:
        _download_minilm()
        print(f"Memory embedding model: {MINILM_DIR}")
        return 0
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PIPER_DIR.mkdir(parents=True, exist_ok=True)
    SHERPA_DIR.mkdir(parents=True, exist_ok=True)

    for repo_id, local_dir in WHISPER_MODELS:
        snapshot_download(repo_id=repo_id, local_dir=local_dir)
    snapshot_download(
        repo_id=GIPFORMER_REPO,
        revision=GIPFORMER_REVISION,
        local_dir=GIPFORMER_DIR,
        allow_patterns=list(SHERPA_TRANSDUCER_FILES),
    )
    if args.with_legacy_vi_30m:
        _download_sherpa_release(LEGACY_VI_MODEL)
    if args.with_parakeet:
        _download_sherpa_release(PARAKEET_MODEL)
    if args.with_memory_embedding:
        _download_minilm()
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
        tuple(
            local_dir / filename
            for _, local_dir in WHISPER_MODELS
            for filename in ("model.bin", "config.json", "tokenizer.json")
        )
        + tuple(GIPFORMER_DIR / name for name in SHERPA_TRANSDUCER_FILES)
        + (
            PIPER_DIR / "en_US-lessac-high.onnx",
            PIPER_DIR / "vi_VN-vais1000-medium.onnx",
        )
    )
    if args.with_legacy_vi_30m:
        required += tuple(
            SHERPA_DIR / LEGACY_VI_MODEL / name for name in SHERPA_TRANSDUCER_FILES
        )
    if args.with_parakeet:
        required += tuple(
            SHERPA_DIR / PARAKEET_MODEL / name
            for name in (
                "encoder.int8.onnx",
                "decoder.int8.onnx",
                "joiner.int8.onnx",
                "tokens.txt",
            )
        )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        print("Missing downloaded models:", *missing, sep="\n- ")
        return 1

    print("faster-whisper models:")
    for _, local_dir in WHISPER_MODELS:
        print(f"- {local_dir}")
    print(f"Vietnamese Gipformer 1.5 model: {GIPFORMER_DIR}")
    if args.with_legacy_vi_30m:
        print(f"Legacy Vietnamese 30M model: {SHERPA_DIR / LEGACY_VI_MODEL}")
    if args.with_parakeet:
        print(f"English Parakeet TDT 0.6B v3: {SHERPA_DIR / PARAKEET_MODEL}")
    if args.with_memory_embedding:
        print(f"Memory embedding model: {MINILM_DIR}")
    print(f"Piper voices: {PIPER_DIR}")
    return 0


def _download_minilm(folder: Path = MINILM_DIR) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, (remote, checksum) in MINILM_FILES.items():
        target = folder / name
        if target.exists() and _sha256(target) == checksum:
            continue
        partial = target.with_name(f"{name}.part")
        urllib.request.urlretrieve(
            f"https://huggingface.co/{MINILM_REPO}/resolve/{MINILM_REVISION}/{remote}",
            partial,
        )
        if (found := _sha256(partial)) != checksum:
            partial.unlink()
            raise RuntimeError(f"{name}: expected SHA-256 {checksum}, got {found}")
        partial.replace(target)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def _download_sherpa_release(model: str) -> None:
    if (SHERPA_DIR / model / "tokens.txt").exists():
        return

    with tempfile.TemporaryDirectory() as temp_dir:
        archive = Path(temp_dir) / f"{model}.tar.bz2"
        urllib.request.urlretrieve(f"{SHERPA_RELEASES}/{model}.tar.bz2", archive)
        with tarfile.open(archive, "r:bz2") as tar:
            tar.extractall(SHERPA_DIR, filter="data")


if __name__ == "__main__":
    raise SystemExit(main())
