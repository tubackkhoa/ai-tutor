"""Download missing local models at startup (MODEL_AUTO_DOWNLOAD=true).

Each configured model path names its own source, the same layout
``scripts/setup_edge_models.py`` creates:

- ``models/faster-whisper/<name>``: Hugging Face ``Systran/faster-whisper-<name>``;
- ``models/sherpa-onnx/gipformer1.5-68M-rnnt-int8``: the pinned Gipformer repo;
- ``models/sherpa-onnx/sherpa-onnx-*``: a sherpa-onnx ``asr-models`` release;
- ``models/piper/<voice>.onnx``: the Piper voice (with its ``.onnx.json``).

Downloads land in a hidden staging directory next to the target and are
renamed into place only when complete, so an interrupted download is never
mistaken for a model. A failed download is logged and the adapters report the
missing model as before; startup does not stop.
"""

from __future__ import annotations

import logging
import os
import shutil
import tarfile
import tempfile
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from tutor.config import Settings

logger = logging.getLogger(__name__)

SHERPA_RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"
# Owner recognition: CAM++ speaker model, YuNet and SFace face models.
IDENTITY_MODEL_URLS = {
    "face_expression.onnx": (
        "https://huggingface.co/opencv/facial_expression_recognition/resolve/main/"
        "facial_expression_recognition_mobilefacenet_2022july.onnx"
    ),
    "speaker_campplus_zh_en.onnx": (
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
        "speaker-recongition-models/"
        "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
    ),
    "face_yunet.onnx": (
        "https://huggingface.co/opencv/face_detection_yunet/resolve/main/"
        "face_detection_yunet_2023mar.onnx"
    ),
    "face_sface.onnx": (
        "https://huggingface.co/opencv/face_recognition_sface/resolve/main/"
        "face_recognition_sface_2021dec.onnx"
    ),
}
GIPFORMER_DIR_NAME = "gipformer1.5-68M-rnnt-int8"
GIPFORMER_REPO = "g-group-ai-lab/gipformer1.5-68M-rnnt"
GIPFORMER_REVISION = "dd9227dcd8705c13f33bdbe59728d546ab94480f"
GIPFORMER_FILES = (
    "encoder.int8.onnx",
    "decoder.onnx",
    "joiner.int8.onnx",
    "tokens.txt",
)


@dataclass(frozen=True, slots=True)
class ModelSource:
    kind: str  # "huggingface", "sherpa_release", "piper_voice", or "url"
    name: str  # repo id, release asset, or voice name
    revision: str | None = None
    allow_patterns: tuple[str, ...] | None = None

    def describe(self) -> str:
        if self.kind == "huggingface":
            return f"Hugging Face {self.name}"
        if self.kind == "sherpa_release":
            return f"{SHERPA_RELEASES}/{self.name}.tar.bz2"
        if self.kind == "url":
            return self.name
        return f"Piper voice {self.name}"


Fetcher = Callable[[ModelSource, Path], None]


def model_source(path: Path) -> ModelSource | None:
    """Where a model path can be downloaded from, or None if unknown."""

    if path.parent.name == "faster-whisper":
        return ModelSource("huggingface", f"Systran/faster-whisper-{path.name}")
    if path.name == GIPFORMER_DIR_NAME:
        return ModelSource(
            "huggingface", GIPFORMER_REPO, GIPFORMER_REVISION, GIPFORMER_FILES
        )
    if path.parent.name == "sherpa-onnx" and path.name.startswith("sherpa-onnx-"):
        return ModelSource("sherpa_release", path.name)
    if path.parent.name == "piper" and path.suffix == ".onnx":
        return ModelSource("piper_voice", path.stem)
    if path.parent.name == "identity" and path.name in IDENTITY_MODEL_URLS:
        return ModelSource("url", IDENTITY_MODEL_URLS[path.name])
    return None


def required_model_paths(settings: Settings) -> tuple[Path, ...]:
    """Models every runtime needs; Piper stays the fallback voice for clones."""

    languages = settings.spoken_languages
    lid = (settings.lid_model,) if len(languages) > 1 else ()
    stt = tuple(getattr(settings, f"stt_model_{language}") for language in languages)
    voices = tuple(getattr(settings, f"tts_voice_{language}") for language in languages)
    identity = (
        (
            settings.speaker_model,
            settings.face_detector_model,
            settings.face_model,
            settings.expression_model,
        )
        if settings.owner_recognition
        else ()
    )
    return lid + stt + voices + identity


def model_present(path: Path) -> bool:
    if path.is_dir():
        return any(path.iterdir())
    return path.is_file()


def ensure_models(
    paths: Iterable[Path], *, fetch: Fetcher | None = None
) -> dict[Path, str]:
    """Download every missing model; return the ones still missing and why."""

    fetch = fetch or download_model
    problems: dict[Path, str] = {}
    for path in dict.fromkeys(paths):
        if model_present(path):
            continue
        source = model_source(path)
        if source is None:
            problems[path] = "no known download source"
            logger.warning(
                "Missing model %s and no known download source; "
                "run scripts/setup_edge_models.py or fix its path in .env.",
                path,
            )
            continue
        logger.warning(
            "Missing model %s: downloading from %s (first start only)...",
            path,
            source.describe(),
        )
        try:
            fetch(source, path)
        except Exception as exc:  # noqa: BLE001 - network, disk, renamed assets
            problems[path] = f"{type(exc).__name__}: {exc}"
            logger.warning("Could not download %s: %s", path, problems[path])
            continue
        if not model_present(path):
            problems[path] = "download finished without the model"
            logger.warning("Download of %s finished without the model.", path)
            continue
        logger.info("Downloaded model %s", path)
    return problems


def download_model(source: ModelSource, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=target.parent, prefix=f".{target.name}.download-"
    ) as temp_dir:
        staging = Path(temp_dir)
        if source.kind == "huggingface":
            _fetch_huggingface(source, staging / target.name)
            _install(staging / target.name, target)
        elif source.kind == "sherpa_release":
            _install(_fetch_sherpa_release(source.name, staging), target)
        elif source.kind == "piper_voice":
            _piper_download_voice()(source.name, staging)
            for suffix in (".onnx.json", ".onnx"):
                name = f"{source.name}{suffix}"
                _install(staging / name, target.parent / name)
        elif source.kind == "url":
            urllib.request.urlretrieve(source.name, staging / target.name)
            _install(staging / target.name, target)
        else:
            raise ValueError(f"Unknown model source kind {source.kind!r}")


def _fetch_huggingface(source: ModelSource, local_dir: Path) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=source.name,
        revision=source.revision,
        local_dir=local_dir,
        allow_patterns=list(source.allow_patterns) if source.allow_patterns else None,
    )
    shutil.rmtree(local_dir / ".cache", ignore_errors=True)


def _fetch_sherpa_release(name: str, staging: Path) -> Path:
    archive = staging / f"{name}.tar.bz2"
    urllib.request.urlretrieve(f"{SHERPA_RELEASES}/{name}.tar.bz2", archive)
    extracted = staging / "extracted"
    with tarfile.open(archive, "r:bz2") as tar:
        _extract_safely(tar, extracted)
    archive.unlink()
    model_dir = extracted / name
    if not model_dir.is_dir():
        raise RuntimeError(f"{name}.tar.bz2 has no {name}/ directory")
    shutil.rmtree(model_dir / "test_wavs", ignore_errors=True)
    return model_dir


def _extract_safely(tar: tarfile.TarFile, destination: Path) -> None:
    """Extract regular files and folders only, never outside ``destination``."""

    if hasattr(tarfile, "data_filter"):
        tar.extractall(destination, filter="data")
        return
    root = destination.resolve()
    for member in tar.getmembers():
        target = (destination / member.name).resolve()
        if not (member.isfile() or member.isdir()) or not target.is_relative_to(root):
            raise RuntimeError(f"Unsafe archive member {member.name!r}")
    tar.extractall(destination)


def _piper_download_voice() -> Callable[[str, Path], object]:
    try:
        from piper_tts.download_voices import download_voice
    except ImportError:
        from piper.download_voices import download_voice
    return download_voice


def _install(source: Path, target: Path) -> None:
    """Move a finished download into place unless another worker won."""

    if not source.exists():
        raise RuntimeError(f"Download did not produce {source.name}")
    if model_present(target):
        return
    if target.is_dir():
        target.rmdir()  # empty placeholder directory
    os.replace(source, target)
