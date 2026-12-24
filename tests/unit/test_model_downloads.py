import io
import logging
import tarfile
from pathlib import Path

import pytest

from tutor.config import Settings
from tutor.runtime import model_downloads
from tutor.runtime.model_downloads import (
    ModelSource,
    download_model,
    ensure_models,
    model_source,
    required_model_paths,
)

ROOT = Path(__file__).parents[2]


@pytest.mark.parametrize(
    "path, expected",
    [
        (
            "models/faster-whisper/tiny",
            ModelSource("huggingface", "Systran/faster-whisper-tiny"),
        ),
        (
            "models/faster-whisper/base.en",
            ModelSource("huggingface", "Systran/faster-whisper-base.en"),
        ),
        (
            "models/sherpa-onnx/sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8",
            ModelSource(
                "sherpa_release",
                "sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8",
            ),
        ),
        (
            "models/piper/vi_VN-vais1000-medium.onnx",
            ModelSource("piper_voice", "vi_VN-vais1000-medium"),
        ),
        ("models/custom/my-model", None),
    ],
)
def test_model_source_follows_the_models_layout(
    path: str, expected: ModelSource | None
) -> None:
    assert model_source(Path(path)) == expected


def test_gipformer_uses_the_pinned_repo_and_files() -> None:
    source = model_source(Path("models/sherpa-onnx/gipformer1.5-68M-rnnt-int8"))

    assert source is not None
    assert source.name == "g-group-ai-lab/gipformer1.5-68M-rnnt"
    assert source.revision
    assert "encoder.int8.onnx" in (source.allow_patterns or ())


def test_required_models_follow_settings() -> None:
    settings = Settings.from_env(root=ROOT, env={"SPOKEN_LANGUAGES": "en,vi"})

    assert required_model_paths(settings) == (
        settings.lid_model,
        settings.stt_model_en,
        settings.stt_model_vi,
        settings.tts_voice_en,
        settings.tts_voice_vi,
        settings.speaker_model,
        settings.face_detector_model,
        settings.face_model,
        settings.expression_model,
    )


def test_only_missing_known_models_are_fetched(tmp_path: Path) -> None:
    present = tmp_path / "faster-whisper" / "tiny"
    present.mkdir(parents=True)
    (present / "model.bin").write_bytes(b"x")
    placeholder = tmp_path / "faster-whisper" / "small"
    placeholder.mkdir(parents=True)  # an empty folder is not a model
    missing = tmp_path / "faster-whisper" / "base.en"
    unknown = tmp_path / "custom" / "model"
    fetched: list[tuple[ModelSource, Path]] = []

    def fetch(source: ModelSource, target: Path) -> None:
        fetched.append((source, target))
        target.mkdir(parents=True, exist_ok=True)
        (target / "model.bin").write_bytes(b"x")

    problems = ensure_models(
        [present, missing, missing, placeholder, unknown], fetch=fetch
    )

    assert [target for _, target in fetched] == [missing, placeholder]
    assert problems == {unknown: "no known download source"}


def test_failed_download_is_reported_not_raised(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    target = tmp_path / "faster-whisper" / "tiny"

    def fetch(source: ModelSource, target: Path) -> None:
        raise OSError("network is unreachable")

    with caplog.at_level(logging.WARNING, logger="tutor.runtime.model_downloads"):
        problems = ensure_models([target], fetch=fetch)

    assert problems == {target: "OSError: network is unreachable"}
    assert "Could not download" in caplog.text


def _release_archive(name: str) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:bz2") as tar:
        for member in ("encoder.int8.onnx", "tokens.txt", "test_wavs/0.wav"):
            data = b"model"
            info = tarfile.TarInfo(f"{name}/{member}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def test_sherpa_release_is_installed_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = "sherpa-onnx-test-model"
    target = tmp_path / "sherpa-onnx" / name
    urls: list[str] = []

    def fake_retrieve(url: str, filename: Path) -> None:
        urls.append(url)
        Path(filename).write_bytes(_release_archive(name))

    monkeypatch.setattr(model_downloads.urllib.request, "urlretrieve", fake_retrieve)

    download_model(ModelSource("sherpa_release", name), target)

    assert urls == [f"{model_downloads.SHERPA_RELEASES}/{name}.tar.bz2"]
    assert sorted(p.name for p in target.iterdir()) == [
        "encoder.int8.onnx",
        "tokens.txt",
    ]
    assert [p.name for p in target.parent.iterdir()] == [name]


def test_piper_voice_installs_model_and_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_download_voice(voice: str, download_dir: Path) -> str:
        (download_dir / f"{voice}.onnx").write_bytes(b"onnx")
        (download_dir / f"{voice}.onnx.json").write_text("{}")
        return voice

    monkeypatch.setattr(
        model_downloads, "_piper_download_voice", lambda: fake_download_voice
    )
    target = tmp_path / "piper" / "en_US-lessac-high.onnx"

    download_model(ModelSource("piper_voice", "en_US-lessac-high"), target)

    assert target.read_bytes() == b"onnx"
    assert target.with_name("en_US-lessac-high.onnx.json").exists()
    assert sorted(p.name for p in target.parent.iterdir()) == [
        "en_US-lessac-high.onnx",
        "en_US-lessac-high.onnx.json",
    ]


def test_huggingface_snapshot_is_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, object]] = []

    def fake_snapshot_download(**kwargs: object) -> str:
        calls.append(kwargs)
        local_dir = Path(str(kwargs["local_dir"]))
        (local_dir / ".cache").mkdir(parents=True)
        (local_dir / "model.bin").write_bytes(b"x")
        return str(local_dir)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    target = tmp_path / "faster-whisper" / "tiny"

    download_model(ModelSource("huggingface", "Systran/faster-whisper-tiny"), target)

    assert calls[0]["repo_id"] == "Systran/faster-whisper-tiny"
    assert [p.name for p in target.iterdir()] == ["model.bin"]


def test_auto_download_is_on_by_default_and_can_be_disabled() -> None:
    assert Settings.from_env(root=ROOT, env={}).model_auto_download
    assert not Settings.from_env(
        root=ROOT, env={"MODEL_AUTO_DOWNLOAD": "false"}
    ).model_auto_download


def test_single_language_needs_no_language_id_or_other_language_models() -> None:
    settings = Settings.from_env(
        root=ROOT, env={"SPOKEN_LANGUAGES": "vi", "OWNER_RECOGNITION": "false"}
    )

    assert required_model_paths(settings) == (
        settings.stt_model_vi,
        settings.tts_voice_vi,
    )
