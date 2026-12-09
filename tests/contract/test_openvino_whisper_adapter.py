import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from tutor.adapters.stt.openvino_whisper import OpenVINOWhisperSTT
from tutor.ports.errors import ProviderUnavailableError


def _write_wav(path: Path) -> None:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16_000)
        wav_file.writeframes(b"\x00\x00" * 160)


def test_openvino_whisper_uses_forced_language(tmp_path: Path, monkeypatch) -> None:
    captured: dict = {}

    class FakePipeline:
        def __init__(self, model_path: str, device: str):
            captured.update(model_path=model_path, device=device)

        def generate(self, audio: list[float], **options):
            captured.update(audio_size=len(audio), options=options)
            return SimpleNamespace(texts=[" Xin chào DORA "])

    monkeypatch.setitem(
        sys.modules,
        "openvino_genai",
        SimpleNamespace(WhisperPipeline=FakePipeline),
    )
    model_dir = tmp_path / "whisper"
    model_dir.mkdir()
    (model_dir / "model.xml").write_text("<xml />")
    wav_path = tmp_path / "input.wav"
    _write_wav(wav_path)
    adapter = OpenVINOWhisperSTT(
        "OpenVINO/whisper-base-int8-ov",
        model_dir=model_dir,
        device="CPU",
        language="vi",
    )

    assert adapter.transcribe(wav_path) == "Xin chào DORA"
    assert captured["model_path"] == str(model_dir)
    assert captured["device"] == "CPU"
    assert captured["audio_size"] == 160
    assert captured["options"]["language"] == "<|vi|>"
    assert captured["options"]["task"] == "transcribe"


def test_openvino_whisper_auto_language_omits_language_token(
    tmp_path: Path,
    monkeypatch,
) -> None:
    captured: dict = {}

    class FakePipeline:
        def __init__(self, _model_path: str, _device: str):
            pass

        def generate(self, _audio: list[float], **options):
            captured.update(options)
            return "Hello"

    monkeypatch.setitem(
        sys.modules,
        "openvino_genai",
        SimpleNamespace(WhisperPipeline=FakePipeline),
    )
    model_dir = tmp_path / "whisper"
    model_dir.mkdir()
    (model_dir / "model.xml").write_text("<xml />")
    wav_path = tmp_path / "input.wav"
    _write_wav(wav_path)

    result = OpenVINOWhisperSTT(
        "model",
        model_dir=model_dir,
        language="auto",
    ).transcribe(wav_path)

    assert result == "Hello"
    assert "language" not in captured


def test_openvino_whisper_rejects_empty_result(tmp_path: Path, monkeypatch) -> None:
    class FakePipeline:
        def __init__(self, _model_path: str, _device: str):
            pass

        def generate(self, _audio: list[float], **_options):
            return SimpleNamespace(texts=[])

    monkeypatch.setitem(
        sys.modules,
        "openvino_genai",
        SimpleNamespace(WhisperPipeline=FakePipeline),
    )
    model_dir = tmp_path / "whisper"
    model_dir.mkdir()
    (model_dir / "model.xml").write_text("<xml />")
    wav_path = tmp_path / "input.wav"
    _write_wav(wav_path)
    adapter = OpenVINOWhisperSTT("model", model_dir=model_dir)

    with pytest.raises(ProviderUnavailableError, match="empty transcript"):
        adapter.transcribe(wav_path)


def test_openvino_whisper_retries_failed_auto_detection_with_fallback(
    tmp_path: Path,
    monkeypatch,
) -> None:
    calls: list[dict] = []

    class FakePipeline:
        def __init__(self, _model_path: str, _device: str):
            pass

        def generate(self, _audio: list[float], **options):
            calls.append(options)
            if "language" not in options:
                raise RuntimeError("Language token id -1 not found in lang_to_id map.")
            return SimpleNamespace(texts=["Hello"])

    monkeypatch.setitem(
        sys.modules,
        "openvino_genai",
        SimpleNamespace(WhisperPipeline=FakePipeline),
    )
    model_dir = tmp_path / "whisper"
    model_dir.mkdir()
    (model_dir / "model.xml").write_text("<xml />")
    wav_path = tmp_path / "input.wav"
    _write_wav(wav_path)
    adapter = OpenVINOWhisperSTT(
        "model",
        model_dir=model_dir,
        language="auto",
        fallback_language="vi",
    )

    assert adapter.transcribe(wav_path) == "Hello"
    assert "language" not in calls[0]
    assert calls[1]["language"] == "<|vi|>"
