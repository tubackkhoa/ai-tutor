import sys
from pathlib import Path
from types import SimpleNamespace

from tutor.adapters.stt.whisper_mlx import MLXWhisperSTT


def test_mlx_whisper_adapter_uses_multilingual_auto_detection(
    tmp_path: Path,
    monkeypatch,
) -> None:
    captured: dict = {}

    def transcribe(audio: str, **options):
        captured["audio"] = audio
        captured["options"] = options
        return {"text": " Xin chào DORA ", "language": "vi"}

    monkeypatch.setitem(
        sys.modules,
        "mlx_whisper",
        SimpleNamespace(transcribe=transcribe),
    )
    wav = tmp_path / "input.wav"
    wav.write_bytes(b"RIFF-test")
    adapter = MLXWhisperSTT(
        "mlx-community/whisper-large-v3-turbo",
        language="auto",
    )

    assert adapter.transcribe(wav) == "Xin chào DORA"
    assert captured["audio"] == str(wav)
    assert captured["options"]["path_or_hf_repo"] == (
        "mlx-community/whisper-large-v3-turbo"
    )
    assert captured["options"]["language"] is None
    assert captured["options"]["task"] == "transcribe"
    assert captured["options"]["condition_on_previous_text"] is False


def test_mlx_whisper_adapter_can_force_vietnamese(tmp_path: Path, monkeypatch) -> None:
    captured: dict = {}

    def transcribe(audio: str, **options):
        captured.update(options)
        return {"text": "Xin chào"}

    monkeypatch.setitem(
        sys.modules,
        "mlx_whisper",
        SimpleNamespace(transcribe=transcribe),
    )
    adapter = MLXWhisperSTT("whisper-model", language="vi")

    adapter.transcribe(tmp_path / "input.wav")

    assert captured["language"] == "vi"


def test_mlx_whisper_warmup_primes_the_transcription_model_cache(
    monkeypatch,
) -> None:
    captured: dict = {}

    class FakeModelHolder:
        @classmethod
        def get_model(cls, model_id: str, dtype):
            captured.update(model_id=model_id, dtype=dtype)
            return object()

    monkeypatch.setitem(
        sys.modules,
        "mlx.core",
        SimpleNamespace(float16="float16"),
    )
    monkeypatch.setitem(sys.modules, "mlx_whisper", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "mlx_whisper.transcribe",
        SimpleNamespace(ModelHolder=FakeModelHolder),
    )
    adapter = MLXWhisperSTT("whisper-model")

    adapter.warmup()

    assert captured == {"model_id": "whisper-model", "dtype": "float16"}
