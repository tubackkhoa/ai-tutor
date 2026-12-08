import sys
from pathlib import Path
from types import SimpleNamespace

from tutor.adapters.stt.qwen3_asr import Qwen3ASR


def test_qwen3_asr_uses_auto_language_detection(tmp_path: Path, monkeypatch) -> None:
    captured: dict = {}

    class FakeModel:
        def generate(self, audio: str, **options):
            captured.update(audio=audio, options=options)
            return SimpleNamespace(text=" Xin chào DORA ")

    monkeypatch.setitem(
        sys.modules,
        "mlx_audio.stt",
        SimpleNamespace(load=lambda model_id: FakeModel()),
    )
    wav = tmp_path / "input.wav"
    adapter = Qwen3ASR(
        "mlx-community/Qwen3-ASR-0.6B-8bit",
        language="auto",
        hotwords=["DORA"],
    )

    assert adapter.transcribe(wav) == "Xin chào DORA"
    assert captured["audio"] == str(wav)
    assert captured["options"]["language"] is None
    assert captured["options"]["temperature"] == 0.0
    assert captured["options"]["hotwords"] == ["DORA"]


def test_qwen3_asr_maps_vietnamese_language_code(tmp_path: Path, monkeypatch) -> None:
    captured: dict = {}

    class FakeModel:
        def generate(self, audio: str, **options):
            captured.update(options)
            return SimpleNamespace(text="Xin chào")

    monkeypatch.setitem(
        sys.modules,
        "mlx_audio.stt",
        SimpleNamespace(load=lambda model_id: FakeModel()),
    )
    adapter = Qwen3ASR("qwen-model", language="vi")

    adapter.transcribe(tmp_path / "input.wav")

    assert captured["language"] == "Vietnamese"


def test_qwen3_asr_maps_english_language_code(tmp_path: Path, monkeypatch) -> None:
    captured: dict = {}

    class FakeModel:
        def generate(self, audio: str, **options):
            captured.update(options)
            return SimpleNamespace(text="Hello")

    monkeypatch.setitem(
        sys.modules,
        "mlx_audio.stt",
        SimpleNamespace(load=lambda model_id: FakeModel()),
    )
    adapter = Qwen3ASR("qwen-model", language="en")

    adapter.transcribe(tmp_path / "input.wav")

    assert captured["language"] == "English"
