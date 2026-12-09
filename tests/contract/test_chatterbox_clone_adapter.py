import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tutor.adapters.tts.chatterbox_clone import (
    ChatterboxClonedTTS,
    _ensure_watermarker,
)


def _write_reference(path: Path, seconds: float) -> None:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16_000)
        wav_file.writeframes(b"\x00\x00" * int(16_000 * seconds))


def test_chatterbox_clone_uses_reference_and_streams_pcm16(
    tmp_path: Path,
    monkeypatch,
) -> None:
    captured: dict = {}

    class FakeModel:
        sr = 24_000

        def prepare_conditionals(self, voice_path: str) -> None:
            captured["voice_path"] = voice_path
            import librosa

            audio, _ = librosa.load(voice_path)
            resampled = librosa.resample(audio, orig_sr=24_000, target_sr=16_000)
            captured["dtypes"] = (audio.dtype, resampled.dtype)

        def generate(self, text: str):
            captured["text"] = text
            return np.array([[0.25, -0.25]], dtype=np.float32)

    class FakeChatterbox:
        @classmethod
        def from_pretrained(cls, *, device: str, nano: bool):
            captured.update(device=device, nano=nano)
            return FakeModel()

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    fake_perth = SimpleNamespace(
        PerthImplicitWatermarker=None,
        DummyWatermarker=object,
    )
    fake_librosa = SimpleNamespace(
        load=lambda *_args, **_kwargs: (
            np.zeros(8, dtype=np.float64),
            24_000,
        ),
        resample=lambda *_args, **_kwargs: np.zeros(8, dtype=np.float64),
    )
    monkeypatch.setitem(sys.modules, "perth", fake_perth)
    monkeypatch.setitem(sys.modules, "librosa", fake_librosa)
    monkeypatch.setitem(sys.modules, "chatterbox", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "chatterbox.tts_turbo",
        SimpleNamespace(ChatterboxTurboTTS=FakeChatterbox),
    )
    reference = tmp_path / "reference.wav"
    _write_reference(reference, seconds=10)
    adapter = ChatterboxClonedTTS(voice_audio=reference, device="cpu")

    assert adapter.sample_rate == 24_000
    audio = b"".join(adapter.stream_pcm16("Hello."))

    assert captured == {
        "device": "cpu",
        "nano": True,
        "voice_path": str(reference),
        "text": "Hello.",
        "dtypes": (np.dtype("float32"), np.dtype("float32")),
    }
    assert audio == np.array([8191, -8191], dtype=np.int16).tobytes()


def test_chatterbox_clone_rejects_long_reference(tmp_path: Path) -> None:
    reference = tmp_path / "reference.wav"
    _write_reference(reference, seconds=31)
    adapter = ChatterboxClonedTTS(voice_audio=reference, device="cpu")

    with pytest.raises(RuntimeError, match="prepare a clean"):
        adapter.warmup()


def test_chatterbox_uses_dummy_watermarker_when_implicit_is_missing(
    monkeypatch,
) -> None:
    dummy = object
    fake_perth = SimpleNamespace(
        PerthImplicitWatermarker=None,
        DummyWatermarker=dummy,
    )
    monkeypatch.setitem(sys.modules, "perth", fake_perth)

    _ensure_watermarker()

    assert fake_perth.PerthImplicitWatermarker is dummy
