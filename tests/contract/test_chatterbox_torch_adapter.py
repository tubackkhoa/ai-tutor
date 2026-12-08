import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tutor.adapters.tts.chatterbox import ChatterboxTTS


class FakeTensor:
    def detach(self):
        return self

    def cpu(self):
        return self

    def float(self):
        return self

    def numpy(self):
        return np.array([[0.25, -0.25]], dtype=np.float32)


def test_chatterbox_torch_adapter_streams_pcm16(tmp_path: Path, monkeypatch) -> None:
    captured: dict = {}

    class FakeModel:
        sr = 24_000

        def prepare_conditionals(self, voice_path: str) -> None:
            captured["voice_path"] = voice_path

        def generate(self, text: str):
            captured["text"] = text
            return FakeTensor()

    class FakeChatterbox:
        @classmethod
        def from_pretrained(cls, *, device: str, nano: bool):
            captured.update(device=device, nano=nano)
            return FakeModel()

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "chatterbox", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "chatterbox.tts_turbo",
        SimpleNamespace(ChatterboxTurboTTS=FakeChatterbox),
    )
    voice = tmp_path / "voice.wav"
    voice.write_bytes(b"voice")
    adapter = ChatterboxTTS(voice, device="cpu")

    assert adapter.sample_rate == 24_000
    chunks = list(adapter.stream_pcm16("Hello."))

    assert captured == {
        "device": "cpu",
        "nano": True,
        "voice_path": str(voice),
        "text": "Hello.",
    }
    assert b"".join(chunks) == np.array([8191, -8191], dtype=np.int16).tobytes()


def test_chatterbox_torch_adapter_supports_older_from_pretrained_api(
    tmp_path: Path,
    monkeypatch,
) -> None:
    captured: dict = {}

    class FakeModel:
        sr = 24_000

        def prepare_conditionals(self, voice_path: str) -> None:
            captured["voice_path"] = voice_path

        def generate(self, text: str):
            return np.array([[0.5]], dtype=np.float32)

    class LegacyChatterbox:
        @classmethod
        def from_pretrained(cls, *, device: str):
            captured["device"] = device
            return FakeModel()

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "chatterbox", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "chatterbox.tts_turbo",
        SimpleNamespace(ChatterboxTurboTTS=LegacyChatterbox),
    )
    voice = tmp_path / "voice.wav"
    voice.write_bytes(b"voice")
    adapter = ChatterboxTTS(voice, device="cpu")

    chunks = list(adapter.stream_pcm16("Hello."))

    assert captured == {"device": "cpu", "voice_path": str(voice)}
    assert chunks == [np.array([16383], dtype=np.int16).tobytes()]
