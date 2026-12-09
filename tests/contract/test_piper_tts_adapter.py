import sys
from pathlib import Path
from types import SimpleNamespace

from tutor.adapters.tts.piper import PiperTTS


def test_piper_tts_uses_english_voice_only(
    tmp_path: Path,
    monkeypatch,
) -> None:
    loaded: list[str] = []

    class FakeVoice:
        config = SimpleNamespace(sample_rate=22_050)

        def __init__(self, path: str):
            self.path = path

        def synthesize(self, text: str):
            yield SimpleNamespace(
                audio_int16_bytes=f"{Path(self.path).stem}:{text}".encode()
            )

    class FakePiperVoice:
        @classmethod
        def load(cls, path: str):
            loaded.append(path)
            return FakeVoice(path)

    monkeypatch.setitem(
        sys.modules,
        "piper",
        SimpleNamespace(PiperVoice=FakePiperVoice),
    )
    english = tmp_path / "en_US-lessac-medium.onnx"
    english.write_bytes(b"en")
    adapter = PiperTTS(english_voice=english)

    assert adapter.sample_rate == 22_050
    assert list(adapter.stream_pcm16("Hello.")) == [b"en_US-lessac-medium:Hello."]
    assert list(adapter.stream_pcm16("Xin chào, tôi khỏe.")) == []
    assert loaded == [str(english)]
