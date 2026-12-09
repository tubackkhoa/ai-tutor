import sys
import wave
from pathlib import Path
from types import SimpleNamespace

from tutor.adapters.stt.faster_whisper import FasterWhisperSTT


def test_faster_whisper_uses_bounded_multilingual_decoding(
    tmp_path: Path,
    monkeypatch,
) -> None:
    captured: dict = {}

    class FakeModel:
        def transcribe(self, audio, **options):
            captured.update(audio=audio, options=options)
            return (
                iter(
                    [
                        SimpleNamespace(text=" Hi, how "),
                        SimpleNamespace(text="are you?"),
                    ]
                ),
                SimpleNamespace(language="en"),
            )

    def load_model(model_path: str, **options):
        captured.update(model_path=model_path, model_options=options)
        return FakeModel()

    monkeypatch.setitem(
        sys.modules,
        "faster_whisper",
        SimpleNamespace(WhisperModel=load_model),
    )
    model_path = tmp_path / "base"
    model_path.mkdir()
    wav_path = tmp_path / "input.wav"
    with wave.open(str(wav_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16_000)
        wav_file.writeframes(b"\x00\x00" * 160)
    adapter = FasterWhisperSTT(
        model_path,
        language="en",
        compute_type="int8",
        cpu_threads=3,
    )

    assert adapter.transcribe(wav_path) == "Hi, how are you?"
    assert captured["model_path"] == str(model_path)
    assert captured["model_options"] == {
        "device": "cpu",
        "compute_type": "int8",
        "cpu_threads": 3,
    }
    assert captured["options"]["language"] == "en"
    assert captured["options"]["beam_size"] == 5
    assert captured["options"]["condition_on_previous_text"] is False
    assert captured["options"]["without_timestamps"] is True
    assert captured["audio"].shape == (160,)
