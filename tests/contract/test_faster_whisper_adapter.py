import sys
from pathlib import Path
from types import SimpleNamespace

from tutor.adapters.stt.faster_whisper import FasterWhisperSTT


def test_faster_whisper_uses_portable_model_options(
    tmp_path: Path,
    monkeypatch,
) -> None:
    captured: dict = {}

    class FakeModel:
        def transcribe(self, audio: str, **options):
            captured.update(audio=audio, options=options)
            return (
                iter(
                    [
                        SimpleNamespace(text=" Xin chào "),
                        SimpleNamespace(text="DORA."),
                    ]
                ),
                SimpleNamespace(language="vi"),
            )

    def load_model(model_id: str, *, device: str, compute_type: str):
        captured.update(
            model_id=model_id,
            device=device,
            compute_type=compute_type,
        )
        return FakeModel()

    monkeypatch.setitem(
        sys.modules,
        "faster_whisper",
        SimpleNamespace(WhisperModel=load_model),
    )
    adapter = FasterWhisperSTT(
        "large-v3-turbo",
        device="cpu",
        compute_type="int8",
        language="vi",
        hotwords=("DORA",),
    )

    transcript = adapter.transcribe(tmp_path / "input.wav")

    assert transcript == "Xin chào DORA."
    assert captured["model_id"] == "large-v3-turbo"
    assert captured["device"] == "cpu"
    assert captured["compute_type"] == "int8"
    assert captured["options"]["language"] == "vi"
    assert captured["options"]["initial_prompt"] == "DORA"
    assert captured["options"]["beam_size"] == 5
