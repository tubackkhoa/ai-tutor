import asyncio
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from tutor.adapters.stt.sherpa_zipformer import SherpaZipformerSTT


def _write_wav(path: Path, samples: int = 160) -> None:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16_000)
        wav_file.writeframes(b"\x00\x00" * samples)


def test_sherpa_zipformer_uses_local_offline_transducer(tmp_path: Path) -> None:
    captured: dict[str, object] = {}

    class FakeStream:
        result = SimpleNamespace(text=" XIN CHÀO CÁC BẠN ")

        def accept_waveform(self, sample_rate: int, audio):
            captured["sample_rate"] = sample_rate
            captured["samples"] = audio.shape

    class FakeRecognizer:
        def create_stream(self):
            return FakeStream()

        def decode_stream(self, stream):
            captured["decoded"] = stream.result.text

    def factory(model_dir: Path, num_threads: int):
        captured["model"] = (model_dir, num_threads)
        return FakeRecognizer()

    wav_path = tmp_path / "speech.wav"
    _write_wav(wav_path)
    model_dir = tmp_path / "sherpa-vi"
    adapter = SherpaZipformerSTT(
        model_dir,
        num_threads=2,
        recognizer_factory=factory,
    )

    assert asyncio.run(adapter.transcribe(wav_path)) == "Xin chào các bạn"
    assert captured["model"] == (model_dir, 2)
    assert captured["sample_rate"] == 16_000
    assert captured["samples"] == (160,)


def test_sherpa_zipformer_scores_with_mean_token_log_probability(
    tmp_path: Path,
) -> None:
    class FakeStream:
        result = SimpleNamespace(text="XIN CHÀO", ys_log_probs=[-0.1, -0.3])

        def accept_waveform(self, sample_rate: int, audio):
            pass

    class FakeRecognizer:
        def create_stream(self):
            return FakeStream()

        def decode_stream(self, stream):
            pass

    wav_path = tmp_path / "speech.wav"
    _write_wav(wav_path)
    adapter = SherpaZipformerSTT(
        tmp_path, num_threads=1, recognizer_factory=lambda *_: FakeRecognizer()
    )

    result = asyncio.run(adapter.transcribe_scored(wav_path))

    assert (result.text, result.language) == ("Xin chào", "vi")
    assert result.confidence == pytest.approx(-0.2)
