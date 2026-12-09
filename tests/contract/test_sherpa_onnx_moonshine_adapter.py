import sys
import wave
from pathlib import Path
from types import SimpleNamespace

from tutor.adapters.stt.sherpa_onnx_moonshine import SherpaOnnxMoonshineSTT


def _write_model_files(model_dir: Path) -> None:
    model_dir.mkdir()
    for name in (
        "preprocess.onnx",
        "encode.int8.onnx",
        "uncached_decode.int8.onnx",
        "cached_decode.int8.onnx",
        "tokens.txt",
    ):
        (model_dir / name).write_bytes(b"model")


def _write_wav(path: Path) -> None:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16_000)
        wav_file.writeframes(b"\x00\x00" * 160)


def test_sherpa_moonshine_uses_model_directory_and_returns_transcript(
    tmp_path: Path,
    monkeypatch,
) -> None:
    captured: dict = {}

    class FakeStream:
        def __init__(self) -> None:
            self.result = SimpleNamespace(text=" Hi, how are you? ")
            self.audio = None

        def accept_waveform(self, sample_rate: int, audio) -> None:
            captured["sample_rate"] = sample_rate
            self.audio = audio

    class FakeRecognizer:
        @classmethod
        def from_moonshine(cls, **options):
            captured["options"] = options
            return cls()

        def create_stream(self):
            return FakeStream()

        def decode_stream(self, stream) -> None:
            captured["audio_shape"] = stream.audio.shape

    monkeypatch.setitem(
        sys.modules,
        "sherpa_onnx",
        SimpleNamespace(OfflineRecognizer=FakeRecognizer),
    )
    model_dir = tmp_path / "moonshine"
    _write_model_files(model_dir)
    wav_path = tmp_path / "input.wav"
    _write_wav(wav_path)
    adapter = SherpaOnnxMoonshineSTT(model_dir, num_threads=2)

    assert adapter.transcribe(wav_path) == "Hi, how are you?"
    assert captured["sample_rate"] == 16_000
    assert captured["audio_shape"] == (160,)
    assert captured["options"] == {
        "preprocessor": str(model_dir / "preprocess.onnx"),
        "encoder": str(model_dir / "encode.int8.onnx"),
        "uncached_decoder": str(model_dir / "uncached_decode.int8.onnx"),
        "cached_decoder": str(model_dir / "cached_decode.int8.onnx"),
        "tokens": str(model_dir / "tokens.txt"),
        "num_threads": 2,
        "decoding_method": "greedy_search",
    }


def test_sherpa_moonshine_reports_missing_model_files(tmp_path: Path) -> None:
    adapter = SherpaOnnxMoonshineSTT(tmp_path / "missing")

    try:
        adapter.warmup()
    except RuntimeError as exc:
        assert "Missing sherpa-onnx Moonshine model files" in str(exc)
    else:
        raise AssertionError("warmup should reject an incomplete model directory")
