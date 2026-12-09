import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tutor.adapters.tts.sherpa_pocket import SherpaPocketTTS


def _write_model_files(model_dir: Path) -> None:
    model_dir.mkdir()
    for name in (
        "lm_flow.int8.onnx",
        "lm_main.int8.onnx",
        "encoder.onnx",
        "decoder.int8.onnx",
        "text_conditioner.onnx",
        "vocab.json",
        "token_scores.json",
    ):
        (model_dir / name).write_bytes(b"model")


def _write_reference(path: Path) -> None:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(24_000)
        samples = np.full(24_000, 3277, dtype="<i2")
        wav_file.writeframes(samples.tobytes())


def test_sherpa_pocket_uses_reference_and_retries_runaway_generation(
    tmp_path: Path,
    monkeypatch,
) -> None:
    captured: dict = {}

    class FakeGenerationConfig:
        reference_audio = None
        reference_sample_rate = 0
        num_steps = 0
        extra: dict[str, str] | None = None

    class FakeModelConfig:
        def __init__(self, **options):
            captured["model_options"] = options

    class FakePocketConfig:
        def __init__(self, **options):
            captured["pocket_options"] = options

    class FakeConfig:
        def __init__(self, **options):
            captured["config_options"] = options

        def validate(self) -> bool:
            return True

    class FakeTts:
        sample_rate = 24_000

        def __init__(self, _config) -> None:
            pass

        def generate(self, text: str, generation):
            captured.setdefault("texts", []).append(text)
            captured.setdefault("seeds", []).append(generation.extra["seed"])
            captured["reference_audio"] = np.asarray(generation.reference_audio)
            seconds = 20 if generation.extra["seed"] == "1" else 2
            return SimpleNamespace(
                samples=np.zeros(24_000 * seconds, dtype=np.float32),
                sample_rate=24_000,
            )

    monkeypatch.setitem(
        sys.modules,
        "sherpa_onnx",
        SimpleNamespace(
            OfflineTtsConfig=FakeConfig,
            OfflineTtsModelConfig=FakeModelConfig,
            OfflineTtsPocketModelConfig=FakePocketConfig,
            OfflineTts=FakeTts,
            GenerationConfig=FakeGenerationConfig,
        ),
    )
    model_dir = tmp_path / "pocket"
    _write_model_files(model_dir)
    reference = tmp_path / "reference.wav"
    _write_reference(reference)
    adapter = SherpaPocketTTS(
        model_dir=model_dir,
        voice_audio=reference,
        num_threads=2,
        num_steps=5,
    )

    assert adapter.sample_rate == 24_000
    audio = b"".join(adapter.stream_pcm16("Hello there."))
    assert len(audio) == 24_000 * 2 * 2
    assert captured["seeds"] == ["1", "3"]
    assert captured["texts"] == ["Hello there.", "Hello there."]
    assert captured["reference_audio"].shape == (24_000,)
    assert np.isclose(np.max(np.abs(captured["reference_audio"])), 0.9)
    assert captured["pocket_options"]["voice_embedding_cache_capacity"] == 1
    assert captured["model_options"]["num_threads"] == 2
    assert captured["model_options"]["provider"] == "cpu"


def test_sherpa_pocket_reports_missing_model_files(tmp_path: Path) -> None:
    adapter = SherpaPocketTTS(
        model_dir=tmp_path / "missing",
        voice_audio=tmp_path / "reference.wav",
    )

    with pytest.raises(RuntimeError, match="Missing Sherpa Pocket TTS model"):
        adapter.warmup()
