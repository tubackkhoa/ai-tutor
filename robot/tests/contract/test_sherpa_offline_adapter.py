from __future__ import annotations

import asyncio
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from tutor.adapters.stt.sherpa_offline import SherpaOfflineSTT, model_paths
from tutor.config import Settings
from tutor.runtime.providers import _build_stt_provider


def _write_wav(path: Path) -> None:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16_000)
        wav_file.writeframes(b"\x00\x00" * 160)


def _touch(directory: Path, *names: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        (directory / name).touch()


def test_model_paths_prefer_int8_graphs_and_match_prefixed_names(
    tmp_path: Path,
) -> None:
    _touch(
        tmp_path,
        "cohere-encoder.int8.onnx",
        "cohere-encoder.onnx",
        "cohere-decoder.int8.onnx",
        "tokens.txt",
    )

    paths = model_paths(tmp_path, "cohere_transcribe")

    assert paths["encoder"].name == "cohere-encoder.int8.onnx"
    assert paths["decoder"].name == "cohere-decoder.int8.onnx"
    assert paths["tokens"].name == "tokens.txt"


def test_model_paths_per_family(tmp_path: Path) -> None:
    assert set(model_paths(tmp_path, "zipformer")) == {
        "encoder",
        "decoder",
        "joiner",
        "tokens",
    }
    assert set(model_paths(tmp_path, "nemo_transducer")) == {
        "encoder",
        "decoder",
        "joiner",
        "tokens",
    }
    assert set(model_paths(tmp_path, "qwen3_asr")) == {
        "encoder",
        "decoder",
        "conv_frontend",
        "tokenizer",
    }


def test_llm_decoder_models_report_no_confidence(tmp_path: Path) -> None:
    class FakeStream:
        result = SimpleNamespace(text="I like to play toys.", ys_log_probs=[])

        def accept_waveform(self, sample_rate: int, audio) -> None:
            pass

    class FakeRecognizer:
        def create_stream(self):
            return FakeStream()

        def decode_stream(self, stream) -> None:
            pass

    wav_path = tmp_path / "speech.wav"
    _write_wav(wav_path)
    adapter = SherpaOfflineSTT(
        tmp_path,
        kind="qwen3_asr",
        language="en",
        recognizer_factory=lambda *_: FakeRecognizer(),
    )

    result = asyncio.run(adapter.transcribe_scored(wav_path))

    assert (result.text, result.language, result.confidence) == (
        "I like to play toys.",
        "en",
        None,
    )


def test_missing_files_name_the_model_family(tmp_path: Path) -> None:
    adapter = SherpaOfflineSTT(tmp_path, kind="nemo_transducer", language="en")
    with pytest.raises(Exception, match="nemo_transducer model files"):
        adapter.warmup()


def test_unknown_kind_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown sherpa-onnx model kind"):
        SherpaOfflineSTT(tmp_path, kind="whisper")


@pytest.mark.parametrize(
    ("engine", "kind"),
    [
        ("sherpa_zipformer", "zipformer"),
        ("sherpa_parakeet", "nemo_transducer"),
        ("sherpa_qwen3", "qwen3_asr"),
        ("sherpa_cohere", "cohere_transcribe"),
    ],
)
def test_engine_setting_selects_the_model_family_and_language(
    tmp_path: Path, engine: str, kind: str
) -> None:
    settings = Settings.from_env(
        root=Path(__file__).parents[3],
        env={"STT_ENGINE_EN": engine, "MEMORY_DB": str(tmp_path / "m.db")},
    )

    stt = _build_stt_provider(
        settings.stt_engine_en, tmp_path, language="en", settings=settings
    )

    assert isinstance(stt, SherpaOfflineSTT)
    assert (stt._kind, stt._language) == (kind, "en")


def test_split_at_pauses_cuts_long_audio_in_its_quietest_frame() -> None:
    import numpy as np

    from tutor.adapters.stt.sherpa_offline import split_at_pauses

    rate = 16_000
    speech = np.full(25 * rate, 0.5, dtype=np.float32)
    pause_at = int(8.5 * rate)
    speech[pause_at : pause_at + rate // 10] = 0.0

    chunks = split_at_pauses(speech, 10.0)

    assert abs(len(chunks[0]) - (pause_at + rate // 40)) <= rate // 20
    assert all(len(chunk) <= 10 * rate for chunk in chunks)
    assert sum(len(chunk) for chunk in chunks) == len(speech)
    assert split_at_pauses(speech, 0.0) == [speech]
    assert len(split_at_pauses(speech[: 9 * rate], 10.0)) == 1


def test_long_turn_is_decoded_in_pieces_and_joined(tmp_path: Path) -> None:
    decoded: list[int] = []

    class FakeStream:
        def __init__(self) -> None:
            self.samples = 0

        def accept_waveform(self, sample_rate: int, waveform) -> None:
            self.samples = len(waveform)

        @property
        def result(self) -> SimpleNamespace:
            return SimpleNamespace(
                text=f"part{len(decoded)}", ys_log_probs=[-0.1 * len(decoded)]
            )

    class FakeRecognizer:
        def create_stream(self) -> FakeStream:
            return FakeStream()

        def decode_stream(self, stream: FakeStream) -> None:
            decoded.append(stream.samples)

    wav_path = tmp_path / "long.wav"
    with wave.open(str(wav_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16_000)
        wav_file.writeframes(b"\x10\x00" * 16_000 * 12)

    adapter = SherpaOfflineSTT(
        tmp_path,
        kind="zipformer",
        max_chunk_seconds=5.0,
        recognizer_factory=lambda *_: FakeRecognizer(),
    )
    result = asyncio.run(adapter.transcribe_scored(wav_path))

    assert len(decoded) == 3
    assert all(samples <= 5 * 16_000 for samples in decoded)
    assert result.text == "part1 part2 part3"
    assert result.confidence == pytest.approx(-0.2)


def test_stt_chunk_seconds_setting_is_validated() -> None:
    root = Path(__file__).parents[3]

    assert Settings.from_env(root=root, env={}).stt_max_chunk_seconds == 20.0
    assert (
        Settings.from_env(
            root=root, env={"STT_MAX_CHUNK_SECONDS": "0"}
        ).stt_max_chunk_seconds
        == 0.0
    )
    with pytest.raises(ValueError, match="STT_MAX_CHUNK_SECONDS"):
        Settings.from_env(root=root, env={"STT_MAX_CHUNK_SECONDS": "2"})
