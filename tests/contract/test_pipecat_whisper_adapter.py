import asyncio
import wave
from pathlib import Path

import pytest
from pipecat.frames.frames import ErrorFrame, TranscriptionFrame

from tutor.adapters.stt.pipecat_whisper import PipecatWhisperSTT
from tutor.ports.errors import ProviderUnavailableError


def _write_wav(path: Path, samples: int = 160) -> None:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16_000)
        wav_file.writeframes(b"\x00\x00" * samples)


def test_pipecat_whisper_transcribes_raw_16khz_pcm(tmp_path: Path) -> None:
    received: list[bytes] = []

    class FakeService:
        async def run_stt(self, audio: bytes):
            received.append(audio)
            yield TranscriptionFrame(
                "Xin chào DORA.",
                "user",
                "2026-01-01T00:00:00Z",
                None,
            )

    wav_path = tmp_path / "speech.wav"
    _write_wav(wav_path)
    adapter = PipecatWhisperSTT(
        tmp_path / "model",
        service_factory=FakeService,
    )

    assert asyncio.run(adapter.transcribe(wav_path)) == "Xin chào DORA."
    assert received == [b"\x00\x00" * 160]


def test_pipecat_whisper_surfaces_service_errors(tmp_path: Path) -> None:
    class FakeService:
        async def run_stt(self, audio: bytes):
            if audio:
                yield ErrorFrame("model failed")

    wav_path = tmp_path / "speech.wav"
    _write_wav(wav_path)
    adapter = PipecatWhisperSTT(
        tmp_path / "model",
        service_factory=FakeService,
    )

    try:
        asyncio.run(adapter.transcribe(wav_path))
    except ProviderUnavailableError as exc:
        assert "model failed" in str(exc)
    else:
        raise AssertionError("Expected ProviderUnavailableError")


BASE_EN = Path(__file__).parents[2] / "models" / "faster-whisper" / "base.en"


@pytest.mark.skipif(not BASE_EN.exists(), reason="local base.en model not installed")
def test_whisper_biases_toward_dora_without_an_echo_prone_prompt() -> None:
    service = PipecatWhisperSTT(BASE_EN, language="en")._create_service()

    # A sentence prompt was returned as the transcript on short child speech.
    assert service._settings.initial_prompt in (None, "")
    assert service._settings.hotwords == "DORA"


def test_whisper_scored_transcript_keeps_avg_logprob_and_no_speech_filter(
    tmp_path: Path,
) -> None:
    from types import SimpleNamespace

    calls: list[dict[str, object]] = []

    class FakeModel:
        def transcribe(self, audio, **kwargs):
            calls.append(kwargs)
            segments = [
                SimpleNamespace(text=" I like ", avg_logprob=-0.2, no_speech_prob=0.1),
                SimpleNamespace(text=" toys. ", avg_logprob=-0.6, no_speech_prob=0.1),
                SimpleNamespace(text=" you ", avg_logprob=-0.1, no_speech_prob=0.9),
            ]
            return iter(segments), None

    class FakeService:
        _model = FakeModel()

    wav_path = tmp_path / "speech.wav"
    _write_wav(wav_path)
    adapter = PipecatWhisperSTT(tmp_path, language="en", service_factory=FakeService)

    result = asyncio.run(adapter.transcribe_scored(wav_path))

    assert (result.text, result.language) == ("I like toys.", "en")
    # Weighted by text length: (6 * -0.2 + 5 * -0.6) / 11.
    assert result.confidence == pytest.approx((6 * -0.2 + 5 * -0.6) / 11)
    assert calls == [{"language": "en", "hotwords": "DORA"}]
