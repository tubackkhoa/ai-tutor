import asyncio
import wave
from pathlib import Path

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
