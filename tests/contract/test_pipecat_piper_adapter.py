import asyncio
import json
from pathlib import Path

import pytest
from pipecat.frames.frames import ErrorFrame, TTSAudioRawFrame

from tutor.adapters.tts.pipecat_piper import PipecatPiperTTS


def _voice(tmp_path: Path, name: str, sample_rate: int = 22_050) -> Path:
    path = tmp_path / f"{name}.onnx"
    path.write_bytes(b"voice")
    path.with_suffix(".onnx.json").write_text(
        json.dumps({"audio": {"sample_rate": sample_rate}}),
        encoding="utf-8",
    )
    return path


async def _collect(adapter: PipecatPiperTTS, text: str) -> list[bytes]:
    return [chunk async for chunk in adapter.stream_pcm16(text)]


def test_pipecat_piper_routes_english_and_vietnamese_voices(
    tmp_path: Path,
) -> None:
    called: list[str] = []

    class FakeService:
        async def run_tts(self, text: str, context_id: str):
            yield TTSAudioRawFrame(
                text.encode(),
                22_050,
                1,
                context_id=context_id,
            )

    def factory(language: str, path: Path, sample_rate: int) -> FakeService:
        called.append(language)
        assert path.exists()
        assert sample_rate == 22_050
        return FakeService()

    adapter = PipecatPiperTTS(
        voices={
            "en": _voice(tmp_path, "en_US-lessac-high"),
            "vi": _voice(tmp_path, "vi_VN-vais1000-medium"),
        },
        service_factory=factory,
    )

    assert asyncio.run(_collect(adapter, "Hello there.")) == [b"Hello there."]
    assert asyncio.run(_collect(adapter, "Xin chào bạn.")) == ["Xin chào bạn.".encode()]
    assert called == ["en", "vi"]


def test_single_voice_piper_reads_other_language_text_with_its_voice(
    tmp_path: Path,
) -> None:
    called: list[str] = []

    class FakeService:
        async def run_tts(self, text: str, context_id: str):
            yield TTSAudioRawFrame(text.encode(), 22_050, 1, context_id=context_id)

    def factory(language: str, path: Path, sample_rate: int) -> FakeService:
        called.append(language)
        return FakeService()

    adapter = PipecatPiperTTS(
        voices={"vi": _voice(tmp_path, "vi_VN-vais1000-medium")},
        service_factory=factory,
    )

    adapter.warmup()
    assert asyncio.run(_collect(adapter, "Hello there.")) == [b"Hello there."]
    assert called == ["vi"]


def test_pipecat_piper_surfaces_service_errors(tmp_path: Path) -> None:
    class FakeService:
        async def run_tts(self, text: str, context_id: str):
            yield ErrorFrame("voice failed")

    adapter = PipecatPiperTTS(
        voices={
            "en": _voice(tmp_path, "en_US-lessac-high"),
            "vi": _voice(tmp_path, "vi_VN-vais1000-medium"),
        },
        service_factory=lambda *_: FakeService(),
    )

    with pytest.raises(Exception, match="voice failed"):
        asyncio.run(_collect(adapter, "Hello."))


def test_pipecat_piper_requires_one_stream_sample_rate(tmp_path: Path) -> None:
    adapter = PipecatPiperTTS(
        voices={
            "en": _voice(tmp_path, "en_US-lessac-high", 22_050),
            "vi": _voice(tmp_path, "vi_VN-vais1000-medium", 24_000),
        }
    )

    with pytest.raises(ValueError, match="share one output sample rate"):
        _ = adapter.sample_rate


def test_speaker_is_resolved_by_name_or_index(tmp_path: Path) -> None:
    from tutor.adapters.tts.pipecat_piper import speaker_index

    voice = tmp_path / "en_GB-vctk-medium.onnx"
    voice.write_bytes(b"voice")
    voice.with_suffix(".onnx.json").write_text(
        json.dumps(
            {
                "audio": {"sample_rate": 22_050},
                "num_speakers": 3,
                "speaker_id_map": {"p225": 0, "p270": 2},
            }
        ),
        encoding="utf-8",
    )

    assert speaker_index(voice, "p270") == 2
    assert speaker_index(voice, "1") == 1
    with pytest.raises(ValueError, match="p999"):
        speaker_index(voice, "p999")
    with pytest.raises(ValueError, match="3 speaker"):
        speaker_index(voice, "7")
