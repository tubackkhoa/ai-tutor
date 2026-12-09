import wave
from pathlib import Path

from tutor.adapters.audio.ffmpeg import FFmpegAudioProcessor
from tutor.adapters.audio.pyav import PyAVAudioProcessor


def _wav_bytes(
    path: Path,
    *,
    sample_rate: int = 16_000,
    frames: int = 16,
) -> bytes:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"\x00\x00" * frames)
    return path.read_bytes()


def test_16khz_mono_pcm_wav_uses_fast_path(tmp_path: Path) -> None:
    audio = _wav_bytes(tmp_path / "browser.wav")

    result = FFmpegAudioProcessor().prepare(audio, ".wav", tmp_path)

    assert result == tmp_path / "input.wav"
    assert result.read_bytes() == audio


def test_pyav_fast_path_avoids_decoding(tmp_path: Path) -> None:
    audio = _wav_bytes(tmp_path / "browser.wav")

    result = PyAVAudioProcessor().prepare(audio, ".wav", tmp_path)

    assert result == tmp_path / "input.wav"
    assert result.read_bytes() == audio


def test_pyav_resamples_wav_in_process(tmp_path: Path) -> None:
    audio = _wav_bytes(
        tmp_path / "browser-8k.wav",
        sample_rate=8_000,
        frames=1_600,
    )

    result = PyAVAudioProcessor().prepare(audio, ".wav", tmp_path)

    with wave.open(str(result), "rb") as converted:
        assert converted.getnchannels() == 1
        assert converted.getsampwidth() == 2
        assert converted.getframerate() == 16_000
        assert 3_190 <= converted.getnframes() <= 3_210


def test_ffmpeg_fallback_uses_a_separate_output_for_nonstandard_wav(
    tmp_path: Path,
) -> None:
    audio = _wav_bytes(
        tmp_path / "browser-8k.wav",
        sample_rate=8_000,
        frames=1_600,
    )

    result = FFmpegAudioProcessor().prepare(audio, ".wav", tmp_path)

    assert result == tmp_path / "converted.wav"
    with wave.open(str(result), "rb") as converted:
        assert converted.getframerate() == 16_000
