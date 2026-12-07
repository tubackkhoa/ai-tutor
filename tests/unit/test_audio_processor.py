import wave
from pathlib import Path

from tutor.adapters.audio.ffmpeg import FFmpegAudioProcessor


def _wav_bytes(path: Path, *, sample_rate: int = 16_000) -> bytes:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"\x00\x00" * 16)
    return path.read_bytes()


def test_16khz_mono_pcm_wav_uses_fast_path(tmp_path: Path) -> None:
    audio = _wav_bytes(tmp_path / "browser.wav")

    result = FFmpegAudioProcessor().prepare(audio, ".wav", tmp_path)

    assert result == tmp_path / "input.wav"
    assert result.read_bytes() == audio
