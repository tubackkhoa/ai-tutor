from __future__ import annotations

import subprocess
import wave
from pathlib import Path


class FFmpegAudioProcessor:
    """Prepare browser audio as 16 kHz mono PCM16 WAV for STT."""

    def prepare(
        self,
        audio_bytes: bytes,
        suffix: str,
        workdir: Path,
    ) -> Path:
        source = workdir / f"input{suffix}"
        wav_path = workdir / "converted.wav"
        source.write_bytes(audio_bytes)

        if suffix.lower() == ".wav" and self._is_wav_16k_mono(source):
            return source

        self._convert(source, wav_path)
        return wav_path

    @staticmethod
    def _is_wav_16k_mono(path: Path) -> bool:
        try:
            with wave.open(str(path), "rb") as wav_file:
                return (
                    wav_file.getnchannels() == 1
                    and wav_file.getsampwidth() == 2
                    and wav_file.getframerate() == 16_000
                )
        except (OSError, EOFError, wave.Error):
            return False

    @staticmethod
    def _convert(source: Path, destination: Path) -> None:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(source),
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                str(destination),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
