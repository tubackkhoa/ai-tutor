from __future__ import annotations

import wave
from pathlib import Path


class PyAVAudioProcessor:
    """Decode and resample audio in-process using libav through PyAV."""

    def prepare(
        self,
        audio_bytes: bytes,
        suffix: str,
        workdir: Path,
    ) -> Path:
        source = workdir / f"input{suffix}"
        destination = workdir / "converted.wav"
        source.write_bytes(audio_bytes)

        if suffix.lower() == ".wav" and self._is_wav_16k_mono(source):
            return source

        try:
            self._convert(source, destination)
        except Exception as exc:
            raise ValueError(f"Could not decode audio input: {exc}") from exc
        return destination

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
        import av

        with av.open(str(source)) as container:
            audio_stream = next(
                (stream for stream in container.streams if stream.type == "audio"),
                None,
            )
            if audio_stream is None:
                raise ValueError("Audio input contains no audio stream")

            resampler = av.AudioResampler(
                format="s16",
                layout="mono",
                rate=16_000,
            )
            with wave.open(str(destination), "wb") as output:
                output.setnchannels(1)
                output.setsampwidth(2)
                output.setframerate(16_000)

                for frame in container.decode(audio_stream):
                    _write_resampled(output, resampler.resample(frame))
                _write_resampled(output, resampler.resample(None))


def _write_resampled(output: wave.Wave_write, frames: list[object]) -> None:
    for frame in frames:
        output.writeframes(frame.to_ndarray().tobytes())
