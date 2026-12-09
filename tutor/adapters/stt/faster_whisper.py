from __future__ import annotations

import threading
import wave
from pathlib import Path
from typing import Any

import numpy as np


class FasterWhisperSTT:
    """CTranslate2 Whisper adapter for ARM64 CPU inference."""

    def __init__(
        self,
        model_path: Path,
        *,
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 3,
        language: str = "auto",
        beam_size: int = 5,
    ) -> None:
        self._model_path = model_path
        self._device = device
        self._compute_type = compute_type
        self._cpu_threads = cpu_threads
        self._language = None if language == "auto" else language
        self._beam_size = beam_size
        self._model: Any | None = None
        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()

    def warmup(self) -> None:
        with self._inference_lock:
            self._get_model()

    def transcribe(self, wav_path: Path) -> str:
        audio = _read_16khz_mono(wav_path)
        with self._inference_lock:
            segments, _ = self._get_model().transcribe(
                audio,
                language=self._language,
                task="transcribe",
                beam_size=self._beam_size,
                temperature=0.0,
                repetition_penalty=1.1,
                no_repeat_ngram_size=3,
                condition_on_previous_text=False,
                vad_filter=False,
                without_timestamps=True,
            )
            text = " ".join(segment.text.strip() for segment in segments)
        return text.strip()

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model

        with self._load_lock:
            if self._model is None:
                if not self._model_path.exists():
                    raise RuntimeError(
                        f"Missing faster-whisper model: {self._model_path}"
                    )

                from faster_whisper import WhisperModel

                self._model = WhisperModel(
                    str(self._model_path),
                    device=self._device,
                    compute_type=self._compute_type,
                    cpu_threads=self._cpu_threads,
                )
        return self._model


def _read_16khz_mono(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wav_file:
        if (
            wav_file.getnchannels() != 1
            or wav_file.getsampwidth() != 2
            or wav_file.getframerate() != 16_000
        ):
            raise ValueError("faster-whisper requires 16 kHz mono PCM16 WAV.")
        samples = np.frombuffer(
            wav_file.readframes(wav_file.getnframes()),
            dtype="<i2",
        )
    return samples.astype(np.float32) / 32768.0
