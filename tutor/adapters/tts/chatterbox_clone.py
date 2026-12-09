from __future__ import annotations

import inspect
import logging
import os
import threading
import wave
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from tutor.domain.speech_text import clean_for_tts

MAX_REFERENCE_SECONDS = 30
logger = logging.getLogger(__name__)


class ChatterboxClonedTTS:
    """Optional Chatterbox zero-shot cloned TTS."""

    def __init__(
        self,
        *,
        voice_audio: Path,
        device: str = "cpu",
    ) -> None:
        self._voice_audio = voice_audio
        self.model_path = voice_audio
        self._requested_device = device
        self._device: str | None = None
        self._model: Any | None = None
        self._load_lock = threading.Lock()
        self._generation_lock = threading.Lock()

    @property
    def name(self) -> str:
        return "Chatterbox Cloned Voice"

    @property
    def sample_rate(self) -> int:
        return int(self._get_model().sr)

    def warmup(self) -> None:
        self._get_model()

    def stream_pcm16(self, text: str) -> Iterator[bytes]:
        text = clean_for_tts(text)
        if not text:
            return

        with self._generation_lock:
            audio = self._get_model().generate(text)
            if hasattr(audio, "detach"):
                audio = audio.detach().cpu().float().numpy()
            samples = np.asarray(audio, dtype=np.float32).reshape(-1)
            if samples.size == 0:
                return

            samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
            pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
            chunk_samples = max(1, self.sample_rate // 10)
            for start in range(0, pcm.size, chunk_samples):
                yield pcm[start : start + chunk_samples].tobytes()

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model

        with self._load_lock:
            if self._model is None:
                _validate_reference(self._voice_audio)
                model_class = _load_model_class()
                options: dict[str, object] = {
                    "device": self._resolve_device(),
                }
                if "nano" in inspect.signature(model_class.from_pretrained).parameters:
                    options["nano"] = True
                model = model_class.from_pretrained(**options)
                _prepare_conditionals_float32(model, self._voice_audio)
                self._model = model
        return self._model

    def _resolve_device(self) -> str:
        if self._device is not None:
            return self._device
        if self._requested_device != "auto":
            self._device = self._requested_device
            return self._device

        import torch

        if torch.cuda.is_available():
            self._device = "cuda"
        else:
            self._device = "cpu"
        return self._device


def _load_model_class() -> Any:
    os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
    _ensure_watermarker()
    try:
        from chatterbox.tts_turbo import ChatterboxTurboTTS

        return ChatterboxTurboTTS
    except ModuleNotFoundError:
        try:
            from chatterbox.tts import ChatterboxTTS
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Cloned TTS requires the optional 'chatterbox-tts' package."
            ) from exc
        return ChatterboxTTS


def _ensure_watermarker() -> None:
    import perth

    if perth.PerthImplicitWatermarker is not None:
        return
    logger.warning(
        "Perth implicit watermarker is unavailable; using in-memory dummy "
        "watermarking for local Chatterbox TTS."
    )
    perth.PerthImplicitWatermarker = perth.DummyWatermarker


def _validate_reference(path: Path) -> None:
    if not path.exists():
        raise RuntimeError(f"Missing cloned-voice reference: {path}")
    if path.suffix.lower() != ".wav":
        return

    with wave.open(str(path), "rb") as reference:
        duration = reference.getnframes() / reference.getframerate()
    if duration > MAX_REFERENCE_SECONDS:
        raise RuntimeError(
            f"Voice reference is {duration:.1f}s; prepare a clean "
            f"{MAX_REFERENCE_SECONDS}s-or-shorter clip first."
        )


def _prepare_conditionals_float32(model: Any, voice_audio: Path) -> None:
    """Normalize newer librosa output to the float32 Chatterbox expects."""
    import librosa

    original_load = librosa.load
    original_resample = librosa.resample

    def load_float32(*args: Any, **kwargs: Any) -> tuple[np.ndarray, int]:
        audio, sample_rate = original_load(*args, **kwargs)
        return np.asarray(audio, dtype=np.float32), sample_rate

    def resample_float32(*args: Any, **kwargs: Any) -> np.ndarray:
        return np.asarray(original_resample(*args, **kwargs), dtype=np.float32)

    librosa.load = load_float32
    librosa.resample = resample_float32
    try:
        model.prepare_conditionals(str(voice_audio))
    finally:
        librosa.load = original_load
        librosa.resample = original_resample
