from __future__ import annotations

import inspect
import threading
import wave
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from tutor.domain.speech_text import clean_for_tts

MAX_REFERENCE_SECONDS = 30


class ChatterboxClonedTTS:
    """Optional Chatterbox zero-shot cloned TTS."""

    def __init__(
        self,
        *,
        voice_audio: Path,
        device: str = "cpu",
    ) -> None:
        self._voice_audio = voice_audio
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
                model.prepare_conditionals(str(self._voice_audio))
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
