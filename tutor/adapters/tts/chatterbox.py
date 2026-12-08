from __future__ import annotations

import inspect
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any


class ChatterboxTTS:
    """Lazy cross-platform Chatterbox adapter producing PCM16."""

    def __init__(self, voice_audio: Path, *, device: str = "auto") -> None:
        self._voice_audio = voice_audio
        self._requested_device = device
        self._device: str | None = None
        self._model: Any | None = None
        self._load_lock = threading.Lock()
        self._generation_lock = threading.Lock()

    @property
    def name(self) -> str:
        return "Chatterbox (PyTorch)"

    @property
    def sample_rate(self) -> int:
        return int(self._get_model().sr)

    def warmup(self) -> None:
        self._get_model()

    def stream_pcm16(self, text: str) -> Iterator[bytes]:
        import numpy as np

        with self._generation_lock:
            model = self._get_model()
            audio = model.generate(text)
            if hasattr(audio, "detach"):
                audio = audio.detach().cpu().float().numpy()
            samples = np.asarray(audio, dtype=np.float32).reshape(-1)
            if samples.size == 0:
                return

            samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
            samples = np.clip(samples, -1.0, 1.0)
            pcm = (samples * 32767).astype(np.int16)
            chunk_samples = max(1, self.sample_rate // 10)
            for start in range(0, pcm.size, chunk_samples):
                yield pcm[start : start + chunk_samples].tobytes()

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model

        with self._load_lock:
            if self._model is None:
                if not self._voice_audio.exists():
                    raise RuntimeError(f"Missing reference voice: {self._voice_audio}")

                try:
                    from chatterbox.tts_turbo import ChatterboxTurboTTS
                except ModuleNotFoundError as exc:
                    raise RuntimeError(
                        "Portable TTS requires 'chatterbox-tts'. "
                        "Create a clean environment without 'chatterbox-mlx'."
                    ) from exc

                options: dict[str, object] = {"device": self._resolve_device()}
                parameters = inspect.signature(
                    ChatterboxTurboTTS.from_pretrained
                ).parameters
                if "nano" in parameters:
                    options["nano"] = True
                model = ChatterboxTurboTTS.from_pretrained(**options)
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
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self._device = "mps"
        else:
            self._device = "cpu"
        return self._device
