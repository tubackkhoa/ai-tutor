from __future__ import annotations

import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any


class ChatterboxTTS:
    """Lazy Chatterbox Nano MLX adapter producing little-endian PCM16."""

    def __init__(self, voice_audio: Path) -> None:
        self._voice_audio = voice_audio
        self._model: Any | None = None
        self._load_lock = threading.Lock()
        self._generation_lock = threading.Lock()

    @property
    def name(self) -> str:
        return "Chatterbox Nano MLX"

    @property
    def sample_rate(self) -> int:
        return int(self._get_model().sr)

    def warmup(self) -> None:
        self._get_model()

    def stream_pcm16(self, text: str) -> Iterator[bytes]:
        import numpy as np

        with self._generation_lock:
            model = self._get_model()
            for chunk in model.generate_stream(
                text,
                seed=0,
                watermark=False,
            ):
                audio = np.asarray(chunk, dtype=np.float32).squeeze()
                if audio.size == 0:
                    continue

                audio = np.clip(audio, -1.0, 1.0)
                yield (audio * 32767).astype(np.int16).tobytes()

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model

        with self._load_lock:
            if self._model is None:
                if not self._voice_audio.exists():
                    raise RuntimeError(f"Missing reference voice: {self._voice_audio}")

                from chatterbox.tts_turbo_mlx import ChatterboxTurboMLX

                model = ChatterboxTurboMLX.from_pretrained(nano=True)
                model.prepare_conditionals(str(self._voice_audio))
                self._model = model

        return self._model
