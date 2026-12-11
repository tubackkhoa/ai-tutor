from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from tutor.adapters.stt.wav import read_16khz_pcm16
from tutor.ports.errors import ProviderUnavailableError


class SherpaZipformerSTT:
    """Offline Vietnamese Zipformer transducer through sherpa-onnx."""

    def __init__(
        self,
        model_dir: Path,
        *,
        num_threads: int = 2,
        recognizer_factory: Callable[[Path, int], Any] | None = None,
    ) -> None:
        self._model_dir = model_dir
        self._num_threads = num_threads
        self._recognizer_factory = recognizer_factory
        self._recognizer: Any | None = None
        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()

    def warmup(self) -> None:
        self._get_recognizer()

    async def transcribe(self, wav_path: Path) -> str:
        audio = await asyncio.to_thread(read_16khz_pcm16, wav_path)
        waveform = np.frombuffer(audio, dtype="<i2").astype(np.float32) / 32768.0
        recognizer = self._recognizer or await asyncio.to_thread(self._get_recognizer)

        def decode() -> str:
            with self._inference_lock:
                stream = recognizer.create_stream()
                stream.accept_waveform(16_000, waveform)
                recognizer.decode_stream(stream)
                return str(stream.result.text).strip()

        text = await asyncio.to_thread(decode)
        if text.isupper():
            text = text.capitalize()
        return text

    def _get_recognizer(self) -> Any:
        if self._recognizer is not None:
            return self._recognizer

        with self._load_lock:
            if self._recognizer is None:
                if self._recognizer_factory is not None:
                    self._recognizer = self._recognizer_factory(
                        self._model_dir,
                        self._num_threads,
                    )
                else:
                    self._recognizer = self._create_recognizer()
        return self._recognizer

    def _create_recognizer(self) -> Any:
        paths = _model_paths(self._model_dir)
        missing = [str(path) for path in paths.values() if not path.exists()]
        if missing:
            raise ProviderUnavailableError(
                "Missing sherpa-onnx Vietnamese model files: " + ", ".join(missing)
            )

        import sherpa_onnx

        return sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(paths["encoder"]),
            decoder=str(paths["decoder"]),
            joiner=str(paths["joiner"]),
            tokens=str(paths["tokens"]),
            num_threads=self._num_threads,
            sample_rate=16_000,
            feature_dim=80,
            decoding_method="greedy_search",
            provider="cpu",
        )


def _model_paths(model_dir: Path) -> dict[str, Path]:
    return {
        "encoder": model_dir / "encoder.int8.onnx",
        "decoder": model_dir / "decoder.onnx",
        "joiner": model_dir / "joiner.int8.onnx",
        "tokens": model_dir / "tokens.txt",
    }
