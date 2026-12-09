from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from tutor.adapters.stt.wav import read_16khz_mono

_MODEL_FILES = (
    "preprocess.onnx",
    "encode.int8.onnx",
    "uncached_decode.int8.onnx",
    "cached_decode.int8.onnx",
    "tokens.txt",
)


class SherpaOnnxMoonshineSTT:
    """Moonshine Tiny INT8 speech recognition through sherpa-onnx."""

    def __init__(
        self,
        model_dir: Path,
        *,
        num_threads: int = 3,
        decoding_method: str = "greedy_search",
    ) -> None:
        self._model_dir = model_dir
        self._num_threads = num_threads
        self._decoding_method = decoding_method
        self._recognizer: Any | None = None
        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()

    def warmup(self) -> None:
        with self._inference_lock:
            self._get_recognizer()

    def transcribe(self, wav_path: Path) -> str:
        audio = read_16khz_mono(wav_path)
        with self._inference_lock:
            recognizer = self._get_recognizer()
            stream = recognizer.create_stream()
            stream.accept_waveform(16_000, audio)
            recognizer.decode_stream(stream)
            return str(stream.result.text).strip()

    def _get_recognizer(self) -> Any:
        if self._recognizer is not None:
            return self._recognizer

        with self._load_lock:
            if self._recognizer is None:
                missing = [
                    name
                    for name in _MODEL_FILES
                    if not (self._model_dir / name).is_file()
                ]
                if missing:
                    raise RuntimeError(
                        "Missing sherpa-onnx Moonshine model files in "
                        f"{self._model_dir}: {', '.join(missing)}"
                    )

                import sherpa_onnx

                self._recognizer = sherpa_onnx.OfflineRecognizer.from_moonshine(
                    preprocessor=str(self._model_dir / "preprocess.onnx"),
                    encoder=str(self._model_dir / "encode.int8.onnx"),
                    uncached_decoder=str(self._model_dir / "uncached_decode.int8.onnx"),
                    cached_decoder=str(self._model_dir / "cached_decode.int8.onnx"),
                    tokens=str(self._model_dir / "tokens.txt"),
                    num_threads=self._num_threads,
                    decoding_method=self._decoding_method,
                )
        return self._recognizer
