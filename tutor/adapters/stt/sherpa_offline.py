"""Offline speech recognition through sherpa-onnx (ONNX Runtime, no PyTorch).

One adapter for every sherpa-onnx offline model family the app uses:

- ``zipformer``: icefall Zipformer transducers (Vietnamese Gipformer).
- ``nemo_transducer``: NVIDIA Parakeet TDT (English).
- ``qwen3_asr``: Qwen3-ASR, an LLM-decoder model covering English and
  Vietnamese.
- ``cohere_transcribe``: Cohere Transcribe, an LLM-decoder model covering
  14 languages including English and Vietnamese; the language is fixed per
  recognizer.

Transducers report per-token log-probabilities, which the voice transcript
gate uses; the LLM-decoder models do not (confidence is None).
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from tutor.adapters.stt.wav import read_16khz_pcm16
from tutor.ports.errors import ProviderUnavailableError
from tutor.ports.stt import ScoredTranscript

MODEL_KINDS = ("zipformer", "nemo_transducer", "qwen3_asr", "cohere_transcribe")
# STT_ENGINE_EN / STT_ENGINE_VI values served by this adapter.
ENGINE_KINDS = {
    "sherpa_zipformer": "zipformer",
    "sherpa_parakeet": "nemo_transducer",
    "sherpa_qwen3": "qwen3_asr",
    "sherpa_cohere": "cohere_transcribe",
}


class SherpaOfflineSTT:
    """Transcribe one 16 kHz WAV with a local sherpa-onnx offline model."""

    def __init__(
        self,
        model_dir: Path,
        *,
        kind: str = "zipformer",
        language: str = "vi",
        num_threads: int = 2,
        recognizer_factory: Callable[[Path, int], Any] | None = None,
    ) -> None:
        if kind not in MODEL_KINDS:
            raise ValueError(f"Unknown sherpa-onnx model kind {kind!r}")
        self._model_dir = model_dir
        self._kind = kind
        self._language = language
        self._num_threads = num_threads
        self._recognizer_factory = recognizer_factory
        self._recognizer: Any | None = None
        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()

    def warmup(self) -> None:
        self._get_recognizer()

    async def transcribe(self, wav_path: Path) -> str:
        return (await self.transcribe_scored(wav_path)).text

    async def transcribe_scored(self, wav_path: Path) -> ScoredTranscript:
        audio = await asyncio.to_thread(read_16khz_pcm16, wav_path)
        waveform = np.frombuffer(audio, dtype="<i2").astype(np.float32) / 32768.0
        recognizer = self._recognizer or await asyncio.to_thread(self._get_recognizer)

        def decode() -> tuple[str, float | None]:
            with self._inference_lock:
                stream = recognizer.create_stream()
                stream.accept_waveform(16_000, waveform)
                recognizer.decode_stream(stream)
                result = stream.result
                log_probs = list(getattr(result, "ys_log_probs", None) or ())
                confidence = float(np.mean(log_probs)) if log_probs else None
                return str(result.text).strip(), confidence

        text, confidence = await asyncio.to_thread(decode)
        if text.isupper():
            text = text.capitalize()
        return ScoredTranscript(
            text=text, language=self._language, confidence=confidence
        )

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
        paths = model_paths(self._model_dir, self._kind)
        missing = [str(path) for path in paths.values() if not path.exists()]
        if missing:
            raise ProviderUnavailableError(
                f"Missing sherpa-onnx {self._kind} model files: " + ", ".join(missing)
            )

        import sherpa_onnx

        recognizer = sherpa_onnx.OfflineRecognizer
        if self._kind == "qwen3_asr":
            return recognizer.from_qwen3_asr(
                conv_frontend=str(paths["conv_frontend"]),
                encoder=str(paths["encoder"]),
                decoder=str(paths["decoder"]),
                tokenizer=str(paths["tokenizer"]),
                num_threads=self._num_threads,
                hotwords="DORA",
            )
        if self._kind == "cohere_transcribe":
            return recognizer.from_cohere_transcribe(
                encoder=str(paths["encoder"]),
                decoder=str(paths["decoder"]),
                tokens=str(paths["tokens"]),
                num_threads=self._num_threads,
                language=self._language,
                use_punct=True,
                use_itn=True,
            )
        return recognizer.from_transducer(
            encoder=str(paths["encoder"]),
            decoder=str(paths["decoder"]),
            joiner=str(paths["joiner"]),
            tokens=str(paths["tokens"]),
            num_threads=self._num_threads,
            sample_rate=16_000,
            feature_dim=80,
            decoding_method="greedy_search",
            provider="cpu",
            model_type="nemo_transducer" if self._kind == "nemo_transducer" else "",
        )


def model_paths(model_dir: Path, kind: str = "zipformer") -> dict[str, Path]:
    """The files each model family needs; int8 graphs are preferred."""
    if kind == "zipformer":
        return {
            "encoder": model_dir / "encoder.int8.onnx",
            "decoder": model_dir / "decoder.onnx",
            "joiner": model_dir / "joiner.int8.onnx",
            "tokens": model_dir / "tokens.txt",
        }
    paths = {
        "encoder": _graph(model_dir, "encoder"),
        "decoder": _graph(model_dir, "decoder"),
    }
    if kind == "nemo_transducer":
        paths["joiner"] = _graph(model_dir, "joiner")
    if kind == "qwen3_asr":
        paths["conv_frontend"] = _graph(model_dir, "conv_frontend")
        paths["tokenizer"] = model_dir / "tokenizer"
    else:
        paths["tokens"] = model_dir / "tokens.txt"
    return paths


def _graph(model_dir: Path, part: str) -> Path:
    """``encoder.int8.onnx`` / ``cohere-encoder.int8.onnx`` / ``encoder.onnx``."""
    candidates = sorted(model_dir.glob(f"*{part}*.onnx")) if model_dir.is_dir() else []
    int8 = [path for path in candidates if ".int8." in path.name]
    chosen = int8 or candidates
    return chosen[0] if chosen else model_dir / f"{part}.onnx"
