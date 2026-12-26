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

ONNX Runtime keeps the memory of the longest input it has decoded, so one long
utterance grows the process for good (Gipformer: ~+270 MB for 26 s of speech).
Audio longer than ``max_chunk_seconds`` is decoded in pieces cut at the
quietest moment near each limit, which caps that growth.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from tutor.adapters.native_memory import release_free_memory
from tutor.adapters.stt.wav import read_16khz_pcm16
from tutor.ports.errors import ProviderUnavailableError
from tutor.ports.stt import ScoredTranscript

MODEL_KINDS = ("zipformer", "nemo_transducer", "qwen3_asr", "cohere_transcribe")
# STT_ENGINE_EN / STT_ENGINE_VI values served by this adapter.
SAMPLE_RATE = 16_000
# Cut points are searched in the last seconds before each chunk limit, in 50 ms
# frames, so a cut lands in a pause between words rather than inside one.
_CUT_SEARCH_SECONDS = 3.0
_CUT_FRAME = SAMPLE_RATE // 20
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
        max_chunk_seconds: float = 0.0,
        recognizer_factory: Callable[[Path, int], Any] | None = None,
    ) -> None:
        if kind not in MODEL_KINDS:
            raise ValueError(f"Unknown sherpa-onnx model kind {kind!r}")
        self._model_dir = model_dir
        self._kind = kind
        self._language = language
        self._num_threads = num_threads
        self._max_chunk_seconds = max_chunk_seconds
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
            texts: list[str] = []
            log_probs: list[float] = []
            with self._inference_lock:
                for chunk in split_at_pauses(waveform, self._max_chunk_seconds):
                    stream = recognizer.create_stream()
                    stream.accept_waveform(SAMPLE_RATE, chunk)
                    recognizer.decode_stream(stream)
                    result = stream.result
                    if text := str(result.text).strip():
                        texts.append(text)
                    log_probs.extend(getattr(result, "ys_log_probs", None) or ())
            release_free_memory()
            confidence = float(np.mean(log_probs)) if log_probs else None
            return " ".join(texts), confidence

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


def split_at_pauses(waveform: np.ndarray, max_seconds: float) -> list[np.ndarray]:
    """Pieces of at most ``max_seconds``, each cut at its quietest 50 ms frame.

    ``max_seconds`` <= 0 keeps the waveform whole.
    """

    limit = int(max_seconds * SAMPLE_RATE)
    if limit <= 0 or len(waveform) <= limit:
        return [waveform]
    search = min(int(_CUT_SEARCH_SECONDS * SAMPLE_RATE), limit // 2)
    chunks: list[np.ndarray] = []
    start = 0
    while len(waveform) - start > limit:
        window_start = start + limit - search
        frames = search // _CUT_FRAME
        window = waveform[window_start : window_start + frames * _CUT_FRAME]
        energy = np.square(window.reshape(frames, _CUT_FRAME)).mean(axis=1)
        # Ties go to the latest frame: fewer, longer pieces in steady speech.
        quietest = frames - 1 - int(np.argmin(energy[::-1]))
        cut = window_start + quietest * _CUT_FRAME + _CUT_FRAME // 2
        chunks.append(waveform[start:cut])
        start = cut
    chunks.append(waveform[start:])
    return chunks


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
