from __future__ import annotations

import logging
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from tutor.adapters.tts.reference import prepare_reference_audio
from tutor.domain.speech_text import clean_for_tts

logger = logging.getLogger(__name__)

_MODEL_FILES = (
    "lm_flow.int8.onnx",
    "lm_main.int8.onnx",
    "encoder.onnx",
    "decoder.int8.onnx",
    "text_conditioner.onnx",
    "vocab.json",
    "token_scores.json",
)
_RETRY_SEEDS = (1, 3, 11, 7, 42)


class SherpaPocketTTS:
    """English zero-shot cloned TTS through sherpa-onnx Pocket TTS."""

    def __init__(
        self,
        *,
        model_dir: Path,
        voice_audio: Path,
        num_threads: int = 2,
        num_steps: int = 5,
        max_reference_seconds: float = 10.0,
    ) -> None:
        self.model_path = model_dir
        self._voice_audio = voice_audio
        self._num_threads = num_threads
        self._num_steps = num_steps
        self._max_reference_seconds = max_reference_seconds
        self._tts: Any | None = None
        self._reference_audio: np.ndarray | None = None
        self._reference_sample_rate = 0
        self._load_lock = threading.Lock()
        self._generation_lock = threading.Lock()

    @property
    def name(self) -> str:
        return "Sherpa-ONNX Pocket TTS"

    @property
    def sample_rate(self) -> int:
        return int(self._get_tts().sample_rate)

    def warmup(self) -> None:
        self._get_tts()
        self._get_reference()

    def stream_pcm16(self, text: str) -> Iterator[bytes]:
        text = clean_for_tts(text)
        if not text:
            return

        with self._generation_lock:
            samples = self._generate_with_retry(text)
            if samples.size == 0:
                return

            samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
            pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
            chunk_samples = max(1, self.sample_rate // 10)
            for start in range(0, pcm.size, chunk_samples):
                yield pcm[start : start + chunk_samples].tobytes()

    def _generate_with_retry(self, text: str) -> np.ndarray:
        import sherpa_onnx

        tts = self._get_tts()
        reference_audio, reference_sample_rate = self._get_reference()
        max_seconds = min(30.0, max(3.5, len(text.split()) * 0.7 + 1.5))
        last_seconds = 0.0
        for seed in _RETRY_SEEDS:
            generation = sherpa_onnx.GenerationConfig()
            generation.reference_audio = reference_audio
            generation.reference_sample_rate = reference_sample_rate
            generation.num_steps = self._num_steps
            generation.extra = {
                "max_reference_audio_len": str(self._max_reference_seconds),
                "seed": str(seed),
            }
            audio = tts.generate(text, generation)
            samples = np.asarray(audio.samples, dtype=np.float32).reshape(-1)
            audio_seconds = len(samples) / int(audio.sample_rate)
            if 0 < audio_seconds <= max_seconds:
                return samples
            last_seconds = audio_seconds

        raise RuntimeError(
            "Sherpa Pocket TTS produced an invalid duration after retries "
            f"({last_seconds:.1f}s for {len(text.split())} words)."
        )

    def _get_tts(self) -> Any:
        if self._tts is not None:
            return self._tts

        with self._load_lock:
            if self._tts is None:
                missing = [
                    name
                    for name in _MODEL_FILES
                    if not (self.model_path / name).is_file()
                ]
                if missing:
                    raise RuntimeError(
                        "Missing Sherpa Pocket TTS model files in "
                        f"{self.model_path}: {', '.join(missing)}"
                    )

                import sherpa_onnx

                config = sherpa_onnx.OfflineTtsConfig(
                    model=sherpa_onnx.OfflineTtsModelConfig(
                        pocket=sherpa_onnx.OfflineTtsPocketModelConfig(
                            lm_flow=str(self.model_path / "lm_flow.int8.onnx"),
                            lm_main=str(self.model_path / "lm_main.int8.onnx"),
                            encoder=str(self.model_path / "encoder.onnx"),
                            decoder=str(self.model_path / "decoder.int8.onnx"),
                            text_conditioner=str(
                                self.model_path / "text_conditioner.onnx"
                            ),
                            vocab_json=str(self.model_path / "vocab.json"),
                            token_scores_json=str(
                                self.model_path / "token_scores.json"
                            ),
                            voice_embedding_cache_capacity=1,
                        ),
                        num_threads=self._num_threads,
                        provider="cpu",
                    ),
                    max_num_sentences=1,
                )
                if not config.validate():
                    raise RuntimeError("Invalid Sherpa Pocket TTS configuration.")
                self._tts = sherpa_onnx.OfflineTts(config)
        return self._tts

    def _get_reference(self) -> tuple[np.ndarray, int]:
        if self._reference_audio is not None:
            return self._reference_audio, self._reference_sample_rate

        if not self._voice_audio.is_file():
            raise RuntimeError(f"Missing cloned-voice reference: {self._voice_audio}")

        import soundfile as sf

        audio, sample_rate = sf.read(self._voice_audio, dtype="float32")
        if audio.ndim > 1:
            audio = audio[:, 0]
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            raise RuntimeError(f"Cloned-voice reference is empty: {self._voice_audio}")

        audio = prepare_reference_audio(
            audio,
            int(sample_rate),
            max_seconds=self._max_reference_seconds,
        )
        logger.info(
            "Prepared cloned-voice reference %s (%.2fs at %d Hz).",
            self._voice_audio,
            audio.size / int(sample_rate),
            int(sample_rate),
        )
        self._reference_audio = audio
        self._reference_sample_rate = int(sample_rate)
        return self._reference_audio, self._reference_sample_rate
