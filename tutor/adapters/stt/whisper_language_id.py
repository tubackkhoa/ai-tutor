from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np

from tutor.adapters.stt.wav import read_16khz_pcm16
from tutor.ports.errors import ProviderUnavailableError
from tutor.ports.language_id import LanguageIdentification

# Whisper Tiny often labels short Vietnamese speech as another tonal or East
# Asian language ("Xin chào" -> zh 0.96). Those labels count as Vietnamese
# evidence because only English and Vietnamese are ever transcribed.
DEFAULT_LANGUAGE_POOLS: dict[str, frozenset[str]] = {
    "en": frozenset({"en"}),
    "vi": frozenset({"vi", "zh", "yue", "ja", "ko", "th", "lo", "km", "my"}),
}
# Below this much combined en/vi probability the clip says nothing useful.
MIN_SUPPORTED_EVIDENCE = 0.05


class WhisperLanguageIdentifier:
    """Fast local language identification using a dedicated Whisper Tiny model.

    Whisper scores 99 languages; on a one-second clip the winner often has
    well under half the mass. This identifier instead compares only the
    supported languages, so ``confidence`` is the winner's share of the
    supported evidence rather than of all 99 languages.
    """

    def __init__(
        self,
        model_path: Path,
        *,
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 0,
        model_factory: Callable[[Path, str, str], Any] | None = None,
        language_pools: dict[str, frozenset[str]] | None = None,
    ) -> None:
        self._model_path = model_path
        self._device = device
        self._compute_type = compute_type
        self._cpu_threads = cpu_threads
        self._model_factory = model_factory
        self._language_pools = dict(language_pools or DEFAULT_LANGUAGE_POOLS)
        self._model: Any | None = None
        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()

    def warmup(self) -> None:
        self._get_model()

    async def identify(self, wav_path: Path) -> LanguageIdentification:
        audio = await asyncio.to_thread(read_16khz_pcm16, wav_path)
        waveform = np.frombuffer(audio, dtype="<i2").astype(np.float32) / 32768.0
        model = self._model or await asyncio.to_thread(self._get_model)

        def detect():
            with self._inference_lock:
                return model.detect_language(waveform, vad_filter=False)

        language, probability, all_probabilities = await asyncio.to_thread(detect)
        return pool_supported_languages(
            str(language),
            float(probability),
            all_probabilities,
            self._language_pools,
        )

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model

        with self._load_lock:
            if self._model is None:
                if not self._model_path.exists():
                    raise ProviderUnavailableError(
                        "Missing language identification model: " f"{self._model_path}"
                    )
                if self._model_factory is not None:
                    self._model = self._model_factory(
                        self._model_path,
                        self._device,
                        self._compute_type,
                    )
                else:
                    from faster_whisper import WhisperModel

                    self._model = WhisperModel(
                        str(self._model_path),
                        device=self._device,
                        compute_type=self._compute_type,
                        cpu_threads=self._cpu_threads,
                    )
        return self._model


def pool_supported_languages(
    language: str,
    probability: float,
    all_probabilities: Iterable[tuple[str, float]] | None,
    pools: dict[str, frozenset[str]],
) -> LanguageIdentification:
    """Pick the supported language with the most pooled probability."""

    scores = dict.fromkeys(pools, 0.0)
    for code, value in all_probabilities or [(language, probability)]:
        normalized = str(code).strip().lower()
        for supported, members in pools.items():
            if normalized in members:
                scores[supported] += float(value)
    total = sum(scores.values())
    best = max(scores, key=scores.__getitem__)
    if total < MIN_SUPPORTED_EVIDENCE:
        return LanguageIdentification(language=best, confidence=0.0)
    return LanguageIdentification(language=best, confidence=scores[best] / total)
