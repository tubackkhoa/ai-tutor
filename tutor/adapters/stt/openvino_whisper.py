from __future__ import annotations

import logging
import threading
import wave
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from tutor.ports.errors import ProviderUnavailableError

logger = logging.getLogger(__name__)


class OpenVINOWhisperSTT:
    """OpenVINO GenAI Whisper adapter for edge CPU inference."""

    _LANGUAGE_TOKENS: ClassVar[dict[str, str]] = {
        "vi": "<|vi|>",
        "en": "<|en|>",
    }

    def __init__(
        self,
        model_id: str,
        *,
        model_dir: Path,
        device: str = "CPU",
        language: str = "auto",
        fallback_language: str = "en",
        max_new_tokens: int = 128,
    ) -> None:
        self._model_id = model_id
        self._model_dir = model_dir
        self._device = device
        self._language = None if language == "auto" else language
        self._fallback_language = fallback_language
        self._max_new_tokens = max_new_tokens
        self._pipeline: Any | None = None
        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()

    def warmup(self) -> None:
        with self._inference_lock:
            self._get_pipeline()

    def transcribe(self, wav_path: Path) -> str:
        raw_speech = _read_16khz_mono(wav_path)
        options: dict[str, object] = {
            "max_new_tokens": self._max_new_tokens,
            "task": "transcribe",
            "temperature": 0.0,
            "repetition_penalty": 1.1,
            "no_repeat_ngram_size": 3,
        }
        if self._language:
            options["language"] = self._LANGUAGE_TOKENS[self._language]

        with self._inference_lock:
            pipeline = self._get_pipeline()
            try:
                result = pipeline.generate(raw_speech, **options)
            except Exception as exc:
                if self._language is not None or not _language_detection_failed(exc):
                    raise
                logger.warning(
                    "OpenVINO auto language detection failed; retrying with %s.",
                    self._fallback_language,
                )
                retry_options = {
                    **options,
                    "language": self._LANGUAGE_TOKENS[self._fallback_language],
                }
                result = pipeline.generate(raw_speech, **retry_options)
        text = _result_text(result)
        if not text:
            raise ProviderUnavailableError(
                "OpenVINO Whisper returned an empty transcript."
            )
        return text

    def _get_pipeline(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline

        with self._load_lock:
            if self._pipeline is None:
                model_path = self._resolve_model_path()
                import openvino_genai

                self._pipeline = openvino_genai.WhisperPipeline(
                    str(model_path),
                    self._device,
                )
        return self._pipeline

    def _resolve_model_path(self) -> Path:
        if self._model_dir.exists() and any(self._model_dir.glob("*.xml")):
            return self._model_dir

        from huggingface_hub import snapshot_download

        self._model_dir.parent.mkdir(parents=True, exist_ok=True)
        return Path(
            snapshot_download(
                repo_id=self._model_id,
                local_dir=self._model_dir,
            )
        )


def _read_16khz_mono(path: Path) -> list[float]:
    with wave.open(str(path), "rb") as wav_file:
        if (
            wav_file.getnchannels() != 1
            or wav_file.getsampwidth() != 2
            or wav_file.getframerate() != 16_000
        ):
            raise ValueError("OpenVINO Whisper requires 16 kHz mono PCM16 WAV.")
        samples = np.frombuffer(
            wav_file.readframes(wav_file.getnframes()),
            dtype="<i2",
        )
    return (samples.astype(np.float32) / 32768.0).tolist()


def _result_text(result: object) -> str:
    texts = getattr(result, "texts", None)
    if texts is not None:
        return str(texts[0]).strip() if texts else ""
    text = getattr(result, "text", None)
    if text is not None:
        return str(text).strip()
    return str(result).strip()


def _language_detection_failed(error: Exception) -> bool:
    message = str(error)
    return "Language token id -1" in message or (
        "language_token_id" in message.lower() and "lang_to_id" in message.lower()
    )
