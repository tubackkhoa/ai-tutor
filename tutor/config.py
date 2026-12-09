from __future__ import annotations

import os
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True, slots=True)
class Settings:
    project_root: Path
    outputs_dir: Path
    static_dir: Path
    models_dir: Path
    llm_provider: str
    llm_base_url: str
    llm_model: str
    llm_api_key: str
    llm_thinking_mode: str
    vision_provider: str
    vision_base_url: str
    vision_api_key: str
    vision_model: str
    vision_thinking_mode: str
    companion_language: str
    stt_engine: str
    stt_model: str
    openvino_model_dir: Path
    openvino_device: str
    stt_compute_type: str
    stt_cpu_threads: int
    stt_language: str
    stt_fallback_language: str
    stt_max_new_tokens: int
    tts_engine: str
    tts_voice_en: Path
    tts_sherpa_model: Path
    voice_audio: Path
    tts_device: str
    tts_cpu_threads: int
    tts_num_steps: int
    tts_max_reference_seconds: float
    data_dir: Path
    memory_db: Path
    history_limit: int = 6
    llm_temperature: float = 0.55
    llm_max_tokens: int = 120
    llm_context_size: int = 2048
    llm_keep_alive: str = "30m"
    llm_timeout_seconds: float = 120.0
    memory_max_items: int = 500
    visual_context_ttl_seconds: int = 90
    vision_request_timeout_seconds: float = 30.0
    live_vision_interval_seconds: int = 8
    max_attachment_bytes: int = 4_000_000

    @classmethod
    def from_env(
        cls,
        *,
        root: Path = PROJECT_ROOT,
        env: Mapping[str, str] | None = None,
    ) -> Settings:
        root = root.resolve()
        if env is None:
            load_dotenv(root / ".env")
            source: Mapping[str, str] = os.environ
        else:
            source = env

        data_dir = root / source.get("DATA_DIR", "data")
        models_dir = _resolve_path(root, source.get("MODELS_DIR", "models"))
        openvino_model_dir = _resolve_path(
            root,
            source.get(
                "OPENVINO_MODEL_DIR",
                "models/openvino/whisper-base-int8-ov",
            ),
        )
        tts_voice_en = _resolve_path(
            root,
            source.get(
                "TTS_VOICE_EN",
                "models/piper/en_US-lessac-medium.onnx",
            ),
        )
        voice_audio = _resolve_path(
            root,
            source.get("VOICE_AUDIO", "voice/reference.wav"),
        )
        tts_sherpa_model = _resolve_path(
            root,
            source.get(
                "TTS_SHERPA_MODEL",
                "models/sherpa-onnx/pocket-tts-int8-2026-01-26",
            ),
        )
        memory_value = Path(source.get("MEMORY_DB", "companion_memory.db"))
        memory_db = (
            memory_value if memory_value.is_absolute() else data_dir / memory_value
        )
        ollama_url = source.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
        llm_base_url = source.get("LLM_BASE_URL", ollama_url).rstrip("/")
        llm_api_key = source.get("LLM_API_KEY", "").strip()
        llm_provider = _normalize_provider(source.get("LLM_PROVIDER", "ollama"))
        llm_thinking_mode = _normalize_thinking_mode(
            source.get("LLM_THINKING_MODE", "auto")
        )
        vision_thinking_mode = _normalize_thinking_mode(
            source.get("VISION_THINKING_MODE", llm_thinking_mode)
        )
        vision_model = source.get("VISION_MODEL", "qwen2.5vl:3b")
        vision_provider = _normalize_provider(
            source.get(
                "VISION_PROVIDER",
                _infer_vision_provider(vision_model),
            )
        )
        if (
            vision_model.strip().lower().startswith("deepseek")
            and vision_provider == "ollama"
        ):
            vision_provider = "openai_compatible"
        vision_base_url = source.get(
            "VISION_BASE_URL",
            ollama_url if vision_provider == "ollama" else llm_base_url,
        ).rstrip("/")
        if (
            vision_model.strip().lower().startswith("deepseek")
            and vision_base_url == ollama_url
        ):
            vision_base_url = llm_base_url

        return cls(
            project_root=root,
            outputs_dir=root / "outputs",
            static_dir=root / "static",
            models_dir=models_dir,
            llm_provider=llm_provider,
            llm_base_url=llm_base_url,
            llm_model=source.get(
                "LLM_MODEL",
                source.get("OLLAMA_MODEL", "qwen3.5:4b"),
            ),
            llm_api_key=llm_api_key,
            llm_thinking_mode=llm_thinking_mode,
            vision_provider=vision_provider,
            vision_base_url=vision_base_url,
            vision_api_key=source.get("VISION_API_KEY", llm_api_key).strip(),
            vision_model=vision_model,
            vision_thinking_mode=vision_thinking_mode,
            companion_language=_normalize_companion_language(
                source.get("COMPANION_LANGUAGE", "en")
            ),
            stt_engine=_normalize_stt_engine(source.get("STT_ENGINE", "sherpa_onnx")),
            stt_model=source.get(
                "STT_MODEL",
                "models/sherpa-onnx/moonshine-tiny-en-int8",
            ),
            openvino_model_dir=openvino_model_dir,
            openvino_device=source.get("OPENVINO_DEVICE", "CPU").strip().upper(),
            stt_compute_type=source.get("STT_COMPUTE_TYPE", "int8").strip().lower(),
            stt_cpu_threads=int(source.get("STT_CPU_THREADS", "3")),
            stt_language=_normalize_stt_language(source.get("STT_LANGUAGE", "en")),
            stt_fallback_language=_normalize_fallback_language(
                source.get("STT_FALLBACK_LANGUAGE", "en")
            ),
            stt_max_new_tokens=int(source.get("STT_MAX_NEW_TOKENS", "96")),
            tts_engine=_normalize_tts_engine(source.get("TTS_ENGINE", "auto")),
            tts_voice_en=tts_voice_en,
            tts_sherpa_model=tts_sherpa_model,
            voice_audio=voice_audio,
            tts_device=source.get("TTS_DEVICE", "cpu").strip().lower(),
            tts_cpu_threads=int(source.get("TTS_CPU_THREADS", "2")),
            tts_num_steps=int(source.get("TTS_NUM_STEPS", "5")),
            tts_max_reference_seconds=float(
                source.get("TTS_MAX_REFERENCE_SECONDS", "10")
            ),
            data_dir=data_dir,
            memory_db=memory_db,
            history_limit=int(source.get("HISTORY_LIMIT", "4")),
            llm_temperature=float(source.get("LLM_TEMPERATURE", "0.5")),
            llm_max_tokens=int(source.get("LLM_MAX_TOKENS", "120")),
            llm_timeout_seconds=float(source.get("LLM_TIMEOUT_SECONDS", "60")),
            memory_max_items=int(source.get("MEMORY_MAX_ITEMS", "500")),
            visual_context_ttl_seconds=int(
                source.get("VISUAL_CONTEXT_TTL_SECONDS", "90")
            ),
            vision_request_timeout_seconds=float(
                source.get("VISION_REQUEST_TIMEOUT_SECONDS", "30")
            ),
            live_vision_interval_seconds=int(
                source.get("LIVE_VISION_INTERVAL_SECONDS", "8")
            ),
            max_attachment_bytes=int(source.get("MAX_ATTACHMENT_BYTES", "4000000")),
        )

    def ensure_runtime_dirs(self) -> None:
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.openvino_model_dir.parent.mkdir(parents=True, exist_ok=True)
        self.tts_voice_en.parent.mkdir(parents=True, exist_ok=True)
        self.voice_audio.parent.mkdir(parents=True, exist_ok=True)
        with suppress(OSError):
            os.chmod(self.data_dir, 0o700)


def _normalize_provider(value: str) -> str:
    normalized = value.strip().lower().replace("-", "_")
    normalized = {
        "openai": "openai_compatible",
        "deepseek": "openai_compatible",
    }.get(normalized, normalized)
    if normalized not in {"ollama", "openai_compatible"}:
        raise ValueError(
            "Provider must be 'ollama' or 'openai_compatible' " f"(received {value!r})"
        )
    return normalized


def _normalize_thinking_mode(value: str) -> str:
    normalized = value.strip().lower()
    if normalized not in {"auto", "enabled", "disabled"}:
        raise ValueError(
            "Thinking mode must be 'auto', 'enabled', or 'disabled' "
            f"(received {value!r})"
        )
    return normalized


def _normalize_stt_language(value: str) -> str:
    normalized = value.strip().lower()
    if normalized != "en":
        raise ValueError(
            "STT_LANGUAGE must be 'en' in English-only mode " f"(received {value!r})"
        )
    return normalized


def _normalize_stt_engine(value: str) -> str:
    normalized = value.strip().lower().replace("-", "_")
    if normalized not in {"sherpa_onnx", "faster_whisper", "openvino"}:
        raise ValueError(
            "STT_ENGINE must be 'sherpa_onnx', 'faster_whisper', or 'openvino' "
            f"(received {value!r})"
        )
    return normalized


def _normalize_companion_language(value: str) -> str:
    normalized = value.strip().lower()
    if normalized != "en":
        raise ValueError(
            "COMPANION_LANGUAGE currently supports only 'en' " f"(received {value!r})"
        )
    return normalized


def _normalize_tts_engine(value: str) -> str:
    normalized = value.strip().lower().replace("-", "_")
    if normalized not in {"auto", "piper", "sherpa_pocket", "chatterbox_nano"}:
        raise ValueError(
            "TTS_ENGINE must be 'auto', 'piper', 'sherpa_pocket', or "
            "'chatterbox_nano' "
            f"(received {value!r})"
        )
    return normalized


def _normalize_fallback_language(value: str) -> str:
    normalized = value.strip().lower()
    if normalized != "en":
        raise ValueError(
            "STT_FALLBACK_LANGUAGE must be 'en' in English-only mode "
            f"(received {value!r})"
        )
    return normalized


def _infer_vision_provider(model: str) -> str:
    if model.strip().lower().startswith("deepseek"):
        return "openai_compatible"
    return "ollama"


def _resolve_path(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else root / path
