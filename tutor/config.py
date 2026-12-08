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
    stt_model: str
    stt_device: str
    stt_compute_type: str
    stt_language: str
    stt_hotwords: tuple[str, ...]
    tts_device: str
    voice_audio: Path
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

        voice_value = source.get("VOICE_AUDIO", "voice/reference.wav")
        voice_audio = Path(voice_value).expanduser()
        if not voice_audio.is_absolute():
            voice_audio = root / voice_audio

        data_dir = root / source.get("DATA_DIR", "data")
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
            stt_model=source.get("STT_MODEL", "large-v3-turbo"),
            stt_device=source.get("STT_DEVICE", "cpu").strip().lower(),
            stt_compute_type=source.get("STT_COMPUTE_TYPE", "int8").strip().lower(),
            stt_language=_normalize_stt_language(source.get("STT_LANGUAGE", "auto")),
            stt_hotwords=_parse_csv(source.get("STT_HOTWORDS", "DORA")),
            tts_device=source.get("TTS_DEVICE", "auto").strip().lower(),
            voice_audio=voice_audio,
            data_dir=data_dir,
            memory_db=memory_db,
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
    if normalized not in {"auto", "vi", "en"}:
        raise ValueError(
            "STT_LANGUAGE must be 'auto', 'vi', or 'en' " f"(received {value!r})"
        )
    return normalized


def _infer_vision_provider(model: str) -> str:
    if model.strip().lower().startswith("deepseek"):
        return "openai_compatible"
    return "ollama"


def _parse_csv(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())
