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
    deepseek_base_url: str
    deepseek_model: str
    deepseek_api_key: str
    deepseek_thinking_mode: str
    default_language: str
    stt_model: Path
    stt_compute_type: str
    stt_language: str
    tts_voice_en: Path
    tts_voice_vi: Path
    data_dir: Path
    memory_db: Path
    history_limit: int = 6
    llm_temperature: float = 0.55
    llm_max_tokens: int = 120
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
        tts_voice_en = _resolve_path(
            root,
            source.get(
                "TTS_VOICE_EN",
                "models/piper/en_US-lessac-high.onnx",
            ),
        )
        tts_voice_vi = _resolve_path(
            root,
            source.get(
                "TTS_VOICE_VI",
                "models/piper/vi_VN-vais1000-medium.onnx",
            ),
        )
        memory_value = Path(source.get("MEMORY_DB", "companion_memory.db"))
        memory_db = (
            memory_value if memory_value.is_absolute() else data_dir / memory_value
        )
        deepseek_base_url = source.get(
            "DEEPSEEK_BASE_URL",
            source.get("LLM_BASE_URL", "https://api.deepseek.com"),
        ).rstrip("/")
        deepseek_model = _normalize_deepseek_model(
            source.get(
                "DEEPSEEK_MODEL",
                source.get("LLM_MODEL", "deepseek-flash"),
            )
        )
        deepseek_api_key = source.get(
            "DEEPSEEK_API_KEY",
            source.get("LLM_API_KEY", ""),
        ).strip()
        deepseek_thinking_mode = _normalize_thinking_mode(
            source.get(
                "DEEPSEEK_THINKING_MODE",
                source.get("LLM_THINKING_MODE", "disabled"),
            )
        )

        return cls(
            project_root=root,
            outputs_dir=root / "outputs",
            static_dir=root / "static",
            models_dir=models_dir,
            deepseek_base_url=deepseek_base_url,
            deepseek_model=deepseek_model,
            deepseek_api_key=deepseek_api_key,
            deepseek_thinking_mode=deepseek_thinking_mode,
            default_language=_normalize_default_language(
                source.get("COMPANION_LANGUAGE", "auto")
            ),
            stt_model=_resolve_path(
                root,
                source.get(
                    "STT_MODEL",
                    "models/faster-whisper/large-v3",
                ),
            ),
            stt_compute_type=_normalize_compute_type(
                source.get("STT_COMPUTE_TYPE", "float32")
            ),
            stt_language=_normalize_stt_language(source.get("STT_LANGUAGE", "auto")),
            tts_voice_en=tts_voice_en,
            tts_voice_vi=tts_voice_vi,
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
        self.tts_voice_en.parent.mkdir(parents=True, exist_ok=True)
        self.tts_voice_vi.parent.mkdir(parents=True, exist_ok=True)
        with suppress(OSError):
            os.chmod(self.data_dir, 0o700)


def _normalize_deepseek_model(value: str) -> str:
    normalized = value.strip().lower()
    if normalized != "deepseek-flash":
        raise ValueError(
            "DEEPSEEK_MODEL must be 'deepseek-flash' " f"(received {value!r})"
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
    normalized = value.strip().lower().replace("_", "-")
    if normalized == "auto":
        return normalized
    if normalized in {"en", "en-us", "en-gb"}:
        return "en"
    if normalized in {"vi", "vi-vn"}:
        return "vi"
    raise ValueError(
        "STT_LANGUAGE must be 'auto', 'en', or 'vi' " f"(received {value!r})"
    )


def _normalize_compute_type(value: str) -> str:
    normalized = value.strip().lower()
    if normalized not in {"float32", "int8_float32", "int8"}:
        raise ValueError(
            "STT_COMPUTE_TYPE must be 'float32', 'int8_float32', or 'int8' "
            f"(received {value!r})"
        )
    return normalized


def _normalize_default_language(value: str) -> str:
    normalized = value.strip().lower().replace("_", "-")
    if normalized == "auto":
        return "en"
    if normalized in {"en", "en-us", "en-gb"}:
        return "en"
    if normalized in {"vi", "vi-vn"}:
        return "vi"
    if normalized:
        raise ValueError(
            "COMPANION_LANGUAGE must be 'auto', 'en', or 'vi' " f"(received {value!r})"
        )
    return "en"


def _resolve_path(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else root / path
