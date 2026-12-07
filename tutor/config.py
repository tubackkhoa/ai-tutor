from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True, slots=True)
class Settings:
    project_root: Path
    outputs_dir: Path
    static_dir: Path
    ollama_url: str
    ollama_model: str
    stt_model: str
    voice_audio: Path
    history_limit: int = 6
    llm_temperature: float = 0.55
    llm_max_tokens: int = 120
    llm_context_size: int = 2048
    llm_keep_alive: str = "30m"
    llm_timeout_seconds: float = 120.0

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

        return cls(
            project_root=root,
            outputs_dir=root / "outputs",
            static_dir=root / "static",
            ollama_url=source.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/"),
            ollama_model=source.get("OLLAMA_MODEL", "qwen3.5:4b"),
            stt_model=source.get("STT_MODEL", "mlx-community/parakeet-tdt-0.6b-v3"),
            voice_audio=voice_audio,
        )

    def ensure_runtime_dirs(self) -> None:
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
