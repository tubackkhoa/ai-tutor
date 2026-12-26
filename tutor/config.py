from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import dotenv_values, load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

logger = logging.getLogger(__name__)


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
    lid_model: Path
    lid_compute_type: str
    lid_min_confidence: float
    # CPU threads for language identification (default: CPUs available, max 4).
    lid_threads: int
    stt_engine_en: str
    stt_engine_vi: str
    stt_model_en: Path
    stt_model_vi: Path
    stt_compute_type: str
    sherpa_num_threads: int
    tts_voice_en: Path
    tts_voice_vi: Path
    data_dir: Path
    memory_db: Path
    # Messages: the last six exchanges.
    history_limit: int = 12
    llm_temperature: float = 0.55
    llm_max_tokens: int | None = None
    llm_timeout_seconds: float = 120.0
    memory_max_items: int = 500
    # "hashing" compares letters; "minilm" is a local model that knows meaning.
    memory_embedding: str = "hashing"
    memory_embedding_model: Path = Path(
        "models/embedding/paraphrase-multilingual-MiniLM-L12-v2-quint8"
    )
    visual_context_ttl_seconds: int = 90
    vision_request_timeout_seconds: float = 30.0
    live_vision_interval_seconds: int = 8
    max_attachment_bytes: int = 4_000_000
    memory_reasoning: str = "llm"
    memory_reflect_every: int = 6
    memory_episode_ttl_days: int = 30
    model_visual_requests: bool = True
    # Voice-agent tools (tutor/orchestration). A missing MCP config file or an
    # empty TOOL_WORKFLOWS turns tools off.
    mcp_config: Path | None = None
    tool_workflows: tuple[str, ...] = ("web_search",)
    web_search_tool: str = ""
    tool_timeout_seconds: float = 15.0
    tool_max_rounds: int = 2
    # Download missing STT/LID/Piper models into MODELS_DIR at startup.
    model_auto_download: bool = True
    # Child-safety flow (tutor/orchestration/safety_flow.py).
    safety_region: str = "vn"
    safety_model_check: bool = True
    safety_timeout_seconds: float = 3.0
    # Let the model start its reply, held back unseen, while the safety model
    # still judges an ambiguous turn, or while the browser waits for the end of
    # the silence. A reply that is not needed after all costs its tokens.
    reply_during_safety: bool = True
    reply_before_commit: bool = True
    # Voice turns whose transcript is noise-like or doubted by STT get no reply.
    transcript_gate: bool = True
    # Load both STT engines at startup instead of on each language's first turn.
    stt_preload: bool = False
    # Longer voice turns are transcribed in pieces of at most this many seconds
    # (cut at pauses) so one long utterance cannot grow ONNX Runtime's memory
    # for good. 0 transcribes every turn whole.
    stt_max_chunk_seconds: float = 20.0
    # Minimum mean token log-probability per language (see transcript_gate);
    # the default follows the engine because each scores on its own scale.
    stt_min_confidence_en: float = -1.0
    stt_min_confidence_vi: float = -0.45
    # TTS engine: chotu (default; ~1 MB ONNX voice for en and vi), piper, or
    # vieneu_clone (optional cloned voice). Missing files fall back to Piper.
    tts_engine: str = "chotu"
    tts_chotu_model: Path = Path("models/chotu/chotu_vi_int8.onnx")
    tts_chotu_voice: Path = Path("models/chotu/vn_clone.bin")
    tts_chotu_threads: int = 1
    # Languages the Chotu voice speaks; the others stay on Piper.
    tts_chotu_languages: tuple[str, ...] = ("en", "vi")
    # Phonemes for all-English sentences: en-us (clearest), en-gb, or
    # code-switch (the Vietnamese phonemizer's English words).
    tts_chotu_english: str = "en-us"
    # The voice follows the face: pitch, speed and loudness (Chotu only).
    tts_styles: bool = True
    tts_clone_profile: Path | None = None
    tts_clone_threads: int = 2
    tts_clone_steps: int = 16
    # Languages the cloned voice speaks; the others stay on Piper. None = by
    # profile: v3turbo speaks en and vi, v3nano only vi (its English is unclear).
    tts_clone_languages: tuple[str, ...] | None = None
    # Speaker of a multi-speaker Piper voice (e.g. en_GB-vctk-medium): its name
    # in the voice's .onnx.json speaker_id_map, or its index. Empty = default.
    tts_speaker_en: str = ""
    tts_speaker_vi: str = ""
    # Languages the companion hears; vi by default (English words inside
    # Vietnamese still work). auto or en,vi turns the language router on. One language skips Whisper
    # language ID and never loads the other language's STT or Piper voice.
    spoken_languages: tuple[str, ...] = ("vi",)
    # Where the user lives: "today" and "5 pm" in memories use this clock.
    companion_timezone: str = "Asia/Ho_Chi_Minh"
    # Recognize the owner by voice and face. Nothing is analyzed until someone
    # enrolls; only embeddings are stored, in one local file.
    owner_recognition: bool = True
    # Once a voice is enrolled, ignore speech from anyone else.
    owner_only: bool = True
    # In Live Vision, DORA may ask by herself why the owner laughs or cries.
    speak_first: bool = True
    # Every page, file, API and WebSocket needs a login; each account has its own
    # voice, face and memories. False serves one "default" profile to anyone.
    auth_required: bool = False
    session_days: int = 14
    accounts_file: Path = Path("data/accounts.json")
    profiles_dir: Path = Path("data/profiles")
    # Test-only controls and face login. Both stay off in the family build.
    test_controls: bool = False
    face_login: bool = False
    # Whether other people may hear the owner's harmless ("open") memories.
    share_open_memories: bool = True
    owner_profile: Path = Path("data/identity/owner.json")
    speaker_model: Path = Path("assets/speaker/redimnet2_b3_vi.onnx")
    face_detector_model: Path = Path("models/identity/face_yunet.onnx")
    face_model: Path = Path("models/identity/face_sface.onnx")
    expression_model: Path = Path("models/identity/face_expression.onnx")

    @classmethod
    def from_env(
        cls,
        *,
        root: Path = PROJECT_ROOT,
        env: Mapping[str, str] | None = None,
    ) -> Settings:
        root = root.resolve()
        if env is None:
            warn_shell_overrides(root / ".env", os.environ)
            load_dotenv(root / ".env")
            source: Mapping[str, str] = os.environ
        else:
            source = env

        data_dir = root / source.get("DATA_DIR", "data")
        models_dir = _resolve_path(root, source.get("MODELS_DIR", "models"))
        lid_model = _resolve_path(
            root,
            source.get("LID_MODEL", "models/faster-whisper/tiny"),
        )
        stt_model_en = _resolve_path(
            root,
            source.get("STT_MODEL_EN", "models/faster-whisper/base.en"),
        )
        stt_model_vi = _resolve_path(
            root,
            source.get(
                "STT_MODEL_VI",
                source.get(
                    "STT_MODEL",
                    "models/sherpa-onnx/gipformer1.5-68M-rnnt-int8",
                ),
            ),
        )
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
        spoken_languages = _normalize_languages(
            source.get("SPOKEN_LANGUAGES", "vi"), "SPOKEN_LANGUAGES"
        ) or ("en", "vi")
        default_language = _normalize_default_language(
            source.get("COMPANION_LANGUAGE", "auto")
        )
        if default_language not in spoken_languages:
            default_language = spoken_languages[0]

        return cls(
            project_root=root,
            outputs_dir=root / "outputs",
            static_dir=root / "static",
            models_dir=models_dir,
            deepseek_base_url=deepseek_base_url,
            deepseek_model=deepseek_model,
            deepseek_api_key=deepseek_api_key,
            deepseek_thinking_mode=deepseek_thinking_mode,
            default_language=default_language,
            lid_model=lid_model,
            lid_compute_type=_normalize_compute_type(
                source.get("LID_COMPUTE_TYPE", "int8")
            ),
            lid_min_confidence=_normalize_confidence(
                source.get("LID_MIN_CONFIDENCE", "0.55")
            ),
            lid_threads=_cpu_threads(source.get("LID_THREADS", ""), "LID_THREADS"),
            stt_engine_en=_normalize_stt_engine(
                source.get("STT_ENGINE_EN", "pipecat_whisper")
            ),
            stt_engine_vi=_normalize_stt_engine(
                source.get("STT_ENGINE_VI", "sherpa_zipformer")
            ),
            stt_model_en=stt_model_en,
            stt_model_vi=stt_model_vi,
            stt_compute_type=_normalize_compute_type(
                source.get("STT_COMPUTE_TYPE", "int8")
            ),
            sherpa_num_threads=min(
                _normalize_positive_int(
                    source.get("SHERPA_NUM_THREADS", "2"),
                    "SHERPA_NUM_THREADS",
                ),
                available_cpus(),
            ),
            tts_voice_en=tts_voice_en,
            tts_voice_vi=tts_voice_vi,
            data_dir=data_dir,
            memory_db=memory_db,
            history_limit=int(source.get("HISTORY_LIMIT", "12")),
            llm_temperature=float(source.get("LLM_TEMPERATURE", "0.5")),
            llm_max_tokens=_optional_token_limit(source.get("LLM_MAX_TOKENS", "")),
            llm_timeout_seconds=float(source.get("LLM_TIMEOUT_SECONDS", "60")),
            memory_max_items=int(source.get("MEMORY_MAX_ITEMS", "500")),
            memory_embedding=_normalize_memory_embedding(
                source.get("MEMORY_EMBEDDING", "hashing")
            ),
            memory_embedding_model=_resolve_path(
                root,
                source.get(
                    "MEMORY_EMBEDDING_MODEL",
                    "models/embedding/paraphrase-multilingual-MiniLM-L12-v2-quint8",
                ),
            ),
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
            memory_reasoning=_normalize_memory_reasoning(
                source.get("MEMORY_REASONING", "llm")
            ),
            memory_reflect_every=_normalize_positive_int(
                source.get("MEMORY_REFLECT_EVERY", "6"),
                "MEMORY_REFLECT_EVERY",
            ),
            memory_episode_ttl_days=_normalize_positive_int(
                source.get("MEMORY_EPISODE_TTL_DAYS", "30"),
                "MEMORY_EPISODE_TTL_DAYS",
            ),
            model_visual_requests=_normalize_bool(
                source.get("MODEL_VISUAL_REQUESTS", "true"),
                "MODEL_VISUAL_REQUESTS",
            ),
            mcp_config=_resolve_path(
                root, source.get("MCP_CONFIG", "mcp_servers.json")
            ),
            tool_workflows=tuple(
                name.strip()
                for name in source.get("TOOL_WORKFLOWS", "web_search").split(",")
                if name.strip()
            ),
            web_search_tool=source.get("WEB_SEARCH_TOOL", "").strip(),
            tool_timeout_seconds=float(source.get("TOOL_TIMEOUT_SECONDS", "15")),
            tool_max_rounds=_normalize_positive_int(
                source.get("TOOL_MAX_ROUNDS", "2"),
                "TOOL_MAX_ROUNDS",
            ),
            model_auto_download=_normalize_bool(
                source.get("MODEL_AUTO_DOWNLOAD", "true"),
                "MODEL_AUTO_DOWNLOAD",
            ),
            safety_region=_normalize_choice(
                source.get("SAFETY_REGION", "vn"),
                "SAFETY_REGION",
                ("vn", "us", "other"),
            ),
            safety_model_check=_normalize_bool(
                source.get("SAFETY_MODEL_CHECK", "true"),
                "SAFETY_MODEL_CHECK",
            ),
            safety_timeout_seconds=float(source.get("SAFETY_TIMEOUT_SECONDS", "3")),
            reply_during_safety=_normalize_bool(
                source.get("REPLY_DURING_SAFETY", "true"), "REPLY_DURING_SAFETY"
            ),
            reply_before_commit=_normalize_bool(
                source.get("REPLY_BEFORE_COMMIT", "true"), "REPLY_BEFORE_COMMIT"
            ),
            transcript_gate=_normalize_bool(
                source.get("TRANSCRIPT_GATE", "true"),
                "TRANSCRIPT_GATE",
            ),
            stt_max_chunk_seconds=_normalize_chunk_seconds(
                source.get("STT_MAX_CHUNK_SECONDS", "20")
            ),
            stt_preload=_normalize_bool(
                source.get("STT_PRELOAD", "false"),
                "STT_PRELOAD",
            ),
            stt_min_confidence_en=_min_confidence(
                source.get("STT_MIN_CONFIDENCE_EN"),
                source.get("STT_ENGINE_EN", "pipecat_whisper"),
            ),
            stt_min_confidence_vi=_min_confidence(
                source.get("STT_MIN_CONFIDENCE_VI"),
                source.get("STT_ENGINE_VI", "sherpa_zipformer"),
            ),
            tts_engine=_normalize_choice(
                source.get("TTS_ENGINE", "chotu").replace("-", "_"),
                "TTS_ENGINE",
                ("chotu", "piper", "vieneu_clone"),
            ),
            tts_chotu_model=_resolve_path(
                root,
                source.get("TTS_CHOTU_MODEL", "models/chotu/chotu_vi_int8.onnx"),
            ),
            tts_chotu_voice=_resolve_path(
                root, source.get("TTS_CHOTU_VOICE", "models/chotu/vn_clone.bin")
            ),
            tts_chotu_threads=_normalize_positive_int(
                source.get("TTS_CHOTU_THREADS", "1"), "TTS_CHOTU_THREADS"
            ),
            tts_chotu_languages=_normalize_languages(
                source.get("TTS_CHOTU_LANGUAGES", "en,vi"), "TTS_CHOTU_LANGUAGES"
            )
            or ("en", "vi"),
            tts_chotu_english=_normalize_choice(
                source.get("TTS_CHOTU_ENGLISH", "en-us").replace("_", "-"),
                "TTS_CHOTU_ENGLISH",
                ("en-us", "en-gb", "code-switch"),
            ),
            tts_styles=_normalize_bool(source.get("TTS_STYLES", "true"), "TTS_STYLES"),
            tts_clone_profile=_resolve_path(
                root,
                source.get("TTS_CLONE_PROFILE", "data/voice/clone_profile.json"),
            ),
            tts_clone_threads=_normalize_positive_int(
                source.get("TTS_CLONE_THREADS", "2"),
                "TTS_CLONE_THREADS",
            ),
            tts_clone_steps=_normalize_positive_int(
                source.get("TTS_CLONE_STEPS", "16"),
                "TTS_CLONE_STEPS",
            ),
            tts_clone_languages=_normalize_languages(
                source.get("TTS_CLONE_LANGUAGES", "auto"), "TTS_CLONE_LANGUAGES"
            ),
            spoken_languages=spoken_languages,
            companion_timezone=_normalize_timezone(
                source.get("COMPANION_TIMEZONE", "Asia/Ho_Chi_Minh")
            ),
            owner_recognition=_normalize_bool(
                source.get("OWNER_RECOGNITION", "true"), "OWNER_RECOGNITION"
            ),
            owner_only=_normalize_bool(source.get("OWNER_ONLY", "true"), "OWNER_ONLY"),
            speak_first=_normalize_bool(
                source.get("SPEAK_FIRST", "true"), "SPEAK_FIRST"
            ),
            auth_required=_normalize_bool(
                source.get("AUTH_REQUIRED", "false"), "AUTH_REQUIRED"
            ),
            session_days=_normalize_positive_int(
                source.get("SESSION_DAYS", "14"), "SESSION_DAYS"
            ),
            accounts_file=_resolve_path(
                root, source.get("ACCOUNTS_FILE") or str(data_dir / "accounts.json")
            ),
            profiles_dir=_resolve_path(
                root, source.get("PROFILES_DIR") or str(data_dir / "profiles")
            ),
            test_controls=_normalize_bool(
                source.get("TEST_CONTROLS", "false"), "TEST_CONTROLS"
            ),
            share_open_memories=_normalize_bool(
                source.get("SHARE_OPEN_MEMORIES", "true"), "SHARE_OPEN_MEMORIES"
            ),
            face_login=_normalize_bool(source.get("FACE_LOGIN", "false"), "FACE_LOGIN"),
            owner_profile=data_dir / "identity" / "owner.json",
            speaker_model=root / "assets" / "speaker" / "redimnet2_b3_vi.onnx",
            face_detector_model=models_dir / "identity" / "face_yunet.onnx",
            face_model=models_dir / "identity" / "face_sface.onnx",
            expression_model=models_dir / "identity" / "face_expression.onnx",
            tts_speaker_en=source.get("TTS_SPEAKER_EN", "").strip(),
            tts_speaker_vi=source.get("TTS_SPEAKER_VI", "").strip(),
        )

    @property
    def session_key_file(self) -> Path:
        return self.data_dir / "session.key"

    @property
    def trusted_devices_file(self) -> Path:
        return self.data_dir / "devices.json"

    @property
    def face_login_active(self) -> bool:
        """It opens accounts and compares samples, so it needs both."""
        return self.face_login and self.auth_required and self.owner_recognition

    def profile_files(self, account_id: str) -> tuple[Path, Path]:
        """Owner samples and memory database of an account's private folder."""
        folder = self.profiles_dir / account_id
        return folder / "owner.json", folder / "memory.db"

    def ensure_runtime_dirs(self) -> None:
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.lid_model.parent.mkdir(parents=True, exist_ok=True)
        self.stt_model_en.parent.mkdir(parents=True, exist_ok=True)
        self.stt_model_vi.parent.mkdir(parents=True, exist_ok=True)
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


def _normalize_compute_type(value: str) -> str:
    normalized = value.strip().lower()
    if normalized not in {"float32", "int8_float32", "int8"}:
        raise ValueError(
            "STT_COMPUTE_TYPE must be 'float32', 'int8_float32', or 'int8' "
            f"(received {value!r})"
        )
    return normalized


STT_ENGINES = (
    "pipecat_whisper",
    "sherpa_zipformer",
    "sherpa_parakeet",
    "sherpa_qwen3",
    "sherpa_cohere",
)


# Calibrated 2026-12-16 on real en/vi speech (clean, noisy, child) against
# noise-only clips. Whisper reports avg_logprob; transducers report mean token
# log-probability. LLM-decoder engines (qwen3, cohere) report no confidence.
DEFAULT_MIN_CONFIDENCE = {
    "pipecat_whisper": -1.0,
    "sherpa_zipformer": -0.45,
    "sherpa_parakeet": -0.4,
}


def _min_confidence(value: str | None, engine: str) -> float:
    if value is not None and value.strip():
        return float(value)
    return DEFAULT_MIN_CONFIDENCE.get(_normalize_stt_engine(engine), -1.0)


def _normalize_stt_engine(value: str) -> str:
    normalized = value.strip().lower().replace("-", "_")
    if normalized not in STT_ENGINES:
        raise ValueError(
            f"STT engines must be one of {', '.join(STT_ENGINES)} "
            f"(received {value!r})"
        )
    return normalized


def _normalize_bool(value: str, name: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be true or false (received {value!r})")


def _normalize_choice(value: str, name: str, allowed: tuple[str, ...]) -> str:
    normalized = value.strip().lower()
    if normalized not in allowed:
        raise ValueError(
            f"{name} must be one of {', '.join(allowed)} (received {value!r})"
        )
    return normalized


def _normalize_languages(value: str, name: str) -> tuple[str, ...] | None:
    if value.strip().lower() in {"", "auto"}:
        return None
    languages = tuple(
        sorted({part.strip().lower() for part in value.split(",") if part.strip()})
    )
    if not languages or not set(languages) <= {"en", "vi"}:
        raise ValueError(
            f"{name} must be auto or list en and/or vi (received {value!r})"
        )
    return languages


def _normalize_memory_embedding(value: str) -> str:
    normalized = value.strip().casefold()
    if normalized not in {"hashing", "minilm"}:
        raise ValueError(
            f"MEMORY_EMBEDDING must be 'hashing' or 'minilm' (received {value!r})"
        )
    return normalized


def _normalize_memory_reasoning(value: str) -> str:
    normalized = value.strip().lower()
    if normalized not in {"llm", "rules"}:
        raise ValueError(
            "MEMORY_REASONING must be 'llm' or 'rules' " f"(received {value!r})"
        )
    return normalized


def available_cpus() -> int:
    """CPUs this process may run on (CPU affinity / container quota aware)."""

    with suppress(AttributeError, OSError):
        return max(1, len(os.sched_getaffinity(0)))
    return max(1, os.cpu_count() or 1)


def _cpu_threads(value: str, name: str) -> int:
    """Explicit thread count, or the available CPUs capped at 4.

    More threads than CPUs makes inference slower, not faster: on a 2 vCPU
    server Whisper Tiny language ID took ~720 ms with 4 threads, ~490 ms with 2.
    """

    if value.strip():
        return _normalize_positive_int(value, name)
    return min(4, available_cpus())


def _normalize_positive_int(value: str, name: str) -> int:
    number = int(value)
    if number < 1:
        raise ValueError(f"{name} must be at least 1 (received {value!r})")
    return number


def _normalize_chunk_seconds(value: str) -> float:
    seconds = float(value)
    if seconds != 0 and seconds < 5:
        raise ValueError(
            "STT_MAX_CHUNK_SECONDS must be 0 (off) or at least 5 "
            f"(received {value!r})"
        )
    return seconds


def _normalize_confidence(value: str) -> float:
    confidence = float(value)
    if not 0.0 <= confidence <= 1.0:
        raise ValueError(
            "LID_MIN_CONFIDENCE must be between 0 and 1 " f"(received {value!r})"
        )
    return confidence


def _normalize_timezone(value: str) -> str:
    name = value.strip()
    try:
        ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError(
            f"COMPANION_TIMEZONE must be an IANA zone (received {value!r})"
        ) from exc
    return name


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


def _optional_token_limit(value: str) -> int | None:
    """Empty or 0 means no cap: replies end on their own; barge-in stops them."""
    stripped = value.strip()
    if not stripped:
        return None
    limit = int(stripped)
    if limit < 0:
        raise ValueError(f"LLM_MAX_TOKENS must be 0 or positive (received {value!r})")
    return limit or None


def shell_overrides(dotenv_path: Path, environ: Mapping[str, str]) -> list[str]:
    """Names of .env settings that the shell environment overrides.

    ``load_dotenv`` never replaces variables already exported in the shell, so
    a terminal that once exported old values keeps using them after .env
    changes. Only names are returned so secrets never reach the logs.
    """

    if not dotenv_path.is_file():
        return []
    return sorted(
        name
        for name, value in dotenv_values(dotenv_path).items()
        if value is not None and name in environ and environ[name] != value
    )


def warn_shell_overrides(dotenv_path: Path, environ: Mapping[str, str]) -> None:
    names = shell_overrides(dotenv_path, environ)
    if names:
        logger.warning(
            "Shell environment overrides .env for %s; unset them or start the "
            "app from a new terminal to use the .env values.",
            ", ".join(names),
        )
