from __future__ import annotations

import base64
import binascii
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

MAX_HISTORY_CONTENT_CHARS = 16_000


class HistoryMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: Literal["user", "assistant"]
    content: str = Field(max_length=MAX_HISTORY_CONTENT_CHARS)

    @field_validator("content", mode="before")
    @classmethod
    def _trim_long_content(cls, value: object) -> object:
        # Replies are uncapped, so an old long reply is trimmed for context
        # instead of rejecting the next turn.
        if isinstance(value, str) and len(value) > MAX_HISTORY_CONTENT_CHARS:
            return value[:MAX_HISTORY_CONTENT_CHARS]
        return value


class ImageAttachment(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = Field(default="", max_length=100)
    mime_type: Literal["image/jpeg", "image/png", "image/webp"] = "image/jpeg"
    data: str = Field(min_length=16, max_length=5_600_000)
    source: Literal["camera", "upload", "live"] = "camera"
    captured_at: float = Field(gt=0)
    width: int | None = Field(default=None, ge=1, le=8192)
    height: int | None = Field(default=None, ge=1, le=8192)

    @field_validator("data")
    @classmethod
    def validate_base64(cls, value: str) -> str:
        if value.startswith("data:"):
            _, _, value = value.partition(",")
        try:
            decoded = base64.b64decode(value, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ValueError("Image data must be valid base64") from exc
        if len(decoded) > 4_000_000:
            raise ValueError("Image attachment exceeds 4 MB")
        return value


MAX_HISTORY_MESSAGES = 20
# Larger payloads are malformed or abusive rather than a long conversation.
MAX_RAW_HISTORY_MESSAGES = 200


class TurnConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    @field_validator("history", mode="before")
    @classmethod
    def keep_recent_history(cls, value: Any) -> Any:
        """Keep the newest messages so a long session never blocks new turns."""
        if not isinstance(value, list):
            return value
        if len(value) > MAX_RAW_HISTORY_MESSAGES:
            raise ValueError(
                f"History must contain at most {MAX_RAW_HISTORY_MESSAGES} messages"
            )
        return value[-MAX_HISTORY_MESSAGES:]

    type: Literal["config"] = "config"
    input_mode: Literal["audio", "text"] = "audio"
    text: str | None = Field(default=None, max_length=16_000)
    history: list[HistoryMessage] = Field(
        default_factory=list,
        max_length=MAX_HISTORY_MESSAGES,
    )
    system_prompt: str | None = Field(default=None, max_length=32_000)
    filename: str = Field(default="recording.wav", max_length=255)
    conversation_id: str = Field(default="local-session", max_length=100)
    attachments: list[ImageAttachment] = Field(default_factory=list, max_length=4)
    camera_mode: Literal["off", "ready", "live"] = "off"
    live_visual_context: str | None = Field(default=None, max_length=8_000)
    live_visual_updated_at: float | None = Field(default=None, gt=0)
    # Age of the browser's newest cached frame; lets follow-ups ("what color is
    # it?") reuse a photo without treating general questions as visual.
    recent_visual_age_ms: int | None = Field(default=None, ge=0, le=86_400_000)
    # Audio sent early, when the speaker first pauses: transcribe it now, but
    # start the reply only after a TurnCommit "commit" (the pause was the end
    # of the utterance). "cancel" or a closed socket drops the turn.
    await_commit: bool = False
    # DORA speaks first: the owner said nothing, but Live Vision saw this mood in
    # the attached frame. No transcript event is sent for such a turn.
    initiative: Literal["laughing", "sad"] | None = None
    # The browser shows a face and understands "expression" and "name_called".
    expressions: bool = False
    # Send "turn_info" at the end of the turn.
    debug: bool = False
    # Test controls only: who gets an answer. None follows the server's OWNER_ONLY.
    respond_to: Literal["owner", "everyone"] | None = None
    # Simulated sounds in this clip. Such a turn leaves no memory unless allowed.
    simulated: list[
        Literal["voice_high", "voice_low", "dog", "cat", "bird", "tv", "fan"]
    ] = Field(default_factory=list, max_length=8)
    remember_simulated: bool = False

    @field_validator("filename")
    @classmethod
    def normalize_filename(cls, value: str) -> str:
        return value.strip() or "recording.wav"

    @model_validator(mode="after")
    def validate_input(self) -> TurnConfig:
        if self.initiative and (self.input_mode != "text" or not self.attachments):
            raise ValueError("initiative needs text mode and the camera frame")
        if (
            self.input_mode == "text"
            and not self.initiative
            and not (self.text or "").strip()
        ):
            raise ValueError("Text input cannot be empty")
        if self.await_commit and self.input_mode != "audio":
            raise ValueError("await_commit needs audio input")
        return self

    @property
    def suffix(self) -> str:
        suffix = Path(self.filename).suffix
        return suffix if 1 < len(suffix) <= 10 else ".wav"


class TranscriptEvent(BaseModel):
    type: Literal["transcript"] = "transcript"
    text: str


class NameCalledEvent(BaseModel):
    type: Literal["name_called"] = "name_called"
    only_name: bool


class ExpressionEvent(BaseModel):
    type: Literal["expression"] = "expression"
    id: str
    intensity: Literal[1, 2, 3]
    sentence: int


class TextDeltaEvent(BaseModel):
    type: Literal["text_delta"] = "text_delta"
    delta: str


class TtsStartEvent(BaseModel):
    type: Literal["tts_start"] = "tts_start"
    sample_rate: int
    channels: Literal[1] = 1
    format: Literal["pcm_s16le"] = "pcm_s16le"


class TextDoneEvent(BaseModel):
    type: Literal["text_done"] = "text_done"
    reply: str
    speech_text: str
    model_used: str
    behavior_mode: str = "conversation"
    screen_expression: str = "warm"
    active_capabilities: list[str] = Field(default_factory=list)
    # True after a goodbye: close the session once the reply has been played.
    ends_session: bool = False


class TtsDoneEvent(BaseModel):
    type: Literal["tts_done"] = "tts_done"


class EmptyTranscriptEvent(BaseModel):
    type: Literal["empty_transcript"] = "empty_transcript"
    # Sent only when the turn was ignored on purpose.
    reason: Literal["not_owner", "not_addressed", "nothing_to_say"] | None = None


class TurnInfoEvent(BaseModel):
    """Why DORA answered or not. No field may hold anything that was said."""

    type: Literal["turn_info"] = "turn_info"
    turn_id: str
    at: float
    speaker: Literal["owner", "other", "unsure"] | None
    speaker_score: float | None
    voiced_seconds: float | None
    noise_index: float
    stt_confidence: float | None
    decision: Literal[
        "replied",
        "name_only",
        "safety",
        "ignored_not_owner",
        "ignored_not_addressed",
        "ignored_noise",
        "stopped",
    ]
    memory_scope: Literal["all", "open", "none"]
    behavior: Literal["answer", "ask_again", "open_up", "observe", "silent"] = "observe"
    reason: str = ""
    rejected: list[str] = Field(default_factory=list)
    intent: str = "unclear"
    steps: list[str] = Field(default_factory=list)
    simulated: list[str]
    interrupted: bool
    ms: dict[str, int]


class ErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    message: str


class TtsErrorEvent(BaseModel):
    type: Literal["tts_error"] = "tts_error"
    message: str


class VisionRequestEvent(BaseModel):
    type: Literal["vision_request"] = "vision_request"
    request_id: str
    reason: str
    prefer_recent: bool
    max_age_ms: int
    max_images: int = 1
    allow_upload: bool = True
    timeout_seconds: float = 30.0
    message: str


class TurnCommit(BaseModel):
    """Ends a provisional audio turn: go on with the reply, or drop the turn."""

    model_config = ConfigDict(extra="ignore")

    type: Literal["commit", "cancel"]


class VisionResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: Literal["vision_response"] = "vision_response"
    request_id: str
    images: list[ImageAttachment] = Field(default_factory=list, max_length=4)
    unavailable_reason: str | None = Field(default=None, max_length=1_000)


class HealthResponse(BaseModel):
    ok: bool = True
    # Deprecated compatibility alias for pre-DeepSeek clients.
    ollama: bool
    llm: bool
    llm_provider: str
    llm_model: str
    voice_files_present: bool
    stt_model: str
    lid_model: str
    stt_model_en: str
    stt_model_vi: str
    stt_engine_en: str
    stt_engine_vi: str
    supported_languages: list[str] = Field(
        default_factory=lambda: ["en", "vi"],
    )
    stt_available: bool
    stt_error: str | None = None
    tts_model: str
    tts_error: str | None = None
    vision_model: str
    vision_available: bool
    tools: list[str] = Field(default_factory=list)
    # "langgraph" once the child-safety flow compiled, "rules" if it could not.
    safety_flow: str = "rules"
    safety_classifier: bool = False
    tts_streaming: bool = True
    memory_enabled: bool = True
    # "llm": Hindsight-style retain/reflect is active; "rules": pattern-only.
    memory_reasoning: Literal["llm", "rules"] = "rules"
    live_vision_interval_seconds: int
    visual_context_ttl_seconds: int
    default_system_prompt: str


WireMessage = (
    TranscriptEvent
    | TextDeltaEvent
    | TtsStartEvent
    | TextDoneEvent
    | TtsDoneEvent
    | EmptyTranscriptEvent
    | NameCalledEvent
    | ExpressionEvent
    | ErrorEvent
    | TtsErrorEvent
    | VisionRequestEvent
)
