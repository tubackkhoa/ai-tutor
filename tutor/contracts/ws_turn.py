from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class HistoryMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: Literal["user", "assistant"]
    content: str = Field(max_length=16_000)


class TurnConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: Literal["config"] = "config"
    history: list[HistoryMessage] = Field(default_factory=list)
    system_prompt: str | None = Field(default=None, max_length=32_000)
    filename: str = Field(default="recording.wav", max_length=255)

    @field_validator("filename")
    @classmethod
    def normalize_filename(cls, value: str) -> str:
        return value.strip() or "recording.wav"

    @property
    def suffix(self) -> str:
        suffix = Path(self.filename).suffix
        return suffix if 1 < len(suffix) <= 10 else ".wav"


class TranscriptEvent(BaseModel):
    type: Literal["transcript"] = "transcript"
    text: str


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


class TtsDoneEvent(BaseModel):
    type: Literal["tts_done"] = "tts_done"


class EmptyTranscriptEvent(BaseModel):
    type: Literal["empty_transcript"] = "empty_transcript"


class ErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    message: str


class TtsErrorEvent(BaseModel):
    type: Literal["tts_error"] = "tts_error"
    message: str


class HealthResponse(BaseModel):
    ok: bool = True
    ollama: bool
    voice_files_present: bool
    stt_model: str
    tts_model: str
    tts_streaming: bool = True
    default_system_prompt: str


WireMessage = (
    TranscriptEvent
    | TextDeltaEvent
    | TtsStartEvent
    | TextDoneEvent
    | TtsDoneEvent
    | EmptyTranscriptEvent
    | ErrorEvent
    | TtsErrorEvent
)
