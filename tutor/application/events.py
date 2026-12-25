from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class Transcript:
    text: str


@dataclass(frozen=True, slots=True)
class NameCalled:
    # The person said DORA's name and nothing else.
    only_name: bool


@dataclass(frozen=True, slots=True)
class ExpressionShown:
    """The face for a sentence; comes before that sentence's first audio."""

    id: str
    intensity: int
    sentence: int


@dataclass(frozen=True, slots=True)
class TextDelta:
    delta: str


@dataclass(frozen=True, slots=True)
class TtsStarted:
    sample_rate: int


@dataclass(frozen=True, slots=True)
class AudioChunk:
    data: bytes


@dataclass(frozen=True, slots=True)
class TextDone:
    reply: str
    speech_text: str
    model_used: str
    behavior_mode: str = "conversation"
    screen_expression: str = "warm"
    active_capabilities: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class TtsDone:
    pass


@dataclass(frozen=True, slots=True)
class EmptyTranscript:
    # "not_owner": someone else spoke. "nothing_to_say": DORA chose not to open
    # a conversation herself.
    reason: Literal["not_owner", "nothing_to_say"] | None = None


@dataclass(frozen=True, slots=True)
class VisualInputRequested:
    request_id: str
    reason: str
    prefer_recent: bool
    max_age_ms: int
    max_images: int
    allow_upload: bool = True
    timeout_seconds: float = 30.0
    message: str = "Cần một hình ảnh để trả lời câu hỏi này."


@dataclass(frozen=True, slots=True)
class TurnError:
    message: str
    kind: str = "error"


TurnEvent = (
    Transcript
    | NameCalled
    | ExpressionShown
    | TextDelta
    | TtsStarted
    | AudioChunk
    | TextDone
    | TtsDone
    | EmptyTranscript
    | VisualInputRequested
    | TurnError
)
