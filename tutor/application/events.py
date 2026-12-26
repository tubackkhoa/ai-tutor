from dataclasses import dataclass, field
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
    # They said goodbye: the browser closes the session once this has been heard.
    ends_session: bool = False


@dataclass(frozen=True, slots=True)
class TtsDone:
    pass


@dataclass(frozen=True, slots=True)
class EmptyTranscript:
    # "not_owner": someone else spoke. "nothing_to_say": DORA chose not to open
    # a conversation herself.
    # "not_addressed": people talking to each other; may follow a transcript.
    reason: Literal["not_owner", "not_addressed", "nothing_to_say"] | None = None


Decision = Literal[
    "replied",
    "name_only",
    "safety",
    "ignored_not_owner",
    "ignored_not_addressed",
    "ignored_noise",
    "stopped",
]


@dataclass(slots=True)
class TurnInfo:
    """Why DORA answered or stayed silent. Never holds anything that was said."""

    turn_id: str
    at: float
    speaker: str | None = None
    speaker_score: float | None = None
    voiced_seconds: float | None = None
    noise_index: float = 0.0
    stt_confidence: float | None = None
    decision: Decision = "replied"
    memory_scope: str = "none"
    # What the dialogue flow chose, why, and what it turned down: codes from
    # domain/dialogue_steps.py and orchestration/dialogue_flow.py.
    behavior: str = "observe"
    reason: str = ""
    rejected: tuple[str, ...] = ()
    intent: str = "unclear"
    steps: tuple[str, ...] = ()
    simulated: tuple[str, ...] = ()
    # The person spoke again (or left) before DORA finished.
    interrupted: bool = False
    ms: dict[str, int] = field(default_factory=dict)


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
    | TurnInfo
    | VisualInputRequested
    | TurnError
)
