from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Transcript:
    text: str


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
    # Scenario agents only: the workflow stage the next turn will run in.
    agent_stage: str | None = None


@dataclass(frozen=True, slots=True)
class TtsDone:
    pass


@dataclass(frozen=True, slots=True)
class EmptyTranscript:
    pass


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
class AgentStep:
    """A scenario agent's finished tool call, for the activity panel."""

    tool: str
    status: str
    summary: str
    stage: str


@dataclass(frozen=True, slots=True)
class TurnError:
    message: str
    kind: str = "error"


TurnEvent = (
    Transcript
    | TextDelta
    | TtsStarted
    | AudioChunk
    | TextDone
    | TtsDone
    | EmptyTranscript
    | VisualInputRequested
    | AgentStep
    | TurnError
)
