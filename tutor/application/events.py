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


@dataclass(frozen=True, slots=True)
class TtsDone:
    pass


@dataclass(frozen=True, slots=True)
class EmptyTranscript:
    pass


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
    | TurnError
)
