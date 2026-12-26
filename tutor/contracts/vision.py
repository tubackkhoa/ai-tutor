from typing import Literal

from pydantic import BaseModel, Field

from tutor.contracts.ws_turn import ImageAttachment


class LiveVisionObserveRequest(BaseModel):
    conversation_id: str = Field(default="local-session", max_length=100)
    image: ImageAttachment
    question: str = Field(
        default="Describe the current scene briefly.", max_length=2_000
    )
    prior_context: str | None = Field(default=None, max_length=8_000)


class LookRequest(BaseModel):
    conversation_id: str = Field(default="local-session", max_length=100)
    image: ImageAttachment


class LookResponse(BaseModel):
    # False: no face is registered, so nobody looked and ``people`` says nothing.
    looked: bool = False
    people: int = 0
    owner: bool = False
    # Set when DORA may ask the owner about it, unprompted.
    ask_about: Literal["laughing", "sad"] | None = None


class LiveVisionObservationResponse(BaseModel):
    summary: str
    frame_id: str
    captured_at: float
    model: str
