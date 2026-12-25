from typing import Literal

from pydantic import BaseModel, Field

MAX_PASSWORD_CHARS = 256


class LoginRequest(BaseModel):
    profile: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=MAX_PASSWORD_CHARS)
    # Ignored unless FACE_LOGIN=true.
    trust_device: bool = False


class SessionResponse(BaseModel):
    profile: str
    display_name: str
    face_login: bool
    test_controls: bool


class ChallengeResponse(BaseModel):
    challenge_id: str
    phrase: str
    action: Literal["turn_left", "turn_right"]
    expires_in: int
