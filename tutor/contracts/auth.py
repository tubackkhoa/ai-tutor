from pydantic import BaseModel, Field

MAX_PASSWORD_CHARS = 256


class LoginRequest(BaseModel):
    profile: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=MAX_PASSWORD_CHARS)


class SessionResponse(BaseModel):
    profile: str
    display_name: str
    face_login: bool
