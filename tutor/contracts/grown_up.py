from pydantic import BaseModel, Field

from tutor.contracts.auth import MAX_PASSWORD_CHARS


class GrownUpStatus(BaseModel):
    pin_set: bool
    # True without a PIN: then nothing is locked.
    unlocked: bool
    seconds_left: int
    # Whether the account's password can set a new PIN (servers with login).
    has_password: bool


class PinRequest(BaseModel):
    pin: str = Field(max_length=16)
    password: str | None = Field(default=None, max_length=MAX_PASSWORD_CHARS)
