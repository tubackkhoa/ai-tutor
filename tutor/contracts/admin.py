from pydantic import BaseModel

from tutor.contracts.ws_turn import TurnInfoEvent


class TurnLogResponse(BaseModel):
    items: list[TurnInfoEvent]


class AdminStatusResponse(BaseModel):
    profile: str
    # The server's defaults; the test page may override who gets an answer.
    owner_only: bool
    share_open_memories: bool
