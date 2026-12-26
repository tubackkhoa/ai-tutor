from pydantic import BaseModel

from tutor.contracts.ws_turn import ImageAttachment


class IdentityStatusResponse(BaseModel):
    voice_samples: int
    face_samples: int
    # Recorded for an earlier voice model: they no longer count.
    voice_outdated: bool = False


class FaceEnrollRequest(BaseModel):
    image: ImageAttachment
