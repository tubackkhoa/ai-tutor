from pydantic import BaseModel

from tutor.contracts.ws_turn import ImageAttachment


class IdentityStatusResponse(BaseModel):
    voice_samples: int
    face_samples: int


class FaceEnrollRequest(BaseModel):
    image: ImageAttachment
