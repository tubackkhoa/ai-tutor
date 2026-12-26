import asyncio
import base64

from fastapi import APIRouter, HTTPException, Request

from tutor.api.session import services
from tutor.application.scene import describe_faces
from tutor.contracts.vision import (
    LiveVisionObservationResponse,
    LiveVisionObserveRequest,
    LookRequest,
    LookResponse,
)
from tutor.ports.errors import ProviderUnavailableError

router = APIRouter(prefix="/api/vision")


@router.post("/observe", response_model=LiveVisionObservationResponse)
async def observe_frame(
    payload: LiveVisionObserveRequest,
    request: Request,
) -> LiveVisionObservationResponse:
    # Who is around, from the same frame; the picture itself is not kept. The
    # vision model cannot know the owner, so its description gets the answer.
    faces = await asyncio.to_thread(
        services(request).scene.look,
        payload.conversation_id,
        base64.b64decode(payload.image.data),
    )
    try:
        summary = await request.app.state.vision_manager.observe_live(
            image=payload.image,
            question=payload.question,
            prior_context=payload.prior_context,
        )
    except ProviderUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                "Vision model unavailable. Pull the configured VISION_MODEL "
                f"or choose another model: {exc}"
            ),
        ) from exc

    return LiveVisionObservationResponse(
        summary=f"{describe_faces(faces)} {summary}".strip(),
        frame_id=payload.image.id or "frame",
        captured_at=payload.image.captured_at,
        model=request.app.state.vision_manager.model_name,
    )


@router.post("/look", response_model=LookResponse)
async def look(payload: LookRequest, request: Request) -> LookResponse:
    """Local face check of a Live Vision frame: no AI service sees the picture."""
    scene = services(request).scene
    faces = await asyncio.to_thread(
        scene.look, payload.conversation_id, base64.b64decode(payload.image.data)
    )
    if faces is None:
        return LookResponse()
    mood = (
        scene.mood_to_ask_about(payload.conversation_id)
        if request.app.state.settings.speak_first
        else None
    )
    return LookResponse(
        looked=True,
        people=faces.count,
        owner=faces.owner,
        ask_about=mood.value if mood else None,
    )
