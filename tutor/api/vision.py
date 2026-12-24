import asyncio
import base64

from fastapi import APIRouter, HTTPException, Request

from tutor.contracts.vision import (
    LiveVisionObservationResponse,
    LiveVisionObserveRequest,
)
from tutor.ports.errors import ProviderUnavailableError

router = APIRouter(prefix="/api/vision")


@router.post("/observe", response_model=LiveVisionObservationResponse)
async def observe_frame(
    payload: LiveVisionObserveRequest,
    request: Request,
) -> LiveVisionObservationResponse:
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

    # Who is around, from the same frame; the picture itself is not kept.
    await asyncio.to_thread(
        request.app.state.scene.look,
        payload.conversation_id,
        base64.b64decode(payload.image.data),
    )
    return LiveVisionObservationResponse(
        summary=summary,
        frame_id=payload.image.id or "frame",
        captured_at=payload.image.captured_at,
        model=request.app.state.vision_manager.model_name,
    )
