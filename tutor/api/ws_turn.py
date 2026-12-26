from __future__ import annotations

import asyncio
import logging
from contextlib import aclosing
from dataclasses import asdict

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from tutor.api.session import services
from tutor.application.events import (
    AudioChunk,
    EmptyTranscript,
    ExpressionShown,
    NameCalled,
    TextDelta,
    TextDone,
    Transcript,
    TtsDone,
    TtsStarted,
    TurnError,
    TurnInfo,
    VisualInputRequested,
)
from tutor.application.vision_orchestrator import VisualInputResolution
from tutor.contracts.ws_turn import (
    EmptyTranscriptEvent,
    ErrorEvent,
    ExpressionEvent,
    NameCalledEvent,
    TextDeltaEvent,
    TextDoneEvent,
    TranscriptEvent,
    TtsDoneEvent,
    TtsErrorEvent,
    TtsStartEvent,
    TurnCommit,
    TurnConfig,
    TurnInfoEvent,
    VisionRequestEvent,
    VisionResponse,
)

router = APIRouter()
logger = logging.getLogger(__name__)

# A provisional turn is committed or cancelled within the browser's end-of-speech
# silence (about one second); anything slower is a stalled client.
COMMIT_TIMEOUT_SECONDS = 20.0


@router.websocket("/ws/turn")
async def websocket_turn(websocket: WebSocket) -> None:
    await websocket.accept()
    commit_task: asyncio.Task[bool] | None = None

    try:
        raw_config = await websocket.receive_text()
        try:
            config = TurnConfig.model_validate_json(raw_config)
        except ValidationError as exc:
            await websocket.send_json(
                ErrorEvent(message=f"Invalid turn config: {exc}").model_dump()
            )
            return

        if not getattr(websocket.app.state.settings, "test_controls", False):
            config = config.model_copy(update={"respond_to": None})
        audio_bytes = (
            await websocket.receive_bytes() if config.input_mode == "audio" else None
        )
        turn_service = services(websocket).turn_service
        commit_task = (
            asyncio.create_task(_receive_commit(websocket))
            if config.await_commit
            else None
        )

        async def wait_for_commit() -> bool:
            if commit_task is None:
                return True
            try:
                return await asyncio.wait_for(
                    asyncio.shield(commit_task), COMMIT_TIMEOUT_SECONDS
                )
            except TimeoutError:
                return False

        async def resolve_visual(
            request: VisualInputRequested,
        ) -> VisualInputResolution:
            try:
                raw_response = await asyncio.wait_for(
                    websocket.receive_text(),
                    timeout=request.timeout_seconds,
                )
                response = VisionResponse.model_validate_json(raw_response)
            except TimeoutError:
                return VisualInputResolution(
                    unavailable_reason=(
                        "Hết thời gian chờ hình ảnh. Hãy bật Camera Ready, "
                        "tải ảnh lên hoặc thử lại."
                    )
                )
            except (ValidationError, ValueError) as exc:
                return VisualInputResolution(
                    unavailable_reason=f"Phản hồi hình ảnh không hợp lệ: {exc}"
                )

            if response.request_id != request.request_id:
                return VisualInputResolution(
                    unavailable_reason="Phản hồi hình ảnh không khớp yêu cầu."
                )
            return VisualInputResolution(
                images=tuple(response.images),
                unavailable_reason=response.unavailable_reason,
            )

        async with aclosing(
            turn_service.stream(
                config,
                audio_bytes,
                resolve_visual,
                commit=wait_for_commit if commit_task is not None else None,
            )
        ) as events:
            async for event in events:
                if isinstance(event, AudioChunk):
                    await websocket.send_bytes(event.data)
                else:
                    await websocket.send_json(_wire_payload(event))
    except WebSocketDisconnect:
        return
    except Exception as exc:  # noqa: BLE001 - WebSocket boundary must report failures
        try:
            await websocket.send_json(ErrorEvent(message=str(exc)).model_dump())
        except Exception:  # peer may already be disconnected
            logger.debug("Could not send WebSocket error", exc_info=True)
    finally:
        if commit_task is not None and not commit_task.done():
            commit_task.cancel()
        try:
            await websocket.close()
        except Exception:  # socket may already be closed
            logger.debug("Could not close WebSocket cleanly", exc_info=True)


async def _receive_commit(websocket: WebSocket) -> bool:
    """True when the browser commits a provisional turn; False to drop it."""
    try:
        raw = await websocket.receive_text()
        return TurnCommit.model_validate_json(raw).type == "commit"
    except (WebSocketDisconnect, ValidationError, ValueError, RuntimeError):
        return False


def _wire_payload(
    event: (
        Transcript
        | NameCalled
        | ExpressionShown
        | TextDelta
        | TtsStarted
        | TextDone
        | TtsDone
        | EmptyTranscript
        | TurnInfo
        | VisualInputRequested
        | TurnError
    ),
) -> dict[str, object]:
    if isinstance(event, Transcript):
        return TranscriptEvent(text=event.text).model_dump()
    if isinstance(event, NameCalled):
        return NameCalledEvent(only_name=event.only_name).model_dump()
    if isinstance(event, ExpressionShown):
        return ExpressionEvent(
            id=event.id, intensity=event.intensity, sentence=event.sentence
        ).model_dump()
    if isinstance(event, TextDelta):
        return TextDeltaEvent(delta=event.delta).model_dump()
    if isinstance(event, TtsStarted):
        return TtsStartEvent(sample_rate=event.sample_rate).model_dump()
    if isinstance(event, TextDone):
        return TextDoneEvent(
            reply=event.reply,
            speech_text=event.speech_text,
            model_used=event.model_used,
            behavior_mode=event.behavior_mode,
            screen_expression=event.screen_expression,
            active_capabilities=list(event.active_capabilities),
            ends_session=event.ends_session,
        ).model_dump()
    if isinstance(event, TtsDone):
        return TtsDoneEvent().model_dump()
    if isinstance(event, EmptyTranscript):
        return EmptyTranscriptEvent(reason=event.reason).model_dump(exclude_none=True)
    if isinstance(event, TurnInfo):
        return TurnInfoEvent(**asdict(event)).model_dump()
    if isinstance(event, VisualInputRequested):
        return VisionRequestEvent(
            request_id=event.request_id,
            reason=event.reason,
            prefer_recent=event.prefer_recent,
            max_age_ms=event.max_age_ms,
            max_images=event.max_images,
            allow_upload=event.allow_upload,
            timeout_seconds=event.timeout_seconds,
            message=event.message,
        ).model_dump()
    if isinstance(event, TurnError):
        message_type = TtsErrorEvent if event.kind == "tts_error" else ErrorEvent
        return message_type(message=event.message).model_dump()
    raise TypeError(f"Unsupported turn event: {type(event)!r}")
