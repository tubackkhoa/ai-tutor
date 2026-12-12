from __future__ import annotations

import asyncio
import logging
from contextlib import aclosing

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from tutor.application.events import (
    AgentStep,
    AudioChunk,
    EmptyTranscript,
    TextDelta,
    TextDone,
    Transcript,
    TtsDone,
    TtsStarted,
    TurnError,
    VisualInputRequested,
)
from tutor.application.vision_orchestrator import VisualInputResolution
from tutor.contracts.ws_turn import (
    AgentStepEvent,
    EmptyTranscriptEvent,
    ErrorEvent,
    TextDeltaEvent,
    TextDoneEvent,
    TranscriptEvent,
    TtsDoneEvent,
    TtsErrorEvent,
    TtsStartEvent,
    TurnConfig,
    VisionRequestEvent,
    VisionResponse,
)

router = APIRouter()
logger = logging.getLogger(__name__)


@router.websocket("/ws/turn")
async def websocket_turn(websocket: WebSocket) -> None:
    await websocket.accept()

    try:
        raw_config = await websocket.receive_text()
        try:
            config = TurnConfig.model_validate_json(raw_config)
        except ValidationError as exc:
            await websocket.send_json(
                ErrorEvent(message=f"Invalid turn config: {exc}").model_dump()
            )
            return

        audio_bytes = (
            await websocket.receive_bytes() if config.input_mode == "audio" else None
        )
        turn_service = websocket.app.state.turn_service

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
            turn_service.stream(config, audio_bytes, resolve_visual)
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
        try:
            await websocket.close()
        except Exception:  # socket may already be closed
            logger.debug("Could not close WebSocket cleanly", exc_info=True)


def _wire_payload(
    event: (
        Transcript
        | TextDelta
        | TtsStarted
        | TextDone
        | TtsDone
        | EmptyTranscript
        | VisualInputRequested
        | AgentStep
        | TurnError
    ),
) -> dict[str, object]:
    if isinstance(event, Transcript):
        return TranscriptEvent(text=event.text).model_dump()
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
            agent_stage=event.agent_stage,
        ).model_dump()
    if isinstance(event, TtsDone):
        return TtsDoneEvent().model_dump()
    if isinstance(event, EmptyTranscript):
        return EmptyTranscriptEvent().model_dump()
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
    if isinstance(event, AgentStep):
        return AgentStepEvent(
            tool=event.tool,
            status="ok" if event.status == "ok" else "error",
            summary=event.summary,
            stage=event.stage,
        ).model_dump()
    if isinstance(event, TurnError):
        message_type = TtsErrorEvent if event.kind == "tts_error" else ErrorEvent
        return message_type(message=event.message).model_dump()
    raise TypeError(f"Unsupported turn event: {type(event)!r}")
