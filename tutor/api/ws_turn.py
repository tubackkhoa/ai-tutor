from __future__ import annotations

import logging
from contextlib import aclosing

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from tutor.application.events import (
    AudioChunk,
    EmptyTranscript,
    TextDelta,
    TextDone,
    Transcript,
    TtsDone,
    TtsStarted,
    TurnError,
)
from tutor.contracts.ws_turn import (
    EmptyTranscriptEvent,
    ErrorEvent,
    TextDeltaEvent,
    TextDoneEvent,
    TranscriptEvent,
    TtsDoneEvent,
    TtsErrorEvent,
    TtsStartEvent,
    TurnConfig,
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

        audio_bytes = await websocket.receive_bytes()
        turn_service = websocket.app.state.turn_service

        async with aclosing(turn_service.stream(config, audio_bytes)) as events:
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
        ).model_dump()
    if isinstance(event, TtsDone):
        return TtsDoneEvent().model_dump()
    if isinstance(event, EmptyTranscript):
        return EmptyTranscriptEvent().model_dump()
    if isinstance(event, TurnError):
        message_type = TtsErrorEvent if event.kind == "tts_error" else ErrorEvent
        return message_type(message=event.message).model_dump()
    raise TypeError(f"Unsupported turn event: {type(event)!r}")
