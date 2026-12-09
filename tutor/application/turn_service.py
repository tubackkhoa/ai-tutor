from __future__ import annotations

import asyncio
import queue
import tempfile
import threading
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from subprocess import CalledProcessError

from tutor.application.behavior_orchestrator import (
    BehaviorOrchestrator,
    TurnBehavior,
)
from tutor.application.conversation_orchestrator import ConversationOrchestrator
from tutor.application.events import (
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
from tutor.application.text_stream import SentenceTTSSplitter
from tutor.application.vision_orchestrator import (
    VisualInputResolution,
    resolve_visual_images,
)
from tutor.contracts.ws_turn import TurnConfig
from tutor.domain.speech_text import (
    clean_for_tts,
    extract_speech_for_tts,
    normalize_transcript,
)
from tutor.ports.audio import AudioProcessor
from tutor.ports.errors import ProviderUnavailableError
from tutor.ports.stt import SpeechToText
from tutor.ports.tts import StreamingTextToSpeech

_QUEUE_DONE = object()
VisualResolver = Callable[
    [VisualInputRequested],
    Awaitable[VisualInputResolution],
]


class TurnService:
    """Orchestrate one audio/text + vision + memory + response turn."""

    def __init__(
        self,
        *,
        audio: AudioProcessor,
        stt: SpeechToText,
        tts: StreamingTextToSpeech,
        conversation: ConversationOrchestrator,
        behavior_orchestrator: BehaviorOrchestrator,
        visual_request_timeout_seconds: float = 30.0,
        max_attachment_bytes: int = 4_000_000,
    ) -> None:
        self._audio = audio
        self._stt = stt
        self._tts = tts
        self._conversation = conversation
        self._behavior_orchestrator = behavior_orchestrator
        self._visual_request_timeout_seconds = visual_request_timeout_seconds
        self._max_attachment_bytes = max_attachment_bytes

    async def stream(
        self,
        config: TurnConfig,
        audio_bytes: bytes | None,
        visual_resolver: VisualResolver,
    ) -> AsyncIterator[
        Transcript
        | TextDelta
        | TtsStarted
        | AudioChunk
        | TextDone
        | TtsDone
        | EmptyTranscript
        | VisualInputRequested
        | TurnError
    ]:
        cancel_event = threading.Event()
        sentence_queue: queue.Queue[str | None] = queue.Queue()
        audio_queue: queue.Queue[bytes | Exception | None] = queue.Queue()
        event_queue: asyncio.Queue[object] = asyncio.Queue()
        tasks: list[asyncio.Task[None]] = []

        try:
            user_text = await self._read_user_text(config, audio_bytes)
            if not user_text:
                yield EmptyTranscript()
                return

            yield Transcript(user_text)

            turn_behavior = self._behavior_orchestrator.plan(
                user_text,
                attachments=config.attachments,
                camera_mode=config.camera_mode,
                has_live_context=bool(config.live_visual_context),
            )
            self._validate_attachment_size(config)
            visual_plan = turn_behavior.visual_plan
            images = tuple(config.attachments[: visual_plan.max_images])
            if visual_plan.needs_input:
                request = VisualInputRequested(
                    request_id=str(uuid.uuid4()),
                    reason=visual_plan.reason,
                    prefer_recent=visual_plan.prefer_recent,
                    max_age_ms=visual_plan.max_age_ms,
                    max_images=visual_plan.max_images,
                    timeout_seconds=self._visual_request_timeout_seconds,
                )
                yield request
                resolution = await visual_resolver(request)
                images = resolve_visual_images(visual_plan, resolution)
                if not images:
                    yield TurnError(
                        resolution.unavailable_reason
                        or "Không có hình ảnh nên tôi không thể mô tả chắc chắn."
                    )
                    return

            prepared = await self._conversation.prepare(
                user_text,
                config,
                images,
                include_live_context=visual_plan.intent.value != "none",
                behavior_guidance=turn_behavior.decision.guidance,
                allow_memory=turn_behavior.decision.memory_retrieval_allowed,
            )

            try:
                tts_sample_rate = await asyncio.to_thread(lambda: self._tts.sample_rate)
            except Exception as exc:  # noqa: BLE001 - provider boundaries vary
                yield TurnError(str(exc))
                return

            worker = threading.Thread(
                target=self._tts_worker,
                args=(sentence_queue, audio_queue, cancel_event),
                daemon=True,
            )
            worker.start()

            tasks = [
                asyncio.create_task(
                    self._produce_llm_events(
                        user_text,
                        prepared,
                        turn_behavior,
                        sentence_queue,
                        event_queue,
                        cancel_event,
                    )
                ),
                asyncio.create_task(
                    self._consume_tts_events(
                        audio_queue,
                        event_queue,
                        cancel_event,
                        tts_sample_rate,
                    )
                ),
            ]

            pending = len(tasks)
            while pending:
                event = await event_queue.get()
                if event is _QUEUE_DONE:
                    pending -= 1
                    continue
                yield event

            await asyncio.gather(*tasks)
        except Exception as exc:  # noqa: BLE001 - convert to protocol error
            if not cancel_event.is_set():
                yield TurnError(str(exc))
        finally:
            cancel_event.set()
            sentence_queue.put(None)
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

    def _validate_attachment_size(self, config: TurnConfig) -> None:
        total = sum(_base64_size(image.data) for image in config.attachments)
        if total > self._max_attachment_bytes:
            raise ValueError(
                f"Attachments exceed the {self._max_attachment_bytes} byte limit."
            )

    async def _read_user_text(
        self,
        config: TurnConfig,
        audio_bytes: bytes | None,
    ) -> str:
        if config.input_mode == "text":
            return (config.text or "").strip()
        if not audio_bytes:
            return ""

        with tempfile.TemporaryDirectory() as temp_dir:
            try:
                wav_path = await asyncio.to_thread(
                    self._audio.prepare,
                    audio_bytes,
                    config.suffix,
                    Path(temp_dir),
                )
            except CalledProcessError as exc:
                raise ValueError(
                    "Không đọc được audio. Hãy kiểm tra ffmpeg và microphone."
                ) from exc
            transcript = await asyncio.to_thread(
                self._stt.transcribe,
                wav_path,
            )
            transcript = normalize_transcript(transcript)

        supplemental_text = (config.text or "").strip()
        return (
            f"{transcript.strip()}\n{supplemental_text}"
            if supplemental_text
            else transcript.strip()
        )

    def _tts_worker(
        self,
        sentence_queue: queue.Queue[str | None],
        audio_queue: queue.Queue[bytes | Exception | None],
        cancel_event: threading.Event,
    ) -> None:
        try:
            while not cancel_event.is_set():
                sentence = sentence_queue.get()
                if sentence is None or cancel_event.is_set():
                    break

                sentence = clean_for_tts(sentence)
                if not sentence:
                    continue

                for chunk in self._tts.stream_pcm16(sentence):
                    if cancel_event.is_set():
                        break
                    if chunk:
                        audio_queue.put(chunk)
        except Exception as exc:  # noqa: BLE001 - forward worker failure
            if not cancel_event.is_set():
                audio_queue.put(exc)
        finally:
            audio_queue.put(None)

    async def _produce_llm_events(
        self,
        user_text: str,
        prepared,
        turn_behavior: TurnBehavior,
        sentence_queue: queue.Queue[str | None],
        event_queue: asyncio.Queue[object],
        cancel_event: threading.Event,
    ) -> None:
        splitter = SentenceTTSSplitter()
        reply_parts: list[str] = []

        try:
            async for delta in self._conversation.stream(prepared):
                if cancel_event.is_set():
                    break

                reply_parts.append(delta)
                await event_queue.put(TextDelta(delta))

                for sentence in splitter.feed(delta):
                    sentence_queue.put(sentence)

            for sentence in splitter.flush():
                sentence_queue.put(sentence)

            reply = "".join(reply_parts).strip()
            if not reply and prepared.images:
                raise ProviderUnavailableError("The vision model returned no response.")
            await self._conversation.record_turn(
                user_text,
                allow_memory=turn_behavior.decision.memory_storage_allowed,
            )
            await event_queue.put(
                TextDone(
                    reply=reply,
                    speech_text=extract_speech_for_tts(reply),
                    model_used=prepared.model_name,
                    behavior_mode=turn_behavior.decision.mode.value,
                    screen_expression=turn_behavior.decision.screen_expression.value,
                    active_capabilities=tuple(
                        capability.value
                        for capability in turn_behavior.decision.active_capabilities
                    ),
                )
            )
        except ProviderUnavailableError as exc:
            await event_queue.put(TurnError(f"Không kết nối được AI model: {exc}"))
        except Exception as exc:  # noqa: BLE001 - provider boundaries vary
            await event_queue.put(TurnError(str(exc)))
        finally:
            sentence_queue.put(None)
            await event_queue.put(_QUEUE_DONE)

    async def _consume_tts_events(
        self,
        audio_queue: queue.Queue[bytes | Exception | None],
        event_queue: asyncio.Queue[object],
        cancel_event: threading.Event,
        sample_rate: int,
    ) -> None:
        started = False

        try:
            while not cancel_event.is_set():
                item = await asyncio.to_thread(audio_queue.get)
                if item is None or cancel_event.is_set():
                    break

                if isinstance(item, Exception):
                    await event_queue.put(TurnError(str(item), kind="tts_error"))
                    break

                if not started:
                    started = True
                    await event_queue.put(TtsStarted(sample_rate))

                await event_queue.put(AudioChunk(item))

            if not cancel_event.is_set():
                await event_queue.put(TtsDone())
        finally:
            await event_queue.put(_QUEUE_DONE)


def _base64_size(value: str) -> int:
    padding = 2 if value.endswith("==") else 1 if value.endswith("=") else 0
    return max(0, (len(value) * 3) // 4 - padding)
