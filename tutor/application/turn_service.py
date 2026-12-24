from __future__ import annotations

import asyncio
import base64
import logging
import re
import tempfile
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

from tutor.application.behavior_orchestrator import (
    BehaviorOrchestrator,
    TurnBehavior,
    model_visual_plan,
)
from tutor.application.conversation_orchestrator import (
    ConversationOrchestrator,
    PreparedConversation,
)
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
from tutor.application.owner_identity import Mood
from tutor.application.scene import (
    UNHEARD_REPLY_SECONDS,
    UNHEARD_TRANSCRIPT,
    Hearing,
    SceneTracker,
    describe_faces,
)
from tutor.application.text_stream import LookRequestFilter, SentenceTTSSplitter
from tutor.application.tts_pacing import SpeechPacer
from tutor.application.vision_orchestrator import (
    VisualInputPlan,
    VisualInputResolution,
    resolve_visual_images,
)
from tutor.contracts.ws_turn import ImageAttachment, TurnConfig
from tutor.domain.behavior import BehaviorCapability, BehaviorMode
from tutor.domain.child_safety import SafetyAssessment
from tutor.domain.language import SupportedLanguage
from tutor.domain.prompts import (
    INITIATIVE_USER_TEXT,
    SILENT_MARKER,
    initiative_guidance,
)
from tutor.domain.speech_text import (
    clean_for_tts,
    extract_speech_for_tts,
    normalize_transcript,
)
from tutor.domain.transcript_gate import assess_transcript
from tutor.ports.audio import AudioProcessor
from tutor.ports.errors import ProviderUnavailableError
from tutor.ports.stt import ScoredTranscript, SpeechToText
from tutor.ports.tts import StreamingTextToSpeech

logger = logging.getLogger(__name__)

_QUEUE_DONE = object()
VisualResolver = Callable[
    [VisualInputRequested],
    Awaitable[VisualInputResolution],
]
# model_used for replies DORA's safety flow wrote without the language model.
SAFETY_REPLY_MODEL = "dora-safety"


class SafetyAssessor(Protocol):
    async def assess(
        self,
        text: str,
        language: SupportedLanguage,
    ) -> SafetyAssessment: ...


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
        model_visual_requests: bool = True,
        safety_flow: SafetyAssessor | None = None,
        transcript_min_confidence: Mapping[str, float] | None = None,
        scene: SceneTracker | None = None,
        owner_only: bool = False,
    ) -> None:
        """``transcript_min_confidence`` None turns the voice transcript gate off."""
        self._audio = audio
        self._stt = stt
        self._tts = tts
        self._conversation = conversation
        self._behavior_orchestrator = behavior_orchestrator
        self._visual_request_timeout_seconds = visual_request_timeout_seconds
        self._max_attachment_bytes = max_attachment_bytes
        self._model_visual_requests = model_visual_requests
        self._safety_flow = safety_flow
        self._transcript_min_confidence = transcript_min_confidence
        self._scene = scene or SceneTracker()
        self._owner_only = owner_only

    async def stream(
        self,
        config: TurnConfig,
        audio_bytes: bytes | None,
        visual_resolver: VisualResolver,
        *,
        commit: Callable[[], Awaitable[bool]] | None = None,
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
        cancel_event = asyncio.Event()
        # Set once audio starts, TTS goes idle, or the TTS task ends.
        tts_started = asyncio.Event()
        sentence_queue: asyncio.Queue[str | None] = asyncio.Queue()
        event_queue: asyncio.Queue[object] = asyncio.Queue()
        tasks: list[asyncio.Task[None]] = []
        llm_stream: _DeltaStream | None = None

        try:
            if commit is None:
                user_text, hearing = await self._read_user_text(config, audio_bytes)
            else:
                committed = await self._read_committed_text(config, audio_bytes, commit)
                if committed is None:
                    return
                user_text, hearing = committed
            if self._owner_only and hearing.stranger:
                self._scene.heard(config.conversation_id, hearing)
                yield EmptyTranscript("not_owner")
                return
            # Too noisy to understand anything: say so instead of staying silent.
            unheard = not user_text and self._scene.should_remind_noise(
                config.conversation_id, hearing, every=UNHEARD_REPLY_SECONDS
            )
            if unheard:
                user_text = UNHEARD_TRANSCRIPT
            if not user_text:
                yield EmptyTranscript()
                return

            previous_user_text = _previous_user_text(config)
            safety = None
            if config.initiative is None:
                yield Transcript(user_text)
                safety = await self._assess_safety(user_text, previous_user_text)
            else:
                self._scene.asked_about(config.conversation_id, Mood(config.initiative))
            turn_behavior = self._behavior_orchestrator.plan(
                user_text,
                attachments=config.attachments,
                camera_mode=config.camera_mode,
                has_live_context=bool(config.live_visual_context),
                recent_visual_age_ms=config.recent_visual_age_ms,
                safety=safety,
                previous_user_text=previous_user_text,
            )
            self._validate_attachment_size(config)
            visual_plan = turn_behavior.visual_plan
            images = tuple(config.attachments[: visual_plan.max_images])
            # Rules request a frame up front for clear "look now" language.
            # Otherwise the model may ask by replying with LOOK_MARKER.
            pending_plan: VisualInputPlan | None = (
                visual_plan if visual_plan.needs_input else None
            )
            can_ask = (
                self._model_visual_requests
                and not images
                and pending_plan is None
                and turn_behavior.decision.mode is not BehaviorMode.SAFETY
            )
            guidance = turn_behavior.decision.guidance
            if config.initiative is not None:
                images, pending_plan, can_ask = (
                    tuple(config.attachments[:1]),
                    None,
                    False,
                )
                guidance = initiative_guidance(config.initiative)
            model_requested = False
            fixed_reply = turn_behavior.safety.reply
            scene_guidance = self._scene.guidance(
                config.conversation_id, hearing, unheard=unheard
            )
            # A stranger neither hears the owner's memories nor adds to them.
            private = hearing.stranger or unheard
            # What a face showed is not something the owner said: never a memory.
            forgettable = private or config.initiative is not None

            while fixed_reply is None:
                if pending_plan is not None:
                    request = self._visual_request(pending_plan)
                    yield request
                    resolution = await visual_resolver(request)
                    images = resolve_visual_images(pending_plan, resolution)
                    if not images:
                        yield TurnError(
                            resolution.unavailable_reason
                            or "Không có hình ảnh nên tôi không thể mô tả chắc chắn."
                        )
                        return
                    can_ask = False

                faces_note = await self._recognize_faces(config, images)
                prepared = await self._conversation.prepare(
                    user_text,
                    config,
                    images,
                    include_live_context=(
                        visual_plan.intent.value != "none" or model_requested
                    ),
                    behavior_guidance="\n\n".join(
                        part
                        for part in (
                            guidance,
                            scene_guidance,
                            faces_note,
                        )
                        if part
                    ),
                    allow_memory=(
                        turn_behavior.decision.memory_retrieval_allowed and not private
                    ),
                    allow_visual_request=can_ask,
                    allow_tools=not turn_behavior.decision.safety_flagged,
                    language=turn_behavior.decision.response_language,
                )
                llm_stream = _DeltaStream(self._conversation.stream(prepared))
                look = LookRequestFilter(enabled=can_ask)
                opening = ""
                if config.initiative is not None:
                    look = LookRequestFilter(enabled=True, marker=SILENT_MARKER)
                    try:
                        opening, silent = await _probe_for_look(llm_stream, look)
                    except Exception:  # noqa: BLE001 - the producer reports it
                        break
                    if silent:
                        self._scene.mood_was_wrong(config.conversation_id)
                        yield EmptyTranscript("nothing_to_say")
                        return
                if not can_ask:
                    break
                try:
                    opening, requested = await _probe_for_look(llm_stream, look)
                except Exception:  # noqa: BLE001 - the producer reports it
                    # The stream keeps the failure, so the producer emits the
                    # usual error followed by tts_done, as for any LLM failure.
                    break
                if not requested:
                    break
                await llm_stream.aclose()
                pending_plan = model_visual_plan(
                    self._behavior_orchestrator,
                    config.camera_mode,
                )
                model_requested = True

            if fixed_reply is not None:
                # Support and redirect replies are fixed text: no memory lookup,
                # camera, tools, or language model. They stream and speak like
                # any reply, so the event order and PCM framing are unchanged.
                prepared = PreparedConversation(
                    messages=[],
                    images=(),
                    model_name=SAFETY_REPLY_MODEL,
                    language=turn_behavior.decision.response_language,
                )
                llm_stream = _DeltaStream(_sentences(fixed_reply))
                look = LookRequestFilter(enabled=False)
                opening = ""

            try:
                tts_sample_rate = await asyncio.to_thread(lambda: self._tts.sample_rate)
            except Exception as exc:  # noqa: BLE001 - provider boundaries vary
                yield TurnError(str(exc))
                return

            tasks = [
                asyncio.create_task(
                    self._produce_llm_events(
                        user_text,
                        prepared,
                        turn_behavior,
                        _LlmReply(
                            stream=llm_stream,
                            look=look,
                            opening=opening,
                            model_requested_visual=model_requested,
                            allow_memory=(
                                turn_behavior.decision.memory_storage_allowed
                                and not forgettable
                            ),
                        ),
                        sentence_queue,
                        event_queue,
                        cancel_event,
                        tts_started,
                    )
                ),
                asyncio.create_task(
                    self._consume_tts_events(
                        sentence_queue,
                        event_queue,
                        cancel_event,
                        tts_sample_rate,
                        tts_started,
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
            await sentence_queue.put(None)
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            if llm_stream is not None:
                await llm_stream.aclose()

    async def _recognize_faces(
        self, config: TurnConfig, images: tuple[ImageAttachment, ...]
    ) -> str:
        """Tell the model whether the owner is in the newest picture of the turn."""
        if not images:
            return ""
        newest = max(images, key=lambda image: image.captured_at)
        faces = await asyncio.to_thread(
            self._scene.look,
            config.conversation_id,
            base64.b64decode(newest.data),
            live=newest.source != "upload",
        )
        note = describe_faces(faces)
        if not note:
            return ""
        return f"Face check of the picture, by your own face matching: {note}"

    async def _assess_safety(
        self, user_text: str, previous_user_text: str | None = None
    ) -> SafetyAssessment | None:
        """Run the child-safety flow; on failure the rules in plan() still apply."""
        if self._safety_flow is None:
            return None
        language = self._behavior_orchestrator.response_language(
            user_text, previous_user_text
        )
        try:
            return await self._safety_flow.assess(user_text, language)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - never fail a turn on safety I/O
            logger.warning("Safety flow failed (%s); using rules", type(exc).__name__)
            return None

    def _visual_request(self, plan: VisualInputPlan) -> VisualInputRequested:
        return VisualInputRequested(
            request_id=str(uuid.uuid4()),
            reason=plan.reason,
            prefer_recent=plan.prefer_recent,
            max_age_ms=plan.max_age_ms,
            max_images=plan.max_images,
            timeout_seconds=self._visual_request_timeout_seconds,
        )

    def _validate_attachment_size(self, config: TurnConfig) -> None:
        total = sum(_base64_size(image.data) for image in config.attachments)
        if total > self._max_attachment_bytes:
            raise ValueError(
                f"Attachments exceed the {self._max_attachment_bytes} byte limit."
            )

    async def _read_committed_text(
        self,
        config: TurnConfig,
        audio_bytes: bytes | None,
        commit: Callable[[], Awaitable[bool]],
    ) -> tuple[str, Hearing] | None:
        """Transcribe a provisional turn now; report it only once committed.

        The audio arrived when the speaker paused. Recognition runs during the
        rest of the end-of-speech silence; the transcript, or a failure, is
        used only if the browser commits. None means the turn was dropped.
        """
        try:
            heard = await self._read_user_text(config, audio_bytes)
        except Exception:
            if not await commit():
                return None
            raise
        return heard if await commit() else None

    async def _read_user_text(
        self,
        config: TurnConfig,
        audio_bytes: bytes | None,
    ) -> tuple[str, Hearing]:
        if config.initiative is not None:
            return INITIATIVE_USER_TEXT[config.initiative], Hearing()
        if config.input_mode == "text":
            return (config.text or "").strip(), Hearing()
        if not audio_bytes:
            return "", Hearing()

        with tempfile.TemporaryDirectory() as temp_dir:
            try:
                wav_path = await asyncio.to_thread(
                    self._audio.prepare,
                    audio_bytes,
                    config.suffix,
                    Path(temp_dir),
                )
            except (OSError, ValueError) as exc:
                raise ValueError(
                    "Không đọc được audio. Hãy kiểm tra microphone và định dạng audio."
                ) from exc
            (transcript, confidence), hearing = await asyncio.gather(
                self._transcribe_meaningful(wav_path),
                asyncio.to_thread(self._scene.listen, wav_path),
            )
            transcript = normalize_transcript(transcript)
            hearing = replace(hearing, confidence=confidence)

        supplemental_text = (config.text or "").strip()
        text = "\n".join(
            part for part in (transcript.strip(), supplemental_text) if part
        )
        return text, hearing

    async def _transcribe_meaningful(self, wav_path: Path) -> tuple[str, float | None]:
        """The transcript ("" when noise-like or doubted) and its confidence.

        Confidence is None unless it is on the Vietnamese recognizer's scale.
        """
        scored_transcribe = getattr(self._stt, "transcribe_scored", None)
        if scored_transcribe is None:
            scored = ScoredTranscript(text=await self._stt.transcribe(wav_path))
        else:
            scored = await scored_transcribe(wav_path)
        confidence = scored.confidence if scored.language == "vi" else None
        if self._transcript_min_confidence is None:
            return scored.text, confidence
        verdict = assess_transcript(
            scored.text,
            language=scored.language,
            confidence=scored.confidence,
            min_confidence=self._transcript_min_confidence,
        )
        if verdict.accepted:
            return scored.text, confidence
        # Never log the child's words; the reason and scores are enough.
        logger.info(
            "Voice turn ignored: %s (language=%s confidence=%s)",
            verdict.reason,
            scored.language,
            None if scored.confidence is None else round(scored.confidence, 2),
        )
        return "", confidence

    async def _produce_llm_events(
        self,
        user_text: str,
        prepared,
        turn_behavior: TurnBehavior,
        llm_reply: _LlmReply,
        sentence_queue: asyncio.Queue[str | None],
        event_queue: asyncio.Queue[object],
        cancel_event: asyncio.Event,
        tts_started: asyncio.Event,
    ) -> None:
        splitter = SentenceTTSSplitter()
        reply_parts: list[str] = []
        queued_sentences = 0

        async def queue_sentence(sentence: str) -> None:
            nonlocal queued_sentences
            queued_sentences += 1
            await sentence_queue.put(sentence)

        async def emit(text: str) -> None:
            if not text:
                return
            reply_parts.append(text)
            await event_queue.put(TextDelta(text))
            for sentence in splitter.feed(text):
                await queue_sentence(sentence)

        try:
            await emit(llm_reply.opening)
            async for delta in llm_reply.stream:
                if cancel_event.is_set():
                    break
                await emit(llm_reply.look.feed(delta).text)
            await emit(llm_reply.look.flush())

            for sentence in splitter.flush():
                await queue_sentence(sentence)

            # Contract order is tts_start before text_done: the browser ends the
            # turn (and may reopen the microphone) on text_done. A reply that
            # finishes before its first audio (fixed replies, fast LLMs, slower
            # cloned voices) waits here; the consumer always releases the event.
            if queued_sentences:
                await tts_started.wait()
            reply = "".join(reply_parts).strip()
            if not reply and prepared.images:
                raise ProviderUnavailableError("The vision model returned no response.")
            await self._conversation.record_turn(
                user_text,
                reply,
                allow_memory=llm_reply.allow_memory,
                # Visual and tool turns never pass the reply on: it may describe
                # the scene or repeat untrusted web text.
                share_reply=(
                    not prepared.images
                    and not prepared.tool_trace
                    and turn_behavior.visual_plan.intent.value == "none"
                ),
            )
            await event_queue.put(
                TextDone(
                    reply=reply,
                    speech_text=extract_speech_for_tts(reply),
                    model_used=prepared.model_name,
                    behavior_mode=(
                        BehaviorMode.PERCEPTION.value
                        if llm_reply.model_requested_visual
                        else turn_behavior.decision.mode.value
                    ),
                    screen_expression=turn_behavior.decision.screen_expression.value,
                    active_capabilities=_capabilities(
                        turn_behavior,
                        perception=llm_reply.model_requested_visual,
                    ),
                )
            )
        except ProviderUnavailableError as exc:
            await event_queue.put(TurnError(f"Không kết nối được AI model: {exc}"))
        except Exception as exc:  # noqa: BLE001 - provider boundaries vary
            await event_queue.put(TurnError(str(exc)))
        finally:
            await sentence_queue.put(None)
            await event_queue.put(_QUEUE_DONE)

    async def _consume_tts_events(
        self,
        sentence_queue: asyncio.Queue[str | None],
        event_queue: asyncio.Queue[object],
        cancel_event: asyncio.Event,
        sample_rate: int,
        tts_started: asyncio.Event,
    ) -> None:
        started = False
        spoke_any = False
        pacer = SpeechPacer()
        # The rest of a sentence the pacer split, spoken before the next one.
        carry = ""
        bytes_per_second = 2 * max(sample_rate, 1)

        try:
            while not cancel_event.is_set():
                if carry:
                    sentence, carry = carry, ""
                else:
                    if spoke_any and sentence_queue.empty():
                        # Idle after speaking: a waiting reply may finish even
                        # if no sentence produced audio.
                        tts_started.set()
                    queued = await sentence_queue.get()
                    if queued is None or cancel_event.is_set():
                        break
                    sentence = clean_for_tts(queued)
                    spoke_any = True
                    if not sentence:
                        continue

                piece, carry = pacer.next_piece(sentence)
                synthesis_started = time.monotonic()
                async for chunk in self._tts.stream_pcm16(piece):
                    if cancel_event.is_set():
                        break
                    if not chunk:
                        continue
                    if not started:
                        started = True
                        await event_queue.put(TtsStarted(sample_rate))
                        tts_started.set()
                    await event_queue.put(AudioChunk(chunk))
                    pacer.audio_sent(len(chunk) / bytes_per_second)
                pacer.synthesized(
                    chars=len(piece), elapsed=time.monotonic() - synthesis_started
                )

        except Exception as exc:  # noqa: BLE001 - provider boundaries vary
            if not cancel_event.is_set():
                await event_queue.put(TurnError(str(exc), kind="tts_error"))

        finally:
            tts_started.set()
            if not cancel_event.is_set():
                await event_queue.put(TtsDone())
            await event_queue.put(_QUEUE_DONE)


_STREAM_END = object()


@dataclass(frozen=True, slots=True)
class _StreamFailure:
    error: Exception


class _DeltaStream:
    """Run one model stream in its own task so any task can read it.

    The look probe reads the opening in the turn task and the producer task
    reads the rest; the provider's HTTP stream is still opened, iterated, and
    closed by a single task.
    """

    def __init__(self, source: AsyncIterator[str]) -> None:
        self._queue: asyncio.Queue[object] = asyncio.Queue()
        self._done = False
        self._failure: Exception | None = None
        self._task = asyncio.create_task(self._pump(source))

    async def _pump(self, source: AsyncIterator[str]) -> None:
        try:
            async for delta in source:
                await self._queue.put(delta)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - re-raised to the reader
            await self._queue.put(_StreamFailure(exc))
            return
        await self._queue.put(_STREAM_END)

    def __aiter__(self) -> _DeltaStream:
        return self

    async def __anext__(self) -> str:
        if self._failure is not None:
            raise self._failure
        if self._done:
            raise StopAsyncIteration
        item = await self._queue.get()
        if item is _STREAM_END:
            self._done = True
            raise StopAsyncIteration
        if isinstance(item, _StreamFailure):
            # Kept, so a later reader sees the same failure as the first one.
            self._failure = item.error
            raise item.error
        return str(item)

    async def aclose(self) -> None:
        self._done = True
        self._task.cancel()
        await asyncio.gather(self._task, return_exceptions=True)


@dataclass(frozen=True, slots=True)
class _LlmReply:
    stream: _DeltaStream
    look: LookRequestFilter
    opening: str
    model_requested_visual: bool
    allow_memory: bool


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


async def _sentences(text: str) -> AsyncIterator[str]:
    """Stream a fixed reply sentence by sentence; the parts join back exactly."""
    parts = _SENTENCE_END.split(text.strip())
    for index, part in enumerate(parts):
        yield part if index == len(parts) - 1 else f"{part} "


async def _probe_for_look(
    stream: _DeltaStream,
    look: LookRequestFilter,
) -> tuple[str, bool]:
    """Read just enough of the reply to know whether the model asked to look."""
    async for delta in stream:
        result = look.feed(delta)
        if result.decided:
            return result.text, result.requested
    return look.flush(), False


def _capabilities(turn_behavior: TurnBehavior, *, perception: bool) -> tuple[str, ...]:
    values = [
        capability.value for capability in turn_behavior.decision.active_capabilities
    ]
    if perception and BehaviorCapability.PERCEPTION.value not in values:
        values.insert(2, BehaviorCapability.PERCEPTION.value)
    return tuple(values)


def _base64_size(value: str) -> int:
    padding = 2 if value.endswith("==") else 1 if value.endswith("=") else 0
    return max(0, (len(value) * 3) // 4 - padding)


def _previous_user_text(config: TurnConfig) -> str | None:
    """The user's last message before this turn, for short-turn language."""
    for message in reversed(config.history):
        if message.role == "user" and message.content.strip():
            return message.content
    return None
