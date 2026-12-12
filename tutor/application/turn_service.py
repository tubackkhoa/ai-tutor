from __future__ import annotations

import asyncio
import tempfile
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from tutor.application.behavior_orchestrator import (
    BehaviorOrchestrator,
    TurnBehavior,
    model_visual_plan,
)
from tutor.application.conversation_orchestrator import ConversationOrchestrator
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
from tutor.application.text_stream import LookRequestFilter, SentenceTTSSplitter
from tutor.application.vision_orchestrator import (
    VisualInputPlan,
    VisualInputResolution,
    resolve_visual_images,
)
from tutor.contracts.ws_turn import TurnConfig
from tutor.domain.behavior import BehaviorCapability, BehaviorMode
from tutor.domain.speech_text import (
    clean_for_tts,
    extract_speech_for_tts,
    normalize_transcript,
)
from tutor.domain.vi_speech import normalize_vietnamese_speech
from tutor.orchestration.profiles import DEFAULT_AGENT_ID
from tutor.orchestration.runtime import AgentActivity, AgentRuntime
from tutor.ports.audio import AudioProcessor
from tutor.ports.errors import ProviderUnavailableError
from tutor.ports.stt import LanguageHintedSpeechToText, SpeechToText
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
        model_visual_requests: bool = True,
        agents: AgentRuntime | None = None,
    ) -> None:
        self._audio = audio
        self._stt = stt
        self._tts = tts
        self._conversation = conversation
        self._behavior_orchestrator = behavior_orchestrator
        self._visual_request_timeout_seconds = visual_request_timeout_seconds
        self._max_attachment_bytes = max_attachment_bytes
        self._model_visual_requests = model_visual_requests
        self._agents = agents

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
        | AgentStep
        | TurnError
    ]:
        if config.agent_id != DEFAULT_AGENT_ID or config.input_mode == "greeting":
            # Scenario agents have their own path; DORA's below is unchanged.
            async for event in self._stream_agent(config, audio_bytes):
                yield event
            return

        cancel_event = asyncio.Event()
        sentence_queue: asyncio.Queue[str | None] = asyncio.Queue()
        event_queue: asyncio.Queue[object] = asyncio.Queue()
        tasks: list[asyncio.Task[None]] = []
        llm_stream: _DeltaStream | None = None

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
                recent_visual_age_ms=config.recent_visual_age_ms,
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
            model_requested = False

            while True:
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

                prepared = await self._conversation.prepare(
                    user_text,
                    config,
                    images,
                    include_live_context=(
                        visual_plan.intent.value != "none" or model_requested
                    ),
                    behavior_guidance=turn_behavior.decision.guidance,
                    allow_memory=turn_behavior.decision.memory_retrieval_allowed,
                    allow_visual_request=can_ask,
                    allow_tools=(
                        turn_behavior.decision.mode is not BehaviorMode.SAFETY
                    ),
                    language=turn_behavior.decision.response_language,
                )
                llm_stream = _DeltaStream(self._conversation.stream(prepared))
                look = LookRequestFilter(enabled=can_ask)
                opening = ""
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
                        ),
                        sentence_queue,
                        event_queue,
                        cancel_event,
                    )
                ),
                asyncio.create_task(
                    self._consume_tts_events(
                        sentence_queue,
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
            await sentence_queue.put(None)
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            if llm_stream is not None:
                await llm_stream.aclose()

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

    async def _read_user_text(
        self,
        config: TurnConfig,
        audio_bytes: bytes | None,
        *,
        language: str | None = None,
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
            except (OSError, ValueError) as exc:
                raise ValueError(
                    "Không đọc được audio. Hãy kiểm tra microphone và định dạng audio."
                ) from exc
            if language and isinstance(self._stt, LanguageHintedSpeechToText):
                transcript = await self._stt.transcribe_as(wav_path, language)
            else:
                transcript = await self._stt.transcribe(wav_path)
            transcript = normalize_transcript(transcript)

        supplemental_text = (config.text or "").strip()
        return (
            f"{transcript.strip()}\n{supplemental_text}"
            if supplemental_text
            else transcript.strip()
        )

    async def _produce_llm_events(
        self,
        user_text: str,
        prepared,
        turn_behavior: TurnBehavior,
        llm_reply: _LlmReply,
        sentence_queue: asyncio.Queue[str | None],
        event_queue: asyncio.Queue[object],
        cancel_event: asyncio.Event,
    ) -> None:
        splitter = SentenceTTSSplitter()
        reply_parts: list[str] = []

        async def emit(text: str) -> None:
            if not text:
                return
            reply_parts.append(text)
            await event_queue.put(TextDelta(text))
            for sentence in splitter.feed(text):
                await sentence_queue.put(sentence)

        try:
            await emit(llm_reply.opening)
            async for delta in llm_reply.stream:
                if cancel_event.is_set():
                    break
                await emit(llm_reply.look.feed(delta).text)
            await emit(llm_reply.look.flush())

            for sentence in splitter.flush():
                await sentence_queue.put(sentence)

            reply = "".join(reply_parts).strip()
            if not reply and prepared.images:
                raise ProviderUnavailableError("The vision model returned no response.")
            await self._conversation.record_turn(
                user_text,
                reply,
                allow_memory=turn_behavior.decision.memory_storage_allowed,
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

    async def _stream_agent(
        self,
        config: TurnConfig,
        audio_bytes: bytes | None,
    ) -> AsyncIterator[
        Transcript
        | TextDelta
        | TtsStarted
        | AudioChunk
        | TextDone
        | TtsDone
        | EmptyTranscript
        | AgentStep
        | TurnError
    ]:
        """One scenario-agent turn: no camera, no long-term memory."""
        agents = self._agents
        if config.agent_id == DEFAULT_AGENT_ID:
            yield EmptyTranscript()  # DORA has no spoken greeting
            return
        if agents is None:
            yield TurnError("Các tác tử kịch bản chưa được bật trên máy chủ.")
            return
        try:
            profile = agents.profile(config.agent_id)
        except ValueError as exc:
            yield TurnError(str(exc))
            return

        cancel_event = asyncio.Event()
        sentence_queue: asyncio.Queue[str | None] = asyncio.Queue()
        event_queue: asyncio.Queue[object] = asyncio.Queue()
        tasks: list[asyncio.Task[None]] = []
        source: AsyncIterator[str | AgentActivity] | None = None
        try:
            if config.input_mode == "greeting":
                greeting = agents.greet(profile.id, config.conversation_id)
                if not greeting:
                    yield EmptyTranscript()
                    return
                source = _single(greeting)
                model_name = "greeting"
            else:
                user_text = await self._read_user_text(
                    config, audio_bytes, language=profile.language
                )
                if not user_text:
                    yield EmptyTranscript()
                    return
                yield Transcript(user_text)
                if not agents.available:
                    yield TurnError("Mô hình hiện tại không gọi được công cụ.")
                    return
                source = agents.stream(
                    profile.id,
                    config.conversation_id,
                    user_text,
                    [message.model_dump() for message in config.history],
                    # A new conversation starts with an empty history.
                    fresh=not config.history,
                )
                model_name = self._conversation.model_name

            sample_rate = await asyncio.to_thread(lambda: self._tts.sample_rate)
            normalize = (
                normalize_vietnamese_speech if profile.language == "vi" else None
            )
            tasks = [
                asyncio.create_task(
                    self._produce_agent_events(
                        source,
                        model_name,
                        lambda: agents.stage(profile.id, config.conversation_id),
                        normalize,
                        sentence_queue,
                        event_queue,
                        cancel_event,
                    )
                ),
                asyncio.create_task(
                    self._consume_tts_events(
                        sentence_queue, event_queue, cancel_event, sample_rate
                    )
                ),
            ]
            # Keep the contract order tts_start -> text_done -> tts_done even
            # when the text finishes before the first audio (a greeting does).
            held_done: TextDone | None = None
            audio_started = False
            pending = len(tasks)
            while pending:
                event = await event_queue.get()
                if event is _QUEUE_DONE:
                    pending -= 1
                    continue
                if isinstance(event, TextDone) and not audio_started:
                    held_done = event
                    continue
                if isinstance(event, TtsDone) and held_done is not None:
                    yield held_done
                    held_done = None
                yield event
                if isinstance(event, TtsStarted):
                    audio_started = True
                    if held_done is not None:
                        yield held_done
                        held_done = None
            if held_done is not None:
                yield held_done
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
            if source is not None and hasattr(source, "aclose"):
                await source.aclose()

    async def _produce_agent_events(
        self,
        source: AsyncIterator[str | AgentActivity],
        model_name: str,
        next_stage: Callable[[], str],
        normalize: Callable[[str], str] | None,
        sentence_queue: asyncio.Queue[str | None],
        event_queue: asyncio.Queue[object],
        cancel_event: asyncio.Event,
    ) -> None:
        splitter = SentenceTTSSplitter(normalize)
        reply_parts: list[str] = []
        try:
            async for item in source:
                if cancel_event.is_set():
                    break
                if isinstance(item, AgentActivity):
                    await event_queue.put(
                        AgentStep(item.tool, item.status, item.summary, item.stage)
                    )
                    continue
                if not item:
                    continue
                reply_parts.append(item)
                await event_queue.put(TextDelta(item))
                for sentence in splitter.feed(item):
                    await sentence_queue.put(sentence)
            for sentence in splitter.flush():
                await sentence_queue.put(sentence)
            reply = "".join(reply_parts).strip()
            await event_queue.put(
                TextDone(
                    reply=reply,
                    speech_text=extract_speech_for_tts(reply),
                    model_used=model_name,
                    behavior_mode="agent",
                    screen_expression="warm",
                    active_capabilities=("conversation", "tools"),
                    agent_stage=next_stage(),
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
    ) -> None:
        started = False

        try:
            while not cancel_event.is_set():
                sentence = await sentence_queue.get()
                if sentence is None or cancel_event.is_set():
                    break

                sentence = clean_for_tts(sentence)
                if not sentence:
                    continue

                async for chunk in self._tts.stream_pcm16(sentence):
                    if cancel_event.is_set():
                        break
                    if not chunk:
                        continue
                    if not started:
                        started = True
                        await event_queue.put(TtsStarted(sample_rate))
                    await event_queue.put(AudioChunk(chunk))

        except Exception as exc:  # noqa: BLE001 - provider boundaries vary
            if not cancel_event.is_set():
                await event_queue.put(TurnError(str(exc), kind="tts_error"))

        finally:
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


async def _single(text: str) -> AsyncIterator[str]:
    yield text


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
