from __future__ import annotations

import asyncio
import base64
import logging
import re
import tempfile
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Protocol

from tutor.application.behavior_orchestrator import (
    BehaviorOrchestrator,
    TurnBehavior,
    model_visual_plan,
)
from tutor.application.canned_speech import CannedSpeech
from tutor.application.conversation_orchestrator import (
    ConversationOrchestrator,
    PreparedConversation,
)
from tutor.application.early_reply import DeltaStream, EarlyReply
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
from tutor.application.expression_tags import ExpressionTagFilter
from tutor.application.owner_identity import Mood, Speaker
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
    VisualIntent,
    resolve_visual_images,
)
from tutor.application.voice_style import style_for
from tutor.contracts.ws_turn import ImageAttachment, TurnConfig
from tutor.domain.age_group import AgeGroup
from tutor.domain.behavior import BehaviorCapability, BehaviorMode
from tutor.domain.child_safety import (
    SafetyAction,
    SafetyAssessment,
    SafetyCategory,
    allow,
    screen_text,
)
from tutor.domain.dialogue_steps import Behavior
from tutor.domain.expression import (
    FROM_SCREEN_EXPRESSION,
    MAX_CUES,
    MODEL_EXPRESSIONS,
    SAFETY_EXPRESSIONS,
    ExpressionCue,
)
from tutor.domain.language import SupportedLanguage
from tutor.domain.name_call import (
    GUEST_NAME_CALL_GUIDANCE,
    NAME_CALL_GUIDANCE,
    NAME_REPLIES,
    NameCall,
    detect_name_call,
)
from tutor.domain.prompts import (
    ADDRESSED_GUIDANCE,
    INITIATIVE_USER_TEXT,
    SILENT_MARKER,
    initiative_guidance,
)
from tutor.domain.recognition import asks_who_they_are
from tutor.domain.sharing import MemoryScope
from tutor.domain.speech_text import (
    clean_for_tts,
    extract_speech_for_tts,
    normalize_transcript,
)
from tutor.domain.transcript_gate import assess_transcript
from tutor.orchestration.dialogue_flow import DialogueFlow, DialoguePlan, Moment
from tutor.ports.audio import AudioProcessor
from tutor.ports.errors import ProviderUnavailableError
from tutor.ports.stt import ScoredTranscript, SpeechToText
from tutor.ports.tts import StreamingTextToSpeech, VoiceStyle

logger = logging.getLogger(__name__)

_QUEUE_DONE = object()
VisualResolver = Callable[
    [VisualInputRequested],
    Awaitable[VisualInputResolution],
]
# model_used for replies DORA's safety flow wrote without the language model.
SAFETY_REPLY_MODEL = "dora-safety"
NAME_REPLY_MODEL = "dora-name-call"
# DORA says the owner's name at most once in this many replies, plus one.
NAME_REST = 2
# Called by name again and again: after this many answers only the face reacts.
NAME_CALLS_ANSWERED = 3
NAME_CALL_WINDOW_SECONDS = 20.0
MAX_NAME_CALL_CONVERSATIONS = 64
TURN_LOG_SIZE = 200
# After hearing one of these DORA starts nothing playful for a while.
WORRYING = frozenset(
    {SafetyCategory.SELF_HARM, SafetyCategory.ABUSE, SafetyCategory.BULLYING}
)
HESITANT_FACE_GUIDANCE = "- Tag that hesitant sentence with [[FACE:hesitant:2]]."


class SafetyAssessor(Protocol):
    @property
    def uses_classifier(self) -> bool: ...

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
        speech: CannedSpeech | None = None,
        reply_during_safety: bool = False,
        reply_before_commit: bool = False,
        dialogue: DialogueFlow | None = None,
        owner_name: Callable[[], str | None] = lambda: None,
        age_group: Callable[[], AgeGroup] = lambda: AgeGroup.EVERYONE,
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
        self._reply_during_safety = reply_during_safety
        self._reply_before_commit = reply_before_commit
        self._dialogue = dialogue or DialogueFlow()
        self._owner_name = owner_name
        self._age_group = age_group
        # Shared between profiles so the fixed sentences are synthesized once.
        self._speech = speech or CannedSpeech(tts, ())
        self._name_calls: OrderedDict[str, _NameCalls] = OrderedDict()
        # For the test page; lost on restart on purpose. Holds no words.
        self.turn_log: deque[TurnInfo] = deque(maxlen=TURN_LOG_SIZE)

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
        | TurnInfo
        | VisualInputRequested
        | TurnError
    ]:
        """One turn's events; with ``config.debug`` a TurnInfo ends the turn."""
        info = TurnInfo(
            turn_id=str(uuid.uuid4()),
            at=time.time(),
            simulated=tuple(config.simulated),
        )
        timing = _Timing()
        events = self._stream(
            config,
            audio_bytes,
            visual_resolver,
            commit=commit,
            info=info,
            timing=timing,
        )
        understood = finished = failed = False
        try:
            async for event in events:
                if isinstance(event, Transcript):
                    understood = True
                elif isinstance(event, AudioChunk):
                    timing.mark("audio")
                elif isinstance(event, TextDone):
                    timing.mark("llm_done")
                elif isinstance(event, TurnError):
                    failed = True
                elif isinstance(event, (TtsDone, EmptyTranscript)):
                    timing.mark("done")
                    finished = True
                yield event
            if finished and not failed:
                info.ms.update(timing.summary())
                if config.debug:
                    yield info
        finally:
            await events.aclose()
            if not failed and (finished or understood):
                info.interrupted = not finished
                info.ms.update(timing.summary())
                self.turn_log.append(info)

    async def _stream(
        self,
        config: TurnConfig,
        audio_bytes: bytes | None,
        visual_resolver: VisualResolver,
        *,
        commit: Callable[[], Awaitable[bool]] | None,
        info: TurnInfo,
        timing: _Timing,
    ) -> AsyncIterator[object]:
        conversation_id = config.conversation_id
        cancel_event = asyncio.Event()
        # Set once audio starts, TTS goes idle, or the TTS task ends.
        tts_started = asyncio.Event()
        sentence_queue: asyncio.Queue[SpeechPart | None] = asyncio.Queue()
        event_queue: asyncio.Queue[object] = asyncio.Queue()
        tasks: list[asyncio.Task[None]] = []
        llm_stream: DeltaStream | None = None
        early: EarlyReply | None = None
        safety_task: asyncio.Task[SafetyAssessment | None] | None = None

        def start_early(text: str, heard: Hearing) -> None:
            nonlocal early, safety_task
            if self._may_start_early(text, config, heard):
                safety_task = asyncio.create_task(
                    self._assess_safety(text, _previous_user_text(config))
                )
                early = self._early_reply(text, config, heard, timing)

        try:
            if commit is None:
                user_text, hearing = await self._read_user_text(config, audio_bytes)
            else:
                committed = await self._read_committed_text(
                    config,
                    audio_bytes,
                    commit,
                    start_early if self._reply_before_commit else None,
                )
                if committed is None:
                    return
                user_text, hearing = committed
            info.speaker = hearing.speaker.value if hearing.speaker else None
            info.speaker_score = _rounded(hearing.speaker_score)
            info.voiced_seconds = _rounded(hearing.voiced_seconds)
            info.noise_index = round(min(10.0, hearing.noise_ratio * 10), 1)
            info.stt_confidence = _rounded(hearing.confidence)
            if hearing.listened_ms is not None:
                info.ms["stt"] = hearing.listened_ms
            if self._answers_owner_only(config) and hearing.stranger:
                self._scene.heard(conversation_id, hearing)
                info.decision, info.reason = "ignored_not_owner", "not_owner"
                yield EmptyTranscript("not_owner")
                return
            # Too noisy to understand anything: say so instead of staying silent.
            unheard = not user_text and self._scene.should_remind_noise(
                config.conversation_id, hearing, every=UNHEARD_REPLY_SECONDS
            )
            if unheard:
                user_text = UNHEARD_TRANSCRIPT
            if not user_text:
                info.decision, info.reason = "ignored_noise", "nothing_heard"
                yield EmptyTranscript()
                return

            previous_user_text = _previous_user_text(config)
            safety = None
            call = NameCall()
            if config.initiative is None:
                yield Transcript(user_text)
                if not unheard:
                    call = detect_name_call(user_text)
                if call.called and config.expressions:
                    yield NameCalled(only_name=call.only_name)
            if call.only_name:
                # Only the name, so there is nothing to assess and no model to ask.
                info.decision = "name_only"
                name_reply = self._name_reply(conversation_id)
                if name_reply is None:
                    self._scene.heard(conversation_id, hearing)
                    yield EmptyTranscript("nothing_to_say")
                    return
            elif config.initiative is None:
                timing.mark("safety_start")
                if (
                    safety_task is None
                    and not unheard
                    and self._reply_during_safety
                    and screen_text(user_text).watch
                ):
                    start_early(user_text, hearing)
                if safety_task is not None:
                    safety = await safety_task
                else:
                    safety = await self._assess_safety(user_text, previous_user_text)
                timing.mark("safety")
            else:
                self._scene.asked_about(config.conversation_id, Mood(config.initiative))
            self._validate_attachment_size(config)
            if self._wants_face(user_text, config, hearing, safety):
                request = self._visual_request(
                    model_visual_plan(self._behavior_orchestrator, config.camera_mode)
                )
                yield request
                # Only compared here with the registered face; no AI service sees
                # it. Without a picture DORA says that she sees nobody.
                await self._recognize_faces(
                    config, (await visual_resolver(request)).images[:1]
                )
            plan = self._plan(
                user_text, config, hearing, call, safety, self._scene, unheard=unheard
            )
            turn_behavior = plan.behavior
            self._note_choice(info, plan.dialogue, call)
            if (
                plan.dialogue.behavior is Behavior.SILENT
                and turn_behavior.safety.reply is None
            ):
                # Told to stop: not another word, and the conversation stays open.
                info.decision = "stopped"
                yield EmptyTranscript("nothing_to_say")
                return
            images, pending_plan, can_ask = plan.images, plan.pending, plan.can_ask
            model_requested = False
            fixed_reply = turn_behavior.safety.reply
            fixed_model = SAFETY_REPLY_MODEL
            if call.only_name:
                fixed_reply, fixed_model = name_reply, NAME_REPLY_MODEL
            elif fixed_reply is not None:
                info.decision = "safety"
            # What a face showed is not something the owner said: never a memory.
            # Neither is anything said while testing with simulated sounds.
            forgettable = (
                plan.speaker_scope is not MemoryScope.ALL
                # Good enough to talk as with the owner, not to learn about them.
                or hearing.speaker is Speaker.UNSURE
                or config.initiative is not None
                or call.only_name
                or (bool(config.simulated) and not config.remember_simulated)
            )
            info.memory_scope = (
                plan.scope if fixed_reply is None else MemoryScope.NONE
            ).value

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
                prepared = await self._prepare(
                    user_text,
                    config,
                    replace(plan, images=images, can_ask=can_ask),
                    faces_note=faces_note,
                    live_context=model_requested,
                    asked_at=early.asked_at if early is not None else None,
                )
                held = await early.take(prepared) if early is not None else None
                early = None
                if held is not None:
                    prepared, llm_stream = held
                    timing.adopt_early()
                else:
                    timing.mark("llm_start")
                    llm_stream = DeltaStream(
                        self._conversation.stream(prepared),
                        on_first=lambda: timing.mark("llm_first"),
                    )
                look = LookRequestFilter(enabled=can_ask)
                opening = ""
                if config.initiative is not None or plan.may_ignore:
                    look = LookRequestFilter(enabled=True, marker=SILENT_MARKER)
                    try:
                        opening, silent = await _probe_for_look(llm_stream, look)
                    except Exception:  # noqa: BLE001 - the producer reports it
                        break
                    if silent and plan.may_ignore:
                        info.decision = "ignored_not_addressed"
                        info.behavior = Behavior.OBSERVE.value
                        info.rejected = (f"answer:{info.reason}", *info.rejected)
                        info.reason = "not_addressed"
                        yield EmptyTranscript("not_addressed")
                        return
                    if silent:
                        info.behavior = Behavior.OBSERVE.value
                        info.reason = "mood_not_confirmed"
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
                    model_name=fixed_model,
                    language=turn_behavior.decision.response_language,
                )
                llm_stream = DeltaStream(_sentences(fixed_reply))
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
                            faces=_faces_for(
                                config, turn_behavior, call, unheard=unheard
                            ),
                            guest_of=conversation_id if plan.guest else None,
                            stranger=hearing.stranger,
                            # A visitor who leaves does not send the owner away.
                            ends_session=(
                                plan.dialogue.leaving
                                and fixed_reply is None
                                and not hearing.stranger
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
            if safety_task is not None:
                safety_task.cancel()
                await asyncio.gather(safety_task, return_exceptions=True)
            if early is not None:
                await early.aclose()
            if llm_stream is not None:
                await llm_stream.aclose()

    @staticmethod
    def _note_choice(info: TurnInfo, dialogue: DialoguePlan, call: NameCall) -> None:
        info.behavior = dialogue.behavior.value
        info.reason = "called_by_name" if call.only_name else dialogue.reason
        info.intent = dialogue.intent.value
        info.rejected = dialogue.rejected
        info.steps = tuple(step.value for step in dialogue.steps)

    def _answers_owner_only(self, config: TurnConfig) -> bool:
        if config.respond_to is None:
            return self._owner_only
        return config.respond_to == "owner"

    def _wants_face(
        self,
        user_text: str,
        config: TurnConfig,
        hearing: Hearing,
        safety: SafetyAssessment | None,
    ) -> bool:
        """Whether to look who is there before saying whether DORA knows them."""
        return (
            config.camera_mode != "off"
            and config.initiative is None
            and not config.attachments
            and not hearing.stranger
            and (safety is None or not safety.flagged)
            and asks_who_they_are(user_text)
            and self._scene.needs_face(config.conversation_id)
            # Such words already bring a picture of their own.
            and self._behavior_orchestrator.multimodal.classify(user_text)
            is VisualIntent.NONE
        )

    def _plan(
        self,
        user_text: str,
        config: TurnConfig,
        hearing: Hearing,
        call: NameCall,
        safety: SafetyAssessment | None,
        scene: SceneTracker,
        *,
        unheard: bool = False,
    ) -> _TurnPlan:
        """What to ask the model. Changes nothing but ``scene``."""
        conversation_id = config.conversation_id
        turn_behavior = self._behavior_orchestrator.plan(
            user_text,
            attachments=config.attachments,
            camera_mode=config.camera_mode,
            has_live_context=bool(config.live_visual_context),
            recent_visual_age_ms=config.recent_visual_age_ms,
            safety=safety,
            previous_user_text=_previous_user_text(config),
        )
        visual_plan = turn_behavior.visual_plan
        images = tuple(config.attachments[: visual_plan.max_images])
        # Rules request a frame up front for clear "look now" language.
        # Otherwise the model may ask by replying with LOOK_MARKER.
        pending: VisualInputPlan | None = (
            visual_plan if visual_plan.needs_input else None
        )
        can_ask = (
            self._model_visual_requests
            and not images
            and pending is None
            and turn_behavior.decision.mode is not BehaviorMode.SAFETY
        )
        guidance = turn_behavior.decision.guidance
        if config.initiative is not None:
            images, pending, can_ask = tuple(config.attachments[:1]), None, False
            guidance = initiative_guidance(config.initiative)
        elif call.called:
            guidance = "\n\n".join(
                part for part in (guidance, NAME_CALL_GUIDANCE) if part
            )
        # Anyone but the owner gets neither private memories nor what the
        # owner just said: the model cannot tell what it was never given.
        speaker_scope = scene.memory_scope(conversation_id, hearing, unheard=unheard)
        history = scene.guest_history(conversation_id, speaker_scope)
        if history is None:
            history = scene.owner_history(
                conversation_id, [message.model_dump() for message in config.history]
            )
        guest = hearing.speaker is not None and speaker_scope is MemoryScope.OPEN
        # Someone else may be talking to a person in the room, not to DORA.
        may_ignore = (
            hearing.stranger
            and not unheard
            and not call.called
            and not scene.talking_to_dora(conversation_id)
        )
        scene_guidance = scene.guidance(
            conversation_id, hearing, unheard=unheard, scope=speaker_scope
        )
        if guest and config.expressions:
            scene_guidance += "\n" + HESITANT_FACE_GUIDANCE
        if may_ignore:
            pending, can_ask = None, False
        recognition = ""
        if config.initiative is None and not unheard and asks_who_they_are(user_text):
            recognition = scene.recognition(
                conversation_id,
                hearing,
                speaker_scope,
                camera_on=config.camera_mode != "off",
                name=self._owner_name(),
            )
        # The talk with this speaker, not what the owner said before a visitor.
        said = (
            [message.model_dump() for message in config.history]
            if speaker_scope is MemoryScope.ALL
            else history or []
        )
        replies = [item["content"] for item in said if item["role"] == "assistant"]
        dialogue = self._dialogue.plan(
            Moment(
                text=user_text,
                previous_text=next(
                    (m["content"] for m in reversed(said) if m["role"] == "user"), None
                ),
                last_reply=replies[-1] if replies else None,
                spoken=config.input_mode == "audio",
                unheard=unheard,
                initiative=config.initiative is not None,
                owner=speaker_scope is MemoryScope.ALL,
                safety=turn_behavior.decision.mode is BehaviorMode.SAFETY,
                looking=bool(images) or pending is not None,
                learning=turn_behavior.decision.learning,
                practice=turn_behavior.decision.practice,
                recognition=recognition,
                name_just_used=_says_name(self._owner_name(), replies[-NAME_REST:]),
                age_group=self._age_group(),
                talk=scene.talk_facts(
                    conversation_id, owner=speaker_scope is MemoryScope.ALL
                ),
            )
        )
        if not call.only_name:
            scene.talk_planned(
                conversation_id,
                dialogue,
                owner=speaker_scope is MemoryScope.ALL,
                worrying=turn_behavior.safety.category in WORRYING,
            )
        guidance = "\n\n".join(part for part in (dialogue.guidance, guidance) if part)
        scope = (
            speaker_scope
            if turn_behavior.decision.memory_retrieval_allowed
            else MemoryScope.NONE
        )
        closing_guidance = ADDRESSED_GUIDANCE if may_ignore else None
        if call.called and scope is MemoryScope.OPEN:
            closing_guidance = GUEST_NAME_CALL_GUIDANCE
        return _TurnPlan(
            behavior=turn_behavior,
            images=images,
            pending=pending,
            can_ask=can_ask,
            guidance=guidance,
            scene_guidance=scene_guidance,
            speaker_scope=speaker_scope,
            scope=scope,
            closing_guidance=closing_guidance,
            history=history,
            guest=guest,
            may_ignore=may_ignore,
            dialogue=dialogue,
        )

    async def _prepare(
        self,
        user_text: str,
        config: TurnConfig,
        plan: _TurnPlan,
        *,
        faces_note: str = "",
        live_context: bool = False,
        early_tools_allowed: asyncio.Event | None = None,
        asked_at: datetime | None = None,
    ) -> PreparedConversation:
        decision = plan.behavior.decision
        return await self._conversation.prepare(
            user_text,
            config,
            plan.images,
            include_live_context=(
                live_context or plan.behavior.visual_plan.intent.value != "none"
            ),
            behavior_guidance="\n\n".join(
                part
                for part in (plan.guidance, plan.scene_guidance, faces_note)
                if part
            ),
            memory_scope=plan.scope,
            history=plan.history,
            allow_visual_request=plan.can_ask,
            allow_tools=not decision.safety_flagged,
            language=decision.response_language,
            closing_guidance=plan.closing_guidance,
            early_tools_allowed=early_tools_allowed,
            asked_at=asked_at,
        )

    def _may_start_early(self, text: str, config: TurnConfig, hearing: Hearing) -> bool:
        """Only for turns the model will most likely answer as they are."""
        if not text or (self._answers_owner_only(config) and hearing.stranger):
            return False
        if detect_name_call(text).only_name:
            return False
        screen = screen_text(text)
        if screen.category is not SafetyCategory.NONE:
            return False
        # Without a model to clear them, ambiguous words always change the request.
        return not screen.watch or (
            self._safety_flow is not None and self._safety_flow.uses_classifier
        )

    def _early_reply(
        self, text: str, config: TurnConfig, hearing: Hearing, timing: _Timing
    ) -> EarlyReply:
        """Ask the model now what it is asked if the turn counts and is harmless."""

        async def prepare(
            tools_allowed: asyncio.Event, asked_at: datetime
        ) -> PreparedConversation | None:
            language = self._behavior_orchestrator.response_language(
                text, _previous_user_text(config)
            )
            if self._wants_face(text, config, hearing, None):
                return None
            plan = self._plan(
                text,
                config,
                hearing,
                detect_name_call(text),
                allow(language),
                self._scene.preview(config.conversation_id),
            )
            if (
                plan.images
                or plan.pending is not None
                or plan.dialogue.behavior is Behavior.SILENT
            ):
                return None
            return await self._prepare(
                text,
                config,
                plan,
                early_tools_allowed=tools_allowed,
                asked_at=asked_at,
            )

        def stream(prepared: PreparedConversation) -> DeltaStream:
            timing.mark("early_start")
            return DeltaStream(
                self._conversation.stream(prepared),
                on_first=lambda: timing.mark("early_first"),
            )

        return EarlyReply(prepare, stream)

    def _name_reply(self, conversation_id: str) -> str | None:
        """The next "Dạ" for a bare call; None when called again and again."""
        calls = self._name_calls.setdefault(conversation_id, _NameCalls())
        self._name_calls.move_to_end(conversation_id)
        while len(self._name_calls) > MAX_NAME_CALL_CONVERSATIONS:
            self._name_calls.popitem(last=False)
        now = time.monotonic()
        calls.at = [at for at in calls.at if now - at < NAME_CALL_WINDOW_SECONDS]
        calls.at.append(now)
        if len(calls.at) > NAME_CALLS_ANSWERED:
            return None
        calls.answered += 1
        return NAME_REPLIES[(calls.answered - 1) % len(NAME_REPLIES)]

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
        on_heard: Callable[[str, Hearing], None] | None = None,
    ) -> tuple[str, Hearing] | None:
        """Transcribe a provisional turn now; report it only once committed.

        The audio arrived when the speaker paused. Recognition runs during the
        rest of the end-of-speech silence; the transcript, or a failure, is
        used only if the browser commits. None means the turn was dropped.
        ``on_heard`` gets the words before that.
        """
        try:
            heard = await self._read_user_text(config, audio_bytes)
        except Exception:
            if not await commit():
                return None
            raise
        if on_heard is not None:
            on_heard(*heard)
        return heard if await commit() else None

    async def _read_user_text(
        self,
        config: TurnConfig,
        audio_bytes: bytes | None,
    ) -> tuple[str, Hearing]:
        if config.initiative is not None:
            return INITIATIVE_USER_TEXT[config.initiative], Hearing()
        if config.input_mode == "text":
            return (config.text or "").strip(), Hearing(typed=True)
        if not audio_bytes:
            return "", Hearing()

        started = time.monotonic()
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
            hearing = replace(
                hearing,
                confidence=confidence,
                listened_ms=round((time.monotonic() - started) * 1000),
            )
            if any(source.startswith("voice_") for source in config.simulated):
                # The test page played somebody else's voice; mixed with the
                # owner's own it can still sound like the owner.
                hearing = replace(hearing, speaker=Speaker.OTHER)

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
        sentence_queue: asyncio.Queue[SpeechPart | None],
        event_queue: asyncio.Queue[object],
        cancel_event: asyncio.Event,
        tts_started: asyncio.Event,
    ) -> None:
        splitter = SentenceTTSSplitter()
        tags = ExpressionTagFilter(llm_reply.faces.allowed)
        next_cue = llm_reply.faces.default
        reply_parts: list[str] = []
        queued_sentences = 0

        async def queue_sentence(sentence: str) -> None:
            nonlocal queued_sentences, next_cue
            await sentence_queue.put(SpeechPart(sentence, next_cue, queued_sentences))
            next_cue = None
            queued_sentences += 1

        async def emit(text: str) -> None:
            await emit_parts(tags.feed(text))

        async def emit_parts(parts: list[str | ExpressionCue]) -> None:
            nonlocal next_cue
            for part in parts:
                if isinstance(part, ExpressionCue):
                    # What came before the tag is spoken with the earlier face.
                    for sentence in splitter.flush():
                        await queue_sentence(sentence)
                    next_cue = part
                else:
                    await emit_text(part)

        async def emit_text(text: str) -> None:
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
            await emit_parts(tags.flush())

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
            if llm_reply.guest_of is not None and reply:
                self._scene.answered_guest(
                    llm_reply.guest_of,
                    user_text,
                    reply,
                    stranger=llm_reply.stranger,
                )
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
                    ends_session=llm_reply.ends_session,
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
        sentence_queue: asyncio.Queue[SpeechPart | None],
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
        cue: ExpressionCue | None = None
        style = VoiceStyle.NORMAL
        faces_shown = 0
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
                    sentence = clean_for_tts(queued.text)
                    # A sentence with nothing to say hands its face to the next.
                    cue = queued.cue or cue
                    # Untagged sentences go on in the last one's feeling.
                    if queued.cue is not None:
                        style = style_for(queued.cue.id)
                    spoke_any = True
                    if not sentence:
                        continue

                piece, carry = pacer.next_piece(sentence)
                synthesis_started = time.monotonic()
                async for chunk in self._speech.stream_pcm16(piece, style):
                    if cancel_event.is_set():
                        break
                    if not chunk:
                        continue
                    if cue is not None and faces_shown < MAX_CUES:
                        faces_shown += 1
                        await event_queue.put(
                            ExpressionShown(cue.id, cue.intensity, queued.index)
                        )
                    cue = None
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


class _Timing:
    """First time each step of a turn was reached."""

    def __init__(self) -> None:
        self._start = time.monotonic()
        self._marks: dict[str, float] = {}
        self._early = False

    def mark(self, step: str) -> None:
        self._marks.setdefault(step, time.monotonic())

    def adopt_early(self) -> None:
        """The reply is the one asked for early; from here it may be used."""
        self._early = True
        self.mark("early_released")

    def summary(self) -> dict[str, int]:
        """Steps in ms; ``total_`` and ``_done`` count from the audio's arrival."""
        marks = {"start": self._start, **self._marks}
        if self._early:
            marks["llm_start"] = marks["early_start"]
            if "early_first" in marks:
                marks["llm_first"] = marks["early_first"]
                # Held until the turn counted: that wait is not the voice's.
                marks["speakable"] = max(marks["llm_first"], marks["early_released"])
        elif "llm_first" in marks:
            marks["speakable"] = marks["llm_first"]
        spans = {
            "safety": ("safety_start", "safety"),
            "llm_first": ("llm_start", "llm_first"),
            "tts_first": ("speakable", "audio"),
            "total_first_audio": ("start", "audio"),
            "llm_done": ("start", "llm_done"),
            "tts_done": ("start", "done"),
        }
        return {
            name: round((marks[end] - marks[begin]) * 1000)
            for name, (begin, end) in spans.items()
            if begin in marks and end in marks
        }


def _rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 2)


@dataclass(frozen=True, slots=True)
class _TurnPlan:
    """What the model will be asked, before memories are looked up."""

    behavior: TurnBehavior
    images: tuple[ImageAttachment, ...]
    pending: VisualInputPlan | None
    can_ask: bool
    guidance: str
    scene_guidance: str
    closing_guidance: str | None
    # What the speaker may hear, and what this request may use of it.
    speaker_scope: MemoryScope
    scope: MemoryScope
    history: list[dict[str, str]] | None
    guest: bool
    may_ignore: bool
    dialogue: DialoguePlan


@dataclass(slots=True)
class _NameCalls:
    at: list[float] = field(default_factory=list)
    answered: int = 0


@dataclass(frozen=True, slots=True)
class SpeechPart:
    """One sentence for TTS with the face it carries, if it changes the face."""

    text: str
    cue: ExpressionCue | None
    index: int


@dataclass(frozen=True, slots=True)
class _Faces:
    # What the model may choose; empty for browsers without a face.
    allowed: frozenset[str] = frozenset()
    # The first sentence's face when the model chose none.
    default: ExpressionCue | None = None


def _faces_for(
    config: TurnConfig, turn_behavior: TurnBehavior, call: NameCall, *, unheard: bool
) -> _Faces:
    if not config.expressions:
        return _Faces()
    decision = turn_behavior.decision
    safety_turn = decision.safety_flagged or decision.mode is BehaviorMode.SAFETY
    if call.only_name:
        name = "obedient"
    elif turn_behavior.safety.reply is not None:
        supporting = turn_behavior.safety.action is SafetyAction.SUPPORT
        name = "concerned" if supporting else "serious"
    elif unheard:
        name = "confused"
    elif config.initiative is not None:
        name = "smile" if config.initiative == "laughing" else "concerned"
    else:
        name = FROM_SCREEN_EXPRESSION.get(decision.screen_expression.value, "neutral")
    return _Faces(
        allowed=SAFETY_EXPRESSIONS if safety_turn else frozenset(MODEL_EXPRESSIONS),
        default=ExpressionCue(name),
    )


@dataclass(frozen=True, slots=True)
class _LlmReply:
    stream: DeltaStream
    look: LookRequestFilter
    opening: str
    model_requested_visual: bool
    allow_memory: bool
    faces: _Faces
    # The conversation in which someone other than the owner gets this reply.
    guest_of: str | None = None
    stranger: bool = False
    ends_session: bool = False


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


async def _sentences(text: str) -> AsyncIterator[str]:
    """Stream a fixed reply sentence by sentence; the parts join back exactly."""
    parts = _SENTENCE_END.split(text.strip())
    for index, part in enumerate(parts):
        yield part if index == len(parts) - 1 else f"{part} "


async def _probe_for_look(
    stream: DeltaStream,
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


def _says_name(name: str | None, replies: list[str]) -> bool:
    """Whether one of these replies has the last word of the name, the given name."""
    given = name.split()[-1] if name and name.split() else ""
    return bool(given) and any(
        re.search(rf"\b{re.escape(given)}\b", reply, re.IGNORECASE) for reply in replies
    )


def _previous_user_text(config: TurnConfig) -> str | None:
    """The user's last message before this turn, for short-turn language."""
    for message in reversed(config.history):
        if message.role == "user" and message.content.strip():
            return message.content
    return None
