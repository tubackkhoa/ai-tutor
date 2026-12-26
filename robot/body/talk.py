"""Listens, asks DORA's mind for a reply, and speaks it. Runs on the event loop.

With an echo canceller people can speak over DORA. She pauses first and decides
later: only words end her reply, anything else lets her go on where she stopped.
Without one the robot does not listen while it speaks.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from body.audio.echo import Heard
from body.audio.speaker import Speaker
from body.audio.utterance import (
    MAYBE_VOICE,
    Dropped,
    Ended,
    Paused,
    Resumed,
    Started,
    UtteranceCutter,
    rms,
)
from body.errors import DeviceError
from body.face.director import ECHO_TAIL_S, Director
from body.interruption import (
    INTERRUPTED_MARK,
    UNANSWERED_MARK,
    heard_part,
    is_own_echo,
    says_to_stop,
)
from body.state import RobotState
from tutor.application.events import (
    AudioChunk,
    EmptyTranscript,
    ExpressionShown,
    NameCalled,
    TextDelta,
    TextDone,
    Transcript,
    TtsStarted,
    TurnError,
    VisualInputRequested,
)
from tutor.application.turn_service import TurnService
from tutor.application.vision_orchestrator import VisualInputResolution
from tutor.contracts.ws_turn import MAX_HISTORY_MESSAGES, HistoryMessage, TurnConfig
from tutor.ports.tts import StreamingTextToSpeech

logger = logging.getLogger(__name__)

# A quiet room is never perfectly silent; a microphone without permission is.
SILENT_MIC_S = 3.0
# RMS shown as a full bar.
FULL_BAR_RMS = 0.14
ENROLL_WAIT_S = 20.0
# How long DORA stays softer after something that could be a voice.
SOFT_S = 0.8
# An interruption has this long to turn out to be words.
DECISION_S = 6.0
# DORA's echo ends this long after she falls silent; a person who means to interrupt
# is still speaking then, for at least this long.
FADED_S = 0.25
GOES_ON_S = 0.15
NO_CAMERA = "Robot chưa có camera nên mình chưa nhìn được. Bạn kể cho mình nghe nhé."
NO_REPLY = "Mình chưa trả lời được lúc này. Bạn thử lại sau một chút nhé."

FaceOrder = Callable[[Director], None]


class Ear(Protocol):
    def open(self, on_frame: Callable[[np.ndarray, float], None]) -> None: ...

    def close(self) -> None: ...


class VoiceLikeness(Protocol):
    def __call__(self, frame: np.ndarray) -> float: ...

    def reset(self) -> None: ...


class Canceller(Protocol):
    # It knows the loudspeaker well enough to tell a person from it.
    is_ready: bool

    def clean(self, frame: np.ndarray, at: float) -> Heard: ...


@dataclass(slots=True)
class _Turn:
    task: asyncio.Task[None] | None = None
    # It has the floor: only then may it touch the loudspeaker and the face.
    began: bool = False
    words: str = ""
    reply: str = ""
    voiced: bool = False
    # Said over DORA, and over before she had fallen silent: her echo, or a "hm".
    fleeting: bool = False


class Talk:
    def __init__(
        self,
        *,
        turns: TurnService,
        tts: StreamingTextToSpeech,
        speaker: Speaker,
        microphone: Ear,
        load_voice_model: Callable[[], VoiceLikeness],
        echo: Canceller | None,
        face: Callable[[FaceOrder], None],
        state: RobotState,
        enroll: Callable[[bytes], Awaitable[None]],
        is_online: Callable[[], Awaitable[bool]],
        now: Callable[[], float] = time.monotonic,
    ) -> None:
        self._turns = turns
        self._tts = tts
        self._speaker = speaker
        self._microphone = microphone
        self._load_voice_model = load_voice_model
        self._voice_model: VoiceLikeness | None = None
        self._echo = echo
        self._face = face
        self._state = state
        self._enroll = enroll
        self._is_online = is_online
        self._now = now
        self._cutter = UtteranceCutter()
        self._history: deque[HistoryMessage] = deque(maxlen=MAX_HISTORY_MESSAGES)
        self._conversation = str(uuid.uuid4())
        self._turn: _Turn | None = None
        # Said over the current turn; it takes over if it turns out to be words.
        self._candidate: asyncio.Task[None] | None = None
        # Started at a pause, before it is certain that the speaker is done.
        self._ahead: tuple[_Turn, asyncio.Future[bool]] | None = None
        self._listening: asyncio.Task[None] | None = None
        self._enroll_until = 0.0
        # Set while nobody speaks to DORA; a reply waits for it.
        self._floor_free = asyncio.Event()
        self._floor_free.set()
        self._echo_until = 0.0
        self._soft_until = 0.0
        # When DORA fell silent for somebody, and how long they went on.
        self._yielded_at: float | None = None
        self._went_on_s = 0.0
        self._offline = False

    # ---- Orders from the phone or the robot's keys ------------------------

    async def listen(self, on: bool) -> None:
        """Open or close the microphone. Only ever called for a person's order."""
        if on == self._state.microphone:
            return
        if not on:
            await self._stop_listening()
            return
        if self._voice_model is None:
            self._voice_model = await asyncio.to_thread(self._load_voice_model)
        frames: asyncio.Queue[tuple[np.ndarray, float]] = asyncio.Queue(maxsize=200)
        loop = asyncio.get_running_loop()

        def queue(frame: np.ndarray, at: float) -> None:
            if not frames.full():
                frames.put_nowait((frame, at))

        try:
            await asyncio.to_thread(
                self._microphone.open,
                lambda frame, at: loop.call_soon_threadsafe(queue, frame, at),
            )
        except DeviceError as exc:
            self._state.update(notice=str(exc))
            return
        self._cutter = UtteranceCutter()
        self._voice_model.reset()
        self._listening = asyncio.create_task(self._hear(frames))
        self._state.update(microphone=True, notice="")
        self._face(lambda face: face.microphone(True))

    async def say(self, text: str) -> None:
        """Something typed on the phone."""
        config = self._config(input_mode="text", text=text)
        await self._drop_heard()
        await self._cancel_turn()
        turn = self._turn = _Turn()
        turn.task = asyncio.create_task(self._reply(turn, config, None, None))

    async def hush(self) -> None:
        """Stop speaking now."""
        await self._drop_heard()
        await self._cancel_turn()

    async def take_voice_sample(self) -> None:
        """The next thing said is kept as a sample of the owner's voice."""
        await self.hush()
        await self.listen(True)
        if self._state.microphone:
            self._enroll_until = self._now() + ENROLL_WAIT_S
            self._state.update(
                enrolling=True, notice="Chủ nhân nói một câu dài khoảng 4 giây nhé."
            )

    async def new_conversation(self) -> None:
        await self.hush()
        self._history.clear()
        self._conversation = str(uuid.uuid4())
        self._state.forget_messages()

    async def aclose(self) -> None:
        await self._stop_listening()
        await self.hush()
        self._speaker.close()

    # ---- Hearing ----------------------------------------------------------

    async def _stop_listening(self) -> None:
        # The microphone goes first, whatever happens to the rest.
        self._microphone.close()
        task, self._listening = self._listening, None
        if task is not None:
            await _cancelled(task)
        await self._drop_heard()
        self._cutter.reset()
        self._free_floor()
        self._state.update(microphone=False, enrolling=False)
        self._face(lambda face: face.microphone(False))

    async def _hear(self, frames: asyncio.Queue[tuple[np.ndarray, float]]) -> None:
        try:
            await self._hear_frames(frames)
        except Exception as exc:  # noqa: BLE001 - never leave it open and unheard
            logger.error("Listening failed: %s", type(exc).__name__)
            self._microphone.close()
            self._listening = None
            self._cutter.reset()
            self._free_floor()
            self._state.update(
                microphone=False, enrolling=False, notice="Micro bị ngắt. Bật lại nhé."
            )
            self._face(lambda face: face.microphone(False))

    async def _hear_frames(
        self, frames: asyncio.Queue[tuple[np.ndarray, float]]
    ) -> None:
        silent_s = 0.0
        while True:
            frame, at = await frames.get()
            seconds = len(frame) / 16_000
            if silent_s < SILENT_MIC_S:
                silent_s = 0.0 if np.any(frame) else silent_s + seconds
                if silent_s >= SILENT_MIC_S:
                    self._state.update(
                        notice="Micro không có tiếng. Trên Mac: Cài đặt hệ thống > "
                        "Quyền riêng tư > Micro, rồi bật cho ứng dụng đang chạy robot."
                    )
            heard = Heard(frame, frame, True)
            if self._echo is not None:
                heard = self._echo.clean(frame, at)
                frame = heard.sound
            over_dora = self._hears_dora()
            if over_dora and not (self._echo is not None and self._echo.is_ready):
                await self._forget_utterance()
                continue
            assert self._voice_model is not None
            if over_dora and not self._cutter.speaking:
                likely = self._voice_model(heard.strict)
                likely = likely if heard.stands_out else 0.0
            else:
                likely = self._voice_model(frame)
            event = self._cutter.feed(frame, likely, over_dora=over_dora)
            if (
                self._yielded_at is not None
                and likely >= MAYBE_VOICE
                and self._now() - self._yielded_at > FADED_S
            ):
                self._went_on_s += seconds
            self._soften(over_dora and likely >= MAYBE_VOICE)
            level = min(1.0, rms(frame) / FULL_BAR_RMS)
            floor, speaking = self._cutter.noise_floor, self._cutter.speaking
            self._face(
                lambda face, level=level, floor=floor, speaking=speaking: (
                    face.mic_frame(level, floor, speaking)
                )
            )
            if event is not None:
                await self._on_utterance(event)
            elif self._state.enrolling and self._now() > self._enroll_until:
                self._state.update(
                    enrolling=False, notice="Mình chưa nghe thấy câu nào."
                )

    def _hears_dora(self) -> bool:
        if self._state.speaking or self._speaker.is_playing:
            self._echo_until = self._now() + ECHO_TAIL_S
        return self._now() < self._echo_until

    def _soften(self, maybe_voice: bool) -> None:
        """Speak lower while a person may be starting, to hear whether it is one."""
        if maybe_voice:
            self._soft_until = self._now() + SOFT_S
        self._speaker.soft = self._now() < self._soft_until

    async def _forget_utterance(self) -> None:
        if self._cutter.speaking or self._ahead:
            await self._drop_ahead()
        self._cutter.reset()
        self._free_floor()

    def _free_floor(self) -> None:
        self._floor_free.set()
        self._speaker.go_on()

    def _give_floor_back(self) -> None:
        """Nothing was said after all; DORA goes on, unless they speak again."""
        if not self._cutter.speaking:
            self._free_floor()

    async def _on_utterance(self, event: object) -> None:
        if isinstance(event, Started):
            self._floor_free.clear()
            self._went_on_s = 0.0
            self._yielded_at = self._now() if self._speaker.is_playing else None
            self._speaker.hold()
        elif isinstance(event, Paused):
            if not self._state.enrolling:
                self._start_ahead(event.wav)
        elif isinstance(event, Resumed):
            await self._drop_ahead()
        elif isinstance(event, Dropped):
            self._give_floor_back()
        elif isinstance(event, Ended):
            await self._utterance_done(event)

    async def _utterance_done(self, event: Ended) -> None:
        if self._state.enrolling:
            await self._drop_ahead()
            self._state.update(enrolling=False)
            try:
                await self._enroll(event.wav)
            except ValueError as exc:
                self._state.update(notice=str(exc))
            self._give_floor_back()
            return
        await self._drop_candidate()
        if self._ahead is None or not event.known:
            await self._drop_ahead()
            self._start_ahead(event.wav)
        assert self._ahead is not None
        turn, commit = self._ahead
        self._ahead = None
        self._candidate = turn.task
        turn.fleeting = self._yielded_at is not None and self._went_on_s < GOES_ON_S
        commit.set_result(True)
        asyncio.get_running_loop().call_later(DECISION_S, self._give_floor_back)

    # ---- Turns ------------------------------------------------------------

    def _config(self, **values: object) -> TurnConfig:
        return TurnConfig(
            history=self._history_so_far(),
            conversation_id=self._conversation,
            expressions=True,
            **values,
        )

    def _history_so_far(self) -> list[HistoryMessage]:
        """The history as it stands if the current reply ends here."""
        history = list(self._history)
        if self._turn is not None:
            history += _exchange(self._turn.words, self._heard_of(self._turn))
        return history[-MAX_HISTORY_MESSAGES:]

    def _heard_of(self, turn: _Turn) -> str:
        if not turn.voiced:
            return ""
        heard = heard_part(
            turn.reply,
            heard_seconds=self._speaker.heard_seconds,
            total_seconds=self._speaker.total_seconds,
            complete=self._speaker.finished,
        )
        whole = heard == turn.reply.strip()
        return heard if whole or not heard else f"{heard} {INTERRUPTED_MARK}"

    def _start_ahead(self, wav: bytes) -> None:
        commit: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        config = self._config(input_mode="audio", await_commit=True)
        turn = _Turn()
        turn.task = asyncio.create_task(self._reply(turn, config, wav, commit))
        self._ahead = (turn, commit)

    async def _drop_ahead(self) -> None:
        ahead, self._ahead = self._ahead, None
        if ahead is not None and ahead[0].task is not None:
            await _cancelled(ahead[0].task)

    async def _drop_candidate(self) -> None:
        candidate, self._candidate = self._candidate, None
        # Once it has taken over it is the turn, and no longer undecided.
        if candidate and not (self._turn and self._turn.task is candidate):
            await _cancelled(candidate)

    async def _drop_heard(self) -> None:
        await self._drop_ahead()
        await self._drop_candidate()

    async def _cancel_turn(self) -> None:
        turn = self._turn
        if turn is not None and turn.task is not None:
            await _cancelled(turn.task)
        # A task cancelled before its first step never ran its clean-up.
        if self._turn is turn:
            self._turn = None

    async def _take_over(self, turn: _Turn) -> bool:
        """Something was said while another turn runs. True: answer it instead."""
        current = self._turn
        if current is not None:
            stop = current.voiced and says_to_stop(turn.words, current.reply)
            if turn.fleeting and not stop:
                return False
            if current.voiced and is_own_echo(turn.words, current.reply):
                return False
            await self._cancel_turn()
            if stop:
                self._state.said("user", turn.words)
                return False
        self._begin(turn)
        return True

    def _begin(self, turn: _Turn) -> None:
        self._turn = turn
        turn.began = True
        self._state.update(notice="")
        self._face(lambda face: face.turn_sent())
        self._give_floor_back()

    async def _reply(
        self,
        turn: _Turn,
        config: TurnConfig,
        wav: bytes | None,
        commit: asyncio.Future[bool] | None,
    ) -> None:
        cut_off = True
        try:
            if commit is None:
                self._begin(turn)

            async def committed() -> bool:
                assert commit is not None
                counts = await commit
                # Over another turn it has to be words first.
                if counts and self._turn is None:
                    self._begin(turn)
                return counts

            await self._run(
                turn, config, wav, committed if commit is not None else None
            )
            cut_off = False
        except DeviceError as exc:
            self._state.update(notice=str(exc))
        except Exception as exc:  # noqa: BLE001 - a turn must never end the robot
            # The text of an error may hold what was said; its type does not.
            logger.error("The turn failed: %s", type(exc).__name__)
            if turn.began:
                self._state.update(notice=NO_REPLY)
        finally:
            if turn.began:
                self._turn = None
                self._speaker.stop()
                self._state.update(speaking=False)
                self._face(lambda face: face.quiet(cut_off=cut_off))
            self._give_floor_back()

    async def _run(
        self,
        turn: _Turn,
        config: TurnConfig,
        wav: bytes | None,
        commit: Callable[[], Awaitable[bool]] | None,
    ) -> None:
        problem: str | None = None
        done = no_camera = False

        async def no_picture(request: VisualInputRequested) -> VisualInputResolution:
            nonlocal no_camera
            no_camera = True
            return VisualInputResolution(unavailable_reason=NO_CAMERA)

        try:
            async with aclosing(
                self._turns.stream(config, wav, no_picture, commit=commit)
            ) as events:
                async for event in events:
                    if isinstance(event, Transcript):
                        words = turn.words = event.text
                        if not turn.began and not await self._take_over(turn):
                            return
                        self._state.said("user", words)
                        self._face(lambda face, words=words: face.heard(words))
                    elif not turn.began:
                        # No words: whoever was speaking goes on.
                        return
                    elif isinstance(event, NameCalled):
                        self._face(lambda face: face.name_called())
                    elif isinstance(event, ExpressionShown):
                        self._show_expression(event, turn.voiced)
                    elif isinstance(event, TextDelta):
                        reply = turn.reply = turn.reply + event.delta
                        self._face(lambda face, reply=reply: face.reply_text(reply))
                    elif isinstance(event, TtsStarted):
                        await self._voice_begins(event.sample_rate)
                        turn.voiced = True
                    elif isinstance(event, AudioChunk):
                        self._speaker.push(event.data)
                    elif isinstance(event, TextDone):
                        turn.reply = event.reply
                        self._set_offline(False)
                    elif isinstance(event, EmptyTranscript):
                        self._face(lambda face, why=event.reason: face.ignored(why))
                    elif isinstance(event, TurnError):
                        problem = event.message
            if problem is not None and not turn.reply:
                turn.reply = NO_CAMERA if no_camera else await self._why_no_reply()
                await self._speak(turn.reply)
                turn.voiced = True
            if turn.voiced:
                self._speaker.finish()
                await self._speaker.drained()
            done = True
        finally:
            if turn.began:
                self._remember(turn, done=done, failed=problem is not None)

    def _remember(self, turn: _Turn, *, done: bool, failed: bool) -> None:
        # DORA must not believe that she said what nobody heard.
        reply = turn.reply if done else self._heard_of(turn)
        if reply:
            self._state.said("dora", reply)
        if turn.words and not failed and (reply or not done):
            self._history.extend(_exchange(turn.words, reply))

    async def _voice_begins(self, sample_rate: int) -> None:
        # Somebody is just adding something: let them finish.
        await self._floor_free.wait()
        await asyncio.to_thread(self._speaker.start, sample_rate)
        self._state.update(speaking=True)
        self._face(lambda face: face.voice_started())

    def _show_expression(self, event: ExpressionShown, voiced: bool) -> None:
        # Read now: by the next frame more sound may be waiting.
        at = self._speaker.next_start if voiced and self._speaker.is_playing else None
        self._face(
            lambda face: face.expression(event.id, event.intensity, event.sentence, at)
        )

    async def _why_no_reply(self) -> str:
        online = await self._is_online()
        self._set_offline(not online)
        if online:
            return NO_REPLY
        return "Mình đang mất kết nối mạng. Khi có mạng lại mình nói chuyện tiếp nhé."

    def _set_offline(self, down: bool) -> None:
        if down != self._offline:
            self._offline = down
            self._face(lambda face: face.offline(down))

    async def _speak(self, text: str) -> None:
        """A fixed sentence, by the local voice."""
        self._face(lambda face: face.reply_text(text))
        self._face(lambda face: face.expression("sorry"))
        rate = await asyncio.to_thread(lambda: self._tts.sample_rate)
        await self._voice_begins(rate)
        async for chunk in self._tts.stream_pcm16(text):
            self._speaker.push(chunk)


def _exchange(words: str, reply: str) -> list[HistoryMessage]:
    if not words:
        return []
    return [
        HistoryMessage(role="user", content=words),
        HistoryMessage(role="assistant", content=reply or UNANSWERED_MARK),
    ]


async def _cancelled(task: asyncio.Task[None]) -> None:
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
