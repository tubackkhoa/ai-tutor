"""Listens, asks DORA's mind for a reply, and speaks it. Runs on the event loop.

First version of a robot without a browser: nothing cancels the loudspeaker's echo,
so the robot does not listen while it speaks.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable
from contextlib import aclosing
from typing import Protocol

import numpy as np

from body.audio.speaker import Speaker
from body.audio.utterance import (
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
NO_CAMERA = "Robot chưa có camera nên mình chưa nhìn được. Bạn kể cho mình nghe nhé."
NO_REPLY = "Mình chưa trả lời được lúc này. Bạn thử lại sau một chút nhé."

FaceOrder = Callable[[Director], None]


class Ear(Protocol):
    def open(self, on_frame: Callable[[np.ndarray], None]) -> None: ...

    def close(self) -> None: ...


class VoiceLikeness(Protocol):
    def __call__(self, frame: np.ndarray) -> float: ...

    def reset(self) -> None: ...


class Talk:
    def __init__(
        self,
        *,
        turns: TurnService,
        tts: StreamingTextToSpeech,
        speaker: Speaker,
        microphone: Ear,
        load_voice_model: Callable[[], VoiceLikeness],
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
        self._face = face
        self._state = state
        self._enroll = enroll
        self._is_online = is_online
        self._now = now
        self._cutter = UtteranceCutter()
        self._history: deque[HistoryMessage] = deque(maxlen=MAX_HISTORY_MESSAGES)
        self._conversation = str(uuid.uuid4())
        self._turn: asyncio.Task[None] | None = None
        # Started at a pause, before it is certain that the speaker is done.
        self._ahead: tuple[asyncio.Task[None], asyncio.Future[bool]] | None = None
        self._listening: asyncio.Task[None] | None = None
        self._enroll_until = 0.0
        # Set while nobody speaks to DORA; a reply waits for it.
        self._floor_free = asyncio.Event()
        self._floor_free.set()
        self._deaf_until = 0.0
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
        frames: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=200)
        loop = asyncio.get_running_loop()

        def queue(frame: np.ndarray) -> None:
            if not frames.full():
                frames.put_nowait(frame)

        try:
            await asyncio.to_thread(
                self._microphone.open,
                lambda frame: loop.call_soon_threadsafe(queue, frame),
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
        await self._drop_ahead()
        await self._replace_turn(self._reply(config, None, None))

    async def hush(self) -> None:
        """Stop speaking now."""
        await self._drop_ahead()
        await self._replace_turn(None)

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
        await self._drop_ahead()
        self._floor_free.set()
        self._state.update(microphone=False, enrolling=False)
        self._face(lambda face: face.microphone(False))

    async def _hear(self, frames: asyncio.Queue[np.ndarray]) -> None:
        try:
            await self._hear_frames(frames)
        except Exception as exc:  # noqa: BLE001 - never leave it open and unheard
            logger.error("Listening failed: %s", type(exc).__name__)
            self._microphone.close()
            self._listening = None
            self._floor_free.set()
            self._state.update(
                microphone=False, enrolling=False, notice="Micro bị ngắt. Bật lại nhé."
            )
            self._face(lambda face: face.microphone(False))

    async def _hear_frames(self, frames: asyncio.Queue[np.ndarray]) -> None:
        silent_s = 0.0
        while True:
            frame = await frames.get()
            seconds = len(frame) / 16_000
            if silent_s < SILENT_MIC_S:
                silent_s = 0.0 if np.any(frame) else silent_s + seconds
                if silent_s >= SILENT_MIC_S:
                    self._state.update(
                        notice="Micro không có tiếng. Trên Mac: Cài đặt hệ thống > "
                        "Quyền riêng tư > Micro, rồi bật cho ứng dụng đang chạy robot."
                    )
            if self._deaf():
                await self._forget_utterance()
                continue
            assert self._voice_model is not None
            likely = self._voice_model(frame)
            event = self._cutter.feed(frame, likely)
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

    def _deaf(self) -> bool:
        if self._state.speaking or self._speaker.is_playing:
            self._deaf_until = self._now() + ECHO_TAIL_S
        return self._now() < self._deaf_until

    async def _forget_utterance(self) -> None:
        if self._cutter.speaking or self._ahead:
            await self._drop_ahead()
        self._cutter.reset()
        self._floor_free.set()

    async def _on_utterance(self, event: object) -> None:
        if isinstance(event, Started):
            self._floor_free.clear()
        elif isinstance(event, Paused):
            if not self._state.enrolling:
                self._start_ahead(event.wav)
        elif isinstance(event, Resumed):
            await self._drop_ahead()
        elif isinstance(event, Dropped):
            self._floor_free.set()
        elif isinstance(event, Ended):
            await self._utterance_done(event)
            self._floor_free.set()

    async def _utterance_done(self, event: Ended) -> None:
        if self._state.enrolling:
            await self._drop_ahead()
            self._state.update(enrolling=False)
            try:
                await self._enroll(event.wav)
            except ValueError as exc:
                self._state.update(notice=str(exc))
            return
        ahead, self._ahead = self._ahead, None
        if ahead is not None and event.known:
            task, commit = ahead
            await self._cancel_turn()
            self._turn = task
            commit.set_result(True)
            return
        self._ahead = ahead
        await self._drop_ahead()
        await self._replace_turn(
            self._reply(self._config(input_mode="audio"), event.wav, None)
        )

    # ---- Turns ------------------------------------------------------------

    def _config(self, **values: object) -> TurnConfig:
        return TurnConfig(
            history=list(self._history),
            conversation_id=self._conversation,
            expressions=True,
            **values,
        )

    def _start_ahead(self, wav: bytes) -> None:
        commit: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        config = self._config(input_mode="audio", await_commit=True)
        self._ahead = (asyncio.create_task(self._reply(config, wav, commit)), commit)

    async def _drop_ahead(self) -> None:
        ahead, self._ahead = self._ahead, None
        if ahead is not None:
            await _cancelled(ahead[0])

    async def _cancel_turn(self) -> None:
        turn, self._turn = self._turn, None
        if turn is not None:
            await _cancelled(turn)

    async def _replace_turn(self, reply) -> None:
        await self._cancel_turn()
        if reply is not None:
            self._turn = asyncio.create_task(reply)

    async def _reply(
        self,
        config: TurnConfig,
        wav: bytes | None,
        commit: asyncio.Future[bool] | None,
    ) -> None:
        counts = commit is None
        cut_off = True
        try:
            if counts:
                self._turn_begins()

            async def committed() -> bool:
                nonlocal counts
                assert commit is not None
                counts = await commit
                if counts:
                    self._turn_begins()
                return counts

            await self._run(config, wav, committed if commit is not None else None)
            cut_off = False
        except DeviceError as exc:
            self._state.update(notice=str(exc))
        except Exception as exc:  # noqa: BLE001 - a turn must never end the robot
            # The text of an error may hold what was said; its type does not.
            logger.error("The turn failed: %s", type(exc).__name__)
            self._state.update(notice=NO_REPLY)
        finally:
            if counts:
                self._speaker.stop()
                self._state.update(speaking=False)
                self._face(lambda face: face.quiet(cut_off=cut_off))

    def _turn_begins(self) -> None:
        self._state.update(notice="")
        self._face(lambda face: face.turn_sent())

    async def _run(
        self,
        config: TurnConfig,
        wav: bytes | None,
        commit: Callable[[], Awaitable[bool]] | None,
    ) -> None:
        words = reply = ""
        problem: str | None = None
        voiced = finished = no_camera = False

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
                        words = event.text
                        self._state.said("user", words)
                        self._face(lambda face, words=words: face.heard(words))
                    elif isinstance(event, NameCalled):
                        self._face(lambda face: face.name_called())
                    elif isinstance(event, ExpressionShown):
                        self._show_expression(event, voiced)
                    elif isinstance(event, TextDelta):
                        reply += event.delta
                        self._face(lambda face, reply=reply: face.reply_text(reply))
                    elif isinstance(event, TtsStarted):
                        await self._voice_begins(event.sample_rate)
                        voiced = True
                    elif isinstance(event, AudioChunk):
                        self._speaker.push(event.data)
                    elif isinstance(event, TextDone):
                        reply = event.reply
                        self._set_offline(False)
                    elif isinstance(event, EmptyTranscript):
                        self._face(lambda face, why=event.reason: face.ignored(why))
                    elif isinstance(event, TurnError):
                        problem = event.message
            finished = True
            if problem is not None and not reply:
                reply = NO_CAMERA if no_camera else await self._why_no_reply()
                await self._speak(reply)
                voiced = True
            if voiced:
                self._speaker.finish()
                await self._speaker.drained()
        finally:
            # Also when interrupted: what DORA began to say was said.
            if reply and (voiced or finished):
                self._state.said("dora", reply)
                if words and problem is None:
                    self._history.append(HistoryMessage(role="user", content=words))
                    self._history.append(
                        HistoryMessage(role="assistant", content=reply)
                    )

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


async def _cancelled(task: asyncio.Task[None]) -> None:
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
