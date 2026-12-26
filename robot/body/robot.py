"""Builds the robot around DORA's mind: ears, mouth, face and the phones."""

from __future__ import annotations

import asyncio
import logging
import tempfile
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

from fastapi import FastAPI

from body.api import (
    Express,
    FreshFiles,
    Listen,
    PhoneGate,
    Say,
    Volume,
    page_route,
    router,
)
from body.audio.echo import EchoCanceller
from body.audio.microphone import Microphone
from body.audio.speaker import Speaker
from body.audio.voice_model import VoiceModel
from body.face.director import Director
from body.face.pose import ExpressionLibrary, Face
from body.phones import Phones
from body.state import RobotState
from body.talk import Canceller, Ear, Talk, VoiceLikeness
from tutor.application.scene import read_levels
from tutor.config import PROJECT_ROOT, Settings
from tutor.main import create_app
from tutor.ports.errors import ProviderUnavailableError
from tutor.ports.providers import ProviderSet

logger = logging.getLogger(__name__)

MOBILE_DIR = PROJECT_ROOT / "mobile"


class Robot:
    """Everything with a body. The face belongs to the thread that draws."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        providers: ProviderSet | None = None,
        speaker: Speaker | None = None,
        microphone: Ear | None = None,
        load_voice_model: Callable[[], VoiceLikeness] = VoiceModel,
        echo: Canceller | None = None,
    ) -> None:
        # Without a camera the model must not ask for a picture.
        settings = replace(settings or Settings.from_env(), model_visual_requests=False)
        self.app: FastAPI = create_app(settings=settings, providers=providers)
        self._identity = self.app.state.owner_identity
        self._audio = self.app.state.providers.audio
        self.library = ExpressionLibrary.load()
        self.speaker = speaker or Speaker()
        if echo is None and settings.voice_interrupt:
            echo = _echo_canceller(self.speaker)
        self.state = RobotState()
        self.phones = Phones(settings.data_dir / "robot" / "phones.json")
        self.ready = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._face_orders: deque[Callable[[Director], None]] = deque()
        self.director = Director(
            Face(self.library),
            self.speaker,
            on_state=lambda phase: self.call(lambda: self.state.update(phase=phase)),
        )
        # Until everything is loaded.
        self.director.face.set_base("sleeping")
        self.talk = Talk(
            turns=self.app.state.turn_service,
            tts=self.app.state.providers.tts,
            speaker=self.speaker,
            microphone=microphone or Microphone(),
            load_voice_model=load_voice_model,
            echo=echo,
            face=self._face_orders.append,
            state=self.state,
            enroll=self._enroll,
            is_online=self.app.state.providers.llm.is_available,
        )
        self._simple_orders = {
            "hush": self.talk.hush,
            "take_voice_sample": self.talk.take_voice_sample,
            "new_conversation": self.talk.new_conversation,
            "forget_voice": self._forget_voice,
            "invite_phone": self.invite_phone,
            "stop_inviting": self.stop_inviting,
            "forget_phones": self._forget_phones,
        }
        self._add_phone_side()
        self._show_identity()

    # ---- The thread that draws --------------------------------------------

    def tick(self) -> None:
        """One step of the face: what happened since the last frame, then time."""
        while self._face_orders:
            self._face_orders.popleft()(self.director)
        if self.ready:
            self.director.tick()
        else:
            self.director.face.update()

    def call(self, action: Callable[[], object]) -> None:
        """Run something on the event loop, from any thread."""
        if self._loop is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(action)

    def call_async(self, start: Callable[[], object]) -> None:
        """The same for a coroutine function."""
        self.call(lambda: self._keep(asyncio.ensure_future(start())))

    # ---- Orders -----------------------------------------------------------

    async def obey(self, order: object) -> None:
        if isinstance(order, Express):
            self._face_orders.append(lambda face: face.asked_to_show(order.id))
        elif isinstance(order, Listen):
            await self.talk.listen(order.on)
        elif isinstance(order, Say):
            await self.talk.say(order.text)
        elif isinstance(order, Volume):
            self.speaker.volume = order.value
            self.state.update(volume=self.speaker.volume)
        else:
            await self._simple_orders[order.do]()

    async def _forget_voice(self) -> None:
        if self._identity is not None:
            await asyncio.to_thread(self._identity.forget)
        self._show_identity()
        self.state.update(notice="Đã xóa mẫu giọng. DORA sẽ trả lời mọi người.")

    async def invite_phone(self) -> None:
        self.phones.invite()
        self.state.update(pairing=True)

    async def stop_inviting(self) -> None:
        self.phones.stop_inviting()
        self.state.update(pairing=self.phones.code is not None)

    async def _forget_phones(self) -> None:
        self.phones.forget_all()
        # Whoever listens in now is no longer allowed to.
        await self.talk.listen(False)
        self.state.update(pairing=True)
        # Even if nothing changed: every phone's connection checks its key again.
        self.state.tell()

    def pair_phone(self, code: str) -> str:
        key = self.phones.pair(code)
        self.state.update(pairing=False)
        self._face_orders.append(lambda face: face.asked_to_show("greeting"))
        return key

    # ---- Inside -----------------------------------------------------------

    async def _enroll(self, wav: bytes) -> None:
        if self._identity is None:
            raise ValueError("Nhận diện chủ nhân đang tắt.")

        def enroll() -> int:
            with tempfile.TemporaryDirectory() as folder:
                path = self._audio.prepare(wav, ".wav", Path(folder))
                levels = read_levels(path)
                return self._identity.enroll_voice(
                    path, levels.voiced_seconds if levels else 0.0
                )

        try:
            count = await asyncio.to_thread(enroll)
        except (ProviderUnavailableError, OSError, EOFError) as exc:
            raise ValueError("Chưa lưu được mẫu giọng. Thử lại nhé.") from exc
        self._show_identity()
        self.state.update(notice=f"Đã lưu mẫu giọng {count}/5.")
        self._face_orders.append(lambda face: face.asked_to_show("grateful"))

    def _show_identity(self) -> None:
        if self._identity is not None:
            self.state.update(
                voice_samples=len(self._identity.profile.voices),
                voice_outdated=self._identity.voice_outdated,
            )

    def _add_phone_side(self) -> None:
        app = self.app
        app.state.robot = self
        app.include_router(page_route(MOBILE_DIR))
        app.include_router(router)
        app.mount("/mobile", FreshFiles(directory=MOBILE_DIR), name="mobile")
        app.add_middleware(PhoneGate, phones=self.phones)
        mind = app.router.lifespan_context
        self._tasks: set[asyncio.Future] = set()

        @asynccontextmanager
        async def lifespan(app: FastAPI) -> AsyncIterator[None]:
            async with mind(app):
                self._loop = asyncio.get_running_loop()
                self.state.update(pairing=self.phones.code is not None)
                self.ready = True
                self._face_orders.append(lambda face: face.woke_up())
                self._keep(asyncio.ensure_future(self._watch_code()))
                try:
                    yield
                finally:
                    for task in list(self._tasks):
                        task.cancel()
                    await self.talk.aclose()
                    self._loop = None

        app.router.lifespan_context = lifespan

    async def _watch_code(self) -> None:
        while True:
            await asyncio.sleep(5)
            self.phones.refresh()
            self.state.update(pairing=self.phones.code is not None)

    def _keep(self, task: asyncio.Future) -> None:
        # The event loop alone would let a running task be collected.
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)


def _echo_canceller(speaker: Speaker) -> Canceller | None:
    try:
        return EchoCanceller(speaker.played)
    except ImportError:
        logger.warning(
            "No echo canceller (pywebrtc-audio): the robot cannot be interrupted."
        )
        return None
