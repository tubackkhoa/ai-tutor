"""The robot's display. On a Mac a window, on a board the bare screen (SDL KMS/DRM)."""

from __future__ import annotations

import socket
import time
from typing import TYPE_CHECKING

import numpy as np
import pygame
from pygame._sdl2 import video

from body.face.screen import PairingCard, Screen, View

if TYPE_CHECKING:
    from body.robot import Robot

FRAMES_PER_SECOND = 60
SIZE = (1024, 600)
ADDRESS_CHECK_S = 5.0


def lan_address() -> str | None:
    """The robot's address in the local network. Sends nothing."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("192.0.2.1", 9))
            return probe.getsockname()[0]
        except OSError:
            return None


class Window:
    """Must be made and run on the main thread."""

    def __init__(self, robot: Robot, port: int, *, fullscreen: bool = False) -> None:
        self._robot = robot
        self._port = port
        self._address = ""
        self._address_at = -ADDRESS_CHECK_S
        pygame.display.init()
        self._window = pygame.Window(
            "DORA",
            SIZE,
            resizable=True,
            allow_high_dpi=True,
            fullscreen_desktop=fullscreen,
        )
        self._fullscreen = fullscreen
        self._renderer = video.Renderer(self._window, vsync=True)
        self._screen = Screen()
        self._picture = np.zeros((0, 0, 3), dtype=np.uint8)
        pygame.mouse.set_visible(not fullscreen)

    def run(self, still_running) -> None:
        """Until the window is closed or ``still_running`` says no."""
        clock = pygame.time.Clock()
        while still_running() and self._handle_keys():
            self._draw()
            clock.tick(FRAMES_PER_SECOND)

    def close(self) -> None:
        self._window.destroy()
        pygame.display.quit()

    def _draw(self) -> None:
        width, height = self._renderer.get_viewport().size
        if self._picture.shape[:2] != (height, width):
            self._picture = np.zeros((height, width, 3), dtype=np.uint8)
            self._texture = video.Texture(
                self._renderer, (width, height), streaming=True
            )
            self._robot.director.subtitle_max = self._screen.subtitle_limit(
                width, height
            )
        self._robot.tick()
        self._screen.paint(self._picture, self._robot.director.face, self._view())
        self._texture.update(
            pygame.image.frombuffer(self._picture, (width, height), "RGB")
        )
        self._renderer.clear()
        self._texture.draw()
        self._renderer.present()

    def _view(self) -> View:
        robot = self._robot
        if not robot.ready:
            return View(subtitle="DORA đang thức dậy…")
        code = robot.phones.code
        return View(
            subtitle=robot.director.subtitle(),
            signs=robot.director.signs,
            pairing=PairingCard(code, self._where()) if code else None,
        )

    def _where(self) -> str:
        if time.monotonic() - self._address_at >= ADDRESS_CHECK_S:
            self._address_at = time.monotonic()
            self._address = f"http://{lan_address() or '127.0.0.1'}:{self._port}"
        return self._address

    def _handle_keys(self) -> bool:
        robot = self._robot
        for event in pygame.event.get():
            if event.type in (pygame.QUIT, pygame.WINDOWCLOSE):
                return False
            if event.type != pygame.KEYDOWN:
                continue
            if event.key == pygame.K_q and event.mod & (
                pygame.KMOD_META | pygame.KMOD_CTRL
            ):
                return False
            if event.key in (pygame.K_f, pygame.K_ESCAPE):
                self._set_fullscreen(event.key == pygame.K_f and not self._fullscreen)
            elif event.key == pygame.K_m:
                on = not robot.state.microphone
                robot.call_async(lambda on=on: robot.talk.listen(on))
            elif event.key == pygame.K_SPACE:
                robot.call_async(robot.talk.hush)
            elif event.key == pygame.K_p:
                robot.call_async(
                    robot.stop_inviting if robot.phones.code else robot.invite_phone
                )
        return True

    def _set_fullscreen(self, on: bool) -> None:
        if on == self._fullscreen:
            return
        self._fullscreen = on
        if on:
            self._window.set_fullscreen(True)
        else:
            self._window.set_windowed()
        pygame.mouse.set_visible(not on)
