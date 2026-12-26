"""The grown-ups' PIN of one profile: what a child at the page cannot change.

Without a PIN nothing is locked. With one, the settings, samples, memories and the
test page need it again after ``UNLOCK_SECONDS``. It keeps a child out, nobody
else: four digits are no password, and the account's password can replace it.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import secrets
import time
from collections.abc import Callable
from itertools import pairwise

from tutor.application.access import (
    MAX_FAILURES_PER_CLIENT,
    LoginLimiter,
    hash_password,
    verify_password,
)
from tutor.ports.grown_up import PinRepository

logger = logging.getLogger(__name__)

UNLOCK_SECONDS = 15 * 60
_PIN = re.compile(r"[0-9]{4}")
# Stands for a PIN that is there but cannot be read: matches nothing.
_UNREADABLE = "damaged"
_KEY = ("pin", "pin")


class WrongPinError(Exception):
    pass


class WeakPinError(ValueError):
    pass


class GrownUpLock:
    def __init__(
        self,
        repository: PinRepository,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._repository = repository
        self._clock = clock
        self._limiter = LoginLimiter(clock=clock)
        self._hashing = asyncio.Semaphore(1)
        # Hashes of the keys handed out, with the time each one ends. In memory
        # only, so a restart locks.
        self._open: dict[str, float] = {}
        self._stored = self._load()

    @property
    def pin_set(self) -> bool:
        return self._stored is not None

    def seconds_open(self, key: str | None) -> int:
        """How long this browser may still change things; 0 when locked."""
        if not key:
            return 0
        return max(0, int(self._open.get(_digest(key), 0.0) - self._clock()))

    def allows(self, key: str | None) -> bool:
        return not self.pin_set or self.seconds_open(key) > 0

    async def unlock(self, pin: str) -> str:
        """A key for this browser. Raises ``TooManyAttemptsError`` after 5 misses."""
        self._limiter.admit(
            _KEY, per_client=MAX_FAILURES_PER_CLIENT, total=MAX_FAILURES_PER_CLIENT
        )
        stored = self._stored
        async with self._hashing:
            right = stored is not None and await asyncio.to_thread(
                verify_password, pin, stored
            )
        # Changed while this was being checked: the old one opens nothing.
        if not right or stored != self._stored:
            raise WrongPinError
        self._limiter.forgive(_KEY)
        return self._hand_out()

    def lock(self, key: str | None) -> None:
        if key:
            self._open.pop(_digest(key), None)

    async def set_pin(self, pin: str) -> str:
        """Only for someone the caller has checked. Locks every other browser."""
        if not _PIN.fullmatch(pin):
            raise WeakPinError("Mã PIN gồm đúng 4 chữ số.")
        if _easy(pin):
            raise WeakPinError("Mã này trẻ dễ đoán. Hãy chọn mã khác.")
        async with self._hashing:
            hashed = await asyncio.to_thread(hash_password, pin)
            await asyncio.to_thread(self._repository.save, hashed)
            self._stored = hashed
        self._open.clear()
        self._limiter.forgive(_KEY)
        return self._hand_out()

    async def remove_pin(self) -> None:
        async with self._hashing:
            await asyncio.to_thread(self._repository.delete)
            self._stored = None
        self._open.clear()

    def _hand_out(self) -> str:
        now = self._clock()
        self._open = {key: end for key, end in self._open.items() if end > now}
        key = secrets.token_urlsafe(32)
        self._open[_digest(key)] = now + UNLOCK_SECONDS
        return key

    def _load(self) -> str | None:
        try:
            return self._repository.load()
        except (OSError, ValueError) as exc:
            logger.error("Cannot read the PIN file: %s", type(exc).__name__)
            return _UNREADABLE


def _easy(pin: str) -> bool:
    """1111, 1234, 4321 and the like are what a child tries first."""
    steps = {int(b) - int(a) for a, b in pairwise(pin)}
    return len(steps) == 1 and steps <= {-1, 0, 1}


def _digest(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8", "replace")).hexdigest()
