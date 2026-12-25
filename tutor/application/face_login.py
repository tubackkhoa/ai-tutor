"""Login by voice and face on a device its owner trusted with the password.

A convenience, weaker than a password: a good enough fake can pass. That is why it
only opens the one profile the device is bound to, and only for a while. Pictures
and sound stay in memory, or in a temporary folder that is gone with the answer.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import secrets
import tempfile
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from tutor.application.access import (
    AccessControl,
    TooManyAttemptsError,
    WrongLoginError,
)
from tutor.application.login_capture import FRAME_COUNT, check_clip, check_frame
from tutor.application.owner_identity import OwnerIdentity, Speaker
from tutor.application.scene import read_levels
from tutor.domain.login_challenge import (
    HeadAction,
    random_phrase,
    said_phrase,
    turned_head,
)
from tutor.ports.accounts import Account, TrustedDevice, TrustedDeviceRepository
from tutor.ports.errors import ProviderUnavailableError
from tutor.ports.stt import SpeechToText

logger = logging.getLogger(__name__)

DEVICE_DAYS = 30
MAX_DEVICES_PER_PROFILE = 5
CHALLENGE_SECONDS = 45
PHRASES_NOT_REPEATED = 20
MIN_OWNER_FRAMES = 4
MAX_FAILURES = 3
REST_SECONDS = 600.0
# Asking again and again until a phrase fits a recording must not work either.
MAX_CHALLENGES = 10
BUSY_RETRY_SECONDS = 5.0


class ChallengeGoneError(Exception):
    """Unknown, used or expired; callers must not tell which."""


class LoginUnavailableError(Exception):
    """This server cannot check voices or faces now (a model is missing)."""


@dataclass(frozen=True, slots=True)
class Challenge:
    id: str
    phrase: str
    action: HeadAction
    expires_at: float


@dataclass(slots=True)
class _DeviceState:
    challenge: Challenge | None = None
    issued: deque[float] = field(default_factory=lambda: deque(maxlen=MAX_CHALLENGES))
    failures: int = 0
    resting_until: float = 0.0


class FaceLogin:
    def __init__(
        self,
        access: AccessControl,
        devices: TrustedDeviceRepository,
        identity_of: Callable[[str], OwnerIdentity | None],
        stt: SpeechToText,
        *,
        clock: Callable[[], float] = time.time,
        timer: Callable[[], float] = time.monotonic,
    ) -> None:
        self._access = access
        self._devices = devices
        self._identity_of = identity_of
        self._stt = stt
        self._clock = clock
        self._timer = timer
        self._states: dict[str, _DeviceState] = {}
        self._recent: deque[str] = deque(maxlen=PHRASES_NOT_REPEATED)
        self._random = secrets.SystemRandom()
        # One check at a time for the whole server; others are told to retry.
        self._checking = asyncio.Semaphore(1)

    # Trusted devices -----------------------------------------------------------

    def trust(self, profile_id: str, old_token: str | None) -> str | None:
        """After a password login: a new device token bound to this profile."""
        account = self._access.account(profile_id)
        if account is None:
            return None
        token = secrets.token_urlsafe(32)
        device = TrustedDevice(
            token_hash=_hash(token),
            profile_id=account.id,
            stamp=self._access.stamp(account),
            expires_at=self._clock() + DEVICE_DAYS * 86_400,
        )
        others = self._without(old_token)
        mine = [item for item in others if item.profile_id == account.id]
        dropped = set(mine[: max(0, len(mine) - MAX_DEVICES_PER_PROFILE + 1)])
        self._store([*(item for item in others if item not in dropped), device])
        return token

    def forget(self, token: str | None) -> None:
        if token:
            self._store(self._without(token))

    def trusts(self, token: str | None) -> bool:
        return self._trusted(token) is not None

    def _without(self, token: str | None) -> list[TrustedDevice]:
        """Live devices, except the one with this token."""
        gone, now = _hash(token or ""), self._clock()
        return [
            device
            for device in self._devices.load()
            if device.token_hash != gone and device.expires_at > now
        ]

    def _store(self, devices: list[TrustedDevice]) -> None:
        self._devices.save(devices)
        kept = {device.token_hash for device in devices}
        self._states = {key: s for key, s in self._states.items() if key in kept}

    def _trusted(self, token: str | None) -> tuple[Account, _DeviceState] | None:
        if not token:
            return None
        key = _hash(token)
        for device in self._devices.load():
            if device.token_hash == key and self._clock() < device.expires_at:
                account = self._access.account(device.profile_id)
                # A new password ends the trust given with the old one.
                if account and self._access.stamp(account) == device.stamp:
                    return account, self._states.setdefault(key, _DeviceState())
        return None

    # Challenge and answer ------------------------------------------------------

    def challenge(self, token: str | None) -> Challenge:
        _, state = self._ready(token)
        now = self._timer()
        if len(state.issued) == MAX_CHALLENGES and now - state.issued[0] < REST_SECONDS:
            raise TooManyAttemptsError(state.issued[0] + REST_SECONDS - now)
        state.issued.append(now)
        phrase = random_phrase(self._random)
        while phrase in self._recent:
            phrase = random_phrase(self._random)
        self._recent.append(phrase)
        # Replaces an earlier one: a device never has two valid phrases.
        state.challenge = Challenge(
            id=secrets.token_urlsafe(16),
            phrase=phrase,
            action=self._random.choice(list(HeadAction)),
            expires_at=now + CHALLENGE_SECONDS,
        )
        return state.challenge

    async def verify(
        self,
        token: str | None,
        *,
        challenge_id: str,
        audio: bytes,
        frames: Sequence[bytes],
        client: str,
    ) -> str:
        """A session token, or an error that does not say what did not match."""
        account, state = self._ready(token)
        if len(frames) != FRAME_COUNT:
            raise ValueError(f"Exactly {FRAME_COUNT} pictures are needed.")
        check_clip(audio)
        for frame in frames:
            check_frame(frame)
        if self._checking.locked():
            raise TooManyAttemptsError(BUSY_RETRY_SECONDS)
        async with self._checking:
            challenge = state.challenge
            if (
                challenge is None
                or challenge.id != challenge_id
                or self._timer() >= challenge.expires_at
            ):
                raise ChallengeGoneError
            # Counted before the work starts, like a password attempt.
            self._access.admit_face(account.id, client=client)
            state.challenge = None
            state.failures += 1
            try:
                refused = await self._refusals(account.id, challenge, audio, frames)
            except ProviderUnavailableError as exc:
                state.failures -= 1
                self._access.withdraw(account.id, client=client)
                logger.error("Voice and face login cannot run: %s", exc)
                raise LoginUnavailableError from exc
            # The device or password may have been withdrawn meanwhile.
            if refused or not self.trusts(token):
                logger.info("Voice and face login refused: %s", ", ".join(refused))
                if state.failures >= MAX_FAILURES:
                    state.failures = 0
                    state.resting_until = self._timer() + REST_SECONDS
                raise WrongLoginError
            state.failures = 0
            self._access.withdraw(account.id, client=client)
            return self._access.open_session(account)

    def _ready(self, token: str | None) -> tuple[Account, _DeviceState]:
        found = self._trusted(token)
        if found is None:
            raise WrongLoginError
        wait = found[1].resting_until - self._timer()
        if wait > 0:
            raise TooManyAttemptsError(wait)
        return found

    async def _refusals(
        self,
        profile_id: str,
        challenge: Challenge,
        audio: bytes,
        frames: Sequence[bytes],
    ) -> list[str]:
        """Names of the failed checks, for the log. All run, whatever fails first."""
        identity = self._identity_of(profile_id)
        if identity is None:
            return ["not enrolled"]
        with tempfile.TemporaryDirectory(prefix="dora-login-") as folder:
            wav_path = Path(folder) / "login.wav"
            wav_path.write_bytes(audio)
            try:
                heard = await self._stt.transcribe(wav_path)
            except ProviderUnavailableError:
                raise
            except Exception as exc:  # noqa: BLE001 - a bad upload is no 500
                logger.warning("Login speech failed: %s", type(exc).__name__)
                heard = ""
            own_voice = await asyncio.to_thread(_is_owner, identity, wav_path)
        own_face, turned = await asyncio.to_thread(
            _faces, identity, frames, challenge.action
        )
        checks = {
            "phrase": said_phrase(challenge.phrase, heard),
            "voice": own_voice,
            "face": own_face,
            "movement": turned,
        }
        return [name for name, passed in checks.items() if not passed]


def _is_owner(identity: OwnerIdentity, wav_path: Path) -> bool:
    try:
        levels = read_levels(wav_path)
        match = levels and identity.who_spoke(
            wav_path,
            voiced_seconds=levels.voiced_seconds,
            noise_ratio=levels.noise_ratio,
        )
    except ProviderUnavailableError:
        raise
    except Exception as exc:  # noqa: BLE001 - counts as a failed check
        logger.warning("Login voice check failed: %s", type(exc).__name__)
        return False
    return bool(match) and match.speaker is Speaker.OWNER


def _faces(
    identity: OwnerIdentity, frames: Sequence[bytes], action: HeadAction
) -> tuple[bool, bool]:
    try:
        seen = [identity.face_at_login(frame) for frame in frames]
    except ProviderUnavailableError:
        raise
    except Exception as exc:  # noqa: BLE001 - counts as a failed check
        logger.warning("Login face check failed: %s", type(exc).__name__)
        return False, False
    # Only the owner's own frames show movement: a photo of the owner next to
    # someone else turning their head is not the owner turning.
    turns = [face.turn for face in seen if face.owner]
    alone = all(face.count == 1 for face in seen)
    return alone and len(turns) >= MIN_OWNER_FRAMES, turned_head(turns, action)


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8", "replace")).hexdigest()
