from __future__ import annotations

import asyncio
import base64
import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request

from tutor.api.grown_up import grown_up_only
from tutor.api.session import services
from tutor.application.owner_identity import OwnerIdentity
from tutor.application.scene import read_levels
from tutor.application.settings_history import Setting
from tutor.contracts.identity import FaceEnrollRequest, IdentityStatusResponse
from tutor.ports.errors import ProviderUnavailableError

router = APIRouter(prefix="/api/identity")
# Reading how many samples there are stays open; changing whom DORA knows does not.
_LOCKED = [Depends(grown_up_only)]

MAX_VOICE_BYTES = 2_000_000


@router.get("", response_model=IdentityStatusResponse)
async def identity_status(request: Request) -> IdentityStatusResponse:
    return _status(request)


@router.post("/voice", response_model=IdentityStatusResponse, dependencies=_LOCKED)
async def enroll_voice(request: Request) -> IdentityStatusResponse:
    """Body: one WAV utterance of the owner. Only its embedding is kept."""
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > MAX_VOICE_BYTES:
            raise HTTPException(status_code=413, detail="Đoạn ghi âm quá dài.")
    identity = _identity(request)
    audio = request.app.state.providers.audio

    def enroll() -> None:
        with tempfile.TemporaryDirectory() as folder:
            wav_path = audio.prepare(bytes(body), ".wav", Path(folder))
            levels = read_levels(wav_path)
            before = len(identity.profile.voices)
            after = identity.enroll_voice(
                wav_path, levels.voiced_seconds if levels else 0.0
            )
        services(request).settings_history.record(Setting.VOICE_SAMPLES, before, after)

    await _run(enroll)
    return _status(request)


@router.post("/face", response_model=IdentityStatusResponse, dependencies=_LOCKED)
async def enroll_face(
    payload: FaceEnrollRequest, request: Request
) -> IdentityStatusResponse:
    """One picture with only the owner in it. Only its embedding is kept."""
    image = base64.b64decode(payload.image.data)
    identity = _identity(request)

    def enroll() -> None:
        before = len(identity.profile.faces)
        after = identity.enroll_face(image)
        services(request).settings_history.record(Setting.FACE_SAMPLES, before, after)

    await _run(enroll)
    return _status(request)


@router.delete("", status_code=204, dependencies=_LOCKED)
async def forget_owner(request: Request) -> None:
    identity = _identity(request)

    def forget() -> None:
        had_samples = identity.voice_enrolled or identity.face_enrolled
        identity.forget()
        if had_samples:
            services(request).settings_history.record(Setting.OWNER_FORGOTTEN)

    await asyncio.to_thread(forget)


async def _run(action) -> None:
    try:
        await asyncio.to_thread(action)
    except ProviderUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (ValueError, OSError, EOFError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _identity(request: Request) -> OwnerIdentity:
    identity = services(request).owner_identity
    if identity is None:
        raise HTTPException(status_code=409, detail="Nhận diện chủ nhân đang tắt.")
    return identity


def _status(request: Request) -> IdentityStatusResponse:
    identity = _identity(request)
    profile = identity.profile
    return IdentityStatusResponse(
        voice_samples=len(profile.voices),
        face_samples=len(profile.faces),
        voice_outdated=identity.voice_outdated,
    )
