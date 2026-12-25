"""Login by voice and face. Included only when it is on, so off means 404."""

from __future__ import annotations

import logging
import math
from collections.abc import AsyncIterator
from typing import NoReturn

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from tutor.api.access import DEVICE_COOKIE, cookie_value
from tutor.api.auth import client_address, set_session
from tutor.application.access import TooManyAttemptsError, WrongLoginError
from tutor.application.face_login import (
    CHALLENGE_SECONDS,
    ChallengeGoneError,
    FaceLogin,
    LoginUnavailableError,
)
from tutor.application.login_capture import FRAME_COUNT
from tutor.contracts.auth import ChallengeResponse

router = APIRouter(prefix="/api/auth")
logger = logging.getLogger(__name__)

# About 7 s of sound and six 640-pixel pictures take half of this. Below 1 MiB the
# form parser keeps every part in memory instead of a file.
MAX_VERIFY_BYTES = 1_000_000
NO_STORE = {"Cache-Control": "no-store"}


@router.post("/challenge", response_model=ChallengeResponse)
async def challenge(request: Request, response: Response) -> ChallengeResponse:
    try:
        made = _face_login(request).challenge(_device(request))
    except (WrongLoginError, TooManyAttemptsError) as exc:
        _refuse(exc)
    response.headers.update(NO_STORE)
    return ChallengeResponse(
        challenge_id=made.id,
        phrase=made.phrase,
        action=made.action.value,
        expires_in=CHALLENGE_SECONDS,
    )


@router.post("/verify", status_code=204)
async def verify(request: Request) -> Response:
    face_login = _face_login(request)
    # Before the body: only a trusted device may make the server read one.
    if not face_login.trusts(_device(request)):
        _refuse(WrongLoginError())
    challenge_id, audio, frames = await _read_form(request)
    try:
        token = await face_login.verify(
            _device(request),
            challenge_id=challenge_id,
            audio=audio,
            frames=frames,
            client=client_address(request),
        )
    except (
        WrongLoginError,
        TooManyAttemptsError,
        ChallengeGoneError,
        LoginUnavailableError,
    ) as exc:
        _refuse(exc)
    except ValueError:
        raise _malformed() from None
    response = Response(status_code=204, headers=NO_STORE)
    set_session(request, response, token)
    return response


def _face_login(request: Request) -> FaceLogin:
    return request.app.state.face_login


def _device(request: Request) -> str | None:
    return cookie_value(request.headers, DEVICE_COOKIE)


async def _read_form(request: Request) -> tuple[str, bytes, list[bytes]]:
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > MAX_VERIFY_BYTES:
            raise HTTPException(413, "Dữ liệu gửi lên quá lớn.", NO_STORE)

    async def stream() -> AsyncIterator[bytes]:
        yield bytes(body)

    if not request.headers.get("content-type", "").startswith("multipart/form-data"):
        raise _malformed()
    try:
        form = await MultiPartParser(
            request.headers,
            stream(),
            max_files=FRAME_COUNT + 1,
            max_fields=1,
            max_part_size=256,
        ).parse()
    except (MultiPartException, KeyError, ValueError):
        raise _malformed() from None
    try:
        challenge_id = form.get("challenge_id")
        audio, frames = form.get("audio"), form.getlist("frames")
        if (
            not isinstance(challenge_id, str)
            or not isinstance(audio, UploadFile)
            or not all(isinstance(frame, UploadFile) for frame in frames)
        ):
            raise _malformed()
        return challenge_id, await audio.read(), [await f.read() for f in frames]
    finally:
        await form.close()


def _malformed() -> HTTPException:
    return HTTPException(422, "Hình hoặc tiếng gửi lên chưa đúng dạng.", NO_STORE)


def _refuse(exc: Exception) -> NoReturn:
    headers = dict(NO_STORE)
    if isinstance(exc, TooManyAttemptsError):
        headers["Retry-After"] = str(math.ceil(exc.retry_after))
        status, detail = 429, "Bạn đợi một lúc nhé, hoặc vào bằng mật khẩu."
    elif isinstance(exc, ChallengeGoneError):
        status, detail = 410, "Câu đọc đã hết hạn. Bạn thử lại với câu mới nhé."
    elif isinstance(exc, LoginUnavailableError):
        status, detail = 503, "Cách này đang tạm nghỉ. Bạn vào bằng mật khẩu nhé."
    else:
        status, detail = 401, "DORA chưa nhận ra bạn. Bạn thử lại hoặc dùng mật khẩu."
    raise HTTPException(status, detail, headers) from None
