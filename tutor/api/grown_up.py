"""The grown-ups' PIN, and the check in front of what it protects."""

from __future__ import annotations

import asyncio
import logging
import math

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from pydantic import ValidationError

from tutor.api.access import GROWN_UP_COOKIE, NO_STORE, cookie_value
from tutor.api.auth import client_address, cookie_options
from tutor.api.session import current_profile, services
from tutor.application.access import TooManyAttemptsError, WrongLoginError
from tutor.application.grown_up import (
    UNLOCK_SECONDS,
    GrownUpLock,
    WeakPinError,
    WrongPinError,
)
from tutor.application.settings_history import Setting
from tutor.contracts.grown_up import GrownUpStatus, PinRequest

router = APIRouter(prefix="/api/grown-up")
logger = logging.getLogger(__name__)

MAX_BODY_BYTES = 4_096
LOCKED = 423


def is_unlocked(request: Request) -> bool:
    return _lock(request).allows(_key(request))


async def grown_up_only(request: Request) -> None:
    """Route dependency: refuses while this browser has not given the PIN."""
    if not is_unlocked(request):
        raise HTTPException(LOCKED, "Phần này cần mã PIN của người lớn.")


@router.get("", response_model=GrownUpStatus)
async def status(request: Request, response: Response) -> GrownUpStatus:
    response.headers.update(NO_STORE)
    lock = _lock(request)
    return GrownUpStatus(
        pin_set=lock.pin_set,
        unlocked=lock.allows(_key(request)),
        seconds_left=lock.seconds_open(_key(request)) if lock.pin_set else 0,
        has_password=request.app.state.access is not None,
    )


@router.post("/unlock", status_code=204)
async def unlock(request: Request) -> Response:
    payload = await _read(request)
    try:
        key = await _lock(request).unlock(payload.pin)
    except TooManyAttemptsError as exc:
        raise _too_many(exc) from None
    except WrongPinError:
        raise HTTPException(403, "Mã PIN chưa đúng.") from None
    return _with_key(request, key)


@router.post("/lock", status_code=204)
async def lock_again(request: Request) -> Response:
    _lock(request).lock(_key(request))
    response = Response(status_code=204)
    response.delete_cookie(GROWN_UP_COOKIE, **cookie_options(request))
    return response


@router.put("/pin", status_code=204)
async def set_pin(request: Request) -> Response:
    """With the account's password, or with the PIN just given."""
    payload = await _read(request)
    await _check_may_set(request, payload.password)
    lock = _lock(request)
    if not lock.pin_set:
        change = Setting.PIN_SET
    elif is_unlocked(request):
        change = Setting.PIN_CHANGED
    else:
        change = Setting.PIN_RESET
    try:
        key = await lock.set_pin(payload.pin)
    except WeakPinError as exc:
        raise HTTPException(422, str(exc)) from None
    except OSError as exc:
        logger.error("Cannot store the PIN: %s", type(exc).__name__)
        raise HTTPException(500, "Không lưu được mã PIN.") from None
    await _record(request, change)
    return _with_key(request, key)


@router.delete("/pin", status_code=204)
async def remove_pin(request: Request) -> Response:
    await grown_up_only(request)
    had_pin = _lock(request).pin_set
    try:
        await _lock(request).remove_pin()
    except OSError as exc:
        logger.error("Cannot remove the PIN: %s", type(exc).__name__)
        raise HTTPException(500, "Không bỏ được mã PIN.") from None
    if had_pin:
        await _record(request, Setting.PIN_REMOVED)
    response = Response(status_code=204)
    response.delete_cookie(GROWN_UP_COOKIE, **cookie_options(request))
    return response


async def _record(request: Request, change: Setting) -> None:
    await asyncio.to_thread(services(request).settings_history.record, change)


async def _check_may_set(request: Request, password: str | None) -> None:
    lock, access = _lock(request), request.app.state.access
    if lock.pin_set and is_unlocked(request):
        return
    if access is None:
        # No accounts, so no password: the first PIN is free, and a forgotten one
        # is removed on the machine itself.
        if lock.pin_set:
            raise HTTPException(LOCKED, "Hãy nhập mã PIN hiện tại trước.")
        return
    if not password:
        # Otherwise a child could set the first one and lock the grown-ups out.
        raise HTTPException(403, "Hãy nhập mật khẩu của tài khoản để đặt mã PIN.")
    try:
        await access.check_password(
            current_profile(request) or "", password, client=client_address(request)
        )
    except TooManyAttemptsError as exc:
        raise _too_many(exc) from None
    except WrongLoginError:
        raise HTTPException(403, "Mật khẩu chưa đúng.") from None


async def _read(request: Request) -> PinRequest:
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > MAX_BODY_BYTES:
            raise HTTPException(413, "Yêu cầu quá dài.")
    try:
        return PinRequest.model_validate_json(bytes(body))
    except ValidationError:
        # FastAPI's own error would repeat the PIN or the password.
        raise HTTPException(422, "Hãy nhập mã PIN gồm 4 chữ số.") from None


def _too_many(exc: TooManyAttemptsError) -> HTTPException:
    minutes = max(1, math.ceil(exc.retry_after / 60))
    return HTTPException(
        429,
        f"Bạn thử sai nhiều lần quá. Hãy đợi {minutes} phút rồi thử lại.",
        headers={"Retry-After": str(math.ceil(exc.retry_after))},
    )


def _with_key(request: Request, key: str) -> Response:
    response = Response(status_code=204)
    response.set_cookie(
        GROWN_UP_COOKIE, key, max_age=UNLOCK_SECONDS, **cookie_options(request)
    )
    return response


def _lock(request: Request) -> GrownUpLock:
    return services(request).grown_up


def _key(request: Request) -> str | None:
    return cookie_value(request.headers, GROWN_UP_COOKIE)
