from __future__ import annotations

import logging
import math

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse, Response
from pydantic import ValidationError

from tutor.api.access import SESSION_COOKIE, session_token
from tutor.api.session import current_profile
from tutor.application.access import (
    DEFAULT_PROFILE,
    AccessControl,
    TooManyAttemptsError,
    WrongLoginError,
)
from tutor.contracts.auth import LoginRequest, SessionResponse

router = APIRouter()
logger = logging.getLogger(__name__)

# Anyone can post here, so the body stays small.
MAX_LOGIN_BYTES = 4_096
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


@router.get("/login")
def login_page(request: Request) -> Response:
    settings = request.app.state.settings
    if not settings.auth_required:
        return RedirectResponse("/", status_code=303)
    # A signed-in visitor also gets the page: its script checks the session. After
    # a link from another site the Strict cookie is missing on the first request.
    return FileResponse(
        settings.static_dir / "login" / "index.html",
        headers={"Cache-Control": "no-store", "X-Frame-Options": "DENY"},
    )


@router.post("/api/auth/login", status_code=204)
async def login(request: Request) -> Response:
    access = _access(request)
    if access is None:
        raise HTTPException(status_code=404, detail="Máy chủ này không cần đăng nhập.")
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > MAX_LOGIN_BYTES:
            raise HTTPException(status_code=413, detail="Thông tin đăng nhập quá dài.")
    try:
        payload = LoginRequest.model_validate_json(bytes(body))
    except ValidationError:
        # FastAPI's own error would repeat the password in the response.
        raise HTTPException(
            status_code=422, detail="Hãy nhập mã hồ sơ và mật khẩu."
        ) from None

    try:
        token = await access.login(
            payload.profile.strip().lower(),
            payload.password,
            client=request.client.host if request.client else "",
        )
    except TooManyAttemptsError as exc:
        logger.warning("Login refused: too many failed attempts")
        raise HTTPException(
            status_code=429,
            detail="Bạn thử sai nhiều lần quá. Hãy đợi vài phút rồi thử lại.",
            headers={"Retry-After": str(math.ceil(exc.retry_after))},
        ) from None
    except WrongLoginError:
        raise HTTPException(
            status_code=401, detail="Mã hồ sơ hoặc mật khẩu chưa đúng."
        ) from None

    response = Response(status_code=204)
    response.set_cookie(
        SESSION_COOKIE, token, max_age=access.session_seconds, **_cookie(request)
    )
    return response


@router.post("/api/auth/logout", status_code=204)
async def logout(request: Request) -> Response:
    access = _access(request)
    if access is not None:
        access.logout(session_token(request.headers))
    response = Response(status_code=204)
    response.delete_cookie(SESSION_COOKIE, **_cookie(request))
    return response


@router.get("/api/auth/me", response_model=SessionResponse)
async def me(request: Request) -> SessionResponse:
    access = _access(request)
    account = access.account_for(session_token(request.headers)) if access else None
    profile = current_profile(request)
    if profile is None:
        raise HTTPException(status_code=401, detail="Bạn cần đăng nhập.")
    return SessionResponse(
        profile=profile,
        display_name=account.name if account else DEFAULT_PROFILE,
        face_login=request.app.state.settings.face_login,
    )


def _access(request: Request) -> AccessControl | None:
    return request.app.state.access


def _cookie(request: Request) -> dict[str, object]:
    local = request.url.scheme == "http" and request.url.hostname in LOCAL_HOSTS
    return {"path": "/", "httponly": True, "samesite": "strict", "secure": not local}
