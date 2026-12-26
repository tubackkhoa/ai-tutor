from __future__ import annotations

import logging
import math

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from pydantic import ValidationError

from tutor.api.access import (
    DEVICE_COOKIE,
    GROWN_UP_COOKIE,
    SESSION_COOKIE,
    cookie_value,
    session_token,
)
from tutor.api.session import current_profile, services
from tutor.application.access import (
    DEFAULT_PROFILE,
    AccessControl,
    TooManyAttemptsError,
    WrongLoginError,
)
from tutor.application.face_login import DEVICE_DAYS, FaceLogin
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
    folder = settings.static_dir / "login"
    page = (folder / "index.html").read_text(encoding="utf-8")
    face_login = _face_login(request)
    if face_login is not None:
        trusted = face_login.trusts(cookie_value(request.headers, DEVICE_COOKIE))
        panel = (folder / "face" / "panel.html").read_text(encoding="utf-8")
        panel = panel.replace("{{trusted}}", str(trusted).lower())
        page = page.replace("</form>", f"</form>\n{panel}")
    return HTMLResponse(
        page,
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
            client=client_address(request),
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
    set_session(request, response, token)
    face_login = _face_login(request)
    if face_login is not None:
        _remember_device(request, response, face_login, payload)
    return response


def _remember_device(
    request: Request, response: Response, face_login: FaceLogin, payload: LoginRequest
) -> None:
    """The box on the login page decides anew each time: unticked forgets."""
    known = cookie_value(request.headers, DEVICE_COOKIE)
    try:
        if payload.trust_device:
            token = face_login.trust(payload.profile.strip().lower(), known)
        else:
            token = face_login.forget(known)
    except OSError as exc:
        # The password was right, so this must not stop the login.
        logger.error("Cannot store the trusted devices: %s", type(exc).__name__)
        return
    if token:
        response.set_cookie(
            DEVICE_COOKIE,
            token,
            max_age=DEVICE_DAYS * 86_400,
            **cookie_options(request),
        )
    elif known:
        response.delete_cookie(DEVICE_COOKIE, **cookie_options(request))


@router.post("/api/auth/logout", status_code=204)
async def logout(request: Request) -> Response:
    access = _access(request)
    if access is not None:
        access.logout(session_token(request.headers))
    if current_profile(request) is not None:
        services(request).grown_up.lock(cookie_value(request.headers, GROWN_UP_COOKIE))
    response = Response(status_code=204)
    for name in (SESSION_COOKIE, GROWN_UP_COOKIE):
        response.delete_cookie(name, **cookie_options(request))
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
        face_login=_face_login(request) is not None,
        test_controls=request.app.state.settings.test_controls,
    )


def _access(request: Request) -> AccessControl | None:
    return request.app.state.access


def _face_login(request: Request) -> FaceLogin | None:
    return request.app.state.face_login


def client_address(request: Request) -> str:
    return request.client.host if request.client else ""


def set_session(request: Request, response: Response, token: str) -> None:
    seconds = request.app.state.access.session_seconds
    response.set_cookie(
        SESSION_COOKIE, token, max_age=seconds, **cookie_options(request)
    )


def cookie_options(request: Request) -> dict[str, object]:
    local = request.url.scheme == "http" and request.url.hostname in LOCAL_HOSTS
    return {"path": "/", "httponly": True, "samesite": "strict", "secure": not local}
