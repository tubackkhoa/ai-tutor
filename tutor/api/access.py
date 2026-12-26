"""The gate in front of every route, static file and WebSocket."""

from __future__ import annotations

import posixpath

from starlette.datastructures import Headers
from starlette.responses import JSONResponse, RedirectResponse, Response
from starlette.types import ASGIApp, Receive, Scope, Send

from tutor.application.access import AccessControl

SESSION_COOKIE = "dora_session"
DEVICE_COOKIE = "dora_device"
GROWN_UP_COOKIE = "dora_grown_up"
# Reachable without a session. Everything else is closed, including routes added
# later, FastAPI's /docs and unknown paths.
OPEN_PATHS = frozenset(
    {
        "/login",
        "/api/auth/login",
        "/api/auth/challenge",
        "/api/auth/verify",
        "/api/health",
    }
)
# Only the login page's own style, script and pictures.
OPEN_PREFIXES = ("/static/login/",)
# Opened by people, so they lead to the login page instead of an error.
PAGES = frozenset({"/", "/admin"})
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
NO_STORE = {"Cache-Control": "no-store"}


class AccessMiddleware:
    """Plain ASGI: ``BaseHTTPMiddleware`` never sees WebSockets."""

    def __init__(self, app: ASGIApp, access: AccessControl) -> None:
        self._app = app
        self._access = access

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in {"http", "websocket"}:
            await self._app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        account = self._access.account_for(session_token(headers))
        scope.setdefault("state", {})["profile_id"] = account.id if account else None

        if scope["type"] == "websocket":
            if account is None or not _same_origin(headers):
                # Closing before accept refuses the handshake (HTTP 403).
                await receive()
                await send({"type": "websocket.close", "code": 4401})
                return
        else:
            refusal = _refusal(scope, headers, signed_in=account is not None)
            if refusal is not None:
                await refusal(scope, receive, send)
                return
        await self._app(scope, receive, send)


def session_token(headers: Headers) -> str | None:
    return cookie_value(headers, SESSION_COOKIE)


def cookie_value(headers: Headers, wanted: str) -> str | None:
    for part in headers.get("cookie", "").split(";"):
        name, _, value = part.strip().partition("=")
        if name == wanted:
            return value
    return None


def _refusal(scope: Scope, headers: Headers, *, signed_in: bool) -> Response | None:
    path = scope["path"]
    if not signed_in and not _is_open(path):
        if path in PAGES and scope["method"] in SAFE_METHODS:
            return RedirectResponse("/login", status_code=303, headers=NO_STORE)
        return JSONResponse({"detail": "Bạn cần đăng nhập."}, 401, NO_STORE)
    if scope["method"] not in SAFE_METHODS and not _same_origin(headers):
        return JSONResponse({"detail": "Yêu cầu đến từ một trang khác."}, 403, NO_STORE)
    return None


def _is_open(path: str) -> bool:
    # "/static/login/../js/main.js" must not count as a login page file.
    if posixpath.normpath(path) != path or "\\" in path:
        return False
    return path in OPEN_PATHS or path.startswith(OPEN_PREFIXES)


def _same_origin(headers: Headers) -> bool:
    """Browsers always send Origin here; other clients cannot ride a cookie.

    A reverse proxy must pass the original Host through.
    """
    origins = headers.getlist("origin")
    if not origins:
        return True
    return len(origins) == 1 and origins[0].partition("://")[2] == headers.get("host")
