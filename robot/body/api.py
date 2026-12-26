"""What the phone may ask of the robot, and the gate in front of it."""

from __future__ import annotations

import logging
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

import anyio
from fastapi import APIRouter, HTTPException, Request, Response, WebSocket
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, TypeAdapter, ValidationError
from starlette.datastructures import Headers
from starlette.requests import cookie_parser
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send
from starlette.websockets import WebSocketDisconnect

from body.phones import Phones, WrongCodeError

if TYPE_CHECKING:
    from body.robot import Robot

logger = logging.getLogger(__name__)

PHONE_COOKIE = "dora_phone"
COOKIE_SECONDS = 365 * 24 * 3600
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
# The control page itself holds nothing private.
OPEN_PATHS = frozenset({"/", "/api/pair"})
OPEN_PREFIX = "/mobile/"


class PhoneGate:
    """Everything but the page and the pairing needs a paired phone.

    Plain ASGI, because ``BaseHTTPMiddleware`` never sees WebSockets.
    """

    def __init__(self, app: ASGIApp, phones: Phones) -> None:
        self._app = app
        self._phones = phones

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in {"http", "websocket"}:
            await self._app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        paired = self._phones.knows(phone_key(headers))
        if scope["type"] == "websocket":
            if not paired or not _same_origin(headers):
                # Closing before accept refuses the handshake.
                await receive()
                await send({"type": "websocket.close", "code": 4401})
                return
        else:
            path = scope["path"]
            if not paired and path not in OPEN_PATHS and not _is_page_file(path):
                await _refuse(401, "Điện thoại này chưa ghép với robot.")(
                    scope, receive, send
                )
                return
            if scope["method"] not in SAFE_METHODS and not _same_origin(headers):
                await _refuse(403, "Yêu cầu đến từ một trang khác.")(
                    scope, receive, send
                )
                return
        await self._app(scope, receive, send)


def phone_key(headers: Headers) -> str | None:
    return cookie_parser(headers.get("cookie", "")).get(PHONE_COOKIE)


def _is_page_file(path: str) -> bool:
    return path.startswith(OPEN_PREFIX) and ".." not in path and "\\" not in path


def _refuse(status: int, detail: str) -> JSONResponse:
    return JSONResponse({"detail": detail}, status, {"Cache-Control": "no-store"})


def _same_origin(headers: Headers) -> bool:
    """Browsers always send Origin here; other clients cannot ride a cookie."""
    origins = headers.getlist("origin")
    if not origins:
        return True
    return len(origins) == 1 and origins[0].partition("://")[2] == headers.get("host")


class PairRequest(BaseModel):
    code: str = Field(pattern=r"^\d{6}$")


class Express(BaseModel):
    do: Literal["express"]
    id: str = Field(max_length=40)


class Listen(BaseModel):
    do: Literal["listen"]
    on: bool


class Say(BaseModel):
    do: Literal["say"]
    text: str = Field(min_length=1, max_length=2000)


class Volume(BaseModel):
    do: Literal["volume"]
    value: float = Field(ge=0, le=1)


class Simple(BaseModel):
    do: Literal[
        "hush",
        "take_voice_sample",
        "forget_voice",
        "new_conversation",
        "invite_phone",
        "stop_inviting",
        "forget_phones",
    ]


Order = Annotated[Express | Listen | Say | Volume | Simple, Field(discriminator="do")]
ORDERS: TypeAdapter[Order] = TypeAdapter(Order)


router = APIRouter()


@router.post("/api/pair", status_code=204)
async def pair(payload: PairRequest, request: Request, response: Response) -> None:
    robot: Robot = request.app.state.robot
    try:
        key = robot.pair_phone(payload.code)
    except WrongCodeError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    response.set_cookie(
        PHONE_COOKIE,
        key,
        max_age=COOKIE_SECONDS,
        httponly=True,
        samesite="strict",
        secure=request.url.scheme == "https",
    )
    response.headers["Cache-Control"] = "no-store"


@router.get("/api/expressions")
async def expressions(request: Request) -> list[dict[str, str]]:
    robot: Robot = request.app.state.robot
    return [
        {"id": name, "label": item.label}
        for name, item in robot.library.expressions.items()
    ]


@router.websocket("/ws/control")
async def control(websocket: WebSocket) -> None:
    """The robot's state goes out after every change; orders come in."""
    robot: Robot = websocket.app.state.robot
    await websocket.accept()
    key = phone_key(websocket.headers)

    async def show() -> None:
        async for state in robot.state.changes():
            if not robot.phones.knows(key):
                return
            await websocket.send_json({"type": "state", **state})

    async def obey() -> None:
        while True:
            text = await websocket.receive_text()
            # Another phone may have thrown this one out meanwhile.
            if not robot.phones.knows(key):
                return
            try:
                order = ORDERS.validate_json(text)
            except ValidationError:
                await websocket.send_json({"type": "refused"})
                continue
            try:
                await robot.obey(order)
            except Exception as exc:  # noqa: BLE001 - one order must not end the rest
                logger.error("Order %s failed: %s", order.do, type(exc).__name__)
                await websocket.send_json({"type": "refused"})

    async def until_gone(side) -> None:
        try:
            await side()
        except (WebSocketDisconnect, RuntimeError):
            pass  # The phone went away.
        group.cancel_scope.cancel()

    async with anyio.create_task_group() as group:
        group.start_soon(until_gone, show)
        group.start_soon(until_gone, obey)
    if not robot.phones.knows(key):
        with suppress(RuntimeError):
            await websocket.close(4401)


class FreshFiles(StaticFiles):
    """Phones must ask again, or an update pairs a new page with old scripts."""

    def file_response(self, *args, **kwargs) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


def page_route(folder: Path) -> APIRouter:
    page = APIRouter()

    @page.get("/")
    def home() -> FileResponse:
        return FileResponse(
            folder / "index.html",
            headers={"Cache-Control": "no-cache", "X-Frame-Options": "DENY"},
        )

    return page
