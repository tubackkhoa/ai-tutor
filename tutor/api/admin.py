"""The test page and its data. Without TEST_CONTROLS nothing here exists."""

from __future__ import annotations

from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse, Response

from tutor.api.access import NO_STORE
from tutor.api.grown_up import grown_up_only, is_unlocked
from tutor.api.session import current_profile, services
from tutor.contracts.admin import AdminStatusResponse, TurnLogResponse
from tutor.contracts.ws_turn import TurnInfoEvent


def _test_controls(request: Request) -> None:
    if not request.app.state.settings.test_controls:
        raise HTTPException(status_code=404)


router = APIRouter(dependencies=[Depends(_test_controls)])
_LOCKED = [Depends(grown_up_only)]


@router.get("/admin")
async def admin_page(request: Request) -> Response:
    if not is_unlocked(request):
        # The conversation page asks for the PIN.
        return RedirectResponse("/", status_code=303, headers=NO_STORE)
    settings = request.app.state.settings
    return FileResponse(
        settings.static_dir / "admin.html",
        headers={"Cache-Control": "no-cache", "X-Frame-Options": "DENY"},
    )


@router.get("/api/admin/turns", response_model=TurnLogResponse, dependencies=_LOCKED)
async def turns(request: Request) -> TurnLogResponse:
    """The caller's own turns, newest first. No words are kept."""
    log = services(request).turn_service.turn_log
    return TurnLogResponse(
        items=[TurnInfoEvent(**asdict(info)) for info in reversed(log)]
    )


@router.delete("/api/admin/turns", status_code=204, dependencies=_LOCKED)
async def clear_turns(request: Request) -> None:
    services(request).turn_service.turn_log.clear()


@router.get(
    "/api/admin/status", response_model=AdminStatusResponse, dependencies=_LOCKED
)
async def status(request: Request) -> AdminStatusResponse:
    settings = request.app.state.settings
    return AdminStatusResponse(
        profile=current_profile(request) or "",
        owner_only=settings.owner_only,
        share_open_memories=settings.share_open_memories,
    )
