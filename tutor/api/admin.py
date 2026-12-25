"""The test page and its data. Without TEST_CONTROLS nothing here exists."""

from __future__ import annotations

from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse

from tutor.api.session import current_profile, services
from tutor.contracts.admin import AdminStatusResponse, TurnLogResponse
from tutor.contracts.ws_turn import TurnInfoEvent


def _test_controls(request: Request) -> None:
    if not request.app.state.settings.test_controls:
        raise HTTPException(status_code=404)


router = APIRouter(dependencies=[Depends(_test_controls)])


@router.get("/admin")
def admin_page(request: Request) -> FileResponse:
    settings = request.app.state.settings
    return FileResponse(
        settings.static_dir / "admin.html",
        headers={"Cache-Control": "no-cache", "X-Frame-Options": "DENY"},
    )


@router.get("/api/admin/turns", response_model=TurnLogResponse)
async def turns(request: Request) -> TurnLogResponse:
    """The caller's own turns, newest first. No words are kept."""
    log = services(request).turn_service.turn_log
    return TurnLogResponse(
        items=[TurnInfoEvent(**asdict(info)) for info in reversed(log)]
    )


@router.delete("/api/admin/turns", status_code=204)
async def clear_turns(request: Request) -> None:
    services(request).turn_service.turn_log.clear()


@router.get("/api/admin/status", response_model=AdminStatusResponse)
async def status(request: Request) -> AdminStatusResponse:
    settings = request.app.state.settings
    return AdminStatusResponse(
        profile=current_profile(request) or "",
        owner_only=settings.owner_only,
        share_open_memories=settings.share_open_memories,
    )
