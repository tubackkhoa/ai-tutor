"""The profile behind a request, and the services that belong to it."""

from __future__ import annotations

from fastapi import HTTPException
from starlette.requests import HTTPConnection

from tutor.application.access import DEFAULT_PROFILE
from tutor.application.profiles import ProfileServices


def current_profile(connection: HTTPConnection) -> str | None:
    """None when a login is required and this request has no valid session."""
    if not connection.app.state.settings.auth_required:
        return DEFAULT_PROFILE
    return connection.scope.get("state", {}).get("profile_id")


def services(connection: HTTPConnection) -> ProfileServices:
    """Use this instead of ``app.state`` for anything that belongs to a person."""
    profile_id = current_profile(connection)
    if profile_id is None:
        raise HTTPException(status_code=401, detail="Bạn cần đăng nhập.")
    return connection.app.state.profiles.get(profile_id)
