from __future__ import annotations

from starlette.requests import HTTPConnection

from tutor.application.companion import Companion


def companion(connection: HTTPConnection) -> Companion:
    return connection.app.state.companion
