"""The grown-ups' PIN: what it locks, who can set it, and how it is guessed."""

from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.fakes import FakeProviders
from tests.integration import test_access_and_profiles as access
from tutor.adapters.access.json_accounts import JsonAccountRepository
from tutor.application.grown_up import UNLOCK_SECONDS
from tutor.main import create_app
from tutor.ports.accounts import Account

URL = "/api/grown-up"
PIN = "2580"
LOCKED = 423
# Everything a child at the page must not reach.
PROTECTED = [
    ("GET", "/api/memories"),
    ("POST", "/api/memories"),
    ("PATCH", "/api/memories/x"),
    ("DELETE", "/api/memories/x"),
    ("DELETE", "/api/memories/by-name/x"),
    ("DELETE", "/api/memories"),
    ("POST", "/api/memories/compact"),
    ("POST", "/api/memories/reflect"),
    ("POST", "/api/identity/voice"),
    ("POST", "/api/identity/face"),
    ("DELETE", "/api/identity"),
    ("PUT", "/api/preferences"),
    ("GET", "/api/preferences/history"),
    ("GET", "/api/admin/turns"),
    ("DELETE", "/api/admin/turns"),
    ("GET", "/api/admin/status"),
    ("DELETE", "/api/grown-up/pin"),
]


def _app(tmp_path: Path, **env: str):
    settings = access._settings(tmp_path, TEST_CONTROLS="true", **env)
    accounts = JsonAccountRepository(settings.accounts_file)
    for name in ("an", "binh"):
        accounts.save(Account(name, name, access.PASSWORD_HASH))
    return create_app(settings=settings, providers=FakeProviders())


@pytest.fixture
def app(tmp_path: Path):
    return _app(tmp_path)


def _set(client: TestClient, pin: str = PIN, password: str | None = access.PASSWORD):
    return client.put(f"{URL}/pin", json={"pin": pin, "password": password})


def _unlock(client: TestClient, pin: str = PIN):
    return client.post(f"{URL}/unlock", json={"pin": pin})


def _lock_of(app, profile: str = "an"):
    return app.state.profiles.get(profile).grown_up


def test_nothing_is_locked_until_a_pin_is_set(app) -> None:
    client = access._client(app, "an")
    assert client.get(URL).json() == {
        "pin_set": False,
        "unlocked": True,
        "seconds_left": 0,
        "has_password": True,
    }
    assert client.get("/api/memories").status_code == 200
    assert client.get("/admin").status_code == 200


def test_the_pin_locks_every_protected_route_and_nothing_a_child_needs(app) -> None:
    grown_up, child = access._client(app, "an"), access._client(app, "an")
    assert _set(grown_up).status_code == 204
    for method, path in PROTECTED:
        assert child.request(method, path).status_code == LOCKED, path
    assert child.get("/admin").headers["location"] == "/"
    for path in ("/", "/api/preferences", "/api/identity", "/api/auth/me"):
        assert child.get(path).status_code == 200, path
    with child.websocket_connect(f"{access.SOCKETS}/ws/turn") as socket:
        socket.send_json({"type": "config", "input_mode": "text", "text": "Chào DORA"})
        while "tts_done" not in (socket.receive().get("text") or ""):
            pass


def test_every_route_that_changes_a_profile_is_in_the_list_above(app) -> None:
    """A route added later must be protected, or named here on purpose."""
    open_on_purpose = {
        "/api/auth/login",
        "/api/auth/logout",
        "/api/auth/challenge",
        "/api/auth/verify",
        "/api/vision/observe",
        "/api/vision/look",
        "/api/grown-up/unlock",
        "/api/grown-up/lock",
        "/api/grown-up/pin",
    }
    child = access._client(app, "an")
    assert _set(access._client(app, "an")).status_code == 204
    for path, methods in access._all_routes(app):
        for method in (methods or frozenset()) - {"GET", "HEAD", "OPTIONS"}:
            if path in open_on_purpose:
                continue
            assert child.request(method, path).status_code == LOCKED, (method, path)


def test_the_right_pin_opens_only_this_browser_and_only_this_profile(app) -> None:
    grown_up, child = access._client(app, "an"), access._client(app, "an")
    other = access._client(app, "binh")
    _set(grown_up)
    grown_up.post(f"{URL}/lock")
    assert grown_up.get("/api/memories").status_code == LOCKED
    response = _unlock(grown_up)
    assert response.status_code == 204
    cookie = response.headers["set-cookie"].lower()
    for part in ("httponly", "samesite=strict", "secure", "max-age=900"):
        assert part in cookie
    assert grown_up.get("/api/memories").status_code == 200
    assert child.get("/api/memories").status_code == LOCKED
    # Another profile has its own PIN, and this key does not open it.
    _set(other, "9517")
    stolen = access._client(app, "binh")
    stolen.cookies.set("dora_grown_up", grown_up.cookies["dora_grown_up"])
    assert stolen.get("/api/memories").status_code == LOCKED


def test_it_locks_again_by_itself(app) -> None:
    client, time = access._client(app, "an"), [0.0]
    lock = _lock_of(app)
    lock._clock = lambda: time[0]
    _set(client)
    time[0] = UNLOCK_SECONDS - 5
    assert client.get(URL).json()["seconds_left"] == 5
    assert client.get("/api/memories").status_code == 200
    time[0] = UNLOCK_SECONDS
    assert client.get("/api/memories").status_code == LOCKED


def test_logging_out_takes_the_key_along(app) -> None:
    client = access._client(app, "an")
    _set(client)
    copied = client.cookies["dora_grown_up"]
    client.post("/api/auth/logout")
    assert "dora_grown_up" not in client.cookies
    again = access._client(app, "an")
    again.cookies.set("dora_grown_up", copied)
    assert again.get("/api/memories").status_code == LOCKED


def test_guessing_is_stopped_but_the_password_still_helps(app) -> None:
    grown_up, child = access._client(app, "an"), access._client(app, "an")
    _set(grown_up)
    grown_up.post(f"{URL}/lock")
    codes = [_unlock(child, f"{n}739").status_code for n in range(6)]
    assert codes == [403] * 5 + [429]
    # Not even the right one now, from any browser.
    refused = _unlock(grown_up)
    assert refused.status_code == 429 and int(refused.headers["retry-after"]) > 0
    # Other people are not affected, and a new PIN ends the wait.
    assert _unlock(access._client(app, "binh")).status_code == 403
    assert _set(grown_up, "7391").status_code == 204
    grown_up.post(f"{URL}/lock")
    assert _unlock(grown_up).status_code == 403
    assert _unlock(grown_up, "7391").status_code == 204


def test_only_the_password_or_the_pin_can_set_a_pin(app) -> None:
    child, grown_up = access._client(app, "an"), access._client(app, "an")
    for password in (None, "", "sai-mat-khau"):
        assert _set(child, password=password).status_code == 403
    assert not _lock_of(app).pin_set
    assert _set(grown_up).status_code == 204
    # Changing it while open needs no password; the child's page stays locked.
    assert _set(grown_up, "7391", password=None).status_code == 204
    assert _set(child, "1739", password=None).status_code == 403
    assert child.get("/api/memories").status_code == LOCKED
    assert grown_up.delete(f"{URL}/pin").status_code == 204
    assert child.get("/api/memories").status_code == 200


@pytest.mark.parametrize(
    "pin", ["", "123", "12345", "abcd", "٢٥٨٠", "1111", "1234", "4321", "0000", "2 80"]
)
def test_bad_and_easy_pins_are_refused(app, pin: str) -> None:
    client = access._client(app, "an")
    assert _set(client, pin).status_code == 422
    assert not _lock_of(app).pin_set


def test_answers_never_repeat_the_secrets(app, caplog) -> None:
    client = access._client(app, "an")
    for body in (
        b"{",
        json.dumps({"pin": [PIN], "password": access.PASSWORD}).encode(),
        json.dumps({"pin": PIN * 9, "password": access.PASSWORD}).encode(),
    ):
        for method, path in (("PUT", "/pin"), ("POST", "/unlock")):
            response = client.request(method, URL + path, content=body)
            assert response.status_code == 422
            assert PIN not in response.text and access.PASSWORD not in response.text
    assert client.put(f"{URL}/pin", content=b" " * 5000).status_code == 413
    assert PIN not in caplog.text and access.PASSWORD not in caplog.text


def test_the_pin_survives_a_restart_hashed_and_the_key_does_not(tmp_path: Path) -> None:
    first = _app(tmp_path)
    client = access._client(first, "an")
    _set(client)
    key = client.cookies["dora_grown_up"]
    path = first.state.settings.profiles_dir / "an" / "grown_up.json"
    assert PIN not in path.read_text() and stat.S_IMODE(path.stat().st_mode) == 0o600

    second = access._client(_app(tmp_path), "an")
    second.cookies.set("dora_grown_up", key)
    assert second.get("/api/memories").status_code == LOCKED
    assert _unlock(second).status_code == 204


@pytest.mark.parametrize("content", ["", "{", "[]", "{}", '{"pin": "x"}'])
def test_a_damaged_file_stays_locked_until_the_password(
    tmp_path: Path, content: str
) -> None:
    first = _app(tmp_path)
    _set(access._client(first, "an"))
    path = first.state.settings.profiles_dir / "an" / "grown_up.json"
    path.write_text(content)
    client = access._client(_app(tmp_path), "an")
    assert client.get("/api/memories").status_code == LOCKED
    assert _unlock(client).status_code == 403
    assert _set(client, "7391").status_code == 204
    assert client.get("/api/memories").status_code == 200


def test_without_accounts_the_first_pin_is_free_and_only_it_can_change(
    tmp_path: Path,
) -> None:
    app = _app(tmp_path, AUTH_REQUIRED="false")
    grown_up, child = access._client(app), access._client(app)
    assert child.get(URL).json()["has_password"] is False
    assert _set(grown_up, password=None).status_code == 204
    assert _set(child, "7391", password=None).status_code == LOCKED
    assert child.get("/api/memories").status_code == LOCKED
    assert _unlock(child).status_code == 204
    assert child.get("/api/memories").status_code == 200


def test_another_site_cannot_use_the_open_page(app) -> None:
    client = access._client(app, "an")
    _set(client)
    evil = {"origin": "https://evil.test"}
    assert client.delete(f"{URL}/pin", headers=evil).status_code == 403
    assert client.delete("/api/memories", headers=evil).status_code == 403
    assert _lock_of(app).pin_set
