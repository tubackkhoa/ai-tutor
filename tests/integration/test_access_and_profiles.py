from __future__ import annotations

import base64
import json
import logging
import re
import stat
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.routing import Mount, WebSocketRoute
from starlette.websockets import WebSocketDisconnect

from tests.fakes import FakeProviders
from tests.unit.test_scene import _clip
from tutor.adapters.access.json_accounts import JsonAccountRepository
from tutor.api.access import OPEN_PATHS
from tutor.application.access import hash_password
from tutor.config import Settings
from tutor.main import create_app
from tutor.ports.accounts import Account
from tutor.ports.identity import FaceReading

ORIGIN = "https://dora.test"
# TestClient sends cookies only to the same host, so sockets need the full address.
SOCKETS = "wss://dora.test"
PASSWORD = "mat-khau-thu-1"
PASSWORD_HASH = hash_password(PASSWORD)
SECRET = "Mình thích con kỳ lân màu tím"
IMAGE = {
    "data": base64.b64encode(b"\xff\xd8\xff\xe0" + b"0" * 8 + b"\xff\xd9").decode(),
    "mime_type": "image/jpeg",
    "captured_at": 1,
}


def _settings(tmp_path: Path, **env: str) -> Settings:
    return Settings.from_env(
        root=Path(__file__).parents[2],
        env={
            "DATA_DIR": str(tmp_path / "data"),
            "SPOKEN_LANGUAGES": "vi",
            "AUTH_REQUIRED": "true",
            **env,
        },
    )


@pytest.fixture
def app(tmp_path: Path):
    settings = _settings(tmp_path)
    accounts = JsonAccountRepository(settings.accounts_file)
    accounts.save(Account("an", "An", PASSWORD_HASH))
    accounts.save(Account("binh", "Bình", PASSWORD_HASH))
    return create_app(settings=settings, providers=FakeProviders())


def _client(app, profile: str | None = None, **options) -> TestClient:
    client = TestClient(app, base_url=ORIGIN, follow_redirects=False, **options)
    if profile:
        response = _login(client, profile)
        assert response.status_code == 204
    return client


def _login(client: TestClient, profile: str, password: str = PASSWORD, **headers):
    return client.post(
        "/api/auth/login",
        json={"profile": profile, "password": password},
        headers=headers,
    )


def _socket_refused(client: TestClient, path: str, headers=None) -> bool:
    """Whether the handshake was refused, that is, closed before accept."""
    try:
        with client.websocket_connect(f"{SOCKETS}{path}", headers=headers or {}):
            return False
    except WebSocketDisconnect as exc:
        assert exc.code == 4401
        return True


def _routes(routes, prefix: str = "") -> Iterator[tuple[str, frozenset[str] | None]]:
    """(path, methods) of every route; methods is None for a WebSocket."""
    for route in routes:
        # FastAPI keeps an included router as one nested entry.
        nested = getattr(route, "original_router", None)
        if nested is not None:
            yield from _routes(
                nested.routes, prefix + (route.include_context.prefix or "")
            )
        elif isinstance(route, Mount):
            yield f"{prefix}{route.path}/js/main.js", frozenset({"GET"})
        elif isinstance(route, WebSocketRoute) or not getattr(route, "methods", None):
            yield prefix + route.path, None
        else:
            yield prefix + route.path, frozenset(route.methods)


def _all_routes(app) -> list[tuple[str, frozenset[str] | None]]:
    found = [
        (re.sub(r"\{[^}]+\}", "x", path), methods)
        for path, methods in _routes(app.routes)
    ]
    # The walk depends on FastAPI's internals, so prove that it sees everything.
    assert {
        "/",
        "/docs",
        "/redoc",
        "/openapi.json",
        "/static/js/main.js",
        "/api/memories",
        "/api/memories/x",
        "/api/identity/voice",
        "/api/vision/look",
        "/ws/turn",
    } <= {path for path, _ in found}
    return found


def test_every_route_is_closed_without_a_session(app) -> None:
    client = _client(app)
    for path, methods in _all_routes(app):
        if path in OPEN_PATHS:
            continue
        if methods is None:
            assert _socket_refused(client, path)
            continue
        for method in methods:
            response = client.request(method, path)
            if path in {"/", "/admin"} and method in {"GET", "HEAD"}:
                assert response.status_code == 303
                assert response.headers["location"] == "/login"
            else:
                assert response.status_code == 401, (method, path)


def test_every_route_is_open_to_both_profiles(app) -> None:
    for profile in ("an", "binh"):
        with _client(app, profile) as client:
            for path, methods in _all_routes(app):
                if methods is None:
                    assert not _socket_refused(client, path)
                    continue
                for method in methods:
                    if path.startswith("/api/auth/log"):
                        continue
                    status = client.request(method, path).status_code
                    assert status not in {401, 403} and status < 500, (method, path)


def test_only_these_paths_are_open(app) -> None:
    # A new open path must be a decision, so this list is spelled out.
    assert OPEN_PATHS == {
        "/login",
        "/api/auth/login",
        "/api/auth/challenge",
        "/api/auth/verify",
        "/api/health",
    }
    client = _client(app)
    page = client.get("/login")
    assert page.status_code == 200
    assert "main.js" not in page.text and "app.css" not in page.text
    for asset in re.findall(r'(?:src|href)="(/[^"]+)"', page.text):
        assert asset.startswith("/static/login/")
        assert client.get(asset).status_code == 200
    health = client.get("/api/health")
    assert (health.status_code, health.json()) == (200, {"status": "ok"})


@pytest.mark.parametrize(
    "path",
    [
        "/static/login/%2e%2e/js/main.js",
        "/static/login/..%2fjs/main.js",
        "/static/login/..%5cjs/main.js",
        "/static/login//x",
        "//api/memories",
        "/login/",
        "/LOGIN",
        "/api/health/",
        "/api/memories/",
        "/static/",
        "/static/index.html",
        "/unknown",
    ],
)
def test_odd_paths_do_not_pass_the_gate(app, path: str) -> None:
    assert _client(app).get(f"{ORIGIN}{path}").status_code == 401


def test_login_sets_a_protected_cookie_and_opens_the_page(app) -> None:
    client = _client(app)
    response = _login(client, " An ")
    assert response.status_code == 204
    cookie = response.headers["set-cookie"].lower()
    assert cookie.startswith("dora_session=")
    for part in ("httponly", "secure", "samesite=strict", "path=/", "max-age=1209600"):
        assert part in cookie
    assert client.get("/api/auth/me").json() == {
        "profile": "an",
        "display_name": "An",
        "face_login": False,
        "test_controls": False,
    }
    assert client.get("/").status_code == 200
    assert "default_system_prompt" in client.get("/api/health").json()


def test_only_plain_http_on_this_computer_drops_secure(app) -> None:
    for base, secure in (
        ("http://localhost:8101", False),
        ("http://127.0.0.1:8101", False),
        ("https://localhost", True),
        ("http://dora.test", True),
    ):
        client = TestClient(app, base_url=base)
        cookie = _login(client, "an").headers["set-cookie"].lower()
        assert ("secure" in cookie) is secure, base


def test_wrong_logins_look_alike_then_are_limited(app, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    client = _client(app)
    wrong = _login(client, "an", "sai-mat-khau-rieng")
    unknown = _login(client, "khong-co", "sai-mat-khau-rieng")
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()
    assert "set-cookie" not in wrong.headers
    for _ in range(4):
        assert _login(client, "an", "sai-mat-khau-rieng").status_code == 401
    refused = _login(client, "an")
    assert refused.status_code == 429
    assert 0 < int(refused.headers["retry-after"]) <= 300
    assert _login(client, "binh").status_code == 204
    assert "sai-mat-khau-rieng" not in caplog.text
    assert PASSWORD not in caplog.text


def test_malformed_logins_are_refused_without_repeating_the_password(app) -> None:
    client = _client(app)
    for body in (
        b"",
        b"junk",
        b'{"profile":"an"}',
        b'{"profile":"an","password":["bi-mat"]}',
        b'{"profile":"an","password":"bi-mat\\ud800"}',
        b'{"profile":"an","password":"' + b"bi-mat" * 100 + b'"}',
    ):
        response = client.post("/api/auth/login", content=body)
        assert response.status_code == 422, body[:60]
        assert isinstance(response.json()["detail"], str)
        assert "bi-mat" not in response.text
    assert client.post("/api/auth/login", content=b"x" * 5_000).status_code == 413


def test_other_sites_cannot_use_the_session(app) -> None:
    client = _client(app, "an")
    for origin in ("https://evil.test", "null", "https://dora.test.evil.test"):
        headers = {"Origin": origin}
        for method, path in (
            ("POST", "/api/memories"),
            ("PATCH", "/api/memories/x"),
            ("DELETE", "/api/memories"),
            ("POST", "/api/auth/logout"),
        ):
            assert client.request(method, path, headers=headers).status_code == 403
        assert _login(client, "an", Origin=origin).status_code == 403
        assert _socket_refused(client, "/ws/turn", headers)
    same = {"Origin": ORIGIN}
    assert client.delete("/api/memories", headers=same).status_code == 204
    assert not _socket_refused(client, "/ws/turn", same)


def test_logout_ends_the_session_even_for_a_copied_cookie(app) -> None:
    client = _client(app, "an")
    copied = client.cookies["dora_session"]
    assert client.post("/api/auth/logout").status_code == 204
    assert "dora_session" not in client.cookies
    client.cookies.set("dora_session", copied)
    assert client.get("/api/auth/me").status_code == 401


def test_removed_account_and_changed_password_end_sessions(app) -> None:
    file = app.state.settings.accounts_file
    client = _client(app, "an")
    JsonAccountRepository(file).save(Account("an", "An", hash_password("x")))
    assert client.get("/api/memories").status_code == 401

    client = _client(app, "binh")
    data = json.loads(file.read_text())
    del data["accounts"]["binh"]
    file.write_text(json.dumps(data))
    assert client.get("/api/memories").status_code == 401
    assert _login(client, "binh").status_code == 401
    assert _socket_refused(client, "/ws/turn")


def test_an_account_named_default_never_opens_the_old_data(app) -> None:
    file = app.state.settings.accounts_file
    JsonAccountRepository(file).save(Account("default", "X", PASSWORD_HASH))
    assert _login(_client(app), "default").status_code == 401


def test_session_key_is_private_and_kept(app, tmp_path: Path) -> None:
    key = tmp_path / "data" / "session.key"
    assert stat.S_IMODE(key.stat().st_mode) == 0o600
    token = _client(app, "an").cookies["dora_session"]
    restarted = _client(
        create_app(settings=_settings(tmp_path), providers=app.state.providers)
    )
    restarted.cookies.set("dora_session", token)
    assert restarted.get("/api/auth/me").status_code == 200


def test_without_auth_nothing_asks_for_a_login(tmp_path: Path, caplog) -> None:
    settings = _settings(tmp_path, AUTH_REQUIRED="false")
    app = create_app(settings=settings, providers=FakeProviders())
    with _client(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/login").headers["location"] == "/"
        assert client.get("/api/auth/me").json() == {
            "profile": "default",
            "display_name": "default",
            "face_login": False,
            "test_controls": False,
        }
        assert _login(client, "an").status_code == 404
        headers = {"Origin": "https://elsewhere.test"}
        response = client.post("/api/memories", json={"text": SECRET}, headers=headers)
        assert response.status_code == 201
    assert "AUTH_REQUIRED=false" in caplog.text
    assert [memory.text for memory in app.state.memory_manager.list()] == [SECRET]
    assert settings.memory_db.exists()
    assert not settings.profiles_dir.exists()
    assert not (tmp_path / "data" / "session.key").exists()


class _Embedder:
    """A's clips and pictures match A's samples; anyone else's do not."""

    model_id = "fake"
    vector = (1.0, 0.0)
    loads = 0

    def __init__(self, *_: object) -> None:
        type(self).loads += 1

    def embed(self, _: Path) -> tuple[float, ...]:
        return type(self).vector

    def read_faces(self, _: bytes) -> list[FaceReading]:
        return [FaceReading(type(self).vector)]


def _speak(client: TestClient, *, text: str | None = None, audio: bytes = b""):
    """The events of one turn, with PCM left out."""
    config = {"type": "config", "conversation_id": "same-id"}
    config |= {"input_mode": "text", "text": text} if text else {"input_mode": "audio"}
    events = []
    with client.websocket_connect(
        f"{SOCKETS}/ws/turn", headers={"Origin": ORIGIN}
    ) as socket:
        socket.send_text(json.dumps(config))
        if audio:
            socket.send_bytes(audio)
        while not events or events[-1]["type"] not in {"tts_done", "empty_transcript"}:
            message = socket.receive()
            if message.get("text"):
                events.append(json.loads(message["text"]))
    return events


def test_two_profiles_share_nothing(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("tutor.main.OnnxVoiceEmbedder", _Embedder)
    monkeypatch.setattr("tutor.main.OpenCvFaceEmbedder", _Embedder)
    monkeypatch.setattr(_Embedder, "loads", 0)
    settings = _settings(tmp_path)
    accounts = JsonAccountRepository(settings.accounts_file)
    for profile in ("an", "binh"):
        accounts.save(Account(profile, profile, PASSWORD_HASH))
    providers = FakeProviders(transcript="Mình thích con gì nhỉ?", deltas=("Vui quá.",))
    app = create_app(settings=settings, providers=providers)
    app.state.memory_manager.remember("Dữ liệu cũ chưa ai nhận", kind="fact")
    clip = _clip(tmp_path / "a.wav", 0.0).read_bytes()
    look = {"conversation_id": "same-id", "image": IMAGE}

    with _client(app, "an") as an:
        binh = _client(app, "binh")
        memory = an.post(
            "/api/memories", json={"text": SECRET, "kind": "preference", "name": "nhà"}
        ).json()
        assert an.post("/api/identity/voice", content=clip).status_code == 200
        assert an.post("/api/identity/face", json={"image": IMAGE}).status_code == 200
        assert an.post("/api/vision/look", json=look).json()["owner"] is True

        # Every API of the other profile.
        assert binh.get("/api/memories").json() == {"items": []}
        path = f"/api/memories/{memory['id']}"
        assert binh.patch(path, json={"text": "đổi"}).status_code == 404
        assert binh.delete(path).status_code == 404
        assert binh.delete("/api/memories/by-name/nhà").status_code == 404
        assert binh.post("/api/memories/compact").json()["remaining"] == 0
        nobody = {"voice_samples": 0, "face_samples": 0, "voice_outdated": False}
        assert binh.get("/api/identity").json() == nobody
        assert binh.post("/api/vision/look", json=look).json()["people"] == 0
        observed = binh.post("/api/vision/observe", json={**look, "question": "?"})
        assert "chủ nhân" not in observed.text

        # Turns: B is heard although only A enrolled, and A's memory stays out.
        monkeypatch.setattr(_Embedder, "vector", (0.0, 1.0))
        for turn in ({"text": "Mình thích con gì?"}, {"audio": clip}):
            assert _speak(binh, **turn)[-1]["type"] == "tts_done"
            assert "kỳ lân" not in str(providers.llm.messages)
            assert "cũ chưa ai" not in str(providers.llm.messages)
        assert _speak(an, audio=clip)[-1]["reason"] == "not_owner"
        _speak(an, text="Mình thích con gì?")
        assert "kỳ lân" in str(providers.llm.messages)

        # B wiping everything leaves A alone.
        assert binh.delete("/api/memories").status_code == 204
        assert binh.delete("/api/identity").status_code == 204
        assert [item["text"] for item in an.get("/api/memories").json()["items"]] == [
            SECRET
        ]
        assert an.get("/api/identity").json() == {
            "voice_samples": 1,
            "face_samples": 1,
            "voice_outdated": False,
        }

    # One voice and one face model, whatever the number of profiles.
    assert _Embedder.loads == 2
    old = [memory.text for memory in app.state.memory_manager.list()]
    assert old == ["Dữ liệu cũ chưa ai nhận"]
    assert not settings.owner_profile.exists()
    for folder in ("an", "binh"):
        mode = (settings.profiles_dir / folder).stat().st_mode
        assert stat.S_IMODE(mode) == 0o700


def test_shutdown_closes_every_profile(app) -> None:
    closed = []
    with _client(app, "an") as client:
        client.get("/api/memories")
        _login(client, "binh")
        client.get("/api/memories")
        for profile in ("default", "an", "binh"):
            consolidator = app.state.profiles.get(profile).memory_consolidator

            async def aclose(name: str = profile) -> None:
                closed.append(name)
                raise RuntimeError("one failure must not keep the others open")

            consolidator.aclose = aclose
    assert sorted(closed) == ["an", "binh", "default"]
    assert app.state.providers.closed
