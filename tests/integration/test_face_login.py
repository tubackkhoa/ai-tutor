from __future__ import annotations

import json
import logging
import os
import stat
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.fakes import FakeProviders
from tests.integration.test_access_and_profiles import (
    PASSWORD,
    PASSWORD_HASH,
    _client,
    _login,
    _settings,
)
from tests.unit.test_login_challenge import _jpeg
from tests.unit.test_scene import _clip
from tutor.adapters.access.json_accounts import JsonAccountRepository
from tutor.application.access import hash_password
from tutor.application.face_login import CHALLENGE_SECONDS, REST_SECONDS
from tutor.main import create_app
from tutor.ports.accounts import Account
from tutor.ports.errors import ProviderUnavailableError
from tutor.ports.identity import FaceReading

OWNER, OTHER = (1.0, 0.0), (0.0, 1.0)
FRAME = _jpeg(640, 480)
MAIN = "tutor.main"


class _Clock:
    now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


class _Models:
    """Stands in for the voice and face models."""

    model_id = "fake"

    def __init__(self, *_: object) -> None:
        self.voice = OWNER
        self.faces: list[list[FaceReading]] = []
        self.seen = 0
        self.error: Exception | None = None

    def embed(self, path: Path) -> tuple[float, ...]:
        if self.error:
            raise self.error
        return self.voice

    def read_faces(self, _: bytes) -> list[FaceReading]:
        self.seen += 1
        return self.faces[(self.seen - 1) % len(self.faces)]

    def film(self, *turns: float, face=OWNER) -> None:
        self.seen = 0
        self.faces = [[FaceReading(face, turn=turn)] for turn in turns]


class _Home:
    """A server with FACE_LOGIN=true, and one browser."""

    def __init__(self, tmp_path: Path, monkeypatch, **env: str) -> None:
        self.models, self.clock = _Models(), _Clock()
        for name in ("OnnxVoiceEmbedder", "OpenCvFaceEmbedder"):
            monkeypatch.setattr(f"{MAIN}.{name}", lambda *_: self.models)
        self.settings = _settings(tmp_path, FACE_LOGIN="true", **env)
        accounts = JsonAccountRepository(self.settings.accounts_file)
        accounts.save(Account("an", "An", PASSWORD_HASH))
        accounts.save(Account("binh", "Bình", PASSWORD_HASH))
        self.providers = FakeProviders()
        self.app = create_app(settings=self.settings, providers=self.providers)
        self.service = self.app.state.face_login
        self.service._clock = self.service._timer = self.clock
        self.clip = _clip(tmp_path / "a.wav", 0.0).read_bytes()

    def device(self, profile: str = "an", *, enrolled: bool = True) -> TestClient:
        """A browser that was trusted earlier and is signed out now."""
        client = _client(self.app)
        body = {"profile": profile, "password": PASSWORD, "trust_device": "true"}
        assert client.post("/api/auth/login", json=body).status_code == 204
        if enrolled:
            self.models.film(0.0)
            identity = self.app.state.profiles.get(profile).owner_identity
            identity.enroll_face(b"")
            identity.enroll_voice(Path("unused"), 3.0)
        client.post("/api/auth/logout")
        return client

    def challenge(self, client: TestClient) -> dict:
        """Asks, and prepares models and STT for the right answer."""
        response = client.post("/api/auth/challenge")
        assert response.status_code == 200, response.text
        made = response.json()
        side = 1 if made["action"] == "turn_left" else -1
        self.models.film(0.0, 0.01, 0.02, 0.1, side * 0.3, side * 0.3)
        self.providers.stt.transcript = made["phrase"].capitalize() + "."
        return made

    def verify(self, client: TestClient, made: dict, *, frames=(FRAME,) * 6, **data):
        files = [("frames", (f"{i}.jpg", item)) for i, item in enumerate(frames)]
        files.append(("audio", ("a.wav", data.pop("audio", self.clip))))
        fields = {"challenge_id": made["challenge_id"], **data}
        return client.post("/api/auth/verify", data=fields, files=files)


@pytest.fixture
def home(tmp_path: Path, monkeypatch) -> _Home:
    return _Home(tmp_path, monkeypatch)


def test_the_owner_gets_in_on_a_trusted_device(home: _Home, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    client = home.device()
    assert client.get("/api/auth/me").status_code == 401
    made = home.challenge(client)
    assert made["expires_in"] == CHALLENGE_SECONDS
    response = home.verify(client, made)
    assert response.status_code == 204 and response.content == b""
    assert "dora_session" in response.headers["set-cookie"]
    me = client.get("/api/auth/me").json()
    assert me == {
        "profile": "an",
        "display_name": "An",
        "face_login": True,
        "test_controls": False,
    }
    assert made["phrase"] not in caplog.text.casefold()


def _wrong_voice(home: _Home) -> None:
    home.models.voice = OTHER


def _wrong_face(home: _Home) -> None:
    home.models.faces = [
        [FaceReading(OTHER, turn=face.turn)] for [face] in home.models.faces
    ]


def _wrong_phrase(home: _Home) -> None:
    home.providers.stt.transcript = "xin chào mình là chủ của DORA đây"


def _wrong_side(home: _Home) -> None:
    home.models.film(*(-face.turn for [face] in home.models.faces))


def _still_picture(home: _Home) -> None:
    home.models.film(*[0.01] * 6)


def _second_person(home: _Home) -> None:
    home.models.faces[2] = [*home.models.faces[2], FaceReading(OTHER)]


def _empty_picture(home: _Home) -> None:
    home.models.faces[1] = []


def _photo_then_someone_else_turning(home: _Home) -> None:
    turned = home.models.faces[-1][0].turn
    home.models.film(*[0.0] * 6)
    home.models.faces[4:] = [[FaceReading(OTHER, turn=turned)]] * 2


def _broken_picture(home: _Home) -> None:
    home.models.read_faces = lambda _: (_ for _ in ()).throw(ValueError("bad"))


@pytest.mark.parametrize(
    "spoil",
    [
        _wrong_voice,
        _wrong_face,
        _wrong_phrase,
        _wrong_side,
        _still_picture,
        _second_person,
        _empty_picture,
        _photo_then_someone_else_turning,
        _broken_picture,
    ],
)
def test_any_failed_check_gives_the_same_answer(home: _Home, spoil, caplog) -> None:
    caplog.set_level(logging.INFO, logger="tutor")
    client = home.device()
    made = home.challenge(client)
    spoil(home)
    response = home.verify(client, made)
    assert response.status_code == 401
    assert response.json() == {
        "detail": "DORA chưa nhận ra bạn. Bạn thử lại hoặc dùng mật khẩu."
    }
    assert "set-cookie" not in response.headers
    assert client.get("/api/auth/me").status_code == 401
    # The log says which check, never who or what was said.
    assert "refused" in caplog.text
    assert "an," not in caplog.text and made["phrase"] not in caplog.text


def test_a_device_nobody_trusted_learns_nothing(home: _Home) -> None:
    stranger = _client(home.app)
    refused = stranger.post("/api/auth/challenge")
    assert refused.status_code == 401
    stranger.cookies.set("dora_device", "x" * 43)
    assert stranger.post("/api/auth/challenge").json() == refused.json()
    # Refused before the body is read, let alone analyzed.
    big = stranger.post("/api/auth/verify", content=b"x" * 3_000_000)
    assert (big.status_code, big.json()) == (401, refused.json())
    # Someone who never enrolled gets a challenge and the usual refusal.
    binh = home.device("binh", enrolled=False)
    response = home.verify(binh, home.challenge(binh))
    assert (response.status_code, response.json()) == (401, refused.json())


def test_a_challenge_works_once_on_one_device_and_expires(home: _Home) -> None:
    client = home.device()
    made = home.challenge(client)
    assert home.verify(client, made).status_code == 204
    assert home.verify(client, made).status_code == 410

    made = home.challenge(client)
    home.models.voice = OTHER
    assert home.verify(client, made).status_code == 401
    home.models.voice = OWNER
    assert home.verify(client, made).status_code == 410

    made = home.challenge(client)
    assert home.verify(home.device("binh"), made).status_code == 410
    home.clock.now += CHALLENGE_SECONDS
    assert home.verify(client, made).status_code == 410

    replaced = home.challenge(client)
    home.challenge(client)
    assert home.verify(client, replaced).status_code == 410


def test_three_failures_lead_to_the_password_which_still_works(home: _Home) -> None:
    client = home.device()
    for _ in range(3):
        made = home.challenge(client)
        _wrong_voice(home)
        assert home.verify(client, made).status_code == 401
    home.models.voice = OWNER
    refused = client.post("/api/auth/challenge")
    assert refused.status_code == 429
    assert 0 < int(refused.headers["retry-after"]) <= REST_SECONDS
    # Wrong passwords share the counter: two are left, then even the right one waits.
    assert _login(client, "an", "sai-mat-khau").status_code == 401
    assert _login(client, "an").status_code == 204


def test_wrong_passwords_also_stop_voice_and_face(home: _Home) -> None:
    client = home.device()
    for _ in range(3):
        assert _login(client, "an", "sai-mat-khau").status_code == 401
    assert home.verify(client, home.challenge(client)).status_code == 429
    assert _login(client, "an").status_code == 204


def test_two_devices_cannot_use_up_the_password_attempts(home: _Home) -> None:
    devices = [home.device(), home.device()]
    statuses = []
    for client in devices * 3:
        made = client.post("/api/auth/challenge")
        if made.status_code == 200:
            _wrong_phrase(home)
            statuses.append(home.verify(client, made.json()).status_code)
    assert statuses.count(401) == 3 and statuses.count(429) == 3
    assert _login(_client(home.app), "an").status_code == 204


def test_success_does_not_wipe_earlier_password_guesses(home: _Home) -> None:
    client = home.device()
    for _ in range(2):
        _login(client, "an", "sai-mat-khau")
    assert home.verify(client, home.challenge(client)).status_code == 204
    for _ in range(3):
        assert _login(client, "an", "sai-mat-khau").status_code == 401
    assert _login(client, "an").status_code == 429


def test_asking_for_phrases_is_limited_and_they_do_not_repeat(home: _Home) -> None:
    client = home.device()
    phrases = {home.challenge(client)["phrase"] for _ in range(10)}
    assert len(phrases) == 10
    assert client.post("/api/auth/challenge").status_code == 429
    home.clock.now += REST_SECONDS
    assert client.post("/api/auth/challenge").status_code == 200


def test_malformed_and_oversized_uploads_reach_no_model(home: _Home) -> None:
    client = home.device()
    made = home.challenge(client)
    home.providers.stt.calls = home.models.seen = 0
    huge = b"\xff\xd8" + b"0" * 300_000
    assert home.verify(client, made, frames=[huge] * 6).status_code == 413
    for bad in (
        {"frames": [FRAME] * 5},
        {"frames": [FRAME] * 7},
        {"frames": [_jpeg(60_000, 60_000)] * 6},
        {"frames": [b"not a picture"] * 6},
        {"audio": b"not a recording"},
        {"extra": "field"},
    ):
        response = home.verify(client, made, **bad)
        assert response.status_code == 422, bad
    for content_type in ("application/json", "multipart/form-data"):
        response = client.post(
            "/api/auth/verify", content=b"{}", headers={"Content-Type": content_type}
        )
        assert response.status_code == 422
    assert home.providers.stt.calls == home.models.seen == 0
    # Nothing was tried yet, so the challenge is still good.
    assert home.verify(client, made).status_code == 204


def test_only_one_check_runs_at_a_time(home: _Home) -> None:
    client = home.device()
    made = home.challenge(client)
    home.service._checking._value = 0
    busy = home.verify(client, made)
    assert busy.status_code == 429 and int(busy.headers["retry-after"]) <= 5
    assert home.providers.stt.calls == 0
    home.service._checking._value = 1
    assert home.verify(client, made).status_code == 204


def test_a_missing_model_is_not_the_persons_failure(home: _Home) -> None:
    client = home.device()
    home.models.error = ProviderUnavailableError("Missing speaker model")
    for _ in range(4):
        assert home.verify(client, home.challenge(client)).status_code == 503
    home.models.error = None
    assert home.verify(client, home.challenge(client)).status_code == 204


def test_recordings_are_gone_after_the_answer(home, tmp_path, monkeypatch) -> None:
    folder = tmp_path / "temporary"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    client = home.device()
    seen = []
    transcribe = home.providers.stt.transcribe

    async def spy(path: Path) -> str:
        seen.append((path.is_relative_to(folder), path.parent.stat().st_mode & 0o77))
        return await transcribe(path)

    home.providers.stt.transcribe = spy
    assert home.verify(client, home.challenge(client)).status_code == 204
    _wrong_voice(home)
    assert home.verify(client, home.challenge(client)).status_code == 401
    assert seen == [(True, 0)] * 2
    assert list(folder.iterdir()) == []


def test_trust_is_private_and_ends(home: _Home) -> None:
    client = _client(home.app)
    body = {"profile": "an", "password": PASSWORD, "trust_device": "true"}
    response = client.post("/api/auth/login", json=body)
    cookie = next(
        value.lower()
        for value in response.headers.get_list("set-cookie")
        if value.startswith("dora_device=")
    )
    for part in ("httponly", "secure", "samesite=strict", "path=/", "max-age=2592000"):
        assert part in cookie
    file = home.settings.trusted_devices_file
    assert stat.S_IMODE(os.stat(file).st_mode) == 0o600
    token = client.cookies["dora_device"]
    assert token not in file.read_text()

    def trusted(value: str) -> bool:
        browser = _client(home.app)
        browser.cookies.set("dora_device", value)
        page = browser.get("/login").text
        shown = 'data-trusted="true"' in page
        allowed = browser.post("/api/auth/challenge").status_code == 200
        assert shown is allowed
        return allowed

    assert trusted(token)
    # A later login without the box ticked forgets this browser.
    assert _login(client, "an").status_code == 204
    assert "dora_device" not in client.cookies and not trusted(token)
    # So do 30 days, and a new password.
    client.post("/api/auth/login", json=body)
    home.clock.now += 30 * 86_400
    assert not trusted(client.cookies["dora_device"])
    client.post("/api/auth/login", json=body)
    token = client.cookies["dora_device"]
    assert trusted(token)
    JsonAccountRepository(home.settings.accounts_file).save(
        Account("an", "An", hash_password("mat-khau-khac"))
    )
    assert not trusted(token)


def test_old_devices_make_room_and_a_damaged_file_trusts_nobody(home: _Home) -> None:
    clients = [home.device(enrolled=False) for _ in range(6)]
    allowed = [c.post("/api/auth/challenge").status_code for c in clients]
    assert allowed == [401, 200, 200, 200, 200, 200]
    file = home.settings.trusted_devices_file
    assert len(json.loads(file.read_text())["devices"]) == 5
    file.write_text("{broken")
    assert clients[-1].post("/api/auth/challenge").status_code == 401
    assert home.device(enrolled=False).post("/api/auth/challenge").status_code == 200


def test_other_sites_cannot_start_it(home: _Home) -> None:
    client = home.device()
    headers = {"Origin": "https://evil.test"}
    for path in ("/api/auth/challenge", "/api/auth/verify"):
        assert client.post(path, headers=headers).status_code == 403


def test_the_page_offers_it_only_when_on(home: _Home) -> None:
    client = _client(home.app)
    page = client.get("/login")
    assert page.headers["cache-control"] == "no-store"
    assert 'id="facePanel" data-trusted="false" hidden' in page.text
    for name in ("face.js", "face.css", "flow.js", "recorder.js"):
        assert client.get(f"/static/login/face/{name}").status_code == 200


@pytest.mark.parametrize(
    "env",
    [
        {"FACE_LOGIN": "false"},
        {"FACE_LOGIN": "true", "OWNER_RECOGNITION": "false"},
        {"FACE_LOGIN": "true", "AUTH_REQUIRED": "false"},
    ],
)
def test_off_leaves_no_trace(tmp_path: Path, monkeypatch, env) -> None:
    for name in ("OnnxVoiceEmbedder", "OpenCvFaceEmbedder"):
        monkeypatch.setattr(f"{MAIN}.{name}._load", lambda _: pytest.fail("loaded"))
    settings = _settings(tmp_path, **env)
    accounts = JsonAccountRepository(settings.accounts_file)
    accounts.save(Account("an", "An", PASSWORD_HASH))
    app = create_app(settings=settings, providers=FakeProviders())
    client = _client(app)
    for path in ("/api/auth/challenge", "/api/auth/verify"):
        # As an unknown path under an open prefix, whatever the method.
        for method in ("GET", "POST", "PUT", "OPTIONS"):
            response = client.request(method, path)
            assert response.status_code == 404
            assert response.json() == {"detail": "Not Found"}
    for name in ("face.js", "panel.html", "../login/face/flow.js", ""):
        path = f"/static/login/face/{name}"
        assert client.get(path).status_code in {401, 404}
    if not settings.auth_required:
        assert not settings.trusted_devices_file.exists()
        return
    page = client.get("/login").text
    for asset in ("login.css", "login.js"):
        page += client.get(f"/static/login/{asset}").text
    for hint in ("face", "khuôn mặt", "giọng", "camera", "micro", "trust"):
        assert hint not in page.casefold().replace("font-face", ""), hint
    body = {"profile": "an", "password": PASSWORD, "trust_device": "true"}
    response = client.post("/api/auth/login", json=body)
    assert response.status_code == 204
    assert "dora_device" not in response.headers["set-cookie"]
    assert client.get("/api/auth/me").json()["face_login"] is False
    assert "/api/auth/verify" not in client.get("/openapi.json").text
