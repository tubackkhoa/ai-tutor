"""Every change of a setting is kept with its time, and with nothing private."""

from __future__ import annotations

import json
import stat
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.fakes import FakeProviders
from tests.integration import test_access_and_profiles as access
from tests.integration.test_grown_up_api import PIN, _app, _set, _unlock
from tests.unit.test_scene import _clip
from tutor.application.settings_history import (
    MAX_CHANGES,
    SAME_SITTING,
    Setting,
    SettingsHistory,
)
from tutor.ports.identity import OwnerProfile
from tutor.ports.settings_history import SettingChange

URL = "/api/preferences/history"
FILE = "settings_history.json"


@pytest.fixture
def app(tmp_path: Path):
    return _app(tmp_path)


def _items(client: TestClient) -> list[tuple]:
    items = client.get(URL).json()["items"]
    assert all(datetime.fromisoformat(item["at"]).tzinfo for item in items)
    return [(item["what"], item["before"], item["after"]) for item in items]


def _choose(client: TestClient, group: str) -> None:
    client.put("/api/preferences", json={"age_group": group})


def test_changes_are_listed_newest_first_and_survive_a_restart(tmp_path: Path) -> None:
    client = access._client(_app(tmp_path), "an")
    assert _items(client) == []
    _choose(client, "4-6")
    _choose(client, "4-6")  # Nothing changed.
    _choose(client, "7-10")
    expected = [("age_group", "4-6", "7-10"), ("age_group", "everyone", "4-6")]
    assert _items(client) == expected
    assert _items(access._client(_app(tmp_path), "an")) == expected


def test_each_way_to_change_the_pin_is_told_apart(app) -> None:
    client, other = access._client(app, "an"), access._client(app, "an")
    _set(client)
    _set(client, "7391", password=None)
    _set(other, "8264")
    assert client.get(URL).status_code == 423
    other.delete("/api/grown-up/pin")
    assert [what for what, _, _ in _items(client)] == [
        "pin_removed",
        "pin_reset",
        "pin_changed",
        "pin_set",
    ]


def test_refused_changes_and_removing_nothing_leave_no_trace(app) -> None:
    client = access._client(app, "an")
    client.delete("/api/grown-up/pin")
    client.delete("/api/identity")
    _set(client, "1234")
    _set(client, password="sai-mat-khau")
    client.put("/api/preferences", json={"age_group": "3"})
    client.post("/api/identity/voice", content=b"junk")
    assert _items(client) == []


def test_forgetting_samples_is_recorded(app) -> None:
    client = access._client(app, "an")
    identity = app.state.profiles.get("an").owner_identity
    identity._save(OwnerProfile(voices=((1.0,),), voice_model="m"))
    client.delete("/api/identity")
    assert _items(client) == [("owner_forgotten", None, None)]


def test_real_routes_record_voice_and_face(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("tutor.main.OnnxVoiceEmbedder", access._Embedder)
    monkeypatch.setattr("tutor.main.OpenCvFaceEmbedder", access._Embedder)
    client = access._client(_app(tmp_path), "an")
    clip = _clip(tmp_path / "a.wav", 0.0).read_bytes()
    for _ in range(2):
        assert client.post("/api/identity/voice", content=clip).status_code == 200
    client.post("/api/identity/face", json={"image": access.IMAGE})
    client.delete("/api/identity")
    assert _items(client) == [
        ("owner_forgotten", None, None),
        ("face_samples", "0", "1"),
        ("voice_samples", "0", "2"),
    ]


def test_recorded_samples_show_how_many_there_are(app, monkeypatch) -> None:
    client = access._client(app, "an")
    identity = app.state.profiles.get("an").owner_identity
    counts = iter((1, 2, 3))
    monkeypatch.setattr(identity, "enroll_face", lambda image: next(counts))
    for _ in range(3):
        response = client.post("/api/identity/face", json={"image": access.IMAGE})
        assert response.status_code == 200
    assert _items(client) == [("face_samples", "0", "3")]


def test_nothing_secret_is_stored_and_profiles_stay_apart(app) -> None:
    client = access._client(app, "an")
    _set(client)
    _choose(client, "4-6")
    path = app.state.settings.profiles_dir / "an" / FILE
    text = path.read_text()
    assert PIN not in text and access.PASSWORD not in text and "scrypt" not in text
    assert set(json.loads(text)["changes"][0]) == {"at", "what", "before", "after"}
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert _items(access._client(app, "binh")) == []
    client.post("/api/grown-up/lock")
    assert client.get(URL).status_code == 423
    _unlock(client)
    assert len(_items(client)) == 2


@pytest.mark.parametrize("content", ["", "{", "[]", '{"changes": [1]}'])
def test_a_damaged_history_is_put_aside_and_a_new_one_starts(app, content: str) -> None:
    client = access._client(app, "an")
    path = app.state.settings.profiles_dir / "an" / FILE
    app.state.profiles.get("an")
    path.write_text(content)
    _choose(client, "4-6")
    assert _items(client) == [("age_group", "everyone", "4-6")]
    assert path.with_suffix(".damaged").read_text() == content


def test_a_change_stands_even_if_it_cannot_be_recorded(app, monkeypatch) -> None:
    client = access._client(app, "an")
    history = app.state.profiles.get("an").settings_history

    def full(changes) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(history._repository, "save", full)
    assert client.put("/api/preferences", json={"age_group": "4-6"}).status_code == 200
    assert client.get("/api/preferences").json() == {"age_group": "4-6"}


class _Memory:
    def __init__(self) -> None:
        self.changes: list[SettingChange] = []

    def load(self) -> list[SettingChange]:
        return list(self.changes)

    def save(self, changes) -> None:
        self.changes = list(changes)


def test_one_sitting_is_one_line_and_old_lines_leave() -> None:
    now = [datetime(2026, 12, 26, tzinfo=timezone.utc)]
    history = SettingsHistory(_Memory(), clock=lambda: now[0])
    history.record(Setting.VOICE_SAMPLES, 0, 1)
    now[0] += SAME_SITTING
    history.record(Setting.VOICE_SAMPLES, 1, 2)
    now[0] += SAME_SITTING + timedelta(seconds=1)
    history.record(Setting.VOICE_SAMPLES, 2, 3)
    history.record(Setting.FACE_SAMPLES, 0, 1)
    history.record(Setting.VOICE_SAMPLES, 3, 4)
    assert [(c.before, c.after) for c in history.newest_first()] == [
        ("3", "4"),
        ("0", "1"),
        ("2", "3"),
        ("0", "2"),
    ]
    for _ in range(MAX_CHANGES + 5):
        history.record(Setting.PIN_CHANGED)
    assert len(history.newest_first()) == MAX_CHANGES


def test_without_accounts_it_works_the_same(tmp_path: Path) -> None:
    app = _app(tmp_path, AUTH_REQUIRED="false")
    assert isinstance(app.state.providers, FakeProviders)
    client = access._client(app)
    _choose(client, "7-10")
    assert _items(client) == [("age_group", "everyone", "7-10")]
