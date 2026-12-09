from pathlib import Path

from fastapi.testclient import TestClient

from tests.fakes import FakeProviders
from tutor.config import Settings
from tutor.main import create_app


def test_memory_crud_and_conversation_clear(tmp_path: Path) -> None:
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={
            "VOICE_AUDIO": str(tmp_path / "voice.wav"),
            "MEMORY_DB": str(tmp_path / "memory.db"),
        },
    )
    app = create_app(settings=settings, providers=FakeProviders())

    with TestClient(app) as client:
        created = client.post(
            "/api/memories",
            json={"text": "Likes blue", "kind": "preference"},
        )
        assert created.status_code == 201
        memory = created.json()

        listed = client.get("/api/memories")
        assert listed.status_code == 200
        assert listed.json()["items"][0]["id"] == memory["id"]

        updated = client.patch(
            f"/api/memories/{memory['id']}",
            json={"text": "Likes green", "importance": 0.9},
        )
        assert updated.status_code == 200
        assert updated.json()["text"] == "Likes green"

        assert client.delete(f"/api/memories/{memory['id']}").status_code == 204
        assert client.get("/api/memories").json()["items"] == []


def test_named_memory_management_and_compaction(tmp_path: Path) -> None:
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={"MEMORY_DB": str(tmp_path / "memory.db")},
    )
    app = create_app(settings=settings, providers=FakeProviders())

    with TestClient(app) as client:
        first = client.post(
            "/api/memories",
            json={
                "name": "Alice",
                "text": "Likes blue",
                "kind": "preference",
            },
        )
        second = client.post(
            "/api/memories",
            json={"name": "Bob", "text": "Plays football", "kind": "fact"},
        )
        assert first.status_code == 201
        assert second.status_code == 201
        assert first.json()["name"] == "Alice"

        filtered = client.get("/api/memories", params={"name": "alice"})
        assert [item["name"] for item in filtered.json()["items"]] == ["Alice"]

        compacted = client.post("/api/memories/compact")
        assert compacted.status_code == 200
        assert compacted.json()["remaining"] == 2

        assert client.delete("/api/memories/by-name/Alice").status_code == 204
        remaining = client.get("/api/memories").json()["items"]
        assert [item["name"] for item in remaining] == ["Bob"]
