from pathlib import Path

from fastapi.testclient import TestClient

from tests.fakes import FakeProviders
from tutor.config import Settings
from tutor.main import create_app


def test_memory_crud_and_conversation_clear(tmp_path: Path) -> None:
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={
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


def test_reflect_requires_model_memory(tmp_path: Path) -> None:
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={"MEMORY_DB": str(tmp_path / "memory.db")},
    )
    app = create_app(settings=settings, providers=FakeProviders())

    with TestClient(app) as client:
        assert client.post("/api/memories/reflect").status_code == 409
        assert client.get("/api/health").json()["memory_reasoning"] == "rules"


def test_reflect_creates_editable_summary(tmp_path: Path) -> None:
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={"MEMORY_DB": str(tmp_path / "memory.db")},
    )
    providers = FakeProviders(
        memory_replies=['{"summary": "Tu is 8 and loves dinosaurs."}']
    )
    app = create_app(settings=settings, providers=providers)

    with TestClient(app) as client:
        client.post("/api/memories", json={"text": "Tu loves dinosaurs"})
        response = client.post("/api/memories/reflect")

        assert response.status_code == 200
        body = response.json()
        assert body["summary"]["kind"] == "summary"
        assert body["summary"]["source"] == "reflection"
        assert body["summary"]["text"] == "Tu is 8 and loves dinosaurs."
        assert body["source_count"] == 1
        assert client.get("/api/health").json()["memory_reasoning"] == "llm"

        summary_id = body["summary"]["id"]
        edited = client.patch(f"/api/memories/{summary_id}", json={"text": "Tu is 9."})
        assert edited.status_code == 200
        assert client.delete(f"/api/memories/{summary_id}").status_code == 204
