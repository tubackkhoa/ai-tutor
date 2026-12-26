from pathlib import Path

from fastapi.testclient import TestClient

from tests.fakes import FakeProviders
from tutor.config import Settings
from tutor.main import create_app


def _client(tmp_path: Path, **env: str) -> TestClient:
    settings = Settings.from_env(
        root=Path(__file__).parents[3],
        env={"DATA_DIR": str(tmp_path), "MEMORY_DB": str(tmp_path / "m.db"), **env},
    )
    return TestClient(create_app(settings=settings, providers=FakeProviders()))


def test_owner_starts_unknown_and_bad_audio_is_refused(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        empty = {"voice_samples": 0, "face_samples": 0, "voice_outdated": False}
        assert client.get("/api/identity").json() == empty
        assert client.post("/api/identity/voice", content=b"junk").status_code == 422
        assert client.delete("/api/identity").status_code == 204
        assert client.get("/api/identity").json() == empty
    assert not (tmp_path / "identity/owner.json").exists()


def test_owner_recognition_can_be_turned_off(tmp_path: Path) -> None:
    with _client(tmp_path, OWNER_RECOGNITION="false") as client:
        assert client.get("/api/identity").status_code == 409
