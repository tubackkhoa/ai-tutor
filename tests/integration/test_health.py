from pathlib import Path

from fastapi.testclient import TestClient

from tests.fakes import FakeProviders
from tutor.config import Settings
from tutor.main import create_app


def test_health_reports_provider_capabilities(tmp_path: Path) -> None:
    voice = tmp_path / "reference.wav"
    voice.write_bytes(b"fake")
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={
            "STT_MODEL": "fake-stt",
            "VOICE_AUDIO": str(voice),
            "MEMORY_DB": str(tmp_path / "memory.db"),
        },
    )
    app = create_app(settings=settings, providers=FakeProviders())

    with TestClient(app) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    assert payload["ollama"] is True
    assert payload["llm"] is True
    assert payload["llm_provider"] == "ollama"
    assert payload["llm_model"] == "fake-llm"
    assert payload["tts_model"] == "fake-tts"
    assert payload["stt_model"] == "fake-stt"
    assert payload["vision_model"] == "fake-vision"
    assert payload["vision_available"] is True
