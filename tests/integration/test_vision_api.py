import base64
from pathlib import Path

from fastapi.testclient import TestClient

from tests.fakes import FakeProviders
from tutor.config import Settings
from tutor.main import create_app


def test_live_vision_observation_uses_vision_provider(tmp_path: Path) -> None:
    providers = FakeProviders()
    providers.vision.response = "A desk with a notebook."
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={
            "VOICE_AUDIO": str(tmp_path / "voice.wav"),
            "MEMORY_DB": str(tmp_path / "memory.db"),
        },
    )
    app = create_app(settings=settings, providers=providers)
    image = base64.b64encode(b"\xff\xd8\xff\xe0" + b"0" * 8 + b"\xff\xd9").decode()

    with TestClient(app) as client:
        response = client.post(
            "/api/vision/observe",
            json={
                "conversation_id": "live-test",
                "question": "Describe the scene.",
                "image": {
                    "id": "frame-live",
                    "mime_type": "image/jpeg",
                    "data": image,
                    "source": "live",
                    "captured_at": 1_700_000_000,
                },
            },
        )

    assert response.status_code == 200
    assert response.json()["summary"] == "A desk with a notebook."
    assert providers.vision.requests
