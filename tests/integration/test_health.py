from pathlib import Path

from fastapi.testclient import TestClient

from tests.fakes import FakeProviders
from tutor.config import Settings
from tutor.main import create_app


def test_health_reports_provider_capabilities(tmp_path: Path) -> None:
    english_voice = tmp_path / "en.onnx"
    english_voice.write_bytes(b"fake")
    stt_model = tmp_path / "faster-whisper"
    stt_model.mkdir()
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={
            "TTS_VOICE_EN": str(english_voice),
            "STT_ENGINE": "faster_whisper",
            "STT_MODEL": str(stt_model),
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
    assert payload["stt_model"] == str(stt_model)
    assert payload["vision_model"] == "fake-vision"
    assert payload["vision_available"] is True
    assert payload["voice_files_present"] is True
    assert payload["stt_available"] is True


def test_health_checks_sherpa_moonshine_model_directory(tmp_path: Path) -> None:
    english_voice = tmp_path / "en.onnx"
    english_voice.write_bytes(b"fake")
    stt_model = tmp_path / "moonshine"
    stt_model.mkdir()
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={
            "TTS_VOICE_EN": str(english_voice),
            "STT_ENGINE": "sherpa_onnx",
            "STT_MODEL": str(stt_model),
            "MEMORY_DB": str(tmp_path / "memory.db"),
        },
    )
    app = create_app(settings=settings, providers=FakeProviders())

    with TestClient(app) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["stt_model"] == str(stt_model)
    assert response.json()["stt_available"] is True
