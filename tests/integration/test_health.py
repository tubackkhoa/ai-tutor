from pathlib import Path

from fastapi.testclient import TestClient

from tests.fakes import FakeProviders
from tutor.config import Settings
from tutor.main import create_app


def test_health_reports_provider_capabilities(tmp_path: Path) -> None:
    english_voice = tmp_path / "en.onnx"
    english_voice.write_bytes(b"fake")
    vietnamese_voice = tmp_path / "vi.onnx"
    vietnamese_voice.write_bytes(b"fake")
    lid_model = tmp_path / "tiny"
    lid_model.mkdir()
    stt_model_en = tmp_path / "base.en"
    stt_model_en.mkdir()
    stt_model_vi = tmp_path / "small"
    stt_model_vi.mkdir()
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={
            "SPOKEN_LANGUAGES": "en,vi",
            "TTS_VOICE_EN": str(english_voice),
            "TTS_VOICE_VI": str(vietnamese_voice),
            "LID_MODEL": str(lid_model),
            "STT_ENGINE_EN": "pipecat_whisper",
            "STT_ENGINE_VI": "pipecat_whisper",
            "STT_MODEL_EN": str(stt_model_en),
            "STT_MODEL_VI": str(stt_model_vi),
            "MEMORY_DB": str(tmp_path / "memory.db"),
        },
    )
    app = create_app(settings=settings, providers=FakeProviders())

    with TestClient(app) as client:
        response = client.get("/api/health")
        page = client.get("/")
        script = client.get("/static/js/main.js")
        cached = client.get(
            "/static/js/main.js", headers={"If-None-Match": script.headers["etag"]}
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    assert payload["ollama"] is True
    assert payload["llm"] is True
    assert payload["llm_provider"] == "deepseek"
    assert payload["llm_model"] == "fake-llm"
    assert payload["tts_model"] == "fake-tts"
    assert payload["stt_model"] == "tiny -> base.en / small"
    assert payload["lid_model"] == str(lid_model)
    assert payload["stt_model_en"] == str(stt_model_en)
    assert payload["stt_model_vi"] == str(stt_model_vi)
    assert payload["stt_engine_en"] == "pipecat_whisper"
    assert payload["stt_engine_vi"] == "pipecat_whisper"
    assert payload["supported_languages"] == ["en", "vi"]
    assert payload["vision_model"] == "fake-vision"
    assert payload["vision_available"] is True
    assert payload["voice_files_present"] is True
    assert payload["stt_available"] is True
    # An update must never pair the new page with scripts cached from the old one.
    for fresh in (page, script, cached):
        assert fresh.headers["cache-control"] == "no-cache"
    assert cached.status_code == 304
