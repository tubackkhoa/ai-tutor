from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from tests.fakes import FakeLLM, FakeProviders, FakeTTS
from tutor.config import Settings
from tutor.main import create_app
from tutor.ports.errors import ProviderUnavailableError


def _settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        root=Path(__file__).parents[2],
        env={
            "OLLAMA_URL": "http://ollama",
            "OLLAMA_MODEL": "fake",
            "STT_MODEL": "fake-stt",
            "VOICE_AUDIO": str(tmp_path / "voice.wav"),
        },
    )


def _receive_until_done(websocket) -> list[dict[str, object] | bytes]:
    messages: list[dict[str, object] | bytes] = []
    while True:
        message = websocket.receive()
        if "bytes" in message and message["bytes"] is not None:
            messages.append(message["bytes"])
            continue

        text = message.get("text")
        if text is None:
            continue

        payload = json.loads(text)
        messages.append(payload)
        if payload.get("type") == "tts_done":
            return messages


def test_websocket_preserves_streaming_turn_contract(tmp_path: Path) -> None:
    providers = FakeProviders()
    app = create_app(settings=_settings(tmp_path), providers=providers)

    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        websocket.send_text(
            json.dumps(
                {
                    "type": "config",
                    "history": [
                        {"role": "user", "content": "Hi"},
                        {"role": "assistant", "content": "Hello"},
                    ],
                    "system_prompt": "Be kind.",
                    "filename": "speech.wav",
                }
            )
        )
        websocket.send_bytes(b"fake-wav")
        messages = _receive_until_done(websocket)

    types = [message["type"] for message in messages if isinstance(message, dict)]

    assert types[0] == "transcript"
    assert "text_delta" in types
    assert "text_done" in types
    assert types[-1] == "tts_done"
    assert types.count("tts_start") == 1
    assert any(isinstance(message, bytes) for message in messages)

    tts_start_index = types.index("tts_start")
    first_audio_index = next(
        index for index, message in enumerate(messages) if isinstance(message, bytes)
    )
    assert tts_start_index < first_audio_index

    text_done = next(
        message
        for message in messages
        if isinstance(message, dict) and message["type"] == "text_done"
    )
    assert text_done["reply"] == "Hello my friend. How are you today?"
    assert providers.stt.warmed_up
    assert providers.tts.warmed_up
    assert providers.llm.closed


def test_empty_audio_returns_empty_transcript(tmp_path: Path) -> None:
    app = create_app(
        settings=_settings(tmp_path),
        providers=FakeProviders(),
    )

    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        websocket.send_text('{"type":"config","filename":"speech.wav"}')
        websocket.send_bytes(b"")
        payload = websocket.receive_json()

    assert payload == {"type": "empty_transcript"}


def test_invalid_history_role_is_rejected(tmp_path: Path) -> None:
    app = create_app(
        settings=_settings(tmp_path),
        providers=FakeProviders(),
    )

    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        websocket.send_text(
            '{"type":"config","history":[{"role":"system","content":"bad"}]}'
        )
        payload = websocket.receive_json()

    assert payload["type"] == "error"
    assert "Invalid turn config" in payload["message"]


def test_llm_failure_returns_protocol_error_without_hanging(tmp_path: Path) -> None:
    class FailingLLM(FakeLLM):
        async def stream(self, messages):
            if False:
                yield ""
            raise ProviderUnavailableError("offline")

    providers = FakeProviders()
    providers.llm = FailingLLM([])
    app = create_app(settings=_settings(tmp_path), providers=providers)

    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        websocket.send_text('{"type":"config","filename":"speech.wav"}')
        websocket.send_bytes(b"fake-wav")
        messages = _receive_until_done(websocket)

    types = [message["type"] for message in messages if isinstance(message, dict)]
    assert "error" in types
    assert types[-1] == "tts_done"
    error = next(
        message
        for message in messages
        if isinstance(message, dict) and message["type"] == "error"
    )
    assert "offline" in error["message"]


def test_tts_failure_returns_tts_error_without_hanging(tmp_path: Path) -> None:
    class FailingTTS(FakeTTS):
        def stream_pcm16(self, text: str):
            if False:
                yield b""
            raise RuntimeError("speech failed")

    providers = FakeProviders()
    providers.tts = FailingTTS()
    app = create_app(settings=_settings(tmp_path), providers=providers)

    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        websocket.send_text('{"type":"config","filename":"speech.wav"}')
        websocket.send_bytes(b"fake-wav")
        messages = _receive_until_done(websocket)

    types = [message["type"] for message in messages if isinstance(message, dict)]
    assert "tts_error" in types
    assert types[-1] == "tts_done"
