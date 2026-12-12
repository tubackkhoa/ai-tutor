from __future__ import annotations

import base64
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
            "STT_MODEL": "fake-stt",
            "MEMORY_DB": str(tmp_path / "memory.db"),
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


def _test_image_data() -> str:
    return base64.b64encode(b"\xff\xd8\xff\xe0" + b"0" * 8 + b"\xff\xd9").decode()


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
    assert providers.llm.messages
    assert providers.vision.requests == []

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
    assert text_done["model_used"] == "fake-llm"
    assert text_done["behavior_mode"] == "conversation"
    assert text_done["screen_expression"] == "warm"
    assert "language" in text_done["active_capabilities"]
    assert any(
        "General Behavior Orchestration plan" in str(message.get("content"))
        for message in providers.llm.messages
    )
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


def test_unsupported_language_transcript_stops_before_llm(
    tmp_path: Path,
) -> None:
    providers = FakeProviders(transcript="")
    app = create_app(settings=_settings(tmp_path), providers=providers)

    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        websocket.send_text('{"type":"config","filename":"speech.wav"}')
        websocket.send_bytes(b"fake-wav")
        payload = websocket.receive_json()

    assert payload == {"type": "empty_transcript"}
    assert providers.llm.messages == []
    assert providers.tts.texts == []


def test_looping_stt_transcript_is_normalized_before_conversation(
    tmp_path: Path,
) -> None:
    providers = FakeProviders(transcript="Hi," + "!" * 120)
    app = create_app(settings=_settings(tmp_path), providers=providers)

    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        websocket.send_text('{"type":"config","filename":"speech.wav"}')
        websocket.send_bytes(b"fake-wav")
        messages = _receive_until_done(websocket)

    assert messages[0] == {"type": "transcript", "text": "Hi!"}


def test_memory_control_turn_does_not_store_shared_profile(tmp_path: Path) -> None:
    providers = FakeProviders()
    app = create_app(settings=_settings(tmp_path), providers=providers)

    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        websocket.send_text(
            json.dumps(
                {
                    "type": "config",
                    "input_mode": "text",
                    "text": "My name is An. Do not remember this.",
                }
            )
        )
        messages = _receive_until_done(websocket)

    text_done = next(
        message
        for message in messages
        if isinstance(message, dict) and message["type"] == "text_done"
    )
    assert text_done["behavior_mode"] == "memory_control"
    assert app.state.memory_manager.list() == []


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
        async def stream_pcm16(self, text: str):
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


def test_visual_intent_requests_frame_then_uses_vision_model(
    tmp_path: Path,
) -> None:
    expected_reply = (
        "I can see a man sitting at a desk in what looks like a home office. "
        "He's facing the camera and appears to be smiling. "
        "There's a computer setup behind him."
    )
    providers = FakeProviders()
    providers.vision.response = expected_reply
    app = create_app(settings=_settings(tmp_path), providers=providers)

    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        websocket.send_text(
            json.dumps(
                {
                    "type": "config",
                    "input_mode": "text",
                    "text": "What do you see?",
                    "conversation_id": "vision-test",
                    "camera_mode": "ready",
                }
            )
        )
        transcript = websocket.receive_json()
        request = websocket.receive_json()
        assert transcript["type"] == "transcript"
        assert request["type"] == "vision_request"

        websocket.send_text(
            json.dumps(
                {
                    "type": "vision_response",
                    "request_id": request["request_id"],
                    "images": [
                        {
                            "id": "frame-1",
                            "mime_type": "image/jpeg",
                            "data": _test_image_data(),
                            "source": "camera",
                            "captured_at": 1_700_000_000,
                        }
                    ],
                }
            )
        )
        messages = _receive_until_done(websocket)

    types = [message["type"] for message in messages if isinstance(message, dict)]
    assert "text_done" in types
    assert types[-1] == "tts_done"
    assert providers.vision.requests
    assert providers.llm.messages == []
    assert providers.vision.requests[0][1][0].data == _test_image_data()
    vision_messages = providers.vision.requests[0][0]
    assert any(
        "Describe only what is visibly supported" in str(message.get("content"))
        for message in vision_messages
    )
    assert any(
        "General Behavior Orchestration plan" in str(message.get("content"))
        for message in vision_messages
    )
    text_done = next(
        message
        for message in messages
        if isinstance(message, dict) and message["type"] == "text_done"
    )
    assert text_done["reply"] == expected_reply
    assert text_done["model_used"] == "fake-vision"
    assert text_done["behavior_mode"] == "perception"
    assert "perception" in text_done["active_capabilities"]


def test_visual_intent_without_frame_does_not_fabricate_answer(
    tmp_path: Path,
) -> None:
    providers = FakeProviders()
    app = create_app(settings=_settings(tmp_path), providers=providers)

    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        websocket.send_text(
            json.dumps(
                {
                    "type": "config",
                    "input_mode": "text",
                    "text": "Can you read this?",
                    "conversation_id": "vision-unavailable",
                    "camera_mode": "off",
                }
            )
        )
        assert websocket.receive_json()["type"] == "transcript"
        request = websocket.receive_json()
        websocket.send_text(
            json.dumps(
                {
                    "type": "vision_response",
                    "request_id": request["request_id"],
                    "unavailable_reason": "Camera is off and no image was uploaded.",
                }
            )
        )
        error = websocket.receive_json()

    assert error["type"] == "error"
    assert "Camera is off" in error["message"]
    assert providers.vision.requests == []


def _wait_for(predicate, timeout: float = 3.0) -> bool:
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


_RETAIN_REPLY = json.dumps(
    {
        "memories": [
            {"kind": "preference", "text": "The user loves dinosaurs"},
            {"kind": "episode", "text": "DORA told a dinosaur story"},
        ]
    }
)


def test_completed_turn_retains_memories_in_background(tmp_path: Path) -> None:
    providers = FakeProviders(memory_replies=[_RETAIN_REPLY])
    app = create_app(settings=_settings(tmp_path), providers=providers)

    with TestClient(app) as client:
        with client.websocket_connect("/ws/turn") as websocket:
            websocket.send_text(
                json.dumps(
                    {
                        "type": "config",
                        "input_mode": "text",
                        "text": "I love dinosaurs, tell me a story!",
                    }
                )
            )
            messages = _receive_until_done(websocket)

        manager = app.state.memory_manager
        assert _wait_for(lambda: len(manager.list()) == 2)

    types = [m["type"] for m in messages if isinstance(m, dict)]
    assert types[0] == "transcript" and types[-1] == "tts_done"
    kinds = sorted(memory.kind for memory in manager.list())
    assert kinds == ["episode", "preference"]
    retain_prompt = providers.memory_llm.messages[-1]["content"]
    assert "I love dinosaurs, tell me a story!" in retain_prompt
    assert "DORA replied: Hello my friend. How are you today?" in retain_prompt


def test_memory_control_turn_skips_model_retain(tmp_path: Path) -> None:
    providers = FakeProviders(memory_replies=[_RETAIN_REPLY])
    app = create_app(settings=_settings(tmp_path), providers=providers)

    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        websocket.send_text(
            json.dumps(
                {
                    "type": "config",
                    "input_mode": "text",
                    "text": "I love dinosaurs. Do not remember this.",
                }
            )
        )
        _receive_until_done(websocket)
        _wait_for(lambda: bool(providers.memory_llm.messages), timeout=0.3)

    assert providers.memory_llm.messages == []
    assert app.state.memory_manager.list() == []


def test_image_turn_never_shares_reply_with_retain(tmp_path: Path) -> None:
    providers = FakeProviders(memory_replies=['{"memories": []}'])
    app = create_app(settings=_settings(tmp_path), providers=providers)

    with TestClient(app) as client:
        with client.websocket_connect("/ws/turn") as websocket:
            websocket.send_text(
                json.dumps(
                    {
                        "type": "config",
                        "input_mode": "text",
                        "text": "What do you think of my drawing here?",
                        "attachments": [
                            {
                                "mime_type": "image/jpeg",
                                "data": _test_image_data(),
                                "source": "upload",
                                "captured_at": 1_700_000_000_000,
                            }
                        ],
                    }
                )
            )
            _receive_until_done(websocket)
        assert _wait_for(lambda: bool(providers.memory_llm.messages))

    prompt = providers.memory_llm.messages[-1]["content"]
    assert "What do you think of my drawing here?" in prompt
    assert "DORA replied" not in prompt
    assert "test scene" not in prompt


def _frame_response(request_id: str) -> str:
    return json.dumps(
        {
            "type": "vision_response",
            "request_id": request_id,
            "images": [
                {
                    "id": "frame-1",
                    "mime_type": "image/jpeg",
                    "data": _test_image_data(),
                    "source": "camera",
                    "captured_at": 1_700_000_000,
                }
            ],
        }
    )


def test_model_can_ask_to_look_before_answering(tmp_path: Path) -> None:
    # The rules leave "is this a ..." to the model, which asks to look.
    providers = FakeProviders(deltas=["[[LO", "OK]]"])
    providers.vision.response = "That looks like a plastic toy bone."
    app = create_app(settings=_settings(tmp_path), providers=providers)

    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        websocket.send_text(
            json.dumps(
                {
                    "type": "config",
                    "input_mode": "text",
                    "text": "Is this a real dinosaur bone?",
                    "camera_mode": "ready",
                }
            )
        )
        assert websocket.receive_json()["type"] == "transcript"
        request = websocket.receive_json()
        assert request["type"] == "vision_request"
        assert request["prefer_recent"] is False
        websocket.send_text(_frame_response(request["request_id"]))
        messages = _receive_until_done(websocket)

    events = [m for m in messages if isinstance(m, dict)]
    deltas = "".join(m["delta"] for m in events if m["type"] == "text_delta")
    text_done = next(m for m in events if m["type"] == "text_done")
    assert "[[LOOK]]" not in deltas
    assert deltas == "That looks like a plastic toy bone."
    assert text_done["model_used"] == "fake-vision"
    assert text_done["behavior_mode"] == "perception"
    assert "perception" in text_done["active_capabilities"]
    # The model saw the "you may ask to look" guidance; the vision call did not.
    assert any("[[LOOK]]" in str(m["content"]) for m in providers.llm.messages)
    vision_messages = providers.vision.requests[0][0]
    assert not any("[[LOOK]]" in str(m.get("content")) for m in vision_messages)
    assert vision_messages[-1]["content"] == "Is this a real dinosaur bone?"
    assert all("[[LOOK]]" not in text for text in providers.tts.texts)


def test_model_look_request_without_frame_returns_error(tmp_path: Path) -> None:
    providers = FakeProviders(deltas=["[[LOOK]]"])
    app = create_app(settings=_settings(tmp_path), providers=providers)

    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        websocket.send_text(
            json.dumps(
                {"type": "config", "input_mode": "text", "text": "Is it pretty?"}
            )
        )
        assert websocket.receive_json()["type"] == "transcript"
        request = websocket.receive_json()
        websocket.send_text(
            json.dumps(
                {
                    "type": "vision_response",
                    "request_id": request["request_id"],
                    "unavailable_reason": "Người dùng đã bỏ qua yêu cầu hình ảnh.",
                }
            )
        )
        error = websocket.receive_json()

    assert error["type"] == "error"
    assert "bỏ qua" in error["message"]
    assert providers.vision.requests == []


def test_follow_up_reuses_recent_frame_reported_by_browser(tmp_path: Path) -> None:
    providers = FakeProviders()
    app = create_app(settings=_settings(tmp_path), providers=providers)

    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        websocket.send_text(
            json.dumps(
                {
                    "type": "config",
                    "input_mode": "text",
                    "text": "What color is it?",
                    "camera_mode": "ready",
                    "recent_visual_age_ms": 15_000,
                }
            )
        )
        assert websocket.receive_json()["type"] == "transcript"
        request = websocket.receive_json()

    assert request["type"] == "vision_request"
    assert request["prefer_recent"] is True


def test_safety_turn_never_offers_look(tmp_path: Path) -> None:
    providers = FakeProviders()
    app = create_app(settings=_settings(tmp_path), providers=providers)

    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        websocket.send_text(
            json.dumps(
                {
                    "type": "config",
                    "input_mode": "text",
                    "text": "I am in danger and scared",
                }
            )
        )
        _receive_until_done(websocket)

    assert not any("[[LOOK]]" in str(m["content"]) for m in providers.llm.messages)


def test_voice_turn_can_search_the_web_through_mcp_workflow(tmp_path: Path) -> None:
    from tests.fakes import FakeToolClient, FakeToolLLM
    from tutor.ports.tools import ToolCall

    providers = FakeProviders()
    providers.llm = FakeToolLLM(
        [
            [ToolCall("c1", "web_search", '{"query": "Artemis II launch"}')],
            ["Artemis II launched in April. ", "Want to know who flew?"],
        ]
    )
    search = FakeToolClient(result="Artemis II crew launched April 1 (nasa.gov).")
    providers.tools = [search]
    app = create_app(settings=_settings(tmp_path), providers=providers)

    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        client.portal.call(app.state.tool_agent.start)
        assert client.get("/api/health").json()["tools"] == ["web_search"]
        websocket.send_json(
            {
                "type": "config",
                "input_mode": "text",
                "text": "When did Artemis II launch?",
            }
        )
        messages = _receive_until_done(websocket)

    events = [m for m in messages if isinstance(m, dict)]
    kinds = [m["type"] for m in events]
    assert kinds[0] == "transcript"
    assert kinds.index("tts_start") < kinds.index("text_done") < kinds.index("tts_done")
    deltas = "".join(m["delta"] for m in events if m["type"] == "text_delta")
    done = next(m for m in events if m["type"] == "text_done")
    assert deltas == done["reply"]
    assert done["reply"] == (
        "Let me look that up. Artemis II launched in April. Want to know who flew?"
    )
    # Raw tool output never reaches the child directly.
    assert "nasa.gov" not in done["reply"]
    assert search.calls == [("search", {"q": "Artemis II launch", "num_results": 5})]
    assert any(isinstance(m, bytes) for m in messages)
    guidance = providers.llm.calls[0]["messages"]
    assert any("You can run these tools: web_search" in str(m) for m in guidance)


def test_safety_turn_never_offers_tools(tmp_path: Path) -> None:
    from tests.fakes import FakeToolClient, FakeToolLLM

    providers = FakeProviders(deltas=("You are safe with me. ", "Find a grown-up."))
    providers.llm = FakeToolLLM([["unused"]])
    providers.llm.deltas = ("You are safe with me. ", "Find a grown-up.")
    providers.tools = [FakeToolClient()]
    app = create_app(settings=_settings(tmp_path), providers=providers)

    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        client.portal.call(app.state.tool_agent.start)
        websocket.send_json(
            {
                "type": "config",
                "input_mode": "text",
                "text": "I am in danger and scared",
            }
        )
        messages = _receive_until_done(websocket)

    done = next(m for m in messages if isinstance(m, dict) and m["type"] == "text_done")
    assert done["reply"] == "You are safe with me. Find a grown-up."
    assert providers.llm.calls == []
    assert providers.tools[0].calls == []
