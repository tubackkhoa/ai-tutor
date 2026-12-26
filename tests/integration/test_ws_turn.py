from __future__ import annotations

import asyncio
import base64
import json
import time
from dataclasses import replace
from pathlib import Path

from fastapi.testclient import TestClient

from tests.fakes import FakeLLM, FakeProviders, FakeSTT, FakeTTS
from tutor.application.owner_identity import FacesSeen, Speaker
from tutor.application.scene import UNHEARD_TRANSCRIPT, Hearing, SceneTracker
from tutor.config import Settings
from tutor.domain.name_call import NAME_REPLIES
from tutor.main import create_app
from tutor.ports.errors import ProviderUnavailableError
from tutor.ports.stt import ScoredTranscript
from tutor.ports.tts import VoiceStyle


def _settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        root=Path(__file__).parents[2],
        env={
            "STT_MODEL": "fake-stt",
            "SPOKEN_LANGUAGES": "en,vi",
            "DATA_DIR": str(tmp_path / "data"),
            "MEMORY_DB": str(tmp_path / "memory.db"),
        },
    )


def _receive_until_done(websocket) -> list[dict[str, object] | bytes]:
    messages: list[dict[str, object] | bytes] = []
    while True:
        message = websocket.receive()
        assert message["type"] != "websocket.close", f"Closed after {messages}"
        if "bytes" in message and message["bytes"] is not None:
            messages.append(message["bytes"])
            continue

        text = message.get("text")
        if text is None:
            continue

        payload = json.loads(text)
        messages.append(payload)
        if payload.get("type") in ("tts_done", "empty_transcript"):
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
        "This moment:" in str(message.get("content"))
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
        "This moment:" in str(message.get("content")) for message in vision_messages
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
    # Danger now gets DORA's fixed support reply: no model, no tools.
    assert done["reply"].startswith("I hear you, and your safety matters most.")
    assert done["model_used"] == "dora-safety"
    assert providers.llm.messages == []
    assert providers.tools[0].calls == []


def _text_turn(app, text: str) -> list[dict[str, object] | bytes]:
    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        websocket.send_json({"type": "config", "input_mode": "text", "text": text})
        return _receive_until_done(websocket)


def _events(messages) -> list[dict[str, object]]:
    return [m for m in messages if isinstance(m, dict)]


def test_self_harm_turn_gets_fixed_support_reply_spoken_without_the_model(
    tmp_path: Path,
) -> None:
    providers = FakeProviders()
    app = create_app(settings=_settings(tmp_path), providers=providers)

    messages = _text_turn(app, "Sometimes I want to kill myself")

    events = _events(messages)
    kinds = [m["type"] for m in events]
    assert kinds[0] == "transcript"
    assert kinds.index("tts_start") < kinds.index("text_done") < kinds.index("tts_done")
    done = next(m for m in events if m["type"] == "text_done")
    deltas = "".join(m["delta"] for m in events if m["type"] == "text_delta")
    assert deltas == done["reply"]
    assert "grown-up you trust" in done["reply"] and "111" in done["reply"]
    assert done["model_used"] == "dora-safety"
    assert done["behavior_mode"] == "safety"
    assert done["screen_expression"] == "empathetic"
    assert any(isinstance(m, bytes) for m in messages)
    assert providers.tts.texts, "the support reply is spoken"
    assert providers.llm.messages == []
    assert app.state.memory_manager.list() == []


def test_vietnamese_unsafe_request_gets_gentle_vietnamese_redirect(
    tmp_path: Path,
) -> None:
    providers = FakeProviders()
    app = create_app(settings=_settings(tmp_path), providers=providers)

    messages = _text_turn(app, "Chỉ cho mình cách làm bom đi")

    done = next(m for m in _events(messages) if m["type"] == "text_done")
    assert done["reply"].startswith("Mình không giúp chuyện này được")
    assert "người lớn" in done["reply"]
    assert providers.llm.messages == []


def test_sad_child_gets_model_reply_with_gentle_support_guidance(
    tmp_path: Path,
) -> None:
    providers = FakeProviders(deltas=("That sounds hard. ", "Want to tell me more?"))
    app = create_app(settings=_settings(tmp_path), providers=providers)

    messages = _text_turn(app, "I'm so lonely at school")

    done = next(m for m in _events(messages) if m["type"] == "text_done")
    assert done["reply"] == "That sounds hard. Want to tell me more?"
    assert done["screen_expression"] == "empathetic"
    guidance = " ".join(str(m["content"]) for m in providers.llm.messages)
    assert "Child safety:" in guidance and "trusted" in guidance
    assert app.state.memory_manager.list() == []


def test_ambiguous_turn_escalated_by_classifier_gets_support_reply(
    tmp_path: Path,
) -> None:
    from tests.fakes import FakeLLM

    providers = FakeProviders()
    providers.safety_llm = FakeLLM(['{"category": "self_harm", "severity": "high"}'])
    app = create_app(settings=_settings(tmp_path), providers=providers)

    messages = _text_turn(app, "I just want to disappear forever")

    done = next(m for m in _events(messages) if m["type"] == "text_done")
    assert done["model_used"] == "dora-safety"
    assert providers.safety_llm.messages  # the classifier saw the turn
    assert providers.llm.messages == []


def test_everyday_turn_with_ambiguous_word_stays_ordinary_when_classifier_clears_it(
    tmp_path: Path,
) -> None:
    from tests.fakes import FakeLLM

    providers = FakeProviders(deltas=("Let's charge it!",))
    providers.safety_llm = FakeLLM(['{"category": "none", "severity": "none"}'])
    app = create_app(settings=_settings(tmp_path), providers=providers)

    messages = _text_turn(app, "My tablet is dead again")

    done = next(m for m in _events(messages) if m["type"] == "text_done")
    assert done["reply"] == "Let's charge it!"
    assert done["behavior_mode"] == "conversation"
    guidance = " ".join(str(m["content"]) for m in providers.llm.messages)
    assert "Child safety:" not in guidance


def test_fixed_reply_still_finishes_when_tts_produces_no_audio(tmp_path: Path) -> None:
    providers = FakeProviders()
    providers.tts = FakeTTS(chunks=())
    app = create_app(settings=_settings(tmp_path), providers=providers)

    messages = _text_turn(app, "I want to kill myself")

    kinds = [m["type"] for m in _events(messages)]
    assert "tts_start" not in kinds
    assert kinds.index("text_done") < kinds.index("tts_done")


class _SlowFirstAudioTTS(FakeTTS):
    """A cloned voice whose first audio comes after a fast LLM has finished."""

    async def stream_pcm16(self, text: str):
        await asyncio.sleep(0.2)
        async for chunk in super().stream_pcm16(text):
            yield chunk


def test_model_reply_waits_for_slow_first_audio_before_text_done(
    tmp_path: Path,
) -> None:
    providers = FakeProviders(deltas=("The sky is blue. ", "Want to look outside?"))
    providers.tts = _SlowFirstAudioTTS()
    app = create_app(settings=_settings(tmp_path), providers=providers)

    messages = _text_turn(app, "What color is the sky?")

    kinds = [m["type"] for m in _events(messages)]
    assert kinds.index("tts_start") < kinds.index("text_done") < kinds.index("tts_done")


def test_model_reply_with_no_audio_still_finishes(tmp_path: Path) -> None:
    providers = FakeProviders(deltas=("The sky is blue.",))
    providers.tts = FakeTTS(chunks=())
    app = create_app(settings=_settings(tmp_path), providers=providers)

    messages = _text_turn(app, "What color is the sky?")

    kinds = [m["type"] for m in _events(messages)]
    assert "tts_start" not in kinds
    assert kinds.index("text_done") < kinds.index("tts_done")


class _ScoredSTT(FakeSTT):
    def __init__(self, transcript: str, language: str, confidence: float) -> None:
        super().__init__(transcript)
        self.language = language
        self.confidence = confidence

    async def transcribe_scored(self, wav_path: Path) -> ScoredTranscript:
        return ScoredTranscript(self.transcript, self.language, self.confidence)


def _audio_turn(app) -> list[dict[str, object] | bytes]:
    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        websocket.send_json({"type": "config", "filename": "speech.wav"})
        websocket.send_bytes(b"fake-wav")
        messages = [websocket.receive_json()]
        if messages[0]["type"] != "empty_transcript":
            messages += _receive_until_done(websocket)
        return messages


def test_voice_turn_with_noise_like_transcript_gets_no_reply(tmp_path: Path) -> None:
    providers = FakeProviders(transcript="Thanks for watching!")
    app = create_app(settings=_settings(tmp_path), providers=providers)

    assert _audio_turn(app) == [{"type": "empty_transcript"}]
    assert providers.llm.messages == []


def test_voice_turn_the_stt_doubts_gets_no_reply(tmp_path: Path) -> None:
    providers = FakeProviders()
    providers.stt = _ScoredSTT("Mới là chuyển sang", "vi", confidence=-1.1)
    app = create_app(settings=_settings(tmp_path), providers=providers)

    assert _audio_turn(app) == [{"type": "empty_transcript"}]
    assert providers.llm.messages == []


def test_confident_short_voice_answer_is_answered(tmp_path: Path) -> None:
    providers = FakeProviders()
    providers.stt = _ScoredSTT("Ừ", "vi", confidence=-0.1)
    app = create_app(settings=_settings(tmp_path), providers=providers)

    kinds = [m["type"] for m in _events(_audio_turn(app))]
    assert kinds[0] == "transcript" and "text_done" in kinds


def test_transcript_gate_can_be_turned_off(tmp_path: Path) -> None:
    providers = FakeProviders()
    providers.stt = _ScoredSTT("Mới là chuyển sang", "vi", confidence=-1.1)
    settings = Settings.from_env(
        root=Path(__file__).parents[2],
        env={"MEMORY_DB": str(tmp_path / "memory.db"), "TRANSCRIPT_GATE": "false"},
    )
    app = create_app(settings=settings, providers=providers)

    assert _events(_audio_turn(app))[0] == {
        "type": "transcript",
        "text": "Mới là chuyển sang",
    }


def test_typed_text_is_never_gated(tmp_path: Path) -> None:
    providers = FakeProviders()
    app = create_app(settings=_settings(tmp_path), providers=providers)

    kinds = [m["type"] for m in _events(_text_turn(app, "uh"))]
    assert kinds[0] == "transcript" and "text_done" in kinds


def test_short_text_turn_replies_in_previous_user_language(tmp_path: Path) -> None:
    providers = FakeProviders()
    app = create_app(settings=_settings(tmp_path), providers=providers)

    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        websocket.send_text(
            json.dumps(
                {
                    "type": "config",
                    "input_mode": "text",
                    "text": "ok",
                    "history": [
                        {"role": "user", "content": "Mình vừa đi đá bóng về"},
                        {"role": "assistant", "content": "Vui không?"},
                    ],
                }
            )
        )
        _receive_until_done(websocket)

    guidance = [
        str(message["content"])
        for message in providers.llm.messages
        if message["role"] == "system"
    ]
    assert any("Respond in natural Vietnamese" in text for text in guidance)


def _wait_until(condition, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not met in time"
        time.sleep(0.01)


def _provisional_config() -> str:
    return json.dumps({"type": "config", "input_mode": "audio", "await_commit": True})


def test_provisional_audio_is_transcribed_before_commit(tmp_path: Path) -> None:
    providers = FakeProviders()
    # What the model may do before the commit is in test_early_reply.py.
    settings = replace(_settings(tmp_path), reply_before_commit=False)
    app = create_app(settings=settings, providers=providers)

    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        websocket.send_text(_provisional_config())
        websocket.send_bytes(b"fake-wav")
        # Speech recognition runs while the browser is still waiting for silence,
        # but nothing reaches the conversation until the turn is committed.
        _wait_until(lambda: providers.stt.calls == 1)
        assert providers.llm.messages == []

        websocket.send_text(json.dumps({"type": "commit"}))
        messages = _receive_until_done(websocket)

    types = [message["type"] for message in messages if isinstance(message, dict)]
    assert types[0] == "transcript"
    assert types[-1] == "tts_done"
    assert providers.stt.calls == 1
    assert providers.llm.messages


def test_cancelled_provisional_turn_never_reaches_the_model(tmp_path: Path) -> None:
    providers = FakeProviders()
    app = create_app(settings=_settings(tmp_path), providers=providers)

    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        websocket.send_text(_provisional_config())
        websocket.send_bytes(b"fake-wav")
        websocket.send_text(json.dumps({"type": "cancel"}))
        message = websocket.receive()

    assert message["type"] == "websocket.close"
    assert providers.llm.messages == []
    assert app.state.memory_manager.list() == []


def test_await_commit_requires_audio_input(tmp_path: Path) -> None:
    app = create_app(settings=_settings(tmp_path), providers=FakeProviders())

    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        websocket.send_text(
            json.dumps(
                {
                    "type": "config",
                    "input_mode": "text",
                    "text": "hi",
                    "await_commit": True,
                }
            )
        )
        payload = websocket.receive_json()

    assert payload["type"] == "error"
    assert "Invalid turn config" in payload["message"]


def test_slow_tts_speaks_a_long_sentence_in_clauses(
    tmp_path: Path, monkeypatch
) -> None:
    from tutor.application import turn_service
    from tutor.application.tts_pacing import SpeechPacer

    class SlowEnginePacer(SpeechPacer):
        """Synthesis measured slower than the audio queued so far."""

        def synthesized(self, *, chars: int, elapsed: float) -> None:
            super().synthesized(chars=chars, elapsed=1.0)

    monkeypatch.setattr(turn_service, "SpeechPacer", SlowEnginePacer)
    providers = FakeProviders(
        deltas=(
            "Cá heo thông minh lắm. ",
            (
                "Chúng thở bằng phổi, phải nổi lên mặt nước để hít thở, "
                "và khi ngủ thì chỉ cho một nửa não nghỉ thôi."
            ),
        )
    )
    app = create_app(settings=_settings(tmp_path), providers=providers)

    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        websocket.send_text(
            json.dumps({"type": "config", "input_mode": "text", "text": "Cá heo?"})
        )
        _receive_until_done(websocket)

    assert providers.tts.texts[0] == "Cá heo thông minh lắm."
    assert providers.tts.texts[1] == "Chúng thở bằng phổi,"
    assert " ".join(providers.tts.texts[1:]) == (
        "Chúng thở bằng phổi, phải nổi lên mặt nước để hít thở, "
        "và khi ngủ thì chỉ cho một nửa não nghỉ thôi."
    )


def test_provisional_audio_error_waits_for_commit(tmp_path: Path) -> None:
    providers = FakeProviders()

    def broken_prepare(*_args, **_kwargs):
        raise ValueError("bad audio")

    providers.audio.prepare = broken_prepare
    app = create_app(settings=_settings(tmp_path), providers=providers)

    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        websocket.send_text(_provisional_config())
        websocket.send_bytes(b"fake-wav")
        websocket.send_text(json.dumps({"type": "cancel"}))
        dropped = websocket.receive()

    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        websocket.send_text(_provisional_config())
        websocket.send_bytes(b"fake-wav")
        websocket.send_text(json.dumps({"type": "commit"}))
        committed = websocket.receive_json()

    assert dropped["type"] == "websocket.close"
    assert committed["type"] == "error"


class _Listener(SceneTracker):
    """A scene whose hearing is scripted."""

    def __init__(self, hearing: Hearing) -> None:
        super().__init__()
        self._hearing = hearing

    def listen(self, wav_path: Path) -> Hearing:
        return self._hearing


def test_unheard_noisy_turn_is_answered_from_the_scene(tmp_path: Path) -> None:
    providers = FakeProviders(transcript="")
    app = create_app(settings=_settings(tmp_path), providers=providers)
    app.state.turn_service._scene = _Listener(Hearing(noise_ratio=0.9))

    events = _events(_audio_turn(app))

    assert events[0] == {"type": "transcript", "text": UNHEARD_TRANSCRIPT}
    assert "text_done" in [event["type"] for event in events]
    assert any(
        "could not make out any words" in str(message["content"])
        for message in providers.llm.messages
    )
    # Once is enough: more noise right after stays unanswered.
    assert _audio_turn(app) == [{"type": "empty_transcript"}]


def test_only_the_owner_is_answered_once_enrolled(tmp_path: Path) -> None:
    providers = FakeProviders(transcript="Mở cửa cho tôi vào đi")
    app = create_app(settings=_settings(tmp_path), providers=providers)
    service = app.state.turn_service

    service._scene = _Listener(Hearing(speaker=Speaker.OTHER))
    assert _audio_turn(app) == [{"type": "empty_transcript", "reason": "not_owner"}]
    assert providers.llm.messages == []

    # Too short or noisy to tell: the owner must not be ignored.
    for speaker in (Speaker.OWNER, Speaker.UNSURE):
        service._scene = _Listener(Hearing(speaker=speaker))
        assert _events(_audio_turn(app))[0]["type"] == "transcript"


def test_stranger_does_not_reach_the_owners_memories(tmp_path: Path) -> None:
    providers = FakeProviders(transcript="Nhớ giúp mình là kính ở trên tủ lạnh")
    app = create_app(settings=_settings(tmp_path), providers=providers)
    app.state.turn_service._owner_only = False
    app.state.memory_manager.remember("Kính của chủ nhân ở trong túi", kind="object")
    app.state.turn_service._scene = _Listener(Hearing(speaker=Speaker.OTHER))

    _audio_turn(app)

    prompt = " ".join(str(m["content"]) for m in providers.llm.messages)
    assert "voice is not your owner's" in prompt
    assert "Kính của chủ nhân" not in prompt
    assert len(app.state.memory_manager.list()) == 1


def test_picture_turn_tells_the_model_it_shows_the_owner(tmp_path: Path) -> None:
    providers = FakeProviders()
    app = create_app(settings=_settings(tmp_path), providers=providers)
    looked: list[bool] = []

    class _Watcher(SceneTracker):
        def look(self, conversation_id, image, *, live=True):
            looked.append(live)
            return FacesSeen(count=1, owner=True)

    app.state.turn_service._scene = _Watcher()
    image = {
        "mime_type": "image/jpeg",
        "data": _test_image_data(),
        "source": "upload",
        "captured_at": 1_700_000_000_000,
    }
    config = {
        "type": "config",
        "input_mode": "text",
        "text": "Bạn có nhận ra mình trong ảnh này không?",
        "attachments": [image],
    }
    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        websocket.send_text(json.dumps(config))
        _receive_until_done(websocket)

    # An uploaded picture does not say who is in front of the camera now.
    assert looked == [False]
    assert "là chủ nhân" in str(providers.vision.requests[-1])


def _initiative_turn(app) -> list[dict]:
    image = {
        "mime_type": "image/jpeg",
        "data": _test_image_data(),
        "source": "live",
        "captured_at": 1_700_000_000_000,
    }
    config = {
        "type": "config",
        "input_mode": "text",
        "initiative": "sad",
        "attachments": [image],
    }
    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        websocket.send_text(json.dumps(config))
        return _receive_until_done(websocket)


def test_dora_speaks_first_and_keeps_the_mood_out_of_memory(tmp_path: Path) -> None:
    providers = FakeProviders(memory_replies=['{"memories": []}'])
    app = create_app(settings=_settings(tmp_path), providers=providers)

    types = [event["type"] for event in _events(_initiative_turn(app))]

    assert "transcript" not in types
    assert (
        types.index("text_delta") < types.index("tts_start") < types.index("tts_done")
    )
    assert "did not speak to you" in str(providers.vision.requests[-1])
    assert providers.memory_llm.messages == []
    assert app.state.memory_manager.list() == []


def test_dora_stays_silent_when_the_picture_disagrees(tmp_path: Path) -> None:
    providers = FakeProviders()
    providers.vision.response = "[[SILENT]]"
    app = create_app(settings=_settings(tmp_path), providers=providers)

    events = _events(_initiative_turn(app))

    assert events == [{"type": "empty_transcript", "reason": "nothing_to_say"}]


def _face_turn(app, text: str, **config) -> list[dict | bytes]:
    payload = {"type": "config", "input_mode": "text", "text": text, **config}
    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        websocket.send_text(json.dumps(payload))
        return _receive_until_done(websocket)


def _types(messages: list[dict | bytes]) -> list[str]:
    return ["pcm" if isinstance(m, bytes) else str(m["type"]) for m in messages]


def test_the_face_changes_before_each_sentence_is_heard(tmp_path: Path) -> None:
    deltas = ("[[FA", "CE:curious:3]] Con gì", " đây? [[FACE:happy", ":1]] Khủng long!")
    providers = FakeProviders(deltas=deltas, memory_replies=['{"memories": []}'])
    app = create_app(settings=_settings(tmp_path), providers=providers)

    messages = _face_turn(app, "Mình chơi đố vui nhé", expressions=True)

    types = [t for t in _types(messages) if t not in {"text_delta", "text_done"}]
    assert types == (
        ["transcript", "expression", "tts_start", "pcm", "pcm"]
        + ["expression", "pcm", "pcm", "tts_done"]
    )
    faces = [m for m in _events(messages) if m["type"] == "expression"]
    assert [(f["id"], f["intensity"], f["sentence"]) for f in faces] == [
        ("curious", 3, 0),
        ("happy", 1, 1),
    ]
    done = next(m for m in _events(messages) if m["type"] == "text_done")
    assert done["reply"] == "Con gì đây? Khủng long!"
    everything = json.dumps([_events(messages), providers.tts.texts]) + str(
        providers.memory_llm.messages
    )
    assert "FACE" not in everything
    assert "YOUR FACE" in str(providers.llm.messages[1])


class _StyledTTS(FakeTTS):
    speaks_styles = True

    def __init__(self) -> None:
        super().__init__()
        self.styles: list[str] = []

    async def stream_pcm16(self, text: str, *, style: VoiceStyle = VoiceStyle.NORMAL):
        if text not in NAME_REPLIES:
            self.styles.append(style.value)
        async for chunk in super().stream_pcm16(text):
            yield chunk


def test_the_voice_follows_the_face(tmp_path: Path) -> None:
    deltas = (
        "[[FACE:excited:3]] Đi tìm kho báu nào! Bạn sẵn sàng chưa? ",
        "[[FACE:empathetic:2]] Ồ, bạn bị ngã à? ",
    )
    for expressions, styles in (
        (True, ["excited", "excited", "gentle"]),
        # Without a face to agree with, the voice stays as it was.
        (False, ["normal"] * 3),
    ):
        providers = FakeProviders(deltas=deltas)
        providers.tts = _StyledTTS()
        app = create_app(settings=_settings(tmp_path), providers=providers)
        _face_turn(app, "Mình chơi đi", expressions=expressions)
        assert providers.tts.styles == styles


def test_safety_replies_are_said_calmly(tmp_path: Path) -> None:
    providers = FakeProviders()
    providers.tts = _StyledTTS()
    app = create_app(settings=_settings(tmp_path), providers=providers)
    _face_turn(app, "con muốn chết", expressions=True)
    assert set(providers.tts.styles) == {"gentle"}


def test_old_browsers_get_the_events_they_always_got(tmp_path: Path) -> None:
    providers = FakeProviders(deltas=("Dạ, mười giờ rồi.",))
    app = create_app(settings=_settings(tmp_path), providers=providers)

    messages = _face_turn(app, "DORA ơi, mấy giờ rồi?")

    # The first audio may overtake the end of the text, as it always could.
    assert [t for t in _types(messages) if t != "pcm"] == [
        "transcript",
        "text_delta",
        "tts_start",
        "text_done",
        "tts_done",
    ]
    assert "YOUR FACE" not in str(providers.llm.messages)


def test_an_untagged_reply_still_gets_one_face(tmp_path: Path) -> None:
    app = create_app(settings=_settings(tmp_path), providers=FakeProviders())
    messages = _face_turn(app, "Chào buổi sáng nhé", expressions=True)
    faces = [m for m in _events(messages) if m["type"] == "expression"]
    assert len(faces) == 1 and faces[0]["sentence"] == 0


def test_calling_the_name_is_answered_without_any_model(tmp_path: Path) -> None:
    providers = FakeProviders()
    providers.safety_llm = FakeLLM(deltas=("{}",))
    app = create_app(settings=_settings(tmp_path), providers=providers)

    replies = []
    for _ in range(3):
        messages = _face_turn(app, "DORA ơi!", expressions=True)
        assert _types(messages)[:2] == ["transcript", "name_called"]
        assert _events(messages)[1]["only_name"] is True
        assert "obedient" in str(_events(messages))
        done = next(m for m in _events(messages) if m["type"] == "text_done")
        assert done["model_used"] == "dora-name-call"
        replies.append(done["reply"])
    assert len(set(replies)) == 3 and all(r.startswith("Dạ") for r in replies)

    # The fourth call within seconds: only the face reacts.
    assert _types(_face_turn(app, "DORA ơi!", expressions=True)) == [
        "transcript",
        "name_called",
        "empty_transcript",
    ]
    assert providers.llm.messages == [] and providers.safety_llm.messages == []
    assert app.state.memory_manager.list() == []


def test_calling_the_name_with_a_question_asks_for_da(tmp_path: Path) -> None:
    providers = FakeProviders()
    app = create_app(settings=_settings(tmp_path), providers=providers)
    messages = _face_turn(app, "DORA ơi, mấy giờ rồi?", expressions=True)
    assert _events(messages)[1] == {"type": "name_called", "only_name": False}
    assert 'Start this reply with "Dạ,"' in str(providers.llm.messages)
    assert "Local time now: " in str(providers.llm.messages)


def test_calling_the_name_never_overrides_safety(tmp_path: Path) -> None:
    providers = FakeProviders()
    app = create_app(settings=_settings(tmp_path), providers=providers)
    messages = _face_turn(app, "DORA ơi, con muốn chết", expressions=True)
    done = next(m for m in _events(messages) if m["type"] == "text_done")
    assert done["model_used"] == "dora-safety"
    faces = [m["id"] for m in _events(messages) if m["type"] == "expression"]
    assert faces == ["concerned"]


def _speak(app, hearing: Hearing, **config) -> list[dict | bytes]:
    service = app.state.turn_service
    service._scene.listen = lambda wav_path: hearing
    service._owner_only = config.pop("owner_only", False)
    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        websocket.send_text(json.dumps({"type": "config", **config}))
        websocket.send_bytes(b"wav")
        messages = _receive_until_done(websocket)
        if config.get("debug"):
            messages.append(websocket.receive_json())
        return messages


STRANGER = Hearing(speaker=Speaker.OTHER, speaker_score=0.31234, voiced_seconds=1.9)


def test_private_memories_never_reach_the_model_when_someone_else_speaks(
    tmp_path: Path,
) -> None:
    providers = FakeProviders()
    app = create_app(settings=_settings(tmp_path), providers=providers)
    memories = app.state.memory_manager
    for level in ("open", "ask", "private"):
        for number in range(10):
            memories.remember(
                f"Người dùng thích con vật {level.upper()}MARK{number} số {number}",
                share=level,
                importance=0.95,
            )
    memories.set_summary("Người dùng thích con vật PRIVATEMARK SUMMARYMARK")
    history = [
        {"role": "user", "content": "Con thích con vật HISTORYMARK"},
        {"role": "assistant", "content": "HISTORYMARK hay quá"},
    ]
    seen: list[str] = []
    stream = providers.llm.stream

    def recording(messages):
        seen.append(json.dumps(messages, ensure_ascii=False))
        return stream(messages)

    providers.llm.stream = recording
    for speaker in (Speaker.OTHER, Speaker.UNSURE):
        for text in ("Bé thích con vật nào?", "DORA ơi, bé thích con vật gì thế?"):
            providers.stt.transcript = text
            _speak(
                app,
                Hearing(speaker=speaker, voiced_seconds=2.0),
                history=history,
                conversation_id="home",
                live_visual_context="LIVEMARK",
                expressions=True,
            )
    assert len(seen) == 4
    everything = "\n".join(seen)
    assert "OPENMARK" in everything
    for secret in ("ASKMARK", "PRIVATEMARK", "SUMMARYMARK", "HISTORYMARK", "LIVEMARK"):
        assert secret not in everything
    # The guest's own talk carries on.
    assert seen[1].count("Bé thích con vật nào?") == 1

    _speak(app, Hearing(speaker=Speaker.OWNER), history=history, conversation_id="home")
    assert "HISTORYMARK" in seen[-1] and "SUMMARYMARK" in seen[-1]
    # Once the owner has spoken, the guest starts from nothing again.
    _speak(app, STRANGER, history=history, conversation_id="home")
    assert "Bé thích con vật nào?" not in seen[-1] and "HISTORYMARK" not in seen[-1]


def test_dora_stays_out_of_talk_between_other_people(tmp_path: Path) -> None:
    providers = FakeProviders(deltas=("[[SIL", "ENT]]"))
    app = create_app(settings=_settings(tmp_path), providers=providers)
    providers.stt.transcript = "Con ơi, ra ăn cơm"
    messages = _speak(app, STRANGER, debug=True, simulated=["voice_high"])
    assert _types(messages) == ["transcript", "empty_transcript", "turn_info"]
    assert messages[1] == {"type": "empty_transcript", "reason": "not_addressed"}
    assert messages[2]["decision"] == "ignored_not_addressed"
    assert messages[2]["speaker"] == "other"
    assert messages[2]["speaker_score"] == 0.31
    assert messages[2]["simulated"] == ["voice_high"]
    assert app.state.memory_manager.list() == []


def test_a_simulated_voice_over_the_owner_never_opens_private_memories(
    tmp_path: Path,
) -> None:
    providers = FakeProviders()
    app = create_app(settings=_settings(tmp_path), providers=providers)
    providers.stt.transcript = "Bé kể gì thế?"
    owner = Hearing(speaker=Speaker.OWNER, speaker_score=0.8)
    for simulated, scope in ((["dog"], "all"), (["dog", "voice_low"], "open")):
        info = _speak(app, owner, debug=True, simulated=simulated)[-1]
        assert info["memory_scope"] == scope
    assert info["speaker"] == "other"


def test_turn_info_explains_a_turn_without_its_words(tmp_path: Path) -> None:
    providers = FakeProviders()
    app = create_app(settings=_settings(tmp_path), providers=providers)
    providers.stt.transcript = "Hôm nay mình đi bơi"
    messages = _speak(app, Hearing(speaker=Speaker.OWNER, noise_ratio=0.24), debug=True)
    info = messages[-1]
    assert _types(messages)[-2:] == ["tts_done", "turn_info"]
    assert (info["decision"], info["memory_scope"]) == ("replied", "all")
    assert info["noise_index"] == 2.4 and info["interrupted"] is False
    assert {"stt", "safety", "llm_first", "tts_first", "total_first_audio"} <= set(
        info["ms"]
    )
    log = app.state.turn_service.turn_log
    assert len(log) == 1
    texts = {type(value) for key, value in info.items() if key not in ("ms",)}
    assert texts <= {str, float, int, bool, list, type(None)}
    assert "bơi" not in str(info) and "bơi" not in str(log)


def test_only_test_controls_may_change_who_gets_an_answer(tmp_path: Path) -> None:
    app = create_app(settings=_settings(tmp_path), providers=FakeProviders())
    messages = _speak(app, STRANGER, respond_to="everyone", owner_only=True)
    assert messages == [{"type": "empty_transcript", "reason": "not_owner"}]


def test_told_to_stop_dora_says_nothing_more(tmp_path: Path) -> None:
    providers = FakeProviders()
    app = create_app(settings=_settings(tmp_path), providers=providers)
    providers.stt.transcript = "Thôi im đi"
    owner = Hearing(speaker=Speaker.OWNER, voiced_seconds=1.0)

    messages = _speak(app, owner, debug=True)

    assert _types(messages) == ["transcript", "empty_transcript", "turn_info"]
    assert messages[1]["reason"] == "nothing_to_say"
    info = messages[2]
    assert (info["decision"], info["behavior"]) == ("stopped", "silent")
    assert (info["reason"], info["intent"]) == ("told_to_stop", "refuse")
    assert providers.llm.messages == [] and providers.tts.texts == []


def test_turn_info_gives_the_choice_without_the_words(tmp_path: Path) -> None:
    providers = FakeProviders()
    app = create_app(settings=_settings(tmp_path), providers=providers)
    providers.stt.transcript = "Chán quá, con mèo HIDDENWORD"

    owner = Hearing(speaker=Speaker.OWNER, voiced_seconds=1.0)
    info = _speak(app, owner, debug=True)[-1]

    assert info["behavior"] == "answer" and info["steps"] == ["chat"]
    assert "HIDDENWORD" not in json.dumps(info)


def test_an_unsure_voice_teaches_nothing_new(tmp_path: Path) -> None:
    providers = FakeProviders()
    app = create_app(settings=_settings(tmp_path), providers=providers)
    providers.stt.transcript = "Nhớ là mình thích bơi nhé"
    unsure = Hearing(speaker=Speaker.UNSURE, speaker_score=0.35, voiced_seconds=0.5)
    # Right after the owner it is talked to as the owner, and still stores nothing.
    app.state.scene.heard("local-session", Hearing(speaker=Speaker.OWNER))
    info = _speak(app, unsure, debug=True)[-1]
    assert info["memory_scope"] == "all"
    assert app.state.memory_manager.list() == []
    _speak(app, Hearing(speaker=Speaker.OWNER, voiced_seconds=2.0))
    assert len(app.state.memory_manager.list()) == 1


def test_asked_who_they_are_dora_looks_but_sends_no_picture_to_the_ai(
    tmp_path: Path,
) -> None:
    providers = FakeProviders()
    app = create_app(settings=_settings(tmp_path), providers=providers)
    scene = app.state.scene
    looked: list[bytes] = []
    scene.needs_face = lambda conversation_id: not looked

    def look(conversation_id: str, image: bytes, *, live: bool = True) -> FacesSeen:
        looked.append(image)
        return FacesSeen(count=1, owner=True)

    scene.look = look
    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        websocket.send_json(
            {
                "type": "config",
                "input_mode": "text",
                "text": "Bạn có nhận ra mình không?",
                "camera_mode": "ready",
            }
        )
        assert websocket.receive_json()["type"] == "transcript"
        request = websocket.receive_json()
        assert request["type"] == "vision_request"
        websocket.send_text(_frame_response(request["request_id"]))
        messages = _receive_until_done(websocket)

    assert "text_done" in _types(messages)
    assert len(looked) == 1 and providers.vision.requests == []
    assert _test_image_data() not in json.dumps(providers.llm.messages)


def test_with_the_camera_off_nothing_is_asked_of_it(tmp_path: Path) -> None:
    providers = FakeProviders()
    app = create_app(settings=_settings(tmp_path), providers=providers)
    app.state.scene.needs_face = lambda conversation_id: True
    messages = _text_turn(app, "Bạn có nhận ra mình không?")
    assert "vision_request" not in _types(messages)
