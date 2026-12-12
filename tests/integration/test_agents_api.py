"""Scenario voice agents over /ws/turn, /api/agents, and /api/tickets."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from tests.fakes import FakeProviders, FakeToolLLM
from tests.integration.test_ws_turn import _receive_until_done, _settings
from tutor.main import create_app
from tutor.ports.tools import ToolCall


class HintedSTT:
    """Records whether the agent's language hint skipped language ID."""

    def __init__(self, transcript: str) -> None:
        self.transcript = transcript
        self.calls: list[str | None] = []

    def warmup(self) -> None:
        return None

    async def transcribe(self, wav_path: Path) -> str:
        self.calls.append(None)
        return self.transcript

    async def transcribe_as(self, wav_path: Path, language: str) -> str:
        self.calls.append(language)
        return self.transcript


def _events(messages) -> list[dict[str, object]]:
    return [m for m in messages if isinstance(m, dict)]


def test_agent_catalog_lists_dora_first_then_scenarios(tmp_path: Path) -> None:
    providers = FakeProviders()
    providers.llm = FakeToolLLM([])
    app = create_app(settings=_settings(tmp_path), providers=providers)
    with TestClient(app) as client:
        data = client.get("/api/agents").json()
        health = client.get("/api/health").json()

    ids = [agent["id"] for agent in data["agents"]]
    assert data["default"] == "dora"
    assert ids[0] == "dora" and ids[1] == "telecom-4g-fault"
    assert len(ids) == 6
    assert data["scenario_agents_available"] is True
    hotline = data["agents"][1]
    assert hotline["mode"] == "hotline"
    assert hotline["simulated"] is True
    assert hotline["greeting"].startswith("Viettel xin chào")
    assert hotline["scenario"]["current_time"] == "2026-12-05T15:30:00+07:00"
    # Scenario data (e.g. the ID digits that verify the caller) stays server-side.
    assert "id_last4" not in json.dumps(data)
    assert "subscriber" not in json.dumps(data)
    assert health["agents"] == ids


def test_hotline_greeting_streams_without_a_transcript(tmp_path: Path) -> None:
    providers = FakeProviders()
    providers.llm = FakeToolLLM([])
    app = create_app(settings=_settings(tmp_path), providers=providers)
    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        websocket.send_json(
            {
                "type": "config",
                "input_mode": "greeting",
                "agent_id": "telecom-4g-fault",
                "conversation_id": "call-1",
            }
        )
        messages = _receive_until_done(websocket)
        tickets = client.get("/api/tickets").json()["tickets"]

    kinds = [m["type"] for m in _events(messages)]
    assert kinds[0] == "text_delta"
    assert "transcript" not in kinds
    assert kinds == ["text_delta", "tts_start", "text_done", "tts_done"]
    done = next(m for m in _events(messages) if m["type"] == "text_done")
    assert (
        done["reply"]
        == "Viettel xin chào. Em là trợ lý tự động. Anh chị cần hỗ trợ gì ạ?"
    )
    assert done["model_used"] == "greeting"
    assert done["agent_stage"] == "intake"
    assert any(isinstance(m, bytes) for m in messages)
    assert providers.llm.calls == []  # the greeting needs no model call
    assert len(tickets) == 1 and tickets[0]["status"] == "open"


def test_hotline_audio_turn_emits_agent_steps_and_speaks_numbers_as_words(
    tmp_path: Path,
) -> None:
    providers = FakeProviders()
    providers.stt = HintedSTT("máy anh không vào được 4G từ chiều")
    providers.llm = FakeToolLLM(
        [
            [
                ToolCall(
                    "c1",
                    "tiep_nhan__classify",
                    json.dumps(
                        {
                            "nhom": "Báo hỏng DV di động",
                            "the_loai": "Mobile Internet 4G",
                            "loai": "Lỗi không truy cập được",
                        }
                    ),
                )
            ],
            ["Dạ, anh đang gọi từ số đuôi 567, phải không ạ?"],
        ]
    )
    app = create_app(settings=_settings(tmp_path), providers=providers)
    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        websocket.send_json(
            {
                "type": "config",
                "agent_id": "telecom-4g-fault",
                "conversation_id": "call-2",
                "history": [{"role": "assistant", "content": "Viettel xin chào."}],
            }
        )
        websocket.send_bytes(b"fake-wav")
        messages = _receive_until_done(websocket)

    events = _events(messages)
    kinds = [m["type"] for m in events]
    assert kinds[0] == "transcript"
    step = next(m for m in events if m["type"] == "agent_step")
    assert step == {
        "type": "agent_step",
        "tool": "tiep_nhan.classify",
        "status": "ok",
        "summary": "Đã phân loại: Báo hỏng DV di động → Mobile Internet 4G → Lỗi không truy cập được",
        "stage": "intake",
    }
    assert (
        kinds.index("agent_step") < kinds.index("text_done") < kinds.index("tts_done")
    )
    done = next(m for m in events if m["type"] == "text_done")
    assert done["reply"].endswith("Dạ, anh đang gọi từ số đuôi 567, phải không ạ?")
    assert done["behavior_mode"] == "agent"
    # The call was classified in intake; the next turn runs in verify.
    assert done["agent_stage"] == "verify"
    # Vietnamese-only agent: no language ID, Vietnamese STT directly.
    assert providers.stt.calls == ["vi"]
    # TTS hears the tail digit by digit, not "five hundred sixty-seven".
    assert any("đuôi năm sáu bảy" in text for text in providers.tts.texts)
    assert not any(char.isdigit() for text in providers.tts.texts for char in text)
    # DORA's system prompt and memory are not used by scenario agents.
    system = providers.llm.calls[0]["messages"][0]["content"]
    assert "tổng đài 198" in system


def test_unknown_agent_and_tool_less_model_report_errors(tmp_path: Path) -> None:
    providers = FakeProviders()  # plain streaming model: cannot call tools
    app = create_app(settings=_settings(tmp_path), providers=providers)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/turn") as websocket:
            websocket.send_json(
                {
                    "type": "config",
                    "input_mode": "text",
                    "text": "hi",
                    "agent_id": "nope",
                }
            )
            unknown = websocket.receive_json()
        with client.websocket_connect("/ws/turn") as websocket:
            websocket.send_json(
                {
                    "type": "config",
                    "input_mode": "text",
                    "text": "số dư ví?",
                    "agent_id": "telecom-topup",
                }
            )
            transcript = websocket.receive_json()
            unavailable = websocket.receive_json()
        with client.websocket_connect("/ws/turn") as websocket:
            websocket.send_json(
                {
                    "type": "config",
                    "input_mode": "text",
                    "text": "hi",
                    "agent_id": "Bad Id!",
                }
            )
            invalid = websocket.receive_json()
        assert client.get("/api/agents").json()["scenario_agents_available"] is False

    assert unknown == {"type": "error", "message": "Unknown agent 'nope'"}
    assert transcript["type"] == "transcript"
    assert unavailable["type"] == "error"
    assert invalid["type"] == "error" and "agent_id" in invalid["message"]


def test_dora_turns_ignore_agents_and_greeting_is_empty(tmp_path: Path) -> None:
    providers = FakeProviders()
    app = create_app(settings=_settings(tmp_path), providers=providers)
    with TestClient(app) as client, client.websocket_connect("/ws/turn") as websocket:
        websocket.send_json({"type": "config", "input_mode": "greeting"})
        assert websocket.receive_json() == {"type": "empty_transcript"}


def test_assistant_tickets_are_listed_newest_first_and_can_be_cleared(
    tmp_path: Path,
) -> None:
    providers = FakeProviders()
    providers.llm = FakeToolLLM(
        [
            [ToolCall("c1", "ewallet__get_balance", "{}")],
            ["Ví còn 5.000.000 đồng."],
            [ToolCall("c2", "bill_payment__list_bills", "{}")],
            ["Còn hai hoá đơn."],
        ]
    )
    app = create_app(settings=_settings(tmp_path), providers=providers)
    with TestClient(app) as client:
        for text in ("Ví còn bao nhiêu?", "Hoá đơn nào chưa trả?"):
            with client.websocket_connect("/ws/turn") as websocket:
                websocket.send_json(
                    {
                        "type": "config",
                        "input_mode": "text",
                        "text": text,
                        "agent_id": "telecom-topup",
                        "conversation_id": "assistant-1",
                    }
                )
                _receive_until_done(websocket)
        tickets = client.get("/api/tickets?agent_id=telecom-topup").json()["tickets"]
        one = client.get(f"/api/tickets/{tickets[0]['id']}").json()
        assert client.get("/api/tickets/TK-missing").status_code == 404
        assert client.delete("/api/tickets").json() == {"ok": True}
        assert client.get("/api/tickets").json()["tickets"] == []

    assert [t["description"] for t in tickets] == [
        "Hoá đơn nào chưa trả?",
        "Ví còn bao nhiêu?",
    ]
    assert one["fields"]["payment_type"] == "tra cứu hoá đơn"
    assert one["status_label"] == "Đã xử lý"
    assert (
        one["attachments"]["turns"][0]["tool_calls"][0]["name"]
        == "bill_payment.list_bills"
    )
