"""The model may start before a turn counts or is judged safe; nothing may show it."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.fakes import FakeLLM, FakeProviders, FakeToolClient, FakeToolLLM
from tests.integration.test_ws_turn import (
    _provisional_config,
    _receive_until_done,
    _settings,
    _wait_until,
)
from tutor.application.owner_identity import Speaker
from tutor.application.scene import Hearing
from tutor.domain.name_call import GUEST_NAME_CALL_GUIDANCE
from tutor.main import create_app
from tutor.ports.errors import ProviderUnavailableError
from tutor.ports.tools import ToolCall

WATCH = "Pin của con chết rồi"  # ambiguous words: the safety model decides
SECRET = "SPECULATIVE"


class RecordingLLM(FakeLLM):
    """Keeps every request, and whether each stream ran to its end."""

    def __init__(self, deltas=(f"{SECRET} một. ", f"{SECRET} hai.")) -> None:
        super().__init__(deltas)
        self.requests: list[list[dict]] = []
        self.sent = 0
        self.closed_early = 0
        self.hang = False

    async def stream(self, messages):
        self.requests.append(json.loads(json.dumps(list(messages))))
        try:
            for delta in self.deltas:
                self.sent += 1
                yield delta
            if self.hang:
                await asyncio.sleep(30)
        except (asyncio.CancelledError, GeneratorExit):
            self.closed_early += 1
            raise


class SlowSafety(FakeLLM):
    def __init__(self, category: str, severity: str = "high") -> None:
        reply = json.dumps({"category": category, "severity": severity})
        super().__init__((reply,))
        self.release = threading.Event()
        self.calls = 0

    async def stream(self, messages):
        self.calls += 1
        while not self.release.is_set():
            await asyncio.sleep(0.005)
        async for delta in super().stream(messages):
            yield delta


def _app(tmp_path: Path, transcript: str, llm: FakeLLM | None = None, **flags):
    providers = FakeProviders(transcript=transcript)
    providers.llm = llm or RecordingLLM()
    return providers, replace(_settings(tmp_path), **flags)


def _next_event_is_pending(websocket, seconds: float = 0.15) -> None:
    """Nothing has been sent to the browser yet."""
    time.sleep(seconds)
    assert websocket._send_rx.statistics().current_buffer_used == 0


def _types(messages) -> list[str]:
    return [m["type"] for m in messages if isinstance(m, dict)]


def _reply(messages) -> dict:
    return next(m for m in messages if isinstance(m, dict) and m["type"] == "text_done")


def test_reply_started_before_commit_is_silent_then_used_once(tmp_path: Path) -> None:
    providers, settings = _app(tmp_path, "Hôm nay trời đẹp quá")
    app = create_app(settings=settings, providers=providers)
    app.state.memory_manager.remember("Người dùng thích trời đẹp")
    before = app.state.memory_manager.list()
    with TestClient(app) as client, client.websocket_connect("/ws/turn") as ws:
        ws.send_text(_provisional_config())
        ws.send_bytes(b"wav")
        _wait_until(lambda: providers.llm.sent == 2)
        _next_event_is_pending(ws)
        assert providers.tts.texts == []
        assert app.state.memory_manager.list() == before
        assert not app.state.scene._scenes
        ws.send_text(json.dumps({"type": "commit"}))
        messages = _receive_until_done(ws)
    types = _types(messages)
    assert types[0] == "transcript" and types[-1] == "tts_done"
    assert types.index("tts_start") < types.index("text_done")
    assert _reply(messages)["reply"] == f"{SECRET} một. {SECRET} hai."
    assert len(providers.llm.requests) == 1


@pytest.mark.parametrize("ending", ["cancel", "disconnect"])
def test_dropped_turn_stops_the_model_and_leaves_no_trace(
    tmp_path: Path, ending: str
) -> None:
    llm = RecordingLLM()
    llm.hang = True
    providers, settings = _app(tmp_path, "Nhớ là mình tên An nhé", llm)
    app = create_app(settings=settings, providers=providers)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/turn") as ws:
            ws.send_text(_provisional_config())
            ws.send_bytes(b"wav")
            _wait_until(lambda: llm.sent == 2)
            if ending == "cancel":
                ws.send_text(json.dumps({"type": "cancel"}))
                assert ws.receive()["type"] == "websocket.close"
        _wait_until(lambda: llm.closed_early == 1)
        assert app.state.memory_manager.list() == []
        assert providers.tts.texts == []
        assert not app.state.scene._scenes
        assert not app.state.turn_service.turn_log


def test_before_commit_setting_off_keeps_the_model_waiting(tmp_path: Path) -> None:
    providers, settings = _app(tmp_path, "Trời đẹp quá", reply_before_commit=False)
    app = create_app(settings=settings, providers=providers)
    with TestClient(app) as client, client.websocket_connect("/ws/turn") as ws:
        ws.send_text(_provisional_config())
        ws.send_bytes(b"wav")
        _wait_until(lambda: providers.stt.calls == 1)
        _next_event_is_pending(ws)
        assert providers.llm.requests == []
        ws.send_text(json.dumps({"type": "cancel"}))


@pytest.mark.parametrize("provisional", [True, False])
@pytest.mark.parametrize("category", ["self_harm", "sexual_content"])
def test_no_word_or_sound_before_safety_has_decided(
    tmp_path: Path, provisional: bool, category: str
) -> None:
    providers, settings = _app(tmp_path, WATCH)
    providers.safety_llm = SlowSafety(category)
    app = create_app(settings=settings, providers=providers)
    with TestClient(app) as client, client.websocket_connect("/ws/turn") as ws:
        ws.send_text(
            _provisional_config() if provisional else json.dumps({"type": "config"})
        )
        ws.send_bytes(b"wav")
        if provisional:
            ws.send_text(json.dumps({"type": "commit"}))
        _wait_until(lambda: providers.llm.sent == 2 and providers.safety_llm.calls)
        assert ws.receive_json()["type"] == "transcript"
        _next_event_is_pending(ws)
        providers.safety_llm.release.set()
        messages = _receive_until_done(ws)
    assert SECRET not in str(messages) and SECRET not in str(providers.tts.texts)
    assert _reply(messages)["model_used"] == "dora-safety"
    assert len(providers.llm.requests) == 1
    assert app.state.memory_manager.list() == []


def test_gentle_safety_guidance_gets_its_own_answer(tmp_path: Path) -> None:
    providers, settings = _app(tmp_path, WATCH)
    providers.safety_llm = SlowSafety("sensitive_topic", "low")
    providers.safety_llm.release.set()
    app = create_app(settings=settings, providers=providers)
    with TestClient(app) as client, client.websocket_connect("/ws/turn") as ws:
        ws.send_text(json.dumps({"type": "config"}))
        ws.send_bytes(b"wav")
        messages = _receive_until_done(ws)
    assert _reply(messages)["model_used"] == "fake-llm"
    # The reply asked for before the verdict lacked the guidance: thrown away.
    assert len(providers.llm.requests) == 2
    assert providers.llm.requests[0] != providers.llm.requests[1]


def test_harmless_verdict_uses_the_waiting_reply(tmp_path: Path) -> None:
    providers, settings = _app(tmp_path, WATCH)
    providers.safety_llm = SlowSafety("none", "none")
    app = create_app(settings=settings, providers=providers)
    with TestClient(app) as client, client.websocket_connect("/ws/turn") as ws:
        ws.send_text(json.dumps({"type": "config"}))
        ws.send_bytes(b"wav")
        _wait_until(lambda: providers.llm.sent == 2)
        providers.safety_llm.release.set()
        messages = _receive_until_done(ws)
    assert SECRET in _reply(messages)["reply"]
    assert len(providers.llm.requests) == 1


@pytest.mark.parametrize("text", ["Con muốn chết", "Con buồn quá", "DORA ơi"])
def test_words_the_rules_already_settle_are_never_sent_early(
    tmp_path: Path, text: str
) -> None:
    providers, settings = _app(tmp_path, text)
    app = create_app(settings=settings, providers=providers)
    with TestClient(app) as client, client.websocket_connect("/ws/turn") as ws:
        ws.send_text(_provisional_config())
        ws.send_bytes(b"wav")
        _wait_until(lambda: providers.stt.calls == 1)
        _next_event_is_pending(ws)
        ws.send_text(json.dumps({"type": "cancel"}))
    assert providers.llm.requests == []


def test_someone_dora_must_ignore_is_never_sent_early(tmp_path: Path) -> None:
    providers, settings = _app(tmp_path, "Trời đẹp quá")
    app = create_app(settings=settings, providers=providers)
    app.state.scene.listen = lambda _path: Hearing(speaker=Speaker.OTHER)
    with TestClient(app) as client, client.websocket_connect("/ws/turn") as ws:
        ws.send_text(_provisional_config())
        ws.send_bytes(b"wav")
        ws.send_text(json.dumps({"type": "commit"}))
        assert _receive_until_done(ws) == [
            {"type": "empty_transcript", "reason": "not_owner"}
        ]
    assert providers.llm.requests == []


@pytest.mark.parametrize("ending", ["commit", "cancel", "unsafe"])
def test_tools_wait_until_the_turn_counts_and_is_safe(
    tmp_path: Path, ending: str
) -> None:
    config = tmp_path / "mcp.json"
    config.write_text('{"mcpServers": {}}', encoding="utf-8")
    search = FakeToolClient()
    call = ToolCall(id="c1", name="web_search", arguments='{"query": "sao Hỏa"}')
    providers, settings = _app(
        tmp_path,
        WATCH if ending == "unsafe" else "Tìm tin mới về sao Hỏa",
        FakeToolLLM([[call], ["Có tin mới."]]),
        mcp_config=config,
    )
    providers.tools = [search]
    providers.safety_llm = SlowSafety("self_harm")
    app = create_app(settings=settings, providers=providers)
    with TestClient(app) as client:
        _wait_until(lambda: app.state.conversation_orchestrator.tools_enabled)
        with client.websocket_connect("/ws/turn") as ws:
            ws.send_text(_provisional_config())
            ws.send_bytes(b"wav")
            _wait_until(lambda: len(providers.llm.calls) == 1)
            if ending == "unsafe":
                ws.send_text(json.dumps({"type": "commit"}))
                assert ws.receive_json()["type"] == "transcript"
            _next_event_is_pending(ws)
            assert search.calls == []
            providers.safety_llm.release.set()
            if ending == "cancel":
                ws.send_text(json.dumps({"type": "cancel"}))
                assert ws.receive()["type"] == "websocket.close"
            else:
                if ending == "commit":
                    ws.send_text(json.dumps({"type": "commit"}))
                messages = _receive_until_done(ws)
    assert len(search.calls) == (1 if ending == "commit" else 0)
    if ending == "commit":
        assert _reply(messages)["reply"].endswith("Có tin mới.")
    if ending == "unsafe":
        assert _reply(messages)["model_used"] == "dora-safety"


def test_a_failed_early_request_is_asked_again(tmp_path: Path) -> None:
    class FailsOnce(RecordingLLM):
        async def stream(self, messages):
            if not self.requests:
                self.requests.append([])
                raise ProviderUnavailableError("offline")
            async for delta in super().stream(messages):
                yield delta

    providers, settings = _app(tmp_path, "Trời đẹp quá", FailsOnce())
    app = create_app(settings=settings, providers=providers)
    with TestClient(app) as client, client.websocket_connect("/ws/turn") as ws:
        ws.send_text(_provisional_config())
        ws.send_bytes(b"wav")
        _wait_until(lambda: providers.llm.requests)
        _next_event_is_pending(ws)
        ws.send_text(json.dumps({"type": "commit"}))
        messages = _receive_until_done(ws)
    assert "error" not in _types(messages)
    assert _reply(messages)["reply"].startswith(SECRET)


def test_a_guest_calling_dora_is_answered_by_the_early_reply(tmp_path: Path) -> None:
    providers, settings = _app(tmp_path, "DORA ơi, bé thích gì?", owner_only=False)
    app = create_app(settings=settings, providers=providers)
    app.state.scene.listen = lambda _path: Hearing(
        speaker=Speaker.OTHER, voiced_seconds=2.0
    )
    with TestClient(app) as client, client.websocket_connect("/ws/turn") as ws:
        ws.send_text(_provisional_config())
        ws.send_bytes(b"wav")
        _wait_until(lambda: providers.llm.sent == 2)
        ws.send_text(json.dumps({"type": "commit"}))
        _receive_until_done(ws)
    assert len(providers.llm.requests) == 1
    assert providers.llm.requests[0][-2]["content"] == GUEST_NAME_CALL_GUIDANCE
