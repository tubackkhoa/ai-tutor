from __future__ import annotations

import json
import stat
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from body import phones as phones_module
from body.phones import Phones, WrongCodeError
from body.robot import Robot
from body.talk import FADED_S, NO_REPLY
from tests.body.fakes import (
    FakeMicrophone,
    FakeSpeaker,
    LoudIsVoice,
    PerfectCanceller,
)
from tests.fakes import FakeProviders
from tutor.config import Settings


class Home:
    """A robot with a fake sound card, and a paired phone."""

    def __init__(
        self, tmp_path: Path, providers: FakeProviders, echo=None, **env: str
    ) -> None:
        self.providers = providers
        self.speaker = FakeSpeaker()
        self.microphone = FakeMicrophone()
        settings = Settings.from_env(
            root=Path(__file__).parents[3],
            env={
                "DATA_DIR": str(tmp_path / "data"),
                "MEMORY_DB": str(tmp_path / "memory.db"),
                **env,
            },
        )
        self.robot = Robot(
            settings=settings,
            providers=providers,
            speaker=self.speaker,
            microphone=self.microphone,
            load_voice_model=LoudIsVoice,
            echo=echo,
        )
        self.client = TestClient(self.robot.app)

    def pair(self) -> None:
        answer = self.client.post("/api/pair", json={"code": self.robot.phones.code})
        assert answer.status_code == 204, answer.text


@pytest.fixture
def home(tmp_path: Path):
    home = Home(tmp_path, FakeProviders(transcript="Hôm nay trời đẹp quá"))
    with home.client:
        home.pair()
        yield home


class Phone:
    def __init__(self, home: Home, socket) -> None:
        self.home, self.socket = home, socket
        self.state: dict = {}

    def do(self, what: str, **values) -> None:
        self.socket.send_json({"do": what, **values})

    def until(self, wanted, seconds: float = 5.0) -> dict:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            message = self.socket.receive_json()
            self.home.robot.tick()
            if message["type"] == "state":
                self.state = message
                if wanted(message):
                    return message
        raise AssertionError(f"never happened; last: {self.state}")

    def said(self) -> list[tuple[str, str]]:
        return [(m["role"], m["text"]) for m in self.state["messages"]]


def answered(count: int):
    return lambda state: (
        len(state["messages"]) >= count
        and state["messages"][-1]["role"] == "dora"
        and not state["speaking"]
    )


def test_nothing_private_opens_without_pairing(tmp_path: Path) -> None:
    home = Home(tmp_path, FakeProviders())
    with home.client as client:
        assert client.get("/").status_code == 200
        assert client.get("/mobile/app.js").headers["cache-control"] == "no-cache"
        for path in ("/api/memories", "/api/health", "/api/expressions", "/docs"):
            assert client.get(path).status_code == 401
        assert client.delete("/api/memories").status_code == 401
        assert client.get("/mobile/../api/memories").status_code in (401, 404)
        for path in ("/ws/control", "/ws/turn"):
            with pytest.raises(WebSocketDisconnect), client.websocket_connect(path):
                pass
        home.pair()
        assert client.get("/api/memories").status_code == 200
        # Another page in the same browser cannot use the phone's key.
        elsewhere = {"origin": "http://evil.example"}
        assert client.delete("/api/memories", headers=elsewhere).status_code == 403
        with (
            pytest.raises(WebSocketDisconnect),
            client.websocket_connect("/ws/control", headers=elsewhere),
        ):
            pass


def test_the_phone_shows_a_face_and_changes_the_volume(home: Home) -> None:
    with home.client.websocket_connect("/ws/control") as socket:
        phone = Phone(home, socket)
        phone.until(lambda state: not state["pairing"])
        phone.do("express", id="excited")
        phone.do("volume", value=0.4)
        phone.until(lambda state: state["volume"] == 0.4)
        assert home.robot.director.face.showing.id == "excited"
        phone.do("explode")
        while (message := socket.receive_json())["type"] == "state":
            pass
        assert message == {"type": "refused"}
    labels = home.client.get("/api/expressions").json()
    assert {"id": "happy", "label": "vui"} in labels and len(labels) == 31


def test_typed_words_are_answered_aloud_and_remembered_for_the_next(home: Home) -> None:
    with home.client.websocket_connect("/ws/control") as socket:
        phone = Phone(home, socket)
        phone.do("say", text="Chào DORA nhé")
        phone.until(lambda state: state["speaking"])
        phone.until(answered(2))
        assert phone.said()[0] == ("user", "Chào DORA nhé")
        assert phone.said()[1][1].startswith("Hello my friend.")
        assert home.speaker.heard > 0
        phone.do("say", text="Kể tiếp đi")
        phone.until(answered(4))
        asked = json.dumps(home.providers.llm.messages, ensure_ascii=False)
        assert "Chào DORA nhé" in asked
        phone.do("new_conversation")
        phone.until(lambda state: not state["messages"])
        phone.do("say", text="Bạn tên gì")
        phone.until(answered(2))
        asked = json.dumps(home.providers.llm.messages, ensure_ascii=False)
        assert "Chào DORA nhé" not in asked


def test_the_microphone_opens_only_when_asked_and_closes_at_once(home: Home) -> None:
    assert home.microphone.opened == 0
    with home.client.websocket_connect("/ws/control") as socket:
        phone = Phone(home, socket)
        phone.do("listen", on=True)
        phone.until(lambda state: state["microphone"])
        home.robot.tick()
        assert home.robot.director.signs.microphone
        home.microphone.hear(1, 0.001)
        home.microphone.hear(1, 0.3)
        home.microphone.hear(1, 0.001)
        phone.until(answered(2))
        assert phone.said()[0] == ("user", "Hôm nay trời đẹp quá")
        # Heard at the pause already, and not a second time at the end.
        assert home.providers.stt.calls == 1
        phone.do("listen", on=False)
        phone.until(lambda state: not state["microphone"])
        assert home.microphone.on_frame is None


def test_words_after_a_pause_belong_to_the_same_turn(home: Home) -> None:
    with home.client.websocket_connect("/ws/control") as socket:
        phone = Phone(home, socket)
        phone.do("listen", on=True)
        phone.until(lambda state: state["microphone"])
        for seconds, level in (
            (1, 0.001),
            (1, 0.3),
            (0.5, 0.001),
            (1, 0.3),
            (1, 0.001),
        ):
            home.microphone.hear(seconds, level)
        phone.until(answered(2))
        assert len(phone.said()) == 2


def test_the_robot_does_not_hear_itself(home: Home) -> None:
    with home.client.websocket_connect("/ws/control") as socket:
        phone = Phone(home, socket)
        phone.do("listen", on=True)
        phone.until(lambda state: state["microphone"])
        home.speaker.waits = True
        phone.do("say", text="Hát đi")
        phone.until(lambda state: state["speaking"])
        home.microphone.hear(2, 0.3)
        home.microphone.hear(1, 0.001)
        time.sleep(0.2)
        assert home.providers.stt.calls == 0
        phone.do("hush")
        phone.until(lambda state: not state["speaking"])
        assert not home.speaker.is_playing or home.speaker._waiting.size == 0


LONG_REPLY = ("Ngày xưa có một chú mèo ", "rất thích ngắm trăng trên mái nhà.")
SECOND = b"\x00\x10" * 24_000


@pytest.fixture
def telling(tmp_path: Path):
    """DORA is in the middle of a sentence of two seconds, one of them heard."""
    providers = FakeProviders(deltas=LONG_REPLY)
    providers.tts.chunks = (SECOND, SECOND)
    home = Home(tmp_path, providers, echo=PerfectCanceller())
    home.speaker.waits = True
    with home.client:
        home.pair()
        with home.client.websocket_connect("/ws/control") as socket:
            phone = Phone(home, socket)
            phone.do("listen", on=True)
            phone.until(lambda state: state["microphone"])
            phone.do("say", text="Kể chuyện đi")
            phone.until(lambda state: state["speaking"])
            wait_until(lambda: home.speaker.finished and home.speaker._total == 48_000)
            home.speaker.fill(np.zeros(24_000, dtype=np.int16))
            yield phone


def wait_until(wanted, seconds: float = 5.0) -> None:
    end = time.monotonic() + seconds
    while not wanted():
        assert time.monotonic() < end, "never happened"
        time.sleep(0.005)


def interrupt(phone: Phone, words: str, *, goes_on: bool = True) -> None:
    phone.home.providers.stt.transcript = words
    phone.home.microphone.hear(0.35, 0.3)
    wait_until(lambda: phone.home.speaker._held)
    time.sleep(FADED_S + 0.02)
    phone.home.microphone.hear(0.35, 0.3 if goes_on else 0.001)
    phone.home.microphone.hear(1, 0.001)


def test_words_over_dora_end_her_reply_and_are_answered(telling: Phone) -> None:
    interrupt(telling, "Chú mèo tên là gì")
    telling.until(lambda state: len(state["messages"]) >= 3)
    telling.home.speaker.waits = False
    telling.until(answered(4))
    said = telling.said()
    assert said[1][1].startswith("Ngày xưa") and said[1][1].endswith("(bị ngắt lời)")
    assert "mái nhà" not in said[1][1]
    assert said[2] == ("user", "Chú mèo tên là gì")
    assert said[3][1] == "".join(LONG_REPLY)
    asked = json.dumps(telling.home.providers.llm.messages, ensure_ascii=False)
    assert "(bị ngắt lời)" in asked and "mái nhà" not in asked


@pytest.mark.parametrize(
    ("words", "goes_on"),
    [("", True), ("có một chú mèo rất thích ngắm", True), ("Ừ hay đấy", False)],
)
def test_noise_echo_and_a_hm_only_make_her_pause(
    telling: Phone, words: str, goes_on: bool
) -> None:
    speaker = telling.home.speaker
    left = speaker._waiting.size
    interrupt(telling, words, goes_on=goes_on)
    wait_until(lambda: not speaker._held)
    # Nothing was lost but the block in which she fell silent.
    assert left - speaker._waiting.size <= 240 and telling.home.providers.stt.calls == 1
    speaker.waits = False
    telling.until(answered(2))
    assert [who for who, _ in telling.said()] == ["user", "dora"]
    assert telling.said()[1][1] == "".join(LONG_REPLY)


@pytest.mark.parametrize("goes_on", [True, False])
def test_a_plea_for_silence_is_not_answered(telling: Phone, goes_on: bool) -> None:
    interrupt(telling, "Thôi, dừng lại đi", goes_on=goes_on)
    telling.until(lambda state: len(state["messages"]) >= 3 and not state["speaking"])
    time.sleep(0.1)
    assert [who for who, _ in telling.said()] == ["user", "dora", "user"]
    assert not telling.home.speaker.is_playing


def test_a_reply_that_fails_is_told_aloud(tmp_path: Path) -> None:
    providers = FakeProviders()

    async def broken(messages):
        raise RuntimeError("secret words")
        yield ""

    async def offline() -> bool:
        return False

    providers.llm.stream = broken
    home = Home(tmp_path, providers)
    with home.client:
        home.pair()
        with home.client.websocket_connect("/ws/control") as socket:
            phone = Phone(home, socket)
            phone.do("say", text="Bạn ơi")
            phone.until(answered(2))
            assert phone.said()[1][1] == NO_REPLY
            providers.llm.is_available = offline
            home.robot.talk._is_online = offline
            phone.do("say", text="Bạn ơi")
            phone.until(answered(4))
            assert "mất kết nối mạng" in phone.said()[3][1]
            home.robot.tick()
            assert home.robot.director.signs.offline
            assert "secret" not in json.dumps(phone.state)


def test_without_a_camera_it_says_so(home: Home) -> None:
    with home.client.websocket_connect("/ws/control") as socket:
        phone = Phone(home, socket)
        phone.do("say", text="Bạn nhìn xem trước mặt có gì")
        phone.until(answered(2))
        assert "chưa có camera" in phone.said()[1][1]


def test_a_voice_sample_is_not_a_question(home: Home, monkeypatch) -> None:
    kept = []
    identity = home.robot._identity
    monkeypatch.setattr(
        identity, "enroll_voice", lambda path, seconds: kept.append(seconds) or 1
    )
    with home.client.websocket_connect("/ws/control") as socket:
        phone = Phone(home, socket)
        phone.do("take_voice_sample")
        phone.until(lambda state: state["enrolling"] and state["microphone"])
        home.microphone.hear(1, 0.001)
        home.microphone.hear(2, 0.3)
        home.microphone.hear(1, 0.001)
        phone.until(lambda state: "Đã lưu mẫu giọng 1/5" in state["notice"])
        assert len(kept) == 1 and kept[0] > 1.5
        assert home.providers.stt.calls == 0 and not phone.said()


def test_unpairing_throws_every_phone_out(home: Home) -> None:
    with home.client.websocket_connect("/ws/control") as socket:
        phone = Phone(home, socket)
        phone.do("listen", on=True)
        phone.until(lambda state: state["microphone"])
        phone.do("forget_phones")
        with pytest.raises(WebSocketDisconnect):
            for _ in range(20):
                socket.receive_json()
    assert home.client.get("/api/memories").status_code == 401
    assert home.microphone.on_frame is None and home.robot.phones.code


def test_pairing_codes_cannot_be_guessed(tmp_path: Path) -> None:
    clock = [0.0]
    path = tmp_path / "robot" / "phones.json"
    phones = Phones(path, now=lambda: clock[0])
    first = phones.code
    wrong = f"{(int(first) + 1) % 10**6:06}"
    for _ in range(phones_module.WRONG_CODES_ALLOWED):
        with pytest.raises(WrongCodeError):
            phones.pair(wrong)
    # A new code, and a rest even for the right one.
    with pytest.raises(WrongCodeError, match="nửa phút"):
        phones.pair(phones.code)
    clock[0] = phones_module.REST_S
    key = phones.pair(phones.code)
    assert phones.code is None and phones.knows(key)
    assert not phones.knows(None) and not phones.knows(key + "x")
    with pytest.raises(WrongCodeError, match="chưa hiện mã"):
        phones.pair("000000")
    # Only a hash is stored, for the owner's eyes only.
    assert key not in path.read_text() and stat.S_IMODE(path.stat().st_mode) == 0o600
    assert Phones(path).knows(key)
    phones.invite()
    clock[0] += phones_module.CODE_LIFE_S
    phones.refresh()
    assert phones.code is None
    path.write_text("{")
    damaged = Phones(path)
    assert not damaged.knows(key) and damaged.code
