import io
import wave

import numpy as np
import pytest

from body.audio.speaker import Speaker
from body.audio.utterance import (
    Dropped,
    Ended,
    Paused,
    Resumed,
    Started,
    UtteranceCutter,
)


def feed(cutter: UtteranceCutter, seconds: float, voice: float) -> list[object]:
    frame = np.full(512, 0.2 if voice > 0.5 else 0.002, dtype=np.float32)
    events = (cutter.feed(frame, voice) for _ in range(round(seconds / 0.032)))
    return [event for event in events if event is not None]


def seconds_of(wav: bytes) -> float:
    with wave.open(io.BytesIO(wav)) as file:
        assert (file.getframerate(), file.getnchannels(), file.getsampwidth()) == (
            16_000,
            1,
            2,
        )
        return file.getnframes() / 16_000


def test_an_utterance_keeps_the_quiet_around_it() -> None:
    cutter = UtteranceCutter()
    events = feed(cutter, 2, 0) + feed(cutter, 1, 0.9) + feed(cutter, 1, 0)
    assert [type(event) for event in events] == [Started, Paused, Ended]
    assert events[2].known
    # 0.4 s before, 1 s of voice, 0.35 s and 0.8 s after.
    assert 1.7 < seconds_of(events[1].wav) < 1.85
    assert 2.1 < seconds_of(events[2].wav) < 2.3
    assert not cutter.speaking


def test_going_on_after_a_pause_is_one_utterance() -> None:
    cutter = UtteranceCutter()
    feed(cutter, 1, 0)
    events = (
        feed(cutter, 0.6, 0.9)
        + feed(cutter, 0.5, 0)
        + feed(cutter, 0.6, 0.9)
        + feed(cutter, 1, 0)
    )
    kinds = [type(event) for event in events]
    assert kinds == [Started, Paused, Resumed, Paused, Ended]
    assert seconds_of(events[-1].wav) > 2.5


def test_a_click_is_nothing_and_a_cough_is_dropped() -> None:
    cutter = UtteranceCutter()
    feed(cutter, 1, 0)
    assert feed(cutter, 0.064, 0.9) + feed(cutter, 1, 0) == []
    events = feed(cutter, 0.13, 0.9) + feed(cutter, 1, 0)
    assert [type(event) for event in events] == [Started, Dropped]


def test_talk_without_end_is_cut() -> None:
    cutter = UtteranceCutter()
    events = feed(cutter, 46, 0.9)
    assert [type(event) for event in events][:2] == [Started, Ended]


def test_the_speaker_plays_in_order_and_its_clock_knows_when() -> None:
    class Card(Speaker):
        def _open(self, sample_rate: int) -> None:
            self._rate = sample_rate

    speaker = Card()
    assert speaker.clock() is None and not speaker.is_playing
    speaker.start(1000)
    speaker.push(np.arange(1, 151, dtype="<i2").tobytes())
    assert speaker.is_playing and speaker.next_start == 0.15
    block = np.zeros(100, dtype=np.int16)
    speaker.fill(block)
    assert block[0] == 1 and block[-1] == 100 and speaker.clock() == 0.1
    speaker.volume = 0.5
    speaker.fill(block)
    # The volume glides there within the block.
    assert block[0] == 101 and block[49] == 112 and block[50] == 0
    assert not speaker.is_playing and speaker.total_seconds == 0.15
    speaker.push(np.full(100, 20_000, dtype="<i2").tobytes())
    speaker.fill(block)
    assert speaker.level() == 1.0
    speaker.push(np.full(100, 20_000, dtype="<i2").tobytes())
    speaker.stop()
    assert speaker.level() == 0.0
    speaker.fill(block)
    assert not block.any()


def test_over_dora_a_voice_must_be_clearer() -> None:
    def over(cutter: UtteranceCutter, voices: list[float]) -> list[object]:
        frame = np.full(512, 0.1, dtype=np.float32)
        return [e for v in voices if (e := cutter.feed(frame, v, over_dora=True))]

    cutter = UtteranceCutter()
    quiet_room = cutter.noise_floor
    assert over(cutter, [0.55] * 10 + [0.9, 0.9, 0.1, 0.1, 0.1, 0.9, 0.9]) == []
    assert cutter.noise_floor == quiet_room
    assert [type(e) for e in over(cutter, [0.1] * 6 + [0.9, 0.2, 0.9, 0.9, 0.9])] == [
        Started
    ]


def test_a_held_reply_goes_on_where_it_stopped() -> None:
    class Card(Speaker):
        def _open(self, sample_rate: int) -> None:
            self._rate = sample_rate

    speaker = Card()
    speaker.start(1000)
    speaker.push(np.full(100, 1000, dtype="<i2").tobytes())
    block = np.zeros(10, dtype=np.int16)
    speaker.fill(block)
    assert speaker.heard_seconds == pytest.approx(0.01)
    speaker.hold()
    speaker.fill(block)
    # Fades out instead of clicking.
    assert block[0] == 1000 and block[-1] == 0 and np.all(np.diff(block) <= 0)
    stopped = speaker.clock()
    speaker.fill(block)
    assert not block.any() and speaker.clock() == stopped and speaker.is_playing
    speaker.go_on()
    speaker.fill(block)
    speaker.soft = True
    speaker.fill(block)
    speaker.fill(block)
    assert speaker.clock() > stopped and np.all(block == 200)
    speaker.stop()
    assert not speaker._held and not speaker.soft
