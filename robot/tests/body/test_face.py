import numpy as np
import pytest

from body.face.director import (
    ENGROSSED_AFTER_S,
    SLEEP_AFTER_S,
    Director,
    subtitle_lines,
)
from body.face.drawing import INK, draw_face
from body.face.pose import MOTIONS, PARAM_RANGES, ExpressionLibrary, Face
from tutor.domain.expression import EXPRESSION_IDS

LIBRARY = ExpressionLibrary.load()


class Voice:
    def __init__(self) -> None:
        self.next_start = 0.0
        self.total_seconds = 0.0
        self.finished = False
        self.time = 0.0
        self.loud = 0.0

    def clock(self):
        return self.time

    def level(self):
        return self.loud


class Stage:
    def __init__(self) -> None:
        self.time = 100.0
        self.voice = Voice()
        self.face = Face(LIBRARY, now=lambda: self.time, chance=lambda: 0.5)
        self.states: list[str] = []
        self.director = Director(
            self.face,
            self.voice,
            now=lambda: self.time,
            chance=lambda: 0.5,
            on_state=self.states.append,
        )

    def run(self, seconds: float) -> None:
        for _ in range(round(seconds * 60)):
            self.time += 1 / 60
            self.voice.time += 1 / 60
            self.director.tick()

    @property
    def showing(self) -> str | None:
        return self.face.showing.id if self.face.showing else None


@pytest.fixture
def stage() -> Stage:
    return Stage()


def picture(face: Face) -> np.ndarray:
    result = np.zeros((300, 512, 3), dtype=np.uint8)
    draw_face(result, face)
    return result


def test_the_library_fits_the_face_and_the_mind() -> None:
    assert set(LIBRARY.expressions) == EXPRESSION_IDS
    assert set(LIBRARY.defaults) == set(PARAM_RANGES)
    for expression in LIBRARY.expressions.values():
        assert expression.motion in MOTIONS
        for name, value in expression.params.items():
            low, high = PARAM_RANGES[name]
            assert low <= value <= high


def test_every_expression_draws_a_different_face(stage: Stage) -> None:
    seen = set()
    for name in LIBRARY.expressions:
        face = Face(LIBRARY, now=lambda: stage.time)
        face.express(name, 3)
        for _ in range(30):
            stage.time += 1 / 60
            face.update()
        drawn = picture(face)
        assert (drawn == INK).all(axis=2).any()
        seen.add(drawn.tobytes())
    assert len(seen) == len(LIBRARY.expressions)


def test_an_expression_ends_by_itself_and_unknown_ones_are_neutral(
    stage: Stage,
) -> None:
    stage.director.asked_to_show("happy")
    stage.run(1)
    assert stage.showing == "happy"
    stage.run(2)
    assert stage.showing is None
    stage.director.asked_to_show("angry")
    assert stage.showing is None


def test_a_wink_closes_one_eye_at_any_strength(stage: Stage) -> None:
    stage.face.express("wink", 1)
    stage.run(0.4)
    assert stage.face.pose["eyeL"] < 0.1 and stage.face.pose["eyeR"] > 0.8


def test_the_face_follows_a_turn(stage: Stage) -> None:
    director = stage.director
    director.microphone(True)
    director.mic_frame(0.5, 0.005, speaking=True)
    stage.run(0.1)
    director.turn_sent()
    director.heard("Kể chuyện đi")
    stage.run(0.2)
    assert director.subtitle() == "Bạn: Kể chuyện đi"
    stage.run(2)
    assert stage.showing == "thinking"
    director.expression("excited", 3, 0)
    director.voice_started()
    director.reply_text("Ngày xưa có một chú thỏ.")
    stage.voice.loud, stage.voice.total_seconds = 0.8, 2
    stage.voice.next_start = stage.voice.time + 2
    stage.run(0.3)
    assert stage.showing == "excited" and stage.face.mouth_level > 0.7
    assert director.subtitle() == "Ngày xưa có một chú thỏ."
    stage.voice.loud = 0.0
    stage.run(0.3)
    assert stage.face.mouth_level == 0
    director.quiet()
    assert stage.states == ["listening", "thinking", "speaking", "idle"]


def test_a_later_sentence_changes_the_face_when_it_is_heard(stage: Stage) -> None:
    stage.director.turn_sent()
    stage.director.expression("happy", 2, 0)
    stage.director.voice_started()
    stage.director.expression("curious", 2, 1, at=stage.voice.time + 1)
    stage.run(0.9)
    assert stage.showing == "happy"
    stage.run(0.1)
    assert stage.showing == "curious"


def test_stopping_drops_the_faces_that_were_still_to_come(stage: Stage) -> None:
    stage.director.turn_sent()
    stage.director.voice_started()
    stage.director.expression("happy", 2, 1, at=stage.voice.time + 1)
    stage.director.quiet(cut_off=True)
    stage.run(2)
    assert stage.showing is None and stage.director.state == "idle"


def test_a_warning_is_not_covered_by_the_answer_to_a_call(stage: Stage) -> None:
    stage.director.name_called()
    assert stage.showing == "attentive"
    stage.director.expression("serious", 3, 0)
    assert stage.showing == "serious"
    stage.director.name_called()
    stage.director.expression("happy", 3, 0)
    assert stage.showing == "obedient"


def test_long_listening_long_thinking_and_sleep(stage: Stage) -> None:
    stage.director.microphone(True)
    for _ in range(int((ENGROSSED_AFTER_S + 0.5) * 30)):
        stage.director.mic_frame(0.5, 0.005, speaking=True)
        stage.run(1 / 30)
    assert stage.showing == "engrossed"
    stage.director.turn_sent()
    stage.run(11)
    assert stage.director.state == "unsure"
    stage.director.quiet()
    stage.run(SLEEP_AFTER_S + 1)
    assert stage.director.state == "sleeping"
    stage.director.asked_to_show("happy")
    assert stage.director.state == "idle" and stage.showing == "happy"


def test_the_microphone_sign_and_bars_go_with_the_microphone(stage: Stage) -> None:
    stage.director.microphone(True)
    stage.director.mic_frame(0.5, 0.05, speaking=False)
    stage.run(0.1)
    assert stage.director.signs.microphone and stage.director.signs.hard_to_hear == 2
    assert max(stage.face.bars) > 0.4
    stage.director.microphone(False)
    stage.run(0.1)
    assert not stage.director.signs.microphone and stage.face.bars == []
    assert stage.director.signs.hard_to_hear == 0


def test_subtitles_break_at_sentences_then_words() -> None:
    lines = subtitle_lines("Chào bạn! Hôm nay trời đẹp quá nhỉ.", 16)
    assert [line for line, _ in lines] == ["Chào bạn!", "Hôm nay trời đẹp", "quá nhỉ."]
    assert lines[-1][1] == pytest.approx(35)
    assert subtitle_lines("", 16) == []
