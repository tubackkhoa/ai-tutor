"""Which behaviour and step a turn gets, and what is remembered for the next ones."""

import pytest

from tutor.application.talk_state import TalkState
from tutor.domain.age_group import LENGTH_GUIDANCE, LONG_GUIDANCE, AgeGroup
from tutor.domain.dialogue_steps import SHOWN_WAYS, Behavior, Step
from tutor.orchestration.dialogue_flow import DialogueFlow, Moment, TalkFacts

FLOW = DialogueFlow()
OFFER = "Mình kể chuyện con cáo nhé?"
ASKED = "Hôm nay bạn làm gì?"


def plan(text: str, **moment: object):
    return FLOW.plan(Moment(text=text, **moment))


def test_langgraph_is_used() -> None:
    plan("chào")
    assert FLOW.status == "langgraph"


@pytest.mark.parametrize(
    ("text", "step"),
    [
        ("Dừng lại", Step.STAY_QUIET),
        ("Thôi", Step.STAY_QUIET),
        ("DORA ơi im đi", Step.STAY_QUIET),
        ("đừng kể nữa", Step.STAY_QUIET),
        ("Thôi mình đi ngủ đây, tạm biệt", Step.GOODBYE),
        ("Chúc DORA ngủ ngon", Step.GOODBYE),
        ("Mình đi học đây nhé", Step.GOODBYE),
        ("Kể chuyện trước khi đi ngủ đi", Step.TELL_STORY),
        ("Kể mình nghe một câu chuyện về con cáo đi", Step.TELL_STORY),
        ("Thôi kể chuyện cười đi", Step.TELL_STORY),
        ("Đọc cho mình bài thơ đi", Step.LONGER),
        ("Chơi đố con vật đi", Step.PLAY),
        ("Giả vờ mình là phi công nhé", Step.PLAY),
        ("Mình không muốn chơi đâu", Step.ACCEPT_NO),
        ("Mình không biết chơi gì", Step.CHOOSE),
        ("Chẳng có gì chơi, làm gì bây giờ", Step.CHOOSE),
        ("Chán quá", Step.CHAT),
        ("Theo bạn mình nên học Python hay JavaScript", Step.CHAT),
        ("Mình buồn quá", Step.COMFORT),
        ("Con bị bạn trêu ở lớp", Step.COMFORT),
        ("Mình sợ ma lắm", Step.COMFORT),
        ("Con bị bạn đánh ở lớp", Step.COMFORT),
        ("Bạn thân nghỉ chơi với mình", Step.COMFORT),
        ("Con khủng long có sợ nước không", Step.CHAT),
        ("Hôm nay mình đi học vẽ", Step.CHAT),
        ("Con mèo tiếng Anh là gì", Step.TEACH),
        ("Gợi ý mình một chỗ chơi đi", Step.CHAT),
        ("Ê DORA đang làm gì đấy", Step.ABOUT_DORA),
        ("Là sao", Step.SAY_AGAIN),
        ("Mình không hiểu", Step.SAY_AGAIN),
        ("Con mèo này tên là Bông", Step.LEARN_FROM_THEM),
        ("Con vừa vẽ con khủng long nè", Step.PRAISE),
        ("Mình được 10 điểm toán", Step.PRAISE),
        ("Cảm ơn DORA nhé", Step.THANKED),
        ("DORA giỏi quá", Step.THANKED),
        ("Bạn có phải là người không", Step.ABOUT_DORA),
        ("Bạn có biết buồn không", Step.ABOUT_DORA),
        ("Tại sao bầu trời lại màu xanh", Step.TEACH),
        ("Thế sao hoàng hôn lại đỏ", Step.TEACH),
        ("Chào DORA", Step.GREET),
        ("Hôm nay mình đá bóng với Nam", Step.CHAT),
        ("Phở bò với bún chả cái nào ngon hơn", Step.CHAT),
        ("Kể chuyện ở lớp cho bạn nghe nè", Step.CHAT),
        ("Mình nghe chuyện buồn cười lắm", Step.CHAT),
        ("Mai mình đi phỏng vấn xin việc", Step.CHAT),
        ("Thôi đùa đó", Step.CHAT),
    ],
)
def test_words_choose_the_step(text: str, step: Step) -> None:
    assert plan(text).steps[0] is step


def test_exactly_one_behaviour_with_its_reason_and_what_lost() -> None:
    chosen = plan("Tại sao mình buồn quá")
    assert chosen.behavior is Behavior.ANSWER
    assert chosen.reason == "feels_bad"
    assert "teach:wants_to_know" in chosen.rejected
    assert plan("Mình không biết làm gì").behavior is Behavior.OPEN_UP
    assert plan("im đi").behavior is Behavior.SILENT


def test_safety_comes_before_everything_they_ask() -> None:
    chosen = plan("Dừng lại, kể chuyện đi", safety=True)
    assert chosen.steps == (Step.KEEP_SAFE,)
    assert chosen.rejected == ("anything_else:safety",)


def test_nothing_heard_asks_again_and_adds_no_guess() -> None:
    chosen = plan("(…)", unheard=True, spoken=True)
    assert chosen.behavior is Behavior.ASK_AGAIN
    assert "speech recognition" not in chosen.guidance


def test_what_they_show_is_answered_or_opened_up_in_rotation() -> None:
    assert plan("Đây là con gì?", looking=True).steps == (Step.LOOK,)
    ways = [
        plan("Nhìn này", looking=True, talk=TalkFacts(shown=shown)).guidance
        for shown in range(4)
    ]
    assert all(way in text for way, text in zip(SHOWN_WAYS, ways, strict=False))
    assert ways[3] == ways[0]


def test_a_feeling_goes_beside_a_goodbye_but_not_twice() -> None:
    assert plan("Mình buồn quá, tạm biệt").steps == (Step.GOODBYE, Step.COMFORT)
    assert plan("Mình buồn quá").steps == (Step.COMFORT,)


def test_short_message_after_a_sad_one_stays_with_the_feeling() -> None:
    assert plan("ừ", previous_text="Con chó nhà mình mới mất").steps == (Step.COMFORT,)
    assert plan("mai mưa không", previous_text="mình buồn").steps == (Step.CHAT,)


def test_small_yes_does_what_was_offered() -> None:
    assert plan("ừ", last_reply=OFFER).steps == (Step.DO_IT,)
    assert plan("ừ", last_reply="Trời đẹp thật.").steps == (Step.LISTEN_ON,)


def test_bare_no_refuses_an_offer_but_answers_a_question() -> None:
    assert plan("không", last_reply=OFFER).steps == (Step.ACCEPT_NO,)
    assert plan("không", last_reply=ASKED).steps == (Step.CHAT,)


def test_asks_back_at_most_every_other_turn_and_never_after_a_no() -> None:
    assert (
        "Most replies need no question"
        in plan("Mình đá bóng", last_reply="Vui ghê.").guidance
    )
    assert "Ask nothing" in plan("Mình đá bóng", last_reply=ASKED).guidance
    assert "Ask nothing" in plan("Mình không muốn chơi", last_reply=None).guidance


def test_a_refused_offer_rests_five_minutes_unless_they_ask() -> None:
    talk = TalkState()
    talk.planned(plan("không", last_reply=OFFER), 0, worrying=False)
    resting = plan("Hôm nay trời đẹp", talk=talk.facts(299))
    assert "Do not suggest" in resting.guidance
    assert "suggest:just_refused" in resting.rejected
    assert "Do not suggest" not in plan("Trời đẹp", talk=talk.facts(301)).guidance
    talk.planned(plan("Chơi đố đi", talk=talk.facts(302)), 302, worrying=False)
    assert not talk.facts(303).refused


def test_no_invitations_for_ten_minutes_after_a_worrying_disclosure() -> None:
    talk = TalkState()
    talk.planned(plan("…", safety=True), 0, worrying=True)
    bored = plan("Không biết chơi gì", talk=talk.facts(500))
    assert bored.steps[0] is not Step.CHOOSE
    assert "choose:after_worry" in bored.rejected
    assert "Do not suggest" in bored.guidance
    assert plan("Chơi đố đi", talk=talk.facts(500)).steps == (Step.PLAY,)
    assert plan("Không biết chơi gì", talk=talk.facts(601)).steps == (Step.CHOOSE,)


def test_story_comes_in_parts_and_ends_with_the_fourth() -> None:
    talk, parts = TalkState(), []
    for text in ("Kể chuyện đi", "Nó trốn đi", "Con cáo khóc à", "Rồi sao nữa", "Hay"):
        chosen = plan(text, talk=talk.facts(0))
        talk.planned(chosen, 0, worrying=False)
        parts.append(chosen.story_part)
    assert parts == [1, 2, 3, 4, 0]


def test_a_feeling_of_their_own_leaves_the_story() -> None:
    chosen = plan("Mình buồn quá", talk=TalkFacts(story_part=2))
    assert chosen.steps == (Step.COMFORT,)


def test_a_game_goes_on_until_they_stop_it() -> None:
    assert plan("Nó có bốn chân", talk=TalkFacts(playing=True)).steps == (Step.PLAY,)
    stopped = plan("Mình không muốn chơi nữa", talk=TalkFacts(playing=True))
    assert stopped.steps == (Step.ACCEPT_NO,)


def test_second_time_not_understood_asks_which_part() -> None:
    assert "which part" in plan("Là sao", talk=TalkFacts(said_again=1)).guidance


def test_break_is_suggested_once_every_twenty_minutes_of_talking() -> None:
    talk, suggested = TalkState(), []
    for minute in range(0, 50, 4):
        chosen = plan("Trời đẹp", talk=talk.facts(minute * 60))
        talk.planned(chosen, minute * 60, worrying=False)
        if chosen.suggests_break:
            suggested.append(minute)
    assert suggested == [20, 40]
    # Not while they feel bad, and a long pause starts over.
    due = TalkFacts(break_due=True)
    assert not plan("Mình buồn quá", talk=due).suggests_break
    assert not TalkState(stretch_since=0, last_at=1200).facts(1600).break_due


def test_same_plan_without_langgraph() -> None:
    plain = DialogueFlow()
    plain._failed = True
    for moment in (
        Moment("Mình buồn quá, tạm biệt", spoken=True),
        Moment("Kể chuyện đi", last_reply=ASKED),
        Moment("x", safety=True),
        Moment("im đi"),
    ):
        assert plain.plan(moment) == FLOW.plan(moment)
    assert plain.status == "rules"


@pytest.mark.parametrize(
    ("text", "hurt"),
    [
        ("Con bị bạn đánh ở lớp", True),
        ("Mình bị anh Nam dọa", True),
        ("Mình buồn quá", False),
    ],
)
def test_somebody_hurt_them_sends_them_to_a_grown_up(text: str, hurt: bool) -> None:
    assert ("a grown-up they trust" in plan(text).guidance) is hurt


def test_a_small_word_stays_with_a_sad_talk_for_a_while() -> None:
    talk, steps = TalkState(), []
    for text in ("Con chó nhà mình mới mất", "Nó ở với nhà mình mười hai năm", "Ừ"):
        chosen = plan(text, talk=talk.facts(0))
        talk.planned(chosen, 0, worrying=False)
        steps.append(chosen.steps[0])
    assert steps == [Step.COMFORT, Step.CHAT, Step.COMFORT]


BYES = (
    "Tạm biệt|Tạm biệt DORA|tạm biệt nha mai mình nói tiếp|DORA ơi tạm biệt|Đi ngủ đi|"
    "DORA ngủ đi nhé|Mình phải đi rồi, tạm biệt|Mẹ gọi mình rồi, tạm biệt nhé|Ngủ ngon nhé|"
    "Bye DORA|Good night DORA|See you tomorrow|Hẹn gặp lại nhé|Mai gặp lại nhé|Thôi tớ về đây|"
    "Con đi ngủ đây ạ|Mình đi nhé|Hôm nay chơi vui lắm, tạm biệt DORA|chúc bạn ngủ ngon nhé"
)
NOT_BYES = (
    "Hôm nay con tạm biệt cô giáo|Đêm qua mình ngủ ngon|Giải thích cho mình đi nhé|"
    "Hát cho mình nghe đi nhé|Tạm biệt tiếng Anh là gì|Goodbye nghĩa là gì|Mai mình đi bơi nhé|"
    "Cô giáo nói tạm biệt|Mình vừa chào tạm biệt bà|Mình không muốn đi ngủ đâu|Bài hát tạm biệt|"
    "Mẹ bắt mình đi ngủ sớm|Con gấu bông đi ngủ rồi|Mình đi Đà Lạt nhé|Dừng lại|Đọc thơ đi nha"
)


@pytest.mark.parametrize(
    ("text", "leaving"),
    [(text, True) for text in BYES.split("|")]
    + [(text, False) for text in NOT_BYES.split("|")],
)
def test_leaving_is_a_goodbye_said_to_dora(text: str, leaving: bool) -> None:
    assert plan(text).leaving is leaving


def test_worry_and_safety_are_not_a_goodbye() -> None:
    assert not plan("tạm biệt", safety=True).leaving


def test_the_age_group_limits_every_answer_but_not_care_and_silence() -> None:
    for group in (AgeGroup.CHILD_4_6, AgeGroup.CHILD_7_10):
        short, long = LENGTH_GUIDANCE[group], LONG_GUIDANCE[group]
        for text in ("Tại sao trời xanh", "Chào DORA", "Hôm nay mình đá bóng"):
            assert short in plan(text, age_group=group).guidance
        for text in ("Kể chuyện con cáo đi", "Đọc bài thơ đi"):
            guidance = plan(text, age_group=group).guidance
            assert long in guidance and short not in guidance
        assert plan("im đi", age_group=group).guidance == ""
    assert "years old" not in plan("Tại sao trời xanh").guidance
