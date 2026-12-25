from tutor.domain.language import conversation_language


def test_short_turn_without_language_signal_keeps_previous_turn_language() -> None:
    assert conversation_language("ok", "Mình vừa đi đá bóng về", default="en") == "vi"
    assert (
        conversation_language("See you?", "Hôm nay mình đi chơi phi tiêu", default="en")
        == "vi"
    )


def test_short_turn_without_history_uses_default_language() -> None:
    assert conversation_language("ok", None, default="en") == "en"
    assert conversation_language("ok", "", default="vi") == "vi"


def test_short_turn_after_english_turn_stays_english() -> None:
    assert conversation_language("ok", "I drew a big dinosaur", default="en") == "en"


def test_vietnamese_signal_in_current_turn_wins_over_history() -> None:
    assert conversation_language("Ừ", "I drew a big dinosaur", default="en") == "vi"


def test_longer_turn_is_judged_on_its_own_words() -> None:
    assert (
        conversation_language(
            "I drew a big dinosaur today", "Hôm nay vui quá", default="en"
        )
        == "en"
    )
