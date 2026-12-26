from tutor.application.tts_pacing import SpeechPacer


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


LONG = (
    "Chúng thở bằng phổi, phải nổi lên mặt nước để hít thở, "
    "và khi ngủ thì chỉ cho một nửa não nghỉ thôi."
)


def _pacer_after_first_piece(
    clock: Clock, *, seconds_per_char: float, audio: float
) -> SpeechPacer:
    pacer = SpeechPacer(clock=clock)
    pacer.synthesized(chars=40, elapsed=40 * seconds_per_char)
    pacer.audio_sent(audio)
    return pacer


def test_first_piece_is_never_split() -> None:
    assert SpeechPacer(clock=Clock()).next_piece(LONG) == (LONG, "")


def test_sentence_is_kept_whole_when_queued_audio_covers_synthesis() -> None:
    clock = Clock()
    pacer = _pacer_after_first_piece(clock, seconds_per_char=0.01, audio=3.0)

    assert pacer.next_piece(LONG) == (LONG, "")


def test_slow_synthesis_splits_at_the_last_clause_that_fits() -> None:
    clock = Clock()
    # ~0.035 s/char: the whole sentence (~100 chars) needs ~3.5 s, but only
    # 2.0 s of audio is queued, so speak up to the second comma first.
    pacer = _pacer_after_first_piece(clock, seconds_per_char=0.035, audio=2.0)

    head, rest = pacer.next_piece(LONG)

    assert head == "Chúng thở bằng phổi, phải nổi lên mặt nước để hít thở,"
    assert rest == "và khi ngủ thì chỉ cho một nửa não nghỉ thôi."


def test_first_clause_is_used_when_no_clause_fits() -> None:
    clock = Clock()
    pacer = _pacer_after_first_piece(clock, seconds_per_char=0.035, audio=0.3)

    head, rest = pacer.next_piece(LONG)

    assert head == "Chúng thở bằng phổi,"
    assert rest.startswith("phải nổi lên")


def test_sentence_without_any_break_is_not_split() -> None:
    clock = Clock()
    pacer = _pacer_after_first_piece(clock, seconds_per_char=0.05, audio=0.5)
    sentence = "Mèo nhà bạn có lẽ chỉ hơi lười ăn mấy hôm nay thôi bạn ơi."

    assert pacer.next_piece(sentence) == (sentence, "")


def test_tiny_clause_pieces_are_not_split_off() -> None:
    clock = Clock()
    pacer = _pacer_after_first_piece(clock, seconds_per_char=0.05, audio=0.5)
    sentence = "Ừ, mình nghĩ cái này mai làm tiếp cũng được mà bạn."

    assert pacer.next_piece(sentence) == (sentence, "")


def test_queued_audio_drains_as_time_passes() -> None:
    clock = Clock()
    pacer = _pacer_after_first_piece(clock, seconds_per_char=0.01, audio=3.0)
    assert pacer.buffered_seconds() == 3.0

    clock.now += 2.5
    assert pacer.buffered_seconds() == 0.5

    clock.now += 5.0  # playback ran dry; new audio starts from now
    assert pacer.buffered_seconds() == 0.0
    pacer.audio_sent(1.0)
    assert pacer.buffered_seconds() == 1.0


def test_sentence_without_clause_marks_breaks_before_a_conjunction() -> None:
    clock = Clock()
    pacer = _pacer_after_first_piece(clock, seconds_per_char=0.05, audio=0.8)
    sentence = "Số nhiều là darts khi nói về trò chơi ném phi tiêu."

    assert pacer.next_piece(sentence) == (
        "Số nhiều là darts",
        "khi nói về trò chơi ném phi tiêu.",
    )


def test_clause_marks_are_preferred_over_conjunctions() -> None:
    clock = Clock()
    pacer = _pacer_after_first_piece(clock, seconds_per_char=0.035, audio=0.3)

    head, _ = pacer.next_piece(LONG)

    assert head == "Chúng thở bằng phổi,"
