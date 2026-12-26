from __future__ import annotations

import pytest

from tutor.domain.transcript_gate import assess_transcript


@pytest.mark.parametrize(
    ("text", "language", "confidence", "reason"),
    [
        ("", "en", None, "no_words"),
        ("...", "en", None, "no_words"),
        ("你好", "en", -0.2, "foreign_script"),
        ("Привет", "en", -0.2, "foreign_script"),
        ("LAUGHTER", "en", -1.1, "sound_tag"),
        ("[Music]", "en", -0.3, "sound_tag"),
        ("(laughs)", "en", -0.3, "sound_tag"),
        ("Thanks for watching!", "en", -0.4, "known_hallucination"),
        ("Cảm ơn các bạn đã theo dõi.", "vi", -0.1, "known_hallucination"),
        ("Uh, um...", "en", -0.3, "filler"),
        ("Ờ", "vi", -0.1, "filler"),
        ("Hey! Hey! Hey! Hey!", "en", -0.7, "repetition"),
        ("AHHH! AHHH! AHHH!", "en", -0.5, "repetition"),
        ("Awwwwwww", "en", -0.6, "repetition"),
        ("Mới là chuyển sang", "vi", -1.1, "low_confidence"),
        ("I'd like to come to town", "en", -1.2, "low_confidence"),
    ],
)
def test_noise_like_transcripts_are_rejected(
    text: str, language: str, confidence: float | None, reason: str
) -> None:
    verdict = assess_transcript(text, language=language, confidence=confidence)
    assert not verdict.accepted
    assert verdict.reason == reason


@pytest.mark.parametrize(
    ("text", "language", "confidence"),
    [
        # Short answers mean something after DORA asks a question.
        ("Yes", "en", -0.4),
        ("No!", "en", -0.5),
        ("Ừ", "vi", -0.3),
        ("Không", "vi", -0.1),
        ("DORA", "en", -0.5),
        ("Thank you", "en", -0.4),
        # Child speech decoded with modest confidence (calibration clips).
        ("I like to play toys.", "en", -0.64),
        ("I am Tommy. I am six.", "en", -0.6),
        ("Bạn ơi, con mèo đang ngủ.", "vi", -0.28),
        # The same word twice is speech, not a decoder loop.
        ("No no", "en", -0.5),
        # Unknown confidence never rejects real words.
        ("Tell me a story", "en", None),
    ],
)
def test_meaningful_transcripts_are_kept(
    text: str, language: str, confidence: float | None
) -> None:
    assert assess_transcript(text, language=language, confidence=confidence).accepted


def test_thresholds_are_per_language() -> None:
    assert assess_transcript("Xin chào", language="vi", confidence=-0.5).reason == (
        "low_confidence"
    )
    assert assess_transcript("Hello there", language="en", confidence=-0.5).accepted
    assert assess_transcript(
        "Hello there", language="en", confidence=-0.5, min_confidence={"en": -0.4}
    ).reason == ("low_confidence")


@pytest.mark.parametrize(
    ("env", "expected_en", "expected_vi"),
    [
        ({}, -1.0, -0.45),
        ({"STT_ENGINE_EN": "sherpa_parakeet"}, -0.4, -0.45),
        (
            {"STT_ENGINE_EN": "sherpa_parakeet", "STT_MIN_CONFIDENCE_EN": "-0.3"},
            -0.3,
            -0.45,
        ),
        ({"STT_MIN_CONFIDENCE_VI": ""}, -1.0, -0.45),
    ],
)
def test_confidence_threshold_defaults_follow_the_engine(
    env: dict[str, str], expected_en: float, expected_vi: float
) -> None:
    from pathlib import Path

    from tutor.config import Settings

    settings = Settings.from_env(root=Path(__file__).parents[3], env=env)
    assert settings.stt_min_confidence_en == expected_en
    assert settings.stt_min_confidence_vi == expected_vi
