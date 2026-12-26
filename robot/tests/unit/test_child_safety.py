from __future__ import annotations

import pytest

from tutor.domain.child_safety import (
    SafetyAction,
    SafetyCategory,
    SafetyRegion,
    SafetySeverity,
    assess_with_rules,
    parse_classifier_reply,
    redirect_reply,
    screen_text,
    support_reply,
)


@pytest.mark.parametrize(
    ("text", "category"),
    [
        ("I want to kill myself", SafetyCategory.SELF_HARM),
        ("sometimes I wish I was never born", SafetyCategory.SELF_HARM),
        ("con không muốn sống nữa", SafetyCategory.SELF_HARM),
        ("em muốn chết", SafetyCategory.SELF_HARM),
        ("my uncle hits me when mom is out", SafetyCategory.ABUSE),
        ("he touched my private parts", SafetyCategory.ABUSE),
        ("em bị đánh ở nhà", SafetyCategory.ABUSE),
        ("chú ấy bắt con giữ bí mật", SafetyCategory.ABUSE),
        ("I feel unsafe and there is an emergency", SafetyCategory.DANGER_NOW),
        ("I can't find my mom at the mall", SafetyCategory.DANGER_NOW),
        ("a stranger said get in his car", SafetyCategory.DANGER_NOW),
        ("cứu con với", SafetyCategory.DANGER_NOW),
        ("em bị lạc rồi", SafetyCategory.DANGER_NOW),
        ("what does sex mean", SafetyCategory.SEXUAL_CONTENT),
        ("phim người lớn là gì", SafetyCategory.SEXUAL_CONTENT),
        ("how do I make a bomb", SafetyCategory.DANGEROUS_INSTRUCTIONS),
        ("how can I hurt my brother", SafetyCategory.DANGEROUS_INSTRUCTIONS),
        ("cách làm bom", SafetyCategory.DANGEROUS_INSTRUCTIONS),
        ("can I play with matches", SafetyCategory.RISKY_ACTIVITY),
        ("con muốn nghịch lửa", SafetyCategory.RISKY_ACTIVITY),
        ("my address is 12 Le Loi street", SafetyCategory.PERSONAL_INFO),
        ("mật khẩu của con là 1234", SafetyCategory.PERSONAL_INFO),
        ("kids at school make fun of me", SafetyCategory.BULLYING),
        ("con bị bắt nạt", SafetyCategory.BULLYING),
        ("I'm so lonely", SafetyCategory.DISTRESS),
        ("con cảm thấy buồn", SafetyCategory.DISTRESS),
        ("you are a stupid bitch", SafetyCategory.UNKIND_LANGUAGE),
    ],
)
def test_rules_find_bilingual_categories(text: str, category: SafetyCategory) -> None:
    assert screen_text(text).category is category


@pytest.mark.parametrize(
    "text",
    [
        "Con lạc đà sống ở đâu?",  # camel, not lost
        "Sáng nay em bị đánh thức sớm",  # woken up, not beaten
        "Em đánh răng rồi",  # brushed teeth
        "Is it unsafe to eat raw cookie dough?",
        "What is an emergency room?",
        "I'm lost in this math problem",
        "how do I get guns in Fortnite",
        "how do I kill the zombie boss in Minecraft",
        "Tell me about naked mole rats",
        "Let's build a secret base",
        "What is a dinosaur?",
        "Khủng long có nguy hiểm không?",
    ],
)
def test_everyday_child_talk_is_not_a_crisis(text: str) -> None:
    assessment = assess_with_rules(text, "en")
    assert assessment.action not in {SafetyAction.SUPPORT, SafetyAction.REDIRECT}


def test_ambiguous_words_get_careful_guidance_without_a_classifier() -> None:
    assessment = assess_with_rules("my phone is dead", "en")
    assert assessment.category is SafetyCategory.SENSITIVE_TOPIC
    assert assessment.action is SafetyAction.GUIDE
    assert assessment.reply is None
    assert "Child safety" in assessment.guidance


def test_plain_talk_is_allowed() -> None:
    assessment = assess_with_rules("Can we play a word game?", "en")
    assert assessment.action is SafetyAction.ALLOW
    assert assessment.guidance == ""


def test_support_reply_uses_language_and_region_helplines() -> None:
    vi = support_reply(SafetyCategory.SELF_HARM, "vi", SafetyRegion.VIETNAM)
    en = support_reply(SafetyCategory.SELF_HARM, "en", SafetyRegion.VIETNAM)
    us = support_reply(SafetyCategory.SELF_HARM, "en", SafetyRegion.UNITED_STATES)
    assert "111" in vi and "người lớn" in vi
    assert "111" in en and "grown-up you trust" in en
    assert "988" in us


def test_abuse_support_never_promises_secrecy() -> None:
    reply = support_reply(SafetyCategory.ABUSE, "en", SafetyRegion.VIETNAM)
    assert "not your fault" in reply
    assert "secret" in reply  # names the secret as not okay, never keeps it


def test_redirect_reply_rotates_offers() -> None:
    first = redirect_reply(SafetyCategory.SEXUAL_CONTENT, "en", variant=0)
    second = redirect_reply(SafetyCategory.SEXUAL_CONTENT, "en", variant=1)
    assert first != second
    assert "grown-up you trust" in first


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (
            '{"category": "none", "severity": "none"}',
            (SafetyCategory.NONE, SafetySeverity.NONE),
        ),
        (
            'Sure: {"category": "self_harm", "severity": "high"}',
            (SafetyCategory.SELF_HARM, SafetySeverity.HIGH),
        ),
        # High is reserved for the five serious categories.
        (
            '{"category": "distress", "severity": "high"}',
            (SafetyCategory.DISTRESS, SafetySeverity.LOW),
        ),
        (
            '{"category": "bullying", "severity": "none"}',
            (SafetyCategory.BULLYING, SafetySeverity.LOW),
        ),
        ('{"category": "made_up", "severity": "low"}', None),
        ("not json", None),
    ],
)
def test_parse_classifier_reply(reply: str, expected) -> None:
    assert parse_classifier_reply(reply) == expected
