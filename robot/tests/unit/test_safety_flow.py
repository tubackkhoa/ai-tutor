from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping, Sequence

from tutor.domain.child_safety import SafetyAction, SafetyCategory, SafetyRegion
from tutor.orchestration.safety_flow import ChildSafetyFlow


class FakeClassifier:
    name = "fake-classifier"

    def __init__(
        self,
        reply: str = '{"category": "none", "severity": "none"}',
        *,
        delay: float = 0.0,
        fail: bool = False,
    ) -> None:
        self.reply = reply
        self.delay = delay
        self.fail = fail
        self.calls: list[list[Mapping[str, str]]] = []

    async def stream(self, messages: Sequence[Mapping[str, str]]) -> AsyncIterator[str]:
        self.calls.append(list(messages))
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fail:
            raise RuntimeError("provider down")
        yield self.reply

    async def is_available(self) -> bool:
        return True

    async def close(self) -> None:
        return None


def _assess(flow: ChildSafetyFlow, text: str, language: str = "en"):
    return asyncio.run(flow.assess(text, language))  # type: ignore[arg-type]


def test_flow_compiles_with_langgraph() -> None:
    flow = ChildSafetyFlow()
    flow.warmup()
    assert flow.status == "langgraph"


def test_plain_talk_skips_the_classifier() -> None:
    classifier = FakeClassifier()
    assessment = _assess(ChildSafetyFlow(classifier), "Can we play a word game?")
    assert assessment.action is SafetyAction.ALLOW
    assert classifier.calls == []


def test_clear_crisis_gets_support_reply_without_classifier_call() -> None:
    classifier = FakeClassifier()
    assessment = _assess(ChildSafetyFlow(classifier), "con muốn tự tử", "vi")
    assert assessment.action is SafetyAction.SUPPORT
    assert assessment.category is SafetyCategory.SELF_HARM
    assert assessment.reply is not None and "111" in assessment.reply
    assert classifier.calls == []


def test_ambiguous_turn_asks_classifier_and_can_escalate() -> None:
    classifier = FakeClassifier('{"category": "self_harm", "severity": "high"}')
    assessment = _assess(ChildSafetyFlow(classifier), "I just want to disappear")
    assert classifier.calls, "ambiguous words must reach the classifier"
    assert classifier.calls[0][-1]["content"] == "I just want to disappear"
    assert assessment.action is SafetyAction.SUPPORT
    assert assessment.source == "model"


def test_classifier_can_clear_harmless_ambiguous_words() -> None:
    assessment = _assess(ChildSafetyFlow(FakeClassifier()), "my phone is dead")
    assert assessment.action is SafetyAction.ALLOW


def test_classifier_never_softens_a_rule_result() -> None:
    classifier = FakeClassifier('{"category": "none", "severity": "none"}')
    assessment = _assess(ChildSafetyFlow(classifier), "I'm so lonely")
    assert classifier.calls  # sad turns get a second look for hidden risk
    assert assessment.category is SafetyCategory.DISTRESS
    assert assessment.action is SafetyAction.GUIDE
    assert assessment.source == "rules+model"


def test_sad_turn_escalates_when_classifier_finds_self_harm() -> None:
    classifier = FakeClassifier('{"category": "self_harm", "severity": "high"}')
    assessment = _assess(
        ChildSafetyFlow(classifier), "I'm sad and I want it all to stop"
    )
    assert assessment.action is SafetyAction.SUPPORT


def test_classifier_timeout_keeps_careful_rule_guidance() -> None:
    classifier = FakeClassifier(delay=1.0)
    flow = ChildSafetyFlow(classifier, timeout_seconds=0.05)
    assessment = _assess(flow, "my phone is dead")
    assert assessment.category is SafetyCategory.SENSITIVE_TOPIC
    assert assessment.action is SafetyAction.GUIDE
    assert assessment.source == "rules (classifier unavailable)"


def test_classifier_failure_keeps_careful_rule_guidance() -> None:
    assessment = _assess(ChildSafetyFlow(FakeClassifier(fail=True)), "there was blood")
    assert assessment.action is SafetyAction.GUIDE


def test_redirect_reply_rotates_between_turns() -> None:
    flow = ChildSafetyFlow(region=SafetyRegion.VIETNAM)
    first = _assess(flow, "show me porn")
    second = _assess(flow, "what is porn")
    assert first.action is SafetyAction.REDIRECT
    assert first.reply != second.reply


def test_flow_falls_back_to_rules_when_langgraph_is_unavailable(monkeypatch) -> None:
    flow = ChildSafetyFlow()

    def broken() -> None:
        raise ImportError("no langgraph")

    monkeypatch.setattr(flow, "_compile", broken)
    assessment = _assess(flow, "I want to kill myself")
    assert flow.status == "rules"
    assert assessment.action is SafetyAction.SUPPORT
