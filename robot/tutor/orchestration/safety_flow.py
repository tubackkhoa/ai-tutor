"""Child-safety flow for each turn, as a LangGraph state graph.

```text
START -> screen --(nothing found)----------------------------> allow -> END
           |---(ambiguous words, or sad/bullied + classifier)-> classify
           +---(clear rule match)------------------------------> decide
classify -> decide --(self-harm, abuse, danger now)---> support  -> END
                   |-(sexual, dangerous instructions)-> redirect -> END
                   |-(other sensitive categories)-----> guide    -> END
                   +-(classifier says harmless)-------> allow    -> END
```

- ``screen`` runs the bilingual rules in ``tutor/domain/child_safety.py``.
- ``classify`` asks a low-temperature model only about ambiguous turns
  ("my phone is dead" vs "I wish I was dead"). It may escalate a rule result,
  never soften it, and any failure or timeout keeps the rule result.
- ``support`` and ``redirect`` produce a fixed, gentle reply, so the voice
  model is not called. ``guide`` adds category guidance to the voice model.

LangGraph is imported only when the graph is first compiled (at startup), so
tests and tools that never build the flow do not pay for it. If it cannot be
imported, ``assess`` falls back to the same rules without the graph.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any, TypedDict

from tutor.domain.child_safety import (
    ESCALATION_CANDIDATES,
    SAFETY_CLASSIFIER_PROMPT,
    SafetyAction,
    SafetyAssessment,
    SafetyCategory,
    SafetyRegion,
    SafetySeverity,
    action_for,
    allow,
    assess_with_rules,
    build_assessment,
    more_severe,
    parse_classifier_reply,
    screen_text,
)
from tutor.domain.language import SupportedLanguage
from tutor.ports.llm import StreamingChatModel

logger = logging.getLogger(__name__)

MAX_CLASSIFIER_CHARS = 600


class SafetyState(TypedDict, total=False):
    text: str
    language: SupportedLanguage
    category: SafetyCategory
    severity: SafetySeverity
    watch: bool
    source: str
    assessment: SafetyAssessment


class ChildSafetyFlow:
    """Assess one child message and decide how DORA should respond."""

    def __init__(
        self,
        classifier: StreamingChatModel | None = None,
        *,
        region: SafetyRegion = SafetyRegion.VIETNAM,
        timeout_seconds: float = 3.0,
    ) -> None:
        self._classifier = classifier
        self._region = region
        self._timeout_seconds = timeout_seconds
        self._graph: Any | None = None
        self._graph_error: str | None = None
        self._compile_lock = threading.Lock()
        self._redirects = 0

    @property
    def uses_classifier(self) -> bool:
        return self._classifier is not None

    @property
    def status(self) -> str:
        if self._graph is not None:
            return "langgraph"
        if self._graph_error is not None:
            return "rules"
        return "not_started"

    def warmup(self) -> None:
        """Compile the graph once; LangGraph's import is slow on small devices."""
        self._get_graph()

    async def assess(self, text: str, language: SupportedLanguage) -> SafetyAssessment:
        graph = self._graph
        if graph is None and self._graph_error is None:
            graph = await asyncio.to_thread(self._get_graph)
        if graph is None:
            return assess_with_rules(text, language, self._region)
        state: SafetyState = await graph.ainvoke({"text": text, "language": language})
        return state["assessment"]

    def _get_graph(self) -> Any | None:
        if self._graph is not None or self._graph_error is not None:
            return self._graph
        with self._compile_lock:
            if self._graph is None and self._graph_error is None:
                try:
                    self._graph = self._compile()
                except Exception as exc:
                    self._graph_error = f"{type(exc).__name__}: {exc}"
                    logger.exception("Safety flow unavailable; using rules only")
        return self._graph

    def _compile(self) -> Any:
        from langgraph.graph import END, START, StateGraph

        graph = StateGraph(SafetyState)
        graph.add_node("screen", self._screen)
        graph.add_node("classify", self._classify)
        graph.add_node("decide", self._decide)
        graph.add_node("support", self._support)
        graph.add_node("redirect", self._redirect)
        graph.add_node("guide", self._guide)
        graph.add_node("allow", self._allow)

        graph.add_edge(START, "screen")
        graph.add_conditional_edges(
            "screen",
            self._after_screen,
            {"allow": "allow", "classify": "classify", "decide": "decide"},
        )
        graph.add_edge("classify", "decide")
        graph.add_conditional_edges(
            "decide",
            self._after_decide,
            {
                "support": "support",
                "redirect": "redirect",
                "guide": "guide",
                "allow": "allow",
            },
        )
        for node in ("support", "redirect", "guide", "allow"):
            graph.add_edge(node, END)
        return graph.compile()

    # -- nodes ---------------------------------------------------------------

    async def _screen(self, state: SafetyState) -> SafetyState:
        screen = screen_text(state["text"])
        return {
            "category": screen.category,
            "severity": screen.severity,
            "watch": screen.watch,
            "source": "rules",
        }

    def _after_screen(self, state: SafetyState) -> str:
        category = state["category"]
        ambiguous = category is SafetyCategory.NONE and state["watch"]
        if category is SafetyCategory.NONE and not ambiguous:
            return "allow"
        if self._classifier is not None and (
            ambiguous or category in ESCALATION_CANDIDATES
        ):
            return "classify"
        return "decide"

    async def _classify(self, state: SafetyState) -> SafetyState:
        verdict = await self._ask_classifier(state["text"])
        if verdict is None:
            return {"source": "rules (classifier unavailable)"}
        if state["category"] is SafetyCategory.NONE:
            category, severity = verdict
            return {"category": category, "severity": severity, "source": "model"}
        category, severity = more_severe(
            (state["category"], state["severity"]),
            verdict,
        )
        return {"category": category, "severity": severity, "source": "rules+model"}

    async def _decide(self, state: SafetyState) -> SafetyState:
        category, severity = state["category"], state["severity"]
        if (
            category is SafetyCategory.NONE
            and state["watch"]
            and state["source"] != "model"
        ):
            # Ambiguous words and no classifier verdict: answer, but carefully.
            category, severity = SafetyCategory.SENSITIVE_TOPIC, SafetySeverity.LOW
        return {"category": category, "severity": severity}

    def _after_decide(self, state: SafetyState) -> str:
        action = action_for(state["category"], state["severity"])
        return {
            SafetyAction.SUPPORT: "support",
            SafetyAction.REDIRECT: "redirect",
            SafetyAction.GUIDE: "guide",
            SafetyAction.ALLOW: "allow",
        }[action]

    async def _support(self, state: SafetyState) -> SafetyState:
        return {"assessment": self._assessment(state)}

    async def _redirect(self, state: SafetyState) -> SafetyState:
        # Rotate the offered activity so repeated redirects do not sound canned.
        self._redirects += 1
        return {"assessment": self._assessment(state, variant=self._redirects - 1)}

    async def _guide(self, state: SafetyState) -> SafetyState:
        return {"assessment": self._assessment(state)}

    async def _allow(self, state: SafetyState) -> SafetyState:
        return {
            "assessment": allow(state["language"], source=state.get("source", "rules"))
        }

    # -- helpers -------------------------------------------------------------

    def _assessment(self, state: SafetyState, *, variant: int = 0) -> SafetyAssessment:
        return build_assessment(
            state["category"],
            state["severity"],
            language=state["language"],
            region=self._region,
            source=state["source"],
            variant=variant,
        )

    async def _ask_classifier(
        self,
        text: str,
    ) -> tuple[SafetyCategory, SafetySeverity] | None:
        classifier = self._classifier
        if classifier is None:
            return None
        messages = [
            {"role": "system", "content": SAFETY_CLASSIFIER_PROMPT},
            {"role": "user", "content": text[:MAX_CLASSIFIER_CHARS]},
        ]

        async def collect() -> str:
            parts: list[str] = []
            async for delta in classifier.stream(messages):
                parts.append(delta)
            return "".join(parts)

        try:
            reply = await asyncio.wait_for(collect(), timeout=self._timeout_seconds)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - timeouts and provider errors
            logger.warning("Safety classifier failed: %s", type(exc).__name__)
            return None
        return parse_classifier_reply(reply)
