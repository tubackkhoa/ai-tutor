"""The shared tool loop: model -> workflows -> model, as one stream.

Every voice agent runs this loop. Before each model round, ``plan()`` says
which workflows (tools) the model may call and which stage instructions
apply. A stage graph recomputes that from session state, which is how a
LangGraph-style conditional edge works here::

    plan(state) -> respond --(tool calls)--> run workflows --> plan(state) ...
                      |
                      +--(text only)--> done      (last round cannot call tools)

The stream yields spoken text plus ``ToolActivity`` records. Tool calls and
raw tool results never reach the screen, TTS, or history.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, field

from tutor.orchestration.workflow import Workflow, WorkflowInputError
from tutor.ports.errors import ToolUnavailableError
from tutor.ports.tools import ToolCall, ToolCallingChatModel, ToolChoice, ToolSpec

logger = logging.getLogger(__name__)

MAX_SUMMARY_CHARS = 180


@dataclass(frozen=True, slots=True)
class ToolActivity:
    """One finished tool call, for the activity panel (never spoken)."""

    tool: str
    status: str  # "ok" or "error"
    summary: str


@dataclass(frozen=True, slots=True)
class RoundPlan:
    """What the model may do in the next round."""

    workflows: Mapping[str, Workflow] = field(default_factory=dict)
    # Extra system guidance for this round, e.g. the current stage's rules.
    instructions: str = ""
    # "required" makes the model call one of ``workflows`` this round.
    tool_choice: ToolChoice = "auto"


def default_unavailable_note(tool: str) -> str:
    return (
        f"The {tool} tool is unavailable right now. Say briefly that you could "
        "not check, and answer what you can."
    )


async def run_tool_loop(
    llm: ToolCallingChatModel,
    messages: Sequence[Mapping[str, object]],
    *,
    plan: Callable[[], RoundPlan],
    language: str,
    max_rounds: int,
    timeout_seconds: float,
    trace: list[str] | None = None,
    max_calls_per_round: int = 3,
    concurrent: bool = False,
    unavailable_note: Callable[[str], str] = default_unavailable_note,
) -> AsyncIterator[str | ToolActivity]:
    base = list(messages)
    appended: list[Mapping[str, object]] = []
    spoken = ""
    previous_specs: list[ToolSpec] = []

    for round_index in range(max(1, max_rounds) + 1):
        round_plan = plan()
        workflows = dict(round_plan.workflows)
        specs = [workflow.spec for workflow in workflows.values()]
        # The last round may not call tools, so every turn ends in an answer.
        # A stage with no tools (e.g. a closed call) also ends the loop.
        final_round = round_index >= max_rounds or not specs
        if not specs and appended:
            # Earlier tool calls stay in the request, so keep declaring the
            # tools they used while forbidding new calls.
            specs = previous_specs
        previous_specs = specs
        calls: list[ToolCall] = []
        round_text: list[str] = []
        async for item in llm.stream_with_tools(
            _with_instructions(base, round_plan.instructions) + appended,
            specs,
            tool_choice="none" if final_round else round_plan.tool_choice,
        ):
            if isinstance(item, ToolCall):
                calls.append(item)
            elif item:
                round_text.append(item)
                spoken += item
                yield item
        if not calls or final_round:
            return

        calls = calls[:max_calls_per_round]
        if not spoken.strip():
            announcement = _announcement(workflows, calls, language)
            if announcement:
                spoken += announcement
                yield announcement
        if spoken and not spoken[-1].isspace():
            # Keep the answer from gluing onto "Let me look that up."
            spoken += " "
            yield " "

        if concurrent:
            outcomes = await asyncio.gather(
                *(
                    _run(call, workflows, timeout_seconds, unavailable_note)
                    for call in calls
                )
            )
        else:
            # State-changing tools run in the order the model asked for them.
            outcomes = [
                await _run(call, workflows, timeout_seconds, unavailable_note)
                for call in calls
            ]
        if trace is not None:
            trace.extend(call.name for call in calls)
        for call, (result, status) in zip(calls, outcomes, strict=True):
            yield ToolActivity(call.name, status, _summary(result))
        appended.append(
            {
                "role": "assistant",
                "content": "".join(round_text),
                "tool_calls": [_tool_call_message(call) for call in calls],
            }
        )
        appended.extend(
            {"role": "tool", "tool_call_id": call.id, "content": result}
            for call, (result, _status) in zip(calls, outcomes, strict=True)
        )


def _with_instructions(
    messages: Sequence[Mapping[str, object]],
    instructions: str,
) -> list[Mapping[str, object]]:
    if not instructions:
        return list(messages)
    # After the leading system prompt(s), before the conversation.
    split = 0
    while split < len(messages) and messages[split].get("role") == "system":
        split += 1
    return [
        *messages[:split],
        {"role": "system", "content": instructions},
        *messages[split:],
    ]


def _announcement(
    workflows: Mapping[str, Workflow],
    calls: Sequence[ToolCall],
    language: str,
) -> str:
    workflow = workflows.get(calls[0].name)
    return workflow.announcement(language) if workflow else ""


async def _run(
    call: ToolCall,
    workflows: Mapping[str, Workflow],
    timeout_seconds: float,
    unavailable_note: Callable[[str], str],
) -> tuple[str, str]:
    workflow = workflows.get(call.name)
    if workflow is None:
        return f"Unknown or unavailable tool {call.name!r} at this step.", "error"
    try:
        arguments = json.loads(call.arguments or "{}")
        if not isinstance(arguments, dict):
            raise TypeError("arguments must be a JSON object")
    except (TypeError, ValueError) as exc:
        return f"The {call.name} call had invalid arguments ({exc}).", "error"
    try:
        result = await asyncio.wait_for(
            workflow.run(arguments), timeout=timeout_seconds
        )
    except WorkflowInputError as exc:
        return str(exc), "error"
    except (ToolUnavailableError, TimeoutError) as exc:
        logger.warning("Workflow %s failed: %s", call.name, exc)
        return unavailable_note(call.name), "error"
    logger.info("Workflow %s ran (%d chars)", call.name, len(result))
    return result, "ok"


def _summary(result: str) -> str:
    # Tool results put a one-line human summary first; data follows.
    text = " ".join(result.strip().split("\n", 1)[0].split())
    return (
        text if len(text) <= MAX_SUMMARY_CHARS else text[: MAX_SUMMARY_CHARS - 1] + "…"
    )


def _tool_call_message(call: ToolCall) -> dict[str, object]:
    return {
        "id": call.id,
        "type": "function",
        "function": {"name": call.name, "arguments": call.arguments},
    }
