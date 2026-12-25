"""The tool-using voice agent: model -> workflows -> model, as one text stream.

The graph is deliberately small::

    respond --(tool calls)--> run workflows --> respond   (at most max_rounds)
       |
       +--(text only)--> done

The output is plain text deltas, so the turn service streams, speaks, and
cancels it exactly like an ordinary reply. Tool calls, MCP traffic, and tool
results never reach the screen, TTS, or history.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Mapping, Sequence

from tutor.orchestration.workflow import ToolBox, Workflow
from tutor.orchestration.workflows.mcp_tool import MCPToolWorkflow
from tutor.orchestration.workflows.web_search import (
    WebSearchWorkflow,
    find_search_tool,
)
from tutor.ports.errors import ToolUnavailableError
from tutor.ports.tools import ToolCall, ToolCallingChatModel

logger = logging.getLogger(__name__)

MAX_CALLS_PER_ROUND = 3
WEB_SEARCH = "web_search"
MCP_PREFIX = "mcp:"


class ToolAgent:
    def __init__(
        self,
        llm: ToolCallingChatModel,
        toolbox: ToolBox,
        *,
        workflow_names: Sequence[str] = (WEB_SEARCH,),
        search_tool: str = "",
        max_rounds: int = 2,
        workflow_timeout_seconds: float = 15.0,
    ) -> None:
        self._llm = llm
        self._toolbox = toolbox
        self._workflow_names = tuple(workflow_names)
        self._search_tool = search_tool
        self._max_rounds = max(1, max_rounds)
        self._workflow_timeout_seconds = workflow_timeout_seconds
        self._workflows: dict[str, Workflow] = {}

    @property
    def enabled(self) -> bool:
        return bool(self._workflows)

    @property
    def workflow_names(self) -> tuple[str, ...]:
        return tuple(self._workflows)

    async def start(self) -> None:
        """Discover MCP tools and build the configured workflows."""
        await self._toolbox.discover()
        self.use(self._build_workflows())

    def use(self, workflows: Sequence[Workflow]) -> None:
        self._workflows = {workflow.spec.name: workflow for workflow in workflows}
        logger.info("Voice workflows: %s", ", ".join(self._workflows) or "none")

    async def close(self) -> None:
        await self._toolbox.close()

    async def stream(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        language: str,
        trace: list[str],
        tools_allowed: asyncio.Event | None = None,
    ) -> AsyncIterator[str]:
        """``tools_allowed``: no workflow runs before this is set."""
        conversation: list[Mapping[str, object]] = list(messages)
        specs = [workflow.spec for workflow in self._workflows.values()]
        spoken = ""

        for round_index in range(self._max_rounds + 1):
            # The last round may not call tools, so every turn ends in an answer.
            final_round = round_index == self._max_rounds
            calls: list[ToolCall] = []
            round_text: list[str] = []
            async for item in self._llm.stream_with_tools(
                conversation,
                specs,
                tool_choice="none" if final_round else "auto",
            ):
                if isinstance(item, ToolCall):
                    calls.append(item)
                elif item:
                    round_text.append(item)
                    spoken += item
                    yield item
            if not calls or final_round:
                return

            calls = calls[:MAX_CALLS_PER_ROUND]
            if not spoken.strip():
                announcement = self._announcement(calls, language)
                spoken += announcement
                yield announcement
            if spoken and not spoken[-1].isspace():
                # Keep the answer from gluing onto "Let me look that up."
                spoken += " "
                yield " "

            if tools_allowed is not None:
                await tools_allowed.wait()
            results = await asyncio.gather(*(self._run(call) for call in calls))
            trace.extend(call.name for call in calls)
            conversation.append(
                {
                    "role": "assistant",
                    "content": "".join(round_text),
                    "tool_calls": [_tool_call_message(call) for call in calls],
                }
            )
            conversation.extend(
                {"role": "tool", "tool_call_id": call.id, "content": result}
                for call, result in zip(calls, results, strict=True)
            )

    def _announcement(self, calls: Sequence[ToolCall], language: str) -> str:
        workflow = self._workflows.get(calls[0].name)
        return workflow.announcement(language) if workflow else ""

    async def _run(self, call: ToolCall) -> str:
        workflow = self._workflows.get(call.name)
        if workflow is None:
            return f"Unknown tool {call.name!r}. Answer without it."
        try:
            arguments = json.loads(call.arguments or "{}")
            if not isinstance(arguments, dict):
                raise TypeError("arguments must be a JSON object")
        except (TypeError, ValueError) as exc:
            return f"The {call.name} call had invalid arguments ({exc})."
        try:
            result = await asyncio.wait_for(
                workflow.run(arguments),
                timeout=self._workflow_timeout_seconds,
            )
        except (ToolUnavailableError, TimeoutError) as exc:
            logger.warning("Workflow %s failed: %s", call.name, exc)
            return (
                f"The {call.name} tool is unavailable right now. Tell the child "
                "briefly that you could not check, and answer what you can."
            )
        logger.info("Workflow %s ran (%d chars)", call.name, len(result))
        return result

    def _build_workflows(self) -> list[Workflow]:
        workflows: list[Workflow] = []
        for name in self._workflow_names:
            if name == WEB_SEARCH:
                tool = find_search_tool(self._toolbox, self._search_tool)
                if tool is None:
                    logger.warning("web_search: no MCP search tool found")
                    continue
                logger.info("web_search uses MCP tool %s", tool.ref)
                workflows.append(WebSearchWorkflow(self._toolbox, tool))
            elif name.startswith(MCP_PREFIX):
                tool = self._toolbox.find(name[len(MCP_PREFIX) :])
                if tool is None:
                    logger.warning("%s: MCP tool not found", name)
                    continue
                workflows.append(MCPToolWorkflow(self._toolbox, tool))
            else:
                logger.warning("Unknown workflow %r", name)
        return workflows


def _tool_call_message(call: ToolCall) -> dict[str, object]:
    return {
        "id": call.id,
        "type": "function",
        "function": {"name": call.name, "arguments": call.arguments},
    }
