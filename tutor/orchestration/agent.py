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

import logging
from collections.abc import AsyncIterator, Mapping, Sequence

from tutor.orchestration.loop import RoundPlan, run_tool_loop
from tutor.orchestration.workflow import ToolBox, Workflow
from tutor.orchestration.workflows.mcp_tool import MCPToolWorkflow
from tutor.orchestration.workflows.web_search import (
    WebSearchWorkflow,
    find_search_tool,
)
from tutor.ports.tools import ToolCallingChatModel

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
    ) -> AsyncIterator[str]:
        async for item in run_tool_loop(
            self._llm,
            messages,
            plan=lambda: RoundPlan(self._workflows),
            language=language,
            max_rounds=self._max_rounds,
            timeout_seconds=self._workflow_timeout_seconds,
            trace=trace,
            max_calls_per_round=MAX_CALLS_PER_ROUND,
            concurrent=True,
            unavailable_note=_child_unavailable_note,
        ):
            if isinstance(item, str):
                yield item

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


def _child_unavailable_note(tool: str) -> str:
    return (
        f"The {tool} tool is unavailable right now. Tell the child briefly that "
        "you could not check, and answer what you can."
    )
