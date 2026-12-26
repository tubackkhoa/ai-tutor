"""Expose one MCP tool to the voice model as-is (configured by name)."""

from __future__ import annotations

import json
from collections.abc import Mapping

from tutor.orchestration.workflow import (
    UNTRUSTED_NOTE,
    DiscoveredTool,
    ToolBox,
    function_name,
)
from tutor.ports.tools import ToolSpec

MAX_RESULT_CHARS = 3_500


class MCPToolWorkflow:
    """A pass-through workflow, e.g. ``mcp:weather.get_forecast``."""

    def __init__(self, toolbox: ToolBox, tool: DiscoveredTool) -> None:
        self._toolbox = toolbox
        self._tool = tool
        self._spec = ToolSpec(
            name=function_name(f"{tool.server}_{tool.spec.name}"),
            description=tool.spec.description or f"The {tool.spec.name} tool.",
            parameters=tool.spec.parameters,
        )

    @property
    def spec(self) -> ToolSpec:
        return self._spec

    def announcement(self, language: str) -> str:
        return "Để mình kiểm tra nhé." if language == "vi" else "Let me check."

    async def run(self, arguments: Mapping[str, object]) -> str:
        text = await self._toolbox.call(self._tool, arguments)
        arguments_text = json.dumps(dict(arguments), ensure_ascii=False)[:300]
        return (
            f"Result of {self._tool.spec.name}({arguments_text}). {UNTRUSTED_NOTE}\n"
            f"{text[:MAX_RESULT_CHARS] or '(empty result)'}"
        )
