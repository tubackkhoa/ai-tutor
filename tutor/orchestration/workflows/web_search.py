"""Web search workflow: one MCP search call, trimmed to what a voice answer needs."""

from __future__ import annotations

import re
from collections.abc import Mapping

from tutor.application.memory_manager import SENSITIVE_PATTERNS
from tutor.orchestration.workflow import UNTRUSTED_NOTE, DiscoveredTool, ToolBox
from tutor.ports.tools import ToolSpec

MAX_QUERY_CHARS = 200
MAX_RESULT_CHARS = 3_500
RESULT_COUNT = 5
_QUERY_KEYS = ("query", "q", "search_query", "searchQuery", "search_term", "text")
_COUNT_KEYS = ("max_results", "num_results", "numResults", "count", "limit")
# Common names of search tools in public MCP servers, best match first.
_SEARCH_TOOL_HINTS = ("web_search", "search_web", "websearch", "search")

SPEC = ToolSpec(
    name="web_search",
    description=(
        "Look up current or recent information on the internet: news, sports "
        "results, weather, events, prices, new releases, or any fact that may "
        "have changed since your training. Not for things you already know "
        "well. The query must be short and contain no personal details about "
        "the child."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "A short search query, e.g. 'Artemis II launch date'.",
            }
        },
        "required": ["query"],
    },
)


class WebSearchWorkflow:
    def __init__(self, toolbox: ToolBox, tool: DiscoveredTool) -> None:
        self._toolbox = toolbox
        self._tool = tool

    @property
    def spec(self) -> ToolSpec:
        return SPEC

    @property
    def tool(self) -> DiscoveredTool:
        return self._tool

    def announcement(self, language: str) -> str:
        return (
            "Để mình tìm trên mạng nhé."
            if language == "vi"
            else ("Let me look that up.")
        )

    async def run(self, arguments: Mapping[str, object]) -> str:
        query = re.sub(r"\s+", " ", str(arguments.get("query", ""))).strip()
        if not query:
            return "No search was run: the query was empty."
        if any(pattern.search(query) for pattern in SENSITIVE_PATTERNS):
            return (
                "No search was run: the query contained personal or sensitive "
                "details. Answer without searching."
            )
        query = query[:MAX_QUERY_CHARS]
        text = await self._toolbox.call(self._tool, self._arguments(query))
        if not text:
            return f"The web search for {query!r} found nothing."
        return (
            f"Web search results for {query!r}. {UNTRUSTED_NOTE}\n"
            f"{text[:MAX_RESULT_CHARS]}"
        )

    def _arguments(self, query: str) -> dict[str, object]:
        properties = _properties(self._tool.spec.parameters)
        query_key = next((key for key in _QUERY_KEYS if key in properties), None)
        if query_key is None:
            query_key = _first_required_string(self._tool.spec.parameters) or "query"
        arguments: dict[str, object] = {query_key: query}
        count_key = next((key for key in _COUNT_KEYS if key in properties), None)
        if count_key is not None:
            arguments[count_key] = RESULT_COUNT
        return arguments


def find_search_tool(toolbox: ToolBox, preferred: str = "") -> DiscoveredTool | None:
    """The configured search tool, or the best-named search tool discovered."""
    if preferred:
        return toolbox.find(preferred)
    for hint in _SEARCH_TOOL_HINTS:
        for tool in toolbox.tools:
            if hint in tool.spec.name.lower():
                return tool
    return None


def _properties(schema: Mapping[str, object]) -> Mapping[str, object]:
    properties = schema.get("properties")
    return properties if isinstance(properties, dict) else {}


def _first_required_string(schema: Mapping[str, object]) -> str | None:
    properties = _properties(schema)
    required = schema.get("required")
    for key in required if isinstance(required, list) else []:
        value = properties.get(key)
        if isinstance(value, dict) and value.get("type") == "string":
            return str(key)
    return None
