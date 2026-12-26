"""Load MCP server definitions from a Claude-Desktop-style JSON file.

Example ``mcp_servers.json``::

    {
      "mcpServers": {
        "search": {"command": "duckduckgo-mcp-server", "args": []},
        "exa": {
          "url": "https://mcp.exa.ai/mcp",
          "headers": {"x-api-key": "${EXA_API_KEY}"}
        }
      }
    }

``${NAME}`` is replaced from the environment (``.env`` included), so API keys
stay out of the file. A server whose variables are missing is skipped. The
substituted values are kept in ``secrets`` so the client can redact them from
errors and logs; prefer headers over URL query parameters for keys.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

_VARIABLE_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


@dataclass(frozen=True, slots=True)
class MCPServerConfig:
    name: str
    command: str | None = None
    args: tuple[str, ...] = field(default=(), repr=False)
    env: Mapping[str, str] = field(default_factory=dict, repr=False)
    url: str | None = field(default=None, repr=False)
    headers: Mapping[str, str] = field(default_factory=dict, repr=False)
    # Values substituted from ${VAR}; never logged or returned.
    secrets: tuple[str, ...] = field(default=(), repr=False)

    @property
    def transport(self) -> str:
        return "http" if self.url else "stdio"


class _MissingVariableError(ValueError):
    pass


def load_mcp_servers(
    path: Path,
    environ: Mapping[str, str] | None = None,
) -> list[MCPServerConfig]:
    """Return the usable servers in ``path``; a missing file means no tools."""
    if not path.exists():
        return []
    environment = os.environ if environ is None else environ
    raw = json.loads(path.read_text(encoding="utf-8"))
    servers = raw.get("mcpServers", {}) if isinstance(raw, dict) else {}
    if not isinstance(servers, dict):
        raise TypeError(f"{path}: 'mcpServers' must be an object")

    loaded: list[MCPServerConfig] = []
    for name, entry in servers.items():
        if not isinstance(entry, dict) or entry.get("disabled") is True:
            continue
        if not _NAME_RE.match(str(name)):
            raise ValueError(f"{path}: invalid MCP server name {name!r}")
        try:
            loaded.append(_server(str(name), entry, environment))
        except _MissingVariableError as exc:
            logger.warning("MCP server %r skipped: %s is not set", name, exc)
    return loaded


def _server(
    name: str,
    entry: Mapping[str, object],
    environ: Mapping[str, str],
) -> MCPServerConfig:
    url = entry.get("url")
    command = entry.get("command")
    if bool(url) == bool(command):
        raise ValueError(f"MCP server {name!r} needs exactly one of 'url' or 'command'")
    secrets: list[str] = []

    def expand(value: object) -> str:
        return _expand(str(value), environ, secrets)

    def expand_map(value: object) -> dict[str, str]:
        if not isinstance(value, dict):
            return {}
        return {str(key): expand(item) for key, item in value.items()}

    return MCPServerConfig(
        name=name,
        command=expand(command) if command else None,
        args=tuple(expand(arg) for arg in _list(entry.get("args"))),
        env=expand_map(entry.get("env")),
        url=expand(url) if url else None,
        headers=expand_map(entry.get("headers")),
        secrets=tuple(dict.fromkeys(secrets)),
    )


def _list(value: object) -> list[object]:
    return list(value) if isinstance(value, list) else []


def _expand(value: str, environ: Mapping[str, str], secrets: list[str]) -> str:
    def replace(match: re.Match[str]) -> str:
        variable = match.group(1)
        if not environ.get(variable):
            raise _MissingVariableError(variable)
        secrets.append(environ[variable])
        return environ[variable]

    return _VARIABLE_RE.sub(replace, value)
