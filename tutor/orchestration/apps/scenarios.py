"""Load the scenario definitions and their simulated app data (JSON files).

A scenario fixes the persona's world: who the user is, the local time, which
apps exist, and what those apps contain. ``Scenario.new_world()`` returns a
fresh, independent copy for each conversation.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from tutor.orchestration.apps.catalog import APPS
from tutor.orchestration.apps.world import MockWorld

DATA_DIR = Path(__file__).with_name("data")
ScenarioMode = Literal["hotline", "assistant"]


@dataclass(frozen=True, slots=True)
class Scenario:
    id: str
    mode: ScenarioMode
    title: str
    summary: str
    category_label: str
    customer_id: str
    user: Mapping[str, Any]
    current_time: datetime
    timezone: str
    apps: tuple[str, ...]
    suggestions: tuple[str, ...]
    greeting: str
    farewell: str
    is_default: bool
    data: Mapping[str, Any]

    def new_world(self) -> MockWorld:
        return MockWorld({**self.data, "user": dict(self.user)}, now=self.current_time)

    @property
    def tool_names(self) -> tuple[str, ...]:
        return tuple(tool.name for app_id in self.apps for tool in APPS[app_id].tools)


def _read(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise TypeError(f"{path.name}: expected a JSON object")
    return value


def _scenario(raw: Mapping[str, Any], base: Mapping[str, Any], path: Path) -> Scenario:
    mode = raw["mode"]
    if mode not in ("hotline", "assistant"):
        raise ValueError(f"{path.name}: unknown mode {mode!r}")
    apps = tuple(raw["apps"])
    unknown = [app for app in apps if app not in APPS]
    if unknown:
        raise ValueError(f"{path.name}: unknown apps {unknown}")
    current_time = datetime.fromisoformat(raw["current_time"])
    if current_time.tzinfo is None:
        raise ValueError(f"{path.name}: current_time needs a UTC offset")
    data = {**base, **raw.get("data", {})}
    data.pop("_note", None)
    return Scenario(
        id=raw["id"],
        mode=mode,
        title=raw["title"],
        summary=raw["summary"],
        category_label=raw.get("category_label", ""),
        customer_id=raw["customer_id"],
        user=dict(raw["user"]),
        current_time=current_time,
        timezone=raw.get("timezone", "Asia/Ho_Chi_Minh"),
        apps=apps,
        suggestions=tuple(raw.get("suggestions", ())),
        greeting=raw.get("greeting", ""),
        farewell=raw.get("farewell", ""),
        is_default=bool(raw.get("is_default", False)),
        data=data,
    )


@lru_cache(maxsize=1)
def load_scenarios(data_dir: Path = DATA_DIR) -> dict[str, Scenario]:
    packages = _read(data_dir / "telecom_packages.json")
    packages.pop("_note", None)
    common = _read(data_dir / "assistant_common.json")
    scenarios: dict[str, Scenario] = {}
    for path in sorted((data_dir / "scenarios").glob("*.json")):
        raw = _read(path)
        base = packages if raw.get("mode") == "hotline" else common
        scenario = _scenario(raw, base, path)
        if scenario.id in scenarios:
            raise ValueError(f"Duplicate scenario id {scenario.id!r}")
        scenarios[scenario.id] = scenario
    return scenarios
