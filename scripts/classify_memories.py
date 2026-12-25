#!/usr/bin/env python3
"""Give memories from before sharing levels a level: open, ask or private.

  python scripts/classify_memories.py --profile default --dry-run
  python scripts/classify_memories.py --profile default

Unclassified memories already count as private, so running this is optional. The
memories go to the same language model that extracted them. The database is copied
next to itself before anything is written.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from tutor.adapters.memory.hashing import HashingEmbeddingProvider
from tutor.adapters.memory.sqlite import SQLiteMemoryRepository
from tutor.application.access import DEFAULT_PROFILE, valid_account_id
from tutor.application.memory_manager import MemoryManager
from tutor.config import Settings
from tutor.domain.memory_prompts import SHARE_RULES
from tutor.domain.sharing import share_level
from tutor.runtime.providers import build_local_providers

BATCH = 20


async def _propose(model, texts: list[str]) -> list[object]:
    listing = "\n".join(f"{n}. {text}" for n, text in enumerate(texts, 1))
    messages = [
        {
            "role": "system",
            "content": (
                "Classify each numbered memory about a person.\n"
                + SHARE_RULES
                + '\nReply with JSON only: {"1": "open", "2": "private"}'
            ),
        },
        {"role": "user", "content": listing},
    ]
    raw = "".join([delta async for delta in model.stream(messages)])
    try:
        levels = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
    except json.JSONDecodeError:
        levels = {}
    return [levels.get(str(n)) for n in range(1, len(texts) + 1)]


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default=DEFAULT_PROFILE)
    parser.add_argument("--dry-run", action="store_true", help="show, change nothing")
    args = parser.parse_args()
    settings = Settings.from_env()
    if args.profile == DEFAULT_PROFILE:
        database = settings.memory_db
    elif valid_account_id(args.profile):
        database = settings.profile_files(args.profile)[1]
    else:
        parser.error("invalid profile id")
    if not database.exists():
        print("No memories for this profile.")
        return 1

    memories = MemoryManager(
        SQLiteMemoryRepository(database), HashingEmbeddingProvider()
    )
    waiting = [m for m in memories.list() if m.share is None and m.kind != "summary"]
    if not waiting:
        print("Nothing to classify.")
        return 0
    providers = build_local_providers(settings)
    model = getattr(providers, "memory_llm", None)
    if model is None:
        print("No language model configured, so everything stays private.")
        return 1
    try:
        levels = []
        for start in range(0, len(waiting), BATCH):
            texts = [m.text for m in waiting[start : start + BATCH]]
            proposed = await _propose(model, texts)
            levels += [share_level(t, p) for t, p in zip(texts, proposed, strict=True)]
    finally:
        await providers.close()

    for memory, level in zip(waiting, levels, strict=True):
        print(f"{level:8} {memory.text}")
    if args.dry_run:
        print("Dry run: nothing changed.")
        return 0
    copy = database.with_name(f"{database.name}.{datetime.now():%Y%m%d-%H%M%S}.bak")
    copy.touch(mode=0o600)
    with sqlite3.connect(database) as source, sqlite3.connect(copy) as target:
        source.backup(target)
    for memory, level in zip(waiting, levels, strict=True):
        memories.update(memory.id, share=level)
    print(f"Updated {len(waiting)}; the old database is {copy.name}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
