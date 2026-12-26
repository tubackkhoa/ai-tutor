#!/usr/bin/env python3
"""Measure memory recall on the invented child in tests/fixtures.

  python robot/scripts/eval_memory.py                # both halves, by question type
  python robot/scripts/eval_memory.py --half heldout --misses
  python robot/scripts/eval_memory.py --minilm models/embedding/<folder>

Tune on the "tune" half only; report the held-out half. Uses a temporary
database and never reads the data folder or .env.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tutor.adapters.memory.hashing import HashingEmbeddingProvider
from tutor.adapters.memory.sqlite import SQLiteMemoryRepository
from tutor.application import memory_manager
from tutor.ports.memory import EmbeddingProvider, MemoryRecord
from tutor.runtime.embeddings import load_minilm

FIXTURE = ROOT / "tests" / "fixtures" / "memory_eval_vi.json"
LIMIT = 5


def load() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def half_of(number: int, question: dict) -> str:
    """Questions about one memory never fall in both halves."""
    key = int(question["a"][0][1:]) if question["a"] else number
    return "heldout" if key % 2 else "tune"


@contextmanager
def fixed_clock(now: datetime) -> Iterator[None]:
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz)

    real = memory_manager.datetime
    memory_manager.datetime = Clock
    try:
        yield
    finally:
        memory_manager.datetime = real


def fill(repository, embedder: EmbeddingProvider, data: dict, padding: int = 0) -> None:
    now = datetime.fromisoformat(data["now"])
    for item in data["memories"]:
        said = now - timedelta(days=item["said"], hours=1)
        repository.save_memory(
            MemoryRecord(
                id=item["id"],
                kind=item["kind"],
                text=item["text"],
                normalized_text=item["text"].casefold(),
                embedding=embedder.embed(item["text"]),
                embedding_model=embedder.model_id,
                importance=item["importance"],
                source="retain",
                created_at=said,
                updated_at=said,
                entities=tuple(item["entities"]),
                event_at=(
                    datetime.fromisoformat(item["event"]) if "event" in item else None
                ),
                share=item["share"],
            )
        )
    said = now - timedelta(days=100)
    for n in range(padding):
        text = f"Người dùng kể chuyện số {n} về món đồ chơi thứ {n * 7}"
        repository.save_memory(
            MemoryRecord(
                id=f"pad{n}",
                kind="fact",
                text=text,
                normalized_text=text.casefold(),
                embedding=embedder.embed(text),
                embedding_model=embedder.model_id,
                importance=0.3,
                source="retain",
                created_at=said,
                updated_at=said,
                share="open",
            )
        )


def run(
    embedder: EmbeddingProvider, data: dict, *, padding: int = 0
) -> list[tuple[str, dict, list[str], float]]:
    now = datetime.fromisoformat(data["now"])
    results = []
    with tempfile.TemporaryDirectory() as folder, fixed_clock(now):
        repository = SQLiteMemoryRepository(Path(folder) / "memory.db")
        fill(repository, embedder, data, padding)
        manager = memory_manager.MemoryManager(
            repository, embedder, timezone=now.tzinfo
        )
        for number, question in enumerate(data["questions"]):
            started = time.perf_counter()
            found = manager.search(question["q"], limit=LIMIT, touch=False)
            elapsed = (time.perf_counter() - started) * 1000
            results.append(
                (half_of(number, question), question, [m.id for m in found], elapsed)
            )
    return results


def score(rows: list[tuple[str, dict, list[str], float]]) -> dict[str, float]:
    answered = [(q, ids) for _, q, ids, _ in rows if q["a"]]
    dated = [(q, ids) for q, ids in answered if q.get("old")]
    unanswerable = [ids for _, q, ids, _ in rows if not q["a"]]
    out: dict[str, float] = {"n": len(rows)}
    if answered:
        ranks = [
            next((n for n, i in enumerate(ids, 1) if i in q["a"]), 0)
            for q, ids in answered
        ]
        out["recall@5"] = sum(r > 0 for r in ranks) / len(ranks)
        out["recall@1"] = sum(r == 1 for r in ranks) / len(ranks)
        out["mrr"] = sum(1 / r for r in ranks if r) / len(ranks)
        out["returned"] = statistics.mean(len(ids) for _, ids in answered)
    if dated:
        out["old"] = sum(any(i in q["old"] for i in ids) for q, ids in dated)
        out["dated_n"] = len(dated)
    if unanswerable:
        out["noise"] = statistics.mean(len(ids) for ids in unanswerable)
    return out


def report(rows, half: str) -> None:
    rows = [row for row in rows if row[0] == half]
    groups = defaultdict(list)
    for row in rows:
        groups[row[1]["type"]].append(row)
    print(f"\n{half}")
    for name, group in [("ALL", rows), *sorted(groups.items())]:
        values = " ".join(
            f"{key}={value:.3g}" if key != "n" else f"n={value}"
            for key, value in score(group).items()
        )
        print(f"  {name:13} {values}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--half", choices=("tune", "heldout"))
    parser.add_argument("--misses", action="store_true", help="print wrong answers")
    parser.add_argument("--minilm", type=Path, help="folder of the MiniLM model")
    parser.add_argument("--padding", type=int, default=0, help="extra memories")
    args = parser.parse_args()

    data = load()
    embedder = load_minilm(args.minilm) if args.minilm else HashingEmbeddingProvider()
    rows = run(embedder, data, padding=args.padding)
    for half in (args.half,) if args.half else ("tune", "heldout"):
        report(rows, half)
        if args.misses:
            for _, q, ids, _ in (r for r in rows if r[0] == half):
                if q["a"] and not set(q["a"]) & set(ids):
                    print(f"    {q['type']:12} {q['q']}  want {q['a']} got {ids}")
    times = sorted(row[3] for row in rows)
    print(
        f"\nms per query ({len(data['memories']) + args.padding} memories): "
        f"median {statistics.median(times):.1f}, p95 {times[int(len(times) * 0.95)]:.1f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
