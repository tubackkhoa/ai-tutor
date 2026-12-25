from __future__ import annotations

import json
import os
import sqlite3
import threading
from contextlib import suppress
from datetime import datetime
from pathlib import Path

from tutor.domain.sharing import SHARE_LEVELS
from tutor.ports.memory import LEGACY_EMBEDDING, MemoryRecord


class SQLiteMemoryRepository:
    """Local SQLite persistence for explicit long-term memories only."""

    def __init__(self, db_path: Path) -> None:
        self._path = db_path
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._initialized = False
        # Two first users at once must not both create the file and its columns.
        self._initialize_lock = threading.Lock()

    def list_memories(self) -> list[MemoryRecord]:
        with self._connect() as connection:
            rows = connection.execute("""
                SELECT id, kind, text, normalized_text, embedding, importance,
                       source, created_at, updated_at, last_used_at, expires_at,
                       name, entities, event_at, share, embedding_model
                FROM memories
                ORDER BY importance DESC, updated_at DESC
                """).fetchall()
        return [self._row_to_memory(row) for row in rows]

    def get_memory(self, memory_id: str) -> MemoryRecord | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT id, kind, text, normalized_text, embedding, importance,
                       source, created_at, updated_at, last_used_at, expires_at,
                       name, entities, event_at, share, embedding_model
                FROM memories WHERE id = ?
                """,
                (memory_id,),
            ).fetchone()
        return self._row_to_memory(row) if row else None

    def save_memory(self, memory: MemoryRecord) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO memories (
                    id, kind, text, normalized_text, embedding, importance,
                    source, created_at, updated_at, last_used_at, expires_at,
                    name, entities, event_at, share, embedding_model
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    kind = excluded.kind,
                    text = excluded.text,
                    normalized_text = excluded.normalized_text,
                    embedding = excluded.embedding,
                    importance = excluded.importance,
                    updated_at = excluded.updated_at,
                    last_used_at = excluded.last_used_at,
                    expires_at = excluded.expires_at,
                    name = excluded.name,
                    entities = excluded.entities,
                    event_at = excluded.event_at,
                    share = excluded.share,
                    embedding_model = excluded.embedding_model
                """,
                (
                    memory.id,
                    memory.kind,
                    memory.text,
                    memory.normalized_text,
                    json.dumps(memory.embedding),
                    memory.importance,
                    memory.source,
                    memory.created_at.isoformat(),
                    memory.updated_at.isoformat(),
                    self._iso(memory.last_used_at),
                    self._iso(memory.expires_at),
                    memory.name,
                    json.dumps(memory.entities, ensure_ascii=False),
                    self._iso(memory.event_at),
                    memory.share,
                    memory.embedding_model,
                ),
            )

    def save_embedding(self, memory: MemoryRecord) -> None:
        with self._connect() as connection:
            connection.execute(
                "UPDATE memories SET embedding = ?, embedding_model = ? "
                "WHERE id = ? AND text = ?",
                (
                    json.dumps(memory.embedding),
                    memory.embedding_model,
                    memory.id,
                    memory.text,
                ),
            )

    def delete_memory(self, memory_id: str) -> bool:
        with self._connect() as connection:
            result = connection.execute(
                "DELETE FROM memories WHERE id = ?",
                (memory_id,),
            )
            return result.rowcount > 0

    def clear_memories(self) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM memories")

    def _initialize(self, connection: sqlite3.Connection) -> None:
        connection.executescript("""
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    text TEXT NOT NULL,
                    normalized_text TEXT NOT NULL,
                    embedding TEXT NOT NULL,
                    importance REAL NOT NULL,
                    source TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    last_used_at TEXT,
                    expires_at TEXT,
                    name TEXT
                );
                """)
        columns = {
            row[1]
            for row in connection.execute("PRAGMA table_info(memories)").fetchall()
        }
        # Databases made by earlier versions gain the newer columns in place.
        for column in ("name", "entities", "event_at", "share", "embedding_model"):
            if column not in columns:
                connection.execute(f"ALTER TABLE memories ADD COLUMN {column} TEXT")
        with suppress(OSError):
            os.chmod(self._path, 0o600)

    def _connect(self) -> sqlite3.Connection:
        if not self._initialized:
            with self._initialize_lock:
                if not self._initialized:
                    connection = self._open()
                    self._initialize(connection)
                    self._initialized = True
                    return connection
        return self._open()

    def _open(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self._path, timeout=5)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA busy_timeout=5000")
        return connection

    def _row_to_memory(self, row: sqlite3.Row) -> MemoryRecord:
        return MemoryRecord(
            id=row["id"],
            kind=row["kind"],
            text=row["text"],
            normalized_text=row["normalized_text"],
            embedding=json.loads(row["embedding"]),
            importance=float(row["importance"]),
            source=row["source"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            last_used_at=self._datetime(row["last_used_at"]),
            expires_at=self._datetime(row["expires_at"]),
            name=row["name"],
            entities=tuple(json.loads(row["entities"] or "[]")),
            event_at=self._datetime(row["event_at"]),
            share=row["share"] if row["share"] in SHARE_LEVELS else None,
            embedding_model=row["embedding_model"] or LEGACY_EMBEDDING,
        )

    @staticmethod
    def _datetime(value: str | None) -> datetime | None:
        return datetime.fromisoformat(value) if value else None

    @staticmethod
    def _iso(value: datetime | None) -> str | None:
        return value.isoformat() if value else None
