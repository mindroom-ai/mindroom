"""Exact notes and explicit edits for graph memory, never a copy of its learned facts."""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import uuid4

from mindroom.sqlite_utils import begun, enter_wal

from .shared import MemoryNotFoundError

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from .shared import MemoryResult

_SCHEMA = """
CREATE TABLE IF NOT EXISTS notes (
    id TEXT PRIMARY KEY, content TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS suppressed (
    graph TEXT NOT NULL, edge TEXT NOT NULL, PRIMARY KEY (graph, edge)
);
CREATE VIRTUAL TABLE IF NOT EXISTS note_search USING fts5(id UNINDEXED, content);
"""


class GraphLedger:
    """The requester-scoped ledger survives graph generation changes; tombstones name their original graph."""

    def __init__(self, path: Path) -> None:
        self.path = path

    @contextmanager
    def _connect(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=5, isolation_level=None)) as db:
            enter_wal(db)
            db.executescript(_SCHEMA)
            with begun(db, write=write):
                yield db

    def add(self, content: str) -> bool:
        """Create an exact note, unless that note is already saved."""
        with self._connect(write=True) as db:
            if db.execute("SELECT 1 FROM notes WHERE id GLOB 'gn_*' AND content = ?", (content,)).fetchone():
                return False
            self._put(db, f"gn_{uuid4().hex}", content)
            return True

    def read(self, limit: int, *, query: str | None = None) -> list[MemoryResult]:
        """Return recent exact notes, or rank lexical matches without using an embedder."""
        if limit <= 0:
            return []
        with self._connect() as db:
            if query is None:
                rows = db.execute("SELECT * FROM notes ORDER BY updated_at DESC, id LIMIT ?", (limit,))
            elif terms := re.findall(r"[^\W_]+", query.casefold())[:32]:
                rows = db.execute(
                    "SELECT notes.* FROM note_search JOIN notes ON notes.id = note_search.id "
                    "WHERE note_search MATCH ? ORDER BY rank, updated_at DESC, notes.id LIMIT ?",
                    (" OR ".join(f'"{term}"' for term in terms), limit),
                )
            else:
                return []
            results = [_result(*row) for row in rows]
            if query is not None:
                for result in results:
                    result["metadata"] = {"search_mode": "keyword"}
            return results

    def get(self, memory_id: str) -> MemoryResult | None:
        """Return the exact note, including any replacement at a learned fact's ID."""
        with self._connect() as db:
            row = db.execute("SELECT * FROM notes WHERE id = ?", (memory_id,)).fetchone()
            return _result(*row) if row else None

    def suppressed(self, graph: str) -> tuple[str, ...]:
        """Return only the IDs suppressed in this graph, not their former content."""
        with self._connect() as db:
            return tuple(edge for (edge,) in db.execute("SELECT edge FROM suppressed WHERE graph = ?", (graph,)))

    def edit(
        self,
        memory_id: str,
        content: str | None,
        *,
        graph: str,
        existing_edge: str | None,
    ) -> None:
        """Edit one record and atomically hide its original edge if it was a learned fact."""
        with self._connect(write=True) as db:
            has_note = db.execute("SELECT 1 FROM notes WHERE id = ?", (memory_id,)).fetchone()
            if existing_edge is not None:
                inserted = db.execute("INSERT OR IGNORE INTO suppressed VALUES (?, ?)", (graph, existing_edge))
                if not inserted.rowcount and not has_note:
                    raise MemoryNotFoundError(memory_id)
            elif not has_note:
                raise MemoryNotFoundError(memory_id)
            if content is None:
                db.execute("DELETE FROM notes WHERE id = ?", (memory_id,))
                db.execute("DELETE FROM note_search WHERE id = ?", (memory_id,))
            else:
                self._put(db, memory_id, content)

    @staticmethod
    def _put(db: sqlite3.Connection, memory_id: str, content: str) -> None:
        now = datetime.now(UTC).isoformat()
        db.execute(
            "INSERT INTO notes VALUES (?, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET content = excluded.content, updated_at = excluded.updated_at",
            (memory_id, content, now, now),
        )
        db.execute("DELETE FROM note_search WHERE id = ?", (memory_id,))
        db.execute("INSERT INTO note_search VALUES (?, ?)", (memory_id, content))


def _result(memory_id: str, content: str, created_at: str, updated_at: str) -> MemoryResult:
    return {"id": memory_id, "memory": content, "created_at": created_at, "updated_at": updated_at}


__all__ = ["GraphLedger"]
