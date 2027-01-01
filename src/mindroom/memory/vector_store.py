"""Mutable SQLite facts, selected by collection and scope before inspection or mutation."""

from __future__ import annotations

import json
import sqlite3
import stat
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import md5
from importlib import import_module
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

from mindroom.constants import VECTOR_MEMORY_DIR
from mindroom.embeddings.errors import EmbedderRequestError
from mindroom.sqlite_utils import begun
from mindroom.tool_system.dependencies import ensure_optional_deps, optional_dependency_environment

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence
    from pathlib import Path

    from mindroom.constants import RuntimePaths

    from .shared import MemoryResult

__all__ = [
    "VectorFact",
    "VectorStore",
    "encode_vector",
    "ensure_vector_dependencies",
    "insert_facts",
    "open_vector_memory",
    "vector_memory_path",
]

_CONTEXT_LIMIT = 10
_MAX_DISTANCE = 1.8
_PAGE_SIZE = 256
_COLUMNS = "id, scope, text, metadata, hash, created_at, updated_at"
_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS facts (
        collection TEXT NOT NULL, id TEXT NOT NULL, scope TEXT NOT NULL,
        text TEXT NOT NULL, metadata TEXT NOT NULL, hash TEXT,
        created_at TEXT, updated_at TEXT, vector BLOB NOT NULL,
        PRIMARY KEY (collection, id)
    )""",
    "CREATE INDEX IF NOT EXISTS facts_scope ON facts (collection, scope, id)",
    "CREATE INDEX IF NOT EXISTS facts_text ON facts (collection, scope, text)",
    """CREATE TABLE IF NOT EXISTS recent (
        collection TEXT NOT NULL, scope TEXT NOT NULL, messages TEXT NOT NULL,
        PRIMARY KEY (collection, scope)
    )""",
)


@dataclass(frozen=True, slots=True)
class VectorFact:
    """The persisted shape, also used by the startup bridge to preserve IDs and metadata."""

    id: str
    scope: str
    text: str
    metadata: dict[str, Any]
    hash: str | None
    created_at: str | None
    updated_at: str | None
    vector: bytes


def ensure_vector_dependencies(runtime_paths: RuntimePaths) -> None:
    """Load NumPy on first vector use, before dispatching a paid embedding request."""
    try:
        ensure_optional_deps(["numpy"], "numpy", runtime_paths)
        with optional_dependency_environment():
            import_module("numpy")
    except ImportError:
        msg = "vector memory requires NumPy; install the numpy extra"
        raise EmbedderRequestError(msg) from None


def encode_vector(vector: Sequence[float]) -> bytes:
    """Validate and encode one raw float32 vector, without normalization."""
    import numpy as np  # noqa: PLC0415 - lazy at the vector boundary

    with np.errstate(over="ignore", invalid="ignore"):
        array = np.asarray(vector, dtype="<f4")
    if array.ndim != 1 or not array.size or not np.isfinite(array).all():
        msg = "embedder returned an invalid vector"
        raise EmbedderRequestError(msg)
    return array.tobytes()


def _result(row: sqlite3.Row) -> MemoryResult:
    metadata = json.loads(row["metadata"])
    result: MemoryResult = {
        "id": row["id"],
        "user_id": row["scope"],
        "memory": row["text"],
        "updated_at": row["updated_at"],
    }
    if row["hash"] is not None:
        result["hash"] = row["hash"]
    if row["created_at"] is not None:
        result["created_at"] = row["created_at"]
    if metadata:
        result["metadata"] = metadata
    return result


def _hash(text: str) -> str:
    return md5(text.encode(), usedforsecurity=False).hexdigest()


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _check_width(expected: int, actual: int) -> None:
    if expected != actual:
        msg = "embedding dimensions do not match the stored memory collection"
        raise EmbedderRequestError(msg)


def vector_memory_path(root: Path) -> Path:
    """Return the primary-owned database below one agent or team state root."""
    return root / VECTOR_MEMORY_DIR / "facts.sqlite3"


@contextmanager
def open_vector_memory(path: Path, *, write: bool) -> Iterator[sqlite3.Connection | None]:
    """Use one short, explicitly closed transaction, never initializing storage on reads."""
    if path.parent.is_symlink():
        msg = "Vector memory directory must not be a symbolic link"
        raise ValueError(msg)
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        if not write:
            yield None
            return
        path.parent.mkdir(parents=True, exist_ok=True)
    else:
        if not stat.S_ISREG(mode):
            msg = "Vector memory database must be a regular file"
            raise ValueError(msg)
    # Reads must not create a store, but SQLite needs write access to roll back a hot journal on restart.
    uri = path.absolute().as_uri() + ("?mode=rwc" if write else "?mode=rw")
    with closing(sqlite3.connect(uri, uri=True, isolation_level=None, timeout=10)) as db, begun(db, write=write):
        db.row_factory = sqlite3.Row
        if write:
            for statement in _SCHEMA:
                db.execute(statement)
        elif not db.execute("SELECT 1 FROM sqlite_schema WHERE name = 'facts'").fetchone():
            yield None
            return
        yield db


def insert_facts(db: sqlite3.Connection, collection: str, facts: Iterable[VectorFact]) -> None:
    """Enforce one vector width across scopes in the caller's write transaction, including imports."""

    def rows() -> Iterator[tuple[object, ...]]:
        # Only the width is collection-wide; no fact data is read outside the caller's scope.
        first = db.execute("SELECT length(vector) FROM facts WHERE collection = ? LIMIT 1", (collection,)).fetchone()
        width = first[0] if first is not None else None
        for fact in facts:
            if width is None:
                width = len(fact.vector)
            _check_width(width, len(fact.vector))
            yield (
                collection,
                fact.id,
                fact.scope,
                fact.text,
                json.dumps(fact.metadata),
                fact.hash,
                fact.created_at,
                fact.updated_at,
                fact.vector,
            )

    db.executemany(
        "INSERT INTO facts (collection, id, scope, text, metadata, hash, created_at, updated_at, vector) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows(),
    )


def _recent(db: sqlite3.Connection, collection: str, scope: str) -> list[dict[str, str]]:
    row = db.execute(
        "SELECT messages FROM recent WHERE collection = ? AND scope = ?",
        (collection, scope),
    ).fetchone()
    return cast("list[dict[str, str]]", json.loads(row[0])) if row is not None else []


def _clear_recent(db: sqlite3.Connection, collection: str, scope: str) -> None:
    # Pre-edit messages can still contain the old fact; don't feed them back into the next extraction.
    db.execute("DELETE FROM recent WHERE collection = ? AND scope = ?", (collection, scope))


@dataclass(frozen=True, slots=True)
class VectorStore:
    """A view of one root, one vector space, and only the caller's authorized scopes."""

    path: Path
    collection: str
    scopes: tuple[str, ...]

    @property
    def _where(self) -> str:
        # Only placeholder count is interpolated; collection, scopes, text and IDs are bound values.
        return "collection = ? AND scope IN (" + ",".join("?" for _ in self.scopes) + ")"

    @property
    def _params(self) -> tuple[str, ...]:
        return (self.collection, *self.scopes)

    def _rank(
        self,
        db: sqlite3.Connection,
        vector: bytes,
        limit: int,
        max_distance: float,
    ) -> list[MemoryResult]:
        import numpy as np  # noqa: PLC0415 - lazy at the vector boundary

        query = np.frombuffer(vector, dtype="<f4")
        # Scope is constrained in SQL before ranking, even in the team database shared by all teams.
        cursor = db.execute(f"SELECT {_COLUMNS}, vector FROM facts WHERE {self._where}", self._params)  # noqa: S608
        best: list[tuple[float, str, sqlite3.Row]] = []
        while rows := cursor.fetchmany(_PAGE_SIZE):
            packed = b"".join(row["vector"] for row in rows)
            for row in rows:
                _check_width(len(vector), len(row["vector"]))
            matrix = np.frombuffer(packed, dtype="<f4").reshape(len(rows), query.size)
            with np.errstate(over="ignore"):
                delta = matrix - query
                distances = np.einsum("ij,ij->i", delta, delta)
            best.extend(
                (float(distance), row["id"], row)
                for distance, row in zip(distances, rows, strict=True)
                if float(distance) <= max_distance
            )
            best.sort(key=lambda hit: (hit[0], hit[1]))
            del best[limit:]
        return [_result(row) | {"score": 1 / (1 + distance)} for distance, _, row in best]

    def search(self, vector: bytes, limit: int) -> list[MemoryResult]:
        """Rank only visible facts by their raw squared L2 distance."""
        with open_vector_memory(self.path, write=False) as db:
            return [] if db is None else self._rank(db, vector, limit, _MAX_DISTANCE)

    def extraction_context(self, vector: bytes) -> tuple[list[str], list[dict[str, str]]]:
        """Read recent messages and nearest facts from exactly the write scope, in one snapshot."""
        (scope,) = self.scopes
        with open_vector_memory(self.path, write=False) as db:
            if db is None:
                return [], []
            hits = self._rank(db, vector, _CONTEXT_LIMIT, float("inf"))
            return [hit["memory"] for hit in hits], _recent(db, self.collection, scope)

    def add(
        self,
        facts: dict[str, bytes],
        metadata: dict[str, Any],
        messages: list[dict[str, str]],
    ) -> int:
        """Deduplicate at commit, preserving the current recent window even across concurrent writers."""
        (scope,) = self.scopes
        with open_vector_memory(self.path, write=True) as db:
            assert db is not None
            now = _now()
            new = []
            for text, vector in facts.items():
                if db.execute(
                    f"SELECT 1 FROM facts WHERE {self._where} AND text = ?",  # noqa: S608
                    (*self._params, text),
                ).fetchone():
                    continue
                new.append(VectorFact(str(uuid4()), scope, text, metadata, _hash(text), now, None, vector))
            insert_facts(db, self.collection, new)
            recent = (_recent(db, self.collection, scope) + messages)[-_CONTEXT_LIMIT:]
            db.execute(
                "INSERT INTO recent VALUES (?, ?, ?) ON CONFLICT (collection, scope) "
                "DO UPDATE SET messages = excluded.messages",
                (self.collection, scope, json.dumps(recent)),
            )
            return len(new)

    def get(self, memory_id: str) -> MemoryResult | None:
        """Look up an ID only inside this collection and view."""
        with open_vector_memory(self.path, write=False) as db:
            if (
                db is not None
                and (
                    row := db.execute(
                        f"SELECT {_COLUMNS} FROM facts WHERE {self._where} AND id = ?",  # noqa: S608
                        (*self._params, memory_id),
                    ).fetchone()
                )
                is not None
            ):
                return _result(row)
        return None

    def list_all(self, limit: int) -> list[MemoryResult]:
        """List one scope without creating a database or making model requests."""
        with open_vector_memory(self.path, write=False) as db:
            return (
                []
                if db is None
                else [
                    _result(row)
                    for row in db.execute(
                        f"SELECT {_COLUMNS} FROM facts WHERE {self._where} ORDER BY id LIMIT ?",  # noqa: S608
                        (*self._params, limit),
                    )
                ]
            )

    def update(self, memory_id: str, text: str, vector: bytes) -> bool:
        """Replace one visible record, keeping its ID, scope, creation date and metadata."""
        with open_vector_memory(self.path, write=True) as db:
            assert db is not None
            row = db.execute(
                f"SELECT scope, length(vector) AS width FROM facts WHERE {self._where} AND id = ?",  # noqa: S608
                (*self._params, memory_id),
            ).fetchone()
            if row is None:
                return False
            _check_width(row["width"], len(vector))
            db.execute(
                f"UPDATE facts SET text = ?, hash = ?, vector = ?, updated_at = ? WHERE {self._where} AND id = ?",  # noqa: S608
                (text, _hash(text), vector, _now(), *self._params, memory_id),
            )
            _clear_recent(db, self.collection, row["scope"])
            return True

    def delete(self, memory_id: str) -> bool:
        """Delete one visible fact, without keeping an operation history."""
        with open_vector_memory(self.path, write=True) as db:
            assert db is not None
            row = db.execute(
                f"DELETE FROM facts WHERE {self._where} AND id = ? RETURNING scope",  # noqa: S608
                (*self._params, memory_id),
            ).fetchone()
            if row is None:
                return False
            _clear_recent(db, self.collection, row["scope"])
            return True
