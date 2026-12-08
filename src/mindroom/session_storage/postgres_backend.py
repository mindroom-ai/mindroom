"""PostgreSQL v1 conversation schema, catalog, and transaction ownership."""

from __future__ import annotations

import re
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Literal, LiteralString, cast
from uuid import uuid4

from mindroom.postgres_utils import (
    acquire_postgres_pool,
    advisory_lock_key,
    qualify_identifier,
    release_postgres_pool,
    run_with_retry,
    validate_postgres_schema_name,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from uuid import UUID

    from psycopg import Connection, Cursor
    from psycopg_pool import ConnectionPool

    from mindroom.config.database import ResolvedStoreDatabase
    from mindroom.postgres_utils import PostgresPoolSettings
    from mindroom.session_storage.schema import TableNames

__all__ = ["PostgresBackend", "PostgresSession", "StoreKey", "get_postgres_backend"]

_PG_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class StoreKey:
    """The catalog identity and ownership projections of one logical store."""

    store_key: str
    storage_name: str
    source_class: Literal["shared_agent", "private_agent", "team", "system"]
    owner_kind: str
    owner_id: str
    private_requester: str | None = None


@dataclass(frozen=True, slots=True)
class PostgresSession:
    """One borrowed transaction, bound to a store (or to an absent catalog entry for a read)."""

    raw: Connection[tuple[Any, ...]]
    schema: str
    names: TableNames
    store_id: int | None

    def table(self, name: str) -> str:
        """Map a logical conversation table to its qualified physical relation."""
        return qualify_identifier(
            self.schema,
            {
                self.names.sessions: "ss_sessions",
                self.names.log_meta: "ss_stores",
                self.names.log_runs: "ss_runs",
                self.names.log_messages: "ss_messages",
                self.names.log_tools: "ss_tools",
                self.names.log_summaries: "ss_summaries",
                self.names.log_removed: "ss_removed",
                self.names.usage: "ss_usage",
            }[name],
        )

    def execute(self, statement: str, params: tuple[object, ...] = ()) -> Cursor[tuple[Any, ...]]:
        """Execute package SQL with bound parameters, never interpolating user values."""
        return _execute(self.raw, statement, params)


def _execute(
    raw: Connection[tuple[Any, ...]],
    statement: str,
    params: tuple[object, ...] = (),
) -> Cursor[tuple[Any, ...]]:
    return raw.execute(cast("LiteralString", statement.replace("?", "%s")), params)


@contextmanager
def _transaction(pool: ConnectionPool, *, write: bool) -> Iterator[Connection[tuple[Any, ...]]]:
    with pool.connection() as raw, raw.transaction():
        # Override server defaults, in particular to see commits made while waiting for a session lock.
        raw.execute(
            "SET TRANSACTION ISOLATION LEVEL READ COMMITTED, READ WRITE"
            if write
            else "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY",
        )
        yield raw


@dataclass(slots=True)
class PostgresBackend:
    """Checked schema and generation, backed by a process-owned or explicitly owned pool."""

    pool: ConnectionPool = field(repr=False)
    schema: str
    generation: str
    owns_pool: bool = False

    @classmethod
    def open(cls, settings: ResolvedStoreDatabase) -> PostgresBackend:
        """Open an explicitly owned backend; its caller must close it."""
        assert settings.database_url is not None
        assert settings.pool is not None
        pool = acquire_postgres_pool(settings.database_url, settings.pool)
        try:
            backend = _open(pool, settings, initialize=True, owns_pool=True)
            assert backend is not None
        except BaseException:
            release_postgres_pool(pool)
            raise
        return backend

    def close(self) -> None:
        """Release an explicitly owned pool reference, not a process-owned one."""
        with _LOCK:
            if not self.owns_pool:
                return
            self.owns_pool = False
        release_postgres_pool(self.pool)

    @contextmanager
    def transaction(
        self,
        names: TableNames,
        key: StoreKey,
        *,
        write: bool,
        session_id: str | None,
    ) -> Iterator[PostgresSession]:
        """Resolve the catalog entry, then lock a session before mutating its rows or allocating sequence numbers."""
        stores = qualify_identifier(self.schema, "ss_stores")
        with _transaction(self.pool, write=write) as raw:
            row = _execute(raw, f"SELECT store_id FROM {stores} WHERE store_key = ?", (key.store_key,)).fetchone()  # noqa: S608
            if write:
                assert session_id is not None
                if row is None:
                    # Only unpublished stores take this lock. No existing session writer takes it or locks the
                    # catalog row before its session lock. Recheck after waiting for a first writer to publish.
                    _execute(
                        raw,
                        "SELECT pg_advisory_xact_lock(?)",
                        (advisory_lock_key("mscatalog", self.generation, key.store_key),),
                    )
                    row = _execute(
                        raw,
                        f"SELECT store_id FROM {stores} WHERE store_key = ?",  # noqa: S608
                        (key.store_key,),
                    ).fetchone()
                new = row is None
                if new:
                    # Identity gaps are harmless; reserve an ID so even the first session takes its lock before
                    # inserting into the store catalog. Run sequence numbers use a transactional counter instead.
                    row = _execute(raw, "SELECT nextval(pg_get_serial_sequence(?, 'store_id'))", (stores,)).fetchone()
                assert row is not None
                store_id = row[0]
                lock = advisory_lock_key("msess", self.generation, str(store_id), session_id)
                _execute(raw, "SELECT pg_advisory_xact_lock(?)", (lock,))
                if new:
                    _execute(
                        raw,
                        f"INSERT INTO {stores} "  # noqa: S608
                        "(store_id, store_key, storage_name, source_class, owner_kind, owner_id, private_requester, next_seq) "
                        "OVERRIDING SYSTEM VALUE VALUES (?, ?, ?, ?, ?, ?, ?, 1)",
                        (
                            store_id,
                            key.store_key,
                            key.storage_name,
                            key.source_class,
                            key.owner_kind,
                            key.owner_id,
                            key.private_requester,
                        ),
                    )
            yield PostgresSession(raw, self.schema, names, None if row is None else row[0])

    @contextmanager
    def read_transaction(self) -> Iterator[Connection[tuple[Any, ...]]]:
        """Borrow a read-only snapshot for catalog-wide reporting."""
        with _transaction(self.pool, write=False) as raw:
            yield raw

    def stores(self, *, keys: list[str] | None = None) -> list[StoreKey]:
        """Discover only published catalog entries, optionally restricted to resolved store keys."""
        stores = qualify_identifier(self.schema, "ss_stores")
        where = " WHERE store_key = ANY(?::text[])" if keys is not None else ""
        with _transaction(self.pool, write=False) as raw:
            return [
                StoreKey(*row)
                for row in _execute(
                    raw,
                    "SELECT store_key, storage_name, source_class, owner_kind, owner_id, private_requester "  # noqa: S608
                    f"FROM {stores}{where} ORDER BY store_key",
                    () if keys is None else (keys,),
                )
            ]


# Each process owns one reference per pool target, independent of the number of scopes and opens. The shared
# registry closes these pools at process exit. A closed pool is never reused after explicit registry shutdown.
_LOCK = threading.Lock()
_POOLS: dict[tuple[str, PostgresPoolSettings], ConnectionPool] = {}
_BACKENDS: dict[tuple[tuple[str, PostgresPoolSettings], str | None, UUID | None], PostgresBackend] = {}


def get_postgres_backend(
    settings: ResolvedStoreDatabase,
    *,
    initialize: bool = True,
    verify: bool = False,
) -> PostgresBackend | None:
    """Return a process-owned backend, optionally probing afresh at startup or forbidding initialization."""
    assert settings.database_url is not None
    assert settings.pool is not None
    pool_key = settings.database_url, settings.pool
    key = pool_key, settings.postgres_schema, settings.expected_generation
    with _LOCK:
        cached = _BACKENDS.get(key)
        if not verify and cached is not None and not cached.pool.closed:
            return cached
        pool = _POOLS.get(pool_key)
        acquired = pool is None or pool.closed
        if pool is None or pool.closed:
            pool = acquire_postgres_pool(*pool_key)
        backend = None
        try:
            backend = _open(pool, settings, initialize=initialize)
        finally:
            if acquired and backend is None:
                release_postgres_pool(pool)
        if backend is not None:
            _POOLS[pool_key] = pool
            _BACKENDS[key] = backend
        else:
            _BACKENDS.pop(key, None)
        return backend


def _open(
    pool: ConnectionPool,
    settings: ResolvedStoreDatabase,
    *,
    initialize: bool,
    owns_pool: bool = False,
) -> PostgresBackend | None:
    return run_with_retry(lambda: _initialize(pool, settings, initialize=initialize, owns_pool=owns_pool))


def _initialize(
    pool: ConnectionPool,
    settings: ResolvedStoreDatabase,
    *,
    initialize: bool,
    owns_pool: bool,
) -> PostgresBackend | None:
    expected = settings.expected_generation
    write = initialize and expected is None
    with _transaction(pool, write=write) as raw:
        schema = settings.postgres_schema
        if schema is None:
            row = raw.execute("SELECT current_schema()").fetchone()
            if row is None or row[0] is None:
                msg = "PostgreSQL session storage needs a current schema or an explicit postgres_schema."
                raise ValueError(msg)
            schema = row[0]
        schema = validate_postgres_schema_name(schema)
        if write:
            _execute(raw, "SELECT pg_advisory_xact_lock(?)", (advisory_lock_key("ms_schema", schema),))
        namespace = qualify_identifier(None, schema)
        table = qualify_identifier(schema, "ss_schema")
        catalog = _execute(raw, "SELECT to_regnamespace(?), to_regclass(?)", (namespace, table)).fetchone()
        assert catalog is not None
        metadata = (
            _execute(raw, f"SELECT version, generation FROM {table} WHERE singleton = 1").fetchone()  # noqa: S608
            if catalog[1] is not None
            else None
        )
        _validate_metadata(metadata, expected)
        if metadata is None:
            if not write:
                return None
            if catalog[0] is None:
                _execute(raw, f"CREATE SCHEMA IF NOT EXISTS {namespace}")
            for statement in _schema(schema):
                _execute(raw, statement)
            generation = str(uuid4())
            _execute(raw, f"INSERT INTO {table} VALUES (1, ?, ?)", (_PG_SCHEMA_VERSION, generation))  # noqa: S608
        else:
            _, generation = metadata
    return PostgresBackend(pool, schema, generation, owns_pool)


def _validate_metadata(metadata: tuple[int, str] | None, expected: UUID | None) -> None:
    if metadata is not None and metadata[0] > _PG_SCHEMA_VERSION:
        msg = f"PostgreSQL session storage is from a newer MindRoom (schema {metadata[0]})."
        raise ValueError(msg)
    if expected is not None and (metadata is None or metadata[1] != str(expected)):
        msg = "PostgreSQL session storage generation is missing or does not match expected_generation."
        raise ValueError(msg)
    if metadata is not None and metadata[0] != _PG_SCHEMA_VERSION:
        msg = f"Unsupported PostgreSQL session storage schema {metadata[0]}."
        raise ValueError(msg)


@lru_cache(maxsize=32)
def _schema(schema: str) -> tuple[str, ...]:
    return tuple(re.sub(r"\bss_\w+\b", lambda match: qualify_identifier(schema, match[0]), sql) for sql in _SCHEMA)


# v1 uses the shared query vocabulary (ord, record, id, through). Messages are keyed by stable message ID: folded
# messages keep their original data and their fold-local ordinal, so ordinals need not be unique within a run.
_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS ss_schema (
        singleton SMALLINT PRIMARY KEY CHECK (singleton = 1), version INTEGER NOT NULL, generation TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS ss_stores (
        store_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY, store_key TEXT COLLATE "C" NOT NULL UNIQUE,
        storage_name TEXT COLLATE "C" NOT NULL, source_class TEXT COLLATE "C" NOT NULL,
        owner_kind TEXT COLLATE "C" NOT NULL, owner_id TEXT COLLATE "C" NOT NULL,
        private_requester TEXT COLLATE "C", next_seq BIGINT NOT NULL DEFAULT 0
    )""",
    """CREATE TABLE IF NOT EXISTS ss_sessions (
        store_id BIGINT NOT NULL REFERENCES ss_stores ON DELETE CASCADE, session_id TEXT COLLATE "C" NOT NULL,
        user_id TEXT, metadata TEXT, created_at BIGINT NOT NULL, updated_at BIGINT, session_state TEXT,
        state_rev BIGINT NOT NULL DEFAULT 0, session_no BIGINT GENERATED ALWAYS AS IDENTITY,
        PRIMARY KEY (store_id, session_id)
    )""",
    "CREATE INDEX IF NOT EXISTS session_updates ON ss_sessions (store_id, (COALESCE(updated_at, created_at)), session_id)",
    """CREATE TABLE IF NOT EXISTS ss_runs (
        store_id BIGINT NOT NULL, session_id TEXT COLLATE "C" NOT NULL, run_id TEXT COLLATE "C" NOT NULL,
        parent_run_id TEXT COLLATE "C", scope_key TEXT COLLATE "C" NOT NULL, kind TEXT COLLATE "C" NOT NULL,
        status TEXT COLLATE "C" NOT NULL, seq BIGINT NOT NULL, rev BIGINT NOT NULL DEFAULT 1,
        folded_by BIGINT, has_tools BOOLEAN NOT NULL, record TEXT NOT NULL, data_hash BYTEA NOT NULL, metadata TEXT,
        created_at BIGINT NOT NULL, updated_at BIGINT NOT NULL,
        PRIMARY KEY (store_id, run_id), UNIQUE (store_id, seq),
        FOREIGN KEY (store_id, session_id) REFERENCES ss_sessions ON DELETE CASCADE
    )""",
    "CREATE INDEX IF NOT EXISTS session_run_seq ON ss_runs (store_id, session_id, seq) INCLUDE (run_id, status)",
    "CREATE INDEX IF NOT EXISTS session_run_parent ON ss_runs (store_id, session_id, parent_run_id, seq)",
    "CREATE INDEX IF NOT EXISTS session_run_agent ON ss_runs (store_id, session_id, scope_key, seq)",
    "CREATE INDEX IF NOT EXISTS session_run_members ON ss_runs (store_id, parent_run_id, seq)",
    """CREATE TABLE IF NOT EXISTS ss_messages (
        store_id BIGINT NOT NULL, run_id TEXT COLLATE "C" NOT NULL, message_id TEXT COLLATE "C" NOT NULL,
        ord INTEGER NOT NULL, folded_by BIGINT, role TEXT COLLATE "C", tool_call_id TEXT COLLATE "C",
        content_is_text BOOLEAN NOT NULL, is_wake BOOLEAN NOT NULL, data TEXT NOT NULL, data_hash BYTEA NOT NULL,
        PRIMARY KEY (store_id, run_id, message_id),
        FOREIGN KEY (store_id, run_id) REFERENCES ss_runs ON DELETE CASCADE
    )""",
    "CREATE INDEX IF NOT EXISTS session_message_order ON ss_messages (store_id, run_id, ord)",
    "CREATE INDEX IF NOT EXISTS session_message_tool ON ss_messages (store_id, run_id, tool_call_id) WHERE role = 'tool'",
    "CREATE INDEX IF NOT EXISTS session_message_call ON ss_messages (store_id, tool_call_id) WHERE role = 'tool'",
    """CREATE TABLE IF NOT EXISTS ss_tools (
        store_id BIGINT NOT NULL, run_id TEXT COLLATE "C" NOT NULL, ord INTEGER NOT NULL, tool_call_id TEXT COLLATE "C",
        data TEXT NOT NULL, data_hash BYTEA NOT NULL, PRIMARY KEY (store_id, run_id, ord),
        FOREIGN KEY (store_id, run_id) REFERENCES ss_runs ON DELETE CASCADE
    )""",
    """CREATE TABLE IF NOT EXISTS ss_summaries (
        store_id BIGINT NOT NULL, session_id TEXT COLLATE "C" NOT NULL, scope_key TEXT COLLATE "C" NOT NULL,
        id BIGINT GENERATED ALWAYS AS IDENTITY, through BIGINT NOT NULL, legacy BOOLEAN NOT NULL DEFAULT FALSE,
        created_at BIGINT NOT NULL, fold_run_id TEXT COLLATE "C", summary TEXT,
        event_ids TEXT[] NOT NULL DEFAULT '{}', seen_event_ids TEXT[] NOT NULL DEFAULT '{}',
        fold_event_ids TEXT[] NOT NULL DEFAULT '{}', fold_seen_event_ids TEXT[] NOT NULL DEFAULT '{}',
        PRIMARY KEY (store_id, id), FOREIGN KEY (store_id, session_id) REFERENCES ss_sessions ON DELETE CASCADE
    )""",
    "CREATE INDEX IF NOT EXISTS session_summary_scope ON ss_summaries (store_id, session_id, scope_key, id)",
    """CREATE TABLE IF NOT EXISTS ss_removed (
        store_id BIGINT NOT NULL, session_id TEXT COLLATE "C" NOT NULL, run_id TEXT COLLATE "C" NOT NULL,
        PRIMARY KEY (store_id, session_id, run_id), FOREIGN KEY (store_id, session_id) REFERENCES ss_sessions ON DELETE CASCADE
    )""",
    """CREATE TABLE IF NOT EXISTS ss_usage (
        store_id BIGINT NOT NULL, session_id TEXT COLLATE "C" NOT NULL, run_id TEXT COLLATE "C" NOT NULL,
        id BIGINT GENERATED ALWAYS AS IDENTITY, parent_run_id TEXT COLLATE "C", kind TEXT COLLATE "C",
        requester_id TEXT COLLATE "C", effective_at DOUBLE PRECISION, malformed BOOLEAN NOT NULL DEFAULT FALSE,
        usage_data TEXT NOT NULL, PRIMARY KEY (store_id, session_id, run_id),
        FOREIGN KEY (store_id, session_id) REFERENCES ss_sessions ON DELETE CASCADE
    )""",
    "CREATE INDEX IF NOT EXISTS session_usage_date ON ss_usage (store_id, effective_at)",
    "CREATE INDEX IF NOT EXISTS session_usage_malformed ON ss_usage (store_id) WHERE malformed",
)
