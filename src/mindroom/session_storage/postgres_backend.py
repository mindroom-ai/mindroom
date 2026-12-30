"""PostgreSQL v1 conversation schema, catalog, and transaction ownership."""

from __future__ import annotations

import re
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Literal, LiteralString, cast

from mindroom.postgres_utils import (
    acquire_postgres_pool,
    advisory_lock_key,
    ensure_postgres_schema,
    qualify_identifier,
    release_postgres_pool,
    run_with_retry,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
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
    """A borrowed connection scoped by a store ID, a catalog key, or neither when lookup found no store."""

    raw: Connection[tuple[Any, ...]]
    schema: str
    names: TableNames
    store_id: int | None
    store_key: str | None = None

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
        if self.store_key is not None:
            target = self.table(self.names.log_meta)
            statement = f"WITH target_store AS (SELECT * FROM {target} WHERE store_key = ?) {statement}"  # noqa: S608
            params = (self.store_key, *params)
        return _execute(self.raw, statement, params)

    @contextmanager
    def commit_pipeline(self) -> Iterator[None]:
        """End an explicitly begun transaction in the same batch as its last statements."""
        with self.raw.pipeline():
            yield
            self.raw.execute("COMMIT", prepare=False)


def _execute(
    raw: Connection[tuple[Any, ...]],
    statement: str,
    params: tuple[object, ...] = (),
) -> Cursor[tuple[Any, ...]]:
    return raw.execute(cast("LiteralString", statement.replace("?", "%s")), params)


@contextmanager
def _borrow(pool: ConnectionPool, *, write: bool | None) -> Iterator[Connection[tuple[Any, ...]]]:
    """Configure BEGIN, or use autocommit (write=None) for one-shot reads and explicit pipelines."""
    from psycopg import Error, IsolationLevel  # noqa: PLC0415 - optional postgres extra
    from psycopg.pq import TransactionStatus  # noqa: PLC0415

    with pool.connection() as raw:
        original_autocommit, original_isolation, original_read_only = raw.autocommit, raw.isolation_level, raw.read_only
        try:
            if write is None:
                raw.autocommit = True
                yield raw
            else:
                # A writer must see commits made while it waited for the session lock, regardless of role defaults.
                raw.isolation_level = IsolationLevel.READ_COMMITTED if write else IsolationLevel.REPEATABLE_READ
                raw.read_only = not write
                with raw.transaction():
                    yield raw
        finally:
            if not raw.closed:
                try:
                    if not raw.broken and raw.info.transaction_status in (
                        TransactionStatus.INTRANS,
                        TransactionStatus.INERROR,
                    ):
                        raw.rollback()
                    if raw.broken or raw.info.transaction_status != TransactionStatus.IDLE:
                        raw.close()
                    elif write is None:
                        raw.autocommit = original_autocommit
                    else:
                        raw.isolation_level, raw.read_only = original_isolation, original_read_only
                except Error:
                    raw.close()


@dataclass(slots=True)
class PostgresBackend:
    """Checked schema and generation, backed by a process-owned or explicitly owned pool."""

    pool: ConnectionPool = field(repr=False)
    schema: str
    generation: str
    owns_pool: bool = False
    _store_ids: dict[str, int] = field(default_factory=dict, init=False, repr=False)
    _store_ids_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    @classmethod
    def open(cls, settings: ResolvedStoreDatabase) -> PostgresBackend:
        """Open an explicitly owned backend; its caller must close it."""
        assert settings.database_url is not None
        assert settings.pool is not None
        pool = acquire_postgres_pool(settings.database_url, settings.pool)
        try:
            backend = run_with_retry(lambda: _initialize(pool, settings, initialize=True))
            assert backend is not None
            backend.owns_pool = True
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

    def _store_id_hint(self, key: StoreKey) -> int | None:
        with self._store_ids_lock:
            return self._store_ids.get(key.store_key)

    def _forget_store_id(self, key: StoreKey, hint: int) -> None:
        with self._store_ids_lock:
            if self._store_ids.get(key.store_key) == hint:
                del self._store_ids[key.store_key]

    @property
    def _stores_table(self) -> str:
        return qualify_identifier(self.schema, "ss_stores")

    def _session_lock(self, store_id: int, session_id: str) -> int:
        return advisory_lock_key("msess", self.generation, str(store_id), session_id)

    def _verified_lock(self, raw: Connection, key: StoreKey, store_id: int, session_id: str) -> Cursor[tuple[Any, ...]]:
        return _execute(
            raw,
            f"SELECT pg_advisory_xact_lock(?) FROM {self._stores_table} WHERE store_id = ? AND store_key = ?",  # noqa: S608
            (self._session_lock(store_id, session_id), store_id, key.store_key),
        )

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
        with _borrow(self.pool, write=write) as raw:
            if write:
                assert session_id is not None
                store_id = self._lock_store(raw, key, session_id)
            else:
                store_id = self._lookup_store(raw, key)
            yield PostgresSession(raw, self.schema, names, store_id)
        if store_id is not None:
            with self._store_ids_lock:
                self._store_ids[key.store_key] = store_id

    def _lookup_store(self, raw: Connection, key: StoreKey) -> int | None:
        row = _execute(
            raw,
            f"SELECT store_id FROM {self._stores_table} WHERE store_key = ?",  # noqa: S608
            (key.store_key,),
        ).fetchone()
        return None if row is None else row[0]

    def _lock_store(self, raw: Connection, key: StoreKey, session_id: str) -> int:
        if (hint := self._store_id_hint(key)) is not None:
            if self._verified_lock(raw, key, hint, session_id).fetchone() is not None:
                return hint
            self._forget_store_id(key, hint)
        store_id = self._lookup_store(raw, key)
        if store_id is None:
            # Only unpublished stores take the catalog lock. Recheck after a concurrent first publisher commits.
            _execute(
                raw,
                "SELECT pg_advisory_xact_lock(?)",
                (advisory_lock_key("mscatalog", self.generation, key.store_key),),
            )
            store_id = self._lookup_store(raw, key)
        new = store_id is None
        if new:
            # Reserve the identity so even the first writer takes the session lock before inserting in the catalog.
            row = _execute(
                raw,
                "SELECT nextval(pg_get_serial_sequence(?, 'store_id'))",
                (self._stores_table,),
            ).fetchone()
            assert row is not None
            store_id = cast("int", row[0])
        assert store_id is not None
        _execute(
            raw,
            "SELECT pg_advisory_xact_lock(?)",
            (self._session_lock(store_id, session_id),),
        )
        if new:
            _execute(
                raw,
                f"INSERT INTO {self._stores_table} "  # noqa: S608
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
        return store_id

    @staticmethod
    def pipeline_supported() -> bool:
        """Whether libpq supports queuing a batch before the next round trip."""
        from psycopg import Pipeline  # noqa: PLC0415 - optional postgres extra

        return Pipeline.is_supported()

    @contextmanager
    def read_connection(self, names: TableNames, key: StoreKey) -> Iterator[PostgresSession]:
        """Borrow an autocommit connection whose SELECTs scope themselves by catalog key."""
        with _borrow(self.pool, write=None) as raw:
            yield PostgresSession(raw, self.schema, names, None, key.store_key)

    @contextmanager
    def pipelined_write[T](
        self,
        names: TableNames,
        key: StoreKey,
        session_id: str,
        read: Callable[[PostgresSession], T],
    ) -> Iterator[tuple[PostgresSession, T] | None]:
        """Batch the verified lock and reads. The caller finishes with commit_pipeline()."""
        if (hint := self._store_id_hint(key)) is not None and self.pipeline_supported():
            with _borrow(self.pool, write=None) as raw:
                connection = PostgresSession(raw, self.schema, names, hint)
                with raw.pipeline():
                    raw.execute("BEGIN ISOLATION LEVEL READ COMMITTED READ WRITE", prepare=False)
                    locked = self._verified_lock(raw, key, hint, session_id)
                    rows = read(connection)
                if locked.fetchone() is not None:
                    yield connection, rows
                    return
                self._forget_store_id(key, hint)
        # Roll back and return the connection before the caller tries the ordinary write path.
        yield None

    @contextmanager
    def read_transaction(self) -> Iterator[Connection[tuple[Any, ...]]]:
        """Borrow a read-only snapshot for catalog-wide reporting."""
        with _borrow(self.pool, write=False) as raw:
            yield raw

    def stores(self, *, keys: list[str] | None = None, include_private: bool = True) -> list[StoreKey]:
        """Discover published catalog entries, optionally restricted to keys or excluding private stores."""
        clauses = ["store_key = ANY(?::text[])"] if keys is not None else []
        if not include_private:
            clauses.append("source_class != 'private_agent'")
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        with _borrow(self.pool, write=None) as raw:
            return [
                StoreKey(*row)
                for row in _execute(
                    raw,
                    "SELECT store_key, storage_name, source_class, owner_kind, owner_id, private_requester "  # noqa: S608
                    f"FROM {self._stores_table}{where} ORDER BY store_key",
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
            backend = run_with_retry(lambda: _initialize(pool, settings, initialize=initialize))
        finally:
            if acquired and backend is None:
                release_postgres_pool(pool)
        if backend is not None:
            _POOLS[pool_key] = pool
            _BACKENDS[key] = backend
        else:
            _BACKENDS.pop(key, None)
        return backend


def _initialize(
    pool: ConnectionPool,
    settings: ResolvedStoreDatabase,
    *,
    initialize: bool,
) -> PostgresBackend | None:
    with _borrow(pool, write=initialize and settings.expected_generation is None) as raw:
        target = ensure_postgres_schema(
            raw,
            schema=settings.postgres_schema,
            schema_table="ss_schema",
            current_version=_PG_SCHEMA_VERSION,
            ddl=_schema,
            expected=settings.expected_generation,
            initialize=initialize,
            label="session storage",
            error_type=ValueError,
        )
    return None if target is None else PostgresBackend(pool, *target)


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
