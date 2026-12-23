"""Database connections, schema and scope write locks."""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing, contextmanager
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, LiteralString, cast

from mindroom.coordination.models import CoordinationError, clean_text
from mindroom.postgres_utils import (
    acquire_postgres_pool,
    ensure_postgres_schema,
    qualify_identifier,
    release_postgres_pool,
    run_with_retry,
)
from mindroom.sqlite_utils import begun, enter_wal

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from psycopg import Connection, Cursor
    from psycopg_pool import ConnectionPool

    from mindroom.config.database import ResolvedStoreDatabase
    from mindroom.tool_jobs.conversation_key import ConversationKey

_SCHEMA = """
CREATE TABLE coord_scopes (
    scope_id TEXT COLLATE "C" PRIMARY KEY, owner_agent TEXT COLLATE "C" NOT NULL,
    recipient TEXT COLLATE "C" NOT NULL, authority_json TEXT NOT NULL, source_event_id TEXT,
    room_id TEXT COLLATE "C" NOT NULL, thread_id TEXT COLLATE "C", requester_user_id TEXT COLLATE "C" NOT NULL,
    silent INTEGER NOT NULL DEFAULT 0, title TEXT NOT NULL DEFAULT '', status TEXT COLLATE "C" NOT NULL,
    max_cost_usd DOUBLE PRECISION, spent_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0,
    max_total_wakes BIGINT NOT NULL DEFAULT 40, total_wakes BIGINT NOT NULL DEFAULT 0,
    max_wakes_per_member BIGINT NOT NULL DEFAULT 12, max_ping_pong_turns BIGINT NOT NULL DEFAULT 6,
    quiescence_notified_seq BIGINT NOT NULL DEFAULT 0, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, closed_at TEXT
);
CREATE INDEX coord_conversation ON coord_scopes (room_id, thread_id, recipient, requester_user_id, silent, status);
CREATE TABLE coord_members (
    scope_id TEXT COLLATE "C" NOT NULL REFERENCES coord_scopes ON DELETE CASCADE,
    member_name TEXT COLLATE "C" NOT NULL, subagent_id TEXT, agent_name TEXT NOT NULL, request_json TEXT NOT NULL,
    role TEXT COLLATE "C" NOT NULL DEFAULT 'worker', status TEXT COLLATE "C" NOT NULL,
    active_activation_id TEXT COLLATE "C", settling_activation_id TEXT COLLATE "C",
    wake_count BIGINT NOT NULL DEFAULT 0, spent_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0, max_cost_usd DOUBLE PRECISION,
    last_wake_sender TEXT COLLATE "C", ping_pong_streak BIGINT NOT NULL DEFAULT 0,
    last_summary TEXT, last_error TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, PRIMARY KEY (scope_id, member_name)
);
CREATE INDEX coord_queue ON coord_members (scope_id, member_name) WHERE status = 'queued';
CREATE TABLE coord_events (
    scope_id TEXT COLLATE "C" NOT NULL REFERENCES coord_scopes ON DELETE CASCADE,
    seq BIGINT NOT NULL, event_kind TEXT COLLATE "C" NOT NULL, sender TEXT COLLATE "C" NOT NULL,
    recipients_json TEXT NOT NULL, topic TEXT COLLATE "C", body TEXT NOT NULL, payload_json TEXT NOT NULL DEFAULT '{}',
    activation_id TEXT, created_at TEXT NOT NULL, PRIMARY KEY (scope_id, seq)
);
CREATE TABLE coord_cursors (
    scope_id TEXT COLLATE "C" NOT NULL, member_name TEXT COLLATE "C" NOT NULL,
    last_read_seq BIGINT NOT NULL DEFAULT 0, staged_seq BIGINT NOT NULL DEFAULT 0, updated_at TEXT NOT NULL,
    PRIMARY KEY (scope_id, member_name), FOREIGN KEY (scope_id, member_name) REFERENCES coord_members ON DELETE CASCADE
);
CREATE TABLE coord_state (
    scope_id TEXT COLLATE "C" NOT NULL REFERENCES coord_scopes ON DELETE CASCADE,
    state_key TEXT COLLATE "C" NOT NULL, value_json TEXT NOT NULL, version BIGINT NOT NULL DEFAULT 1,
    updated_by TEXT NOT NULL, updated_at TEXT NOT NULL, PRIMARY KEY (scope_id, state_key)
);
CREATE TABLE coord_subscriptions (
    scope_id TEXT COLLATE "C" NOT NULL, member_name TEXT COLLATE "C" NOT NULL,
    conditions_json TEXT NOT NULL, after_seq BIGINT NOT NULL, deadline_ms BIGINT, created_at TEXT NOT NULL,
    PRIMARY KEY (scope_id, member_name), FOREIGN KEY (scope_id, member_name) REFERENCES coord_members ON DELETE CASCADE
);
CREATE INDEX coord_deadline ON coord_subscriptions (deadline_ms) WHERE deadline_ms IS NOT NULL;
CREATE TABLE coord_ops (
    scope_id TEXT COLLATE "C" NOT NULL REFERENCES coord_scopes ON DELETE CASCADE,
    op_id TEXT COLLATE "C" NOT NULL, member_name TEXT COLLATE "C" NOT NULL, op_kind TEXT COLLATE "C" NOT NULL,
    activation_id TEXT COLLATE "C", result_json TEXT NOT NULL, created_at TEXT NOT NULL, PRIMARY KEY (scope_id, op_id)
)
""".strip().split(";")
_TABLE = re.compile(r"\b(?:coord_(?:scopes|members|events|cursors|state|subscriptions|ops|schema)|workflow_schema)\b")


@lru_cache(maxsize=256)
def _render(schema: str, statement: str) -> LiteralString:
    return cast(
        "LiteralString",
        _TABLE.sub(lambda match: qualify_identifier(schema, match[0]), statement).replace("?", "%s"),
    )


type Rows = sqlite3.Cursor | Cursor[dict[str, Any]]
type Execute = Callable[[str, tuple[object, ...]], Rows]


def _initialize(raw: Connection, settings: ResolvedStoreDatabase) -> str:
    with raw.transaction():
        raw.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
        schema = settings.postgres_schema or (raw.execute("SELECT current_schema()").fetchone() or (None,))[0]
        if schema is None:
            msg = "Coordination needs a PostgreSQL schema"
            raise CoordinationError(msg)
        if settings.expected_generation is not None:
            table = qualify_identifier(schema, "workflow_schema")
            (exists,) = raw.execute("SELECT to_regclass(%s)", (table,)).fetchone() or (None,)
            row = (
                raw.execute(_render(schema, "SELECT generation FROM workflow_schema WHERE singleton = 1")).fetchone()
                if exists
                else None
            )
            if row != (str(settings.expected_generation),):
                msg = "PostgreSQL workflow store generation is missing or does not match expected_generation"
                raise CoordinationError(msg)
        ensure_postgres_schema(
            raw,
            schema=schema,
            schema_table="coord_schema",
            current_version=1,
            expected=None,
            initialize=True,
            label="coordination store",
            error_type=CoordinationError,
            ddl=lambda name: (
                _render(name, sql)
                for sql in (
                    "CREATE TABLE coord_schema (singleton SMALLINT PRIMARY KEY CHECK (singleton = 1), version INTEGER NOT NULL, generation TEXT NOT NULL)",
                    *_SCHEMA,
                )
            ),
        )
    return schema


class Database:
    """Open short SQLite connections or borrow from the shared PostgreSQL pool."""

    def __init__(self, database: Path | ResolvedStoreDatabase) -> None:
        self.path = database if isinstance(database, Path) else None
        self.pool: ConnectionPool | None = None
        if isinstance(database, Path):
            database.parent.mkdir(parents=True, exist_ok=True)
            with closing(self._sqlite()) as connection:
                enter_wal(connection)
                with begun(connection, write=True):
                    version = connection.execute("PRAGMA user_version").fetchone()["user_version"]
                    if version == 0:
                        for statement in _SCHEMA:
                            connection.execute(statement.replace(' COLLATE "C"', ""))
                        connection.execute("PRAGMA user_version = 1")
                    elif version != 1:
                        msg = f"Unsupported SQLite coordination schema {version}"
                        raise CoordinationError(msg)
        else:
            assert database.database_url is not None
            assert database.pool is not None
            pool = acquire_postgres_pool(database.database_url, database.pool)
            try:
                with pool.connection() as raw:
                    self.schema = run_with_retry(lambda: _initialize(raw, database))
            except BaseException:
                release_postgres_pool(pool)
                raise
            self.pool = pool

    def _sqlite(self) -> sqlite3.Connection:
        assert self.path is not None
        db = sqlite3.connect(self.path, isolation_level=None, timeout=30)
        db.row_factory = lambda cursor, row: {column[0]: value for column, value in zip(cursor.description, row)}
        db.execute("PRAGMA foreign_keys = ON")
        return db

    @contextmanager
    def read(self, *, write: bool = False) -> Iterator[Execute]:
        """Borrow a connection only while executing synchronous SQL."""
        if self.pool is None:
            with closing(self._sqlite()) as raw, begun(raw, write=write):
                yield raw.execute
        else:
            from psycopg.rows import dict_row  # noqa: PLC0415 - optional postgres extra

            with self.pool.connection() as raw, raw.transaction(), raw.cursor(row_factory=dict_row) as cursor:
                if write:
                    cursor.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
                yield lambda statement, params: cursor.execute(_render(self.schema, statement), params)

    def transaction[T](self, scope_id: str, action: Callable[[Execute], T]) -> T:
        """Lock the scope before any reads and retry the whole write on PostgreSQL."""

        def run() -> T:
            with self.read(write=True) as execute:
                if self.pool is not None:
                    execute("SELECT scope_id FROM coord_scopes WHERE scope_id = ? FOR UPDATE", (scope_id,))
                return action(execute)

        return run_with_retry(run) if self.pool is not None else run()

    def rows(self, statement: str, *params: object) -> list[dict[str, Any]]:
        """Read a projection that does not need a scope lock."""
        with self.read() as execute:
            return execute(statement, params).fetchall()

    def has_waiting_scope(self, key: ConversationKey) -> bool:
        """Look up a parked member in the given conversation."""
        thread = "s.thread_id IS NULL" if key.thread_id is None else "s.thread_id = ?"
        params = () if key.thread_id is None else (clean_text(key.thread_id),)
        return bool(
            self.rows(
                f"""SELECT 1 FROM coord_scopes s JOIN coord_members m ON s.scope_id = m.scope_id
                WHERE s.recipient = ? AND s.room_id = ? AND s.requester_user_id = ? AND s.silent = ?
                AND s.status = 'open' AND m.status = 'parked' AND {thread} LIMIT 1""",  # noqa: S608
                clean_text(key.recipient),
                clean_text(key.room_id),
                clean_text(key.requester_id),
                int(key.silent),
                *params,
            ),
        )

    def close(self) -> None:
        """Release the pool reference."""
        if self.pool is not None:
            release_postgres_pool(self.pool)
            self.pool = None
