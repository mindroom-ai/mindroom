"""PostgreSQL v1 schema and transaction primitives for the shared workflow store."""

from __future__ import annotations

import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any, LiteralString, cast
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
    from collections.abc import Iterable, Iterator
    from uuid import UUID

    from psycopg import Connection, Cursor, ServerCursor
    from psycopg_pool import ConnectionPool

    from mindroom.config.database import ResolvedStoreDatabase

__all__ = ["RESULT_CHUNK_BYTES", "PostgresBackend", "PostgresConnection", "PostgresSchemaError"]

_PG_SCHEMA_VERSION = 1
RESULT_CHUNK_BYTES = 1024 * 1024

# SQLite's on-disk names are kept unchanged. Only SQL written by this package
# goes through the renderer; all user values are bound as parameters.
_TABLES = {
    "workflow_log": "workflow_logs",
    "workflow_cursors": "workflow_peer_reads",
}
_TABLE_NAMES = (
    "workflow_schema",
    "workflow_runs",
    "workflow_sources",
    "workflow_nodes",
    "workflow_log",
    "workflow_peer_names",
    "workflow_messages",
    "workflow_cursors",
    "workflow_state",
    "workflow_questions",
    "workflow_usage",
    "workflow_result_chunks",
    "workflow_peer_calls",
    "workflow_run_workers",
)
_TABLE_TOKEN = re.compile(r"\b(?:" + "|".join(_TABLE_NAMES) + r")\b")


@lru_cache(maxsize=512)
def _render(schema: str, statement: str) -> LiteralString:
    def table(match: re.Match[str]) -> str:
        name = match[0]
        return qualify_identifier(schema, _TABLES.get(name, name))

    return cast("LiteralString", _TABLE_TOKEN.sub(table, statement).replace("?", "%s"))


class PostgresSchemaError(ValueError):
    """The target does not contain the supported workflow database."""


@dataclass(slots=True)
class PostgresConnection:
    """Execute workflow SQL on a borrowed connection inside one transaction."""

    connection: Connection[dict[str, Any]]
    schema: str
    locked_run: dict[str, Any] | None = field(default=None, init=False)

    def execute(self, statement: str, params: tuple[object, ...] = ()) -> Cursor[dict[str, Any]]:
        """Bind values to SQL using explicitly qualified table names."""
        return self.connection.execute(_render(self.schema, statement), params)

    @contextmanager
    def stream(
        self,
        statement: str,
        params: tuple[object, ...],
        *,
        rows_per_fetch: int = 4,
    ) -> Iterator[ServerCursor[dict[str, Any]]]:
        """Use a non-holdable cursor (closed before returning the connection)."""
        with self.connection.cursor(name=f"workflow_{uuid4().hex}") as cursor:
            cursor.itersize = rows_per_fetch
            cursor.execute(_render(self.schema, statement), params)
            yield cursor

    def write_chunks(self, run_id: str, seq: int, generation: int, chunks: Iterable[bytes]) -> None:
        """Copy bounded bytea rows in one transaction without building one huge SQL parameter."""
        statement = "COPY workflow_result_chunks (run_id, seq, generation, part, payload) FROM STDIN (FORMAT BINARY)"
        with self.connection.cursor() as cursor, cursor.copy(_render(self.schema, statement)) as copy:
            copy.set_types(["text", "int8", "int8", "int4", "bytea"])
            for part, payload in enumerate(chunks):
                copy.write_row((run_id, seq, generation, part, payload))

    def advisory_lock(self, namespace: str, *parts: str) -> None:
        """Acquire a lock scoped to this workflow schema and this transaction."""
        self.execute("SELECT pg_advisory_xact_lock(?)", (advisory_lock_key(namespace, self.schema, *parts),))

    def lock_run(self, run_id: str) -> None:
        """Serialize mutations of a run, keeping its epoch/state for the subsequent fence check."""
        self.locked_run = self.execute(
            "SELECT epoch, state FROM workflow_runs WHERE run_id = ? FOR NO KEY UPDATE",
            (run_id,),
        ).fetchone()


@dataclass(frozen=True, slots=True)
class PostgresBackend:
    """A reference to a shared pool and its explicitly qualified workflow schema."""

    pool: ConnectionPool
    schema: str

    @classmethod
    def open(cls, settings: ResolvedStoreDatabase) -> PostgresBackend:
        """Resolve the target once and check or initialize its schema before publishing the store."""
        assert settings.database_url is not None
        assert settings.pool is not None
        pool = acquire_postgres_pool(settings.database_url, settings.pool)
        try:
            return run_with_retry(lambda: _initialize(pool, settings.postgres_schema, settings.expected_generation))
        except BaseException:
            release_postgres_pool(pool)
            raise

    @contextmanager
    def transaction(self, *, write: bool = False) -> Iterator[PostgresConnection]:
        """Borrow a pooled connection through commit or rollback."""
        with _dict_connection(self.pool, write=write) as raw:
            yield PostgresConnection(raw, self.schema)


@contextmanager
def _dict_connection(pool: ConnectionPool, *, write: bool) -> Iterator[Connection[dict[str, Any]]]:
    from psycopg import IsolationLevel  # noqa: PLC0415 - optional postgres extra
    from psycopg.rows import dict_row  # noqa: PLC0415

    with pool.connection() as raw:
        db = cast("Connection[dict[str, Any]]", raw)
        original_factory, original_isolation = raw.row_factory, raw.isolation_level
        db.row_factory = dict_row
        try:
            if write:
                # Quota and origin reads must see commits made while waiting for an advisory lock,
                # even if the server or role defaults to REPEATABLE READ.
                db.isolation_level = IsolationLevel.READ_COMMITTED
                with db.transaction():
                    yield db
            else:
                yield db
        finally:
            raw.row_factory = original_factory
            if write and not raw.closed:
                raw.isolation_level = original_isolation  # Other stores share this pool.


def _initialize(pool: ConnectionPool, schema: str | None, expected: UUID | None) -> PostgresBackend:
    with _dict_connection(pool, write=expected is None) as raw:
        if expected is not None:
            raw.execute("SET TRANSACTION READ ONLY")
        schema = validate_postgres_schema_name(schema if schema is not None else _current_schema(raw))
        connection = PostgresConnection(raw, schema)
        if expected is None:
            connection.advisory_lock("wf_schema")
        catalog = connection.execute(
            "SELECT to_regnamespace(?) AS namespace, to_regclass(?) AS relation",
            (qualify_identifier(None, schema), qualify_identifier(schema, "workflow_schema")),
        ).fetchone()
        assert catalog is not None
        metadata = (
            connection.execute("SELECT version, generation FROM workflow_schema WHERE singleton = 1").fetchone()
            if catalog["relation"] is not None
            else None
        )
        if metadata is not None and metadata["version"] > _PG_SCHEMA_VERSION:
            msg = f"PostgreSQL workflow store is from a newer MindRoom (schema {metadata['version']})."
            raise PostgresSchemaError(msg)
        if expected is not None and (metadata is None or metadata["generation"] != str(expected)):
            msg = "PostgreSQL workflow store generation is missing or does not match expected_generation."
            raise PostgresSchemaError(msg)
        if metadata is None:
            if catalog["namespace"] is None:
                raw.execute(cast("LiteralString", f"CREATE SCHEMA IF NOT EXISTS {qualify_identifier(None, schema)}"))
            for statement in _SCHEMA:
                connection.execute(statement)
            connection.execute(
                "INSERT INTO workflow_schema (singleton, version, generation) VALUES (1, ?, ?)",
                (_PG_SCHEMA_VERSION, str(uuid4())),
            )
        elif metadata["version"] != _PG_SCHEMA_VERSION:
            msg = f"Unsupported PostgreSQL workflow store schema {metadata['version']}."
            raise PostgresSchemaError(msg)
    return PostgresBackend(pool, schema)


def _current_schema(raw: Connection[dict[str, Any]]) -> str:
    row = raw.execute("SELECT current_schema() AS schema").fetchone()
    if row is None or row["schema"] is None:
        msg = "PostgreSQL workflow store needs a current schema or an explicit postgres_schema."
        raise PostgresSchemaError(msg)
    return row["schema"]


# Frozen v1, including the peer receipts and worker admissions present at the
# SQLite v6 baseline. Index and constraint names inherit their table's schema:
# PostgreSQL does not accept a schema prefix in those name positions in CREATE.
_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS workflow_schema (
        singleton SMALLINT PRIMARY KEY CHECK (singleton = 1), version INTEGER NOT NULL, generation TEXT NOT NULL,
        journal_generation TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workflow_runs (
        run_id TEXT COLLATE "C" PRIMARY KEY, origin_job_id TEXT COLLATE "C" UNIQUE, reservation_digest TEXT NOT NULL,
        parent_run_id TEXT COLLATE "C", parent_node_key TEXT COLLATE "C", depth BIGINT NOT NULL,
        epoch BIGINT NOT NULL, owner TEXT COLLATE "C", claims_json TEXT NOT NULL,
        agent_name TEXT COLLATE "C" NOT NULL, owner_user_id TEXT COLLATE "C" NOT NULL,
        room_id TEXT COLLATE "C" NOT NULL, thread_root_event_id TEXT COLLATE "C",
        execution_identity_json TEXT NOT NULL, persona_json TEXT NOT NULL, title TEXT, description TEXT, status_text BYTEA,
        source TEXT NOT NULL, source_digest TEXT NOT NULL, previous_source_digest TEXT, args_json TEXT NOT NULL,
        max_concurrent BIGINT NOT NULL, max_cost_usd DOUBLE PRECISION, large SMALLINT NOT NULL, resource_profile TEXT,
        runtime_seconds_left DOUBLE PRECISION, state TEXT COLLATE "C" NOT NULL,
        attempt BIGINT NOT NULL, idle_resumes BIGINT NOT NULL,
        script_run_id TEXT COLLATE "C", job_id TEXT COLLATE "C", card_event_id TEXT COLLATE "C", card_epoch BIGINT,
        result_json TEXT NOT NULL, error BYTEA, created_at TEXT COLLATE "C" NOT NULL, finished_at TEXT COLLATE "C",
        turn_restrictions_json TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS workflow_runs_script_run_idx ON workflow_runs(script_run_id)",
    "CREATE INDEX IF NOT EXISTS workflow_runs_parent_run_idx ON workflow_runs(parent_run_id)",
    "CREATE INDEX IF NOT EXISTS workflow_runs_owner_state_idx ON workflow_runs(agent_name, owner_user_id, parent_run_id, state)",
    """
    CREATE TABLE IF NOT EXISTS workflow_nodes (
        run_id TEXT COLLATE "C" NOT NULL REFERENCES workflow_runs(run_id) ON DELETE CASCADE,
        key TEXT COLLATE "C" NOT NULL, seq BIGINT NOT NULL, kind TEXT COLLATE "C" NOT NULL,
        lane TEXT COLLATE "C" NOT NULL, idx BIGINT NOT NULL,
        digest TEXT NOT NULL, request_json TEXT NOT NULL, generation BIGINT NOT NULL, attempt BIGINT NOT NULL,
        state TEXT COLLATE "C" NOT NULL, waiting_on TEXT, handle_json TEXT NOT NULL, stale SMALLINT NOT NULL,
        label BYTEA NOT NULL, name TEXT COLLATE "C", phase TEXT, members_json TEXT NOT NULL, session_key TEXT COLLATE "C",
        cached SMALLINT NOT NULL, started_at TEXT COLLATE "C", ended_at TEXT COLLATE "C",
        result_json TEXT NOT NULL, result_file TEXT, error_json TEXT NOT NULL, links_json TEXT NOT NULL,
        result_size_bytes BIGINT, light_request_json TEXT NOT NULL, sandboxed BOOLEAN NOT NULL, has_event_link BOOLEAN NOT NULL,
        PRIMARY KEY (run_id, key), UNIQUE (run_id, seq)
    )
    """,
    "CREATE INDEX IF NOT EXISTS workflow_nodes_stale_state_idx ON workflow_nodes(run_id, stale, state)",
    "CREATE INDEX IF NOT EXISTS workflow_nodes_lane_idx ON workflow_nodes(run_id, lane, idx)",
    "CREATE INDEX IF NOT EXISTS workflow_nodes_session_idx ON workflow_nodes(run_id, session_key, kind)",
    """
    CREATE TABLE IF NOT EXISTS workflow_result_chunks (
        run_id TEXT COLLATE "C" NOT NULL, seq BIGINT NOT NULL, generation BIGINT NOT NULL,
        part INTEGER NOT NULL, payload BYTEA NOT NULL, PRIMARY KEY (run_id, seq, generation, part),
        FOREIGN KEY (run_id, seq) REFERENCES workflow_nodes(run_id, seq) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workflow_usage (
        run_id TEXT COLLATE "C" NOT NULL REFERENCES workflow_runs(run_id) ON DELETE CASCADE,
        key TEXT COLLATE "C" NOT NULL, generation BIGINT NOT NULL, turn TEXT COLLATE "C" NOT NULL,
        attempt BIGINT NOT NULL, usage_json TEXT NOT NULL, PRIMARY KEY (run_id, key, generation, turn)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workflow_log (
        id BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
        run_id TEXT COLLATE "C" NOT NULL REFERENCES workflow_runs(run_id) ON DELETE CASCADE,
        attempt BIGINT NOT NULL, created_at TEXT COLLATE "C" NOT NULL, text BYTEA NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS workflow_logs_run_idx ON workflow_log(run_id, id)",
    "CREATE INDEX IF NOT EXISTS workflow_logs_run_attempt_idx ON workflow_log(run_id, attempt, id)",
    """
    CREATE TABLE IF NOT EXISTS workflow_sources (
        run_id TEXT COLLATE "C" NOT NULL REFERENCES workflow_runs(run_id) ON DELETE CASCADE,
        attempt BIGINT NOT NULL, name TEXT COLLATE "C" NOT NULL, source BYTEA NOT NULL, sha256 TEXT NOT NULL,
        PRIMARY KEY (run_id, attempt, name)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workflow_messages (
        run_id TEXT COLLATE "C" NOT NULL REFERENCES workflow_runs(run_id) ON DELETE CASCADE,
        seq BIGINT NOT NULL, sender_key TEXT COLLATE "C" NOT NULL, sender_generation BIGINT NOT NULL,
        sender_name TEXT NOT NULL, recipient_name TEXT COLLATE "C" NOT NULL, recipient_keys_json TEXT,
        text BYTEA NOT NULL, withdrawn SMALLINT NOT NULL, was_read SMALLINT NOT NULL DEFAULT 0,
        created_at TEXT COLLATE "C" NOT NULL, PRIMARY KEY (run_id, seq)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workflow_cursors (
        run_id TEXT COLLATE "C" NOT NULL REFERENCES workflow_runs(run_id) ON DELETE CASCADE,
        reader_key TEXT COLLATE "C" NOT NULL, reader_generation BIGINT NOT NULL, seq BIGINT NOT NULL,
        PRIMARY KEY (run_id, reader_key, reader_generation)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workflow_state (
        run_id TEXT COLLATE "C" NOT NULL REFERENCES workflow_runs(run_id) ON DELETE CASCADE,
        key TEXT COLLATE "C" NOT NULL, value_json TEXT NOT NULL, version BIGINT NOT NULL DEFAULT 1,
        PRIMARY KEY (run_id, key)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workflow_peer_calls (
        run_id TEXT COLLATE "C" NOT NULL REFERENCES workflow_runs(run_id) ON DELETE CASCADE,
        op_id TEXT COLLATE "C" NOT NULL, result_json TEXT NOT NULL, PRIMARY KEY (run_id, op_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workflow_run_workers (
        run_id TEXT COLLATE "C" NOT NULL REFERENCES workflow_runs(run_id) ON DELETE CASCADE,
        worker_name TEXT COLLATE "C" NOT NULL, owner_scope TEXT NOT NULL, workspace_root TEXT NOT NULL,
        resource_profile TEXT, sandbox_json TEXT, created_at TEXT COLLATE "C" NOT NULL,
        PRIMARY KEY (run_id, worker_name)
    )
    """,
    # Membership projections. Node names, state and links have only one source of truth.
    """
    CREATE TABLE IF NOT EXISTS workflow_peer_names (
        run_id TEXT COLLATE "C" NOT NULL, key TEXT COLLATE "C" NOT NULL, PRIMARY KEY (run_id, key),
        FOREIGN KEY (run_id, key) REFERENCES workflow_nodes(run_id, key) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workflow_questions (
        run_id TEXT COLLATE "C" NOT NULL, key TEXT COLLATE "C" NOT NULL, PRIMARY KEY (run_id, key),
        FOREIGN KEY (run_id, key) REFERENCES workflow_nodes(run_id, key) ON DELETE CASCADE
    )
    """,
)
