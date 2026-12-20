"""PostgreSQL schema and transaction primitives for the shared workflow store."""

from __future__ import annotations

import re
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from functools import lru_cache, partial
from typing import TYPE_CHECKING, Any, LiteralString, cast
from uuid import uuid4

from mindroom.postgres_utils import (
    PostgresSchemaUpgradeRequiredError,
    acquire_postgres_pool,
    advisory_lock_key,
    ensure_postgres_schema,
    qualify_identifier,
    release_postgres_pool,
    run_with_retry,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from uuid import UUID

    from psycopg import Connection, Cursor, ServerCursor
    from psycopg_pool import ConnectionPool

    from mindroom.config.database import ResolvedStoreDatabase

__all__ = [
    "AMENDMENT_SCHEMA",
    "CONTROL_FEEDBACK_SCHEMA",
    "PostgresBackend",
    "PostgresConnection",
    "PostgresSchemaError",
]

_PG_SCHEMA_VERSION = 6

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
    "workflow_amendments",
    "workflow_control_feedback",
    "workflow_log",
    "workflow_peer_names",
    "workflow_messages",
    "workflow_cursors",
    "workflow_state",
    "workflow_questions",
    "workflow_usage",
    "workflow_usage_owners",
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
    """Execute workflow SQL on a borrowed connection."""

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
    ) -> Iterator[ServerCursor[dict[str, Any]]]:
        """Use a non-holdable cursor (closed before returning the connection)."""
        transaction = self.connection.transaction() if self.connection.autocommit else nullcontext()
        with transaction, self.connection.cursor(name=f"workflow_{uuid4().hex}") as cursor:
            cursor.itersize = 4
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
    def transaction(self) -> Iterator[PostgresConnection]:
        """Borrow a pooled connection through commit or rollback."""
        with _dict_connection(self.pool, write=True) as raw:
            yield PostgresConnection(raw, self.schema)

    @contextmanager
    def read_connection(self, *, snapshot: bool = False) -> Iterator[PostgresConnection]:
        """Read in autocommit or hold a repeatable snapshot across statements."""
        with _dict_connection(self.pool, write=False if snapshot else None) as raw:
            yield PostgresConnection(raw, self.schema)


@contextmanager
def _dict_connection(
    pool: ConnectionPool,
    *,
    write: bool | None,
) -> Iterator[Connection[dict[str, Any]]]:
    """Borrow for a write transaction, read-only snapshot, or autocommit read (``write=None``)."""
    from psycopg import Error, IsolationLevel  # noqa: PLC0415 - optional postgres extra
    from psycopg.pq import TransactionStatus  # noqa: PLC0415
    from psycopg.rows import dict_row  # noqa: PLC0415

    with pool.connection() as raw:
        db = cast("Connection[dict[str, Any]]", raw)
        original_factory, original_isolation = raw.row_factory, raw.isolation_level
        original_read_only, original_autocommit = raw.read_only, raw.autocommit
        db.row_factory = dict_row
        try:
            if write is None:
                db.autocommit = True
                yield db
            else:
                # Quota and origin reads must see commits made while waiting for an advisory lock,
                # even if the server or role defaults to REPEATABLE READ.
                db.isolation_level = IsolationLevel.READ_COMMITTED if write else IsolationLevel.REPEATABLE_READ
                if not write:
                    db.read_only = True
                with db.transaction():
                    yield db
        finally:
            if not raw.closed:
                if raw.broken or raw.info.transaction_status != TransactionStatus.IDLE:
                    raw.close()
                else:
                    try:
                        raw.row_factory = original_factory
                        if write is None:
                            raw.autocommit = original_autocommit
                        else:
                            raw.isolation_level = original_isolation  # Other stores share this pool.
                            if not write:
                                raw.read_only = original_read_only
                    except Error:
                        raw.close()


def _initialize(pool: ConnectionPool, schema: str | None, expected: UUID | None) -> PostgresBackend:
    from psycopg.errors import InsufficientPrivilege, ReadOnlySqlTransaction  # noqa: PLC0415 - optional postgres extra

    check = partial(
        ensure_postgres_schema,
        schema_table="workflow_schema",
        current_version=_PG_SCHEMA_VERSION,
        ddl=lambda name: (_render(name, statement) for statement in _SCHEMA),
        expected=expected,
        initialize=True,
        label="workflow store",
        error_type=PostgresSchemaError,
        upgrade=_upgrade,
    )
    try:
        with _dict_connection(pool, write=expected is None) as raw:
            target = check(raw, schema=schema)
    except PostgresSchemaUpgradeRequiredError as upgrade:
        try:
            with _dict_connection(pool, write=True) as raw:
                # Recheck the version and pin under the bootstrap lock before writing anything.
                target = check(raw, schema=upgrade.schema, upgrade_pinned=True)
        except (ReadOnlySqlTransaction, InsufficientPrivilege) as exc:
            raise PostgresSchemaError(str(upgrade)) from exc
    assert target is not None
    return PostgresBackend(pool, target[0])


def _upgrade(schema: str, version: int) -> Iterable[str] | None:
    if version not in (1, 2, 3, 4, 5):
        return None
    # Early v1 builds also lacked attribution. Keep the existing generation and ledger intact.
    v2 = (_ADD_BUDGET_STOP, *_USAGE_OWNER_SCHEMA) if version == 1 else ()
    v3 = _SETTLEMENT_REVISION_UPGRADE if version < 3 else ()
    v4 = (*_AMENDMENT_COLUMNS, *AMENDMENT_SCHEMA) if version < 4 else ()
    v5 = (_ADD_ABANDONED,) if version < 5 else ()
    return (_render(schema, statement) for statement in (*v2, *v3, *v4, *v5, *_CONTROL_FEEDBACK_UPGRADE))


AMENDMENT_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS workflow_amendments (
        run_id TEXT NOT NULL REFERENCES workflow_runs(run_id) ON DELETE CASCADE,
        id TEXT NOT NULL, epoch BIGINT NOT NULL, author TEXT NOT NULL, reason TEXT NOT NULL,
        from_digest TEXT NOT NULL, to_digest TEXT NOT NULL, status TEXT NOT NULL, detail TEXT,
        source TEXT, created_at TEXT NOT NULL, PRIMARY KEY (run_id, id)
    )
    """,
    "CREATE UNIQUE INDEX IF NOT EXISTS workflow_amendment_pending ON workflow_amendments(run_id) WHERE source IS NOT NULL",
)
CONTROL_FEEDBACK_SCHEMA = """
    CREATE TABLE IF NOT EXISTS workflow_control_feedback (
        run_id TEXT NOT NULL REFERENCES workflow_runs(run_id) ON DELETE CASCADE,
        op_id TEXT NOT NULL, outcome TEXT, node_seq BIGINT, attempt BIGINT, silent INTEGER,
        PRIMARY KEY (run_id, op_id)
    )
"""
_CONTROL_FEEDBACK_UPGRADE = (
    "ALTER TABLE workflow_amendments ADD COLUMN IF NOT EXISTS silent INTEGER NOT NULL DEFAULT 0",
    CONTROL_FEEDBACK_SCHEMA,
)
_AMENDMENT_COLUMNS = (
    "ALTER TABLE workflow_runs ADD COLUMN IF NOT EXISTS revision TEXT",
    "ALTER TABLE workflow_nodes ADD COLUMN IF NOT EXISTS wire_digest TEXT",
    "ALTER TABLE workflow_nodes ADD COLUMN IF NOT EXISTS protected INTEGER NOT NULL DEFAULT 0",
)
_ADD_ABANDONED = "ALTER TABLE workflow_nodes ADD COLUMN IF NOT EXISTS abandoned INTEGER NOT NULL DEFAULT 0"


_ADD_BUDGET_STOP = "ALTER TABLE workflow_runs ADD COLUMN IF NOT EXISTS budget_stop_json TEXT NOT NULL DEFAULT 'null'"


_SETTLEMENT_REVISION_UPGRADE = (
    "ALTER TABLE workflow_runs ADD COLUMN IF NOT EXISTS settlement_revision BIGINT NOT NULL DEFAULT 0",
    """
    UPDATE workflow_runs AS r SET settlement_revision = coalesce((
        SELECT sum(CASE WHEN state NOT IN ('queued', 'running', 'waiting')
                        THEN generation ELSE generation - 1 END)
        FROM workflow_nodes WHERE run_id = r.run_id AND members_json = 'null'
    ), 0)
    """,
)


_USAGE_OWNER_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS workflow_usage_owners (
        run_id TEXT COLLATE "C" NOT NULL, key TEXT COLLATE "C" NOT NULL, generation BIGINT NOT NULL,
        turn TEXT COLLATE "C" NOT NULL, owner_run_id TEXT COLLATE "C" NOT NULL, owner TEXT COLLATE "C" NOT NULL,
        PRIMARY KEY (run_id, key, generation, turn),
        FOREIGN KEY (run_id, key, generation, turn) REFERENCES workflow_usage(run_id, key, generation, turn)
            ON DELETE CASCADE
    )
    """,
    "CREATE INDEX IF NOT EXISTS workflow_usage_owners_owner_idx ON workflow_usage_owners(owner_run_id, owner)",
)


# Index and constraint names inherit their table's schema:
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
        epoch BIGINT NOT NULL, owner TEXT COLLATE "C", claims_json TEXT NOT NULL, revision TEXT,
        agent_name TEXT COLLATE "C" NOT NULL, owner_user_id TEXT COLLATE "C" NOT NULL,
        room_id TEXT COLLATE "C" NOT NULL, thread_root_event_id TEXT COLLATE "C",
        execution_identity_json TEXT NOT NULL, persona_json TEXT NOT NULL, title TEXT, description TEXT, status_text BYTEA,
        source TEXT NOT NULL, source_digest TEXT NOT NULL, previous_source_digest TEXT, args_json TEXT NOT NULL,
        max_concurrent BIGINT NOT NULL, max_cost_usd DOUBLE PRECISION, large SMALLINT NOT NULL, resource_profile TEXT,
        runtime_seconds_left DOUBLE PRECISION, state TEXT COLLATE "C" NOT NULL,
        attempt BIGINT NOT NULL, idle_resumes BIGINT NOT NULL,
        script_run_id TEXT COLLATE "C", job_id TEXT COLLATE "C", card_event_id TEXT COLLATE "C", card_epoch BIGINT,
        result_json TEXT NOT NULL, error BYTEA, created_at TEXT COLLATE "C" NOT NULL, finished_at TEXT COLLATE "C",
        turn_restrictions_json TEXT, budget_stop_json TEXT NOT NULL DEFAULT 'null',
        settlement_revision BIGINT NOT NULL DEFAULT 0
    )
    """,
    *AMENDMENT_SCHEMA,
    *_CONTROL_FEEDBACK_UPGRADE,
    "CREATE INDEX IF NOT EXISTS workflow_runs_script_run_idx ON workflow_runs(script_run_id)",
    "CREATE INDEX IF NOT EXISTS workflow_runs_parent_run_idx ON workflow_runs(parent_run_id)",
    "CREATE INDEX IF NOT EXISTS workflow_runs_owner_state_idx ON workflow_runs(agent_name, owner_user_id, parent_run_id, state)",
    "CREATE INDEX IF NOT EXISTS workflow_runs_maintenance_idx "
    "ON workflow_runs(created_at DESC, run_id DESC, state, finished_at, job_id, parent_run_id, owner)",
    """
    CREATE TABLE IF NOT EXISTS workflow_nodes (
        run_id TEXT COLLATE "C" NOT NULL REFERENCES workflow_runs(run_id) ON DELETE CASCADE,
        wire_digest TEXT, protected INTEGER NOT NULL DEFAULT 0, abandoned INTEGER NOT NULL DEFAULT 0,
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
    *_USAGE_OWNER_SCHEMA,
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
