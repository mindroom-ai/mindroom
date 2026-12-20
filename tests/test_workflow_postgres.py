"""Workflow-specific PostgreSQL contracts that have no SQLite equivalent."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from dataclasses import replace
from threading import Barrier
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock, PropertyMock
from uuid import UUID, uuid4

import pytest

from mindroom.config.database import StoreDatabaseConfig
from mindroom.config.main import Config
from mindroom.constants import resolve_runtime_paths
from mindroom.database_runtime import clear_pinned_database_settings, pin_database_settings
from mindroom.postgres_utils import PostgresPoolSettings
from mindroom.session_storage.postgres_backend import PostgresBackend as SessionPostgresBackend
from mindroom.workflow_runs import peers, postgres_backend
from mindroom.workflow_runs.models import WorkflowNodeState
from mindroom.workflow_runs.postgres_backend import PostgresBackend, PostgresConnection
from mindroom.workflow_runs.store import WorkflowRunStore, WorkflowRunStoreError, open_workflow_run_store
from tests.support.postgres import postgres_schema_target, register_test_postgres_schema, trace_protocol
from tests.test_workflow_run_store import _node, _run, _seed_settlement_history

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.workflow_runs.store import WorkflowConnection


def test_autocommit_reads_use_one_round_trip(tmp_path: Path, postgres_journal_url: str) -> None:
    """Ordinary workflow reads use one query; snapshots, streaming and failures still work."""
    from psycopg.errors import DivisionByZero  # noqa: PLC0415 - optional postgres extra

    target = postgres_schema_target(postgres_journal_url, prefix="workflow_wire")
    database = target.store_database(pool=PostgresPoolSettings(max_size=1, prepared_statements=False))
    with closing(WorkflowRunStore.from_database(database, sqlite_path=tmp_path / "unused.sqlite3")) as store:
        run, _ = store.reserve_run(_run())
        with store.read_connection() as conn:
            assert isinstance(conn, PostgresConnection)
            raw = conn.connection
            assert raw.autocommit
        for read in (lambda: store.get_run(run.run_id), store.list_runs, lambda: store.nodes(run.run_id)):
            path = tmp_path / "wire"
            with trace_protocol(raw, path):
                read()
            assert path.read_bytes().count(b"ReadyForQuery") == 1

        with store._read_snapshot() as conn:
            assert conn.execute("SHOW transaction_isolation").fetchone() == {"transaction_isolation": "repeatable read"}
            assert conn.execute("SHOW transaction_read_only").fetchone() == {"transaction_read_only": "on"}
        with peers.peek_unread(store, run.run_id, peers.NodeRef("@0", 1, "reader"), ("reader",)) as unread:
            assert list(unread) == []
        with pytest.raises(DivisionByZero), store.read_connection() as conn:
            conn.execute("SELECT 1 / 0")
        with store.read_connection() as conn:
            assert isinstance(conn, PostgresConnection)
            assert conn.connection is raw
            assert conn.execute("SELECT 1 AS ok").fetchone() == {"ok": 1}


def test_generation_guard_is_readonly_and_rejects_future_schema(tmp_path: Path, postgres_journal_url: str) -> None:
    """Reject absent and wrong generations even without any write privilege; serialize initializers."""
    from psycopg import connect, sql  # noqa: PLC0415 - optional dependency used only by live PostgreSQL tests
    from psycopg.conninfo import make_conninfo  # noqa: PLC0415

    target = postgres_schema_target(postgres_journal_url, prefix="workflow_gen")
    schema = f"{target.schema}_new"  # An explicitly configured schema that doesn't exist yet.
    register_test_postgres_schema(schema)
    path = tmp_path / "unused.sqlite3"
    settings = replace(target.store_database(), postgres_schema=schema)
    required = replace(
        settings,
        database_url=make_conninfo(target.database_url, options="-c default_transaction_read_only=on"),
        expected_generation=uuid4(),
    )
    with pytest.raises(WorkflowRunStoreError, match="generation is missing or does not match"):
        WorkflowRunStore.from_database(required, sqlite_path=path)
    meta = sql.Identifier(schema, "workflow_schema")
    with connect(target.database_url, autocommit=True) as raw:
        assert raw.execute("SELECT to_regnamespace(%s)", (schema,)).fetchone() == (None,)

        # More than one opener on an empty database must see the same generation.
        def bootstrap(_: int) -> None:
            WorkflowRunStore.from_database(settings, sqlite_path=path).close()

        with ThreadPoolExecutor(max_workers=4) as workers:
            list(workers.map(bootstrap, range(4)))
        row = raw.execute(sql.SQL("SELECT version, generation FROM {} WHERE singleton = 1").format(meta)).fetchone()
        assert row is not None
        assert row[0] == postgres_backend._PG_SCHEMA_VERSION
        generation = UUID(row[1])
        assert generation.version == 4
        with pytest.raises(WorkflowRunStoreError, match="generation is missing or does not match"):
            WorkflowRunStore.from_database(required, sqlite_path=path)
        matched = replace(required, expected_generation=generation)
        with closing(WorkflowRunStore.from_database(matched, sqlite_path=path)) as guard:
            assert guard.list_runs() == []
        raw.execute(sql.SQL("UPDATE {} SET version = %s").format(meta), (row[0] + 1,))
        for opening in (settings, matched):
            with pytest.raises(WorkflowRunStoreError, match="newer MindRoom"):
                WorkflowRunStore.from_database(opening, sqlite_path=path)
    assert not path.exists()


@pytest.mark.parametrize("pinned_open", [True, False], ids=["pinned", "unpinned"])
@pytest.mark.parametrize("version", [1, 2, 3, 4, 5])
def test_workflow_store_upgrades_and_backfills_settlement_revision(  # noqa: PLR0915 - Downgrade, reopen and prove retention.
    tmp_path: Path,
    postgres_journal_url: str,
    monkeypatch: pytest.MonkeyPatch,
    version: int,
    *,
    pinned_open: bool,
) -> None:
    """Old versions keep their generation and default to no proof; the current schema opens read-only."""
    from psycopg import connect, sql  # noqa: PLC0415 - optional postgres extra
    from psycopg.conninfo import make_conninfo  # noqa: PLC0415

    target = postgres_schema_target(postgres_journal_url, prefix="workflow_upgrade")
    settings, path = target.store_database(), tmp_path / "unused.sqlite3"
    meta = sql.Identifier(target.schema, "workflow_schema")
    runs = sql.Identifier(target.schema, "workflow_runs")
    with closing(WorkflowRunStore.from_database(settings, sqlite_path=path)) as store:
        run, _ = store.reserve_run(_run())
        _seed_settlement_history(store, run)
    with connect(target.database_url) as raw:
        nodes = sql.Identifier(target.schema, "workflow_nodes")
        raw.execute(sql.SQL("DROP TABLE {}").format(sql.Identifier(target.schema, "workflow_control_feedback")))
        amendments = sql.Identifier(target.schema, "workflow_amendments")
        raw.execute(sql.SQL("ALTER TABLE {} DROP COLUMN silent").format(amendments))
        if version < 5:
            raw.execute(sql.SQL("ALTER TABLE {} DROP COLUMN abandoned").format(nodes))
        if version < 4:
            raw.execute(sql.SQL("ALTER TABLE {} DROP COLUMN revision").format(runs))
            if version < 3:
                raw.execute(sql.SQL("ALTER TABLE {} DROP COLUMN settlement_revision").format(runs))
            raw.execute(sql.SQL("ALTER TABLE {} DROP COLUMN wire_digest, DROP COLUMN protected").format(nodes))
            raw.execute(sql.SQL("DROP TABLE {}").format(sql.Identifier(target.schema, "workflow_amendments")))
        if version == 1:
            raw.execute(sql.SQL("ALTER TABLE {} DROP budget_stop_json").format(runs))
            raw.execute(sql.SQL("DROP TABLE {}").format(sql.Identifier(target.schema, "workflow_usage_owners")))
        old = raw.execute(
            sql.SQL("UPDATE {} SET version = %s RETURNING generation").format(meta),
            (version,),
        ).fetchone()
    assert old is not None
    pinned = replace(settings, expected_generation=UUID(old[0]))
    read_only_url = make_conninfo(target.database_url, options="-c default_transaction_read_only=on")
    read_only = replace(pinned, database_url=read_only_url)
    with pytest.raises(WorkflowRunStoreError, match="generation is missing or does not match"):
        WorkflowRunStore.from_database(replace(read_only, expected_generation=uuid4()), sqlite_path=path)
    with pytest.raises(WorkflowRunStoreError, match=f"schema {version} needs a writable upgrade"):
        WorkflowRunStore.from_database(read_only, sqlite_path=path)
    with connect(target.database_url) as raw:
        assert raw.execute(sql.SQL("SELECT version, generation FROM {}").format(meta)).fetchone() == (version, old[0])

    with closing(WorkflowRunStore.from_database(pinned if pinned_open else settings, sqlite_path=path)) as reopened:
        assert reopened.get_run(run.run_id) == run
        assert reopened.amendments(run.run_id) == []
        assert all(
            node.wire_digest is None and not node.protected and not node.abandoned
            for node in reopened.nodes(run.run_id)
        )
        reopened.note_budget_stop(run.run_id, run.epoch, run.owner, {"binding_cap_usd": 1.0}, terminal=False)
    with connect(target.database_url) as raw:
        assert raw.execute(sql.SQL("SELECT version, generation FROM {}").format(meta)).fetchone() == (6, old[0])
        owners = sql.Identifier(target.schema, "workflow_usage_owners")
        assert raw.execute(sql.SQL("SELECT count(*) FROM {}").format(owners)).fetchone() == (0,)
    with closing(WorkflowRunStore.from_database(read_only, sqlite_path=path)) as guard:
        assert guard.get_run(run.run_id).budget_stop == {"binding_cap_usd": 1.0}
        assert guard.settlement_revision(run.run_id) == 2
    monkeypatch.setattr(postgres_backend, "_PG_SCHEMA_VERSION", 3)
    with pytest.raises(WorkflowRunStoreError, match=r"is from a newer MindRoom \(schema 6\)\."):
        WorkflowRunStore.from_database(settings, sqlite_path=path)


def test_both_stores_can_bootstrap_the_same_absent_schema(tmp_path: Path, postgres_journal_url: str) -> None:
    """Concurrent first opens share the namespace, but each creates its own tables and metadata."""
    from psycopg import connect  # noqa: PLC0415 - optional postgres extra

    target = postgres_schema_target(postgres_journal_url, prefix="store_bootstrap")
    schema = f"{target.schema}_new"
    register_test_postgres_schema(schema)
    settings = replace(target.store_database(), postgres_schema=schema)
    with connect(target.database_url) as raw:
        assert raw.execute("SELECT to_regnamespace(%s)", (schema,)).fetchone() == (None,)
    barrier = Barrier(2, timeout=10)

    def open_workflows() -> None:
        barrier.wait()
        with closing(WorkflowRunStore.from_database(settings, sqlite_path=tmp_path / "unused.sqlite3")) as store:
            assert store.list_runs() == []

    def open_sessions() -> None:
        barrier.wait()
        with closing(SessionPostgresBackend.open(settings)) as backend:
            assert backend.stores() == []

    with ThreadPoolExecutor(max_workers=2) as workers:
        workflows = workers.submit(open_workflows)
        sessions = workers.submit(open_sessions)
        workflows.result()
        sessions.result()


@pytest.mark.parametrize("cleanup_failure", ["broken", "dirty", "restore"])
def test_dirty_workflow_connection_is_discarded_without_masking_the_failure(cleanup_failure: str) -> None:
    """A rollback or restoration failure must not shadow the failing workflow write."""
    from psycopg import ProgrammingError  # noqa: PLC0415 - optional postgres extra
    from psycopg.pq import TransactionStatus  # noqa: PLC0415

    status = TransactionStatus.INERROR if cleanup_failure == "dirty" else TransactionStatus.IDLE
    raw = Mock(closed=False, broken=cleanup_failure == "broken", info=SimpleNamespace(transaction_status=status))
    isolation = PropertyMock(side_effect=[None, None, ProgrammingError("isolation level could not be restored")])
    type(raw).isolation_level = isolation
    raw.transaction.return_value = nullcontext()
    pool = Mock()
    pool.connection.return_value = nullcontext(raw)

    msg = "write failed"
    with pytest.raises(RuntimeError, match=msg), PostgresBackend(pool, "test").transaction():
        raise RuntimeError(msg)

    raw.close.assert_called_once_with()
    assert isolation.call_count == (3 if cleanup_failure == "restore" else 2)


def test_schema_isolation_pool_ownership_and_disabled_prepares(tmp_path: Path, postgres_journal_url: str) -> None:
    """Two explicit schemas share a pool without sharing rows or prepared statements."""
    from psycopg.conninfo import make_conninfo  # noqa: PLC0415 - optional postgres extra

    a = postgres_schema_target(postgres_journal_url, prefix="workflow_a")
    b = postgres_schema_target(postgres_journal_url, prefix="workflow_b")
    settings = replace(
        a.store_database(pool=PostgresPoolSettings(max_size=1, statement_timeout_ms=0, prepared_statements=False)),
        database_url=make_conninfo(a.database_url, options=r"-c default_transaction_isolation=repeatable\ read"),
    )
    path = tmp_path / "unused.sqlite3"
    with (
        closing(WorkflowRunStore.from_database(settings, sqlite_path=path)) as first,
        closing(
            WorkflowRunStore.from_database(replace(settings, postgres_schema=b.schema), sqlite_path=path),
        ) as second,
        closing(
            WorkflowRunStore.from_database(
                replace(settings, database_url=a.scoped_url, postgres_schema=None),
                sqlite_path=path,
            ),
        ) as scoped,
    ):
        run, _ = first.reserve_run(_run(origin_job_id="job"))
        assert second.list_runs() == []
        assert second.reserve_run(replace(run, result="another schema"))[1]
        assert scoped.run_at_origin("job") == run
        for _ in range(8):  # Cross psycopg's normal auto-prepare threshold.
            assert first.get_run(run.run_id) == run
        with first.read_connection() as conn:
            assert isinstance(conn, PostgresConnection)
            assert conn.connection.prepare_threshold is None
            assert conn.execute("SHOW transaction_isolation").fetchone() == {"transaction_isolation": "repeatable read"}
            assert conn.execute("SELECT name FROM pg_prepared_statements").fetchall() == []
        with second.write_transaction(run_id=run.run_id) as conn:
            assert conn.execute("SHOW transaction_isolation").fetchone() == {"transaction_isolation": "read committed"}
        first.close()
        first.close()
        assert second.get_run(run.run_id).result == "another schema"
    assert not path.exists()


@pytest.mark.parametrize("failure", ["serialization_failure", "deadlock_detected"])
def test_write_retries_restore_transaction_and_publish_once(
    failure: str,
    tmp_path: Path,
    postgres_journal_url: str,
) -> None:
    """A server-raised retryable error rolls back the whole operation, not just the final statement."""
    target = postgres_schema_target(postgres_journal_url, prefix="workflow_retry")
    db = target.store_database(pool=PostgresPoolSettings(max_size=1))
    path = tmp_path / "unused.sqlite3"
    with closing(WorkflowRunStore.from_database(db, sqlite_path=path)) as store:
        run, _ = store.reserve_run(_run())
        notifications: list[int] = []
        attempts = 0

        def update(conn: WorkflowConnection) -> None:
            nonlocal attempts
            attempts += 1
            conn.execute("UPDATE workflow_runs SET idle_resumes = idle_resumes + 1 WHERE run_id = ?", (run.run_id,))
            if attempts == 1:
                sqlstate = "40001" if failure == "serialization_failure" else "40P01"
                conn.execute("SELECT set_config('workflow_test.retry_state', ?, true)", (sqlstate,))
                conn.execute(
                    "DO $$ BEGIN RAISE EXCEPTION USING ERRCODE = current_setting('workflow_test.retry_state'); END $$",
                )

        store.on_change = lambda run_id: notifications.append(store.get_run(run_id).idle_resumes)
        store.write(update, run_id=run.run_id, changed=run.run_id)
        assert attempts == 2
        assert notifications == [1]


def test_store_opens_using_pinned_settings_before_the_latest_config(tmp_path: Path, postgres_journal_url: str) -> None:
    """Both backend decisions remain pinned until a deliberate startup, including in path-only callers."""
    target = postgres_schema_target(postgres_journal_url, prefix="workflow_pins")
    config = Config()
    paths = replace(
        resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path),
        control_state_root=tmp_path / "control",
        env_file_values={"MINDROOM_DATABASE_URL": target.database_url},
    )
    postgres = config.model_copy(
        update={"workflow_runs": StoreDatabaseConfig(backend="postgres", postgres_schema=target.schema)},
    )
    pin_database_settings(postgres, paths)
    try:
        with closing(open_workflow_run_store(paths, config=config)) as store:
            run, _ = store.reserve_run(_run(attempt=1))
            assert peers.set_state(store, run.run_id, op_id="write", key="step", value=2)["saved"] is True
        with closing(open_workflow_run_store(paths)) as store:
            assert store.is_postgres
            assert peers.all_state(store, run.run_id) == {"step": 2}
            assert not store.database_path.exists()
    finally:
        clear_pinned_database_settings(paths)
    pin_database_settings(config, paths)
    try:
        with closing(open_workflow_run_store(paths, config=postgres)) as store:
            assert not store.is_postgres
            assert store.list_runs() == []
    finally:
        clear_pinned_database_settings(paths)


def test_delete_starting_run_cascades_its_spill_chunks(tmp_path: Path, postgres_journal_url: str) -> None:
    """The same database owns the spill and can clean it on any parent deletion, not only prune."""
    target = postgres_schema_target(postgres_journal_url, prefix="workflow_cascade")
    database = target.store_database()
    with closing(WorkflowRunStore.from_database(database, sqlite_path=tmp_path / "unused.sqlite3")) as store:
        run, _ = store.reserve_run(_run())
        node = store.put_node(_node(state=WorkflowNodeState.COMPLETED, result="x" * (8 * 1024 * 1024)), run.epoch)
        assert node.result_file is not None
        with closing(store.iter_result_bytes(node)) as chunks:
            assert len(next(chunks)) == 1024 * 1024
        assert store.delete_intent(run.run_id, run.owner, run.epoch)
        with store.read_connection() as conn:
            assert not conn.execute("SELECT part FROM workflow_result_chunks").fetchall()
