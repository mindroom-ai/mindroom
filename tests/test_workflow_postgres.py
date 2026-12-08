"""Workflow-specific PostgreSQL contracts that have no SQLite equivalent."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

import pytest

from mindroom.config.database import ResolvedStoreDatabase, StoreDatabaseConfig
from mindroom.config.main import Config
from mindroom.constants import resolve_runtime_paths
from mindroom.database_runtime import clear_pinned_database_settings, pin_database_settings
from mindroom.postgres_utils import PostgresPoolSettings
from mindroom.workflow_runs import peers
from mindroom.workflow_runs.models import WorkflowNodeState
from mindroom.workflow_runs.postgres_backend import PostgresConnection
from mindroom.workflow_runs.store import WorkflowRunStore, WorkflowRunStoreError, open_workflow_run_store
from tests.support.postgres import postgres_schema_target
from tests.test_workflow_run_store import _node, _run

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.workflow_runs.store import WorkflowConnection


def test_generation_guard_is_readonly_and_rejects_future_schema(tmp_path: Path, postgres_journal_url: str) -> None:
    """Reject absent and wrong generations even without any write privilege; serialize initializers."""
    import psycopg  # noqa: PLC0415 - optional dependency used only by live PostgreSQL tests
    from psycopg import sql  # noqa: PLC0415
    from psycopg.conninfo import make_conninfo  # noqa: PLC0415

    target = postgres_schema_target(postgres_journal_url, prefix="workflow_gen")
    schema = f"{target.schema}_new"  # An explicitly configured schema that doesn't exist yet.
    path = tmp_path / "unused.sqlite3"
    settings = ResolvedStoreDatabase(
        backend="postgres",
        database_url=target.database_url,
        postgres_schema=schema,
        pool=PostgresPoolSettings(),
    )
    required = replace(
        settings,
        database_url=make_conninfo(target.database_url, options="-c default_transaction_read_only=on"),
        expected_generation=uuid4(),
    )
    with pytest.raises(WorkflowRunStoreError, match="generation is missing or does not match"):
        WorkflowRunStore.from_database(required, sqlite_path=path)
    meta = sql.Identifier(schema, "workflow_schema")
    with psycopg.connect(target.database_url, autocommit=True) as raw:
        assert raw.execute("SELECT to_regnamespace(%s)", (schema,)).fetchone() == (None,)

        # More than one opener on an empty database must see the same generation.
        def bootstrap(_: int) -> None:
            WorkflowRunStore.from_database(settings, sqlite_path=path).close()

        with ThreadPoolExecutor(max_workers=4) as workers:
            list(workers.map(bootstrap, range(4)))
        row = raw.execute(sql.SQL("SELECT version, generation FROM {} WHERE singleton = 1").format(meta)).fetchone()
        assert row is not None
        assert row[0] == 1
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


def test_schema_isolation_pool_ownership_and_disabled_prepares(tmp_path: Path, postgres_journal_url: str) -> None:
    """Two explicit schemas share a pool without sharing rows or prepared statements."""
    from psycopg.conninfo import make_conninfo  # noqa: PLC0415 - optional postgres extra

    a = postgres_schema_target(postgres_journal_url, prefix="workflow_a")
    b = postgres_schema_target(postgres_journal_url, prefix="workflow_b")
    settings = ResolvedStoreDatabase(
        backend="postgres",
        database_url=make_conninfo(a.database_url, options=r"-c default_transaction_isolation=repeatable\ read"),
        postgres_schema=a.schema,
        pool=PostgresPoolSettings(max_size=1, statement_timeout_ms=0, prepared_statements=False),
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
    db = ResolvedStoreDatabase(
        backend="postgres",
        database_url=target.database_url,
        postgres_schema=target.schema,
        pool=PostgresPoolSettings(max_size=1),
    )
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
    database = ResolvedStoreDatabase(
        backend="postgres",
        database_url=target.database_url,
        postgres_schema=target.schema,
        pool=PostgresPoolSettings(),
    )
    with closing(WorkflowRunStore.from_database(database, sqlite_path=tmp_path / "unused.sqlite3")) as store:
        run, _ = store.reserve_run(_run())
        node = store.put_node(_node(state=WorkflowNodeState.COMPLETED, result="x" * (8 * 1024 * 1024)), run.epoch)
        assert node.result_file is not None
        with closing(store.iter_result_bytes(node)) as chunks:
            assert len(next(chunks)) == 1024 * 1024
        assert store.delete_intent(run.run_id, run.owner, run.epoch)
        with store.read_connection() as conn:
            assert not conn.execute("SELECT part FROM workflow_result_chunks").fetchall()
