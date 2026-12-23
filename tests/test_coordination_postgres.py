"""PostgreSQL coordination guarantees that SQLite cannot show."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from threading import Barrier
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import pytest

from mindroom.coordination.models import CoordinationError
from mindroom.coordination.store import CoordinationStore
from mindroom.coordination.transaction import Transaction
from tests.support.postgres import postgres_schema_target, register_test_postgres_schema
from tests.test_coordination_kernel import new_scope, worker

if TYPE_CHECKING:
    from mindroom.coordination.models import CoordEvent


def test_scope_lock_refreshes_repeatable_read_default(postgres_journal_url: str) -> None:
    """A blocked park must see mail inserted without modifying the locked scope row."""
    from psycopg import connect, sql  # noqa: PLC0415 - optional PostgreSQL extra
    from psycopg.conninfo import make_conninfo  # noqa: PLC0415

    target = postgres_schema_target(postgres_journal_url, prefix="coord_isolation")
    app = f"coord_{uuid4().hex}"
    dsn = make_conninfo(
        target.database_url,
        options="-c default_transaction_isolation=repeatable\\ read",
        application_name=app,
    )
    settings = replace(target.store_database(), database_url=dsn)
    with closing(CoordinationStore(settings)) as store:
        scope = new_scope(store)
        turn = worker(store, scope, "w")
        with (
            ThreadPoolExecutor(1) as pool,
            connect(target.database_url, autocommit=True) as blocker,
            connect(target.database_url, autocommit=True) as observer,
            blocker.transaction(),
        ):
            blocker.execute(
                sql.SQL("SELECT 1 FROM {} WHERE scope_id = %s FOR UPDATE").format(
                    sql.Identifier(target.schema, "coord_scopes"),
                ),
                (scope,),
            )
            pending = pool.submit(store.check_and_park, scope, "w", ("direct",), activation_id=turn)
            until = time.monotonic() + 10
            while (
                observer.execute(
                    "SELECT 1 FROM pg_stat_activity WHERE application_name = %s AND wait_event_type = 'Lock'",
                    (app,),
                ).fetchone()
                is None
            ):
                assert time.monotonic() < until, "park did not reach the locked scope row"
            blocker.execute(
                sql.SQL(
                    """INSERT INTO {} (scope_id, seq, event_kind, sender, recipients_json, body, payload_json, created_at)
                   VALUES (%s, 1, 'message', 'owner', '["w"]', 'mail', '{{}}', '1970-01-01T00:00:00Z')""",
                ).format(sql.Identifier(target.schema, "coord_events")),
                (scope,),
            )
        park = pending.result(timeout=10)
        assert not park
        assert [event.body for event in store.read_inbox(scope, "w", activation_id=turn)] == ["mail"]


def test_concurrent_schema_creation(postgres_journal_url: str) -> None:
    """Concurrent first openers share one schema and preserve all reservations."""
    target = postgres_schema_target(postgres_journal_url, prefix="coord_boot")
    schema = f"{target.schema}_new"
    register_test_postgres_schema(schema)
    database = replace(target.store_database(), postgres_schema=schema)
    barrier = Barrier(6, timeout=10)

    def open_one(_: int) -> str:
        barrier.wait()
        with closing(CoordinationStore(database)) as store:
            return new_scope(store)

    with ThreadPoolExecutor(6) as pool:
        scopes = list(pool.map(open_one, range(6)))
    with closing(CoordinationStore(database)) as store:
        assert {store.get_scope(scope).scope_id for scope in scopes} == set(scopes)


def test_workflow_generation_checked_before_creation(postgres_journal_url: str) -> None:
    """A pinned workflow generation is checked before creating coordination tables."""
    from psycopg import connect, sql  # noqa: PLC0415 - optional PostgreSQL extra

    target = postgres_schema_target(postgres_journal_url, prefix="coord_generation")
    schema = f"{target.schema}_new"
    register_test_postgres_schema(schema)
    pinned = replace(target.store_database(), postgres_schema=schema, expected_generation=uuid4())
    namespace = sql.Identifier(schema)
    table = sql.Identifier(schema, "workflow_schema")
    with connect(target.database_url, autocommit=True) as raw:
        with pytest.raises(CoordinationError, match="workflow store generation"):
            CoordinationStore(pinned)
        assert raw.execute("SELECT to_regnamespace(%s)", (schema,)).fetchone() == (None,)
        raw.execute(sql.SQL("CREATE SCHEMA {}").format(namespace))
        raw.execute(
            sql.SQL("CREATE TABLE {} (singleton INTEGER PRIMARY KEY, version INTEGER, generation TEXT)").format(table),
        )
        raw.execute(sql.SQL("INSERT INTO {} VALUES (1, 1, %s)").format(table), (str(uuid4()),))
        with pytest.raises(CoordinationError, match="workflow store generation"):
            CoordinationStore(pinned)
        assert raw.execute("SELECT to_regclass(%s)", (f"{schema}.coord_schema",)).fetchone() == (None,)
        raw.execute(sql.SQL("UPDATE {} SET generation = %s").format(table), (str(pinned.expected_generation),))
        with closing(CoordinationStore(pinned)) as store:
            assert store.get_scope(new_scope(store)).authority == {"depth": 1}


def test_c_collation(postgres_journal_url: str) -> None:
    """Even when the server locale is C, the compared columns must explicitly use C."""
    from psycopg import connect  # noqa: PLC0415 - optional PostgreSQL extra

    target = postgres_schema_target(postgres_journal_url, prefix="coord_collation")
    with closing(CoordinationStore(target.store_database())) as store:
        scope = new_scope(store)
        for key in ("ä", "z", "A"):
            store.set_state(scope, "owner", key, None)
        assert [entry.state_key for entry in store.list_state(scope)] == ["A", "z", "ä"]
    with connect(target.database_url) as raw:
        rows = raw.execute(
            """SELECT t.relname, a.attname FROM pg_collation c JOIN pg_attribute a ON a.attcollation = c.oid
               JOIN pg_class t ON t.oid = a.attrelid JOIN pg_namespace n ON n.oid = t.relnamespace
               WHERE n.nspname = %s AND c.collname = 'C' AND t.relkind = 'r'""",
            (target.schema,),
        ).fetchall()
    assert {
        ("coord_scopes", "recipient"),
        ("coord_scopes", "requester_user_id"),
        ("coord_scopes", "room_id"),
        ("coord_scopes", "thread_id"),
        ("coord_members", "member_name"),
        ("coord_events", "event_kind"),
        ("coord_events", "topic"),
        ("coord_state", "state_key"),
        ("coord_ops", "op_id"),
    } <= set(rows)


def test_postgres_retries_the_whole_scope_write(postgres_journal_url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A retryable error after appending must roll back before replaying the write."""
    target = postgres_schema_target(postgres_journal_url, prefix="coord_retry")
    with closing(CoordinationStore(target.store_database())) as store:
        scope = new_scope(store)
        original = Transaction.emit
        attempts = 0

        def emit(tx: Transaction, *args: Any, **kwargs: Any) -> CoordEvent:  # noqa: ANN401 - Forward the event parameters.
            nonlocal attempts
            event = original(tx, *args, **kwargs)
            attempts += 1
            if attempts == 1:
                tx.execute("DO $$ BEGIN RAISE EXCEPTION 'retry' USING ERRCODE = '40001'; END $$", ())
            return event

        monkeypatch.setattr(Transaction, "emit", emit)
        result = store.send(scope, "owner", ("*",), "once")
        assert attempts == 2
        assert store.read_history(scope) == (result.event,)
        assert result.event.seq == 1
