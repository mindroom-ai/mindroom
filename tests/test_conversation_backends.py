"""Conversation parity, transaction fences, and runtime routing on real SQLite and PostgreSQL stores."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from time import time
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock, patch
from uuid import UUID, uuid4

import pytest

from mindroom.agent_loop.tools import media_follow_up, tool_result_message
from mindroom.budgets.pricing import model_prices
from mindroom.budgets.spend import collect_monthly_spend
from mindroom.config.agent import AgentConfig, AgentPrivateConfig
from mindroom.config.database import ResolvedStoreDatabase, StoreDatabaseConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig, ModelPricing, ModelPricingTier
from mindroom.constants import resolve_runtime_paths
from mindroom.database_runtime import clear_pinned_database_settings, pin_database_settings
from mindroom.helper_usage import record_system_usage
from mindroom.history.manual import scope_has_session
from mindroom.history.redacted_messages import blank_redacted_messages
from mindroom.history.session_context import create_scope_session_storage
from mindroom.history.types import HistoryScope
from mindroom.llm.media import Audio, File, Image, Video
from mindroom.llm.message_meta import MessageMeta
from mindroom.llm.messages import PRUNED_MEDIA_FOLLOW_UP_TEXT, Message
from mindroom.llm.provider import ModelIdentity
from mindroom.llm.runs import RunRecord, RunStatus, TeamRunRecord, ToolExecution
from mindroom.llm.usage import Decoded, HelperUsage, MessageMetrics, ProviderCall, RunMetrics, TokenCounts
from mindroom.media_delivery import video_result
from mindroom.native_compaction import AFTER_CHECKPOINT_KEY, replay_basis
from mindroom.postgres_utils import PostgresPoolSettings, close_all_postgres_pools
from mindroom.prompt_message_tags import DELETED_MESSAGE_NOTE, render_msg_tag
from mindroom.run_metadata_keys import MATRIX_EVENT_ID_METADATA_KEY
from mindroom.session_storage import store as store_module
from mindroom.session_storage import summary_rows
from mindroom.session_storage.agent_storage import (
    create_session_storage,
    create_state_storage,
    prepare_configured_conversation_storage,
    state_store_key,
)
from mindroom.session_storage.lanes import run_session_storage_operation
from mindroom.session_storage.postgres_backend import PostgresSession
from mindroom.session_storage.store import (
    ConversationStore,
    delete_runs_in_transaction,
    persist_to,
    save_compaction_usage,
)
from mindroom.session_storage.types import ConversationSession
from mindroom.tool_system.worker_routing import build_requester_execution_identity
from mindroom.usage import stats_storage
from mindroom.usage.provider_usage_scan import scan_provider_usage
from mindroom.usage.settlement import price_run_usage
from mindroom.usage.stats import collect_admin_usage
from mindroom.usage.stats_storage import (
    UsageSessionRow,
    UsageStorageDiagnostic,
    UsageStorageSource,
    discover_admin_usage_sources,
    discover_private_usage_sources,
    discover_self_usage_sources,
    iter_usage_storage_rows,
)
from mindroom.usage.storage import SYSTEM_USAGE_OWNER, SYSTEM_USAGE_STORAGE_NAME
from tests.support.postgres import postgres_schema_target, register_test_postgres_schema, trace_protocol

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.session_storage.dialect import Connection

_OWNER = HistoryScope(kind="agent", scope_id="code")
_ALICE = "@alice:example.org"
_BOB = "@bob:example.org"
_TEST_URL_SETTING = "PHASE3_TEST_DATABASE_URL"


def _store(path: Path, db: ResolvedStoreDatabase, *, explicit: bool = False) -> ConversationStore:
    if db.backend == "sqlite":
        return create_state_storage("code", path, _OWNER)
    factory = ConversationStore.open_postgres if explicit else ConversationStore.from_database
    return factory(path / "sessions" / "code.db", db, state_store_key("code", _OWNER))


def _session(sid: str = "s") -> ConversationSession:
    return ConversationSession(session_id=sid, kind="agent", owner_id="code")


def _run(rid: str, sid: str = "s", **changes: object) -> RunRecord:
    return replace(
        RunRecord(
            run_id=rid,
            session_id=sid,
            agent_id="code",
            user_id=_ALICE,
            status=RunStatus.completed,
            messages=[Message(role="assistant", content=f"answer {rid}\0")],
            metadata={MATRIX_EVENT_ID_METADATA_KEY: f"${rid}", "room_id": "!room"},
        ),
        **changes,
    )


def test_full_conversation_round_trip(tmp_path: Path, conversation_database: ResolvedStoreDatabase) -> None:
    store = _store(tmp_path, conversation_database)
    session = _session()
    assert store.log_end() == 0
    assert not store.has_session("s")
    assert store.load_session("s") is None
    assert not store.patch_run_metadata("s", "absent", {"missing": True})
    session.session_state["start"] = True
    call = ProviderCall(
        provider_attempt_id="attempt",
        provider="test",
        started_at=time(),
        duration_ms=4,
        outcome="completed",
        run_id="first",
    )
    first = _run("first", provider_calls=(call,), tools=[ToolExecution(tool_call_id="tool", tool_name="search")])
    paused = _run("paused", status=RunStatus.paused)
    assert store.save_run(session, first, record_usage=True, state={"checkpoint": 1}) == "written"
    assert store.save_run(session, paused, record_usage=False) == "written"
    assert store.save_run(session, _run("last"), record_usage=False) == "written"
    assert store.save_run(session, replace(paused, status=RunStatus.completed), record_usage=True) == "written"
    assert store.save_run(session, first, record_usage=False) == "final"
    assert store.log_end() == 4
    assert [(seq, r.run_id) for seq, r in store.logged_runs("s")] == [(1, "first"), (3, "last"), (4, "paused")]
    assert [r.run_id for r in store.agent_run_with_predecessor("s", "code", "paused")] == ["paused", "last"]
    assert store.agent_run_with_predecessor("s", "another", "paused") == []
    assert store.run_provider_calls("s", ["absent", "first"], include_members=False).value == (call,)
    store.update_metadata(session, lambda meta: {**(meta or {}), "kept": True})
    assert store.read_session_metadata("s") == {"kept": True}
    assert store.has_session("s")
    assert store.list_updated_sessions(since=0)[0][0] == "s"
    assert store.patch_run_metadata("s", "first", {"patched": True})
    loaded = store.load_session("s")
    assert loaded is not None
    assert loaded.session_state == loaded.stored_session_state == {"checkpoint": 1}
    assert loaded.metadata == {"kept": True}
    assert loaded.runs == store.list_runs("s")
    assert loaded.runs[0].messages[0].content == "answer first\0"
    assert loaded.runs[0].tools == first.tools
    assert loaded.runs[0].metadata == {**(first.metadata or {}), "patched": True}
    interrupted = replace(first, messages=[Message(role="assistant", content="partial")], provider_calls=())
    assert store.save_interrupted_record(session, interrupted) == "written"
    store.reload_log(loaded)
    assert loaded.runs[0].messages[0].content == "partial"
    assert store.get_run("first") == loaded.runs[0]
    assert store.log_end() == 4
    assert store.run_provider_calls("s", ["first"], include_members=True).value == (call,)
    store.save_independent_usage(
        session_id="s",
        usage_id="routing:one",
        kind="routing",
        requester_id=_ALICE,
        usage=HelperUsage(run_id="one", model="example", provider="test", metrics=RunMetrics(), created_at=time()),
    )
    save_compaction_usage(
        store,
        session_id="s",
        requester_id=_ALICE,
        model=ModelIdentity(id="example", provider="test"),
        usage=MessageMetrics(tokens=TokenCounts(input_tokens=3)),
        initial_session=None,
    )
    assert store.ledger_only_run_usage("s") == Decoded(({}, ()))
    deleted = store.write_transaction(
        "s",
        lambda db: delete_runs_in_transaction(db, store.names, ["first"], session_id="s"),
    )
    assert deleted == {"first"}
    assert store.get_run("first") is None
    assert store.run_provider_calls("s", ["first"], include_members=False).value == (call,)
    assert store.ledger_only_run_usage("s") == Decoded(({"first": RunMetrics()}, (call,)))
    if store.is_postgres:
        assert not store.path.exists()


@pytest.mark.parametrize("provider_data", [["opaque", 42], "opaque"])
def test_round_trips_non_mapping_message_provider_data(
    tmp_path: Path,
    conversation_database: ResolvedStoreDatabase,
    provider_data: object,
) -> None:
    store = _store(tmp_path, conversation_database)
    message = Message.from_dict({"role": "assistant", "content": "done", "provider_data": provider_data})
    assert store.save_run(_session(), _run("one", messages=[message]), record_usage=False) == "written"
    run = store.get_run("one")
    assert run is not None
    (loaded,) = run.messages or []
    assert loaded.to_dict() == message.to_dict()


def test_checkpoint_fold_wake_and_tool_recall(tmp_path: Path, conversation_database: ResolvedStoreDatabase) -> None:
    store = _store(tmp_path, conversation_database)
    session = _session()
    answer = Message(role="assistant", content="done\0")
    store.save_run(session, _run("one", messages=[answer]), record_usage=False)
    proof = summary_rows.read_prefix_proof(
        storage=store,
        session=session,
        runs=session.runs,
        previous_summary=None,
        require_unmodified_tail=True,
    )
    assert proof is not None
    checkpoint = {"route": "test", "basis": replay_basis(None, session.runs), "checkpoint": "last"}
    assert summary_rows.attach_native_after_checkpoint(
        store,
        session=session,
        proof=proof,
        runs=session.runs,
        checkpoint=checkpoint,
    )
    assert session.runs[0].messages[-1].provider_data[AFTER_CHECKPOINT_KEY] == checkpoint
    basis = summary_rows.read_fold_basis(store, session=session)
    assert basis is not None
    assert basis.runs == tuple(session.runs)
    wake = Message(role="user", content="wake", meta=MessageMeta(runtime_event="wake"))
    tool = Message(role="tool", content="value\0", tool_call_id="call")
    run = _run("two", status=RunStatus.running, messages=[wake, tool])
    assert (
        summary_rows.append_summary(
            store,
            session_id="s",
            scope_key=_OWNER.key,
            proof=basis.proof,
            summary="folded",
            fold=summary_rows.Fold(run, (wake, tool), frozenset()),
            session=session,
        )
        is not None
    )
    assert summary_rows.has_folded_wake(store, session_id="s", scope_key=_OWNER.key, event_ids={"$two"})
    assert not summary_rows.has_folded_wake(store, session_id="s", scope_key=_OWNER.key, event_ids={"$other"})
    assert summary_rows.folded_tool_call_ids(store, session_id="s", run_id="two") == {"call"}
    assert store.save_run(session, replace(run, status=RunStatus.completed), record_usage=False) == "written"

    def recall(scope: HistoryScope, *, folded: bool) -> list[Message]:
        return store.recall_tool_outputs(
            "s",
            scope,
            "call",
            message_id=tool.id,
            supported_versions={1},
            include_folded=folded,
            accepts=lambda _message, is_folded: is_folded,
            limit=10,
        )

    assert recall(_OWNER, folded=True) == [tool]
    assert recall(_OWNER, folded=False) == []
    assert recall(HistoryScope(kind="agent", scope_id="stranger"), folded=True) == []
    summary_rows.retire(store, session=session, scope_key=_OWNER.key)
    assert recall(_OWNER, folded=True) == []


def test_concurrent_writers_keep_unique_gap_free_allocations(
    tmp_path: Path,
    conversation_database: ResolvedStoreDatabase,
) -> None:
    handles = [_store(tmp_path, conversation_database) for _ in range(6)]
    barrier = threading.Barrier(len(handles))

    def write(worker: int) -> None:
        db = handles[worker]
        barrier.wait(timeout=10)
        for i in range(4):
            # Every worker writes the shared session as well as ones that must be able to progress independently.
            session = _session("shared" if i % 2 else str(worker))
            db.save_run(session, _run(f"r-{worker}-{i}", session.session_id), record_usage=False)
            db.update_metadata(session, lambda old: {"count": (old or {}).get("count", 0) + 1})

    with ThreadPoolExecutor(max_workers=len(handles)) as workers:
        list(workers.map(write, range(len(handles))))
    store = handles[0]
    counts = {sid: store.read_session_metadata(sid) for sid, _ in store.list_updated_sessions(since=0)}
    assert counts == {"shared": {"count": 12}, **{str(i): {"count": 2} for i in range(6)}}
    assert sorted(seq for sid in counts for seq, _ in store.logged_runs(sid)) == list(range(1, 25))
    assert store.log_end() == 24


@pytest.fixture
def pg_database(postgres_journal_url: str) -> ResolvedStoreDatabase:
    target = postgres_schema_target(postgres_journal_url, prefix="ss_contract")
    return target.store_database()


def test_postgres_read_round_trips(tmp_path: Path, pg_database: ResolvedStoreDatabase) -> None:
    db = replace(pg_database, pool=PostgresPoolSettings(max_size=1, prepared_statements=False))
    with closing(_store(tmp_path, db, explicit=True)) as store:
        assert store.postgres is not None
        session = _session()
        paused = _run("member", status=RunStatus.paused, parent_run_id="team")
        team = TeamRunRecord(run_id="team", team_id="crew", session_id="s", status=RunStatus.paused)
        store.save_run(session, paused, record_usage=False)
        store.save_run(session, team, record_usage=False)
        assert isinstance(session.runs[-1], TeamRunRecord)
        assert session.runs[-1].member_responses == [paused]
        with store.postgres.pool.connection() as raw:
            pass
        path = tmp_path / "wire"
        for read, snapshot in (
            (lambda: store.read_session_metadata("s"), False),
            (lambda: store.get_run("team"), False),
            (lambda: store.load_session("s"), True),
        ):
            with trace_protocol(raw, path):
                read()
            wire = path.read_bytes()
            assert wire.count(b"ReadyForQuery") == 1, wire
            assert (b"BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY" in wire) is snapshot, wire
        loaded_team = store.get_run("team")
        assert isinstance(loaded_team, TeamRunRecord)
        assert loaded_team.member_responses == [paused]
        for operation, allocates in (
            (lambda: store.update_metadata(session, lambda _: {"updated": True}), False),
            (lambda: store.update_metadata(session, lambda current: current), False),
            (lambda: store.update_metadata(_session("metadata-only"), lambda _: {"created": True}), False),
            (lambda: store.save_run(session, _run("new", status=RunStatus.paused), record_usage=True), True),
            (lambda: store.save_run(session, _run("new", status=RunStatus.paused), record_usage=False), False),
            (lambda: store.save_run(session, _run("new"), record_usage=False), True),
        ):
            with trace_protocol(raw, path):
                operation()
            wire = path.read_bytes()
            assert wire.count(b"ReadyForQuery") == 2, wire
            assert (b"SET next_seq = next_seq + 1" in wire) is allocates
            if allocates:
                allocation_batch = wire.split(b"SET next_seq = next_seq + 1", 1)[1]
                assert b"ReadyForQuery" not in allocation_batch.split(b"COMMIT", 1)[0]
        with store.postgres.pool.connection() as raw:
            assert not raw.autocommit
            assert raw.execute("SELECT name FROM pg_prepared_statements").fetchall() == []


def test_store_id_hint_survives_catalog_reset(tmp_path: Path, pg_database: ResolvedStoreDatabase) -> None:
    from psycopg import connect, sql  # noqa: PLC0415

    store = _store(tmp_path, pg_database)
    assert store.postgres is not None
    assert store.store_key is not None
    sibling_key = state_store_key("other", HistoryScope(kind="agent", scope_id="other"))
    sibling = replace(store, store_key=sibling_key)
    store.update_metadata(_session(), lambda _: {"old": True})
    hint = store.postgres._store_id_hint(store.store_key)
    assert hint is not None
    failed = ValueError("rollback")
    with pytest.raises(ValueError, match="rollback"), sibling.transaction(write=True, session_id="s"):
        raise failed
    assert store.postgres._store_id_hint(sibling_key) is None
    assert store.postgres.stores() == [store.store_key]
    assert pg_database.database_url is not None
    assert pg_database.postgres_schema is not None
    catalog = sql.Identifier(pg_database.postgres_schema, "ss_stores")
    with connect(pg_database.database_url, autocommit=True) as raw:
        raw.execute(sql.SQL("TRUNCATE {} RESTART IDENTITY CASCADE").format(catalog))
    sibling.update_metadata(_session(), lambda _: {"sibling": True})
    assert store.postgres._store_id_hint(sibling_key) == hint
    assert store.read_session_metadata("s") is None
    store.update_metadata(_session(), lambda _: {"new": True})
    assert store.postgres._store_id_hint(store.store_key) != hint
    assert store.read_session_metadata("s") == {"new": True}
    assert sibling.read_session_metadata("s") == {"sibling": True}


def test_pipelined_cross_session_collision_rolls_back_sequence_and_children(
    tmp_path: Path,
    pg_database: ResolvedStoreDatabase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _store(tmp_path, pg_database)
    store.update_metadata(_session("warmup"), lambda _: {"warm": True})
    phase_two = PostgresSession.commit_pipeline
    barrier = threading.Barrier(2, timeout=5)

    @contextmanager
    def race(db: PostgresSession) -> Iterator[None]:
        barrier.wait()  # Both sessions saw the run ID as absent before either tried its INSERT.
        with phase_two(db):
            yield

    def save(session_id: str) -> None:
        run = _run(
            "same",
            session_id,
            messages=[Message(role="assistant", content=session_id)],
            tools=[ToolExecution(tool_call_id="tool", tool_name="search", result=session_id)],
        )
        assert store.save_run(_session(session_id), run, record_usage=True) == "written"

    with monkeypatch.context() as patcher, ThreadPoolExecutor(max_workers=2) as workers:
        patcher.setattr(PostgresSession, "commit_pipeline", race)
        one, two = workers.submit(save, "one"), workers.submit(save, "two")
    first, second = one.exception(), two.exception()
    assert (first is None) != (second is None)
    error = first or second
    assert isinstance(error, ValueError)
    msg = "Run ID already belongs to another session in this conversation store"
    assert str(error) == msg
    winner, loser = ("one", "two") if first is None else ("two", "one")
    run = store.get_run("same")
    assert run is not None
    assert run.session_id == winner
    assert [message.content for message in run.messages] == [winner]
    assert run.tools == [ToolExecution(tool_call_id="tool", tool_name="search", result=winner)]
    assert not store.has_session(loser)
    assert store.log_end() == 1
    with pytest.raises(ValueError, match=msg):
        save(loser)  # The immediate Phase 1 conflict uses the same error.
    assert store.save_run(_session(loser), _run("next", loser), record_usage=False) == "written"
    assert store.logged_runs(loser)[0].seq == 2


def test_removed_run_takes_precedence_over_cross_session_collision(
    tmp_path: Path,
    conversation_database: ResolvedStoreDatabase,
) -> None:
    store = _store(tmp_path, conversation_database)
    session, run = _session(), _run("same")
    assert store.save_run(session, run, record_usage=False) == "written"
    assert summary_rows.cut_at_event(store, session_id="s", scope_key=_OWNER.key, event_id="$same", match="answered")
    assert store.save_run(_session("other"), _run("same", "other"), record_usage=False) == "written"
    assert store.save_run(session, run, record_usage=False) == "removed"
    assert session.runs == []
    assert store.log_end() == 2


def test_final_parent_takes_precedence_over_cross_session_collision(
    tmp_path: Path,
    conversation_database: ResolvedStoreDatabase,
) -> None:
    store = _store(tmp_path, conversation_database)
    session = _session()
    team = TeamRunRecord(run_id="team", team_id="crew", session_id=session.session_id, status=RunStatus.completed)
    assert store.save_run(session, team, record_usage=False) == "written"
    assert store.save_run(_session("other"), _run("same", "other"), record_usage=False) == "written"
    assert store.save_run(session, _run("same", parent_run_id="team"), record_usage=False) == "final"
    assert store.log_end() == 2


@pytest.mark.parametrize("sqlstate", ["23514", "40P01", "40001", "23502"])
def test_phase_two_error_does_not_poison_next_save(
    tmp_path: Path,
    pg_database: ResolvedStoreDatabase,
    monkeypatch: pytest.MonkeyPatch,
    sqlstate: str,
) -> None:
    from psycopg import Error  # noqa: PLC0415

    db = replace(pg_database, pool=PostgresPoolSettings(max_size=1))
    store = _store(tmp_path, db)
    store.update_metadata(_session("warmup"), lambda _: {"warm": True})
    phase_two = PostgresSession.commit_pipeline
    attempts = 0

    @contextmanager
    def fail_once(connection: PostgresSession) -> Iterator[None]:
        nonlocal attempts
        attempts += 1
        with phase_two(connection):
            yield
            if attempts == 1:
                connection.execute("SELECT set_config('mindroom_test.sqlstate', ?, true)", (sqlstate,))
                connection.execute(
                    "DO $$ BEGIN RAISE EXCEPTION 'injected' USING ERRCODE = current_setting('mindroom_test.sqlstate'), "
                    "TABLE = 'ss_runs', COLUMN = 'seq'; END $$",
                )

    monkeypatch.setattr(PostgresSession, "commit_pipeline", fail_once)
    session, run = _session(), _run("test")
    if sqlstate == "23514":
        with pytest.raises(Error, match="injected") as failed:
            store.save_run(session, run, record_usage=True)
        assert failed.value.sqlstate == sqlstate
        assert attempts == 1
        assert session.runs == []
        assert store.log_end() == 0
        assert not store.has_session("s")
    assert store.save_run(session, run, record_usage=True) == "written"
    assert attempts == (1 if sqlstate == "23502" else 2)  # A missing seq falls back in the same call.
    assert store.log_end() == 1
    assert store.logged_runs("s")[0].run == session.runs[0]


def test_generation_guard_and_pooler_mode(tmp_path: Path, pg_database: ResolvedStoreDatabase) -> None:
    from psycopg import connect, sql  # noqa: PLC0415
    from psycopg.conninfo import make_conninfo  # noqa: PLC0415

    assert pg_database.postgres_schema is not None
    assert pg_database.database_url is not None
    schema = pg_database.postgres_schema + "_new"
    register_test_postgres_schema(schema)
    db = replace(
        pg_database,
        postgres_schema=schema,
        pool=PostgresPoolSettings(max_size=2, prepared_statements=False, statement_timeout_ms=0),
    )
    pinned = replace(
        db,
        expected_generation=uuid4(),
        database_url=make_conninfo(db.database_url, options="-c default_transaction_read_only=on"),
    )
    with connect(db.database_url, autocommit=True) as raw:
        with pytest.raises(ValueError, match="generation is missing or does not match"):
            _store(tmp_path, pinned, explicit=True)
        assert raw.execute("SELECT to_regnamespace(%s)", (schema,)).fetchone() == (None,)

        def bootstrap(_: int) -> str:
            with closing(_store(tmp_path, db, explicit=True)) as opened:
                return str(opened.identity_key)

        with ThreadPoolExecutor(max_workers=4) as threads:
            assert len(set(threads.map(bootstrap, range(8)))) == 1
        table = sql.Identifier(schema, "ss_schema")
        row = raw.execute(sql.SQL("SELECT version, generation FROM {}").format(table)).fetchone()
        assert row is not None
        assert row[0] == 1
        assert UUID(row[1]).version == 4
        with pytest.raises(ValueError, match="generation is missing or does not match"):
            _store(tmp_path, pinned, explicit=True)
        with closing(_store(tmp_path, replace(pinned, expected_generation=UUID(row[1])), explicit=True)) as store:
            for _ in range(8):
                assert not store.has_session("missing")
            with store.transaction(write=False) as connection:
                assert isinstance(connection, PostgresSession)
                assert connection.raw.prepare_threshold is None
                assert connection.execute("SELECT name FROM pg_prepared_statements").fetchall() == []
                assert connection.execute("SHOW transaction_isolation").fetchone() == ("repeatable read",)
                assert connection.execute("SHOW transaction_read_only").fetchone() == ("on",)
        raw.execute(sql.SQL("UPDATE {} SET version = 2").format(table))
        with pytest.raises(ValueError, match="newer MindRoom"):
            _store(tmp_path, db, explicit=True)
    assert not list(tmp_path.rglob("*.db"))


def test_written_cache_is_fenced_by_database_revision(tmp_path: Path, pg_database: ResolvedStoreDatabase) -> None:
    first = _store(tmp_path / "first-pod", pg_database)
    second = _store(tmp_path / "second-pod", pg_database)
    assert first.identity_key == second.identity_key
    original = _run(
        "paused",
        status=RunStatus.paused,
        tools=[ToolExecution(tool_call_id="t", tool_name="search", result="original")],
    )
    first.save_run(_session(), original, record_usage=False)
    changed_message = replace(original.messages[0], content="foreign payload")
    changed = replace(
        original,
        messages=[changed_message],
        tools=[ToolExecution(tool_call_id="t", tool_name="search", result="foreign")],
    )
    # Another pod does not publish its cache entries into the first pod's memory.
    with patch.dict(store_module._PG_WRITTEN, clear=True):
        second.save_run(_session(), changed, record_usage=False)
    assert first.get_run("paused").messages[0].content == "foreign payload"
    assert first.log_end() == 1
    first.save_run(_session(), original, record_usage=False)
    reread = second.get_run("paused")
    assert reread is not None
    assert reread.messages == original.messages
    assert reread.tools == original.tools
    assert first.log_end() == 1


@pytest.mark.parametrize("sqlstate", ["40P01", "40001"])
def test_retry_releases_session_and_counter_locks_without_a_gap(
    tmp_path: Path,
    pg_database: ResolvedStoreDatabase,
    sqlstate: str,
) -> None:
    store = _store(tmp_path, pg_database)
    attempts = 0

    def write(db: Connection) -> int:
        nonlocal attempts
        attempts += 1
        assert isinstance(db, PostgresSession)
        seq = store_module._next_seq(db, store.names)
        if attempts == 1:
            db.execute("SELECT set_config('mindroom_test.sqlstate', ?, true)", (sqlstate,))
            db.execute(
                "DO $$ BEGIN RAISE EXCEPTION 'retry' USING ERRCODE = current_setting('mindroom_test.sqlstate'); END $$",
            )
        return seq

    assert store.write_transaction("s", write) == 1
    assert attempts == 2
    assert store.log_end() == 1
    assert store.save_run(_session(), _run("after"), record_usage=False) == "written"
    assert store.logged_runs("s")[0].seq == 2


def test_snapshot_survives_foreign_commit(tmp_path: Path, pg_database: ResolvedStoreDatabase) -> None:
    first, second = _store(tmp_path, pg_database), _store(tmp_path / "second", pg_database)
    first.save_run(_session(), _run("one"), record_usage=False)
    with first.transaction(write=False) as reader:
        assert first.read_log(reader, "s") is not None
        second.save_run(_session(), _run("two"), record_usage=False)
        loaded = first.read_log(reader, "s")
        assert loaded is not None
        assert [run.run_id for run in loaded.runs] == ["one"]
    runs, cut = first.read_runs_and_redaction_basis("s", _OWNER.key)
    assert [r.run.run_id for r in runs] == ["one", "two"]
    assert cut.candidates() == {"$one", "$two"}


@pytest.mark.asyncio
async def test_lanes_are_fifo_per_session_without_serializing_other_sessions(
    tmp_path: Path,
    pg_database: ResolvedStoreDatabase,
) -> None:
    first, alias = _store(tmp_path, pg_database), _store(tmp_path / "alias", pg_database)
    started, release = threading.Event(), threading.Event()
    order: list[str] = []

    def blocking(_: ConversationStore) -> None:
        started.set()
        assert release.wait(10)
        order.append("first")

    async with asyncio.TaskGroup() as group:
        group.create_task(run_session_storage_operation(lambda: first, blocking, session_id="same"))
        assert await asyncio.to_thread(started.wait, 10)
        queued = group.create_task(
            run_session_storage_operation(lambda: alias, lambda _: order.append("queued"), session_id="same"),
        )
        try:
            await asyncio.wait_for(
                run_session_storage_operation(lambda: alias, lambda _: order.append("other"), session_id="other"),
                3,
            )
            assert order == ["other"]
            assert not queued.done()
        finally:
            release.set()
    assert order == ["other", "first", "queued"]


@pytest.fixture
def runtime(
    tmp_path: Path,
    conversation_database: ResolvedStoreDatabase,
) -> Iterator[tuple[Config, RuntimePaths]]:
    db = conversation_database
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "data",
        process_env={} if db.database_url is None else {_TEST_URL_SETTING: db.database_url},
    )
    config = Config(
        agents={
            "code": AgentConfig(display_name="Code", private=AgentPrivateConfig(per="user")),
            "public": AgentConfig(display_name="Public"),
        },
        models={"priced": ModelConfig(provider="openai", id="bench", pricing=ModelPricing(input=1, output=2))},
        session_storage=StoreDatabaseConfig(
            backend=db.backend,
            database_url_env=_TEST_URL_SETTING,
            postgres_schema=db.postgres_schema,
        ),
    )
    pin_database_settings(config, paths)
    try:
        yield config, paths
    finally:
        clear_pinned_database_settings(paths)


def _usage(sources: tuple[UsageStorageSource | UsageStorageDiagnostic, ...], since: float) -> list[UsageSessionRow]:
    return [
        row
        for source in sources
        if isinstance(source, UsageStorageSource)
        for row in iter_usage_storage_rows(source, since=since)
        if isinstance(row, UsageSessionRow)
    ]


@pytest.mark.parametrize("conversation_database", ["postgres"], indirect=True)
def test_usage_discovery_ignores_uninitialized_private_postgres_stores(runtime: tuple[Config, RuntimePaths]) -> None:
    config, paths = runtime
    identity = build_requester_execution_identity(agent_name="code", runtime_paths=paths, requester_id=_ALICE)
    (source,) = discover_self_usage_sources(
        agent_name="code",
        config=config,
        runtime_paths=paths,
        execution_identity=identity,
    )
    assert isinstance(source, UsageStorageDiagnostic)
    assert source.status == "absent"
    assert discover_private_usage_sources(requester_id=_ALICE, config=config, runtime_paths=paths) == ()
    assert discover_admin_usage_sources(config=config, runtime_paths=paths) == ()


@pytest.mark.parametrize("conversation_database", ["postgres"], indirect=True)
@pytest.mark.parametrize("stage", ["lookup", "catalog"])
@pytest.mark.parametrize("oserror", [False, True], ids=["pool-timeout", "os-error"])
def test_postgres_usage_discovery_reports_unavailable_sources(
    runtime: tuple[Config, RuntimePaths],
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
    *,
    oserror: bool,
) -> None:
    from psycopg_pool import PoolTimeout  # noqa: PLC0415 - optional postgres extra

    config, paths = runtime
    identity = build_requester_execution_identity(agent_name="code", runtime_paths=paths, requester_id=_ALICE)
    error_type = OSError if oserror else PoolTimeout
    unavailable = Mock(side_effect=error_type("internal connection details"))
    if stage == "lookup":
        monkeypatch.setattr(stats_storage, "get_postgres_backend", unavailable)
        self_sources = discover_self_usage_sources(
            agent_name="code",
            config=config,
            runtime_paths=paths,
            execution_identity=identity,
        )
    else:
        store = create_session_storage("code", config, paths, execution_identity=identity)
        assert store.postgres is not None
        monkeypatch.setattr(type(store.postgres), "stores", unavailable)
        self_sources = ()  # Self discovery needs the backend, not its catalog.

    private = discover_private_usage_sources(requester_id=_ALICE, config=config, runtime_paths=paths)
    admin = discover_admin_usage_sources(config=config, runtime_paths=paths)
    assert private
    assert admin
    for source in (*self_sources, *private, *admin):
        assert isinstance(source, UsageStorageDiagnostic)
        assert (source.status, source.detail) == ("partial", "source discovery unavailable")


@pytest.mark.parametrize("malformed_split", [False, True], ids=["bounded-residual", "damaged-split"])
@pytest.mark.asyncio
async def test_retained_reader_preserves_billable_attempt_evidence(
    runtime: tuple[Config, RuntimePaths],
    monkeypatch: pytest.MonkeyPatch,
    *,
    malformed_split: bool,
) -> None:
    """Both retention backends share the live split and keep usable counters beside damage."""
    config, paths = runtime
    config.models["priced"].pricing = ModelPricing(
        input=1,
        output=0,
        tiers=[ModelPricingTier(above_input_tokens=100_000, input=5, output=0)],
    )
    prices = model_prices(config)
    [(provider, model)] = prices
    now = datetime.now(UTC)
    attempt = TokenCounts(input_tokens=120_000).with_totals()
    metrics = RunMetrics(tokens=TokenCounts(input_tokens=200_000).with_totals())
    call = ProviderCall(
        provider_attempt_id="attempt",
        provider=provider,
        model_id=model,
        outcome="completed",
        started_at=now.timestamp(),
        duration_ms=10,
        tokens=attempt,
        request_tokens=(attempt, attempt) if malformed_split else (attempt,),
    )
    storage = create_session_storage("public", config, paths, None)
    storage.save_run(
        ConversationSession(session_id="s", kind="agent", owner_id="public"),
        _run(
            "run",
            agent_id="public",
            user_id=_ALICE,
            model_provider=provider,
            model=model,
            created_at=int(now.timestamp()),
            metrics=metrics,
            provider_calls=[call],
        ),
        record_usage=True,
    )
    [row] = _usage(discover_admin_usage_sources(config=config, runtime_paths=paths), now.timestamp() - 5)
    [retained] = row.runs
    assert retained.provider_calls_complete is not malformed_split
    assert retained.provider_calls == (replace(call, request_tokens=()) if malformed_split else call,)

    live, unknown, _ = price_run_usage(metrics, (call,), model_provider=provider, model_id=model, prices=prices)
    assert (live, unknown) == (pytest.approx(0.20 if malformed_split else 0.68), malformed_split)
    assert collect_monthly_spend(config, paths, now, prices).spend_usd == {_ALICE: pytest.approx(live)}
    if storage.postgres is not None:
        # Saving a different backend must not send the PostgreSQL account scan to a SQLite child.
        monkeypatch.setattr(asyncio, "create_subprocess_exec", Mock(side_effect=AssertionError("unexpected child")))
    edited = config.model_copy(update={"session_storage": StoreDatabaseConfig(backend="sqlite")})
    (day,), by_entity = await scan_provider_usage(config=edited, runtime_paths=paths, since=now.timestamp() - 5)
    assert day.model_breakdown[0].cost_usd == pytest.approx(live)
    assert by_entity["public"][0].model_breakdown[0].cost_usd == pytest.approx(live)
    report = collect_admin_usage(config=config, runtime_paths=paths, include_requests=True)
    assert tuple(request.totals for request in report.request_breakdown) == (() if malformed_split else (attempt,))
    assert report.request_coverage is not None
    assert report.request_coverage.unavailable_sources == 1


@pytest.mark.asyncio
async def test_runtime_routing_usage_and_budget_parity(runtime: tuple[Config, RuntimePaths]) -> None:
    config, paths = runtime
    await prepare_configured_conversation_storage(paths, config)
    alice = build_requester_execution_identity(agent_name="code", runtime_paths=paths, requester_id=_ALICE)
    bob = build_requester_execution_identity(agent_name="code", runtime_paths=paths, requester_id=_BOB)
    missing = {
        "scope": _OWNER,
        "session_id": "s",
        "runtime_paths": paths,
        "config": config,
        "execution_identity": alice,
    }
    assert not await scope_has_session(**missing)
    assert not (paths.storage_root / "private_instances").exists()
    since = time() - 5
    a = create_session_storage("code", config, paths, alice)
    b = create_session_storage("code", config, paths, bob)
    assert a.identity_key != b.identity_key
    if a.postgres is not None:
        assert a.postgres.stores() == []
    # Saved YAML cannot change the active target. Set a different backend but keep the private definitions.
    changed = config.model_copy(update={"session_storage": StoreDatabaseConfig()})
    assert create_session_storage("code", changed, paths, alice).identity_key == a.identity_key
    [(provider, model)] = model_prices(config)
    for store, user, count in ((a, _ALICE, 11), (b, _BOB, 22)):
        store.save_run(
            _session(),
            _run(
                "same-run",
                user_id=user,
                model_provider=provider,
                model=model,
                metrics=RunMetrics(tokens=TokenCounts(input_tokens=count, total_tokens=count)),
            ),
            record_usage=True,
        )
    assert await scope_has_session(**missing)
    assert a.get_run("same-run").user_id == _ALICE
    assert b.get_run("same-run").user_id == _BOB
    self_rows = _usage(
        discover_self_usage_sources(agent_name="code", config=config, runtime_paths=paths, execution_identity=alice),
        since,
    )
    private_rows = _usage(
        discover_private_usage_sources(requester_id=_ALICE, config=config, runtime_paths=paths),
        since,
    )
    assert self_rows == private_rows
    assert len(private_rows) == 1
    assert [(run.requester_id, run.metrics["input_tokens"]) for run in private_rows[0].runs] == [(_ALICE, 11)]
    team_scope = HistoryScope(kind="team", scope_id="team")
    team = create_scope_session_storage(scope=team_scope, config=config, runtime_paths=paths, execution_identity=alice)
    team.update_metadata(ConversationSession(session_id="s", kind="team", owner_id="team"), lambda _: {"team": True})
    assert team.has_session("s")
    assert team.get_run("same-run") is None
    await record_system_usage(
        HelperUsage(
            run_id="helper",
            model=model,
            provider=provider,
            metrics=RunMetrics(tokens=TokenCounts(input_tokens=33, total_tokens=33)),
            created_at=time(),
        ),
        runtime_paths=paths,
        kind="routing",
        requester_id=_ALICE,
    )
    public = create_session_storage("public", config, paths, None)
    public.save_run(
        ConversationSession(session_id="s", kind="agent", owner_id="public"),
        _run("same-run", agent_id="public"),
        record_usage=True,
    )
    catalog = discover_admin_usage_sources(config=config, runtime_paths=paths)
    rows = _usage(catalog, since)
    assert {(row.source.scope, row.entity_id) for row in rows} == {
        ("shared_agent", "public"),
        ("private_agent", "code"),
        ("system", SYSTEM_USAGE_OWNER.scope_id),
    }
    system = next(row for row in rows if row.source.scope == "system")
    assert [(r.kind, r.requester_id, r.metrics["input_tokens"]) for r in system.runs] == [("routing", _ALICE, 33)]
    assert _usage(catalog, time() + 5) == []
    spend = collect_monthly_spend(config, paths, datetime.now(UTC), model_prices(config))
    assert spend.spend_usd == {_ALICE: pytest.approx(44 / 1_000_000), _BOB: pytest.approx(22 / 1_000_000)}
    if a.is_postgres:
        assert not list(paths.storage_root.rglob("*.db"))


def test_catalog_names_do_not_collide_between_shared_team_and_system(
    tmp_path: Path,
    pg_database: ResolvedStoreDatabase,
) -> None:
    name = SYSTEM_USAGE_STORAGE_NAME
    labels = (HistoryScope(kind="agent", scope_id=name), HistoryScope(kind="team", scope_id=name), SYSTEM_USAGE_OWNER)
    stores = [
        ConversationStore.from_database(tmp_path / f"{name}.db", pg_database, state_store_key(name, label))
        for label in labels
    ]
    for i, (store, owner) in enumerate(zip(stores, labels, strict=True)):
        session = ConversationSession(session_id="same", kind=owner.kind, owner_id=owner.scope_id)
        store.update_metadata(session, lambda _meta, i=i: {"index": i})
    assert len({store.identity_key for store in stores}) == 3
    assert [store.read_session_metadata("same") for store in stores] == [{"index": i} for i in range(3)]


def test_repeated_open_uses_one_process_pool_reference(tmp_path: Path, pg_database: ResolvedStoreDatabase) -> None:
    from mindroom import postgres_utils  # noqa: PLC0415

    first = _store(tmp_path, pg_database)
    assert first.postgres is not None
    pool = first.postgres.pool
    key = (pg_database.database_url, pg_database.pool)
    references = postgres_utils._DEFAULT_REGISTRY._pools[key].references
    for i in range(150):
        handle = _store(tmp_path / str(i), pg_database)
        assert handle.postgres is not None
        assert handle.postgres.pool is pool
        if i % 3 == 0:
            handle.close()
    explicit = _store(tmp_path, pg_database, explicit=True)
    assert postgres_utils._DEFAULT_REGISTRY._pools[key].references == references + 1
    explicit.close()
    explicit.close()
    assert postgres_utils._DEFAULT_REGISTRY._pools[key].references == references
    assert not pool.closed
    assert pool.get_stats()["pool_size"] <= pg_database.pool.max_size
    close_all_postgres_pools()
    assert pool.closed
    try:
        reopened = _store(tmp_path, pg_database)
        assert reopened.postgres is not None
        assert reopened.postgres.pool is not pool
        assert reopened.identity_key == first.identity_key
    finally:
        close_all_postgres_pools()


@pytest.mark.asyncio
async def test_startup_rejects_uninitialized_generation_without_creating_local_databases(
    tmp_path: Path,
    pg_database: ResolvedStoreDatabase,
) -> None:
    from mindroom.orchestration.storage_preparation import (  # noqa: PLC0415
        prepare_configured_storage,
        prepare_runtime_storage,
    )

    assert pg_database.database_url is not None
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={_TEST_URL_SETTING: pg_database.database_url},
    )
    config = Config(
        agents={"code": AgentConfig(display_name="Code")},
        session_storage=StoreDatabaseConfig(
            backend="postgres",
            database_url_env=_TEST_URL_SETTING,
            postgres_schema=pg_database.postgres_schema,
        ),
    )
    try:
        # Before startup a read-only check won't initialize the catalog, either.
        assert not await scope_has_session(
            scope=_OWNER,
            session_id="new",
            config=config,
            runtime_paths=paths,
            execution_identity=None,
        )
        guarded = config.model_copy(
            update={"session_storage": config.session_storage.model_copy(update={"expected_generation": uuid4()})},
        )
        pin_database_settings(guarded, paths)
        assert await prepare_runtime_storage(paths) == ()
        with pytest.raises(ValueError, match="generation is missing or does not match"):
            await prepare_configured_storage(paths, guarded)
        assert not list(paths.storage_root.rglob("*.db"))
    finally:
        clear_pinned_database_settings(paths)


def test_debug_report_reads_postgres_runs_without_emitting_dsn(
    tmp_path: Path,
    pg_database: ResolvedStoreDatabase,
) -> None:
    from mindroom.cli.debug_report_collection import (  # noqa: PLC0415
        DebugReportSources,
        _DebugReportIds,
        build_debug_report,
    )

    store = _store(tmp_path, pg_database)
    store.save_run(_session(), _run("report"), record_usage=False)
    result = build_debug_report(
        DebugReportSources(tmp_path, tmp_path, None, tmp_path, session_storage=pg_database),
        _DebugReportIds(run_ids=frozenset({"report"})),
        generated_at="2026-12-07T00:00:00Z",
    )
    report = result["sources"]["runs"]
    assert report["status"] == "ok"
    [item] = report["items"]
    assert item["run_id"] == "report"
    assert item["messages"][0]["data"]["content"] == "answer report\0"
    assert report["paths"][0].startswith("postgres host=")
    assert "postgresql://" not in str(report)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [RunStatus.paused, RunStatus.cancelled, RunStatus.error])
async def test_completed_tool_video_views_leave_replay_when_the_checkpoint_settles(
    tmp_path: Path,
    conversation_database: ResolvedStoreDatabase,
    monkeypatch: pytest.MonkeyPatch,
    status: RunStatus,
) -> None:
    """A recovered checkpoint still has the snapshots; completion never encodes them, even on the keyed store."""
    store, session = _store(tmp_path, conversation_database), _session()
    local = video_result(b"local clip", filename="clip.mp4", metadata={"path": "clip.mp4"})
    retained = video_result(
        b"retained clip",
        filename="upload.mp4",
        metadata={"attachment_id": "att_clip"},
        attachment_id="att_clip",
    )
    local_result, retained_result = [
        tool_result_message(ToolExecution(tool_call_id=call, tool_name="view", result=value.content), value)
        for call, value in (("local", local), ("retained", retained))
    ]
    local_media = media_follow_up([local_result])
    mixed_media = media_follow_up([retained_result])
    assert local_media is not None
    assert mixed_media is not None
    [view] = retained.videos
    generated = Video(id=local.videos[0].id, content=b"generated clip", original_prompt="make a clip")
    remote = replace(view, id="remote", content=None, url="https://example.org/clip.mp4")
    path = replace(view, id="path", content=None, filepath="/media/clip.mp4")
    mixed_media.videos = [generated, view, remote, path]
    mixed_media.images = [Image(content=b"image")]
    mixed_media.audio = [Audio(content=b"audio")]
    mixed_media.files = [File(content=b"document")]
    # Genuine user input has no tool marker, even when it shares the viewed attachment's ID.
    user_video = Video(id=view.id, content=b"user clip", mime_type="video/mp4")
    prompt = Message(role="user", content="Compare the clips", videos=[user_video, view])
    run = _run("video", status=status, messages=[prompt, local_result, local_media, retained_result, mixed_media])
    assert store.save_run(session, run, record_usage=False) == "written"
    [checkpoint] = store.list_runs(session.session_id)
    assert checkpoint.messages == run.messages
    assert store.get_run(run.run_id) == checkpoint

    encode = Video.to_dict

    def encode_remaining(video: Video, *, include_content: bool = True) -> dict[str, Any]:
        assert video.content not in (local.videos[0].content, view.content), "Completed view reached the storage codec"
        return encode(video, include_content=include_content)

    monkeypatch.setattr(Video, "to_dict", encode_remaining)
    await persist_to(store, session)(replace(checkpoint, status=RunStatus.completed))

    expected = [
        replace(prompt, videos=[user_video]),
        local_result,
        replace(local_media, videos=None, content=PRUNED_MEDIA_FOLLOW_UP_TEXT),
        retained_result,
        replace(mixed_media, videos=[generated, remote, path]),
    ]
    loaded = store.load_session(session.session_id)
    assert loaded is not None
    [mirrored] = session.runs
    [listed] = store.list_runs(session.session_id)
    assert mirrored == listed == loaded.runs[0] == store.get_run(run.run_id)
    assert listed.messages == expected
    assert checkpoint.messages == run.messages

    fork = _session("fork")
    assert isinstance(checkpoint, RunRecord)
    seed = replace(checkpoint, status=RunStatus.completed, run_id="forked", session_id=fork.session_id)
    store.save_replay_seed(fork, [seed])
    [forked] = store.list_runs(fork.session_id)
    assert forked.messages == expected


@pytest.mark.asyncio
async def test_approval_redaction_keeps_unrelated_inline_video_bytes(
    tmp_path: Path,
    conversation_database: ResolvedStoreDatabase,
) -> None:
    store, session = _store(tmp_path, conversation_database), _session()
    view = video_result(b"viewed clip", filename="clip.mp4", metadata={"path": "clip.mp4"})
    result = tool_result_message(ToolExecution(tool_call_id="view", tool_name="view_file", result=view.content), view)
    follow_up = media_follow_up([result])
    assert follow_up is not None
    tag = render_msg_tag(sender=_ALICE, event_id="$prior", body="Please view a clip")
    prompt = Message(role="user", content=tag, videos=[Video(content=b"deleted input")])
    other = Message(role="assistant", content="An unrelated video.", videos=[Video(content=b"keep exactly")])
    prior = _run("prior", messages=[prompt, result, follow_up, other])
    waiting = _run("waiting", status=RunStatus.paused, messages=[replace(follow_up)])
    for run in (prior, waiting):
        assert store.save_run(session, run, record_usage=False) == "written"

    async def redacted(ids: tuple[str, ...]) -> dict[str, str | None]:
        assert "$prior" in ids
        return {"$prior": None}

    deleted = await blank_redacted_messages(lambda: store, session.session_id, redacted, waiting_run_id="waiting")
    assert deleted == ["$prior"]
    completed, checkpoint = store.list_runs(session.session_id)
    assert (completed.run_id, checkpoint.run_id) == ("prior", "waiting")
    assert completed.messages == [
        replace(
            prompt,
            content=render_msg_tag(sender=_ALICE, event_id="$prior", body=DELETED_MESSAGE_NOTE),
            videos=None,
        ),
        result,
        replace(follow_up, content=PRUNED_MEDIA_FOLLOW_UP_TEXT, videos=None),
        other,
    ]
    assert checkpoint.messages == waiting.messages


def test_summary_proof_accepts_the_completed_run_with_live_tool_video_views(
    tmp_path: Path,
    conversation_database: ResolvedStoreDatabase,
) -> None:
    store, session = _store(tmp_path, conversation_database), _session()
    view = video_result(b"viewed clip", filename="clip.mp4", metadata={"path": "clip.mp4"})
    result = tool_result_message(ToolExecution(tool_call_id="view", tool_name="view_file", result=view.content), view)
    follow_up = media_follow_up([result])
    assert follow_up is not None
    run = _run("video", messages=[result, follow_up])
    assert store.save_run(session, run, record_usage=False) == "written"
    assert session.runs[0].messages[1].videos is None
    proof = summary_rows.read_prefix_proof(store, session=session, runs=[run], previous_summary=None)
    assert proof is not None
    row = summary_rows.append_summary(
        store,
        session_id=session.session_id,
        scope_key=_OWNER.key,
        proof=proof,
        summary="Clip viewed",
    )
    assert row is not None
