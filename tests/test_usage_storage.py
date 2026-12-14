"""Usage persists independently of conversation replay and in the same write transaction."""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, get_args

import pytest

from mindroom.budgets.pricing import PricedModel
from mindroom.budgets.spend import collect_monthly_spend
from mindroom.config.main import Config
from mindroom.config.models import ModelPricing
from mindroom.history.types import HistoryScope
from mindroom.llm.message_meta import MessageMeta, ModelProvenance
from mindroom.llm.messages import Message
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.llm.usage import MessageMetrics, ModelMetrics, RunMetrics, TokenCounts
from mindroom.session_storage.agent_storage import create_agent_state_storage
from mindroom.session_storage.schema import usage_upsert_sql
from mindroom.session_storage.store import ConversationStore, persist_to, watch_session_row
from mindroom.session_storage.types import ConversationSession
from mindroom.usage.stats import collect_admin_usage
from mindroom.usage.stats_storage import UsageSessionRow, UsageStorageSource, _extract_run, iter_usage_storage_rows
from mindroom.usage.storage import (
    _LEGACY_USAGE_KINDS,
    COMPACTED_REQUESTS_METADATA_KEY,
    USAGE_KINDS,
    IndependentUsageKind,
    _message_request_snapshot,
    run_usage_snapshot,
)
from tests.history_helpers import compact_runs
from tests.identity_helpers import persist_entity_accounts
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.support.sessions import delete_runs, persist_runs, seed_session_row

if TYPE_CHECKING:
    from mindroom.llm.runs import AnyRunRecord


def _session() -> ConversationSession:
    """Return the conversation's row; each save gets its own, since a save updates the session it is given."""
    return ConversationSession(kind="agent", session_id="session", owner_id="code")


@pytest.fixture
def usage_db(tmp_path: Path) -> ConversationStore:
    """Use the production storage owner with a real session row."""
    storage = create_agent_state_storage("code", tmp_path)
    seed_session_row(storage, _session())
    return storage


def _save(storage: ConversationStore, run: RunRecord) -> None:
    persist_runs(storage, _session(), run)


def _run(
    tokens: int = 10,
    *,
    run_id: str = "run-1",
    parent_run_id: str | None = None,
    status: RunStatus = RunStatus.completed,
) -> RunRecord:
    return RunRecord(
        run_id=run_id,
        session_id="session",
        agent_id="code",
        parent_run_id=parent_run_id,
        status=status,
        user_id="@alice:example.test",
        model_provider="test-provider",
        model="test-model",
        created_at=1_700_000_000,
        content="private response content",
        messages=[Message(role="user", content="private request content")],
        metadata={"requester_id": "@alice:example.test", "extra": "private metadata content"},
        metrics=RunMetrics(
            tokens=TokenCounts(
                input_tokens=tokens - 3,
                output_tokens=3,
                total_tokens=tokens,
                cache_read_tokens=2,
                cache_write_tokens=4,
            ),
            details={
                "model": [
                    ModelMetrics(
                        tokens=TokenCounts(
                            input_tokens=tokens - 3,
                            output_tokens=3,
                            total_tokens=tokens,
                            cache_read_tokens=2,
                            cache_write_tokens=4,
                        ),
                        id="test-model",
                        provider="test-provider",
                    ),
                ],
            },
        ),
    )


def _rows(storage: ConversationStore) -> list[tuple[str | None, object]]:
    with sqlite3.connect(storage.path) as connection:
        assert connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'code_sessions_usage'",
        ).fetchone(), "Usage storage must be initialized by the run writer"
        return [
            (run_id, json.loads(payload) if payload is not None else None)
            for run_id, payload in connection.execute(
                "SELECT run_id, usage_data FROM code_sessions_usage ORDER BY id",
            )
        ]


def test_run_save_keeps_only_usage_fields(usage_db: ConversationStore) -> None:
    """Copying the full run or dropping provider counters breaks the durable usage contract."""
    run = _run()
    assert run.metrics is not None
    run.metrics.decode_duration = 0.25
    run.metrics.decode_output_tokens = 3
    _save(usage_db, run)

    rows = _rows(usage_db)
    assert len(rows) == 1
    run_id, payload = rows[0]
    assert run_id == "run-1"
    assert isinstance(payload, dict)
    assert payload["created_at"] == 1_700_000_000
    assert payload["metadata"] == {"requester_id": "@alice:example.test"}
    assert payload["metrics"]["total_tokens"] == 10
    assert payload["metrics"]["cache_read_tokens"] == 2
    assert payload["metrics"]["cache_write_tokens"] == 4
    assert "decode_duration" not in payload["metrics"]
    assert "decode_output_tokens" not in payload["metrics"]
    assert payload["metrics"]["details"]["model"][0]["provider"] == "test-provider"
    assert "private" not in json.dumps(payload)
    assert "messages" not in payload
    assert "content" not in payload


def test_new_empty_session_has_complete_empty_usage(usage_db: ConversationStore) -> None:
    """An empty current session must not look like an unmigrated source."""
    assert _rows(usage_db) == []


def test_concurrent_saves_keep_run_and_usage_snapshots_consistent(usage_db: ConversationStore) -> None:
    """Competing writes may finish in either order, but both representations must agree."""
    # A paused run saves again when it continues; a finished one never changes.
    _save(usage_db, _run(status=RunStatus.paused))
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(_save, usage_db, _run(tokens, status=RunStatus.paused)) for tokens in (20, 30)]
        for future in futures:
            future.result()
    session = usage_db.load_session("session")
    assert session is not None
    assert session.runs[0].metrics.tokens.total_tokens in (20, 30)
    assert _rows(usage_db)[0][1]["metrics"]["total_tokens"] == session.runs[0].metrics.tokens.total_tokens


def test_repeated_saves_replace_the_usage_snapshot(usage_db: ConversationStore) -> None:
    """Checkpoints and continuation updates must not add the same snapshot twice."""
    for tokens, status in ((10, RunStatus.cancelled), (10, RunStatus.paused), (30, RunStatus.completed)):
        _save(usage_db, _run(tokens, status=status))

    rows = _rows(usage_db)
    assert len(rows) == 1
    assert rows[0][1]["metrics"]["total_tokens"] == 30


def test_a_refused_save_of_a_removed_run_still_records_usage(usage_db: ConversationStore) -> None:
    """The provider calls behind a late save of a cut run were made, so their usage stays recorded."""
    with sqlite3.connect(usage_db.path) as connection:
        connection.execute("INSERT INTO code_sessions_log_removed (run_id, session_id) VALUES ('run-1', 'session')")

    _save(usage_db, _run())

    assert [(run_id, payload["metrics"]["total_tokens"]) for run_id, payload in _rows(usage_db)] == [("run-1", 10)]
    with sqlite3.connect(usage_db.path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM code_sessions_log_runs").fetchone() == (0,)


def test_run_cleanup_preserves_usage_before_regeneration(usage_db: ConversationStore) -> None:
    """Replay cleanup cannot erase incurred usage, and the replacement run adds its own work."""
    _save(usage_db, _run())
    delete_runs(usage_db, ["run-1"], session_id="session")
    _save(usage_db, _run(20, run_id="run-2"))

    assert [(run_id, payload["metrics"]["total_tokens"]) for run_id, payload in _rows(usage_db)] == [
        ("run-1", 10),
        ("run-2", 20),
    ]
    session = usage_db.load_session("session")
    assert session is not None
    assert [run.run_id for run in session.runs] == ["run-2"]


def _no_turn(_record: AnyRunRecord) -> bool:
    return False


def _session_row(storage: ConversationStore) -> tuple[object, dict[str, object]]:
    """Return the session row's requester and its stored session state."""
    with sqlite3.connect(storage.path) as connection:
        user_id, state = connection.execute(
            "SELECT user_id, session_state FROM code_sessions WHERE session_id = 'session'",
        ).fetchone()
    return user_id, json.loads(state)


@pytest.mark.asyncio
async def test_a_run_that_is_no_turn_records_its_usage_and_removes_the_row_it_held(usage_db: ConversationStore) -> None:
    """Its usage replaces what the run recorded before, while the cancelled row a mid-turn fold left for it goes."""
    _save(usage_db, _run(10, status=RunStatus.cancelled))
    session = usage_db.load_session("session")
    assert session is not None

    await persist_to(usage_db, session, replays=_no_turn)(_run(30))

    [(run_id, snapshot)] = _rows(usage_db)
    assert (run_id, snapshot["metrics"]["total_tokens"], snapshot["created_at"]) == ("run-1", 30, 1_700_000_000)
    assert usage_db.list_runs("session") == []
    assert session.runs == []


@pytest.mark.asyncio
async def test_a_run_that_is_no_turn_creates_the_session_row_with_its_requester_and_state(tmp_path: Path) -> None:
    """The first write of a conversation can be such a run: the row it creates names its requester and holds the state."""
    storage = create_agent_state_storage("code", tmp_path)
    session = _session()
    session.session_state["checked"] = True

    with watch_session_row(HistoryScope(kind="agent", scope_id="code"), "session") as watch:
        await persist_to(storage, session, replays=_no_turn)(_run(10))

    assert watch.created
    assert _session_row(storage) == ("@alice:example.test", {"checked": True})
    assert [snapshot["metrics"]["total_tokens"] for _, snapshot in _rows(storage)] == [10]
    assert session.stored_session_state == {"checked": True}
    assert storage.list_runs("session") == []


def test_usage_write_failure_rolls_back_the_run(usage_db: ConversationStore) -> None:
    """A failed usage write cannot leave the conversation update committed alone."""
    _save(usage_db, _run(status=RunStatus.paused))
    _rows(usage_db)
    with sqlite3.connect(usage_db.path) as connection:
        connection.execute(
            "CREATE TRIGGER fail_usage_update BEFORE UPDATE ON code_sessions_usage "
            "BEGIN SELECT RAISE(ABORT, 'usage write failed'); END",
        )

    with pytest.raises(sqlite3.IntegrityError, match="usage write failed"):
        _save(usage_db, _run(30))

    session = usage_db.load_session("session")
    assert session is not None
    assert session.runs[0].metrics.tokens.total_tokens == 10
    assert _rows(usage_db)[0][1]["metrics"]["total_tokens"] == 10


def test_session_erasure_removes_usage(usage_db: ConversationStore) -> None:
    """The durable usage table must respect explicit whole-session erasure."""
    _save(usage_db, _run())
    assert _rows(usage_db)

    with usage_db.transaction(write=True) as connection:
        connection.execute("DELETE FROM code_sessions WHERE session_id = 'session'")

    assert _rows(usage_db) == []


def test_nested_run_usage_retains_parent_identity(usage_db: ConversationStore) -> None:
    """Losing parent identity would let reporting count nested usage twice."""
    # A member saves before its team run, as a team turn saves them.
    _save(usage_db, _run(5, run_id="member", parent_run_id="run-1"))
    _save(usage_db, _run())
    delete_runs(usage_db, ["run-1"], session_id="session")

    rows = _rows(usage_db)
    assert [run_id for run_id, _ in rows] == ["member", "run-1"]
    assert rows[0][1]["parent_run_id"] == "run-1"


def test_reporting_keeps_usage_after_real_compaction_and_reopen(usage_db: ConversationStore) -> None:
    """Compaction may delete every replay run without changing usage attribution or dates."""
    _save(usage_db, _run())
    source = UsageStorageSource(
        path=Path(usage_db.path),
        path_label="code.db",
        scope="shared_agent",
        source_agent_id="code",
        allowed_agent_ids=frozenset({"code"}),
        requester_isolated=False,
    )
    before = list(iter_usage_storage_rows(source))
    assert isinstance(before[0], UsageSessionRow)
    assert before[0].runs[0].metrics["total_tokens"] == 10
    session = usage_db.load_session("session")
    assert session is not None
    compact_runs(usage_db, session, ["run-1"], "summary")
    assert session.runs == []
    assert list(iter_usage_storage_rows(source)) == before


def test_a_request_names_the_model_that_answered_it_and_a_retried_request_s_sum_is_no_request() -> None:
    """A request's stored model comes from its message; a message summing retried attempts describes no one request."""
    answered = ModelProvenance("reply-model", "test-provider")
    single = Message(
        role="assistant",
        metrics=MessageMetrics(tokens=TokenCounts(input_tokens=100, output_tokens=1)),
        meta=MessageMeta(model=answered),
    )
    retried = Message(
        role="assistant",
        metrics=MessageMetrics(tokens=TokenCounts(input_tokens=300, output_tokens=3)),
        meta=MessageMeta(model=answered, aggregate_usage=True),
    )

    requests = [request for message in (single, retried) if (request := _message_request_snapshot(message))]

    assert [(request["model"], request["model_provider"], request["metrics"]) for request in requests] == [
        ("reply-model", "test-provider", {"input_tokens": 100, "output_tokens": 1}),
    ]


def test_an_assistant_message_from_history_is_no_request_of_the_run() -> None:
    """A history copy of an earlier reply, which a run's input carries, describes a request of another run."""
    replayed = Message(
        role="assistant",
        metrics=MessageMetrics(tokens=TokenCounts(input_tokens=100, output_tokens=1)),
        meta=MessageMeta(model=ModelProvenance("reply-model", "test-provider")),
        from_history=True,
    )

    assert _message_request_snapshot(replayed) is None


@pytest.mark.parametrize(
    "recorded",
    [
        pytest.param("reply-model", id="not-a-mapping"),
        pytest.param({"id": "reply-model"}, id="without-a-provider"),
        pytest.param({"id": 1, "provider": "test-provider"}, id="id-not-a-string"),
    ],
)
def test_a_request_whose_recorded_model_has_another_shape_has_invalid_attribution(recorded: object) -> None:
    """A recorded model that is not the shape the loop writes marks both of the request's model fields invalid."""
    message = Message.from_dict(
        {
            "role": "assistant",
            "metrics": {"input_tokens": 100, "output_tokens": 1},
            "provider_data": {"mindroom_model": recorded},
        },
    )

    request = _message_request_snapshot(message)

    assert request is not None
    assert (request["model"], request["model_provider"]) == (False, False)


def test_carried_request_usage_is_not_counted_again_while_its_message_is_saved() -> None:
    """A failed reply can keep the messages a compaction folded; their carried usage must not count twice."""
    folded = Message(
        role="assistant",
        content="step",
        metrics=MessageMetrics(tokens=TokenCounts(input_tokens=100, output_tokens=1)),
    )
    later = Message(
        role="assistant",
        content="done",
        metrics=MessageMetrics(tokens=TokenCounts(input_tokens=50, output_tokens=1)),
    )
    request = _message_request_snapshot(folded)
    assert request is not None
    carried = [{**request, "message_id": folded.id}]
    run = RunRecord(
        run_id="run",
        status=RunStatus.error,
        messages=[folded, later],
        metadata={COMPACTED_REQUESTS_METADATA_KEY: carried},
    )

    requests = run_usage_snapshot(run)["requests"]

    assert [request["metrics"]["input_tokens"] for request in requests] == [100, 50]
    assert all("message_id" not in request for request in requests)


def test_legacy_dynamic_workflow_usage_row_is_preserved(tmp_path: Path) -> None:
    """Historical SQLite usage rows with kind='dynamic_workflow' keep counting in usage reports and monthly budgets."""
    assert "dynamic_workflow" not in get_args(IndependentUsageKind.__value__)
    assert "dynamic_workflow" in _LEGACY_USAGE_KINDS
    assert "dynamic_workflow" in USAGE_KINDS

    now = datetime(2026, 9, 20, 12, 0, tzinfo=UTC)
    created_at = int(now.timestamp())
    legacy_row = {
        "run_id": "dynamic_workflow:deadbeef",
        "parent_run_id": None,
        "team_id": None,
        "user_id": "@alice:localhost",
        "model_provider": "openai",
        "model": "gpt-6-astra",
        "created_at": created_at,
        "metrics": {"input_tokens": 20, "output_tokens": 2, "total_tokens": 22},
        "requests": [],
        "kind": "dynamic_workflow",
    }
    extracted = _extract_run(legacy_row, row_requester="@alice:localhost", include_team_members=False)
    assert extracted is not None
    assert extracted.kind == "dynamic_workflow"

    paths = test_runtime_paths(tmp_path)
    config = Config.model_validate(
        {
            "models": {"default": {"provider": "openai", "id": "gpt-6-astra"}},
            "agents": {"planner": {"display_name": "Planner"}},
        },
    )
    persist_entity_accounts(config, paths)
    storage = create_agent_state_storage("planner", paths.storage_root / "agent_state" / "agents" / "planner")
    live_run = RunRecord(
        run_id="live-run-1",
        agent_id="planner",
        session_id="session-1",
        user_id="@alice:localhost",
        model="gpt-6-astra",
        model_provider="openai",
        created_at=created_at,
        status=RunStatus.completed,
        metrics=RunMetrics(tokens=TokenCounts(input_tokens=100, output_tokens=50, total_tokens=150)),
    )
    persist_runs(storage, ConversationSession(kind="agent", session_id="session-1", owner_id="planner"), live_run)
    with storage.transaction(write=True) as conn:
        conn.execute(
            usage_upsert_sql(storage.names),
            ("session-1", "dynamic_workflow:deadbeef", json.dumps(legacy_row)),
        )

    assert collect_admin_usage(config=config, runtime_paths=paths, include_requests=True).totals.total_tokens == 172
    spend = collect_monthly_spend(
        config=config,
        runtime_paths=paths,
        now=now,
        prices={
            ("openai", "gpt-6-astra"): PricedModel(
                pricing=ModelPricing(input=1.0, output=1.0),
                input_includes_cache=True,
            ),
        },
    )
    assert spend.spend_usd["@alice:localhost"] == pytest.approx(172 / 1_000_000)
