"""Tests for the durable workflow run, node and usage store.

Level: real storage (SQLite and PostgreSQL); legacy/cache-specific tests use SQLite only.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING

import pytest
from psycopg.errors import SerializationFailure

from mindroom.turn_restrictions import (
    _MALFORMED_TURN_RESTRICTIONS,
    AUTOMATION_WRITE_CAPABILITY,
    SCRIPT_CHECK_WRITE_CAPABILITY,
    UNRESTRICTED,
    GitHubPRScope,
    TurnRestrictions,
)
from mindroom.workflow_runs import peers
from mindroom.workflow_runs import store as store_module
from mindroom.workflow_runs.graph import graph_rows
from mindroom.workflow_runs.models import (
    TERMINAL_RUN_STATES,
    Amendment,
    DispatchHandle,
    NodeProtection,
    WorkflowNode,
    WorkflowNodeState,
    WorkflowRun,
    WorkflowRunState,
    new_workflow_run_id,
    validated_workflow_run_id,
)
from mindroom.workflow_runs.postgres_backend import PostgresConnection
from mindroom.workflow_runs.replay import DIRTY_AGENT_PREFIX, DIRTY_DIGEST, node_digest, result_digest
from mindroom.workflow_runs.store import (
    InvocationCost,
    SupersededAttemptError,
    WorkflowConnection,
    WorkflowRunConflictError,
    WorkflowRunNotFoundError,
    WorkflowRunStore,
    WorkflowRunStoreError,
)
from tests.workflow_helpers import set_run

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from mindroom.config.database import ResolvedStoreDatabase

type OpenStore = Callable[[Path], WorkflowRunStore]


@pytest.fixture
def open_store() -> Iterator[OpenStore]:
    """Close each store even if its test aborts (including stores first opened on another thread)."""
    with ExitStack() as stack:

        def open_workflow_store(path: Path) -> WorkflowRunStore:
            return stack.enter_context(closing(WorkflowRunStore(path)))

        yield open_workflow_store


@pytest.fixture
def open_backend_store(workflow_database: ResolvedStoreDatabase) -> Iterator[OpenStore]:
    """Exercise the public store contract on both engines, including when it is reopened."""
    with ExitStack() as stack:

        def open_workflow_store(path: Path) -> WorkflowRunStore:
            return stack.enter_context(closing(WorkflowRunStore.from_database(workflow_database, sqlite_path=path)))

        yield open_workflow_store


_RUN_A = "wf-" + "a" * 32
_RUN_B = "wf-" + "b" * 32
_RUN_C = "wf-" + "c" * 32


def _run(run_id: str = _RUN_A, **changes: object) -> WorkflowRun:
    run = WorkflowRun(
        run_id=run_id,
        agent_name="planner",
        owner_user_id="@requester:example.org",
        room_id="!room:example.org",
        thread_root_event_id="$thread",
        execution_identity={"agent_name": "planner", "requester_id": "@requester:example.org"},
        persona=None,
        title="Placeholder run",
        source="def main(args):\n    return args\n",
        source_digest="source-digest",
        args={"topic": "placeholder"},
        max_concurrent=16,
        max_cost_usd=None,
        resource_profile=None,
        runtime_seconds_left=259200.0,
        origin_job_id=None,
    )
    return replace(run, **changes)


def _node(key: str = "@0", run_id: str = _RUN_A, **changes: object) -> WorkflowNode:
    lane, _, idx = key.rpartition("@")
    node = WorkflowNode(
        run_id=run_id,
        key=key,
        kind="tool",
        lane=lane,
        idx=int(idx),
        digest="digest",
        request={"kind": "tool", "args": {"name": "counting_tool"}},
        attempt=1,
    )
    return replace(node, **changes)


def test_connections_are_reused_per_thread_and_closed_by_the_store(open_store: OpenStore, tmp_path: Path) -> None:
    """Reads and writes reuse per-thread connections with full durability until the store closes."""
    store = open_store(tmp_path / "w.sqlite3")

    def take_connection() -> sqlite3.Connection:
        with store.read_connection() as connection:
            assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
            assert connection.execute("PRAGMA synchronous").fetchone()[0] == 2  # FULL
            assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
            assert connection.execute("PRAGMA cache_size").fetchone()[0] == -2_000  # SQLite default
            return connection

    main = take_connection()
    assert take_connection() is main
    with ThreadPoolExecutor(max_workers=1) as worker:
        other = worker.submit(take_connection).result()
        assert worker.submit(take_connection).result() is other
    assert other is not main
    store.close()
    store.close()
    for connection in (main, other):
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            connection.execute("SELECT 1")


def test_get_run_reuses_a_decoded_run_without_sharing_mutable_payloads(open_store: OpenStore, tmp_path: Path) -> None:
    """An unchanged run is selected once, and its cached JSON cannot be mutated by readers."""
    store = open_store(tmp_path / "w.sqlite3")
    store.reserve_run(_run(args={"items": ["original"]}))
    queries: list[str] = []
    with store.read_connection() as connection:
        connection.set_trace_callback(queries.append)
        try:
            args = store.get_run(_RUN_A).args
            assert isinstance(args, dict)
            args["items"].append("edited")
            assert store.get_run(_RUN_A).args == {"items": ["original"]}
        finally:
            connection.set_trace_callback(None)
    assert sum("SELECT * FROM workflow_runs" in query for query in queries) == 1


def test_get_run_copies_deeply_nested_json(open_store: OpenStore, tmp_path: Path) -> None:
    """A cacheable payload can nest more deeply than Python's recursion limit."""
    store = open_store(tmp_path / "w.sqlite3")
    store.reserve_run(_run())
    depth = sys.getrecursionlimit() // 2 + 1
    payload = '[{"child":' * depth + "1" + "}]" * depth
    # Insert text directly to exercise the read path without the Python encoder's recursion limit.
    with store.write_transaction() as connection:
        connection.execute("UPDATE workflow_runs SET args_json = ? WHERE run_id = ?", (payload, _RUN_A))

    first = store.get_run(_RUN_A).args
    second = store.get_run(_RUN_A).args
    for _ in range(depth):
        assert isinstance(first, list)
        assert isinstance(second, list)
        assert first is not second
        (first,), (second,) = first, second
        assert isinstance(first, dict)
        assert isinstance(second, dict)
        assert first is not second
        first, second = first["child"], second["child"]
    assert first == second == 1


def test_get_run_does_not_cache_large_reports(open_store: OpenStore, tmp_path: Path) -> None:
    """Sequential reads of large saved reports do not accumulate decoded results in the cache."""
    store = open_store(tmp_path / "w.sqlite3")
    report = {"items": [{"count": 1}] * 16_384}
    for run_id in (_RUN_A, _RUN_B):
        run, _ = store.reserve_run(_run(run_id))
        store.update_run(run_id, run.epoch, result=report, state=WorkflowRunState.COMPLETED)

    queries: list[str] = []
    with store.read_connection() as connection:
        connection.set_trace_callback(queries.append)
        try:
            for run_id in (_RUN_A, _RUN_B, _RUN_A, _RUN_B):
                assert store.get_run(run_id).result == report
        finally:
            connection.set_trace_callback(None)
    assert sum("SELECT * FROM workflow_runs" in query for query in queries) == 4


def test_get_run_observes_commits_and_respects_open_transactions(open_store: OpenStore, tmp_path: Path) -> None:
    """A cached row never hides a write or leaks rolled-back state."""
    store = open_store(tmp_path / "w.sqlite3")
    other = open_store(store.database_path)
    run, _ = store.reserve_run(_run())
    assert store.get_run(_RUN_A) == run
    committed = store.update_run(_RUN_A, run.epoch, title="local")
    assert store.get_run(_RUN_A) == committed
    committed = other.update_run(_RUN_A, committed.epoch, title="other connection")
    assert store.get_run(_RUN_A) == committed
    with store.write_transaction() as connection:
        connection.execute("UPDATE workflow_runs SET title = 'uncommitted'")
        assert store.get_run(_RUN_A).title == "uncommitted"
        connection.rollback()
    assert store.get_run(_RUN_A) == committed
    store.close()
    with pytest.raises(WorkflowRunStoreError, match="closed"):
        store.get_run(_RUN_A)


def test_workflow_hot_path_indexes_are_available(open_store: OpenStore, tmp_path: Path) -> None:
    """A store opens with composite indexes for its common queries."""
    store = open_store(tmp_path / "w.sqlite3")
    with store.read_connection() as connection:
        for table, expected in (
            (
                "workflow_nodes",
                {("run_id", "stale", "state"), ("run_id", "lane", "idx"), ("run_id", "kind", "session_key")},
            ),
            (
                "workflow_runs",
                {
                    ("agent_name", "owner_user_id", "parent_run_id", "state"),
                    ("created_at", "run_id", "state", "finished_at", "job_id", "parent_run_id", "owner"),
                },
            ),
        ):
            indexes = {
                tuple(
                    row[0]
                    for row in connection.execute("SELECT name FROM pragma_index_info(?) ORDER BY seqno", (name,))
                )
                for (name,) in connection.execute("SELECT name FROM pragma_index_list(?)", (table,))
            }
            assert expected <= indexes


def test_workflow_maintenance_query_plans(open_store: OpenStore, tmp_path: Path) -> None:
    """Maintenance walks the index in order and skips table payloads for narrow reads."""
    store = open_store(tmp_path / "w.sqlite3")
    queries: list[str] = []
    with store.read_connection() as connection:
        assert isinstance(connection, sqlite3.Connection)
        connection.set_trace_callback(queries.append)
        try:
            store.list_runs(include_finished=False)
            store.prune("2026-11-05T00:00:00Z")
            store.live_owned_runs(_RUN_A)
        finally:
            connection.set_trace_callback(None)

        for prefix, index in (
            ("SELECT * FROM workflow_runs", "INDEX"),
            ("SELECT run_id, job_id, finished_at, parent_run_id FROM workflow_runs", "COVERING INDEX"),
            ("SELECT run_id, owner, parent_run_id FROM workflow_runs", "COVERING INDEX"),
        ):
            query = next(query for query in queries if query.startswith(prefix))
            plan = [row["detail"] for row in connection.execute(f"EXPLAIN QUERY PLAN {query}")]
            assert any(f"USING {index} workflow_runs_maintenance_idx" in step for step in plan), plan
            assert not any("TEMP B-TREE" in step for step in plan), plan


def test_first_attempt_node_stamp_does_not_load_run_payload_or_scan_for_earlier_nodes(
    open_store: OpenStore,
    tmp_path: Path,
) -> None:
    """A first-attempt write checks its fence without materializing the run or dirtying other nodes."""
    store, node = _store_with_node(open_store, tmp_path)
    queries: list[str] = []
    with store.read_connection() as connection:
        connection.set_trace_callback(queries.append)
        try:
            assert store.update_node(node.run_id, node.key, node.generation, 0, dirty_after=True, label="stamped")
        finally:
            connection.set_trace_callback(None)
    assert any("SELECT epoch, state" in query for query in queries)
    assert not any("SELECT * FROM workflow_runs" in query or "SET digest" in query for query in queries)
    assert _saved(store).label == "stamped"


def _store_with_node(
    open_store: OpenStore,
    tmp_path: Path,
    generation: int = 1,
    **changes: object,
) -> tuple[WorkflowRunStore, WorkflowNode]:
    store = open_store(tmp_path / "w.sqlite3")
    store.reserve_run(_run())
    return store, store.put_node(_node(generation=generation, state=WorkflowNodeState.RUNNING, **changes), 0)


def _saved(store: WorkflowRunStore, key: str = "@0", run_id: str = _RUN_A) -> WorkflowNode:
    node = store.get_node(run_id, key)
    assert node is not None
    return node


@contextmanager
def _node_selects(store: WorkflowRunStore) -> Iterator[list[str]]:
    queries: list[str] = []

    def record(query: str) -> None:
        if query.startswith("SELECT") and "FROM workflow_nodes" in query:
            queries.append(query)

    with store.read_connection() as connection:
        connection.set_trace_callback(record)
        try:
            yield queries
        finally:
            connection.set_trace_callback(None)


def test_node_by_id_reuses_decoded_rows_without_sharing_payloads(open_store: OpenStore, tmp_path: Path) -> None:
    """Both the first read and cache hits must give callers independent mutable payloads."""
    store, node = _store_with_node(open_store, tmp_path, result=[{"value": 1}], error={"items": []}, links={"id": "x"})
    with _node_selects(store) as queries:
        for _ in range(2):
            found = store.node_by_id(_RUN_A, "n1")
            assert found == node
            assert found is not None
            assert isinstance(found.result, list)
            assert found.error is not None
            found.request.clear()
            found.result[0]["value"] = 2
            found.error.clear()
            found.links.clear()
        assert store.node_by_id(_RUN_A, "n1") == node
    assert len(queries) == 1


def test_nodes_caches_each_projection_and_staleness_filter(open_store: OpenStore, tmp_path: Path) -> None:
    """Every variant is selected once and returns a fresh list with independent JSON."""
    store, node = _store_with_node(open_store, tmp_path, result=[1], links={"id": "x"})
    stale = store.put_node(_node("@1", stale=True), 0)
    with _node_selects(store) as queries:
        for _ in range(2):
            for light in (False, True):
                for include_stale in (False, True):
                    actual = store.nodes(_RUN_A, include_stale=include_stale, light=light)
                    assert [item.seq for item in actual] == ([node.seq, stale.seq] if include_stale else [node.seq])
                    assert actual[0].result == (None if light else node.result)
                    assert actual[0].request == ({"op": None} if light else node.request)
                    assert actual[0].links == node.links
                    actual[0].request.clear()
                    actual[0].links.clear()
                    actual.clear()
    assert len(queries) == len(set(queries)) == 4


@pytest.mark.parametrize("single", [True, False], ids=["row", "aggregate-list"])
def test_node_reads_skip_oversized_cache_entries(open_store: OpenStore, tmp_path: Path, single: bool) -> None:
    """The list cap applies even if each node on its own is small enough to cache."""
    store = open_store(tmp_path / "w.sqlite3")
    store.reserve_run(_run())
    request = {"text": "x" * ((65 if single else 54) * 1024)}
    nodes = [store.put_node(_node(f"@{i}", request=request), 0) for i in range(1 if single else 5)]
    with _node_selects(store) as queries:
        for _ in range(2):
            if single:
                assert store.node_by_id(_RUN_A, "n1") == nodes[0]
            else:
                assert store.nodes(_RUN_A) == nodes
    assert len(queries) == 2


def test_node_by_id_observes_put_stamp_and_settlement(open_store: OpenStore, tmp_path: Path) -> None:
    """A missing row is not cached and each local write replaces the previous view of a node."""
    store = open_store(tmp_path / "w.sqlite3")
    store.reserve_run(_run())
    read = partial(store.node_by_id, _RUN_A, "n1")
    with _node_selects(store) as queries:
        for _ in range(2):
            assert read() is None
    assert len(queries) == 2
    node = store.put_node(_node(), 0)
    assert read() == node
    assert store.update_node(_RUN_A, node.key, node.generation, 0, label="stamped")
    assert read() == replace(node, label="stamped")
    assert store.settle_node(_RUN_A, node.key, node.generation, 0, state=WorkflowNodeState.COMPLETED, result=1)
    assert read() == _saved(store)
    replacement = store.put_node(replace(node, generation=2), 0)
    assert read() == replacement


def test_node_reads_observe_external_commits_and_local_staleness(open_store: OpenStore, tmp_path: Path) -> None:
    """A reader notices another connection's commits and local writes across all projections."""
    store, node = _store_with_node(open_store, tmp_path)
    other = open_store(store.database_path)
    assert store.node_by_id(_RUN_A, "n1") == node
    assert store.nodes(_RUN_A) == [node]
    assert other.update_node(_RUN_A, node.key, node.generation, 0, label="external")
    additional = other.put_node(_node("@1", attempt=0), 0)
    committed = replace(node, label="external")
    assert store.node_by_id(_RUN_A, "n1") == committed
    assert store.nodes(_RUN_A) == [committed, additional]
    store.mark_stale(_RUN_A, 0)  # The run is still at attempt zero.
    assert store.nodes(_RUN_A) == [additional]
    assert store.nodes(_RUN_A, include_stale=True) == [replace(committed, stale=True), additional]


def test_node_reads_bypass_cache_in_open_transactions(open_store: OpenStore, tmp_path: Path) -> None:
    """See uncommitted state only while it exists, even without the store's explicit cache clearing."""
    store, node = _store_with_node(open_store, tmp_path)

    def read() -> tuple[WorkflowNode | None, list[WorkflowNode]]:
        return store.node_by_id(_RUN_A, "n1"), store.nodes(_RUN_A)

    assert read() == (node, [node])
    with store.read_connection() as connection:
        connection.execute("UPDATE workflow_nodes SET label = 'committed'")
        committed = replace(node, label="committed")
        assert read() == (committed, [committed])
        connection.execute("BEGIN")
        try:
            connection.execute("UPDATE workflow_nodes SET label = 'uncommitted'")
            uncommitted = replace(node, label="uncommitted")
            with _node_selects(store) as queries:
                for _ in range(2):
                    assert read() == (uncommitted, [uncommitted])
            assert len(queries) == 4
        finally:
            connection.rollback()
    assert read() == (committed, [committed])
    store.close()
    with pytest.raises(WorkflowRunStoreError, match="closed"):
        store.node_by_id(_RUN_A, "n1")
    with pytest.raises(WorkflowRunStoreError, match="closed"):
        store.nodes(_RUN_A)


def test_put_node_assigns_stable_sequence(open_backend_store: OpenStore, tmp_path: Path) -> None:
    """A new key gets the next sequence number, and writing the key again keeps it."""
    store = open_backend_store(tmp_path / "w.sqlite3")
    run, _ = store.reserve_run(_run(origin_job_id="job-1"))
    first, second = store.put_node(_node(key="@0"), 0), store.put_node(_node(key="@1"), 0)
    again = store.put_node(
        replace(first, generation=2, state=WorkflowNodeState.COMPLETED, result={"big": "x" * 200_000}),
        0,
    )
    assert (first.seq, second.seq, again.seq) == (1, 2, 1)
    assert _saved(store).request == first.request
    assert _saved(store).result == {"big": "x" * 200_000}
    assert store.node_by_id(run.run_id, "n2") == second
    assert store.node_by_id(run.run_id, "n3") is None
    assert store.node_by_id(run.run_id, "n02") is None
    assert store.node_by_id(run.run_id, "n0") is None
    assert store.node_by_id(run.run_id, "n" + "9" * 20) is None
    assert store.get_node(run.run_id, "@9") is None


def test_node_round_trips_every_field(open_backend_store: OpenStore, tmp_path: Path) -> None:
    """A node read back equals the node that was written."""
    store = open_backend_store(tmp_path / "w.sqlite3")
    store.reserve_run(_run())
    node = store.put_node(
        _node(
            key="/0:ab12@3",
            kind="foreach",
            generation=2,
            state=WorkflowNodeState.WAITING,
            waiting_on="approval",
            handle=DispatchHandle("job", "job-7", dispatched=True),
            label="Check item",
            name="checker",
            phase="review",
            members=("/0:ab12", "/0:cd34"),
            session_key="@1",
            cached=False,
            started_at="2026-11-19T10:00:00Z",
            error={"kind": "tool_failed", "message": "placeholder"},
            links={"job_id": "job-7", "event_id": "$card"},
        ),
        0,
    )
    assert _saved(store, "/0:ab12@3") == node
    assert node.members == ("/0:ab12", "/0:cd34")
    assert node.handle == DispatchHandle("job", "job-7", dispatched=True)


def test_reserve_is_idempotent_per_origin_job(open_backend_store: OpenStore, tmp_path: Path) -> None:
    """A second reserve for the same originating job returns the first run."""
    store = open_backend_store(tmp_path / "w.sqlite3")
    first, created = store.reserve_run(_run(_RUN_A, origin_job_id="job-1"))
    second, created_again = store.reserve_run(_run(_RUN_B, origin_job_id="job-1"))
    assert (created, created_again, second.run_id) == (True, False, first.run_id)
    assert store.get_run(_RUN_A) == first
    with pytest.raises(WorkflowRunNotFoundError):
        store.get_run(_RUN_B)


def test_prune_keeps_a_run_inside_a_run_for_as_long_as_the_run_around_it(
    open_backend_store: OpenStore,
    tmp_path: Path,
) -> None:
    """What a run inside a run spent is part of the outer run's totals, and its report is its call's: it goes with it."""
    store = open_backend_store(tmp_path / "w.sqlite3")
    old = {"state": WorkflowRunState.COMPLETED, "finished_at": "2000-01-01T00:00:00Z"}
    store.reserve_run(_run(_RUN_A))
    store.reserve_run(_run(_RUN_B, origin_job_id="nested:1", parent_run_id=_RUN_A, parent_node_key="@0"))
    store.add_usage(_RUN_B, "@0", 1, 1, 1, {"cost_usd": 0.3})
    store.update_run(_RUN_B, 0, **old)

    # The outer run is live, and then ended a moment ago: the run inside it stays, however long ago it ended.
    assert store.prune("2001-01-01T00:00:00Z") == 0
    store.update_run(_RUN_A, 0, state=WorkflowRunState.COMPLETED, finished_at="2001-06-01T00:00:00Z")
    assert store.prune("2001-01-01T00:00:00Z") == 0
    assert store.usage_summary(_RUN_B).totals["cost_usd"] == pytest.approx(0.3)

    assert store.prune("2002-01-01T00:00:00Z") == 2
    # A run whose outer run is gone has nobody to count it: it goes by its own age.
    store.reserve_run(_run(_RUN_C, origin_job_id="nested:2", parent_run_id=_RUN_A, parent_node_key="@1"))
    store.update_run(_RUN_C, 0, **old)
    assert store.prune("2002-01-01T00:00:00Z") == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"owner_user_id": "@other:example.org"},
        {"agent_name": "other"},
        {"room_id": "!other:example.org"},
        {"thread_root_event_id": "$other"},
        {"source_digest": "other-digest"},
        {"args": {"topic": "other"}},
    ],
)
def test_reserve_hit_with_another_owner_or_other_args_is_refused(
    open_backend_store: OpenStore,
    tmp_path: Path,
    changes: dict[str, object],
) -> None:
    """A reserve that hits a run of another owner, source or args never returns that run."""
    store = open_backend_store(tmp_path / "w.sqlite3")
    first, _ = store.reserve_run(_run(_RUN_A, origin_job_id="job-1"))
    with pytest.raises(WorkflowRunConflictError):
        store.reserve_run(_run(_RUN_B, origin_job_id="job-1", **changes))
    assert store.list_runs() == [first]


@pytest.mark.parametrize("scratch", [False, True], ids=["ordinary", "scratch"])
def test_redelivered_start_hits_its_run_after_an_edited_resume(
    open_backend_store: OpenStore,
    tmp_path: Path,
    scratch: bool,
) -> None:
    """The reservation is compared as it was made, so a resume with an edited script does not change it."""
    store = open_backend_store(tmp_path / "w.sqlite3")
    intent = _run(_RUN_A, origin_job_id="job-1", scratch_workers=scratch)
    store.reserve_run(intent)
    with store.read_connection() as connection:
        row = connection.execute("SELECT reservation_digest FROM workflow_runs WHERE run_id = ?", (_RUN_A,)).fetchone()
    assert row is not None
    ordinary = result_digest(
        [
            intent.agent_name,
            intent.owner_user_id,
            intent.room_id,
            intent.thread_root_event_id,
            intent.source_digest,
            intent.args,
        ],
    )
    assert row["reservation_digest"] == (f"scratch:{ordinary}" if scratch else ordinary)
    resumed = set_run(
        store,
        _RUN_A,
        source="def main(args):\n    return 1\n",
        source_digest="edited-digest",
        previous_source_digest="source-digest",
        attempt=2,
    )
    assert resumed.scratch_workers is scratch
    assert store.reserve_run(replace(intent, run_id=_RUN_B)) == (resumed, False)
    with pytest.raises(WorkflowRunConflictError):
        store.reserve_run(replace(intent, run_id=_RUN_B, source_digest="edited-digest"))
    with pytest.raises(WorkflowRunConflictError):
        store.reserve_run(replace(intent, run_id=_RUN_B, scratch_workers=not scratch))
    with pytest.raises(WorkflowRunStoreError, match="scratch_workers"):
        set_run(store, _RUN_A, scratch_workers=not scratch)
    with pytest.raises(WorkflowRunStoreError, match="origin_job_id"):
        set_run(store, _RUN_A, origin_job_id="job-2")
    assert store.get_run(_RUN_A) == resumed


@pytest.mark.parametrize(
    ("field", "column_value"),
    [
        ("agent_name", "other"),
        ("owner_user_id", "@other:example.org"),
        ("room_id", "!other:example.org"),
        ("thread_root_event_id", "$other"),
    ],
)
def test_a_run_keeps_its_owner_and_a_hit_checks_the_stored_one(
    open_store: OpenStore,
    tmp_path: Path,
    field: str,
    column_value: str,
) -> None:
    """The owner cannot be updated, and a row whose owner differs anyway is never returned to the first owner."""
    store = open_store(tmp_path / "w.sqlite3")
    first, _ = store.reserve_run(_run(_RUN_A, origin_job_id="job-1"))
    with pytest.raises(WorkflowRunStoreError, match=field):
        set_run(store, _RUN_A, **{field: column_value})
    assert store.reserve_run(_run(_RUN_B, origin_job_id="job-1")) == (first, False)

    with closing(sqlite3.connect(store.database_path)) as connection, connection:
        connection.execute(f"UPDATE workflow_runs SET {field} = ?", (column_value,))  # noqa: S608
    with pytest.raises(WorkflowRunConflictError):
        store.reserve_run(_run(_RUN_B, origin_job_id="job-1"))


def test_reservation_compares_canonical_json_arguments(open_backend_store: OpenStore, tmp_path: Path) -> None:
    """Key order does not matter, and a boolean is not the number it equals in Python."""
    store = open_backend_store(tmp_path / "w.sqlite3")
    first, _ = store.reserve_run(_run(_RUN_A, origin_job_id="job-1", args={"flag": True, "items": [1, 2], "n": 1}))
    reordered = _run(_RUN_B, origin_job_id="job-1", args={"n": 1, "items": [1, 2], "flag": True})
    assert store.reserve_run(reordered) == (first, False)
    for other in ({"flag": 1, "items": [1, 2], "n": 1}, {"flag": True, "items": [1, 2], "n": True}):
        with pytest.raises(WorkflowRunConflictError):
            store.reserve_run(_run(_RUN_B, origin_job_id="job-1", args=other))
    assert store.list_runs() == [first]


def test_status_is_fenced_and_does_not_change_the_reservation(open_backend_store: OpenStore, tmp_path: Path) -> None:
    """Progress is written only by the current live attempt and is not part of start identity."""
    store = open_backend_store(tmp_path / "w.sqlite3")
    intent = _run(origin_job_id="job-1", description="Scan samples")
    store.reserve_run(intent)
    running = set_run(store, intent.run_id, state=WorkflowRunState.RUNNING)
    store.set_status(running.run_id, running.epoch, "Scanning")
    with pytest.raises(SupersededAttemptError):
        store.set_status(running.run_id, intent.epoch, "Stale")

    retried, created = store.reserve_run(replace(intent, description="Another description"))
    assert not created
    assert (retried.description, retried.status_text) == ("Scan samples", "Scanning")
    ended = set_run(store, intent.run_id, state=WorkflowRunState.COMPLETED)
    with pytest.raises(SupersededAttemptError):
        store.set_status(ended.run_id, ended.epoch, None)
    assert store.get_run(ended.run_id).status_text == "Scanning"


def test_reserve_refuses_a_run_id_that_exists_or_is_malformed(open_backend_store: OpenStore, tmp_path: Path) -> None:
    """Run IDs are generated, validated and never reused."""
    store = open_backend_store(tmp_path / "w.sqlite3")
    store.reserve_run(_run(_RUN_A, origin_job_id="job-1"))
    with pytest.raises(WorkflowRunConflictError):
        store.reserve_run(_run(_RUN_A, origin_job_id="job-2"))
    with pytest.raises(ValueError, match="wf- followed by 32"):
        store.reserve_run(_run("wf-short"))
    assert validated_workflow_run_id(new_workflow_run_id()) != new_workflow_run_id()


def test_concurrent_writers_reserve_one_run_and_number_nodes_without_gaps(
    open_backend_store: OpenStore,
    tmp_path: Path,
) -> None:
    """Racing starts of one job make one run, and racing nodes each get their own sequence number."""
    store = open_backend_store(tmp_path / "w.sqlite3")
    run_ids = [f"wf-{number:032x}" for number in range(8)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        reserved = list(pool.map(lambda run_id: store.reserve_run(_run(run_id, origin_job_id="job-1")), run_ids))
        winner = reserved[0][0].run_id
        nodes = list(pool.map(lambda number: store.put_node(_node(key=f"@{number}", run_id=winner), 0), range(16)))
    assert [created for _run_record, created in reserved].count(True) == 1
    assert {run.run_id for run, _created in reserved} == {winner}
    assert [run.run_id for run in store.list_runs()] == [winner]
    assert sorted(node.seq for node in nodes) == list(range(1, 17))


def test_reserve_counts_the_owners_live_top_level_runs_in_the_write_that_stores_the_intent(
    open_backend_store: OpenStore,
    tmp_path: Path,
) -> None:
    """Racing starts at the limit store exactly the limit; ended and nested runs and other owners take no slot."""
    store = open_backend_store(tmp_path / "w.sqlite3")
    store.reserve_run(_run(_RUN_A, origin_job_id="job-a"))
    store.reserve_run(_run(_RUN_B, parent_run_id=_RUN_A, parent_node_key="@0"))
    store.reserve_run(_run(_RUN_C, owner_user_id="@other:example.org"))
    set_run(store, store.reserve_run(_run("wf-" + "d" * 32))[0].run_id, state=WorkflowRunState.COMPLETED)

    def reserve(number: int) -> str:
        try:
            return str(store.reserve_run(_run(f"wf-{number:032x}"), max_active=3)[1])
        except WorkflowRunStoreError as refusal:
            return str(refusal)

    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = list(pool.map(reserve, range(8)))

    limit = "You have 3 workflow runs in progress, the limit. Wait for one to end or cancel one."
    assert sorted(answers) == ["True"] * 2 + [limit] * 6
    assert (
        len(store.list_runs(owner_user_id="@requester:example.org", top_level_only=True, include_finished=False)) == 3
    )
    # The call that reserved a run finds it again at the limit, and a refused start left no row.
    assert store.reserve_run(_run("wf-" + "e" * 32, origin_job_id="job-a"), max_active=3) == (
        store.get_run(_RUN_A),
        False,
    )
    assert len(store.list_runs()) == 6


def test_delete_intent_removes_only_a_run_that_never_started(open_backend_store: OpenStore, tmp_path: Path) -> None:
    """An intent is a starting run with attempt 0, deleted as its owner's at its epoch; anything else stays."""
    store = open_backend_store(tmp_path / "w.sqlite3")
    store.reserve_run(_run(_RUN_A, owner="job-a"))
    store.reserve_run(_run(_RUN_B, owner="job-b"))
    set_run(store, _RUN_B, attempt=1)
    assert not store.delete_intent(_RUN_A, "job-b", 0)
    assert not store.delete_intent(_RUN_A, None, 0)
    assert not store.delete_intent(_RUN_A, "job-a", 1)
    assert store.delete_intent(_RUN_A, "job-a", 0)
    assert not store.delete_intent(_RUN_A, "job-a", 0)
    assert not store.delete_intent(_RUN_B, "job-b", 0)
    assert [run.run_id for run in store.list_runs()] == [_RUN_B]


def test_update_run_changes_named_fields_only(open_backend_store: OpenStore, tmp_path: Path) -> None:
    """An update writes the given fields and returns the stored run."""
    store = open_backend_store(tmp_path / "w.sqlite3")
    run, _ = store.reserve_run(_run())
    updated = set_run(
        store,
        run.run_id,
        state=WorkflowRunState.COMPLETED,
        attempt=1,
        script_run_id="script-" + "1" * 32,
        result={"answer": [1, 2]},
        finished_at="2026-11-19T12:00:00Z",
    )
    assert updated == replace(
        run,
        state=WorkflowRunState.COMPLETED,
        epoch=1,
        attempt=1,
        script_run_id="script-" + "1" * 32,
        result={"answer": [1, 2]},
        finished_at="2026-11-19T12:00:00Z",
    )
    assert store.get_run(run.run_id) == updated
    with pytest.raises(WorkflowRunNotFoundError):
        set_run(store, _RUN_B, attempt=1)
    with pytest.raises(WorkflowRunStoreError, match="no_such_field"):
        set_run(store, run.run_id, no_such_field=1)


def test_list_runs_filters_by_owner_place_and_state(open_backend_store: OpenStore, tmp_path: Path) -> None:
    """Each filter narrows the list, newest first."""
    store = open_backend_store(tmp_path / "w.sqlite3")
    store.reserve_run(_run(_RUN_A, created_at="2026-11-19T10:00:00Z"))
    store.reserve_run(_run(_RUN_B, created_at="2026-11-19T11:00:00Z", agent_name="other", room_id="!b:example.org"))
    store.reserve_run(
        _run(
            _RUN_C,
            created_at="2026-11-19T12:00:00Z",
            parent_run_id=_RUN_A,
            parent_node_key="@0",
            owner_user_id="@other:example.org",
            thread_root_event_id=None,
        ),
    )
    set_run(store, _RUN_B, state=WorkflowRunState.FAILED)

    def ids(**filters: object) -> list[str]:
        return [run.run_id for run in store.list_runs(**filters)]

    assert ids() == [_RUN_C, _RUN_B, _RUN_A]
    assert ids(agent_name="planner") == [_RUN_C, _RUN_A]
    assert ids(owner_user_id="@requester:example.org") == [_RUN_B, _RUN_A]
    assert ids(room_id="!room:example.org", thread_root_event_id="$thread") == [_RUN_A]
    assert ids(top_level_only=True) == [_RUN_B, _RUN_A]
    assert ids(include_finished=False) == [_RUN_C, _RUN_A]
    assert [run.run_id for run in store.child_runs(_RUN_A)] == [_RUN_C]
    assert store.child_runs(_RUN_B) == []


def test_settle_refuses_an_old_generation(open_backend_store: OpenStore, tmp_path: Path) -> None:
    """A late result of a replaced generation changes nothing."""
    store, node = _store_with_node(open_backend_store, tmp_path, generation=2, links={"job_id": "new-job"})
    assert not store.settle_node(
        node.run_id,
        node.key,
        1,
        0,
        state=WorkflowNodeState.COMPLETED,
        result="late",
        links={"job_id": "old-job"},
    )
    assert _saved(store).state is WorkflowNodeState.RUNNING
    assert _saved(store) == node


def test_settle_records_the_end_of_the_current_generation(open_backend_store: OpenStore, tmp_path: Path) -> None:
    """The current generation's result or error is stored with its end time."""
    store, node = _store_with_node(open_backend_store, tmp_path, links={"job_id": "job-1", "worker_wait_ms": "0"})
    assert store.settle_node(
        node.run_id,
        node.key,
        1,
        0,
        state=WorkflowNodeState.COMPLETED,
        result={"lines": 1},
        links={"worker_wait_ms": "1500", "sandbox": "true"},
    )
    settled = _saved(store)
    assert settled.links == {"job_id": "job-1", "worker_wait_ms": "1500", "sandbox": "true"}
    assert (settled.state, settled.result, settled.error) == (WorkflowNodeState.COMPLETED, {"lines": 1}, None)
    assert settled.ended_at is not None
    assert replace(settled, state=node.state, result=None, ended_at=None, links=node.links) == node

    failed = store.put_node(
        _node(key="@1", state=WorkflowNodeState.WAITING, waiting_on="user", links={"event_id": "$question"}),
        0,
    )
    error = {"kind": "indeterminate", "message": "placeholder"}
    assert store.settle_node(
        failed.run_id,
        failed.key,
        1,
        0,
        state=WorkflowNodeState.INDETERMINATE,
        error=error,
        links={},
    )
    assert (_saved(store, "@1").error, _saved(store, "@1").waiting_on) == (error, None)
    assert _saved(store, "@1").links == failed.links
    assert not store.settle_node(node.run_id, "@9", 1, 0, state=WorkflowNodeState.COMPLETED)


def test_settlement_observer_follows_commits_and_allows_an_owner_handoff(open_store: OpenStore, tmp_path: Path) -> None:
    """Only committed settlements notify, and an old observer cannot remove its replacement."""
    store, node = _store_with_node(open_store, tmp_path)
    reader = open_store(tmp_path / "w.sqlite3")
    received: list[tuple[str, WorkflowNodeState, int]] = []

    def observe(label: str) -> None:
        received.append((label, _saved(reader, node.key, node.run_id).state, reader.settlement_revision(node.run_id)))

    with ExitStack() as old, ExitStack() as current:
        old.enter_context(store.observe_node_settlements(node.run_id, lambda: observe("old")))
        assert store.update_node(node.run_id, node.key, node.generation, 0, state=WorkflowNodeState.WAITING)
        assert not received
        assert store.settle_node(node.run_id, node.key, node.generation, 0, state=WorkflowNodeState.COMPLETED)
        current.enter_context(store.observe_node_settlements(node.run_id, lambda: observe("current")))
        old.close()
        assert not store.settle_node(node.run_id, node.key, node.generation, 0, state=WorkflowNodeState.COMPLETED)
        retry = store.put_node(replace(node, generation=node.generation + 1), 0)
        assert store.settle_node(retry.run_id, retry.key, retry.generation, 0, state=WorkflowNodeState.FAILED)
        assert received == [("old", WorkflowNodeState.COMPLETED, 1), ("current", WorkflowNodeState.FAILED, 2)]
    store.put_node(_node("@1", node.run_id, state=WorkflowNodeState.COMPLETED), 0)
    store.put_node(_node("@2", node.run_id, kind="group", members=("/2:0",), state=WorkflowNodeState.COMPLETED), 0)
    assert reader.settlement_revision(node.run_id) == 3


def _two_stores(open_store: OpenStore, tmp_path: Path) -> tuple[WorkflowRunStore, WorkflowRunStore]:
    """Two writers on one database, as an engine and a late callback are."""
    path = tmp_path / "w.sqlite3"
    first = open_store(path)
    first.reserve_run(_run())
    return first, open_store(path)


def test_old_snapshot_cannot_replace_or_settle_a_newer_generation(open_store: OpenStore, tmp_path: Path) -> None:
    """A writer that read generation 1 changes nothing once generation 2 is claimed."""
    engine, late = _two_stores(open_store, tmp_path)
    claimed = engine.put_node(_node(state=WorkflowNodeState.RUNNING), 0)
    snapshot = _saved(late)
    newer = engine.put_node(replace(claimed, generation=2, digest="edited"), 0)

    with pytest.raises(WorkflowRunConflictError, match="generation 2"):
        late.put_node(replace(snapshot, attempt=2), 0)
    assert not late.update_node(snapshot.run_id, snapshot.key, 1, 0, attempt=2)
    assert not late.settle_node(snapshot.run_id, snapshot.key, 1, 0, state=WorkflowNodeState.COMPLETED, result="late")
    assert _saved(engine) == newer


def test_a_key_and_each_generation_are_claimed_once(open_store: OpenStore, tmp_path: Path) -> None:
    """Of two writers that claim the same new key or the same next generation, the second is refused."""
    engine, other = _two_stores(open_store, tmp_path)
    first = engine.put_node(_node(), 0)
    with pytest.raises(WorkflowRunConflictError):
        other.put_node(_node(digest="other"), 0)
    second = engine.put_node(replace(first, generation=2), 0)
    for generation in (1, 2, 4):
        with pytest.raises(WorkflowRunConflictError):
            other.put_node(replace(first, generation=generation, digest="other"), 0)
    assert _saved(engine) == second
    assert (second.seq, second.digest) == (first.seq, "digest")


def test_late_receipt_never_replaces_a_definitive_outcome(open_store: OpenStore, tmp_path: Path) -> None:
    """Once a generation has a proven outcome, a second settlement of it is a no-op."""
    engine, late = _two_stores(open_store, tmp_path)
    node = engine.put_node(_node(state=WorkflowNodeState.RUNNING), 0)
    assert engine.settle_node(node.run_id, node.key, 1, 0, state=WorkflowNodeState.COMPLETED, result="done")
    settled = _saved(engine)
    error = {"kind": "indeterminate", "message": "placeholder"}
    assert not late.settle_node(node.run_id, node.key, 1, 0, state=WorkflowNodeState.INDETERMINATE, error=error)
    assert not late.settle_node(node.run_id, node.key, 1, 0, state=WorkflowNodeState.COMPLETED, result="other")
    assert not late.settle_node(node.run_id, node.key, 1, 0, state=WorkflowNodeState.FAILED, error=error)
    assert _saved(late) == settled


def test_late_receipt_resolves_an_indeterminate_node(open_backend_store: OpenStore, tmp_path: Path) -> None:
    """A call whose end was unknown takes the proven outcome when its receipt does arrive."""
    engine, late = _two_stores(open_backend_store, tmp_path)
    node = engine.put_node(_node(state=WorkflowNodeState.RUNNING), 0)
    error = {"kind": "indeterminate", "message": "placeholder"}
    assert engine.settle_node(node.run_id, node.key, 1, 0, state=WorkflowNodeState.INDETERMINATE, error=error)
    assert not engine.settle_node(node.run_id, node.key, 1, 0, state=WorkflowNodeState.INDETERMINATE, error={})
    assert _saved(engine).error == error
    assert late.settle_node(node.run_id, node.key, 1, 0, state=WorkflowNodeState.COMPLETED, result="done")
    resolved = _saved(engine)
    assert (resolved.state, resolved.result, resolved.error) == (WorkflowNodeState.COMPLETED, "done", None)
    with pytest.raises(WorkflowRunStoreError, match="waiting"):
        engine.settle_node(node.run_id, node.key, 1, 0, state=WorkflowNodeState.WAITING)


def test_stamps_change_named_fields_and_never_an_outcome(open_backend_store: OpenStore, tmp_path: Path) -> None:
    """A stamp updates the current generation's fields, and cannot reopen or rewrite a node that ended."""
    store, node = _store_with_node(open_backend_store, tmp_path)
    handle = DispatchHandle("job", "job-7", dispatched=True)
    stamp = {"state": WorkflowNodeState.WAITING, "waiting_on": "user", "handle": handle, "links": {"job_id": "job-7"}}
    assert store.update_node(node.run_id, node.key, 1, 0, **stamp)
    assert _saved(store) == replace(node, **stamp)
    assert not store.update_node(node.run_id, "@9", 1, 0, attempt=2)

    assert store.settle_node(node.run_id, node.key, 1, 0, state=WorkflowNodeState.COMPLETED, result={"lines": 1})
    settled = _saved(store)
    assert store.update_node(node.run_id, node.key, 1, 0, attempt=2, stale=True, members=("/0:a", "/0:b"))
    assert _saved(store) == replace(settled, attempt=2, stale=True, members=("/0:a", "/0:b"))
    assert not store.update_node(node.run_id, node.key, 1, 0, state=WorkflowNodeState.RUNNING, attempt=3)
    assert _saved(store).attempt == 2
    for outcome in ({"state": WorkflowNodeState.FAILED}, {"result": "x"}, {"error": {}}, {"digest": "x"}, {}):
        with pytest.raises(WorkflowRunStoreError):
            store.update_node(node.run_id, node.key, 1, 0, **outcome)


def test_stale_nodes_leave_the_current_view(open_backend_store: OpenStore, tmp_path: Path) -> None:
    """Nodes not reached by the run's current attempt leave the view; stale ones appear only on request."""
    store = open_backend_store(tmp_path / "w.sqlite3")
    store.reserve_run(_run(attempt=2))
    first = store.put_node(_node(key="@0", attempt=2), 0)
    second = store.put_node(_node(key="@1", attempt=1), 0)
    third = store.put_node(_node(key="/1:ab@0", attempt=2), 0)
    already_stale = store.put_node(replace(_node(key="@2", attempt=1), stale=True), 0)
    store.mark_stale(first.run_id, 0)
    assert store.nodes(first.run_id) == [first, third]
    assert store.nodes(first.run_id, include_stale=True) == [first, replace(second, stale=True), third, already_stale]
    assert store.nodes(_RUN_B) == []


def test_usage_is_append_only_and_deduplicated(open_backend_store: OpenStore, tmp_path: Path) -> None:
    """One entry per run, node, generation and turn; a repeat changes nothing."""
    store, node = _store_with_node(open_backend_store, tmp_path)
    assert store.add_usage(node.run_id, node.key, 1, 1, 1, {"cost_usd": 0.5, "input_tokens": 10})
    assert not store.add_usage(node.run_id, node.key, 1, 1, 1, {"cost_usd": 0.5, "input_tokens": 10})
    store.add_usage(node.run_id, node.key, 2, 1, 2, {"cost_usd": 0.25})  # a rerun in attempt 2
    assert store.usage_summary(node.run_id).totals["cost_usd"] == 0.75
    assert store.usage_summary(node.run_id, attempt=2).attempt_cost_usd == 0.25
    assert store.usage_summary(node.run_id).totals == {
        "input_tokens": 10,
        "output_tokens": 0,
        "tool_calls": 0,
        "cost_usd": 0.75,
        "cost_unknown": False,
    }


def test_unknown_price_marks_totals_unknown(open_store: OpenStore, tmp_path: Path) -> None:
    """A turn without a price makes the sum a lower bound, for its node and for the run."""
    store, node = _store_with_node(open_store, tmp_path)
    store.put_node(_node(key="@1"), 0)
    store.add_usage(node.run_id, "@0", 1, 1, 1, {"cost_usd": 0.5, "output_tokens": 7, "tool_calls": 2})
    store.add_usage(node.run_id, "@1", 1, 1, 1, {"input_tokens": 3, "output_tokens": 4})
    store.add_usage(node.run_id, "@1", 1, 2, 1, {"input_tokens": 1, "cost_usd": 0.125})
    priced = {"input_tokens": 0, "output_tokens": 7, "tool_calls": 2, "cost_usd": 0.5, "cost_unknown": False}
    unpriced = {"input_tokens": 4, "output_tokens": 4, "tool_calls": 0, "cost_usd": 0.125, "cost_unknown": True}
    assert store.usage_summary(node.run_id).by_node == {"@0": priced, "@1": unpriced}
    assert store.usage_summary(node.run_id).totals == {
        "input_tokens": 4,
        "output_tokens": 11,
        "tool_calls": 2,
        "cost_usd": 0.625,
        "cost_unknown": True,
    }
    assert store.usage_summary(_RUN_B).totals == {
        "input_tokens": 0,
        "output_tokens": 0,
        "tool_calls": 0,
        "cost_usd": 0.0,
        "cost_unknown": False,
    }


@pytest.mark.parametrize("owner", [None, "inline:owner"], ids=["unowned", "owned"])
def test_budget_stop_respects_attempt_owner_and_terminal_state(
    open_backend_store: OpenStore,
    tmp_path: Path,
    owner: str | None,
) -> None:
    """First node stop wins; a terminal cutoff may replace it only on the same live attempt."""
    store = open_backend_store(tmp_path / "w.sqlite3")
    run, _ = store.reserve_run(_run(owner=owner))
    first, terminal = {"limiting_scope": "explicit_cap"}, {"limiting_scope": "run_cap"}
    store.note_budget_stop(run.run_id, run.epoch, owner, first, terminal=False)
    store.note_budget_stop(run.run_id, run.epoch, owner, terminal, terminal=False)
    assert store.get_run(run.run_id).budget_stop == first
    store.note_budget_stop(run.run_id, run.epoch, "inline:other", terminal, terminal=True)
    store.note_budget_stop(run.run_id, run.epoch + 1, owner, terminal, terminal=True)
    assert store.get_run(run.run_id).budget_stop == first
    store.note_budget_stop(run.run_id, run.epoch, owner, terminal, terminal=True)
    ended = store.update_run(run.run_id, run.epoch, state=WorkflowRunState.FAILED)
    store.note_budget_stop(ended.run_id, ended.epoch, owner, first, terminal=True)
    assert store.get_run(run.run_id).budget_stop == terminal
    reopened = store.update_run(
        run.run_id,
        ended.epoch,
        when=TERMINAL_RUN_STATES,
        state=WorkflowRunState.STARTING,
        budget_stop=None,
    )
    store.note_budget_stop(run.run_id, run.epoch, owner, first, terminal=True)
    assert store.get_run(reopened.run_id).budget_stop is None


def test_legacy_spend_is_charged_only_to_the_sole_original_owner(open_backend_store: OpenStore, tmp_path: Path) -> None:
    """An existing store gains attribution on upgrade; legacy usage is withheld when ownership is ambiguous."""
    path = tmp_path / "w.sqlite3"
    store = open_backend_store(path)
    store.reserve_run(_run(owner="first", origin_job_id="first"))
    store.reserve_run(
        _run(
            _RUN_B,
            owner="nested:child",
            origin_job_id="nested:child",
            parent_run_id=_RUN_A,
            claims={"null": "a report containing \0"},
        ),
    )
    store.reserve_run(_run(_RUN_C, owner="nested:other", parent_run_id=_RUN_A, claims={"different-owner": None}))
    store.add_usage(_RUN_A, "@0", 1, 1, 1, {"cost_usd": 0.25})
    store.add_usage(_RUN_B, "@0", 1, 1, 1, {"cost_usd": 0.125})
    with store.write_transaction() as connection:
        connection.execute("DROP TABLE workflow_usage_owners")
        if isinstance(connection, PostgresConnection):
            connection.execute("UPDATE workflow_schema SET version = 1")
    store.close()
    store = open_backend_store(path)
    assert store.invocation_cost(_RUN_A, "first") == InvocationCost(0.375, False)
    with store.write_transaction() as connection:
        connection.execute(
            "INSERT INTO workflow_usage (run_id, key, generation, turn, attempt, usage_json) VALUES (?, ?, ?, ?, ?, ?)",
            (_RUN_C, "@0", 1, "1", 1, '{"cost_usd": 0.125}'),
        )
    assert store.invocation_cost(_RUN_A, "first") == InvocationCost(0.375, True)

    store.add_usage(_RUN_A, "@0", 1, 2, 1, {"cost_usd": 0.5})
    set_run(store, _RUN_A, state=WorkflowRunState.FAILED)
    set_run(store, _RUN_A, owner="resume", state=WorkflowRunState.STARTING)
    store.add_usage(_RUN_A, "@0", 2, 1, 2, {"cost_usd": 0.0625})
    assert store.invocation_cost(_RUN_A, "first") == InvocationCost(0.5, True)
    assert store.invocation_cost(_RUN_A, "resume") == InvocationCost(0.0625, True)
    assert store.invocation_cost(_RUN_A, "refused-resume") is None


def test_large_result_spills_to_a_file_and_prune_removes_it(open_store: OpenStore, tmp_path: Path) -> None:
    """A result over 8 MiB lives in a file; the row keeps its path and a 64 KiB preview."""
    store, node = _store_with_node(open_store, tmp_path)
    big = {"text": "x" * (9 * 1024 * 1024)}
    assert store.settle_node(node.run_id, node.key, 1, 0, state=WorkflowNodeState.COMPLETED, result=big)
    settled = _saved(store)
    assert settled.result_file == f"results/{node.run_id}/1-1.json"
    spilled = store.directory / settled.result_file
    assert json.loads(spilled.read_text()) == big
    assert isinstance(settled.result, str)
    assert len(settled.result) == 64 * 1024
    assert settled.result.startswith('{"text":"xxx')

    assert store.update_node(node.run_id, node.key, 1, 0, attempt=2)
    settled = replace(settled, attempt=2)
    assert _saved(store) == settled
    assert json.loads(spilled.read_text()) == big

    bigger = {"text": "é" * (5 * 1024 * 1024)}
    rerun = store.put_node(replace(settled, generation=2, result=bigger, result_file=None), 0)
    assert rerun.result_file == f"results/{node.run_id}/1-2.json"
    assert isinstance(rerun.result, str)
    assert len(rerun.result.encode()) <= 64 * 1024

    small = store.put_node(replace(rerun, generation=3, result="small", result_file=None), 0)
    assert (small.result, small.result_file) == ("small", None)

    set_run(store, node.run_id, state=WorkflowRunState.COMPLETED, finished_at="2026-11-01T00:00:00Z")
    assert store.prune("2026-11-02T00:00:00Z") == 1
    assert not spilled.exists()
    assert not (store.directory / "results" / node.run_id).exists()


def test_settling_again_never_touches_a_committed_spill(open_store: OpenStore, tmp_path: Path) -> None:
    """A row that names a spill file keeps that file and its preview, whatever a later settlement brings."""
    store, node = _store_with_node(open_store, tmp_path)
    first = {"text": "a" * (9 * 1024 * 1024)}
    assert store.settle_node(node.run_id, node.key, 1, 0, state=WorkflowNodeState.COMPLETED, result=first)
    settled = _saved(store)
    assert settled.result_file is not None
    spilled = store.directory / settled.result_file

    second = {"text": "b" * (9 * 1024 * 1024)}
    assert not store.settle_node(node.run_id, node.key, 1, 0, state=WorkflowNodeState.COMPLETED, result=second)
    assert not store.settle_node(node.run_id, node.key, 1, 0, state=WorkflowNodeState.FAILED, error={"kind": "late"})
    assert json.loads(spilled.read_text()) == first
    assert _saved(store) == settled


def test_failed_spill_write_publishes_no_file_and_no_reference(
    open_store: OpenStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A spill appears under its name only whole, and the row names it only after that."""
    store, first = _store_with_node(open_store, tmp_path)
    big = {"text": "a" * (9 * 1024 * 1024)}
    assert store.settle_node(first.run_id, first.key, 1, 0, state=WorkflowNodeState.COMPLETED, result=big)
    node = store.put_node(_node(key="@1", state=WorkflowNodeState.RUNNING), 0)
    results = store.directory / "results" / node.run_id

    def refuse(_fd: int) -> None:
        msg = "placeholder disk failure"
        raise OSError(msg)

    with monkeypatch.context() as patched:
        patched.setattr("os.fsync", refuse)
        with pytest.raises(OSError, match="placeholder disk failure"):
            store.settle_node(node.run_id, node.key, 1, 0, state=WorkflowNodeState.COMPLETED, result=big)
    assert [path.name for path in results.iterdir()] == ["1-1.json"]
    assert _saved(store, "@1") == node

    assert store.settle_node(node.run_id, node.key, 1, 0, state=WorkflowNodeState.COMPLETED, result=big)
    assert json.loads((results / "2-1.json").read_text()) == big
    assert sorted(path.name for path in results.iterdir()) == ["1-1.json", "2-1.json"]


def test_noop_prune_preserves_the_cached_run_without_starting_a_write(open_store: OpenStore, tmp_path: Path) -> None:
    """A held run stays cached without a write lock; releasing it lets prune remove the run and its nodes."""
    store = open_store(tmp_path / "w.sqlite3")
    store.reserve_run(_run(job_id="job-a"))
    store.put_node(_node(), 0)
    finished = set_run(store, _RUN_A, state=WorkflowRunState.COMPLETED, finished_at="2026-11-01T00:00:00Z")
    assert store.get_run(_RUN_A) == finished
    assert store._run_cache
    cached = store._run_cache.copy()

    cutoff = "2026-11-05T00:00:00Z"
    queries: list[str] = []
    with store.read_connection() as connection:
        assert isinstance(connection, sqlite3.Connection)
        connection.set_trace_callback(queries.append)
        try:
            assert store.prune(cutoff, {"job-a"}) == 0
        finally:
            connection.set_trace_callback(None)
    assert "BEGIN IMMEDIATE" not in queries
    assert store._run_cache == cached

    assert store.prune(cutoff) == 1
    with pytest.raises(WorkflowRunNotFoundError):
        store.get_run(_RUN_A)
    assert store.nodes(_RUN_A) == []


def test_prune_removes_only_old_finished_runs(open_backend_store: OpenStore, tmp_path: Path) -> None:
    """Prune takes a finished run's rows and leaves newer and unfinished runs whole."""
    store = open_backend_store(tmp_path / "w.sqlite3")
    for run_id in (_RUN_A, _RUN_B, _RUN_C):
        store.reserve_run(_run(run_id))
        store.put_node(_node(run_id=run_id), 0)
        store.add_usage(run_id, "@0", 1, 1, 1, {"cost_usd": 1.0})
        store.append_log(run_id, 0, "placeholder line")
    set_run(store, _RUN_A, state=WorkflowRunState.CANCELLED, finished_at="2026-11-01T00:00:00Z")
    set_run(store, _RUN_B, state=WorkflowRunState.COMPLETED, finished_at="2026-11-10T00:00:00Z")
    # A resumed run keeps the end time of its earlier attempt and must not be pruned while it runs.
    set_run(store, _RUN_C, state=WorkflowRunState.RUNNING, finished_at="2026-11-01T00:00:00Z")

    assert store.prune("2026-11-05T00:00:00Z") == 1
    assert sorted(run.run_id for run in store.list_runs()) == [_RUN_B, _RUN_C]
    assert (store.nodes(_RUN_A), store.log(_RUN_A)) == ([], [])
    assert store.usage_summary(_RUN_A).totals["cost_usd"] == 0.0
    for run_id in (_RUN_B, _RUN_C):
        assert len(store.nodes(run_id)) == 1
        assert store.usage_summary(run_id).totals["cost_usd"] == 1.0
        assert store.log(run_id) == ["placeholder line"]
    assert store.prune("2026-11-05T00:00:00Z") == 0


def test_pruning_billed_workflow_keeps_usage_attribution_on_a_retained_child(
    open_backend_store: OpenStore,
    tmp_path: Path,
) -> None:
    """The historical parent must not see a pruned unrelated owner's usage as legacy spend."""
    store = open_backend_store(tmp_path / "w.sqlite3")
    store.reserve_run(_run(owner="parent", origin_job_id="parent"))
    store.reserve_run(_run(_RUN_C, owner="unrelated", origin_job_id="unrelated"))
    store.reserve_run(_run(_RUN_B, owner=f"nested-caller:{_RUN_C}:resume", parent_run_id=_RUN_A))
    store.add_usage(_RUN_B, "@0", 1, 1, 1, {"cost_usd": 0.25})
    assert store.invocation_cost(_RUN_C, "unrelated") == InvocationCost(0.25, False)

    finished_at = "2026-11-01T00:00:00Z"
    cutoff = "2026-11-05T00:00:00Z"
    set_run(store, _RUN_C, state=WorkflowRunState.COMPLETED, finished_at=finished_at)
    assert store.prune(cutoff) == 1
    assert store.usage_summary(_RUN_B).totals["cost_usd"] == 0.25
    assert store.invocation_usage_entries(_RUN_A, "parent") == ([], False)
    assert store.invocation_usage_entries(_RUN_C, "unrelated") == ([], True)

    for run_id in (_RUN_A, _RUN_B):
        set_run(store, run_id, state=WorkflowRunState.COMPLETED, finished_at=finished_at)
    assert store.prune(cutoff) == 2
    with store.read_connection() as connection:
        assert connection.execute("SELECT 1 FROM workflow_usage_owners").fetchone() is None


def test_prune_keeps_usage_billed_to_a_kept_headless_run(open_backend_store: OpenStore, tmp_path: Path) -> None:
    """PostgreSQL primary maintenance retains headless runs and spend billed to them across trees."""
    store = open_backend_store(tmp_path / "w.sqlite3")
    store.reserve_run(_run(owner="headless", room_id="headless:owner"))
    store.reserve_run(_run(_RUN_B, owner=f"nested-caller:{_RUN_A}:resume"))
    for run_id in (_RUN_A, _RUN_B):
        set_run(store, run_id, state=WorkflowRunState.COMPLETED, finished_at="2026-11-01T00:00:00Z")
    assert store.add_usage(_RUN_B, "@0", 1, "sub:call", 1, {"cost_usd": 0.25})

    cutoff = "2026-11-05T00:00:00Z"
    if store.is_postgres:
        assert store.prune(cutoff, keep_headless=True) == 0
        assert store.invocation_cost(_RUN_A, "headless") == InvocationCost(0.25, False)
    assert store.prune(cutoff) == 2


def test_prune_compares_instants_at_an_exact_second_cutoff(open_backend_store: OpenStore, tmp_path: Path) -> None:
    """A finish later in the cutoff's own second is newer than the cutoff, however its timestamp is written."""
    store = open_backend_store(tmp_path / "w.sqlite3")
    finishes = {
        _RUN_A: "2026-11-04T23:59:59.999999Z",
        _RUN_B: "2026-11-05T00:00:00.500000Z",
        _RUN_C: "2026-11-05T00:00:00Z",
    }
    for run_id, finished_at in finishes.items():
        store.reserve_run(_run(run_id))
        set_run(store, run_id, state=WorkflowRunState.COMPLETED, finished_at=finished_at)
    assert store.prune("2026-11-05T00:00:00Z") == 1
    assert sorted(run.run_id for run in store.list_runs()) == [_RUN_B, _RUN_C]
    assert store.prune("2026-11-05T00:00:00.500001Z") == 2


def test_log_returns_the_last_lines_in_order(open_backend_store: OpenStore, tmp_path: Path) -> None:
    """The log is per run and reads back oldest first, capped to the newest lines."""
    store = open_backend_store(tmp_path / "w.sqlite3")
    store.reserve_run(_run(_RUN_A))
    store.reserve_run(_run(_RUN_B))
    for number in range(4):
        store.append_log(_RUN_A, 0, f"line {number}")
    store.append_log(_RUN_B, 0, "other run")
    assert store.log(_RUN_A) == ["line 0", "line 1", "line 2", "line 3"]
    assert store.log(_RUN_A, limit=2) == ["line 2", "line 3"]


def test_amendment_receipts_sort_by_utc_instant_then_id(open_backend_store: OpenStore, tmp_path: Path) -> None:
    """Mixed timestamp widths represent instants, and equal instants still have a stable order."""
    store = open_backend_store(tmp_path / "w.sqlite3")
    run, _ = store.reserve_run(_run(state=WorkflowRunState.RUNNING, attempt=1))
    for key, timestamp in (
        ("second", "2026-12-18T12:00:00Z"),
        ("a-tie", "2026-12-18T12:00:00.100000Z"),
        ("z-tie", "2026-12-18T12:00:00.1Z"),
        ("latest", "2026-12-18T12:00:00.500000Z"),
    ):
        item = Amendment(key, run.epoch, run.owner_user_id, "review", run.source_digest, "edited")
        store.propose_amendment(run.run_id, item, "replacement source", available=True)
        assert store.decide_amendment(run, key, "validating", lambda: "not now") == "rejected"
        with store.write_transaction(run_id=run.run_id) as connection:
            connection.execute(
                "UPDATE workflow_amendments SET created_at = ? WHERE run_id = ? AND id = ?",
                (timestamp, run.run_id, key),
            )
    assert [receipt.id for receipt in store.amendments(run.run_id, limit=3)] == ["latest", "z-tie", "a-tie"]


def test_queued_amendment_protects_sdk_calls_without_a_revision(open_backend_store: OpenStore, tmp_path: Path) -> None:
    """Both database backends keep SDK evidence without promoting display rows or applying the source."""
    store = open_backend_store(tmp_path / "w.sqlite3")
    run, _ = store.reserve_run(_run(state=WorkflowRunState.RUNNING, attempt=1))
    sdk = store.put_node(_node(kind="ask", state=WorkflowNodeState.COMPLETED), run.epoch)
    child = replace(sdk, key="@0?1:ad78da5bce35")
    store.put_node(child, run.epoch)
    proposal = Amendment(
        id="replacement",
        author=run.owner_user_id,
        reason="benchmark",
        from_digest=run.source_digest,
        to_digest="candidate-digest",
        epoch=run.epoch,
        status="queued",
    )
    store.propose_amendment(run.run_id, proposal, "replacement source", available=True)
    recovering = store.update_run(run.run_id, run.epoch, state=WorkflowRunState.STARTING)
    assert (recovering.revision, recovering.source, store.amendments(run.run_id)) == (None, run.source, [proposal])
    assert [(row.key, row.protected) for row in store.nodes(run.run_id)] == [
        (sdk.key, NodeProtection.RECOVERING),
        (child.key, NodeProtection.NONE),
    ]


def test_adopting_node_only_restamps_current_child_groups(open_backend_store: OpenStore, tmp_path: Path) -> None:
    """A recovered SDK tool keeps its own display group, not a group from a prior rerun."""
    store = open_backend_store(tmp_path / "w.sqlite3")
    run, _ = store.reserve_run(_run(state=WorkflowRunState.RUNNING, attempt=3))
    parent = store.put_node(
        _node(attempt=2, generation=2, state=WorkflowNodeState.COMPLETED, protected=NodeProtection.SEALED),
        run.epoch,
    )
    for generation, run_id in enumerate((_RUN_B, _RUN_C), start=1):
        store.put_node(
            _node(
                f"@0@{generation}",
                kind="group",
                attempt=generation,
                stale=generation == 1,
                links={"child_run_id": run_id, "parent_generation": str(generation)},
            ),
            run.epoch,
        )
    assert store.update_node(
        run.run_id,
        parent.key,
        parent.generation,
        run.epoch,
        display_owner=parent,
        attempt=run.attempt,
        stale=False,
        cached=True,
    )
    assert [(node.attempt, node.stale, node.cached) for node in store.nodes(run.run_id, include_stale=True)] == [
        (3, False, True),
        (1, True, False),
        (3, False, True),
    ]


def _schema_version(path: Path) -> int:
    with closing(sqlite3.connect(path)) as connection, connection:
        return connection.execute("SELECT version FROM workflow_schema").fetchone()[0]


def _seed_settlement_history(store: WorkflowRunStore, run: WorkflowRun) -> None:
    """Seed a stale settlement, an active rerun, and a structural group that contributes nothing."""
    store.put_node(_node(run_id=run.run_id, state=WorkflowNodeState.COMPLETED, stale=True), run.epoch)
    prior = store.put_node(_node("@1", run.run_id, state=WorkflowNodeState.COMPLETED), run.epoch)
    store.put_node(replace(prior, generation=2, state=WorkflowNodeState.RUNNING), run.epoch)
    group = _node("@2", run.run_id, kind="group", members=("/2:0",), state=WorkflowNodeState.COMPLETED)
    store.put_node(group, run.epoch)


def test_v7_migration_backfills_workflow_settlement_revision(open_store: OpenStore, tmp_path: Path) -> None:
    """Opening a v7 store estimates its starting cursor from the surviving node rows."""
    path = tmp_path / "w.sqlite3"
    with closing(WorkflowRunStore(path)) as store:
        run, _ = store.reserve_run(_run())
        store.reserve_run(_run(_RUN_B))
        _seed_settlement_history(store, run)
    with closing(sqlite3.connect(path)) as connection, connection:
        if "settlement_revision" in {row[1] for row in connection.execute("PRAGMA table_info(workflow_runs)")}:
            connection.execute("ALTER TABLE workflow_runs DROP COLUMN settlement_revision")
        connection.execute("ALTER TABLE workflow_runs DROP COLUMN revision")
        connection.execute("ALTER TABLE workflow_nodes DROP COLUMN wire_digest")
        connection.execute("ALTER TABLE workflow_nodes DROP COLUMN protected")
        connection.execute("DROP TABLE workflow_amendments")
        connection.execute("UPDATE workflow_schema SET version = 7")

    reopened = open_store(path)
    assert _schema_version(path) == store_module.SCHEMA_VERSION
    assert reopened.amendments(run.run_id) == []
    assert all(node.wire_digest is None and not node.protected for node in reopened.nodes(run.run_id))
    assert reopened.get_run(run.run_id) == run
    assert reopened.settlement_revision(run.run_id) == 2
    assert reopened.settlement_revision(_RUN_B) == reopened.settlement_revision(_RUN_C) == 0
    assert reopened.settle_node(run.run_id, "@1", 2, run.epoch, state=WorkflowNodeState.COMPLETED)
    assert reopened.settlement_revision(run.run_id) == 3


def test_open_waits_for_another_opener_that_holds_the_new_database(open_store: OpenStore, tmp_path: Path) -> None:
    """Opening a database that someone else is still creating waits for them, as every other statement does."""
    path = tmp_path / "w.sqlite3"
    holder = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
    holder.execute("BEGIN IMMEDIATE")
    holder.execute("CREATE TABLE placeholder (value TEXT)")

    def release() -> None:
        time.sleep(0.3)
        holder.execute("COMMIT")
        holder.close()

    releaser = threading.Thread(target=release)
    releaser.start()
    try:
        store = open_store(path)
    finally:
        releaser.join()
    assert _schema_version(path) == store_module.SCHEMA_VERSION
    assert store.reserve_run(_run())[1]


def test_concurrent_first_opens_all_succeed(open_store: OpenStore, tmp_path: Path) -> None:
    """Openers that race to create the database each get a store on the same schema."""
    path = tmp_path / "fresh" / "w.sqlite3"
    barrier = threading.Barrier(8)

    def open_concurrently(_number: int) -> WorkflowRunStore:
        barrier.wait()
        return open_store(path)

    with ThreadPoolExecutor(max_workers=8) as pool:
        stores = list(pool.map(open_concurrently, range(8)))
    assert len(stores) == 8
    assert _schema_version(path) == store_module.SCHEMA_VERSION
    stores[0].reserve_run(_run())
    assert [run.run_id for run in stores[7].list_runs()] == [_RUN_A]


def test_newer_schema_refuses_to_open(open_store: OpenStore, tmp_path: Path) -> None:
    """A database written by a newer MindRoom is not opened or changed."""
    path = tmp_path / "w.sqlite3"
    open_store(path)
    newer = _schema_version(path) + 1
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("UPDATE workflow_schema SET version = ?", (newer,))
    with pytest.raises(WorkflowRunStoreError, match=rf"Workflow store is from a newer MindRoom \(schema {newer}\)\."):
        WorkflowRunStore(path)
    assert _schema_version(path) == newer


def test_migrations_run_in_order_from_version_zero(
    open_store: OpenStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each migration runs once, in order, and the stored version follows."""
    path = tmp_path / "w.sqlite3"
    store = open_store(path)
    store.reserve_run(_run())
    assert _schema_version(path) == store_module.SCHEMA_VERSION == 11

    calls: list[str] = []

    def second(connection: sqlite3.Connection) -> None:
        calls.append("second")
        connection.execute("ALTER TABLE workflow_runs ADD COLUMN placeholder TEXT")

    def third(connection: sqlite3.Connection) -> None:
        calls.append("third")
        connection.execute("UPDATE workflow_runs SET placeholder = 'migrated'")

    monkeypatch.setattr(store_module, "_MIGRATIONS", (*store_module._MIGRATIONS, second, third))
    for _ in range(2):
        open_store(path)
    assert calls == ["second", "third"]
    assert _schema_version(path) == store_module.SCHEMA_VERSION + 2
    with closing(sqlite3.connect(path)) as connection, connection:
        assert connection.execute("SELECT placeholder FROM workflow_runs").fetchall() == [("migrated",)]

    fresh = tmp_path / "fresh.sqlite3"
    open_store(fresh)
    assert calls == ["second", "third", "second", "third"]
    assert _schema_version(fresh) == store_module.SCHEMA_VERSION + 2


def test_failed_migration_leaves_the_version_unchanged(
    open_store: OpenStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A migration that raises rolls back, so the next open tries it again."""
    path = tmp_path / "w.sqlite3"
    open_store(path)

    def broken(connection: sqlite3.Connection) -> None:
        connection.execute("ALTER TABLE workflow_runs ADD COLUMN placeholder TEXT")
        msg = "placeholder failure"
        raise RuntimeError(msg)

    monkeypatch.setattr(store_module, "_MIGRATIONS", (*store_module._MIGRATIONS, broken))
    with pytest.raises(RuntimeError, match="placeholder failure"):
        WorkflowRunStore(path)
    assert _schema_version(path) == store_module.SCHEMA_VERSION
    with closing(sqlite3.connect(path)) as connection, connection:
        columns = [row[1] for row in connection.execute("PRAGMA table_info(workflow_runs)")]
    assert "placeholder" not in columns


def test_claim_takes_an_ended_run_only_at_the_epoch_it_names(open_backend_store: OpenStore, tmp_path: Path) -> None:
    """A resume names the epoch the run had when it was accepted; a run that moved on since is left whole."""
    store, node = _store_with_node(open_backend_store, tmp_path)
    ended = set_run(store, _RUN_A, state=WorkflowRunState.FAILED, job_id="job-1", finished_at="2026-01-01T00:00:00Z")
    changes: dict[str, object] = {"state": WorkflowRunState.STARTING, "job_id": "job-2", "finished_at": None}
    claim = partial(store.update_run, _RUN_A, when=TERMINAL_RUN_STATES, rerun=[node.key], **changes)

    for stale in (ended.epoch - 1, ended.epoch + 1):
        with pytest.raises(SupersededAttemptError):
            claim(epoch=stale)
    assert (store.get_run(_RUN_A), _saved(store).digest) == (ended, "digest")

    taken = claim(epoch=ended.epoch)

    assert taken == store.get_run(_RUN_A) == replace(ended, epoch=ended.epoch + 1, **changes)
    assert _saved(store).digest == ""
    # Taken once: the same claim finds a run that is no longer ended, and one that ended again has another epoch.
    with pytest.raises(SupersededAttemptError):
        claim(epoch=ended.epoch)
    set_run(store, _RUN_A, state=WorkflowRunState.FAILED)
    with pytest.raises(SupersededAttemptError):
        claim(epoch=ended.epoch)


def test_claim_counts_the_owners_live_runs_in_the_write_that_takes_the_run(
    open_backend_store: OpenStore,
    tmp_path: Path,
) -> None:
    """An ended run that is taken becomes live again, so it needs a free slot; a refused claim changes nothing."""
    store, node = _store_with_node(open_backend_store, tmp_path)
    ended = set_run(store, _RUN_A, state=WorkflowRunState.COMPLETED)
    store.reserve_run(_run(_RUN_B))
    claim = partial(store.update_run, _RUN_A, ended.epoch, when=TERMINAL_RUN_STATES, rerun=[node.key])

    with pytest.raises(WorkflowRunStoreError, match="You have 1 workflow runs in progress, the limit"):
        claim(max_active=1, state=WorkflowRunState.STARTING)
    assert (store.get_run(_RUN_A), _saved(store).digest) == (ended, "digest")

    assert claim(max_active=2, state=WorkflowRunState.STARTING).state is WorkflowRunState.STARTING


_FENCED_WRITES: dict[str, Callable[[WorkflowRunStore, WorkflowNode, int], object]] = {
    "update_run": lambda store, node, epoch: store.update_run(node.run_id, epoch, result="late"),
    "end": lambda store, node, epoch: store.update_run(node.run_id, epoch, state=WorkflowRunState.COMPLETED),
    "put_node": lambda store, node, epoch: store.put_node(replace(node, generation=2, digest="late"), epoch),
    "update_node": lambda store, node, epoch: store.update_node(node.run_id, node.key, 1, epoch, attempt=9),
    "settle_node": lambda store, node, epoch: store.settle_node(
        node.run_id,
        node.key,
        1,
        epoch,
        state=WorkflowNodeState.COMPLETED,
        result="late",
        dirty_after=True,
    ),
    "mark_stale": lambda store, node, epoch: store.mark_stale(node.run_id, epoch),
    "append_log": lambda store, node, epoch: store.append_log(node.run_id, epoch, "late"),
}


@pytest.mark.parametrize("write", _FENCED_WRITES)
@pytest.mark.parametrize("moved_on", ["next_attempt", "ended"])
def test_every_write_of_an_attempt_is_refused_once_its_run_moved_on(
    open_store: OpenStore,
    tmp_path: Path,
    write: str,
    moved_on: str,
) -> None:
    """A write names the epoch it was decided on: after the run began another attempt or ended, it changes nothing."""
    store, node = _store_with_node(open_store, tmp_path)
    store.put_node(_node("@1", attempt=0, state=WorkflowNodeState.COMPLETED), 0)
    held = set_run(store, _RUN_A, state=WorkflowRunState.RUNNING).epoch
    if moved_on == "next_attempt":
        set_run(store, _RUN_A, state=WorkflowRunState.STARTING)
        set_run(store, _RUN_A, state=WorkflowRunState.RUNNING)
    else:
        # The epoch alone does not open an ended run: also a write that names it is refused.
        with closing(sqlite3.connect(store.database_path)) as connection, connection:
            connection.execute("UPDATE workflow_runs SET state = 'failed'")
    before = store.get_run(_RUN_A), store.nodes(_RUN_A, include_stale=True), store.log(_RUN_A)

    with pytest.raises(SupersededAttemptError):
        _FENCED_WRITES[write](store, node, held)

    assert (store.get_run(_RUN_A), store.nodes(_RUN_A, include_stale=True), store.log(_RUN_A)) == before


_EXPECTED_DIRTY_AFTER: dict[str, set[str]] = {
    "@0": {"@1", "@2", "@3", "/1:a@0", "/1:a@1", "/1:b@0", "/1:b/0:x@0", "/1:b/0:x@1", "/1:b@1", "/3:a@0"},
    "@1": {"@2", "@3", "/3:a@0"},
    "@2": {"@3", "/3:a@0"},
    "@3": set(),
    "/1:a@0": {"/1:a@1", "@2", "@3", "/3:a@0"},
    "/1:a@1": {"@2", "@3", "/3:a@0"},
    "/1:b@0": {"/1:b@1", "@2", "@3", "/3:a@0"},
    "/1:b/0:x@0": {"/1:b/0:x@1", "/1:b@1", "@2", "@3", "/3:a@0"},
    "/1:b/0:x@1": {"/1:b@1", "@2", "@3", "/3:a@0"},
    "/1:b@1": {"@2", "@3", "/3:a@0"},
    "/3:a@0": set(),
}


@pytest.mark.parametrize(("ran", "expected"), list(_EXPECTED_DIRTY_AFTER.items()))
def test_call_that_runs_makes_exactly_what_follows_it_in_earlier_attempts_run_again(
    open_backend_store: OpenStore,
    tmp_path: Path,
    ran: str,
    expected: set[str],
) -> None:
    """The store's one write marks earlier-attempt rows after *ran* dirty, live rows included.

    Not a row of the call's own attempt, not an explicit rerun (''), and not an indeterminate call.
    """
    store = open_backend_store(tmp_path / "w.sqlite3")
    store.reserve_run(_run())
    for key in _EXPECTED_DIRTY_AFTER:
        store.put_node(_node(key, state=WorkflowNodeState.COMPLETED, attempt=1), 0)
    store.put_node(_node("@7", state=WorkflowNodeState.WAITING, attempt=1), 0)
    store.put_node(replace(_node("@8", state=WorkflowNodeState.COMPLETED, attempt=1), digest=""), 0)
    store.put_node(_node("@9", state=WorkflowNodeState.INDETERMINATE, attempt=1), 0)
    store.put_node(_node("@10", state=WorkflowNodeState.COMPLETED, attempt=2), 0)

    store.put_node(replace(_saved(store, ran), generation=2, attempt=2), 0, dirty_after=True)

    marked = {node.key for node in store.nodes(_RUN_A) if node.digest == DIRTY_DIGEST}
    # Every key in _EXPECTED_DIRTY_AFTER precedes @7 in the root lane except @3 and /3:a@0? No, @3 and /3:a@0 also precede @7!
    assert marked == expected | {"@7"}
    assert _saved(store, "@8").digest == ""
    assert _saved(store, "@9").digest == "digest"
    assert _saved(store, "@10").digest == "digest"


def test_dirtying_keeps_agent_identity_and_nul_diagnostics_across_repeated_writes(
    open_backend_store: OpenStore,
    tmp_path: Path,
) -> None:
    """Dirtying retains agent identity once, without interpreting or rewriting diagnostics."""
    store = open_backend_store(tmp_path / "w.sqlite3")
    store.reserve_run(_run())
    failed = {"kind": "failed", "message": 'Provider diagnostic\x00{"kind":"skipped"}'}
    skipped = {"message": "The owner skipped this review.", "kind": "skipped"}
    for key, error in (("@1", failed), ("@2", skipped)):
        store.put_node(_node(key, kind="agent", state=WorkflowNodeState.FAILED, error=error), 0)

    for attempt in (2, 3):
        store.put_node(_node("@0", attempt=attempt, generation=attempt - 1), 0, dirty_after=True)
        for key, error in (("@1", failed), ("@2", skipped)):
            saved = _saved(store, key)
            assert (saved.digest, saved.error) == (f"{DIRTY_AGENT_PREFIX}digest", error)


def test_first_attempt_and_a_clean_stamp_blank_nothing(open_backend_store: OpenStore, tmp_path: Path) -> None:
    """Rows of the attempt that writes are never earlier ones, and a write without `dirty_after` leaves digests alone."""
    store = open_backend_store(tmp_path / "w.sqlite3")
    store.reserve_run(_run())
    for key in ("@0", "@1"):
        store.put_node(_node(key, state=WorkflowNodeState.COMPLETED, attempt=1), 0, dirty_after=True)
    store.put_node(_node("@2", state=WorkflowNodeState.RUNNING, attempt=2), 0)
    assert store.update_node(_RUN_A, "@0", 1, 0, attempt=2)
    assert store.settle_node(_RUN_A, "@2", 1, 0, state=WorkflowNodeState.COMPLETED)

    assert [node.digest for node in store.nodes(_RUN_A)] == ["digest"] * 3
    # The stamp that says the group changed marks what follows it dirty, in its own write.
    assert store.update_node(_RUN_A, "@0", 1, 0, dirty_after=True, attempt=3)
    assert [node.digest for node in store.nodes(_RUN_A)] == ["digest", DIRTY_DIGEST, DIRTY_DIGEST]


def test_prune_keeps_the_run_of_a_job_that_has_not_saved_its_report(
    open_backend_store: OpenStore,
    tmp_path: Path,
) -> None:
    """An old run stays while its job still has to deliver it, and every run of a job while nobody can say which do."""
    store = open_backend_store(tmp_path / "w.sqlite3")
    for run_id, job in ((_RUN_A, "job-a"), (_RUN_B, "job-b"), (_RUN_C, None)):
        store.reserve_run(_run(run_id, job_id=job))
        set_run(store, run_id, state=WorkflowRunState.COMPLETED, finished_at="2026-11-01T00:00:00Z")

    assert store.prune("2026-11-05T00:00:00Z", None) == 1
    assert store.prune("2026-11-05T00:00:00Z", {"job-a"}) == 1
    assert [run.run_id for run in store.list_runs()] == [_RUN_A]
    assert store.prune("2026-11-05T00:00:00Z", set()) == 1


def test_report_that_was_accepted_is_delivered_in_a_form_that_is_no_larger_than_it_came(tmp_path: Path) -> None:
    """A small report reads indented; one whose indentation would outgrow what a job's result may hold stays compact."""
    del tmp_path
    small = {"items": [1, 2]}
    deep: object = list(range(40_000))
    for _ in range(12):
        deep = [deep]
    done = WorkflowRunState.COMPLETED

    assert _run(state=done, result=small).outcome_text() == json.dumps(small, indent=2)
    text = _run(state=done, result=deep).outcome_text()
    assert json.loads(text) == deep
    assert len(text) <= len(json.dumps(deep))


def test_nodes_for_a_view_come_without_their_requests_and_results(
    open_backend_store: OpenStore,
    tmp_path: Path,
) -> None:
    """What a run's view reads of a call is all but its request and its result, which can be megabytes each."""
    store = open_backend_store(tmp_path / "w.sqlite3")
    store.reserve_run(_run())
    store.put_node(_node("@0", kind="group", request={"op": "foreach"}, members=("/0:a",), label="foreach"), 0)
    call = _node(
        "/0:a@0",
        request={"prompt": "p" * 10_000},
        result="r" * 10_000,
        links={"job_id": "job"},
        members=("private",),
    )
    store.put_node(replace(call, state=WorkflowNodeState.FAILED, error={"kind": "failed", "message": "boom"}), 0)

    group, light = store.nodes(_RUN_A, light=True)

    assert (group.request, group.members, group.label) == ({"op": "foreach"}, ("/0:a",), "foreach")
    assert (light.request, light.result, light.members) == ({"op": None}, None, None)
    assert (light.state, light.error, light.links) == (
        call.state.FAILED,
        {"kind": "failed", "message": "boom"},
        call.links,
    )
    assert store.nodes(_RUN_A)[1].request == call.request


def test_light_group_members_are_bounded_by_bytes(open_store: OpenStore, tmp_path: Path) -> None:
    """Preserve a group at the exact byte limit but not above it, even when the text length is smaller."""
    store = open_store(tmp_path / "w.sqlite3")
    store.reserve_run(_run())
    for i in range(2):
        store.put_node(_node(f"@{i}", kind="group", request={"op": "foreach"}), 0)
    # Insert literal UTF-8 to distinguish octet length from character count (the writer normally escapes it).
    member = "界" * ((524288 - 5) // 3)  # JSON quotes/brackets and an optional ASCII byte to land on the limit.
    payload = json.dumps([member + "x"], ensure_ascii=False, separators=(",", ":"))
    assert len(payload.encode()) == 524288
    with store.write_transaction() as connection:
        connection.execute("UPDATE workflow_nodes SET members_json = ? WHERE key = '@0'", (payload,))
        connection.execute("UPDATE workflow_nodes SET members_json = ? WHERE key = '@1'", (payload + " ",))

    at_limit, oversized = store.nodes(_RUN_A, light=True)
    assert at_limit.members is not None
    assert at_limit.members[0] == member + "x"
    assert oversized.members is None


def test_every_write_of_a_run_tells_who_listens_which_run_changed(
    open_backend_store: OpenStore,
    tmp_path: Path,
) -> None:
    """Each write that changes what a run shows names the run, after it is saved; a refused write names none."""
    store = open_backend_store(tmp_path / "w.sqlite3")
    store.reserve_run(_run())
    changed: list[str] = []
    store.on_change = changed.append

    store.put_node(_node("@0"), 0)
    store.update_node(_RUN_A, "@0", 1, 0, state=WorkflowNodeState.RUNNING)
    store.settle_node(_RUN_A, "@0", 1, 0, state=WorkflowNodeState.COMPLETED, result=1)
    store.add_usage(_RUN_A, "@0", 1, 1, 1, {"cost_usd": 0.5})
    store.append_log(_RUN_A, 0, "a line")
    store.mark_stale(_RUN_A, 0)
    store.update_run(_RUN_A, 0, large=True)
    with pytest.raises(SupersededAttemptError):
        store.append_log(_RUN_A, 7, "of an attempt the run left")

    assert changed == [_RUN_A] * 7
    assert store.get_run(_RUN_A).large is True


def test_turn_costs_are_those_of_the_runs_own_priced_turns(open_backend_store: OpenStore, tmp_path: Path) -> None:
    """The cost of each model turn of a run's agents is listed by itself; a subagent's and an unpriced one are not."""
    store = open_backend_store(tmp_path / "w.sqlite3")
    store.reserve_run(_run())
    for turn, cost in ((1, 0.6), (2, 0.0), ("cut:run", 0.3), ("sub:del", 9.0), (3, None)):
        store.add_usage(_RUN_A, "@0", 1, turn, 1, {"cost_usd": cost})

    assert sorted(store.usage_summary(_RUN_A).turn_costs) == [0.0, 0.3, 0.6]


def test_v1_to_v2_migration_adds_attempt_column_and_scopes_log_queries(open_store: OpenStore, tmp_path: Path) -> None:
    """Opening a v1 database adds workflow_log.attempt, backfills it from workflow_runs, and scopes logs by attempt."""
    path = tmp_path / "v1.sqlite3"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE workflow_schema (version INTEGER NOT NULL)")
        store_module._create_schema(conn)
        conn.execute("INSERT INTO workflow_schema (version) VALUES (1)")
        conn.commit()
    # Populate v1 runs at attempt 1 (unambiguous) and attempt 2 (ambiguous) with pre-upgrade log rows.
    with closing(sqlite3.connect(path)) as conn, conn:
        cols = [row[1] for row in conn.execute("PRAGMA table_info(workflow_log)")]
        assert "attempt" not in cols
        for run, line in ((_run(_RUN_A, attempt=1), "legacy attempt 1"), (_run(_RUN_B, attempt=2), "legacy multi")):
            values = store_module._run_values(run, postgres=False)
            values.pop("revision")  # The version-one schema predates amendments.
            store_module._insert(conn, "INSERT INTO workflow_runs", values)
            conn.execute(
                "INSERT INTO workflow_log (run_id, created_at, text) VALUES (?, ?, ?)",
                (run.run_id, "2026-01-01T00:00:00Z", line),
            )
        conn.commit()

    store = open_store(path)
    assert _schema_version(path) == store_module.SCHEMA_VERSION
    with closing(sqlite3.connect(path)) as conn, conn:
        cols = [row[1] for row in conn.execute("PRAGMA table_info(workflow_log)")]
        indexes = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'")}
    assert "attempt" in cols
    assert "workflow_log_run_attempt_idx" in indexes
    assert store.log(_RUN_A, attempt=1) == ["legacy attempt 1"]
    assert store.log(_RUN_A, attempt=0) == []
    # Ambiguous multi-attempt v1 runs keep pre-upgrade rows at attempt 0 rather than misattributing to attempt 2.
    assert store.log(_RUN_B, attempt=0) == ["legacy multi"]
    assert store.log(_RUN_B, attempt=2) == []

    store.append_log(_RUN_A, store.get_run(_RUN_A).epoch, "attempt 1 after upgrade")
    set_run(store, _RUN_A, attempt=2)
    store.append_log(_RUN_A, store.get_run(_RUN_A).epoch, "attempt 2")

    assert store.log(_RUN_A) == ["legacy attempt 1", "attempt 1 after upgrade", "attempt 2"]
    assert store.log(_RUN_A, attempt=1) == ["legacy attempt 1", "attempt 1 after upgrade"]
    assert store.log(_RUN_A, attempt=2) == ["attempt 2"]


@pytest.mark.parametrize("schema", [2, 3])
def test_migration_preserves_run_turn_restrictions(open_store: OpenStore, tmp_path: Path, schema: int) -> None:
    """Known watch origins retain their denials without a scope; unknown origins stay unrestricted."""
    path = tmp_path / "workflow.sqlite3"
    with closing(WorkflowRunStore(path)) as legacy:
        legacy.reserve_run(_run())
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("ALTER TABLE workflow_runs DROP COLUMN turn_restrictions_json")
        if schema == 3:
            connection.execute("ALTER TABLE workflow_runs ADD COLUMN hook_source TEXT")
            connection.execute("UPDATE workflow_runs SET hook_source = 'event_source:github:gh'")
        connection.execute("UPDATE workflow_schema SET version = ?", (schema,))

    migrated = open_store(path)
    assert _schema_version(path) == store_module.SCHEMA_VERSION
    automation_denial = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}))
    assert migrated.get_run(_RUN_A).turn_restrictions == (automation_denial if schema == 3 else TurnRestrictions())
    migrated.reserve_run(_run(_RUN_B, turn_restrictions=automation_denial))
    assert open_store(path).get_run(_RUN_B).turn_restrictions == automation_denial

    with closing(sqlite3.connect(path)) as connection, connection:
        assert connection.execute(
            "SELECT turn_restrictions_json FROM workflow_runs WHERE run_id = ?",
            (_RUN_A,),
        ).fetchone() == (None,)
        connection.execute("UPDATE workflow_runs SET turn_restrictions_json = '{'")
    assert migrated.get_run(_RUN_A).turn_restrictions == _MALFORMED_TURN_RESTRICTIONS


@pytest.mark.parametrize("has_description", [False, True])
def test_v4_migration_adds_run_description_and_status(
    open_store: OpenStore,
    tmp_path: Path,
    has_description: bool,
) -> None:
    """A v4 run survives migration even if one of the new columns is already present."""
    path = tmp_path / "workflow.sqlite3"
    with closing(WorkflowRunStore(path)) as store:
        original, _ = store.reserve_run(_run(description="Check samples" if has_description else None))
    assert _schema_version(path) == store_module.SCHEMA_VERSION
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("ALTER TABLE workflow_runs DROP COLUMN status_text")
        connection.execute("ALTER TABLE workflow_state DROP COLUMN version")
        if not has_description:
            connection.execute("ALTER TABLE workflow_runs DROP COLUMN description")
        connection.execute("UPDATE workflow_schema SET version = 4")

    migrated = open_store(path)
    assert migrated.get_run(_RUN_A) == original
    with migrated.read_connection() as connection:
        assert tuple(connection.execute("SELECT description, status_text FROM workflow_runs").fetchone()) == (
            original.description,
            None,
        )
    assert _schema_version(path) == store_module.SCHEMA_VERSION
    assert peers.get_state(migrated, _RUN_A, op_id="missing", key="phase") == {
        "found": False,
        "value": None,
        "version": 0,
    }


def test_usage_summary_scopes_by_node_to_current_generations_while_keeping_totals(
    open_backend_store: OpenStore,
    tmp_path: Path,
) -> None:
    """Per-node usage filters to current generations while run totals keep full multi-attempt spend."""
    store, _ = _store_with_node(open_backend_store, tmp_path)
    store.add_usage(_RUN_A, "@0", 1, 1, 1, {"input_tokens": 100, "cost_usd": 0.50})
    store.add_usage(_RUN_A, "@0", 2, 1, 2, {"input_tokens": 50, "cost_usd": 0.25})
    store.add_usage(_RUN_A, "@1", 1, 1, 1, {"input_tokens": 20, "cost_usd": 0.10})
    store.add_usage(_RUN_A, "@2", 1, 1, 1, {"input_tokens": 40, "cost_usd": 0.40})

    scoped = store.usage_summary(_RUN_A, attempt=2, current_generations={"@0": 2, "@1": 1})
    assert scoped.totals["cost_usd"] == pytest.approx(1.25)
    assert scoped.totals["input_tokens"] == 210
    assert scoped.attempt_cost_usd == pytest.approx(0.25)
    assert set(scoped.by_node) == {"@0", "@1"}
    assert scoped.by_node["@0"]["cost_usd"] == pytest.approx(0.25)
    assert scoped.by_node["@0"]["input_tokens"] == 50
    assert scoped.by_node["@1"]["cost_usd"] == pytest.approx(0.10)
    # Default (current_generations=None) preserves full per-key sum.
    assert store.usage_summary(_RUN_A).by_node["@0"]["cost_usd"] == pytest.approx(0.75)


def test_node_usage_is_scoped_to_one_generation(open_backend_store: OpenStore, tmp_path: Path) -> None:
    """A node read sums only the turns of that generation, including any unknown costs."""
    store, _ = _store_with_node(open_backend_store, tmp_path)
    store.add_usage(_RUN_A, "@0", 1, 1, 1, {"input_tokens": 100, "cost_usd": 0.50})
    store.add_usage(_RUN_A, "@0", 2, 1, 2, {"input_tokens": 50, "cost_usd": 0.25})
    store.add_usage(_RUN_A, "@0", 2, 2, 2, {"input_tokens": 10, "cost_usd": None})
    store.add_usage(_RUN_A, "@1", 2, 1, 2, {"input_tokens": 20, "cost_usd": 0.10})

    usage = store.node_usage(_RUN_A, "@0", 2)
    assert (usage["input_tokens"], usage["cost_usd"], usage["cost_unknown"]) == (60, 0.25, True)
    assert store.node_usage(_RUN_A, "@0", 3) == {}


def test_node_previews_extracts_bounded_text_shell_and_json_and_skips_state_and_large_blobs(
    open_backend_store: OpenStore,
    tmp_path: Path,
) -> None:
    """node_previews redacts structured secrets, survives bad UTF-8 surrogates, and skips state/null/stale/>16 KiB blobs."""
    store = open_backend_store(tmp_path / "w.sqlite3")
    store.reserve_run(_run())
    cases: list[tuple[str, str, WorkflowNodeState, object, bool]] = [
        ("@0", "agent", WorkflowNodeState.COMPLETED, "  hello " + "a" * 80, False),
        ("@1", "tool", WorkflowNodeState.COMPLETED, {"output": "shell stdout\n", "exit_code": 0}, False),
        ("@2", "turn", WorkflowNodeState.COMPLETED, {"id": 9007199254740993, "ok": True}, False),
        ("@3", "agent", WorkflowNodeState.COMPLETED, {"name": "PASSWORD", "value": "example-private-value"}, False),
        ("@4", "state", WorkflowNodeState.COMPLETED, "secret shared state", False),
        ("@5", "tool", WorkflowNodeState.COMPLETED, {"blob": "x" * 20_000}, False),
        ("@6", "agent", WorkflowNodeState.COMPLETED, None, False),
        ("@7", "agent", WorkflowNodeState.COMPLETED, {"text": "y" * (9 * 1024 * 1024)}, False),
        ("@8", "agent", WorkflowNodeState.COMPLETED, "stale text", True),
        ("@9", "agent", WorkflowNodeState.RUNNING, None, False),
        ("@10", "agent", WorkflowNodeState.COMPLETED, "surrogate \ud800 ok", False),
        ("@11", "agent", WorkflowNodeState.COMPLETED, "raw bad utf8 placeholder", False),
        ("@12", "agent", WorkflowNodeState.COMPLETED, "malformed json placeholder", False),
        (
            "@13",
            "tool",
            WorkflowNodeState.COMPLETED,
            {"output": '{"name": "PASSWORD", "value": "example-private-value"}', "exit_code": 0},
            False,
        ),
    ]
    for key, kind, state, result, stale in cases:
        store.put_node(_node(key=key, kind=kind, state=WorkflowNodeState.RUNNING, stale=stale), 0)
        if state is WorkflowNodeState.COMPLETED:
            store.settle_node(_RUN_A, key, 1, 0, state=state, result=result)
    with store.write_transaction(run_id=_RUN_A) as conn:
        # Only SQLite can hold invalid UTF-8 in a text column.
        if not store.is_postgres:
            conn.execute(
                "UPDATE workflow_nodes SET result_json = CAST(? AS TEXT) WHERE run_id = ? AND key = '@11'",
                (b'"\xed\xa0\x80raw"', _RUN_A),
            )
        conn.execute("UPDATE workflow_nodes SET result_json = '{bad' WHERE run_id = ? AND key = '@12'", (_RUN_A,))

    previews = store.node_previews(_RUN_A, max_chars=80)
    assert set(previews) == {"@0", "@1", "@2", "@3", "@10", "@11", "@13"}
    assert "example-private-value" not in previews["@13"]
    assert previews["@13"] == '{"name":"PASSWORD","value":"***redacted***"}'
    assert previews["@0"].startswith("hello ")
    assert len(previews["@0"]) <= 80
    assert previews["@1"] == "shell stdout"
    assert previews["@2"] == '{"id":9007199254740993,"ok":true}'
    assert "example-private-value" not in previews["@3"]
    assert previews["@3"] == '{"name":"PASSWORD","value":"***redacted***"}'
    assert previews["@10"] == "surrogate ? ok"
    assert previews["@10"].encode("utf-8")
    if not store.is_postgres:
        assert "\ufffd" in previews["@11"]
        assert previews["@11"].encode("utf-8")
        assert previews["@11"].endswith("raw")
    # Passing node_previews through graph_rows keeps structured secret masking intact.
    rows = {row["id"]: row for row in graph_rows(store.nodes(_RUN_A, light=True), {}, [], [], previews=previews).nodes}
    assert "example-private-value" not in rows["n4"]["preview"]
    assert rows["n4"]["preview"] == '{"name":"PASSWORD","value":"***redacted***"}'
    assert store.node_previews(_RUN_A, max_chars=0) == {}


def test_octet_length_fallback_registers_on_older_sqlite(
    open_store: OpenStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On SQLite < 3.43, connections register a Python octet_length fallback that handles None, bytes, and UTF-8."""
    assert store_module._octet_length(None) is None
    assert store_module._octet_length(b"abc") == 3
    assert store_module._octet_length("検査") == 6
    assert store_module._octet_length("\ud800") == 3

    monkeypatch.setattr(store_module, "_OCTET_LENGTH_VERSION", (99, 0, 0))
    store, _ = _store_with_node(open_store, tmp_path)
    store.settle_node(_RUN_A, "@0", 1, 0, state=WorkflowNodeState.COMPLETED, result="fallback ok")
    assert store.node_previews(_RUN_A) == {"@0": "fallback ok"}


def test_workflow_run_authority(open_store: OpenStore, tmp_path: Path) -> None:
    """A resumed workflow can tighten but not relax; a malformed row never becomes unrestricted."""
    path = tmp_path / "workflows.sqlite3"
    denials = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY, "plugin:charge"}))
    run = _run()
    scope = GitHubPRScope("github", run.owner_user_id, run.agent_name, run.room_id, run.thread_root_event_id, "1" * 64)
    store = open_store(path)
    store.reserve_run(replace(run, turn_restrictions=replace(denials, github_pr_scope=scope)))
    reopened = open_store(path)
    assert reopened.get_run(run.run_id).turn_restrictions == denials
    tightened = reopened.update_run(
        run.run_id,
        run.epoch,
        turn_restrictions=TurnRestrictions(frozenset({SCRIPT_CHECK_WRITE_CAPABILITY}), no_tools=True),
    )
    assert tightened.turn_restrictions == TurnRestrictions(
        denials.denied | {SCRIPT_CHECK_WRITE_CAPABILITY},
        no_tools=True,
    )
    assert open_store(path).get_run(run.run_id).turn_restrictions == tightened.turn_restrictions
    assert reopened.update_run(run.run_id, run.epoch, turn_restrictions=UNRESTRICTED) == tightened
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("UPDATE workflow_runs SET turn_restrictions_json = 'null'")
    assert reopened.get_run(run.run_id).turn_restrictions == _MALFORMED_TURN_RESTRICTIONS


def test_migration_adds_state_versions_without_changing_recorded_results(open_store: OpenStore, tmp_path: Path) -> None:
    """A v5 database retains state values and exact retry results, and its live rows start at version 1."""
    path = tmp_path / "workflow.sqlite3"
    with closing(WorkflowRunStore(path)) as legacy:
        original, _ = legacy.reserve_run(_run(description="Check samples", status_text="Checking"))
    old_read = {"found": True, "value": "earlier"}
    old_write = {"key": "phase", "saved": True}
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("ALTER TABLE workflow_state DROP COLUMN version")
        conn.execute("UPDATE workflow_schema SET version = 5")
        conn.execute("INSERT INTO workflow_state VALUES (?, ?, ?)", (_RUN_A, "phase", '"latest"'))
        conn.executemany(
            "INSERT INTO workflow_peer_calls VALUES (?, ?, ?)",
            [(_RUN_A, "old-read", json.dumps(old_read)), (_RUN_A, "old-write", json.dumps(old_write))],
        )

    store = open_store(path)
    assert _schema_version(path) == store_module.SCHEMA_VERSION
    assert store.get_run(_RUN_A) == original
    assert peers.get_state(store, _RUN_A, op_id="old-read", key="phase") == old_read
    assert peers.set_state(store, _RUN_A, op_id="old-write", key="phase", value="earlier") == old_write
    assert peers.get_state(store, _RUN_A, op_id="new-read", key="phase") == {
        "found": True,
        "value": "latest",
        "version": 1,
    }
    assert peers.set_state(store, _RUN_A, op_id="cas", key="phase", value="next", expected_version=1) == {
        "key": "phase",
        "saved": True,
        "version": 2,
    }
    assert peers.get_state(open_store(path), _RUN_A, op_id="reopen", key="phase") == {
        "found": True,
        "value": "next",
        "version": 2,
    }


@pytest.mark.parametrize("expected", [0, 1], ids=["create", "update"])
def test_shared_state_only_one_concurrent_writer_wins(
    open_backend_store: OpenStore,
    tmp_path: Path,
    expected: int,
) -> None:
    """Two writers of the same version cannot both win; retries keep both original outcomes."""
    store = open_backend_store(tmp_path / "workflow.sqlite3")
    store.reserve_run(_run())
    if expected == 1:
        assert peers.set_state(store, _RUN_A, op_id="seed", key="phase", value=None) == {
            "key": "phase",
            "saved": True,
            "version": 1,
        }
    before = peers.get_state(store, _RUN_A, op_id="before", key="phase")
    assert before == {"found": expected == 1, "value": None, "version": expected}
    barrier = threading.Barrier(2, timeout=5)

    def write(value: str) -> dict[str, object]:
        return peers.set_state(store, _RUN_A, op_id=value, key="phase", value=value, expected_version=expected)

    def contend(value: str) -> dict[str, object]:
        barrier.wait()
        return write(value)

    values = ("left", "right")
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = dict(zip(values, pool.map(contend, values), strict=True))
    (winner,) = (value for value, result in results.items() if result["saved"])
    (loser,) = (value for value in values if value != winner)
    assert results[winner] == {"key": "phase", "saved": True, "version": expected + 1}
    assert results[loser] == {
        "key": "phase",
        "saved": False,
        "conflict": True,
        "version": expected + 1,
    }
    assert peers.get_state(store, _RUN_A, op_id="all") == {"phase": winner}

    new_version = expected + 2
    assert peers.set_state(store, _RUN_A, op_id="advance", key="phase", value="latest") == {
        "key": "phase",
        "saved": True,
        "version": new_version,
    }
    assert write(winner) == results[winner]
    assert write(loser) == results[loser]
    assert peers.get_state(store, _RUN_A, op_id="before", key="phase") == before
    assert peers.get_state(store, _RUN_A, op_id="fresh", key="phase") == {
        "found": True,
        "value": "latest",
        "version": new_version,
    }


@pytest.mark.parametrize("op", ["set", "set_versioned"])
def test_script_state_receipts_distinguish_edited_requests(
    open_backend_store: OpenStore,
    tmp_path: Path,
    op: str,
) -> None:
    """Edited versioned requests do not adopt legacy orphan receipts."""
    store = open_backend_store(tmp_path / "workflow.sqlite3")
    run, _ = store.reserve_run(_run())
    call: dict[str, object] = {"op": op, "key": "phase", "value": "ready", "expected_version": 0}
    with store.write_transaction(run_id=run.run_id) as conn:
        conn.execute(
            "INSERT INTO workflow_peer_calls VALUES (?, ?, ?)",
            (run.run_id, "@0:1:earlier", '{"saved":false}'),
        )
    node = store.put_node(
        _node(kind="state", request=call, digest=node_digest("state", call), state=WorkflowNodeState.COMPLETED),
        run.epoch,
        prepare=peers.prepare_script_peer,
    )
    assert node.result == {"key": "phase", "saved": True, "version": 1}
    assert peers.all_state(store, run.run_id) == {"phase": "ready"}


def test_script_set_versioned_requires_expected_version(open_store: OpenStore, tmp_path: Path) -> None:
    """A versioned write without a precondition must not turn into an unconditional write."""
    store = open_store(tmp_path / "workflow.sqlite3")
    run, _ = store.reserve_run(_run())
    args: dict[str, object] = {"op": "set_versioned", "key": "phase", "value": "draft"}
    node = store.put_node(_node(kind="state", request=args), run.epoch, prepare=peers.prepare_script_peer)
    assert node.error == {"kind": "failed", "message": "expected_version is required for set_versioned."}
    assert peers.all_state(store, _RUN_A) == {}


@pytest.mark.parametrize("expected_version", [True, False, -1, 1.0, "1"])
def test_shared_state_rejects_invalid_versions(open_store: OpenStore, tmp_path: Path, expected_version: int) -> None:
    """Invalid input does not write state or consume the operation ID."""
    store = open_store(tmp_path / "workflow.sqlite3")
    store.reserve_run(_run())
    with pytest.raises(WorkflowRunStoreError, match="non-negative integer"):
        peers.set_state(store, _RUN_A, op_id="attempt", key="phase", value="invalid", expected_version=expected_version)
    with store.read_connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM workflow_state").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM workflow_peer_calls").fetchone()[0] == 0


def test_get_pinned_source(open_backend_store: OpenStore, tmp_path: Path) -> None:
    """Find an earlier snapshot by attempt or hash, scoped to the run and saved name."""
    store = open_backend_store(tmp_path / "workflow.sqlite3")
    store.reserve_run(_run())
    v1, v2 = (b"# \xe9\x00", "sha1"), (b"# newer", "sha2")
    store.put_source(_RUN_A, 1, 0, "sub", *v1)
    store.put_source(_RUN_A, 3, 0, "sub", *v2)

    assert store.get_pinned_source(_RUN_A, "sub", up_to_attempt=0) is None
    assert store.get_pinned_source(_RUN_A, "sub", up_to_attempt=2) == v1
    assert store.get_pinned_source(_RUN_A, "sub", up_to_attempt=4) == v2
    assert store.get_pinned_source(_RUN_A, "sub", up_to_attempt=4, sha256="sha1") == v1
    assert store.get_pinned_source(_RUN_A, "sub", up_to_attempt=4, sha256="missing") is None
    assert store.get_pinned_source(_RUN_A, "other", up_to_attempt=4, sha256="sha1") is None
    assert store.get_pinned_source(_RUN_B, "sub", up_to_attempt=4) is None


def test_worker_sources_questions_and_nested_usage(open_backend_store: OpenStore, tmp_path: Path) -> None:
    """Snapshots, lookup projections and large counters round-trip through the real store."""
    store = open_backend_store(tmp_path / "workflow.sqlite3")
    large = 2**40
    run, _ = store.reserve_run(_run(epoch=large, attempt=large, owner="root"))
    child, _ = store.reserve_run(_run(_RUN_B, parent_run_id=run.run_id, owner="nested:child"))
    source = "# 雪\0".encode()
    assert store.put_source(run.run_id, large, large, "é.py", source, "digest") == (source, "digest")
    assert store.put_source(run.run_id, large, large, "é.py", b"later", "changed") == (source, "digest")
    assert store.get_source(run.run_id, large, "é.py") == (source, "digest")
    assert store.get_source(child.run_id, large, "é.py") is None
    worker = partial(store.admit_run_worker, run.run_id, "worker", large, owner_scope="scope", resource_profile=None)
    assert worker(workspace_root="/unused", sandbox_json=None, commit=False) is None
    admitted = worker(workspace_root="/first", sandbox_json='{"readonly":true}')
    assert admitted is not None
    assert admitted.workspace_root == "/first"
    assert worker(workspace_root="/second", sandbox_json=None) == admitted
    assert worker(workspace_root="/unused", sandbox_json=None, commit=False) == admitted
    assert store.add_usage(run.run_id, "@0", large, "sub:call", large, {"cost_usd": 1.25}, epoch=large)
    assert store.add_usage(child.run_id, "@0", 1, 1, 1, {"cost_usd": 0.25})
    assert store.invocation_cost(run.run_id, "root") == InvocationCost(1.5, False)

    question = store.put_node(
        _node(kind="ask", attempt=large, generation=large, state=WorkflowNodeState.WAITING, request={"text": "When?"}),
        large,
    )
    assert store.unposted_questions(run.run_id) == [question]
    assert store.update_node(run.run_id, question.key, large, large, links={"event_id": "$card"})
    assert store.unposted_questions(run.run_id) == []
    assert store.update_node(run.run_id, question.key, large, large, links={"other": "link"})
    assert store.unposted_questions(run.run_id) == [replace(question, links={"other": "link"})]
    assert store.settle_node(
        run.run_id,
        question.key,
        large,
        large,
        state=WorkflowNodeState.COMPLETED,
        links={"event_id": "$answer"},
    )
    assert _saved(store).links == {"other": "link", "event_id": "$answer"}
    assert store.unposted_questions(run.run_id) == []
    replacement = store.put_node(replace(question, generation=large + 1, kind="agent"), large)
    assert store.unposted_questions(run.run_id) == []
    assert _saved(store) == replacement


def test_peer_routing_receipts_and_session_turns(  # noqa: PLR0915 - peer routing lifecycle
    open_backend_store: OpenStore,
    tmp_path: Path,
) -> None:
    """Frozen broadcast, self filtering, durable turn cursors, delivery and graph projections agree across stores."""
    store, other = (open_backend_store(tmp_path / "workflow.sqlite3") for _ in range(2))
    run, _ = store.reserve_run(_run(attempt=1))
    source = store.put_node(_node("@0", kind="agent", name="alice"), 0)
    session = store.put_node(_node("@1", kind="session", name="bob", state=WorkflowNodeState.COMPLETED), 0)
    prior = store.put_node(_node("@2", kind="turn", session_key=session.key), 0)
    store.put_node(_node("@3", kind="agent", name="sealed", request={"mount_dir": "scope"}), 0)
    alice = peers.NodeRef(source.key, source.generation, "alice")
    bob = peers.NodeRef(prior.key, prior.generation, "bob", session.key)
    send = partial(peers.send, store, run.run_id)
    assert send(op_id="held", sender=alice, to="late", text="one day")["held"] is True
    assert send(op_id="broadcast", sender=alice, to="*", text="hello") == {"delivered": 1, "held": False}
    assert send(op_id="broadcast", sender=alice, to="*", text="ignored retry")["delivered"] == 1
    with pytest.raises(peers.PeerUnreachableError, match="sandboxed"):
        send(op_id="sealed", sender=alice, to="sealed", text="never")
    late = store.put_node(_node("@4", kind="agent", name="late"), 0)
    assert peers.list_peers(other, run.run_id)[1] == {
        "id": "n2",
        "name": "bob",
        "status": "queued",
        "label": "",
        "session": True,
    }
    assert prior.request.get("effective_message") is None
    with peers.peek_unread(other, run.run_id, bob, ("bob", "*")) as rows:
        assert [(seq, item["text"]) for seq, item in rows] == [(2, "hello")]
    peers.ack_unread(other, run.run_id, bob, [2])
    peers.ack_unread(other, run.run_id, bob, [1])  # Never rewind the cursor.
    assert send(op_id="from-last-turn", sender=bob, to="bob", text="self") == {"delivered": 0, "held": True}
    assert send(op_id="new", sender=alice, to="bob", text="between turns")["delivered"] == 1
    with other.write_transaction(run_id=run.run_id) as conn:
        assert store_module.withdraw_unread(conn, run.run_id, late.key, 1) == 0
    send(op_id="to-withdraw", sender=alice, to="bob", text="never seen")
    send(op_id="to-withdraw-too", sender=alice, to="late", text="never seen")
    # Acknowledge only the delivered prefix and leave the original broadcast intact.
    peers.ack_unread(other, run.run_id, bob, [4])
    with other.write_transaction(run_id=run.run_id) as conn:
        assert store_module.withdraw_unread(conn, run.run_id, alice.key, 1) == 2
    send(op_id="after", sender=alice, to="bob", text="雪\0later")
    turn = other.put_node(
        _node("@9", kind="turn", request={"message": "second"}, session_key=session.key),
        0,
        prepare=partial(peers.session_turn_message, session=session, prev_turn=prior, prefix=""),
    )
    assert turn.request["effective_message"] == "Messages received since your last turn:\nalice: 雪\0later\n\nsecond"
    send(op_id="after-replay", sender=alice, to="bob", text="next read")
    assert store.get_node(run.run_id, "@9") == turn
    reader = peers.NodeRef("@9", 1, "bob", session.key)
    fresh = peers.read_call(other, run.run_id, op_id="read", reader=reader, names=("bob", "*"))
    assert fresh is not None
    assert [m["text"] for m in fresh["messages"]] == ["next read"]
    assert peers.read_call(store, run.run_id, op_id="read", reader=reader, names=("bob", "*")) == fresh
    assert peers.read_call(store, run.run_id, op_id="poll", reader=reader, names=("bob",), record_empty=False) is None
    current = other.nodes(run.run_id, light=True)
    assert peers.message_edges(other, run.run_id, current) == [("n1", "n2", 4), ("n1", "n5", 1)]
    messages, omitted = peers.visible_messages_with_omitted(other, run.run_id, current, limit=2)
    assert [m["text"] for m in messages] == ["雪\0later", "next read"]
    assert omitted == 4
    assert peers.visible_messages_with_omitted(other, run.run_id, current, limit=0) == ([], 6)
    assert len(peers.all_messages(other, run.run_id)) == 8
    store.put_node(replace(source, kind="group", generation=2), 0)
    assert send(op_id="renamed", sender=bob, to="alice", text="held now")["held"] is True
    assert peers.message_edges(other, run.run_id, other.nodes(run.run_id)) == []


@pytest.mark.parametrize("to", ["refused", "*", "idle"])
def test_failed_session_is_not_a_peer_recipient(open_backend_store: OpenStore, tmp_path: Path, to: str) -> None:
    """A failed spawn stays visible as failed but never receives a message, unlike a registered idle session."""
    store = open_backend_store(tmp_path / "workflow.sqlite3")
    run, _ = store.reserve_run(_run(attempt=1))
    refused = store.put_node(_node("@0", kind="session", name="refused", state=WorkflowNodeState.FAILED), 0)
    store.put_node(_node("@1", kind="session", name="idle", state=WorkflowNodeState.COMPLETED), 0)
    send = partial(peers.send, store, run.run_id, op_id="send", sender=peers.NodeRef("script", 1, "script"))
    if to == "refused":
        with pytest.raises(peers.PeerUnreachableError, match="will not read this"):
            send(to=to, text="hello")
    else:
        assert send(to=to, text="hello") == {"delivered": 1, "held": False}
    assert [(peer["name"], peer["status"]) for peer in peers.list_peers(store, run.run_id)] == [
        ("refused", "failed"),
        ("idle", "idle"),
    ]
    assert store.get_node(run.run_id, refused.key) == refused


def test_peer_messages_and_state_respect_exact_utf8_limits(open_backend_store: OpenStore, tmp_path: Path) -> None:
    """One MiB is a byte limit, not a character limit; BYTEA-backed peer text preserves NULs."""
    store, _ = _store_with_node(open_backend_store, tmp_path)
    text = "界" * (peers.MAX_PEER_BYTES // 3) + "\0"
    sender = peers.NodeRef("@0", 1, "alice")
    send = partial(peers.send, store, _RUN_A, sender=sender, to="script")
    assert send(op_id="edge", text=text)["delivered"] == 1
    with pytest.raises(peers.PeerTooLargeError, match="1 MiB"):
        send(op_id="over", text=text + "a")
    with peers.peek_unread(store, _RUN_A, peers.NodeRef("script", 1, "script"), ("script",)) as inbox:
        assert next(inbox)[1]["text"] == text
    assert [row["text"] for row in peers.all_messages(store, _RUN_A)] == [text]
    for i in range(3):
        assert send(op_id=f"preview-{i}", text=f"{i} {text[:-2]}")["delivered"] == 1
    previews, omitted = peers.visible_messages_with_omitted(store, _RUN_A, store.nodes(_RUN_A), limit=2)
    assert omitted == 2
    assert [preview["text"][0] for preview in previews] == ["1", "2"]
    assert all(len(preview["text"]) <= 200 for preview in previews)
    value = "a" * (peers.MAX_PEER_BYTES - 2)  # Quotes are also counted in the JSON representation.
    assert peers.set_state(store, _RUN_A, op_id="fits", key="雪", value=value)["saved"] is True
    with pytest.raises(peers.PeerTooLargeError, match="1 MiB"):
        peers.set_state(store, _RUN_A, op_id="too-large", key="雪", value=value + "x")
    assert peers.get_state(store, _RUN_A, op_id="read", key="雪") == {"found": True, "value": value, "version": 1}


def test_concurrent_peer_receipts_and_node_updates_are_serialized(
    open_backend_store: OpenStore,
    tmp_path: Path,
) -> None:
    """Updates in the same run contend across store instances without losing generations or message sequences."""
    first, second = (open_backend_store(tmp_path / "workflow.sqlite3") for _ in range(2))
    run, _ = first.reserve_run(_run(attempt=1))
    prior = first.put_node(_node(), 0)
    barrier = threading.Barrier(8, timeout=10)

    def contend(i: int) -> bool:
        store = first if i % 2 else second
        barrier.wait()
        peers.send(
            store,
            run.run_id,
            op_id=f"send:{i // 2}",
            sender=peers.NodeRef("@0", 1, "alice"),
            to="script",
            text="one",
        )
        try:
            store.put_node(replace(prior, generation=2, label=str(i)), run.epoch)
        except WorkflowRunConflictError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=8) as pool:
        winners = [i for i, won in enumerate(pool.map(contend, range(8))) if won]
    assert len(winners) == 1
    assert _saved(first).label == str(winners[0])
    assert [m["seq"] for m in peers.all_messages(second, run.run_id)] == [1, 2, 3, 4]


@pytest.mark.parametrize(
    ("kind", "state", "attempt", "protected", "links", "can_offer"),
    [
        ("inbox", "waiting", 2, NodeProtection.NONE, {}, False),
        ("inbox", "waiting", 1, NodeProtection.RECOVERING, {}, False),
        ("inbox", "waiting", 1, NodeProtection.NONE, {}, True),
        ("inbox", "queued", 1, NodeProtection.NONE, {}, False),
        ("ask", "waiting", 1, NodeProtection.RECOVERING, {}, False),
        ("ask", "waiting", 1, NodeProtection.NONE, {"event_id": "$posted"}, True),
        ("ask", "queued", 1, NodeProtection.NONE, {"event_id": "$posted"}, False),
        ("ask", "queued", 1, NodeProtection.NONE, {}, True),
        ("sleep", "waiting", 2, NodeProtection.NONE, {}, False),
        ("sleep", "waiting", 1, NodeProtection.SEALED, {}, False),
        ("sleep", "waiting", 1, NodeProtection.NONE, {}, True),
        ("sleep", "queued", 1, NodeProtection.NONE, {"wake_at": "2000-01-01T00:00:00Z"}, True),
        ("tool", "running", 1, NodeProtection.NONE, {}, False),
    ],
)
def test_offer_waits_for_inbox_that_still_has_to_join(
    open_backend_store: OpenStore,
    tmp_path: Path,
    kind: str,
    state: str,
    attempt: int,
    protected: NodeProtection,
    links: dict[str, str],
    *,
    can_offer: bool,
) -> None:
    """A prior passive orphan without a recovery obligation has no caller and cannot block a cut or the clock."""
    store = open_backend_store(tmp_path / "workflow-runs.sqlite3")
    store.reserve_run(_run())
    run = set_run(store, _RUN_A, state=WorkflowRunState.RUNNING, attempt=2)
    wait = _node(
        kind=kind,
        attempt=attempt,
        protected=protected,
        state=WorkflowNodeState(state),
        links=links,
        waiting_on="peer" if kind == "inbox" else None,
        wire_digest="wire-v1:node",
    )
    store.put_node(wait, run.epoch)
    proposal = store.propose_amendment(
        run.run_id,
        Amendment("proposal", run.epoch, run.owner_user_id, "edit", run.source_digest, "candidate-digest"),
        "def main(args): return None",
        available=True,
    )
    offered = store.decide_amendment(run, proposal.id, "validating", lambda: None)
    assert offered == (None if not can_offer else ("def main(args): return None", []))
    counted_by_clock = not can_offer and (kind, state) != ("inbox", "waiting")
    assert store.node_states(run.run_id, run.attempt) == ({wait.state} if counted_by_clock else frozenset())
    [saved] = store.nodes(run.run_id)
    assert (saved.state, saved.protected, saved.links) == (wait.state, protected, links)


@pytest.mark.parametrize("status", ["rejected", "interrupted", "applied"])
def test_only_the_offered_cut_changes_protection(
    open_backend_store: OpenStore,
    tmp_path: Path,
    status: str,
) -> None:
    """A decision restores only pre-offer protection or retains exactly the offered seal across reopening."""
    path = tmp_path / "workflow-runs.sqlite3"
    store = open_backend_store(path)
    store.reserve_run(_run())
    run = set_run(store, _RUN_A, state=WorkflowRunState.RUNNING, attempt=1)
    protections = [NodeProtection.SEALED, NodeProtection.RECOVERING, NodeProtection.NONE]
    for i, protection in enumerate(protections):
        store.put_node(
            _node(f"@{i}", state=WorkflowNodeState.COMPLETED, protected=protection, wire_digest="wire-v1:test"),
            run.epoch,
        )
    proposal = store.propose_amendment(
        run.run_id,
        Amendment("proposal", run.epoch, run.owner_user_id, "edit", run.source_digest, "candidate-digest"),
        "def main(args): return None",
        available=True,
    )
    offer = store.decide_amendment(run, proposal.id, "validating", lambda: None)
    assert offer is not None
    source, cut = offer
    assert source.startswith("def main")
    assert [row.protected for row in cut] == protections
    assert [row.protected for row in store.nodes(run.run_id)] == [NodeProtection.SEALED] * 3
    store.put_node(_node("@3", state=WorkflowNodeState.COMPLETED, wire_digest="wire-v1:late"), run.epoch)

    if status == "interrupted":
        store.close()  # The process lost the offer and its transient Prefix.
        store = open_backend_store(path)
        store.update_run(run.run_id, run.epoch, state=WorkflowRunState.STARTING)
    else:
        for _ in range(2):
            store.decide_amendment(run, proposal.id, status, lambda: None, offered=cut)
    [decision] = store.amendments(run.run_id)
    expected = protections if status == "rejected" else [NodeProtection.SEALED] * 3
    assert [row.protected for row in store.nodes(run.run_id)] == [*expected, NodeProtection.NONE]
    assert decision.status == ("applied" if status == "applied" else "rejected")
    assert (store.get_run(run.run_id).revision == proposal.id) == (status == "applied")
    if status == "interrupted":
        assert "resubmit" in (decision.detail or "")


@pytest.mark.parametrize("workflow_database", ["postgres"], indirect=True)
def test_transfer_retry_admits_again_after_rollback(
    open_backend_store: OpenStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rolled-back transaction does not win the shutdown order on a later PostgreSQL retry."""
    store = open_backend_store(tmp_path / "workflow-runs.sqlite3")
    store.reserve_run(_run())
    run = set_run(store, _RUN_A, state=WorkflowRunState.RUNNING, attempt=1)
    proposal = store.propose_amendment(
        run.run_id,
        Amendment("proposal", run.epoch, run.owner_user_id, "edit", run.source_digest, "candidate-digest"),
        "def main(args): return None",
        available=True,
    )
    store.decide_amendment(run, proposal.id, "validating", lambda: None)
    write = store_module._write_run
    shutdown = threading.Event()
    admissions: list[bool] = []

    def admit() -> None:
        admissions.append(shutdown.is_set())
        if shutdown.is_set():
            msg = "shutdown"
            raise SupersededAttemptError(msg)

    def roll_back(connection: WorkflowConnection, run: WorkflowRun, changes: dict[str, object]) -> WorkflowRun:
        write(connection, run, changes)
        shutdown.set()
        raise SerializationFailure

    monkeypatch.setattr(store_module, "_write_run", roll_back)
    with pytest.raises(SupersededAttemptError, match="shutdown"):
        store.decide_amendment(run, proposal.id, "applied", admit)
    assert admissions == [False, True]
    assert store.get_run(run.run_id).revision is None
    [decision] = store.amendments(run.run_id)
    assert decision.status == "validating"


@pytest.mark.parametrize("outcome", ["applied", "rejected", "overtaken", "interrupted"])
def test_workflow_control_decision_is_pending_until_handoff(
    open_backend_store: OpenStore,
    tmp_path: Path,
    outcome: str,
) -> None:
    """Keep only the actual decision, including across a restart and the retention pass."""
    path = tmp_path / "feedback.sqlite3"
    store = open_backend_store(path)
    store.reserve_run(_run())
    run = set_run(store, _RUN_A, state=WorkflowRunState.RUNNING, attempt=1)
    proposal = Amendment("owner:proposal", run.epoch, run.owner_user_id, "private reason", "old", "new", silent=True)
    store.propose_amendment(run.run_id, proposal, "replacement source", available=True)
    assert store.pending_control_decisions() == []
    if outcome != "overtaken":
        assert store.decide_amendment(run, proposal.id, "validating", lambda: None) == ("replacement source", [])
    assert store.pending_control_decisions() == []
    if outcome == "interrupted":
        store.close()
        store = open_backend_store(path)
        run = store.update_run(run.run_id, run.epoch, state=WorkflowRunState.STARTING)
    elif outcome != "overtaken":
        assert store.decide_amendment(run, proposal.id, outcome, lambda: None) == outcome
    store.update_run(run.run_id, run.epoch, state=WorkflowRunState.COMPLETED, finished_at="2026-12-19T00:00:00Z")
    store.close()

    store = open_backend_store(path)
    [decision] = store.pending_control_decisions()
    expected = "rejected" if outcome == "interrupted" else outcome
    assert (decision.run_id, decision.op_id, decision.outcome, decision.silent) == (
        run.run_id,
        proposal.id,
        expected,
        True,
    )
    assert decision.node_seq is None
    assert "private reason" not in repr(decision)
    assert store.prune("2026-12-20T00:00:00Z") == 0
    store.retire_control_decision(decision)
    assert store.pending_control_decisions() == []
    assert store.prune("2026-12-20T00:00:00Z") == 1
