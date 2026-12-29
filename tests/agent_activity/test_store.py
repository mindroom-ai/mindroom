"""Activity durability, writer isolation, and the payload that may reach SQLite."""

from __future__ import annotations

import asyncio
import sqlite3
import stat
import threading
from contextlib import closing
from typing import TYPE_CHECKING, Any

import pytest

from mindroom.agent_activity import recorder as recorder_module
from mindroom.agent_activity import store as store_module
from mindroom.agent_activity.classify import action_id, category_for
from mindroom.agent_activity.models import AUTOMATION_RUN_FALLBACK_MS, RETENTION_MS, now_ms
from mindroom.agent_activity.recorder import (
    ActivityContext,
    AgentActivityRecorder,
    activity_enabled,
    record_activity,
    settle_activity,
)
from mindroom.agent_activity.store import ActivityStore
from mindroom.config.main import Config
from tests.agent_activity.helpers import ALIAS, ALICE, ROOM, action, recording
from tests.runtime_fixture_helpers import test_runtime_paths as runtime_paths_for

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mindroom.agent_activity.models import ActivityRecord, ActivitySettlement


@pytest.mark.parametrize("name", ["smtp_send_email", "aws_ses_send_email", "resend_send_email"])
def test_native_email_sends_are_external_writes(name: str) -> None:
    """The external-write filter includes built-in email sends across providers."""
    assert category_for("tool", name) == "external_write"


@pytest.mark.asyncio
async def test_upsert_keeps_initial_timestamp_identity_and_first_terminal_outcome(tmp_path: Path) -> None:
    """A replay, stale update, or unrelated room cannot rewrite who did what and when."""
    store = ActivityStore(tmp_path / "actions.sqlite")
    await asyncio.to_thread(store.initialize)
    start = now_ms() - 10_000
    initial = action("id", timestamp=start, status="running", summary="started")
    await asyncio.to_thread(store.write, [initial])
    await asyncio.to_thread(
        store.write,
        [
            action("id", timestamp=start + 10, room_id="!other:localhost"),
            action("id", timestamp=start - 1, status="running", summary="outdated"),
        ],
    )
    assert await store.read("1", (), 10) == [initial]
    await asyncio.to_thread(
        store.write,
        [
            action("id", timestamp=start + 50, status="approved", summary="finished"),
            action("id", timestamp=start + 100, status="running"),
            action("id", timestamp=start + 101, status="denied"),
        ],
    )
    [saved] = await store.read("1", (), 10)
    assert (saved.timestamp_ms, saved.updated_at_ms, saved.detail.status, saved.detail.summary) == (
        start,
        start + 50,
        "approved",
        "finished",
    )
    assert action_id("approval", "a:b", "c") != action_id("approval", "a", "b:c")
    assert action_id("approval", "a") != action_id("tool", "a")
    assert action_id("tool", " /ü?%").split(":")[1].isalnum()


@pytest.mark.asyncio
async def test_retention_clamps_reads_before_pruning_and_prunes_in_transactions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Expired actions are hidden immediately, and maintenance never deletes more than a chunk per commit."""
    store = ActivityStore(tmp_path / "actions.sqlite", prune_batch=2, max_rows=3)
    clock = now_ms()
    monkeypatch.setattr(store_module, "now_ms", lambda: clock)
    await asyncio.to_thread(store.initialize)
    for index in range(3):
        await asyncio.to_thread(store.write, [action(str(index), timestamp=clock - RETENTION_MS + index)])
    clock += 100
    assert not await store.read("1", (), 10)
    with closing(sqlite3.connect(store.path)) as db:
        assert db.execute("SELECT count(*) FROM agent_actions").fetchone()[0] == 3
    statements: list[str] = []
    writer = ActivityStore._writer

    def traced(self: ActivityStore) -> sqlite3.Connection:
        db = writer(self)
        db.set_trace_callback(statements.append)
        return db

    monkeypatch.setattr(ActivityStore, "_writer", traced)
    fresh = [action(f"fresh-{index}", timestamp=clock + index) for index in range(8)]
    await asyncio.to_thread(store.write, fresh)
    await asyncio.to_thread(store.prune)
    assert await store.read("1", (), 10) == fresh[-1:-4:-1]
    deletes = [sql for sql in statements if sql.startswith("DELETE")]
    assert len(deletes) == 5  # 3 expired and 5 over cap, at most two per transaction.
    assert all("LIMIT 2" in sql or "LIMIT 1" in sql for sql in deletes)
    assert statements.count("COMMIT") == len(deletes) + 2  # Initial batch and automation expiry.


@pytest.mark.asyncio
async def test_cancelled_start_drains_initialization_without_publishing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation cannot release the primary while SQLite startup still owns the writer."""
    paths = runtime_paths_for(tmp_path)
    recorder = AgentActivityRecorder(paths.storage_root)
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    finished = threading.Event()
    initialize = ActivityStore.initialize

    def blocked(store: ActivityStore) -> dict[str, tuple[str, str, bool]]:
        loop.call_soon_threadsafe(started.set)
        assert release.wait(5)
        try:
            return initialize(store)
        finally:
            finished.set()

    monkeypatch.setattr(ActivityStore, "initialize", blocked)
    start = asyncio.create_task(recorder.start())
    try:
        await asyncio.wait_for(started.wait(), 5)
        start.cancel()
        await asyncio.sleep(0)
        assert not start.done()
        assert not activity_enabled(paths)
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await start
    assert finished.is_set()
    assert not activity_enabled(paths)


@pytest.mark.asyncio
async def test_prune_does_not_expire_an_automation_with_a_queued_settlement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Maintenance between writer batches must not beat a settlement already accepted into the queue."""
    paths = runtime_paths_for(tmp_path)
    recorder = AgentActivityRecorder(paths.storage_root)
    recorder.store = ActivityStore(recorder.store.path, prune_batch=1)
    monkeypatch.setattr(recorder_module, "_BATCH_SIZE", 1)
    automation_id = action_id("automation", "$prompt")
    await recorder.start()
    try:
        recorder.enqueue(
            action(
                "prompt",
                action_id=automation_id,
                source_kind="automation",
                timestamp=now_ms() - AUTOMATION_RUN_FALLBACK_MS - 1000,
                status="running",
            ),
        )
        settle_activity(paths, "automation", ("$prompt",), "completed", "Automation run")
    finally:
        await recorder.stop()
    [row] = await recorder.store.read("action_id = ?", (automation_id,), 1)
    assert row.detail.status == "completed"


@pytest.mark.asyncio
async def test_stop_does_not_hang_when_writer_dies_with_a_full_queue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dead consumer cannot free space for the shutdown sentinel."""
    recorder = AgentActivityRecorder(tmp_path, max_pending=1)
    release_writer = asyncio.Event()

    async def crash() -> None:
        await release_writer.wait()
        msg = "writer exited unexpectedly"
        raise RuntimeError(msg)

    monkeypatch.setattr(recorder, "_run", crash)
    await recorder.start()
    recorder.enqueue(action("pending"))
    stop = asyncio.create_task(recorder.stop())
    release_writer.set()
    with pytest.raises(RuntimeError, match="writer exited unexpectedly"):
        await asyncio.wait_for(stop, 2)


@pytest.mark.asyncio
async def test_writer_defers_pruning_until_enough_rows_have_accumulated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Several small batches share maintenance rather than counting the table on every write."""
    recorder = AgentActivityRecorder(tmp_path)
    recorder.store = ActivityStore(recorder.store.path, max_rows=1, prune_batch=3)
    write = ActivityStore.write
    loop = asyncio.get_running_loop()
    written = asyncio.Event()

    def observed(self: ActivityStore, records: Sequence[ActivityRecord | ActivitySettlement]) -> None:
        write(self, records)
        loop.call_soon_threadsafe(written.set)

    monkeypatch.setattr(ActivityStore, "write", observed)
    stamp = now_ms()
    rows = [action(f"batch-{index}", timestamp=stamp + index) for index in range(3)]
    await recorder.start()
    try:
        for row in rows[:2]:
            recorder.enqueue(row)
            await asyncio.wait_for(written.wait(), 2)
            written.clear()
        assert await recorder.store.read("1", (), 3) == [rows[1], rows[0]]
        recorder.enqueue(rows[2])
    finally:
        await recorder.stop()
    assert await recorder.store.read("1", (), 3) == rows[2:]


@pytest.mark.asyncio
async def test_wal_writer_never_blocks_producers_or_readers_and_drains(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lock the database writer while exercising both the independent read snapshot and bounded queue."""
    recorder = AgentActivityRecorder(tmp_path, max_pending=2)
    await recorder.start()
    store = recorder.store
    started = threading.Event()
    write = ActivityStore.write

    def observed(self: ActivityStore, records: Sequence[ActivityRecord | ActivitySettlement]) -> None:
        started.set()
        write(self, records)

    initial = action("before")
    await asyncio.to_thread(store.write, [initial])
    monkeypatch.setattr(ActivityStore, "write", observed)
    try:
        with closing(store._writer()) as db:
            assert stat.S_IMODE(store.path.stat().st_mode) == 0o600
            assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
            assert db.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
            db.execute("BEGIN IMMEDIATE")
            recorder.enqueue(action("waiting-for-lock"))
            assert await asyncio.to_thread(started.wait, 2)
            recorder.enqueue(action("queued-1"))
            recorder.enqueue(action("queued-2"))
            recorder.enqueue(action("dropped"))
            assert recorder.dropped == 1
            assert await asyncio.wait_for(store.read("1", (), 10), 2) == [initial]
            db.rollback()
    finally:
        await recorder.stop()
    assert len(await store.read("1", (), 10)) == 4
    assert await store.read("action_id = ?", (action_id("tool", "dropped"),), 1) == []


def test_initialize_searches_the_partial_index_for_both_approval_cleanups(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check the plans for the real restart SQL, not a duplicate of its predicates."""
    store = ActivityStore(tmp_path / "actions.sqlite")
    connect = sqlite3.connect
    plans: list[str] = []

    def trace(sql: str) -> None:
        if sql.lstrip().startswith("UPDATE agent_actions") and "source_kind = 'approval'" in sql:
            with closing(connect(store.path)) as db:
                plans.extend(row[3] for row in db.execute(f"EXPLAIN QUERY PLAN {sql}"))

    def connect_with_trace(*args: Any, **kwargs: Any) -> sqlite3.Connection:  # noqa: ANN401
        db = connect(*args, **kwargs)
        db.set_trace_callback(trace)
        return db

    monkeypatch.setattr(sqlite3, "connect", connect_with_trace)
    store.initialize()
    assert len(plans) == 2
    assert all("SEARCH agent_actions USING INDEX idx_agent_actions_approval_cleanup" in plan for plan in plans)


@pytest.mark.asyncio
async def test_initialize_clears_legacy_approval_argument_previews(tmp_path: Path) -> None:
    """Restarting a preview-writing build's index must not leave the old previews queryable."""
    store = ActivityStore(tmp_path / "actions.sqlite")
    await asyncio.to_thread(store.initialize)
    legacy = action("legacy", source_kind="approval", category="approval", redacted_args_preview="private approval")
    await asyncio.to_thread(store.write, [legacy])
    assert await store.read("redacted_args_preview IS NOT NULL", (), 2) == [legacy]
    await asyncio.to_thread(store.initialize)
    [saved] = await store.read("1", (), 2)
    assert saved.detail == legacy.detail.model_copy(update={"redacted_args_preview": None})
    assert not await store.read("redacted_args_preview IS NOT NULL", (), 2)


@pytest.mark.asyncio
async def test_persist_only_bounded_redacted_previews_and_canonical_requester(tmp_path: Path) -> None:
    """Tool credentials, oversized strings, and arbitrary metadata never enter the index."""
    paths = runtime_paths_for(tmp_path)
    config = Config.model_validate(
        {
            "agents": {"helper": {"display_name": "Helper", "private": {"per": "user"}}},
            "authorization": {"aliases": {ALICE: [ALIAS]}},
        },
    )
    async with recording(paths.storage_root) as recorder:
        record_activity(
            config,
            paths,
            ActivityContext("helper", ALIAS, ROOM),
            "tool",
            ("sample",),
            "failed",
            "Authorization: Bearer fixture-token " + "x" * 200_000,
            tool_name="run",
            error="api_key=fixture-error\n" + "y" * 200_000,
            raw_status="arbitrary-" + "z" * 200_000,
        )
    [saved] = await recorder.store.read("1", (), 2)
    detail = saved.detail
    assert saved.agent_scope == "private"
    assert detail.requester_user_id == ALICE
    assert detail.metadata == {}
    assert len(detail.summary) <= 240
    assert detail.redacted_args_preview is None
    assert detail.redacted_result_preview is None
    assert detail.redacted_error_preview
    assert len(detail.redacted_error_preview) <= 2048
    serialized = detail.model_dump_json()
    for secret in ("fixture-token", "fixture-error"):
        assert secret not in serialized
        assert secret.encode() not in recorder.store.path.read_bytes()
