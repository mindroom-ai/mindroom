"""Local schedule telemetry reduces all observations of one trigger to a durable status."""

from __future__ import annotations

import asyncio
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime, timedelta, timezone
from stat import S_IMODE
from threading import Event
from typing import TYPE_CHECKING

import pytest
from structlog.testing import capture_logs

from mindroom.scheduling.run_telemetry import (
    ScheduledReplyEnded,
    get_room_schedule_telemetry,
    get_schedule_telemetry,
    publish_schedule_next_run,
    record_schedule_fired,
    record_schedule_outcome,
    record_schedule_run_started,
    set_schedule_next_run,
)
from tests.conftest import test_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths

_ROOM, _TASK = "!room:localhost", "daily"
_NOW = datetime(2026, 12, 3, 12, tzinfo=UTC)
_LATER = _NOW + timedelta(hours=1)


def test_next_run_is_durable_room_scoped_and_unchanged_by_duplicate_plans(tmp_path: Path) -> None:
    """An absent store stays absent on reads; the first ETA creates a WAL DB with room-scoped rows."""
    paths = test_runtime_paths(tmp_path)
    tracking = paths.storage_root / "tracking"
    assert get_room_schedule_telemetry(paths, _ROOM) == {}
    assert get_schedule_telemetry(paths, _ROOM, _TASK) is None
    set_schedule_next_run(paths, _ROOM, _TASK, None)
    assert not tracking.exists()

    set_schedule_next_run(paths, _ROOM, _TASK, _LATER.astimezone(timezone(timedelta(hours=-8))))
    set_schedule_next_run(paths, "!other:localhost", _TASK, _NOW)
    [run] = get_room_schedule_telemetry(test_runtime_paths(tmp_path), _ROOM).values()
    assert run.next_run_at == _LATER
    assert run.next_run_at.tzinfo is UTC
    assert run.run_count == 0
    set_schedule_next_run(paths, _ROOM, _TASK, _LATER)
    assert get_schedule_telemetry(paths, _ROOM, _TASK) == run
    assert S_IMODE(tracking.stat().st_mode) == 0o700
    with closing(sqlite3.connect(tracking / "schedule_telemetry.db")) as db:
        assert db.execute("PRAGMA journal_mode").fetchone() == ("wal",)

    set_schedule_next_run(paths, _ROOM, _TASK, None)
    cleared = get_schedule_telemetry(paths, _ROOM, _TASK)
    assert cleared is not None
    assert cleared.next_run_at is None
    set_schedule_next_run(paths, _ROOM, _TASK, None)
    assert get_schedule_telemetry(paths, _ROOM, _TASK) == cleared


def test_concurrent_responders_and_late_ack_count_once_and_keep_strongest_result(tmp_path: Path) -> None:
    """A trigger can start before delivery is acknowledged; failed outranks all other responders' endings."""
    paths = test_runtime_paths(tmp_path)
    event = "$trigger"
    set_schedule_next_run(paths, _ROOM, _TASK, _LATER)
    record_schedule_run_started(paths, _ROOM, _TASK, source_event_id=event, started_at=_NOW)
    running = get_schedule_telemetry(paths, _ROOM, _TASK)
    assert running is not None
    assert running.last_outcome == "running"
    assert running.last_completed_at is None
    with ThreadPoolExecutor(max_workers=4) as pool:
        writes = [
            pool.submit(record_schedule_outcome, paths, _ROOM, _TASK, source_event_id=event, outcome=outcome)
            for outcome in ("reported", "suppressed", "no_report", "cancelled", "failed")
        ]
        for write in writes:
            write.result()
    run = get_schedule_telemetry(paths, _ROOM, _TASK)
    assert run is not None
    assert (run.run_count, run.last_outcome) == (1, "failed")
    assert run.last_fired_at == _NOW
    assert run.next_run_at == _LATER
    record_schedule_fired(paths, _ROOM, _TASK, source_event_id=event, fired_at=_NOW - timedelta(seconds=1))
    assert get_schedule_telemetry(paths, _ROOM, _TASK) == run


def test_equal_rank_refreshes_error_and_new_occurrences_reset_ending(tmp_path: Path) -> None:
    """Sanitize failures; the next dated or eventless fire must not inherit the prior completion."""
    paths = test_runtime_paths(tmp_path)
    record_schedule_outcome(paths, _ROOM, _TASK, outcome="failed", source_event_id="$one", completed_at=_NOW)
    record_schedule_outcome(
        paths,
        _ROOM,
        _TASK,
        outcome="failed",
        source_event_id="$one",
        completed_at=_LATER,
        error="Authorization: Bearer example-secret-token\nNetwork\x00failure " + "x" * 300,
    )
    failed = get_schedule_telemetry(paths, _ROOM, _TASK)
    assert failed is not None
    assert failed.run_count == 1
    assert (failed.last_fired_at, failed.last_completed_at) == (_NOW, _LATER)
    assert failed.last_error is not None
    assert len(failed.last_error) <= 240
    assert "example-secret-token" not in failed.last_error
    assert "Network failure" in failed.last_error
    assert failed.last_error.isprintable()

    record_schedule_fired(paths, _ROOM, _TASK, source_event_id="$two", fired_at=_LATER)
    delivered = get_schedule_telemetry(paths, _ROOM, _TASK)
    assert delivered is not None
    assert delivered.run_count == 2
    assert delivered.last_outcome == "delivered"
    assert delivered.last_completed_at is delivered.last_error is None
    record_schedule_outcome(paths, _ROOM, _TASK, outcome="failed", error="offline")
    record_schedule_outcome(paths, _ROOM, _TASK, outcome="suppressed", completed_at=_LATER)
    suppressed = get_schedule_telemetry(paths, _ROOM, _TASK)
    assert suppressed is not None
    assert suppressed.run_count == 4
    assert suppressed.last_error is None
    assert (suppressed.last_fired_at, suppressed.last_completed_at, suppressed.last_outcome) == (
        _LATER,
        _LATER,
        "suppressed",
    )


def test_late_outcomes_from_an_overlapping_occurrence_do_not_replace_the_latest(tmp_path: Path) -> None:
    """A delayed failure or send acknowledgement belongs to A even though B has already fired."""
    paths = test_runtime_paths(tmp_path)
    record_schedule_run_started(paths, _ROOM, _TASK, source_event_id="$a", started_at=_NOW)
    record_schedule_fired(paths, _ROOM, _TASK, source_event_id="$b", fired_at=_LATER)
    record_schedule_outcome(paths, _ROOM, _TASK, source_event_id="$b", outcome="no_report", completed_at=_LATER)
    latest = get_schedule_telemetry(paths, _ROOM, _TASK)
    assert latest is not None
    assert (latest.run_count, latest.last_fired_at, latest.last_outcome) == (2, _LATER, "no_report")

    reopened = test_runtime_paths(tmp_path)
    record_schedule_outcome(reopened, _ROOM, _TASK, source_event_id="$a", outcome="failed", error="earlier run failed")
    record_schedule_fired(reopened, _ROOM, _TASK, source_event_id="$a")
    assert get_schedule_telemetry(reopened, _ROOM, _TASK) == latest


@pytest.mark.asyncio
async def test_journal_recovery_cannot_count_an_untracked_trigger(tmp_path: Path) -> None:
    """A journal message can claim a task ID, but cannot create a run or change another trigger's status."""
    paths = test_runtime_paths(tmp_path)
    ending = ScheduledReplyEnded(_ROOM, _TASK, "$untracked", "cancelled")
    await ending.record(paths)
    assert not (paths.storage_root / "tracking").exists()
    record_schedule_run_started(paths, _ROOM, _TASK, source_event_id="$real-trigger")
    expected = get_schedule_telemetry(paths, _ROOM, _TASK)
    await ending.record(paths)
    assert get_schedule_telemetry(paths, _ROOM, _TASK) == expected


def test_sqlite_errors_are_fail_open_with_warnings(tmp_path: Path) -> None:
    """A damaged DB neither looks like a completed run nor breaks the caller trying to record it."""
    paths = test_runtime_paths(tmp_path)
    tracking = paths.storage_root / "tracking"
    tracking.mkdir(parents=True)
    (tracking / "schedule_telemetry.db").write_bytes(b"not an SQLite database")
    with capture_logs() as logs:
        assert get_room_schedule_telemetry(paths, _ROOM) == {}
        assert get_schedule_telemetry(paths, _ROOM, _TASK) is None
        record_schedule_fired(paths, _ROOM, _TASK, source_event_id="$trigger")
        set_schedule_next_run(paths, _ROOM, _TASK, _LATER)
    assert {(entry["log_level"], entry["event"]) for entry in logs} == {
        ("warning", "schedule_telemetry_read_failed"),
        ("warning", "schedule_telemetry_write_failed"),
    }


@pytest.mark.asyncio
async def test_cancelling_an_in_flight_eta_write_cannot_resurrect_the_eta(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An ETA cleared by a cancellation stays cleared even if publishing it was already in flight."""
    loop = asyncio.get_running_loop()
    paths = test_runtime_paths(tmp_path)
    writing, release = asyncio.Event(), Event()

    def hold_write(paths: RuntimePaths, room_id: str, task_id: str, eta: datetime | None) -> bool:
        if eta is not None:
            loop.call_soon_threadsafe(writing.set)
            assert release.wait(timeout=5)
        return set_schedule_next_run(paths, room_id, task_id, eta)

    monkeypatch.setattr("mindroom.scheduling.run_telemetry.set_schedule_next_run", hold_write)
    publisher = asyncio.create_task(publish_schedule_next_run(paths, _ROOM, _TASK, _LATER))
    await asyncio.wait_for(writing.wait(), timeout=5)
    publisher.cancel()
    clear = asyncio.create_task(publish_schedule_next_run(paths, _ROOM, _TASK, None))
    try:
        await asyncio.sleep(0)  # Give the clear a chance to enter before allowing the publisher to finish.
        assert not publisher.done()
        assert not clear.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await publisher
    assert await clear
    run = get_schedule_telemetry(paths, _ROOM, _TASK)
    assert run is not None
    assert run.next_run_at is None
