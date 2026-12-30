"""Run admission, ownership and event sequencing through both real journals."""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING

import pytest

from mindroom.event_journal.api_runs import ApiRunStore
from mindroom.event_journal.approval_calls import ApprovalCall

if TYPE_CHECKING:
    from mindroom.event_journal.store import EventJournalStore

pytestmark = pytest.mark.asyncio


async def test_new_run_does_not_read_events_for_unknown_calls(
    journal_store: EventJournalStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calls on the first running attempt may still finish, so polling need not load the journal."""
    runs = journal_store.api_runs
    run, _ = await runs.submit("owner", "caller", None, None, "agent", "go")
    await runs.append(run.id, "owner", "tool_started", {"call_id": "first", "tool": "write"})
    row = await runs.get(run.id, "caller")
    assert row is not None

    with monkeypatch.context() as patch:
        patch.setattr(ApiRunStore, "events", None)
        assert await runs.unknown_calls(row) == []

    await runs.end(run.id, "owner", "failed")
    ended = await runs.get(run.id, "caller")
    assert ended is not None
    assert await runs.unknown_calls(ended) == [{"call_id": "first", "tool": "write"}]


async def test_submit_is_idempotent_per_caller(journal_store: EventJournalStore) -> None:
    """Concurrent submissions agree on the original row, without sharing it between callers."""
    runs = journal_store.api_runs
    one, two = await asyncio.gather(
        runs.submit("owner", "first", None, "key", "agent", "do it"),
        runs.submit("owner", "first", None, "key", "agent", "do it"),
    )
    assert one[0] == two[0]
    assert one[1] != two[1]
    other, created = await runs.submit("owner", "second", None, "key", "agent", "do it")
    assert created
    assert other.id != one[0].id
    assert await runs.get(other.id, "first") is None
    existing, created = await runs.submit("owner", "first", None, "key", "agent", "another input")
    assert (existing, created) == (one[0], False)


async def test_takeover_fences_old_tasks_and_cancel_wins(journal_store: EventJournalStore) -> None:
    """No stale writes or post-cancel starts consume an event number."""
    runs = journal_store.api_runs
    run, _ = await runs.submit("old", "caller", None, None, "agent", "do it")
    call = {"call_id": "first", "tool": "write"}
    assert await runs.append(run.id, "old", "tool_started", call)
    (claimed,) = await runs.take_over("new")
    assert claimed.restarts == claimed.idle_restarts == 1
    assert not await runs.append(run.id, "old", "tool_finished", call)
    assert await runs.cancel(run.id, "old", "caller") is None
    assert await runs.cancel(run.id, "new", "stranger") is None
    assert await runs.append(run.id, "new", "restarted", {"unknown_calls": [call]})
    assert await runs.append(run.id, "new", "tool_finished", call)
    current = await runs.get(run.id, "caller")
    assert current is not None
    assert current.idle_restarts == 0
    cancelled = await runs.cancel(run.id, "new", "caller")
    assert cancelled is not None
    assert cancelled.cancel_requested
    with pytest.raises(asyncio.CancelledError):
        await runs.append(run.id, "new", "tool_started", {"call_id": "late"})
    assert await runs.end(run.id, "new", "completed", output="too late", cost_usd=0.25)
    assert not await runs.end(run.id, "new", "failed", error="cannot replace result")
    ended = await runs.cancel(run.id, "new", "caller")
    assert ended is not None
    assert ended.state == "cancelled"
    assert ended.cost_usd == 0.25
    assert ended.output is None
    assert ended.ended_at is not None
    events = await runs.events(run.id, 2)
    assert [(event.number, event.kind) for event in events] == [(3, "tool_finished"), (4, "ended")]
    assert events[-1].data == {"state": "cancelled", "output": None, "error": None}
    assert ended.last_event == 4


async def test_submit_prunes_old_runs_and_their_events(journal_store: EventJournalStore) -> None:
    """Expiration releases the key and removes the numbered events as well as the row."""
    runs = journal_store.api_runs
    run, _ = await runs.submit("owner", "caller", None, "key", "agent", "do it")
    assert await runs.end(run.id, "owner", "completed")
    await journal_store.backend.write(
        lambda tx: tx.execute("UPDATE api_runs SET ended_at=? WHERE id=?", ("2000-01-01", run.id)),
    )
    next_run, created = await runs.submit("owner", "caller", None, "key", "agent", "do it")
    assert created
    assert next_run.id != run.id
    assert await runs.get(run.id, "caller") is None
    assert await runs.events(run.id, 0) == ()


async def test_run_text_is_storable(journal_store: EventJournalStore) -> None:
    """Reserved characters from a model must not turn an answer into an unsavable row."""
    runs = journal_store.api_runs
    row, _ = await runs.submit("owner", "caller", None, None, "agent", "go")
    text = "a\x00b\ud800c"
    await runs.append(row.id, "owner", "message", {"text": text})
    await runs.end(row.id, "owner", "completed", output=text, error=text)
    row = await runs.get(row.id, "caller")
    assert row is not None
    assert row.output == row.error == "a�b?c"
    assert (await runs.events(row.id, 0))[0].data == {"text": row.output}


async def test_pending_run_approvals_are_fenced_and_retained(journal_store: EventJournalStore) -> None:
    """A waiting takeover is not a restart; a decision and its event commit only once."""
    runs = journal_store.api_runs
    run, _ = await runs.submit("old", "person", "person", None, "agent", "go")
    call = ApprovalCall("pause", "write", "agent", time.time_ns() + 60_000_000_000)
    assert await runs.ask(run.id, "old", "person", [(call, {})]) == 1
    (claimed,) = await runs.take_over("new")
    assert (claimed.state, claimed.restarts, claimed.idle_restarts) == ("waiting", 0, 0)
    assert await runs.decide(run.id, "old", "pause", "approved", None, "person") == ("unowned", None)
    assert await runs.decide(run.id, "new", "pause", "approved", None, "person") == ("accepted", 2)
    assert await runs.decide(run.id, "new", "pause", "approved", None, "person") == ("accepted", None)
    assert await runs.decide(run.id, "new", "pause", "denied", None, "person") == ("conflict", None)
    assert await runs.open_approvals(run.id) == []
    current = await runs.get(run.id, "person")
    assert current is not None
    assert current.state == "running"
    assert [(e.kind, e.data["approval_id"]) for e in await runs.events(run.id, 0)] == [
        ("approval_requested", "pause"),
        ("approval_decided", "pause"),
    ]
    assert await runs.cancel(run.id, "new", "person") is not None
    assert await runs.end(run.id, "new", "cancelled")
    assert await runs.decide(run.id, "new", "pause", "approved", None, "person") == ("accepted", None)
    assert await runs.decide(run.id, "new", "pause", "denied", None, "person") == ("conflict", None)


async def test_expire_and_cancel_run_approvals(journal_store: EventJournalStore) -> None:
    """A late answer records expiry, and ending a cancelled wait denies any other open call."""
    runs = journal_store.api_runs
    run, _ = await runs.submit("owner", "person", "person", None, "agent", "go")
    expired = ApprovalCall("expired", "write", "agent", time.time_ns() - 1)
    pending = ApprovalCall("pending", "write", "agent", time.time_ns() + 60_000_000_000)
    assert await runs.ask(run.id, "owner", "person", [(expired, {}), (pending, {})]) == 2
    assert await runs.decide(run.id, "owner", "expired", "approved", None, "person") == ("conflict", 3)
    assert await runs.cancel(run.id, "owner", "person") is not None
    assert await runs.decide(run.id, "owner", "pending", "denied", None, "person") == ("conflict", None)
    assert await runs.end(run.id, "owner", "cancelled")
    answers = await runs.approval_answers(run.id, ("expired", "pending"))
    assert [(call.decision, call.human_approval_required) for call in answers] == [
        ("expired", False),
        ("denied", False),
    ]
    assert await runs.decide(run.id, "owner", "pending", "denied", None, "person") == ("conflict", None)
    await journal_store.backend.write(
        lambda tx: tx.execute("UPDATE api_runs SET ended_at=? WHERE id=?", ("2000-01-01", run.id)),
    )
    await runs.submit("owner", "person", "person", None, "agent", "go")
    assert await runs.approval_answers(run.id, ("expired", "pending")) == ()
