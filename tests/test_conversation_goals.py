"""Exercise the shared conversation slot through the real journal and reply transactions."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

from mindroom.event_journal import replies
from mindroom.event_journal.approval_continuations import ApprovalFailure
from mindroom.event_journal.store import EventJournalStore
from mindroom.reply_lifecycle import ApprovalFailureKind
from mindroom.response_sources import ResponseSources
from tests import test_event_journal_store as journal_tests
from tests.approval_continuation_helpers import continuation_claim
from tests.reply_span_helpers import pause_shown_reply, reply_shown_for_approval, seed_finished_reply
from tests.test_reply_store import PRINCIPAL, ROOM, _claimed, _delete

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.event_journal.goals import Goal

pytestmark = pytest.mark.asyncio


async def start(
    store: EventJournalStore,
    invocation: str = "first",
    *,
    thread: str | None = "$thread",
    agent: str = "agent",
    objective: str = "  finish this  ",
    reply_id: str = "reply-1",
) -> Goal | None:
    """Start as one authorized requester."""
    return await store.goals.start(
        ROOM,
        thread,
        owner_entity=agent,
        owner_entity_kind="agent",
        requester_id="@human:test",
        objective=objective,
        invocation=invocation,
        reply_id=reply_id,
    )


@pytest.mark.parametrize("objective", ["\x00", "foo\x00bar"])
async def test_nul_in_objective_never_reaches_storage(journal_store: EventJournalStore, objective: str) -> None:
    """Both journal backends must reject NUL without executing an invalid insert."""
    assert await start(journal_store, objective=objective) is None
    assert await journal_store.goals.get(ROOM, "$thread") is None


@pytest.mark.parametrize("redacted", ["$task", "$edit"])
async def test_redacted_goal_cannot_be_republished_or_recreated(
    journal_store: EventJournalStore,
    redacted: str,
) -> None:
    """The source tombstone wins on either side of a start, even after another turn rebound the goal."""
    principal = journal_store.principal(PRINCIPAL)

    async def edited_start() -> Goal | None:
        return await principal.goals.start(
            ROOM,
            "$thread",
            owner_entity="agent",
            owner_entity_kind="agent",
            requester_id="@human:test",
            objective="secret",
            invocation="$task:hash",
            reply_id="original",
            sources=ResponseSources(("$edit",), ("$task",)),
        )

    goal = await edited_start()
    assert goal
    rebound = await principal.goals.change(goal, "bind", reply_id="later")
    assert rebound
    await _delete(journal_store.principal("other@bob"), redacted)
    assert await principal.goals.get(ROOM, "$thread") == rebound
    await _delete(principal, redacted)
    assert await principal.goals.get(ROOM, "$thread") is None
    assert not await principal.goals.change(rebound, "bind", reply_id="wake")
    assert not await edited_start()


async def test_one_slot_across_principals(journal_store: EventJournalStore) -> None:
    """A simultaneous approved proposal cannot replace another agent's new goal."""
    goals = journal_store.goals
    results = await asyncio.gather(start(journal_store), start(journal_store, "second", agent="other"))
    assert results.count(None) == 1
    goal = await journal_store.principal(PRINCIPAL).goals.get(ROOM, "$thread")
    assert goal is not None
    assert goal in results
    assert goal.objective == "finish this"
    assert goal == await start(journal_store, goal.origin_invocation, agent=goal.owner_entity)
    assert await goals.get(ROOM, None) is None
    assert await goals.get("!other:test", "$thread") is None
    room = await start(journal_store, thread=None)
    assert room
    assert room.thread_id == ""
    assert room.goal_id != goal.goal_id
    assert room == await goals.get(ROOM, None)
    assert await goals.change(goal, "resume") is None
    assert await goals.change(goal, "wait", " ") is None
    assert await goals.change(goal, "complete") is None
    assert await goals.get(ROOM, "$thread") == goal


async def test_stale_writes_and_slot_reuse(journal_store: EventJournalStore) -> None:
    """Neither a rebind nor a replacement with a matching revision can be closed by a stale tool."""
    goals = journal_store.goals
    assert await start(journal_store, objective=" ") is None
    assert await start(journal_store, objective="x" * 4001) is None
    goal = await start(journal_store, objective="x" * 4000)
    assert goal
    rebound = await goals.change(goal, "bind", reply_id="next")
    assert rebound
    assert rebound.revision == 2
    assert not await goals.clear(goal)
    assert not await goals.change(goal, "complete", outcome="blocked")
    completed = await goals.change(rebound, "complete", "all done", outcome="achieved")
    assert completed
    assert completed.completed_at
    assert completed.reason == "all done"
    assert completed == await goals.get(ROOM, "$thread")
    assert not await goals.change(completed, "resume")
    assert not await start(journal_store)
    replacement = await start(journal_store, "new")
    assert replacement
    assert replacement.goal_id != goal.goal_id
    assert replacement.revision == 1
    assert not await goals.change(goal, "pause", "stale")
    assert await goals.clear(replacement)
    assert await goals.get(ROOM, "$thread") is None


@pytest.mark.parametrize("waiting", [True, False])
async def test_stop_fences_goal_and_old_tools(journal_store: EventJournalStore, *, waiting: bool) -> None:
    """The committed Stop covers parked tasks too; duplicate receipts cannot pause a resumed task."""
    principal = journal_store.principal(PRINCIPAL)
    reply, _ = await _claimed(principal)
    goal = await start(journal_store, reply_id=reply.reply_id)
    assert goal
    assert goal.thread_id == reply.thread_id
    if waiting:
        goal = await principal.goals.change(goal, "wait", "monitor")
        assert goal
    await principal.replies.stop(reply.reply_id, receipt_order=9, now_ns=100)
    paused = await principal.goals.get(ROOM, reply.thread_id)
    assert paused
    assert paused.status == "paused"
    assert paused.reason == "stopped_by_user"
    assert paused.revision == goal.revision + 1
    assert not await principal.goals.change(goal, "complete", outcome="partial")
    assert not await principal.goals.change(paused, "wake")
    resumed = await principal.goals.change(paused, "resume", reply_id="other")
    assert resumed
    assert resumed.status == "active"
    await principal.replies.stop(reply.reply_id, receipt_order=9, now_ns=200)
    assert await principal.goals.get(ROOM, reply.thread_id) == resumed
    assert await principal.goals.clear(resumed)
    assert not await start(journal_store, reply_id=reply.reply_id)


@pytest.mark.parametrize("clear", [False, True])
async def test_failed_stop_rolls_back_goal_control(
    journal_store: EventJournalStore,
    monkeypatch: pytest.MonkeyPatch,
    *,
    clear: bool,
) -> None:
    """A Stop failure inside the transaction leaves even the selected goal revision untouched."""
    principal = journal_store.principal(PRINCIPAL)
    reply, _ = await _claimed(principal)
    goal = await start(journal_store, reply_id=reply.reply_id)
    assert goal
    monkeypatch.setattr(replies, "_apply_stop", Mock(side_effect=RuntimeError("Stop failed")))
    with pytest.raises(RuntimeError, match="Stop failed"):
        await replies.halt_goal(journal_store.goals, goal, clear=clear, receipt_order=7)
    assert await principal.goals.get(ROOM, reply.thread_id) == goal
    assert await principal.replies.load(reply.reply_id) == reply


async def test_stop_before_binding_rejects_all_activations(journal_store: EventJournalStore) -> None:
    """A Stop on the new reply wins even while the slot still names the previous reply."""
    principal = journal_store.principal(PRINCIPAL)
    reply, _ = await _claimed(principal)
    store = principal.goals
    goal = await start(journal_store, reply_id="previous")
    assert goal
    await principal.replies.stop(reply.reply_id, receipt_order=9, now_ns=100)
    assert not await store.change(goal, "bind", reply_id=reply.reply_id)
    waiting = await store.change(goal, "wait", "pending")
    assert waiting
    assert not await store.change(waiting, "wake", reply_id=reply.reply_id)
    assert not await store.change(waiting, "resume", reply_id=reply.reply_id)
    assert await store.get(ROOM, reply.thread_id) == waiting


async def test_wait_survives_restart(tmp_path: Path) -> None:
    """The journal alone keeps a wait alive and resets counters only on explicit resume."""
    path = tmp_path / "goals.sqlite"
    store = EventJournalStore.open_sqlite(path)
    try:
        goal = await start(store)
        assert goal
        waiting = await store.goals.change(goal, "wait", "check again tomorrow")
        assert waiting
        assert waiting.status == "waiting"
    finally:
        await store.close()
    store = EventJournalStore.open_sqlite(path)
    try:
        assert waiting == await store.goals.get(ROOM, "$thread")
        assert not await start(store, "conflict")
        wake = await store.goals.change(waiting, "wake", reply_id="next")
        assert wake
        assert wake.last_wake_at
        assert wake.auto_wake_count == 1
        assert wake.status == "active"
        assert not wake.reason
        limited = await store.goals.change(wake, "wake", max_wakes=1)
        assert limited
        assert limited.status == "paused"
        assert limited.reason == "wake_limit"
        resumed = await store.goals.change(limited, "resume")
        assert resumed
        assert resumed.auto_wake_count == 0
        assert resumed.reason is None
    finally:
        await store.close()


@pytest.mark.parametrize("edit", [True, False])
async def test_stop_only_pauses_the_bound_reply(journal_store: EventJournalStore, *, edit: bool) -> None:
    """Neither superseding the bound reply nor stopping a different reply is a goal Stop."""
    principal = journal_store.principal(PRINCIPAL)
    reply, _ = await _claimed(principal)
    goal = await start(journal_store, reply_id=reply.reply_id if edit else "other")
    assert goal
    waiting = await principal.goals.change(goal, "wait", "watch")
    assert waiting
    await principal.replies.stop(reply.reply_id, receipt_order=10, now_ns=100, superseded_by_edit=edit)
    assert await principal.goals.get(ROOM, reply.thread_id) == waiting


@pytest.mark.parametrize(
    ("kind", "edit", "reason"),
    [
        (ApprovalFailureKind.ERROR, False, "turn_error"),
        (ApprovalFailureKind.INTERRUPTED, False, "turn_error"),
        (ApprovalFailureKind.USER_STOP, False, "stopped_by_user"),
        (ApprovalFailureKind.SUPERSEDED_BY_EDIT, True, None),
        (ApprovalFailureKind.SHUTDOWN, False, None),
        (ApprovalFailureKind.RESTART, False, None),
    ],
)
async def test_approval_failure_settles_bound_goal(
    journal_store: EventJournalStore,
    kind: ApprovalFailureKind,
    reason: str | None,
    *,
    edit: bool,
) -> None:
    """Failure settlement owns the parked approval, but restart must leave the goal live."""
    principal = journal_store.principal("agent@alice")
    approvals = journal_tests.TestApprovalContinuations
    await approvals.admit_sources(principal)
    continuation = approvals.continuation(state="waiting")
    span = await reply_shown_for_approval(principal, continuation)
    assert span
    goal = await principal.goals.start(
        continuation.room_id,
        continuation.thread_id,
        owner_entity="agent",
        owner_entity_kind="agent",
        requester_id="@human:test",
        objective="work",
        invocation="first",
        reply_id=span.reply_id,
    )
    assert goal
    paused = await pause_shown_reply(principal, continuation, span)
    assert paused
    if edit:
        await principal.replies.stop(span.reply_id, receipt_order=10, now_ns=100, superseded_by_edit=True)
    await journal_store.backend.write(
        lambda tx: replies.approval_finished(
            tx,
            "agent@alice",
            replace(paused, failure=ApprovalFailure(kind)),
            owner_available=True,
        ),
    )
    saved = await principal.goals.get(paused.room_id, paused.thread_id)
    assert saved
    assert saved.reason == reason
    assert saved.status == ("paused" if reason else "active")


async def test_deleted_sources_stop_a_regenerated_approval(journal_store: EventJournalStore) -> None:
    """A satisfied earlier Stop is not the cause of the new approval failure."""
    principal = journal_store.principal("agent@alice")
    approvals = journal_tests.TestApprovalContinuations
    await approvals.admit_sources(principal)
    continuation = approvals.continuation(state="waiting")
    reply = await seed_finished_reply(
        principal,
        continuation.response_event_id,
        sources=continuation.sources,
        room_id=continuation.room_id,
        thread_id=continuation.thread_id,
    )
    await principal.replies.stop(reply.reply_id, receipt_order=9, now_ns=100)
    await principal.replies.write_generation("gen-test")
    request = await continuation_claim(principal, continuation, generation="gen-test")
    claimed = await principal.replies.claim(
        replace(request, driving_edit_id=request.delivery_id),
        existing_event_id=reply.event_id,
    )
    span = claimed.transition.claimed
    assert span
    assert span.reply_id == reply.reply_id
    assert await principal.goals.start(
        reply.room_id,
        reply.thread_id,
        owner_entity="agent",
        owner_entity_kind="agent",
        requester_id="@human:test",
        objective="work",
        invocation="edited",
        reply_id=reply.reply_id,
    )
    assert await pause_shown_reply(principal, continuation, span)
    for source in continuation.sources.logical_source_event_ids:
        await _delete(principal, source)
    assert await principal.approvals.finish_approval_continuation(continuation.approval_id)
    saved = await principal.goals.get(reply.room_id, reply.thread_id)
    assert saved
    assert saved.reason == "stopped_by_user"
