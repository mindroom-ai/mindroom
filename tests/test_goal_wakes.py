"""Admission, native receipts and cost boundaries for persistent Matrix goals."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Literal
from unittest.mock import AsyncMock

import pytest

from mindroom import reply_lifecycle as rl
from mindroom.dispatch_source import ScheduledHistoryBudget
from mindroom.event_journal.approval_continuations import ApprovalFailure
from mindroom.event_journal.models import DepartureSource, EventKind
from mindroom.event_journal.replies import PreparedReplyRow, ReplyRowRequest
from mindroom.final_delivery import Cancelled, Completed, Failed, FailureCause, Owed, Suppressed, Suppression
from mindroom.goal_admission import admit_goal, finish_goal_turn
from mindroom.goal_mode import GOAL_INSTRUCTIONS
from mindroom.history.turn_recorder import TurnRecorder
from mindroom.llm.runs import RunRecord, ToolExecution
from mindroom.owner_run_options import OwnerRun, owner_run_metadata, restore_owner_run, resume_owner_run
from mindroom.reply_presentation import Presentation, Segment
from mindroom.reply_scope import interrupted_end, suppress_decision, terminal_write
from mindroom.run_metadata_keys import MATRIX_SOURCE_EVENT_REVISIONS_METADATA_KEY, OWNER_RUN_METADATA_KEY
from mindroom.turn_origin import SenderKind, TurnIntent, TurnTrust
from mindroom.turn_record import SourceDisposition
from mindroom.turn_restrictions import DENY_ALL
from tests import test_event_journal_store as journal_tests
from tests.approval_continuation_helpers import approval_continuation
from tests.fakes.scripted_model import answer, calls, tool_call
from tests.goal_helpers import goal_context
from tests.journal_membership_helpers import admit_room_membership
from tests.reply_span_helpers import pause_shown_reply, reply_span, seed_finished_reply
from tests.response_runner_helpers import _plain_request, _target
from tests.test_reply_endings_characterization import _team_reply, _turn

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from pathlib import Path

    from mindroom.event_journal.goals import Goal
    from mindroom.event_journal.store import EventJournalStore, PrincipalStore
    from mindroom.final_delivery import TurnEnding
    from mindroom.message_target import MessageTarget
    from mindroom.reply_scope import SpanHandle
    from mindroom.reply_turn.request import ResponseRequest
    from mindroom.turn_record import FixedReply

pytestmark = pytest.mark.asyncio


def _request(intent: TurnIntent, thread: str | None = "$thread") -> ResponseRequest:
    request = _plain_request(_target(thread_id=thread))
    envelope = request.response_envelope
    origin = replace(envelope.origin, intent=intent, trust=TurnTrust.TRUSTED_INTERNAL, silent=True)
    return replace(request, response_envelope=replace(envelope, origin=origin))


async def _admit(
    store: EventJournalStore,
    request: ResponseRequest,
    reply_id: str,
    entity: str = "general",
) -> tuple[ResponseRequest, FixedReply | None]:
    return await admit_goal(
        store.goals,
        request,
        reply_id=reply_id,
        entity=entity,
        kind="agent",
        max_wakes=1,
    )


async def _wait(store: EventJournalStore, request: ResponseRequest) -> None:
    goal = await store.goals.start(
        request.room_id,
        request.thread_id,
        owner_entity="general",
        owner_entity_kind="agent",
        requester_id="@user:localhost",
        objective="original task",
        invocation="earlier",
        reply_id="start",
    )
    assert goal
    assert await store.goals.change(goal, "wait", "pending")


@pytest.mark.parametrize("intent", [TurnIntent.SCHEDULED_FIRE, TurnIntent.EXTERNAL_TRIGGER, TurnIntent.JOB_FOLLOW_UP])
async def test_automatic_wake_budget_and_crash_replay(journal_store: EventJournalStore, intent: TurnIntent) -> None:
    """Silent wakes spend a slot exactly once; the next attempt after exhaustion costs no tokens."""
    request = _request(intent)
    await _wait(journal_store, request)
    active, notice = await _admit(journal_store, request, "fire")
    assert notice is None
    assert active.owner_run
    assert active.owner_run.objective == "original task"
    replay, notice = await _admit(journal_store, active, "fire")
    assert notice is None
    assert replay.owner_run == active.owner_run
    goal = await journal_store.goals.get(request.room_id, request.thread_id)
    assert goal
    assert goal.auto_wake_count == 1
    assert goal.last_wake_at
    assert await journal_store.goals.change(goal, "wait", "still pending")
    # An interrupted attempt without a native receipt cannot replay work against a parked goal.
    stale, notice = await _admit(journal_store, active, "fire")
    assert stale.owner_run is None
    assert notice
    denied, notice = await _admit(journal_store, request, "second")
    assert denied.owner_run is None
    assert notice
    assert "/goal resume" in notice.text
    paused = await journal_store.goals.get(request.room_id, request.thread_id)
    assert paused
    assert (paused.status, paused.reason) == ("paused", "wake_limit")
    assert (await _admit(journal_store, request, "third"))[0].owner_run is None
    human = _request(TurnIntent.USER_MESSAGE)
    resumed, notice = await _admit(journal_store, replace(human, disposition=SourceDisposition.GOAL_RESUME), "resume")
    assert notice is None
    assert resumed.owner_run
    assert resumed.owner_run.goal_id == goal.goal_id
    fresh = await journal_store.goals.get(request.room_id, request.thread_id)
    assert fresh
    assert fresh.auto_wake_count == 0


@pytest.mark.parametrize("fulfilled", [False, True])
async def test_recovered_reply_local_goal_never_claims_a_slot(
    journal_store: EventJournalStore,
    *,
    fulfilled: bool,
) -> None:
    """An upgrade cannot promote an unfinished run or reopen a successful complete_goal receipt."""
    request = replace(_request(TurnIntent.USER_MESSAGE), prompt="/goal investigate", disposition=SourceDisposition.GOAL)
    receipt = ToolExecution(
        tool_name="complete_goal",
        tool_call_id="done",
        tool_args={"status": "achieved"},
        owner_run_option="goal",
        is_error=False,
    )
    record = RunRecord(
        run_id="legacy",
        metadata={OWNER_RUN_METADATA_KEY: {"option": "goal", "invocation": request.owner_run_invocation}},
        tools=[receipt] if fulfilled else [],
    )
    legacy = restore_owner_run(record)
    assert legacy is not None
    assert legacy.fulfilled is fulfilled
    replay, notice = await _admit(journal_store, replace(request, recovered_owner_run=legacy), "recover")
    assert notice is None
    assert replay.owner_run == legacy
    assert await journal_store.goals.get(request.room_id, request.thread_id) is None


async def test_rejected_wakes_never_touch_the_slot(journal_store: EventJournalStore) -> None:
    """Deny on any mismatch, even when the model sees an apparently valid wake prompt."""
    request = _request(TurnIntent.EXTERNAL_TRIGGER)
    await _wait(journal_store, request)
    envelope = request.response_envelope
    goal = await journal_store.goals.get(request.room_id, request.thread_id)
    assert goal
    for origin in [
        replace(envelope.origin, restrictions=DENY_ALL),
        replace(envelope.origin, restrictions=replace(DENY_ALL, no_tools=True)),
        replace(envelope.origin, requester_kind=SenderKind.MANAGED_ENTITY),
        replace(envelope.origin, requester_id="@another:test"),
        replace(envelope.origin, trust=TurnTrust.EXTERNAL),
        replace(envelope.origin, trust=TurnTrust.EXTERNAL, intent=TurnIntent.JOB_FOLLOW_UP),
        replace(envelope.origin, automation_origin="trigger_health"),
        *(
            replace(envelope.origin, intent=intent)
            for intent in (
                TurnIntent.HOOK_DISPATCH,
                TurnIntent.HOOK_MESSAGE,
                TurnIntent.MANAGED_MESSAGE,
                TurnIntent.ROUTER_NOTICE,
            )
        ),
    ]:
        changed = replace(request, response_envelope=replace(envelope, origin=origin))
        denied, notice = await _admit(journal_store, changed, "wake")
        assert notice is None
        assert denied.owner_run is None, origin
        assert denied.goal_open
    cron = replace(
        _request(TurnIntent.SCHEDULED_FIRE),
        scheduled_history_budget=ScheduledHistoryBudget(limit=0, source_event_id="$fire"),
    )
    assert (await _admit(journal_store, cron, "cron"))[0].owner_run is None
    assert (await _admit(journal_store, request, "other", "another"))[0].owner_run is None
    assert goal == await journal_store.goals.get(request.room_id, request.thread_id)
    room = _request(TurnIntent.JOB_FOLLOW_UP, None)
    await _wait(journal_store, room)
    assert (await _admit(journal_store, room, "room"))[0].owner_run is None


async def test_requester_wait_only_binds_a_new_direct_reply(journal_store: EventJournalStore) -> None:
    """An event cannot spend a wake, and only a fresh ordinary reply can implicitly bind the parked goal."""
    request = _request(TurnIntent.USER_MESSAGE)
    envelope = request.response_envelope
    author = replace(envelope.origin, trust=TurnTrust.EXTERNAL, silent=False, _human_authored=True)
    request = replace(request, response_envelope=replace(envelope, origin=author))
    store = journal_store.goals
    await _wait(journal_store, request)
    goal = await store.get(request.room_id, request.thread_id)
    assert goal
    woken = await store.change(goal, "wake", reply_id="asked", max_wakes=1)
    assert woken
    principal = journal_store.principal("general@alice")
    await journal_tests.admit(principal, "$stale", room_id=request.room_id, thread_id=request.thread_id)
    waiting = await store.change(woken, "wait_requester", "Need a region")
    assert waiting
    assert waiting.waiting_for_requester
    assert waiting.reason == "Need a region"
    assert await store.change(waiting, "wake", reply_id="check", max_wakes=1) is None
    await journal_tests.admit(principal, "$event", room_id=request.room_id, thread_id=request.thread_id)

    wrong_author = replace(author, transport_sender_id="@other:test", requester_id="@other:test")
    restricted = replace(author, restrictions=replace(DENY_ALL, no_tools=True))
    for candidate, reply_id, entity in (
        (replace(request, response_envelope=replace(envelope, origin=wrong_author)), "asked", "general"),
        (replace(request, response_envelope=replace(envelope, origin=restricted)), "asked", "general"),
        (request, "asked", "writer"),
        (_request(TurnIntent.SCHEDULED_FIRE), "check", "general"),
        (replace(request, rerun_of_event_id="$old-answer"), "rerun", "general"),
        (replace(request, edit_regeneration=True), "edit", "general"),
        (replace(request, disposition=SourceDisposition.GOAL_USAGE), "usage", "general"),
    ):
        denied, notice = await _admit(journal_store, candidate, reply_id, entity)
        assert denied.owner_run is None
        assert denied.goal_open
        assert notice is None
        assert waiting == await store.get(request.room_id, request.thread_id)

    owner = OwnerRun.project(request.owner_run_invocation, waiting)
    incompatible = replace(request, recovered_owner_run=replace(owner, goal_id="replaced-goal"))
    denied, notice = await _admit(journal_store, incompatible, "asked")
    assert denied.owner_run is None
    assert notice is not None
    assert await store.get(request.room_id, request.thread_id) == waiting

    fulfilled = replace(owner, fulfilled=True)
    replay, notice = await _admit(journal_store, replace(request, recovered_owner_run=fulfilled), "asked")
    assert replay.owner_run == fulfilled
    assert notice is None
    assert await store.get(request.room_id, request.thread_id) == waiting

    stale = replace(request, sources=replace(request.sources, logical_source_event_ids=("$stale",)))
    replay, notice = await _admit(journal_store, stale, "old-reply")
    assert replay.owner_run is None
    assert notice is None
    assert waiting == await store.get(request.room_id, request.thread_id)

    continued, notice = await _admit(journal_store, request, "answer")
    assert notice is None
    assert continued.owner_run
    assert continued.owner_run.goal_id == waiting.goal_id
    saved = await store.get(request.room_id, request.thread_id)
    assert saved
    assert (saved.status, saved.bound_reply_id) == ("active", "answer")
    assert (saved.auto_wake_count, saved.last_wake_at) == (1, waiting.last_wake_at)


@asynccontextmanager
async def _requester_follow_up(
    store: EventJournalStore,
    principal: PrincipalStore,
    target: MessageTarget,
    *,
    progress_event_id: str | None,
) -> AsyncIterator[tuple[SpanHandle, Goal]]:
    """Start a goal, answer its first question, then commit a new wait before delivery."""
    start = replace(
        _plain_request(target, source_event_id="$task"),
        disposition=SourceDisposition.GOAL,
        prompt="/goal check deployment",
    )
    assert (await _admit(store, start, "first-reply"))[0].owner_run is not None
    original = await store.goals.get(start.room_id, start.thread_id)
    assert original is not None
    assert await store.goals.change(original, "wait_requester", "Need the region") is not None
    follow_up = _plain_request(target, source_event_id="$follow-up")
    envelope = follow_up.response_envelope
    follow_up = replace(
        follow_up,
        response_envelope=replace(envelope, origin=replace(envelope.origin, _human_authored=True)),
    )
    async with reply_span(
        principal,
        source_event_id="$follow-up",
        room_id=follow_up.room_id,
        thread_id=follow_up.thread_id,
        entity_name="general",
        placeholder_event_id=progress_event_id,
    ) as handle:
        admitted, notice = await _admit(store, follow_up, handle.reply_id)
        assert admitted.owner_run is not None
        assert notice is None
        active = await store.goals.get(follow_up.room_id, follow_up.thread_id)
        assert active is not None
        assert (active.goal_id, active.status, active.bound_reply_id) == (original.goal_id, "active", handle.reply_id)
        waiting = await store.goals.change(active, "wait_requester", "Need the environment")
        assert waiting is not None
        assert waiting.waiting_for_requester
        yield handle, waiting


async def _freeze_interruption(principal: PrincipalStore, handle: SpanHandle) -> None:
    cancelled = Cancelled("interrupted")
    interrupted = interrupted_end(handle.reply, cancelled, delivery_started=True)
    assert interrupted is not None
    shown = Presentation(segments=(interrupted.note,))
    write = terminal_write(handle, shown, state=interrupted.state, ending=cancelled)
    frozen = await principal.enqueue_reply_row(
        ReplyRowRequest(handle.reply_id, handle.span_id, write.decide, stage=write.stage),
        PreparedReplyRow(payload={"msgtype": "m.text", "body": interrupted.note.text}),
    )
    assert frozen is not None
    assert frozen.stage is rl.WriteStage.FINAL


async def _fence_held_question(principal: PrincipalStore, handle: SpanHandle, event_id: str) -> None:
    continuation = approval_continuation(
        room_id=handle.reply.room_id,
        thread_id=handle.reply.thread_id,
        response_event_id=event_id,
        sources=handle.span.sources,
    )
    held = await pause_shown_reply(principal, continuation, handle.span)
    assert held is not None
    assert await principal.approvals.request_approval_failure(
        held.approval_id,
        ApprovalFailure(rl.ApprovalFailureKind.RESTART),
        expected_state=held.state,
        expected_generation=held.generation,
        expected_runtime_generation=held.runtime_generation,
    )


@pytest.mark.parametrize(
    "ending",
    ["redacted", "owner-removed", "replay-dropped", "room-departed", "interrupted-delivery", "held-redacted"],
)
@pytest.mark.parametrize("journal_database", ["sqlite", "postgres"], indirect=True)
async def test_terminal_follow_up_pauses_its_undelivered_requester_wait(
    journal_database: Callable[[], EventJournalStore],
    ending: Literal[
        "redacted",
        "owner-removed",
        "replay-dropped",
        "room-departed",
        "interrupted-delivery",
        "held-redacted",
    ],
) -> None:
    """The original goal stays, but it cannot wait for an answer after its new question is abandoned."""
    store = journal_database()
    principal = store.principal("general@alice")
    target = _target(thread_id="$thread")
    room_id, thread_id = target.room_id, target.resolved_thread_id
    progress_event_id = "$progress" if ending in {"interrupted-delivery", "held-redacted"} else None
    await admit_room_membership(principal, room_id, "join")
    async with _requester_follow_up(store, principal, target, progress_event_id=progress_event_id) as (second, waiting):
        if ending == "interrupted-delivery":
            await _freeze_interruption(principal, second)
        elif ending == "held-redacted":
            await _fence_held_question(principal, second, "$progress")
            assert await store.goals.get(room_id, thread_id) == waiting

    if ending in {"redacted", "held-redacted"}:
        await journal_tests.admit(
            principal,
            "$redaction",
            kind=EventKind.REDACTION,
            room_id=room_id,
            redacts="$follow-up",
            content={},
        )
    elif ending == "room-departed":
        await admit_room_membership(principal, room_id, "leave", source=DepartureSource.LOCAL)
    else:
        store = journal_database()
        principal = store.principal("general@alice")
        if ending in {"owner-removed", "interrupted-delivery"}:
            ended_count = await store.end_entity_replies(lambda name: name == "general", now_ns=time.time_ns())
            assert ended_count == (1 if ending == "owner-removed" else 0)
        else:
            await principal.replies.write_generation("replacement")
            await principal.replies.owner_lost("replacement", now_ns=time.time_ns())
            assert "$follow-up" in await principal.replies.continued_replies()
            assert await store.goals.get(room_id, thread_id) == waiting
            assert await principal.settle("$follow-up") == (second.reply_id,)

    ended = await principal.replies.load(second.reply_id)
    assert ended is not None
    assert ended.state is (
        rl.ReplyState.FAILED if ending in {"owner-removed", "interrupted-delivery"} else rl.ReplyState.GONE
    )
    assert ended.event_id == progress_event_id
    assert ended.owed_write is None
    if ending == "held-redacted":
        assert ended.approval_id is not None
        retained = await principal.approvals.approval_continuation(ended.approval_id)
        assert retained is not None
        assert retained.failure == ApprovalFailure(rl.ApprovalFailureKind.RESTART)
    else:
        assert not await principal.is_pending("$follow-up")
    assert "$follow-up" not in await principal.replies.continued_replies()
    paused = await store.goals.get(room_id, thread_id)
    assert paused is not None
    assert (paused.goal_id, paused.bound_reply_id) == (waiting.goal_id, second.reply_id)
    assert (paused.status, paused.reason, paused.requester_wait_after_receipt) == ("paused", "turn_error", None)


@pytest.mark.parametrize("delivery", ["queued", "attempted", "acknowledged"])
@pytest.mark.parametrize("journal_database", ["sqlite", "postgres"], indirect=True)
async def test_departure_pauses_only_the_requester_wait_with_a_retired_final(
    journal_database: Callable[[], EventJournalStore],
    delivery: Literal["queued", "attempted", "acknowledged"],
) -> None:
    """A frozen question only loses its wait when departure makes its FINAL unsendable."""
    journal_store = journal_database()
    principal = journal_store.principal("general@alice")
    request = replace(
        _plain_request(_target(thread_id="$thread")),
        disposition=SourceDisposition.GOAL,
        prompt="/goal check deployment",
    )
    room_id, thread_id = request.room_id, request.thread_id
    await admit_room_membership(principal, room_id, "join")
    async with reply_span(
        principal,
        source_event_id="$event",
        room_id=room_id,
        thread_id=thread_id,
        entity_name="general",
    ) as handle:
        assert (await _admit(journal_store, request, handle.reply_id))[0].owner_run is not None
        active = await journal_store.goals.get(room_id, thread_id)
        assert active is not None
        waiting = await journal_store.goals.change(active, "wait_requester", "Need the region")
        assert waiting is not None
        assert waiting.waiting_for_requester
        question = "Which region?"
        shown = Presentation(segments=(Segment(kind="answer", text=question, span_id=handle.span_id),))
        write = terminal_write(handle, shown, state=rl.ReplyState.COMPLETED)
        assert await principal.enqueue_reply_row(
            ReplyRowRequest(handle.reply_id, handle.span_id, write.decide, stage=rl.WriteStage.FINAL),
            PreparedReplyRow(payload={"msgtype": "m.text", "body": question}),
        )
    if delivery != "queued":
        assert await principal.claim_matrix_delivery(delivery_id="$event", stage=rl.WriteStage.FINAL)
    if delivery == "acknowledged":
        await principal.acknowledge_matrix_delivery(
            delivery_id="$event",
            stage=rl.WriteStage.FINAL,
            event_id="$question",
            delivered_projections=(),
        )
    completed = await principal.replies.load(handle.reply_id)
    assert completed is not None
    assert completed.state is rl.ReplyState.COMPLETED

    await admit_room_membership(principal, room_id, "leave", source=DepartureSource.LOCAL)

    final = await principal.load_matrix_delivery(delivery_id="$event", stage=rl.WriteStage.FINAL)
    assert final is not None
    assert final.retired is (delivery == "queued")
    assert final.attempted is (delivery != "queued")
    assert final.acknowledged_event_id == ("$question" if delivery == "acknowledged" else None)
    goal = await journal_store.goals.get(room_id, thread_id)
    assert goal is not None
    if delivery != "queued":
        assert goal == waiting
    if delivery == "acknowledged":
        return
    if delivery == "attempted":
        assert (
            await principal.retire_matrix_delivery(
                delivery_id=final.delivery_id,
                stage=rl.WriteStage.FINAL,
                room_id=room_id,
                membership_epoch=final.membership_epoch,
            )
            is None
        )
        retired = await principal.load_matrix_delivery(delivery_id=final.delivery_id, stage=rl.WriteStage.FINAL)
        assert retired is not None
        assert retired.retired
        goal = await journal_store.goals.get(room_id, thread_id)
        assert goal is not None
    assert (goal.status, goal.reason, goal.requester_wait_after_receipt) == ("paused", "turn_error", None)


@pytest.mark.parametrize(
    ("disposition", "prompt"),
    [
        pytest.param(SourceDisposition.GOAL, "/goal check deployment", id="start"),
        pytest.param(SourceDisposition.GOAL_RESUME, "/goal resume", id="resume"),
        pytest.param(None, "Please check deployment", id="ordinary-reply"),
    ],
)
async def test_replayed_requester_wait_without_owner_checkpoint_pauses(
    journal_store: EventJournalStore,
    disposition: SourceDisposition | None,
    prompt: str,
) -> None:
    """A first-batch wait can survive without a saved owner or its native receipt."""
    request = replace(_request(TurnIntent.USER_MESSAGE), disposition=disposition, prompt=prompt)
    if disposition is not SourceDisposition.GOAL:
        await _wait(journal_store, request)
    admitted, notice = await _admit(journal_store, request, "asking")
    assert admitted.owner_run is not None
    assert notice is None
    store = journal_store.goals
    active = await store.get(request.room_id, request.thread_id)
    assert active is not None
    waiting = await store.change(active, "wait_requester", "Need a region")
    assert waiting is not None
    assert request.owner_run is None  # Nothing was saved when the process stopped.

    replay, notice = await _admit(journal_store, request, "asking")

    assert replay.owner_run is None
    assert notice is not None
    assert notice.text == "Goal paused after an interruption before its question. Use /goal resume."
    paused = await store.get(request.room_id, request.thread_id)
    assert paused is not None
    assert (paused.status, paused.reason, paused.bound_reply_id) == ("paused", "turn_error", "asking")
    assert (paused.goal_id, paused.revision, paused.auto_wake_count, paused.last_wake_at) == (
        waiting.goal_id,
        waiting.revision + 1,
        waiting.auto_wake_count,
        waiting.last_wake_at,
    )


async def test_rerun_without_captured_mentions(journal_store: EventJournalStore) -> None:
    """Older replies have the source disposition and owner, but no mention snapshot."""
    request = replace(
        _request(TurnIntent.USER_MESSAGE),
        prompt="@General /goal investigate",
        disposition=SourceDisposition.GOAL,
        rerun_of_event_id="$answer",
    )
    active, _ = await _admit(journal_store, request, "rerun")
    assert active.owner_run
    assert active.owner_run.objective == "investigate"


async def _settle(
    journal: EventJournalStore,
    request: ResponseRequest,
    event: str,
    recorder: TurnRecorder,
    ending: TurnEnding,
) -> None:
    async with reply_span(
        journal.principal("agent@alice"),
        source_event_id=event,
        room_id=request.room_id,
        thread_id=request.thread_id,
    ) as handle:
        active, _ = await _admit(journal, request, handle.reply_id)
        assert active.owner_run
        handle.goal_effect = lambda result: finish_goal_turn(active, recorder, result)
        await handle.runtime.decide(handle, handle.with_goal(suppress_decision(handle), ending))


@pytest.mark.parametrize("action", ["pause", "clear", "rebind"])
async def test_stale_goal_approval_cannot_resume(journal_store: EventJournalStore, action: str) -> None:
    """An approval cannot authorize stale work even before the reply owner's Stop arrives."""
    request = _request(TurnIntent.USER_MESSAGE)
    await _wait(journal_store, request)
    principal = journal_store.principal("agent@alice")
    async with reply_span(
        principal,
        source_event_id="$pending",
        room_id=request.room_id,
        thread_id=request.thread_id,
    ) as handle:
        active, _ = await _admit(journal_store, request, handle.reply_id)
        assert active.owner_run
        record = RunRecord(run_id="pending", metadata=owner_run_metadata({}, active.owner_run))
        goal = await principal.goals.get(request.room_id, request.thread_id)
        assert goal
        if action == "clear":
            assert await principal.goals.clear(goal)
        elif action == "pause":
            assert await principal.goals.change(goal, "pause", "user_paused")
        else:
            assert await principal.goals.change(goal, "bind", reply_id="other")
        with pytest.raises(PermissionError, match="no longer active"):
            await resume_owner_run(record)


async def test_nul_in_authored_goal_returns_validation_notice(journal_store: EventJournalStore) -> None:
    """An invalid task is a user-facing validation error, not a slot conflict."""
    request = replace(_plain_request(_target()), prompt="/goal foo\x00bar", disposition=SourceDisposition.GOAL)
    admitted, refusal = await _admit(journal_store, request, "reply")
    assert not admitted.owner_run
    assert refusal
    assert "NUL" in refusal.text


async def test_failed_participation_pauses_bound_goal(journal_store: EventJournalStore) -> None:
    """A participation check that failed silently is not progress on the requested task."""
    request = _request(TurnIntent.USER_MESSAGE)
    await _wait(journal_store, request)
    await _settle(journal_store, request, "reply", TurnRecorder(), Suppressed(Suppression.PARTICIPATION_FAILED))
    goal = await journal_store.goals.get(request.room_id, request.thread_id)
    assert goal
    assert (goal.status, goal.reason) == ("paused", "turn_error")


@pytest.mark.parametrize(
    ("silent", "ending", "limited", "expected"),
    [
        pytest.param(False, Suppressed(Suppression.SILENT_NO_REPORT), False, ("active", None), id="visible-audit"),
        pytest.param(True, Suppressed(Suppression.SILENT_NO_REPORT), False, ("paused", "empty_replies"), id="silent"),
        pytest.param(False, Failed(FailureCause.NOTHING_TO_SHOW), False, ("paused", "empty_replies"), id="empty"),
        pytest.param(False, Suppressed(Suppression.SILENT_NO_REPORT), True, ("paused", "budget_limit"), id="limited"),
    ],
)
async def test_goal_settlement_distinguishes_visible_wake_audits_from_empty_replies(
    journal_store: EventJournalStore,
    silent: bool,
    ending: TurnEnding,
    limited: bool,
    expected: tuple[str, str | None],
) -> None:
    """An eligible visible wake reporting nothing can still make progress on the bound goal."""
    request = _request(TurnIntent.EXTERNAL_TRIGGER)
    envelope = request.response_envelope
    request = replace(
        request,
        response_envelope=replace(envelope, origin=replace(envelope.origin, silent=silent)),
        silent_schedule={"task_id": "check", "trigger_event_id": "$wake"},
    )
    await _wait(journal_store, request)
    recorder = TurnRecorder(
        outcome="completed",
        assistant_text="NO_REPLY" if isinstance(ending, Suppressed) else "",
        model_call_limit_reached=limited,
    )
    await _settle(journal_store, request, "$wake", recorder, ending)
    goal = await journal_store.goals.get(request.room_id, request.thread_id)
    assert goal
    assert (goal.status, goal.reason) == expected


async def test_clean_steer_then_empty_replies(journal_store: EventJournalStore) -> None:
    """Restart, steer and progress must not be mistaken for a failed or empty reply."""
    request = _request(TurnIntent.USER_MESSAGE)
    await _wait(journal_store, request)
    active, _ = await _admit(journal_store, request, "first")
    store = journal_store.goals
    initial = await store.get(request.room_id, request.thread_id)
    assert initial
    assert initial.auto_wake_count == 0
    empty = Failed(FailureCause.NOTHING_TO_SHOW)
    assert finish_goal_turn(active, TurnRecorder(), Cancelled("sync_restart")) is None
    assert finish_goal_turn(active, TurnRecorder(), empty, follow_up_sources=(("@user:localhost", "$steer"),)) is None
    assert await store.get(request.room_id, request.thread_id) == initial
    for reply in ("second", "third"):
        await _settle(journal_store, request, reply, TurnRecorder(), empty)
    paused = await store.get(request.room_id, request.thread_id)
    assert paused
    assert paused.goal_id == initial.goal_id
    assert paused.reason == "empty_replies"
    assert await store.change(paused, "resume")
    await _settle(journal_store, request, "fourth", TurnRecorder(model_call_limit_reached=True), Completed())
    limited = await store.get(request.room_id, request.thread_id)
    assert limited
    assert limited.reason == "budget_limit"


async def test_native_wait_must_be_solo_and_is_not_replayed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A solo wait preserves the live request schemas but keeps the volatile objective out of history."""
    wait = tool_call("wait_goal", "wait", reason="watch check")
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        scripts={
            "default": [
                calls(tool_call("wait_goal", "early", reason="not ready"), tool_call("unavailable", "other")),
                calls(wait),
                answer("Waiting."),
            ],
        },
    )
    request = replace(_plain_request(_target()), prompt="/goal check <deployment>", disposition=SourceDisposition.GOAL)
    await turn.runner.generate_response(request)
    first, second, final = turn.models["default"].requests
    assert "Call wait_goal alone" in " ".join(m.get_content_string() for m in second.messages)
    assert GOAL_INSTRUCTIONS in goal_context(first.messages)
    assert "&lt;objective&gt;" in goal_context(first.messages)
    assert first.messages[-2].ephemeral
    names = {tool.name for tool in first.tools}
    assert {"wait_goal", "pause_goal", "complete_goal"} <= names
    assert "start_goal" not in names
    assert final.tools == first.tools
    assert final.tool_choice == first.tool_choice
    assert final.prompt_hold == first.prompt_hold
    assert final.deferred_tools == first.deferred_tools
    [run] = turn.agent_runs()
    assert GOAL_INSTRUCTIONS not in goal_context(run.messages or [])
    owner = restore_owner_run(run)
    assert owner
    assert owner.fulfilled
    goal = await turn.bot.journal_principal().goals.get(request.room_id, None)
    assert goal
    assert goal.goal_id == owner.goal_id
    assert goal.status == "waiting"
    assert goal.reason == "watch check"


@pytest.mark.parametrize("conflict", [False, True])
async def test_ad_hoc_team_goal_refused_before_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    conflict: bool,
) -> None:
    """An ad hoc team cannot bind a goal to the individual presenting its reply."""
    turn = await _turn(tmp_path, monkeypatch, streaming=False, scripts={"default": []})
    request = replace(_plain_request(_target()), prompt="/goal watch", disposition=SourceDisposition.GOAL)
    goals = turn.bot.journal_principal().goals
    if conflict:
        assert await goals.start(
            request.room_id,
            None,
            owner_entity="other",
            owner_entity_kind="agent",
            requester_id="@other:test",
            objective="busy",
            invocation="other",
            reply_id="other",
        )
    before = await goals.get(request.room_id, None)
    select = AsyncMock()
    monkeypatch.setattr(turn.runner, "_select_model_path", select)
    await _team_reply(turn, request)
    select.assert_not_called()
    assert ("existing goal" if conflict else "configured team") in turn.homeserver.bodies[-1]
    assert await goals.get(request.room_id, None) == before
    assert not turn.models["default"].requests


async def test_redacting_a_queued_edit_invalidates_the_goal(journal_store: EventJournalStore) -> None:
    """The original remains pending when an edit changes the selected task before dispatch."""
    request = replace(
        _plain_request(_target(thread_id="$thread"), source_event_id="$task"),
        prompt="/goal revised task",
        disposition=SourceDisposition.GOAL,
        matrix_run_metadata={MATRIX_SOURCE_EVENT_REVISIONS_METADATA_KEY: {"$task": [2, "$edit"]}},
    )
    assert (await _admit(journal_store, request, "reply"))[0].owner_run
    await journal_tests.admit(
        journal_store.principal("general@bot"),
        "$delete",
        kind=EventKind.REDACTION,
        room_id=request.room_id,
        redacts="$edit",
        content={},
    )
    assert await journal_store.goals.get(request.room_id, request.thread_id) is None
    assert (await _admit(journal_store, request, "late"))[0].owner_run is None
    assert await journal_store.goals.get(request.room_id, request.thread_id) is None


@pytest.mark.parametrize("wait_action", [None, "wait", "wait_requester"])
async def test_edit_replaces_only_the_same_open_goal(
    journal_store: EventJournalStore,
    wait_action: Literal["wait", "wait_requester"] | None,
) -> None:
    """An edit has a new pending Matrix event, but still answers the original logical source."""
    request = replace(
        _plain_request(_target(thread_id="$thread"), source_event_id="$original:test"),
        prompt="/goal reveiw the draft",
        disposition=SourceDisposition.GOAL,
    )
    await _admit(journal_store, request, "reply")
    store = journal_store.goals
    old = await store.get(request.room_id, request.thread_id)
    assert old
    if wait_action is not None:
        old = await store.change(old, wait_action, "pending")
        assert old
    edited = replace(
        request,
        prompt="/goal review the draft",
        edit_regeneration=True,
        sources=replace(request.sources, pending_event_ids=("$edit:test",)),
        response_envelope=replace(request.response_envelope, source_event_id="$edit:test"),
        matrix_run_metadata={MATRIX_SOURCE_EVENT_REVISIONS_METADATA_KEY: {"$original:test": [2, "$edit:test"]}},
    )
    unrelated = replace(edited, sources=replace(edited.sources, logical_source_event_ids=("$other:test",)))
    assert (await _admit(journal_store, unrelated, "reply"))[1] is not None
    assert (await _admit(journal_store, edited, "other"))[1] is not None
    assert await store.get(request.room_id, request.thread_id) == old
    admitted, refusal = await _admit(journal_store, edited, "reply")
    assert refusal is None
    new = await store.get(request.room_id, request.thread_id)
    assert new
    assert admitted.owner_run
    assert new.goal_id == admitted.owner_run.goal_id != old.goal_id
    assert (new.status, new.objective) == ("active", "review the draft")
    assert not await store.change(old, "complete", outcome="achieved")
    assert (await _admit(journal_store, edited, "reply"))[0].owner_run == admitted.owner_run

    if wait_action == "wait_requester":
        # If the edited start itself waited and crashed, its own invocation still requires a pause.
        waiting = await store.change(new, "wait_requester", "Need a region")
        assert waiting is not None
        replay, notice = await _admit(journal_store, edited, "reply")
        assert replay.owner_run is None
        assert notice is not None
        assert "/goal resume" in notice.text
        paused = await store.get(request.room_id, request.thread_id)
        assert paused is not None
        assert (paused.goal_id, paused.revision, paused.status, paused.reason) == (
            new.goal_id,
            waiting.revision + 1,
            "paused",
            "turn_error",
        )


@pytest.mark.parametrize("racing_stop", [False, True])
async def test_edited_goal_only_fenced_by_new_stop(journal_store: EventJournalStore, *, racing_stop: bool) -> None:
    """A regenerated reply can start its authored task until a new Stop beats admission."""
    request = replace(
        _request(TurnIntent.USER_MESSAGE),
        prompt="Ops /goal Helper /goal review the draft",
        mention_names=("Ops /goal Helper",),
        disposition=SourceDisposition.GOAL,
    )
    principal = journal_store.principal("agent@alice")
    reply = await seed_finished_reply(
        principal,
        "$answer",
        sources=request.sources,
        room_id=request.room_id,
        thread_id=request.thread_id,
    )
    await principal.replies.stop(reply.reply_id, receipt_order=1, now_ns=100)
    async with reply_span(
        principal,
        source_event_id="$edit",
        room_id=request.room_id,
        thread_id=request.thread_id,
        logical_source_event_ids=request.sources.logical_source_event_ids,
        regenerated_event_id="$answer",
    ) as handle:
        assert handle.reply_id == reply.reply_id
        assert handle.reply.stop_applied_receipt_order == 1
        if racing_stop:
            await principal.replies.stop(reply.reply_id, receipt_order=2, now_ns=200)
        admitted, refusal = await _admit(journal_store, request, reply.reply_id)
        goal = await principal.goals.get(request.room_id, request.thread_id)
        if racing_stop:
            assert refusal
            assert not goal
            assert not admitted.owner_run
        else:
            assert not refusal
            assert admitted.owner_run
            assert goal
            assert goal.objective == "review the draft"


async def _finish_goal_follow_up(
    store: EventJournalStore,
    principal: PrincipalStore,
    request: ResponseRequest,
    *,
    ask: bool,
) -> str:
    """A normal follow-up answers without completing or pausing its active goal."""
    async with reply_span(
        principal,
        source_event_id="$follow-up",
        room_id=request.room_id,
        thread_id=request.thread_id,
        entity_name="general",
    ) as handle:
        admitted, notice = await _admit(store, request, handle.reply_id)
        assert notice is None
        assert admitted.owner_run is not None
        if ask:
            active = await store.goals.get(request.room_id, request.thread_id)
            assert active is not None
            assert await store.goals.change(active, "wait_requester", "Need the region")
        answer_text = "Which region?" if ask else "Still checking."
        shown = Presentation(segments=(Segment(kind="answer", text=answer_text, span_id=handle.span_id),))
        write = terminal_write(handle, shown, state=rl.ReplyState.COMPLETED)
        assert await principal.enqueue_reply_row(
            ReplyRowRequest(handle.reply_id, handle.span_id, write.decide, stage=write.stage),
            PreparedReplyRow(payload={"msgtype": "m.text", "body": answer_text}),
        )
    assert await principal.claim_matrix_delivery(delivery_id="$follow-up", stage=rl.WriteStage.FINAL)
    await principal.acknowledge_matrix_delivery(
        delivery_id="$follow-up",
        stage=rl.WriteStage.FINAL,
        event_id="$answer",
        delivered_projections=(),
    )
    return handle.reply_id


@pytest.mark.parametrize("delivered", [False, True], ids=["new-question-lost", "delivered-question-kept"])
@pytest.mark.parametrize("journal_database", ["sqlite", "postgres"], indirect=True)
async def test_redacted_goal_regeneration_cannot_wait_on_the_restored_answer(
    journal_database: Callable[[], EventJournalStore],
    *,
    delivered: bool,
) -> None:
    """Restoring an ordinary follow-up's old answer cannot deliver its regeneration's question."""
    target = _target(thread_id="$thread")
    journal_store = journal_database()
    request = _plain_request(target, source_event_id="$follow-up")
    room_id, thread_id = request.room_id, request.thread_id
    principal = journal_store.principal("general@alice")
    await admit_room_membership(principal, room_id, "join")
    start = replace(
        _plain_request(target, source_event_id="$task"),
        prompt="/goal check deployment",
        disposition=SourceDisposition.GOAL,
    )
    assert (await _admit(journal_store, start, "first-reply"))[0].owner_run is not None
    old_id = await _finish_goal_follow_up(journal_store, principal, request, ask=delivered)
    old = await principal.replies.load(old_id)
    assert old is not None
    goal = await journal_store.goals.get(room_id, thread_id)
    assert goal is not None
    assert goal.bound_reply_id == old_id
    assert goal.status == ("waiting" if delivered else "active")
    edit = replace(
        request,
        prompt="Check the staging deployment instead",
        sources=replace(request.sources, pending_event_ids=("$edit",)),
        response_envelope=replace(request.response_envelope, source_event_id="$edit"),
        matrix_run_metadata={MATRIX_SOURCE_EVENT_REVISIONS_METADATA_KEY: {"$follow-up": [2, "$edit"]}},
        edit_regeneration=True,
    )
    async with reply_span(
        principal,
        source_event_id="$edit",
        logical_source_event_ids=("$follow-up",),
        room_id=room_id,
        thread_id=thread_id,
        entity_name="general",
        regenerated_event_id="$answer",
    ) as handle:
        assert handle.reply_id == old_id
        assert handle.span.rollback is not None
        assert handle.span.rollback.state is rl.ReplyState.COMPLETED
        if delivered:
            # The edit is redacted after claim but before admission can discard the old question.
            waiting = goal
        else:
            admitted, notice = await _admit(journal_store, edit, old_id)
            assert notice is None
            assert admitted.owner_run is not None
            assert admitted.owner_run.goal_id == goal.goal_id
            waiting = await journal_store.goals.change(goal, "wait_requester", "Need the environment")
        assert waiting is not None
        assert waiting.waiting_for_requester
        await journal_tests.admit(
            principal,
            "$redaction",
            kind=EventKind.REDACTION,
            room_id=room_id,
            redacts="$follow-up",
            content={},
        )

    restored = await principal.replies.load(old_id)
    assert restored is not None
    assert (restored.state, restored.event_id, restored.presentation) == (old.state, old.event_id, old.presentation)
    settled = await journal_store.goals.get(room_id, thread_id)
    assert settled is not None
    if delivered:
        assert settled == waiting
    else:
        assert (settled.goal_id, settled.status, settled.reason) == (goal.goal_id, "paused", "turn_error")


async def test_owed_turn_settles_limits_and_empty_replies(journal_store: EventJournalStore) -> None:
    """Deferring Matrix delivery does not undo model work or refill a budget."""
    request = _request(TurnIntent.USER_MESSAGE)
    await _wait(journal_store, request)
    store = journal_store.goals
    await _settle(journal_store, request, "first", TurnRecorder(), Owed())
    goal = await store.get(request.room_id, request.thread_id)
    assert goal
    assert goal.consecutive_empty_replies == 1
    await _settle(journal_store, request, "second", TurnRecorder(model_call_limit_reached=True), Owed())
    goal = await store.get(request.room_id, request.thread_id)
    assert goal
    assert (goal.status, goal.reason) == ("paused", "budget_limit")
