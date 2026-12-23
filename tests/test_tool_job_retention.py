"""Completed-result retention follows durable response and approval ownership."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Literal
from unittest.mock import MagicMock

import pytest

from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.event_journal import turn_rows
from mindroom.event_journal.approval_calls import ApprovalCall, ApprovalDecision
from mindroom.event_journal.models import EventClass, EventKind, InboundEvent
from mindroom.event_journal.tool_jobs import SCOPE_MEMBER_PAYLOAD_KEY
from mindroom.orchestration.tool_job_runtime import ToolJobRuntimeCoordinator
from mindroom.response_sources import ResponseSources
from mindroom.tool_jobs.runtime import BackgroundOutcome, JobAccessError
from mindroom.turn_record import TurnRecord
from tests.approval_continuation_helpers import approval_continuation
from tests.reply_span_helpers import paused_for_approval
from tests.response_runner_helpers import _bot
from tests.tool_job_helpers import (
    backdate_job,
    completed_delegation_job,
    job_coordinator,
    job_owner,
    lookup,
    saved_jobs,
    saved_payload,
    start_job,
    tool_job_runtime,
    wait_for_status,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "approval"),
    [("pending", False), ("answered", True), ("answered", False), ("ended unanswered", False)],
)
@pytest.mark.parametrize("source_pruned", [False, True])
async def test_retention_preserves_pending_turns_and_conversation_approvals(
    tmp_path: Path,
    source: Literal["pending", "answered", "ended unanswered"],
    approval: bool,
    source_pruned: bool,
) -> None:
    """An old consumed job is deleted only once the turn that started it finished and no approval is pending.

    A turn that ended without an answer, as when its request is deleted, has finished too.
    """
    bot = _bot(tmp_path)
    bot.config.background_tool_jobs.enabled = True
    paths = bot.runtime_paths
    runtime = await tool_job_runtime(bot.storage_path)
    owner = replace(completed_delegation_job().owner, agent_name="general", transport_agent_name=None)
    coordinator = ToolJobRuntimeCoordinator(
        paths,
        lambda: bot.config,
        lambda _: bot,
        AgentReplyMembershipIndex(),
        lambda: bot._journal_store,
    )
    # An authorize-all runtime stands in for the one initialize would create for this bot's stricter grants.
    coordinator._runtime, coordinator._journal = runtime, bot._journal_store

    async def operation() -> BackgroundOutcome:
        return BackgroundOutcome("completed", "saved result", result_payload={"value": "saved result"})

    await start_job(
        runtime,
        "old",
        tool_name="tool",
        depth=0,
        source_event_id="$original",
        adapter={},
        owner=owner,
        operation=operation,
    )
    waited = await runtime.wait("old", owner=owner, depth=0)
    await runtime.acknowledge_wait("old", waited.claim)
    entry = runtime._entries["old"]
    entry.job = replace(entry.job, updated_at=(datetime.now(UTC) - timedelta(days=31)).isoformat())
    record = TurnRecord.create(("$original",), anchor_event_id="$original", completed=source == "answered")
    principal = bot.journal_principal()
    await principal.admit(
        InboundEvent(
            "$original",
            "!room:localhost",
            "$thread",
            EventKind.MESSAGE,
            EventClass.ACTIONABLE,
            "@human:localhost",
            1,
            {"content": {"body": "original request"}},
        ),
        None,
    )
    if source != "pending":
        await principal.settle("$original")
    records = bot._journal_store.turn_records("general")
    if record.completed:
        await records.write(turn_rows.record_turn, record, room_id="!room:localhost")
    else:
        await records.write(turn_rows.record_pending_turn, record, room_id="!room:localhost")
    if source_pruned:
        await records.write(
            lambda transaction, agent_name: transaction.execute(
                "DELETE FROM turns WHERE agent_name = ?",
                (agent_name,),
            ),
        )
    if approval:
        principal = bot.journal_principal()
        await principal.admit(
            InboundEvent(
                "$later",
                "!room:localhost",
                "$thread",
                EventKind.MESSAGE,
                EventClass.ACTIONABLE,
                "@human:localhost",
                1,
                {"content": {"body": "continue"}},
            ),
            None,
        )
        continuation = approval_continuation(
            approval_id="pending",
            run_id="paused-run",
            session_id=owner.session_id,
            room_id=owner.room_id,
            thread_id=owner.thread_id,
            requester_id=owner.requester_id,
            execution_identity=owner,
            response_event_id="$response",
            sources=ResponseSources(("$later",), ("$later",)),
            calls=(ApprovalCall("call", "tool", "general", 2**62, decision=ApprovalDecision.APPROVED),),
        )
        assert await paused_for_approval(principal, continuation) is not None
    try:
        await coordinator._expire_ended_jobs()
        expired = source != "pending" and not approval
        assert ("old" in runtime._entries) is not expired
        assert ("old" in await saved_jobs(bot.storage_path)) is not expired
        assert await saved_payload(bot.storage_path, "old") == (None if expired else {"value": "saved result"})
        if expired:
            with pytest.raises(JobAccessError, match="not available"):
                await lookup(runtime, "old", owner=owner, depth=0)
        else:
            saved = await lookup(runtime, "old", owner=owner, depth=0)
            assert await runtime.read_payload(saved) == {"value": "saved result"}
    finally:
        await coordinator.stop()


@pytest.mark.asyncio
async def test_scope_jobs_without_a_source_expire_after_retention(tmp_path: Path) -> None:
    """The scope owns the outcome, so no chat turn has to finish before the old job can expire."""
    runtime = await tool_job_runtime(tmp_path)
    coordinator = job_coordinator(tmp_path, runtime, MagicMock())
    owner = job_owner()

    async def operation() -> BackgroundOutcome:
        return BackgroundOutcome("completed", "saved result")

    try:
        for job_id in ("old", "recent"):
            job = await start_job(
                runtime,
                job_id,
                tool_name="member",
                depth=1,
                adapter={SCOPE_MEMBER_PAYLOAD_KEY: "scope"},
                owner=owner,
                operation=operation,
            )
            assert job.source_event_id is None
            await wait_for_status(runtime, job_id, "completed")
        backdate_job(runtime, "old", datetime.now(UTC) - timedelta(days=31))

        await coordinator._expire_ended_jobs()

        assert {job.job_id for job in runtime.retained_jobs()} == {"recent"}
        assert (await saved_jobs(tmp_path)).keys() == {"recent"}
    finally:
        await coordinator.stop()
