"""Approval interruptions that settle in place with a visible interruption note."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio

from mindroom import reply_lifecycle as rl
from mindroom.approval.continuation_rules import Resumed, next_step
from mindroom.approval.response import continuation_target
from mindroom.event_journal.approval_continuations import ApprovalFailure
from mindroom.final_delivery import Cancelled, approval_failure
from mindroom.matrix.content_keys import STREAM_STATUS_ERROR, STREAM_STATUS_KEY
from mindroom.reply_lifecycle import ApprovalFailureKind, NoteKind
from mindroom.reply_presentation import _RESTART_INTERRUPTED_RESPONSE_NOTE
from mindroom.runtime_shutdown import ENTITY_REMOVED_SHUTDOWN
from tests.approval_continuation_helpers import approval_continuation, resumed_approval
from tests.bot_helpers import unique_room_send_responses
from tests.reply_span_helpers import paused_for_approval
from tests.response_runner_helpers import _bot
from tests.support.approvals import initialize_approval_store_for_test
from tests.support.turn_deps import unwrap_extracted_collaborator
from tests.test_response_runner_focused import _admit_approval_source

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.bot import AgentBot
    from mindroom.event_journal.approval_continuations import ApprovalContinuation
    from mindroom.runtime_shutdown import RuntimeShutdownIntent


@pytest_asyncio.fixture
async def approval(tmp_path: Path) -> AsyncIterator[tuple[AgentBot, ApprovalContinuation]]:
    """Create real journal ownership, a paused reply shown as ``$waiting``, and this runtime's claim of its approval."""
    bot = _bot(tmp_path)
    initialize_approval_store_for_test(bot.runtime_paths, cards=bot.journal_principal())
    runner = unwrap_extracted_collaborator(bot._response_runner)
    store = runner.deps.replies.store
    await _admit_approval_source(store)
    continuation = approval_continuation(
        approval_id="approval-recovery",
    )
    # An approved run's paused reply; this instance resumes it and stops while resuming it.
    assert await paused_for_approval(store, continuation, text="partial answer") is not None
    async with resumed_approval(bot, continuation) as claimed:
        assert claimed.state == "claimed"
    # The next instance takes the replies over and recovers the resume the stopped one left.
    restarted = _bot(tmp_path)
    initialize_approval_store_for_test(restarted.runtime_paths, cards=restarted.journal_principal())
    await restarted._take_over_replies()
    left = await restarted.journal_principal().approvals.approval_continuation(continuation.approval_id)
    assert left is not None
    assert left.state == "claimed"
    unique_room_send_responses(restarted.client)
    yield restarted, left


def _sent_bodies(bot: AgentBot) -> list[dict[str, object]]:
    return [
        call.kwargs["content"].get("m.new_content", call.kwargs["content"])
        for call in bot.client.room_send.await_args_list
    ]


async def _settle(bot: AgentBot, claimed: ApprovalContinuation) -> None:
    """Settle an active restart cancellation of the claimed approval."""
    approvals = unwrap_extracted_collaborator(bot._response_runner).approvals
    # A resume a restart cancelled settles its approval as failed, as the resume lifecycle does.
    trigger = Resumed("failed", approval_failure(Cancelled("sync_restart")))
    step = next_step(await approvals._facts(claimed, recover=True), trigger)
    await approvals._run_step(claimed, step, target=continuation_target(claimed))


async def _assert_settled_with_interruption_note(bot: AgentBot, claimed: ApprovalContinuation, shown: str) -> None:
    """The reply keeps what it showed, ends with the restart note, and nothing resumes it."""
    note = _sent_bodies(bot)[-1]
    assert str(note["body"]).startswith(shown)
    assert str(note["body"]).rstrip().endswith(_RESTART_INTERRUPTED_RESPONSE_NOTE)
    assert note[STREAM_STATUS_KEY] == STREAM_STATUS_ERROR
    store = bot.journal_principal()
    assert await store.approvals.approval_continuation(claimed.approval_id) is None
    assert not await store.is_pending("$source")


@pytest.mark.asyncio
async def test_approval_interruption_settles_in_place(approval: tuple[AgentBot, ApprovalContinuation]) -> None:
    """An active restart cancellation writes the interruption note below what the reply showed, and settles."""
    bot, claimed = approval
    await _settle(bot, claimed)
    await _assert_settled_with_interruption_note(bot, claimed, "partial answer")


@pytest.mark.asyncio
async def test_missing_approval_owner_does_not_edit_the_reply(
    approval: tuple[AgentBot, ApprovalContinuation],
) -> None:
    """Successful no-op retirement is not evidence of a visible interruption."""
    bot, claimed = approval
    runner = unwrap_extracted_collaborator(bot._response_runner)
    failing = await runner.approvals._request_failure(
        claimed,
        ApprovalFailure(ApprovalFailureKind.RESTART),
    )
    assert failing is not None
    await bot._journal_store.backend.write(lambda tx: tx.execute("DELETE FROM approval_continuations"))
    sends = bot.client.room_send.await_count
    await _settle(bot, failing)
    assert bot.client.room_send.await_count == sends


async def _fence_bot(bot: AgentBot, intent: RuntimeShutdownIntent) -> None:
    """Enter the real bot shutdown boundary before unrelated response drains."""
    with (
        patch("mindroom.bot.wait_for_background_tasks", new=AsyncMock(side_effect=RuntimeError("drain boundary"))),
        pytest.raises(RuntimeError, match="drain boundary"),
    ):
        await bot.prepare_for_sync_shutdown(shutdown_intent=intent)


@pytest.mark.asyncio
async def test_approval_settlement_after_removal_still_settles_in_place(
    approval: tuple[AgentBot, ApprovalContinuation],
) -> None:
    """A removed lifecycle still edits its reply with the interruption note and settles."""
    bot, claimed = approval
    await _fence_bot(bot, ENTITY_REMOVED_SHUTDOWN)
    await _settle(bot, claimed)
    await _assert_settled_with_interruption_note(bot, claimed, "partial answer")


async def _approval_note(bot: AgentBot, claimed: ApprovalContinuation) -> bool:
    """Write the paused reply's interruption note as a failed continuation's settlement does."""
    gateway = unwrap_extracted_collaborator(bot._delivery_gateway)
    return await gateway.write_approval_failure_note(
        claimed.response_event_id,
        approval_id=claimed.approval_id,
        note=NoteKind.INTERRUPTED,
        text="",
        target=continuation_target(claimed),
    )


@pytest.mark.asyncio
async def test_a_note_for_a_reply_that_already_ended_counts_as_written(
    approval: tuple[AgentBot, ApprovalContinuation],
) -> None:
    """A reply the continuation's finish ended first refuses the note, and the settlement moves on without it."""
    bot, claimed = approval
    store = bot.journal_principal()
    reply = await store.replies.for_event(claimed.response_event_id)
    assert reply is not None
    paused_span_id = claimed.span_id
    assert paused_span_id is not None
    resume = await store.replies.span(reply.last_span_id)

    def finished(current: rl.Reply) -> rl.Transition:
        return rl.approval_settled(
            current,
            resume,
            approval_id=claimed.approval_id,
            paused_span_id=paused_span_id,
            failure_kind=ApprovalFailureKind.RESTART,
            answers_turn=False,
            now_ns=time.time_ns(),
        )

    assert await store.replies.update(reply.reply_id, finished) is not None
    ended = await store.replies.for_event(claimed.response_event_id)
    assert ended is not None
    assert ended.terminal
    sends = bot.client.room_send.await_count

    assert await _approval_note(bot, claimed)
    assert bot.client.room_send.await_count == sends


@pytest.mark.asyncio
async def test_a_retried_note_matrix_has_not_taken_is_not_written_yet(
    approval: tuple[AgentBot, ApprovalContinuation],
) -> None:
    """A retry resends the note the first attempt recorded, and reports it unwritten until Matrix takes it."""
    bot, claimed = approval
    bot.client.room_send = AsyncMock(side_effect=RuntimeError("homeserver down"))

    assert not await _approval_note(bot, claimed)
    assert not await _approval_note(bot, claimed)
    assert bot.client.room_send.await_count == 2
