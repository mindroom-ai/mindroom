"""Approval failure settles delegated work before releasing its sources and shows only redacted reasons."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from mindroom.approval.recovery import ApprovalRecovery
from mindroom.config.main import Config
from mindroom.delegation.recovery import cancel_approval_delegations
from mindroom.delivery_gateway import DeliveryGateway
from mindroom.event_journal.approval_calls import ApprovalCall, CallKey
from mindroom.event_journal.approval_cards import ApprovalCardReservation, ApprovalDecisionMetadata
from mindroom.event_journal.approval_continuations import ApprovalContinuation, ApprovalFailure
from mindroom.event_journal.approval_store import ApprovalStore
from mindroom.event_journal.store import EventJournalStore, PrincipalStore
from mindroom.reply_lifecycle import ApprovalFailureKind
from mindroom.tool_system.toolkit_run_state import load_toolkit_run_state, save_toolkit_run_state
from tests.approval_continuation_helpers import admit_approval_source, approval_continuation
from tests.reply_span_helpers import paused_for_approval
from tests.reply_turn_helpers import runner_for
from tests.response_runner_helpers import _bot
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.support.turn_deps import unwrap_extracted_collaborator

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator
    from pathlib import Path

    from mindroom.approval.continuation_runner import ApprovalContinuationRunner


def _continuation() -> ApprovalContinuation:
    return approval_continuation(
        approval_id="approval-1",
        run_id="parent-run",
        session_id="parent-session",
        entity_name="leader",
        room_id="!room:test",
        requester_id="@human:test",
        response_event_id="$response",
        state="failing",
        failure=ApprovalFailure(ApprovalFailureKind.USER_STOP),
    )


@contextmanager
def _settling(
    tmp_path: Path,
    continuation: ApprovalContinuation,
    *,
    finish: Callable[[str], Awaitable[bool]],
    cancel: Callable[..., Awaitable[None]] | None = None,
) -> Iterator[tuple[ApprovalContinuationRunner, AsyncMock]]:
    """Run the paused reply's settlement over ``continuation``, which is already fenced and has its cards expired."""
    store = MagicMock(spec=ApprovalStore)
    store.approval_continuation = AsyncMock(return_value=continuation)
    deps = unwrap_extracted_collaborator(_bot(tmp_path)._response_runner).deps
    runner = runner_for(replace(deps, approval_store=store))
    cancel_children = AsyncMock(side_effect=cancel)
    with (
        patch.object(runner.approvals, "_answer_stands", new=AsyncMock(return_value=False)),
        patch(
            "mindroom.approval.continuation_runner.prepare_approval_failure",
            new=AsyncMock(return_value=continuation),
        ),
        patch("mindroom.approval.continuation_runner.cancel_approval_delegations", new=cancel_children),
        patch.object(runner.deps.replies, "finish_approval", new=AsyncMock(side_effect=finish)),
    ):
        yield runner.approvals, cancel_children


@pytest.mark.asyncio
async def test_source_failure_cancels_children_before_finishing(tmp_path: Path) -> None:
    """A stopped approval cannot leave paused child records after its source is released."""
    continuation = _continuation()
    order: list[str] = []

    async def cancel(*_args: object, **_kwargs: object) -> None:
        order.append("children")

    async def finish(_approval_id: str) -> bool:
        order.append("source")
        return True

    with _settling(tmp_path, continuation, finish=finish, cancel=cancel) as (approvals, cancel_children):
        assert await approvals._settle(continuation, ApprovalFailure(ApprovalFailureKind.USER_STOP))
        cancel_children.assert_awaited_once_with(
            continuation,
            config=approvals.deps.runtime.config,
            runtime_paths=approvals.deps.runtime_paths,
            reason=ApprovalFailure(ApprovalFailureKind.USER_STOP).reason,
        )

    assert order == ["children", "source"]


async def _denial_of_a_failing_replys_card(tmp_path: Path, failure: ApprovalFailure) -> str:
    """Return the reason a card's terminal edit shows once its paused reply fails with ``failure``."""
    journal = EventJournalStore.open_sqlite(tmp_path / "cards.db")
    try:
        store = journal.principal("leader@test")
        await admit_approval_source(store)
        call = ApprovalCall(
            tool_call_id="call-1",
            tool_name="shell",
            invoking_agent="general",
            expires_at_ns=time.time_ns() + 60_000_000_000,
        )
        waiting = await paused_for_approval(
            store,
            approval_continuation(state="waiting", runtime_generation="runtime", calls=(call,)),
        )
        assert waiting is not None
        assert await store.approvals.reserve_reply_cards(
            continuation_principal_id=store.principal_id,
            continuation_id=waiting.approval_id,
            expected_generation=0,
            cards=(
                ApprovalCardReservation(
                    delivery_id="card-1",
                    tool_call_id="call-1",
                    event_type="io.mindroom.tool_approval",
                    payload={
                        "approval_id": "card-1",
                        "continuation_id": waiting.approval_id,
                        "continuation_generation": 0,
                        "tool_call_id": "call-1",
                        "status": "pending",
                        "tool_name": "shell",
                    },
                    approver_user_id="@user:localhost",
                    approvable=True,
                ),
            ),
        )
        failing = await store.approvals.request_approval_failure(
            waiting.approval_id,
            failure,
            expected_state="waiting",
        )
        assert failing is not None
        # The stored detail keeps the raw text; only what is shown is redacted.
        assert failing.failure == failure
        recorded = await store.approvals.resolve_approval_call(
            CallKey(waiting.approval_id, 0, "call-1"),
            requested_status="approved",
            reason=None,
            metadata=ApprovalDecisionMetadata(resolved_by="@user:localhost"),
        )
        assert recorded.resolution is not None
        assert recorded.resolution["status"] == "denied"
        return str(recorded.resolution["resolution_reason"])
    finally:
        await journal.close()


@pytest.mark.asyncio
async def test_a_failure_detail_is_redacted_on_the_reply_note_and_the_card_edit(tmp_path: Path) -> None:
    """Neither the room-visible failure note nor a card's terminal edit shows credentials a raw error carried."""
    continuation = _continuation()
    api_key = "sk-" + "test" + "A1b2C3d4E5f6G7h8J9k0"
    password = "hunter" + "2secret"
    failure = ApprovalFailure(
        ApprovalFailureKind.ERROR,
        f"Incorrect API key provided: {api_key} at https://user:{password}@mcp.internal/sse",
    )
    write_note = AsyncMock(return_value=True)
    with (
        _settling(tmp_path, continuation, finish=AsyncMock(side_effect=[False, True])) as (approvals, _),
        patch.object(DeliveryGateway, "write_approval_failure_note", new=write_note),
    ):
        assert await approvals._settle(continuation, failure)
    note = write_note.await_args.kwargs["text"]
    card = await _denial_of_a_failing_replys_card(tmp_path, failure)

    for visible in (note, card):
        assert api_key not in visible
        assert password not in visible
        assert "Incorrect API key provided" in visible


@pytest.mark.parametrize(
    ("failure", "note"),
    [
        (ApprovalFailure(ApprovalFailureKind.USER_STOP), "cancelled"),
        (ApprovalFailure(ApprovalFailureKind.ERROR, "Paused run is no longer available"), "error"),
    ],
)
@pytest.mark.asyncio
async def test_failure_reply_is_marked_interrupted(tmp_path: Path, failure: ApprovalFailure, note: str) -> None:
    """Clients and later turns treat a stopped or failed continuation as interrupted, not as a finished reply."""
    continuation = _continuation()
    write_note = AsyncMock(return_value=True)
    with (
        _settling(tmp_path, continuation, finish=AsyncMock(side_effect=[False, True])) as (approvals, _),
        patch.object(DeliveryGateway, "write_approval_failure_note", new=write_note),
    ):
        assert await approvals._settle(continuation, failure)

    assert write_note.await_args.kwargs["note"] == note


@pytest.mark.asyncio
async def test_unavailable_owner_cancels_children_before_discarding(tmp_path: Path) -> None:
    """Startup discard clears the root checkpoint even when the removed agent has no current store."""
    continuation = _continuation()
    order: list[str] = []
    paths = test_runtime_paths(tmp_path)
    checkpoint = {"session_id": continuation.session_id, "run_id": continuation.run_id, "agent_id": "leader"}
    save_toolkit_run_state(paths, **checkpoint, states={})
    config = Config(agents={})

    async def cancel(current: ApprovalContinuation, reason: str) -> None:
        await cancel_approval_delegations(current, config=config, runtime_paths=paths, reason=reason)
        order.append("children")

    async def discard(*_args: object, **_kwargs: object) -> tuple[object, ...]:
        assert load_toolkit_run_state(paths, **checkpoint) is None
        order.append("source")
        return ()

    store = MagicMock(spec=PrincipalStore)
    store.approvals.approval_continuation = AsyncMock(return_value=continuation)
    store.load_matrix_delivery = AsyncMock(return_value=None)
    store.approvals.discard_unavailable_approval_continuation = AsyncMock(side_effect=discard)
    journal = MagicMock(spec=EventJournalStore)
    journal.principal.return_value = store
    notice_store = MagicMock(spec=PrincipalStore)
    notice_store.principal_id = "router@test"
    recovery = ApprovalRecovery(
        deliver_unavailable_notice=AsyncMock(return_value=notice_store),
        journal_provider=lambda: journal,
        entity_configured=lambda name: name in config.agents,
        cancel_delegations=cancel,
    )
    with patch("mindroom.approval.recovery.prepare_approval_failure", new=AsyncMock(return_value=continuation)):
        assert await recovery._discard_unavailable("leader@test", continuation, "owner removed")

    assert order == ["children", "source"]
