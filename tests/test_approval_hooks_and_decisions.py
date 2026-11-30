"""Plugins hear when an approval card is shown and decided, and can decide one for its requester."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock

import nio
import pytest
import pytest_asyncio

from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.approval import manager as approval_manager
from mindroom.approval.hook_events import ApprovalHookEvents
from mindroom.approval.plugin_decisions import (
    ToolApprovalDecisionRefusedError,
    ToolApprovalDecisionResult,
    bind_tool_approval_decisions,
    decide_tool_approval,
)
from mindroom.config.main import Config
from mindroom.event_journal import CallKey, EventJournalStore
from mindroom.hooks import (
    EVENT_APPROVAL_DECIDED,
    EVENT_APPROVAL_REQUESTED,
    ApprovalDecidedContext,
    ApprovalOutcome,
    ApprovalRequestedContext,
    HookBindings,
    HookRegistry,
    hook,
)
from mindroom.message_target import MessageTarget
from mindroom.tool_approval_grants import approval_binding
from mindroom.tool_system.runtime_context import tool_runtime_context
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.conftest import (
    bind_runtime_paths,
    handle_card_response_for_test,
    make_conversation_reader_mock,
    make_relation_lookup,
    test_runtime_paths,
)
from tests.test_hook_execution import _plugin
from tests.test_tool_approval_grants import (
    _JOB_DECISION_WAIT_SECONDS,
    _approve,
    _card,
    _job_call,
    _job_card_event_id,
    _manager,
    _posted_job_card,
    _stop,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.approval.manager import ApprovalManager
    from mindroom.event_journal import BackgroundApprovalDecision
    from mindroom.runtime_protocols import OrchestratorRuntime

_REQUESTER = "@human:test"


def _config(tmp_path: Path) -> Config:
    config = Config.model_validate({"agents": {"code": {"display_name": "Code", "access": {"users": [_REQUESTER]}}}})
    return bind_runtime_paths(config, test_runtime_paths(tmp_path))


class _Heard:
    """The approval hook contexts one plugin received, in order."""

    def __init__(self) -> None:
        self.contexts: list[ApprovalRequestedContext | ApprovalDecidedContext] = []
        self._changed = asyncio.Event()

    def registry(self) -> HookRegistry:
        @hook(EVENT_APPROVAL_REQUESTED)
        async def requested(ctx: ApprovalRequestedContext) -> None:
            self._hear(ctx)

        @hook(EVENT_APPROVAL_DECIDED)
        async def decided(ctx: ApprovalDecidedContext) -> None:
            self._hear(ctx)

        return HookRegistry.from_plugins([_plugin("approvals-plugin", [requested, decided])])

    def _hear(self, ctx: ApprovalRequestedContext | ApprovalDecidedContext) -> None:
        self.contexts.append(ctx)
        self._changed.set()

    async def wait_for(self, count: int) -> None:
        async with asyncio.timeout(_JOB_DECISION_WAIT_SECONDS):
            while len(self.contexts) < count:
                self._changed.clear()
                await self._changed.wait()

    def requested(self) -> list[ApprovalRequestedContext]:
        return [ctx for ctx in self.contexts if isinstance(ctx, ApprovalRequestedContext)]

    def decided(self) -> list[ApprovalDecidedContext]:
        return [ctx for ctx in self.contexts if isinstance(ctx, ApprovalDecidedContext)]


@pytest_asyncio.fixture
async def approvals(
    journal_database: Any,  # noqa: ANN401
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[tuple[EventJournalStore, ApprovalManager, _Heard]]:
    """A card store with its manager bound for decisions, and a plugin hearing its approval events."""
    journal: EventJournalStore = journal_database()
    manager = _manager(journal, tmp_path)
    # The account that sent a card is joined to its room.
    manager.transport.sender_bot = lambda _sender, room_id: SimpleNamespace(
        client=SimpleNamespace(rooms={room_id: nio.MatrixRoom(room_id, "@mindroom_code:localhost")}),
    )
    monkeypatch.setattr(approval_manager, "_MANAGER", manager)
    heard = _Heard()
    registry = heard.registry()
    runtime = cast(
        "OrchestratorRuntime",
        SimpleNamespace(
            config=_config(tmp_path),
            runtime_paths=test_runtime_paths(tmp_path),
            agent_reply_memberships=AgentReplyMembershipIndex(),
            service_hook_bindings=lambda: HookBindings(registry=registry),
            send_approval_notice=lambda **_kwargs: asyncio.sleep(0, result=True),
        ),
    )
    events = ApprovalHookEvents(runtime)
    events.follow(journal.principal("router@shared").approvals.signals)
    bind_tool_approval_decisions(runtime)
    try:
        yield journal, manager, heard
    finally:
        bind_tool_approval_decisions(None)
        await events.close()
        await manager.shutdown()


async def _job_decision(journal: EventJournalStore, name: str) -> BackgroundApprovalDecision | None:
    return await journal.principal("router@shared").approvals.detached_decision(
        CallKey.detached("tool-job:" + name, "call-" + name),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("seconds", [None, 600], ids=["once", "timed"])
async def test_a_paused_replys_card_is_reported_when_shown_and_when_approved(
    approvals: tuple[EventJournalStore, ApprovalManager, _Heard],
    seconds: int | None,
) -> None:
    """A reply's card reports what it shows once, and its decision says who approved and whether a grant began."""
    journal, manager, heard = approvals

    card_event_id = await _card(journal, manager, "first")
    await heard.wait_for(1)
    [requested] = heard.requested()
    approval = requested.approval
    assert (requested.agent_name, requested.room_id, requested.thread_id) == ("code", "!room:test", "$thread")
    assert (approval.approval_id, approval.card_event_id) == ("card-first", card_event_id)
    assert (approval.tool_name, approval.requester_id) == ("shell", _REQUESTER)
    assert approval.arguments_preview == '{"command":"first"}'
    assert approval.auto_approve_minutes == (5, 10, 30)
    assert approval.expires_at == datetime.fromtimestamp(9_000_000_000, tz=UTC)

    assert (await _approve(manager, card_event_id, seconds=seconds)).consumed
    await heard.wait_for(2)
    [decided] = heard.decided()
    decision = decided.decision
    assert (decided.agent_name, decided.room_id, decided.thread_id) == ("code", "!room:test", "$thread")
    assert (decision.approval_id, decision.card_event_id) == ("card-first", card_event_id)
    assert (decision.outcome, decision.decided_by) == (ApprovalOutcome.APPROVED, _REQUESTER)
    assert decision.created_timed_grant is (seconds is not None)
    assert requested.correlation_id == f"{EVENT_APPROVAL_REQUESTED}:card-first"


@pytest.mark.asyncio
async def test_a_jobs_card_is_reported_when_shown_and_when_denied(
    approvals: tuple[EventJournalStore, ApprovalManager, _Heard],
) -> None:
    """A card a background job posts is reported like a paused reply's, and a reply to it as a denial."""
    journal, manager, heard = approvals
    waiting = _job_call(manager, "job")
    try:
        await _posted_job_card(journal, "job")
        await heard.wait_for(1)
        [requested] = heard.requested()
        assert requested.approval.approval_id == "script-approval:tool-job:job:call-job"
        assert requested.approval.card_event_id == _job_card_event_id("job")
        assert requested.approval.arguments_preview == '{"command":"job"}'

        denied = await handle_card_response_for_test(
            manager,
            room_id="!room:test",
            sender_id=_REQUESTER,
            card_event_id=_job_card_event_id("job"),
            status="denied",
            reason="not now",
            authorize_responder=lambda _agent: True,
        )
        assert denied.consumed
        assert (await asyncio.wait_for(waiting, _JOB_DECISION_WAIT_SECONDS)).status == "denied"
        await heard.wait_for(2)
        [decided] = heard.decided()
        assert (decided.decision.outcome, decided.decision.reason) == (ApprovalOutcome.DENIED, "not now")
    finally:
        await _stop([waiting])


@pytest.mark.asyncio
async def test_a_cancelled_jobs_card_is_reported_as_cancelled_and_shown_cards_are_not_reported_again(
    approvals: tuple[EventJournalStore, ApprovalManager, _Heard],
) -> None:
    """Cancelling a job reports its card cancelled, and a recovery pass reports no card a second time."""
    journal, manager, heard = approvals
    waiting = _job_call(manager, "job")
    try:
        await _posted_job_card(journal, "job")
        await heard.wait_for(1)
        await manager.recover_cards_on_startup()
        assert await manager.settle_pending_background_approvals("tool-job:job", reason="Job cancelled.") == 1
        await heard.wait_for(2)
        assert [type(ctx) for ctx in heard.contexts] == [ApprovalRequestedContext, ApprovalDecidedContext]
        [decided] = heard.decided()
        assert (decided.decision.outcome, decided.decision.decided_by) == (ApprovalOutcome.CANCELLED, None)
    finally:
        await _stop([waiting])


@pytest.mark.asyncio
async def test_a_plugin_approves_a_jobs_card_once_for_its_requester(
    approvals: tuple[EventJournalStore, ApprovalManager, _Heard],
) -> None:
    """Approving through the API resumes the job and edits the card, and deciding again changes nothing."""
    journal, manager, heard = approvals
    waiting = _job_call(manager, "job")
    try:
        await _posted_job_card(journal, "job")
        approval_id = "script-approval:tool-job:job:call-job"

        result = await decide_tool_approval(approval_id, acting_user_id=_REQUESTER, approve=True)

        assert result == ToolApprovalDecisionResult("decided")
        assert (await asyncio.wait_for(waiting, _JOB_DECISION_WAIT_SECONDS)).status == "approved"
        await heard.wait_for(2)
        assert heard.decided()[0].decision.decided_by == _REQUESTER
        assert await decide_tool_approval(approval_id, acting_user_id=_REQUESTER, approve=False) == (
            ToolApprovalDecisionResult("already_decided")
        )
        decision = await _job_decision(journal, "job")
        assert decision is not None
        assert decision.status == "approved"
        assert await decide_tool_approval("no-such-approval", acting_user_id=_REQUESTER, approve=True) == (
            ToolApprovalDecisionResult("not_found")
        )
    finally:
        await _stop([waiting])


@pytest.mark.asyncio
async def test_a_plugin_denies_a_jobs_card_with_a_reason(
    approvals: tuple[EventJournalStore, ApprovalManager, _Heard],
) -> None:
    """A denial through the API records its reason as a reply to the card would."""
    journal, manager, _heard = approvals
    waiting = _job_call(manager, "job")
    try:
        await _posted_job_card(journal, "job")

        await decide_tool_approval(
            "script-approval:tool-job:job:call-job",
            acting_user_id=_REQUESTER,
            approve=False,
            reason="Use the staging host.",
        )

        decision = await asyncio.wait_for(waiting, _JOB_DECISION_WAIT_SECONDS)
        assert (decision.status, decision.reason) == ("denied", "Use the staging host.")
    finally:
        await _stop([waiting])


@pytest.mark.asyncio
async def test_a_plugins_timed_approval_auto_approves_a_later_matching_call(
    approvals: tuple[EventJournalStore, ApprovalManager, _Heard],
    tmp_path: Path,
) -> None:
    """Approving for ten minutes through the API starts the grant the card's own option would."""
    journal, manager, _heard = approvals
    operation = f"{approval_binding(_config(tmp_path))}:shell"
    await _card(journal, manager, "first", operation=operation)

    await decide_tool_approval("card-first", acting_user_id=_REQUESTER, approve=True, auto_approve_minutes=10)

    first = await journal.principal("agent@code").approvals.approval_continuation("first")
    assert first is not None
    assert first.calls[0].decision is not None
    assert first.calls[0].decision.value == "approved"
    await _card(journal, manager, "later", operation=operation)
    later = await journal.principal("agent@code").approvals.approval_continuation("later")
    assert later is not None
    assert later.calls[0].decision is not None
    assert later.calls[0].decision.value == "approved"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("acting_user_id", "job_call", "decision"),
    [
        ("@mallory:test", {}, {"approve": True}),
        ("@mindroom_code:localhost", {}, {"approve": True}),
        (_REQUESTER, {"operation": None}, {"approve": True, "auto_approve_minutes": 5}),
    ],
    ids=["another person", "the agent itself", "timed approval the card does not offer"],
)
async def test_a_refused_decision_leaves_the_call_pending(
    approvals: tuple[EventJournalStore, ApprovalManager, _Heard],
    acting_user_id: str,
    job_call: dict[str, Any],
    decision: dict[str, Any],
) -> None:
    """Only the requester decides, and only with the options the card offers; a refusal changes nothing."""
    journal, manager, _heard = approvals
    waiting = _job_call(manager, "job", **job_call)
    try:
        card = await _posted_job_card(journal, "job")

        with pytest.raises(ToolApprovalDecisionRefusedError):
            await decide_tool_approval(card.delivery_id, acting_user_id=acting_user_id, **decision)

        assert await _job_decision(journal, "job") is None
        assert not waiting.done()
    finally:
        await _stop([waiting])


@pytest.mark.asyncio
async def test_a_tool_call_cannot_decide_an_approval(
    approvals: tuple[EventJournalStore, ApprovalManager, _Heard],
    tmp_path: Path,
) -> None:
    """An agent's tool cannot reach the decision API, whoever it names as the acting user."""
    journal, manager, _heard = approvals
    waiting = _job_call(manager, "job")
    try:
        card = await _posted_job_card(journal, "job")
        context = make_test_tool_runtime_context(
            agent_name="code",
            target=MessageTarget.resolve(room_id="!room:test", thread_id="$thread", reply_to_event_id=None),
            requester_id=_REQUESTER,
            client=AsyncMock(),
            config=_config(tmp_path),
            runtime_paths=test_runtime_paths(tmp_path),
            relations=make_relation_lookup(),
            conversation_reader=make_conversation_reader_mock(),
            room=None,
        )

        with tool_runtime_context(context), pytest.raises(RuntimeError, match="tool call"):
            await decide_tool_approval(card.delivery_id, acting_user_id=_REQUESTER, approve=True)

        assert await _job_decision(journal, "job") is None
    finally:
        await _stop([waiting])
