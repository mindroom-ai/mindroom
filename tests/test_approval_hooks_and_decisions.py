"""Plugins can observe, read, and decide tool approvals on behalf of their requesters."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from functools import partial
from hashlib import sha256
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock, Mock

import nio
import pytest
import pytest_asyncio

from mindroom import orchestrator as orchestrator_module
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.approval import events as approval_events
from mindroom.approval import inbound as approval_inbound
from mindroom.approval import manager as approval_manager
from mindroom.approval import plugin_decisions
from mindroom.approval.hook_events import ApprovalHookEvents
from mindroom.approval.tool_approval import handle_matrix_approval_action
from mindroom.authorization import ReplyMembershipPendingError
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.main import Config
from mindroom.event_journal import approval_calls
from mindroom.event_journal.approval_calls import ApprovalDecision
from mindroom.event_journal.approval_signals import ApprovalSignals, ShownCard
from mindroom.event_journal.history_recovery import HistoryRecoveryState
from mindroom.event_journal.identity import journal_principal_id
from mindroom.event_journal.models import EventKind
from mindroom.hooks.registry import HookRegistry, HookRegistryState
from mindroom.matrix.client_session import _RoomStateResponse
from mindroom.matrix.conversation_hydration import ConversationHydrator
from mindroom.matrix.media import prepare_media_upload
from mindroom.orchestrator import _MultiAgentOrchestrator
from mindroom.plugin_api import (
    EVENT_APPROVAL_DECIDED,
    EVENT_APPROVAL_REQUESTED,
    EVENT_BOT_READY,
    AgentLifecycleContext,
    ApprovalDecidedContext,
    ApprovalOutcome,
    ApprovalRequestedContext,
    HookBindings,
    ToolApprovalDecisionRefusedError,
    ToolApprovalDecisionResult,
    ToolRuntimeContext,
    decide_tool_approval,
    get_tool_runtime_context,
    hook,
    tool_approval_arguments,
)
from mindroom.reply_lifecycle import WriteStage
from mindroom.tool_approval_grants import approval_binding
from mindroom.tool_system.context_scope import bind_current_tool_call
from mindroom.tool_system.invocation import ToolCall
from mindroom.tool_system.plugin_actions import bind_plugin_runtime, get_plugin_runtime
from mindroom.tool_system.runtime_context import tool_runtime_context
from tests.access_schema_support import joined_members_response
from tests.bot_helpers import _hook_plugin
from tests.journal_helpers import record_room_history_recovery
from tests.runtime_fixture_helpers import bind_runtime_paths, test_runtime_paths
from tests.support.approvals import handle_card_response_for_test
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.support.config_reload import install_bots
from tests.test_event_journal_store import admit
from tests.test_orchestrator_runtime import _matrix_free_startup, _startable_bot
from tests.test_scheduled_tool_approval import _schedule
from tests.test_tool_approval_grants import _JOB_DECISION_WAIT_SECONDS, _approve, _card, _job_call, _manager, _stop
from tests.test_tool_approval_grants import _posted_job_card as _wait_for_job_card

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path

    from mindroom.approval.manager import ApprovalActionResult, ApprovalManager
    from mindroom.approval.tool_approval import MatrixApprovalAction
    from mindroom.event_journal.approval_calls import BackgroundApprovalDecision, CallKey
    from mindroom.event_journal.approval_cards import ApprovalCardView
    from mindroom.event_journal.store import EventJournalStore
    from mindroom.runtime_protocols import OrchestratorRuntime

pytestmark = pytest.mark.asyncio

_REQUESTER = "@human:test"
_LONG_COMMAND = "echo " * 400
_CARD_DEADLINE_NS = 9_000_000_000_000_000_000  # The reply card fixture's default deadline.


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

        return HookRegistry.from_plugins([_hook_plugin("approvals-plugin", [requested, decided])])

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


type _Approvals = tuple[EventJournalStore, ApprovalManager, _Heard]


@pytest.fixture
def approval_client() -> SimpleNamespace:
    """A bot with a synced room and a separate live joined-members response."""
    room = nio.MatrixRoom("!room:test", "@mindroom_code:localhost")
    room.members_synced = True
    room.add_member(_REQUESTER, None, None)
    return SimpleNamespace(
        rooms={room.room_id: room},
        joined_members=AsyncMock(return_value=joined_members_response(room.room_id, _REQUESTER)),
    )


@pytest.fixture
def approval_runtime(tmp_path: Path) -> SimpleNamespace:
    """The live runtime bindings available to approval hooks and decisions."""
    return SimpleNamespace(
        config=_config(tmp_path),
        runtime_paths=test_runtime_paths(tmp_path),
        agent_reply_memberships=AgentReplyMembershipIndex(),
        send_approval_notice=AsyncMock(return_value=True),
        running=True,
    )


@pytest_asyncio.fixture
async def approvals(
    journal_store: EventJournalStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    approval_client: SimpleNamespace,
    approval_runtime: SimpleNamespace,
) -> AsyncIterator[_Approvals]:
    """Bind the approval manager and observe the journal's approval events through a plugin."""
    manager = _manager(journal_store, tmp_path)
    manager.transport.sender_bot = lambda _sender, _room_id: SimpleNamespace(client=approval_client)
    # Most tests here isolate plugin lifecycle and argument decoding; the real-runtime fixture tests Matrix proof.
    manager.transport.prove_pending_card = AsyncMock(return_value=True)
    monkeypatch.setattr(approval_manager, "_MANAGER", manager)
    heard = _Heard()
    registry = heard.registry()
    approval_runtime.service_hook_bindings = lambda: HookBindings(registry=registry)
    approval_runtime.event_journal_store = lambda: journal_store

    async def card_visible(ref: tuple[str, str], prove: Callable[[bool], Awaitable[bool]]) -> bool:
        return ref not in await journal_store.redacted_event_ids((ref,)) and await prove(False)

    approval_runtime.approval_card_visible = card_visible
    runtime = cast("OrchestratorRuntime", approval_runtime)
    events = ApprovalHookEvents(runtime)
    events.follow(journal_store.approval_signals)
    bind_plugin_runtime(runtime)
    try:
        yield journal_store, manager, heard
    finally:
        bind_plugin_runtime(None)
        await events.close()
        await approval_manager.shutdown_approval_manager()


@asynccontextmanager
async def _posted_job_card(
    journal: EventJournalStore,
    manager: ApprovalManager,
    *,
    offer_timed_approval: bool = True,
) -> AsyncIterator[tuple[asyncio.Task[BackgroundApprovalDecision], ApprovalCardView]]:
    """Wait for the job's card to appear and clean up its waiter on exit."""
    waiting = _job_call(manager, "job", operation="binding:shell" if offer_timed_approval else None)
    try:
        yield waiting, await _wait_for_job_card(journal, "job")
    finally:
        await _stop([waiting])


async def _job_decision(journal: EventJournalStore, call: CallKey) -> BackgroundApprovalDecision | None:
    return await journal.principal("router@shared").approvals.detached_decision(call)


@pytest.mark.parametrize("seconds", [None, 600], ids=["once", "timed"])
async def test_a_paused_replys_card_is_reported_when_shown_and_when_approved(
    approvals: _Approvals,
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
    assert approval.arguments_truncated is False
    assert approval.approvable is True
    assert approval.auto_approve_minutes == (5, 10, 30)
    assert approval.expires_at == datetime.fromtimestamp(_CARD_DEADLINE_NS // 1_000_000_000, tz=UTC)
    assert approval.scheduled_for is None

    assert (await _approve(manager, card_event_id, seconds=seconds)).consumed
    await heard.wait_for(2)
    [decided] = heard.decided()
    decision = decided.decision
    assert (decided.agent_name, decided.room_id, decided.thread_id) == ("code", "!room:test", "$thread")
    assert (decision.approval_id, decision.card_event_id) == ("card-first", card_event_id)
    assert (decision.outcome, decision.decided_by) == (ApprovalOutcome.APPROVED, _REQUESTER)
    assert decision.created_timed_grant is (seconds is not None)
    assert requested.correlation_id == f"{EVENT_APPROVAL_REQUESTED}:card-first"


async def test_a_scheduled_calls_approval_hook_reports_its_run_time(
    approvals: _Approvals,
) -> None:
    """The hook exposes when a scheduled call will run so the requester can review it."""
    _journal, manager, heard = approvals
    execute_at = datetime(2030, 1, 2, 14, tzinfo=UTC)

    assert await _schedule(manager, execute_at=execute_at)
    await heard.wait_for(1)

    [requested] = heard.requested()
    assert requested.approval.scheduled_for == execute_at


async def test_a_jobs_card_is_reported_when_shown_and_when_denied(
    approvals: _Approvals,
) -> None:
    """A background job's request and its denial both reach approval hooks."""
    journal, manager, heard = approvals
    async with _posted_job_card(journal, manager) as (waiting, card):
        await heard.wait_for(1)
        [requested] = heard.requested()
        assert requested.approval.approval_id == "script-approval:tool-job:job:call-job"
        assert requested.approval.card_event_id == card.card_event_id
        assert requested.approval.arguments_preview == '{"command":"job"}'

        denied = await handle_card_response_for_test(
            manager,
            room_id=card.room_id,
            sender_id=_REQUESTER,
            card_event_id=card.card_event_id,
            status="denied",
            reason="not now",
            authorize_responder=lambda _agent: True,
        )
        assert denied.consumed
        assert (await asyncio.wait_for(waiting, _JOB_DECISION_WAIT_SECONDS)).status == "denied"
        await heard.wait_for(2)
        [decided] = heard.decided()
        assert (decided.decision.outcome, decided.decision.reason) == (ApprovalOutcome.DENIED, "not now")


async def test_a_cancelled_jobs_card_is_reported_as_cancelled_and_shown_cards_are_not_reported_again(
    approvals: _Approvals,
) -> None:
    """Recovery does not emit another request before the job's cancellation is reported."""
    journal, manager, heard = approvals
    async with _posted_job_card(journal, manager) as (_waiting, card):
        await heard.wait_for(1)
        await manager.recover_cards_on_startup()
        assert await manager.settle_pending_background_approvals(card.call.owner_id, reason="Job cancelled.") == 1
        await heard.wait_for(2)
        assert [type(ctx) for ctx in heard.contexts] == [ApprovalRequestedContext, ApprovalDecidedContext]
        [decided] = heard.decided()
        assert (decided.decision.outcome, decided.decision.decided_by) == (ApprovalOutcome.CANCELLED, None)


async def test_a_plugin_approves_a_jobs_card_once_for_its_requester(
    approvals: _Approvals,
) -> None:
    """The API resumes the job and reports who approved it; a second decision cannot overwrite the first."""
    journal, manager, heard = approvals
    async with _posted_job_card(journal, manager) as (waiting, card):
        result = await decide_tool_approval(card.delivery_id, acting_user_id=_REQUESTER, approve=True)

        assert result == ToolApprovalDecisionResult("decided")
        assert (await asyncio.wait_for(waiting, _JOB_DECISION_WAIT_SECONDS)).status == "approved"
        await heard.wait_for(2)
        assert heard.decided()[0].decision.decided_by == _REQUESTER
        assert await decide_tool_approval(card.delivery_id, acting_user_id=_REQUESTER, approve=False) == (
            ToolApprovalDecisionResult("already_decided")
        )
        decision = await _job_decision(journal, card.call)
        assert decision is not None
        assert decision.status == "approved"
        assert await decide_tool_approval("no-such-approval", acting_user_id=_REQUESTER, approve=True) == (
            ToolApprovalDecisionResult("not_found")
        )


async def test_a_plugin_denies_a_jobs_card_with_a_reason(
    approvals: _Approvals,
) -> None:
    """A denial through the API records its reason as a reply to the card would."""
    journal, manager, _heard = approvals
    async with _posted_job_card(journal, manager) as (waiting, card):
        await decide_tool_approval(
            card.delivery_id,
            acting_user_id=_REQUESTER,
            approve=False,
            reason="Use the staging host.",
        )

        decision = await asyncio.wait_for(waiting, _JOB_DECISION_WAIT_SECONDS)
        assert (decision.status, decision.reason) == ("denied", "Use the staging host.")


async def test_a_plugins_timed_approval_auto_approves_a_later_matching_call(
    approvals: _Approvals,
    approval_runtime: SimpleNamespace,
) -> None:
    """Approving for ten minutes through the API starts the grant the card's own option would."""
    journal, manager, _heard = approvals
    operation = approval_binding(approval_runtime.config)
    await _card(journal, manager, "first", operation=operation)

    await decide_tool_approval("card-first", acting_user_id=_REQUESTER, approve=True, auto_approve_minutes=10)

    first = await journal.principal("agent@code").approvals.approval_continuation("first")
    assert first is not None
    assert first.calls[0].decision is ApprovalDecision.APPROVED
    await _card(journal, manager, "later", operation=operation)
    later = await journal.principal("agent@code").approvals.approval_continuation("later")
    assert later is not None
    assert later.calls[0].decision is ApprovalDecision.APPROVED


@pytest.mark.parametrize(
    ("acting_user_id", "offers_timed_approval", "auto_approve_minutes"),
    [
        ("@mallory:test", True, None),
        ("@mindroom_code:localhost", True, None),
        (_REQUESTER, False, 5),
    ],
    ids=["another person", "the agent itself", "timed approval the card does not offer"],
)
async def test_a_refused_decision_leaves_the_call_pending(
    approvals: _Approvals,
    acting_user_id: str,
    *,
    offers_timed_approval: bool,
    auto_approve_minutes: int | None,
) -> None:
    """Only the requester decides, and only with the options the card offers; a refusal changes nothing."""
    journal, manager, _heard = approvals
    async with _posted_job_card(journal, manager, offer_timed_approval=offers_timed_approval) as (waiting, card):
        with pytest.raises(ToolApprovalDecisionRefusedError):
            await decide_tool_approval(
                card.delivery_id,
                acting_user_id=acting_user_id,
                approve=True,
                auto_approve_minutes=auto_approve_minutes,
            )

        assert await _job_decision(journal, card.call) is None
        assert not waiting.done()


async def test_a_tool_call_cannot_decide_an_approval(approvals: _Approvals) -> None:
    """A tool with a room context cannot decide, even when it names the real requester."""
    journal, manager, _heard = approvals
    async with _posted_job_card(journal, manager) as (_waiting, card):
        with (
            tool_runtime_context(Mock(spec=ToolRuntimeContext)),
            pytest.raises(RuntimeError, match=r"^decide_tool_approval\(\) cannot be called from a tool call$"),
        ):
            await decide_tool_approval(card.delivery_id, acting_user_id=_REQUESTER, approve=True)

        assert await _job_decision(journal, card.call) is None


async def test_a_plugin_can_only_deny_a_card_with_unreviewable_arguments(
    approvals: _Approvals,
    approval_runtime: SimpleNamespace,
) -> None:
    """Truncation without a full copy hides timed options and makes an approval a no-op, not a denial."""
    journal, manager, heard = approvals

    async def drop_full_arguments(_room: str, _thread: str | None, content: dict, _sender: str) -> dict:
        # Model a failed sidecar upload; leave timed options in the payload to exercise the hook's filtering.
        content.pop("full_arguments")
        return content

    manager.transport.prepare_approval_event = drop_full_arguments
    await _card(journal, manager, "long", command=_LONG_COMMAND)
    await heard.wait_for(1)
    [requested] = heard.requested()
    assert requested.approval.arguments_truncated is True
    assert requested.approval.approvable is False
    assert requested.approval.auto_approve_minutes == ()
    assert await tool_approval_arguments("card-long", acting_user_id=_REQUESTER) is None

    with pytest.raises(ToolApprovalDecisionRefusedError, match="full arguments could not be shown"):
        await decide_tool_approval("card-long", acting_user_id=_REQUESTER, approve=True)
    card = await journal.principal("router@shared").approvals.approval_card_for_delivery(delivery_id="card-long")
    assert card is not None
    assert not card.decided
    approval_runtime.send_approval_notice.assert_not_awaited()

    result = await decide_tool_approval("card-long", acting_user_id=_REQUESTER, approve=False, reason="Cannot review")
    assert result == ToolApprovalDecisionResult("decided")
    await heard.wait_for(2)
    assert heard.decided()[0].decision.reason == "Cannot review"


async def test_stale_timed_approval_is_refused_and_leaves_call_pending(
    approvals: _Approvals,
    approval_runtime: SimpleNamespace,
) -> None:
    """The old card can no longer create a grant after a config reload."""
    journal, manager, _heard = approvals
    operation = approval_binding(approval_runtime.config)
    await _card(journal, manager, "first", operation=operation)
    approval_runtime.config = approval_runtime.config.model_copy(deep=True)
    approval_runtime.config.agents["code"].display_name = "New Code"

    with pytest.raises(ToolApprovalDecisionRefusedError, match=r"can no longer start auto-approval$"):
        await decide_tool_approval("card-first", acting_user_id=_REQUESTER, approve=True, auto_approve_minutes=10)

    card = await journal.principal("router@shared").approvals.approval_card_for_delivery(delivery_id="card-first")
    assert card is not None
    assert not card.decided


@pytest.mark.parametrize("race", ["decision", "expiry", "timed expiry"])
async def test_a_concurrent_decision_or_expiry_is_not_reported_as_decided_by_the_hook_plugin(
    approvals: _Approvals,
    approval_runtime: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    race: str,
) -> None:
    """A competing decision or a deadline may win after the plugin checks the card."""
    journal, manager, heard = approvals
    operation = approval_binding(approval_runtime.config)
    card_id = await _card(journal, manager, "first", operation=operation, expires_at_ns=_CARD_DEADLINE_NS)
    handle_action = handle_matrix_approval_action

    async def race_with_action(
        action: MatrixApprovalAction,
        *,
        authorize_responder: Callable[[str], bool],
        before_consume: Callable[[], Awaitable[None]] | None = None,
    ) -> ApprovalActionResult:
        if race == "decision":
            assert (await _approve(manager, card_id, seconds=None)).consumed
        else:
            # Only the journal transaction sees the deadline pass.
            monkeypatch.setattr(approval_calls, "time", SimpleNamespace(time_ns=lambda: _CARD_DEADLINE_NS))
        return await handle_action(action, authorize_responder=authorize_responder, before_consume=before_consume)

    monkeypatch.setattr(approval_inbound, "handle_matrix_approval_action", race_with_action)
    result = await decide_tool_approval(
        "card-first",
        acting_user_id=_REQUESTER,
        approve=True,
        auto_approve_minutes=10 if race == "timed expiry" else None,
    )
    assert result == ToolApprovalDecisionResult("already_decided")
    await heard.wait_for(2)
    assert heard.decided()[0].decision.outcome == (
        ApprovalOutcome.APPROVED if race == "decision" else ApprovalOutcome.EXPIRED
    )


async def test_a_requester_who_left_the_room_cannot_decide(
    approvals: _Approvals,
    approval_client: SimpleNamespace,
) -> None:
    """A live departure wins even if the synced room still shows the requester as joined."""
    journal, manager, _heard = approvals
    await _card(journal, manager, "first")
    approval_client.joined_members.return_value = joined_members_response("!room:test")

    with pytest.raises(ToolApprovalDecisionRefusedError, match="can no longer decide this approval in its room"):
        await decide_tool_approval("card-first", acting_user_id=_REQUESTER, approve=True)
    approval_client.joined_members.assert_awaited_once_with("!room:test")


@pytest.mark.parametrize("raises", [False, True], ids=["homeserver error", "transport exception"])
async def test_a_failed_live_membership_lookup_refuses_to_decide(
    approvals: _Approvals,
    approval_client: SimpleNamespace,
    *,
    raises: bool,
) -> None:
    """A lookup failure is not proof that the requester is or is not joined."""
    journal, manager, _heard = approvals
    await _card(journal, manager, "first")
    if raises:
        approval_client.joined_members.side_effect = TimeoutError
    else:
        approval_client.joined_members.return_value = nio.JoinedMembersError("unavailable", room_id="!room:test")

    with pytest.raises(RuntimeError, match="Could not verify room membership for this approval"):
        await decide_tool_approval("card-first", acting_user_id=_REQUESTER, approve=True)


async def test_a_live_joined_alias_counts_as_the_requester(
    approvals: _Approvals,
    approval_client: SimpleNamespace,
    approval_runtime: SimpleNamespace,
) -> None:
    """The canonical requester can decide when only their configured bridge alias is joined."""
    journal, manager, _heard = approvals
    await _card(journal, manager, "first")
    alias = "@human_bridge:test"
    approval_runtime.config.authorization.aliases = {_REQUESTER: [alias]}
    approval_client.rooms["!room:test"].remove_member(_REQUESTER)
    approval_client.joined_members.return_value = joined_members_response("!room:test", alias)

    assert await decide_tool_approval("card-first", acting_user_id=_REQUESTER, approve=True) == (
        ToolApprovalDecisionResult("decided")
    )


async def test_a_decision_interrupted_by_store_shutdown_does_not_claim_a_winner(
    approvals: _Approvals,
    approval_client: SimpleNamespace,
) -> None:
    """Detaching only the store while awaiting live membership is a runtime error."""
    journal, manager, _heard = approvals
    await _card(journal, manager, "first")

    async def lose_store(room_id: str) -> nio.JoinedMembersResponse:
        manager.cards = None
        return joined_members_response(room_id, _REQUESTER)

    approval_client.joined_members.side_effect = lose_store
    with pytest.raises(RuntimeError, match="Tool approvals cannot be decided after MindRoom has stopped"):
        await decide_tool_approval("card-first", acting_user_id=_REQUESTER, approve=True)


@pytest.mark.parametrize("manager_stopped", [False, True], ids=["unbound", "fully-stopped"])
async def test_a_decision_interrupted_by_runtime_shutdown_does_not_claim_a_winner(
    approvals: _Approvals,
    approval_client: SimpleNamespace,
    *,
    manager_stopped: bool,
) -> None:
    """Once shutdown unbinds decisions, an in-flight membership lookup cannot let one commit."""
    journal, manager, _heard = approvals
    await _card(journal, manager, "first")

    async def stop_runtime(room_id: str) -> nio.JoinedMembersResponse:
        bind_plugin_runtime(None)
        if manager_stopped:
            await approval_manager.shutdown_approval_manager()
        return joined_members_response(room_id, _REQUESTER)

    approval_client.joined_members.side_effect = stop_runtime
    with pytest.raises(RuntimeError, match="Tool approvals cannot be decided after MindRoom has stopped"):
        await decide_tool_approval("card-first", acting_user_id=_REQUESTER, approve=True)

    approval_client.joined_members.assert_awaited_once_with("!room:test")
    card = await journal.principal("router@shared").approvals.approval_card_for_delivery(delivery_id="card-first")
    assert card is not None
    assert not card.decided


async def test_a_detached_tool_call_cannot_decide_an_approval() -> None:
    """The active call is enough to refuse, even without a room tool context."""
    assert get_tool_runtime_context() is None
    with (
        bind_current_tool_call(Mock(spec=ToolCall)),
        pytest.raises(RuntimeError, match=r"^decide_tool_approval\(\) cannot be called from a tool call$"),
    ):
        await decide_tool_approval("card-first", acting_user_id=_REQUESTER, approve=True)


@pytest.mark.parametrize(
    ("options", "error", "match"),
    [
        ({"approve": "false"}, TypeError, "approve must be a bool"),
        ({"approve": True, "auto_approve_minutes": 5.0}, ValueError, "auto_approve_minutes must be"),
        ({"approve": True, "auto_approve_minutes": True}, ValueError, "auto_approve_minutes must be"),
        ({"approve": False, "reason": 123}, TypeError, "reason must be a str or None"),
    ],
)
async def test_decision_options_require_strict_types(
    options: dict[str, Any],
    error: type[Exception],
    match: str,
) -> None:
    """Reject noncanonical types instead of coercing them."""
    with pytest.raises(error, match=match):
        await decide_tool_approval("card-first", acting_user_id=_REQUESTER, **options)


@pytest.mark.parametrize("expired", [False, True], ids=["decided", "expired"])
async def test_only_the_requester_can_learn_that_a_card_is_no_longer_pending(
    approvals: _Approvals,
    monkeypatch: pytest.MonkeyPatch,
    *,
    expired: bool,
) -> None:
    """The caller must own the card before the API discloses a terminal state."""
    journal, manager, _heard = approvals
    card_id = await _card(journal, manager, "first", expires_at_ns=_CARD_DEADLINE_NS)
    if expired:
        monkeypatch.setattr(plugin_decisions, "time", SimpleNamespace(time_ns=lambda: _CARD_DEADLINE_NS))
    else:
        assert (await _approve(manager, card_id, seconds=None)).consumed

    with pytest.raises(ToolApprovalDecisionRefusedError, match="Only the person who asked"):
        await decide_tool_approval("card-first", acting_user_id="@mallory:test", approve=True)
    assert await decide_tool_approval("card-first", acting_user_id=_REQUESTER, approve=True) == (
        ToolApprovalDecisionResult("already_decided")
    )


@asynccontextmanager
async def _follow_shown_cards(events: ApprovalHookEvents) -> AsyncIterator[Callable[[str], None]]:
    """Feed the worker through the shown-card callback it registers on a fresh signal source."""
    signals = Mock(spec=ApprovalSignals)
    try:
        events.follow(signals)
        shown: Callable[[ShownCard], None] = signals.follow_shown_cards.call_args.args[0]
        yield lambda name: shown(_shown_card(name))
    finally:
        await events.close()


async def test_queued_approval_hooks_use_the_reloaded_registry_and_drop_on_close(
    approval_runtime: SimpleNamespace,
    tmp_path: Path,
) -> None:
    """Reloaded hooks receive pending events with the live config; shutdown discards the rest."""
    old, new = _Heard(), _Heard()
    bindings = HookBindings(registry=old.registry())
    approval_runtime.service_hook_bindings = lambda: bindings
    events = ApprovalHookEvents(cast("OrchestratorRuntime", approval_runtime))
    async with _follow_shown_cards(events) as show:
        show("first")
        bindings = HookBindings(registry=new.registry())
        approval_runtime.config = _config(tmp_path)
        await new.wait_for(1)
        [requested] = new.requested()
        assert requested.config is approval_runtime.config
        assert not old.contexts

        show("second")
    assert len(new.contexts) == 1


def _shown_card(name: str) -> ShownCard:
    return ShownCard(
        f"card-{name}",
        f"$card-{name}",
        "!room:test",
        {"tool_name": "shell", "approver_user_id": _REQUESTER, "expires_at": "2099-01-01T00:00:00+00:00"},
    )


async def test_approval_hooks_close_when_a_hook_swallows_cancellation(approval_runtime: SimpleNamespace) -> None:
    """Swallowed cancellation neither starts the next subscriber nor keeps shutdown waiting."""
    entered, cancelled, later_started = asyncio.Event(), asyncio.Event(), asyncio.Event()

    @hook(EVENT_APPROVAL_REQUESTED, priority=10)
    async def catches_cancellation(_ctx: ApprovalRequestedContext) -> None:
        entered.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cancelled.set()

    @hook(EVENT_APPROVAL_REQUESTED, priority=20)
    async def later(_ctx: ApprovalRequestedContext) -> None:
        later_started.set()

    registry = HookRegistry.from_plugins([_hook_plugin("catches", [catches_cancellation, later])])
    lifetime = HookRegistryState(registry).lifetime()
    approval_runtime.service_hook_bindings = lambda: HookBindings(registry=lifetime.registry, registry_state=lifetime)
    events = ApprovalHookEvents(cast("OrchestratorRuntime", approval_runtime))
    async with asyncio.timeout(_JOB_DECISION_WAIT_SECONDS), _follow_shown_cards(events) as show:
        show("first")
        await entered.wait()
        lifetime.end()
    assert cancelled.is_set()
    assert not later_started.is_set()


async def test_a_cancelled_approval_hook_does_not_strand_the_next_event(approval_runtime: SimpleNamespace) -> None:
    """A hook cancelled while the dispatcher is open must not stop the queue from draining."""
    heard = _Heard()

    @hook(EVENT_APPROVAL_REQUESTED)
    async def cancels_first(ctx: ApprovalRequestedContext) -> None:
        if ctx.approval.approval_id == "card-first":
            raise asyncio.CancelledError
        heard._hear(ctx)

    registry = HookRegistry.from_plugins([_hook_plugin("cancels", [cancels_first])])
    approval_runtime.service_hook_bindings = lambda: HookBindings(registry=registry)
    events = ApprovalHookEvents(cast("OrchestratorRuntime", approval_runtime))
    async with _follow_shown_cards(events) as show:
        show("first")
        show("second")
        await heard.wait_for(1)
        assert [ctx.approval.approval_id for ctx in heard.requested()] == ["card-second"]


async def test_external_cancellation_stops_an_open_approval_worker(approval_runtime: SimpleNamespace) -> None:
    """Loop teardown cancellation is not treated as one hook declining to finish."""
    entered = asyncio.Event()

    @hook(EVENT_APPROVAL_REQUESTED)
    async def waits(_ctx: ApprovalRequestedContext) -> None:
        entered.set()
        await asyncio.Future()

    registry = HookRegistry.from_plugins([_hook_plugin("waits", [waits])])
    approval_runtime.service_hook_bindings = lambda: HookBindings(registry=registry)
    events = ApprovalHookEvents(cast("OrchestratorRuntime", approval_runtime))
    async with _follow_shown_cards(events) as show:
        show("first")
        worker = events._worker
        assert worker is not None
        await asyncio.wait_for(entered.wait(), _JOB_DECISION_WAIT_SECONDS)
        worker.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(asyncio.shield(worker), _JOB_DECISION_WAIT_SECONDS)
        assert worker.cancelled()


async def test_approval_dispatch_continues_after_a_binding_failure(approval_runtime: SimpleNamespace) -> None:
    """A dispatch failure costs that event, not the rest of the queue."""
    heard = _Heard()
    bindings = HookBindings(registry=heard.registry())
    approval_runtime.service_hook_bindings = Mock(
        side_effect=[bindings, bindings, RuntimeError("could not resolve hook bindings"), bindings],
    )
    events = ApprovalHookEvents(cast("OrchestratorRuntime", approval_runtime))
    async with _follow_shown_cards(events) as show:
        show("first")
        show("second")
        await heard.wait_for(1)
        assert [ctx.approval.approval_id for ctx in heard.requested()] == ["card-second"]


async def _assert_approval_decisions_unbound() -> None:
    with pytest.raises(RuntimeError, match="until MindRoom has started"):
        await decide_tool_approval("unknown", acting_user_id=_REQUESTER, approve=True)


async def test_orchestrator_binds_approval_decisions_at_startup_publication(
    journal_store: EventJournalStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Decision access starts after config publication, not while transport, bots, and jobs are starting."""
    config = _config(tmp_path)
    config.memory.backend = "none"
    orchestrator = _MultiAgentOrchestrator(
        runtime_paths=test_runtime_paths(tmp_path),
        config=config,
        api_enabled=False,
    )
    monkeypatch.setattr(orchestrator, "event_journal_store", lambda: journal_store)
    phases: list[str] = []

    async def check_starting(phase: str) -> None:
        assert orchestrator._approval_hook_events._signals is journal_store.approval_signals
        await _assert_approval_decisions_unbound()
        phases.append(phase)

    async def initialize(**_kwargs: object) -> None:
        orchestrator._configure_approval_store_transport()
        await check_starting("transport")
        bot = _startable_bot("code", start=AsyncMock(side_effect=partial(check_starting, "bot start")))
        bot.client = None
        install_bots(orchestrator, {"code": bot})

    publish = orchestrator.config_reload.startup_published

    def publish_unbound(config: Config) -> None:
        assert get_plugin_runtime() is None
        publish(config)
        phases.append("config published")

    def check_ready() -> None:
        assert orchestrator.config_reload.fully_applied_config is orchestrator.config
        assert get_plugin_runtime() is orchestrator
        phases.append("runtime ready")

    @hook(EVENT_BOT_READY, scope="service")
    async def on_ready(_ctx: AgentLifecycleContext) -> None:
        try:
            assert orchestrator._runtime_ready_event.is_set()
            result = await decide_tool_approval("unknown", acting_user_id=_REQUESTER, approve=True)
            assert result == ToolApprovalDecisionResult("not_found")
            phases.append("bot:ready")
        finally:
            assert orchestrator._runtime_shutdown_event is not None
            orchestrator._runtime_shutdown_event.set()

    monkeypatch.setattr(orchestrator, "initialize", initialize)
    monkeypatch.setattr(orchestrator.config_reload, "startup_published", publish_unbound)
    monkeypatch.setattr(orchestrator_module, "set_runtime_ready", check_ready)
    monkeypatch.setattr(
        orchestrator._tool_job_runtime,
        "sync",
        AsyncMock(side_effect=partial(check_starting, "tool-job sync")),
    )
    orchestrator.hook_registry_state.registry = HookRegistry.from_plugins(
        [_hook_plugin("approvals-plugin", [on_ready])],
    )
    bind_plugin_runtime(None)
    with _matrix_free_startup(orchestrator):
        try:
            await asyncio.wait_for(orchestrator._start_runtime(), timeout=SETTLE_TIMEOUT_SECONDS)
        finally:
            await orchestrator.stop()

    assert phases == ["transport", "bot start", "tool-job sync", "config published", "runtime ready", "bot:ready"]


async def test_orchestrator_stops_approval_decisions_and_hooks_before_tearing_down_work(
    journal_store: EventJournalStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Work owners see approvals unbound, and a late transport reconfiguration cannot turn them back on."""
    orchestrator = _MultiAgentOrchestrator(
        runtime_paths=test_runtime_paths(tmp_path),
        config=_config(tmp_path),
        api_enabled=False,
    )
    approval_cards = journal_store.principal("router@shared")
    monkeypatch.setattr(orchestrator, "_approval_cards", lambda: approval_cards)
    events = orchestrator._approval_hook_events

    async def check_approvals() -> None:
        assert events._closed
        assert events._signals is None
        await _assert_approval_decisions_unbound()

    completed_checks = 0

    async def during_shutdown() -> None:
        nonlocal completed_checks
        await check_approvals()
        orchestrator._configure_approval_store_transport()
        await check_approvals()
        completed_checks += 1

    stop_schedule = AsyncMock(side_effect=during_shutdown)
    quiesce_jobs = AsyncMock(side_effect=during_shutdown)
    monkeypatch.setattr(type(orchestrator.scheduled_tasks), "stop", stop_schedule)
    monkeypatch.setattr(type(orchestrator._tool_job_runtime), "quiesce", quiesce_jobs)
    monkeypatch.setattr(
        orchestrator_module,
        "shutdown_approval_runtime",
        AsyncMock(side_effect=RuntimeError("stop boundary")),
    )
    try:
        orchestrator._configure_approval_store_transport()
        orchestrator.running = True
        bind_plugin_runtime(orchestrator)
        assert events._signals is journal_store.approval_signals
        assert await decide_tool_approval("unknown", acting_user_id=_REQUESTER, approve=True) == (
            ToolApprovalDecisionResult("not_found")
        )
        with pytest.raises(RuntimeError, match="stop boundary"):
            await orchestrator.stop()
        stop_schedule.assert_awaited_once()
        quiesce_jobs.assert_awaited_once()
        assert completed_checks == 2
    finally:
        bind_plugin_runtime(None)
        await events.close()
        await approval_manager.shutdown_approval_manager()


@pytest.mark.parametrize("command", [{"words": ["echo", "hello"]}, _LONG_COMMAND], ids=["inline", "truncated-preview"])
async def test_reading_arguments_returns_full_frozen_evidence_for_a_joined_alias(
    approvals: _Approvals,
    approval_runtime: SimpleNamespace,
    approval_client: SimpleNamespace,
    command: object,
) -> None:
    """The ID of the published card reads its complete evidence, without changing the card or deciding."""
    journal, manager, heard = approvals
    alias = "@human_bridge:test"
    approval_runtime.config.authorization.aliases = {_REQUESTER: [alias]}
    approval_client.joined_members.return_value = joined_members_response("!room:test", alias)
    await _card(journal, manager, "first", command=command)
    await heard.wait_for(1)
    approval_id = heard.requested()[0].approval.approval_id

    arguments = await tool_approval_arguments(approval_id, acting_user_id=alias)
    assert arguments is not None
    assert arguments == {"command": command}
    if isinstance(arguments["command"], dict):
        arguments["command"]["words"].clear()
    assert await tool_approval_arguments(approval_id, acting_user_id=_REQUESTER) == {"command": command}
    assert (await decide_tool_approval(approval_id, acting_user_id=_REQUESTER, approve=True)).status == "decided"
    assert await tool_approval_arguments(approval_id, acting_user_id=_REQUESTER) is None


async def test_approval_arguments_hide_a_card_decided_during_redaction_audit(
    approvals: _Approvals,
    approval_runtime: SimpleNamespace,
) -> None:
    """A decision that finishes during the last history check must hide inline arguments."""
    journal, manager, _heard = approvals
    event_id = await _card(journal, manager, "first")

    async def audit(ref: tuple[str, str], prove: Callable[[bool], Awaitable[bool]]) -> bool:
        assert await prove(False)
        assert (await _approve(manager, event_id, seconds=None)).consumed
        return ref not in await journal.redacted_event_ids((ref,))

    approval_runtime.approval_card_visible = audit
    assert await tool_approval_arguments("card-first", acting_user_id=_REQUESTER) is None


@pytest.mark.parametrize("decide", [False, True], ids=["read", "decide"])
async def test_approval_access_survives_live_store_reload(
    approvals: _Approvals,
    approval_client: SimpleNamespace,
    approval_runtime: SimpleNamespace,
    *,
    decide: bool,
) -> None:
    """Rebinding the principal view during membership lookup does not stop the approval service."""
    journal, manager, _heard = approvals
    await _card(journal, manager, "first")
    cards = journal.principal("router@shared")
    assert cards is not manager.cards

    async def reload_store(room_id: str) -> nio.JoinedMembersResponse:
        reloaded = approval_manager.initialize_approval_store(
            approval_runtime.runtime_paths,
            transport=manager.transport,
            cards=cards,
            recovery=None,
        )
        assert reloaded is manager
        assert manager.cards is cards
        return joined_members_response(room_id, _REQUESTER)

    approval_client.joined_members.side_effect = reload_store
    if decide:
        assert (await decide_tool_approval("card-first", acting_user_id=_REQUESTER, approve=True)).status == "decided"
    else:
        assert await tool_approval_arguments("card-first", acting_user_id=_REQUESTER) == {"command": "first"}


@pytest.mark.parametrize("decide", [False, True], ids=["read", "decide"])
@pytest.mark.parametrize("change", ["no cards", "new manager", "stopped runtime", "new runtime"])
async def test_approval_access_rejects_service_loss_during_membership_lookup(
    approvals: _Approvals,
    approval_client: SimpleNamespace,
    approval_runtime: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    change: str,
    *,
    decide: bool,
) -> None:
    """Neither operation can finish after losing the runtime or its approval service."""
    journal, manager, _heard = approvals
    await _card(journal, manager, "first")

    async def interrupt(room_id: str) -> nio.JoinedMembersResponse:
        if change == "no cards":
            manager.cards = None
        elif change == "new manager":
            await manager.shutdown()
            monkeypatch.setattr(approval_manager, "_MANAGER", _manager(journal, tmp_path))
        elif change == "stopped runtime":
            approval_runtime.running = False
        else:
            bind_plugin_runtime(cast("OrchestratorRuntime", SimpleNamespace(**vars(approval_runtime))))
        return joined_members_response(room_id, _REQUESTER)

    approval_client.joined_members.side_effect = interrupt
    action = partial(decide_tool_approval, approve=True) if decide else tool_approval_arguments
    with pytest.raises(RuntimeError, match="after MindRoom has stopped"):
        await action("card-first", acting_user_id=_REQUESTER)
    card = await journal.principal("router@shared").approvals.approval_card_for_delivery(delivery_id="card-first")
    assert card is not None
    assert not card.decided


async def test_argument_reads_do_not_reveal_missing_expired_or_resolving_cards(
    approvals: _Approvals,
    approval_client: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ineligible cards and wrong requesters fail before any live room lookup."""
    journal, manager, _heard = approvals
    card_event_id = await _card(journal, manager, "first", expires_at_ns=_CARD_DEADLINE_NS)
    assert await tool_approval_arguments("not-a-card", acting_user_id=_REQUESTER) is None
    assert await tool_approval_arguments("card-first", acting_user_id="@other:test") is None
    with manager._claimed_resolution(card_event_id):
        assert await tool_approval_arguments("card-first", acting_user_id=_REQUESTER) is None
    monkeypatch.setattr(plugin_decisions, "time", SimpleNamespace(time_ns=lambda: _CARD_DEADLINE_NS))
    assert await tool_approval_arguments("card-first", acting_user_id=_REQUESTER) is None
    approval_client.joined_members.assert_not_awaited()


@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_reading_arguments_requires_live_room_and_responder_access(
    approvals: _Approvals,
    approval_client: SimpleNamespace,
    approval_runtime: SimpleNamespace,
) -> None:
    """Neither the bot's cached room roster nor live room membership alone grants read access."""
    journal, manager, _heard = approvals
    await _card(journal, manager, "first")
    approval_client.joined_members.return_value = joined_members_response("!room:test")
    assert await tool_approval_arguments("card-first", acting_user_id=_REQUESTER) is None

    approval_client.joined_members.return_value = nio.JoinedMembersError("unavailable", room_id="!room:test")
    with pytest.raises(RuntimeError, match="Could not verify room membership"):
        await tool_approval_arguments("card-first", acting_user_id=_REQUESTER)

    approval_client.joined_members.return_value = joined_members_response("!room:test", _REQUESTER)
    approval_runtime.config.agents["code"].access = ResponderAccessConfig(
        current_room_members=False,
        members_of_rooms=[],
    )
    assert await tool_approval_arguments("card-first", acting_user_id=_REQUESTER) is None
    approval_runtime.config.agents["code"].access = ResponderAccessConfig(
        current_room_members=True,
        members_of_rooms=[],
    )
    with pytest.raises(ReplyMembershipPendingError):
        await tool_approval_arguments("card-first", acting_user_id=_REQUESTER)
    del approval_runtime.config.agents["code"]
    assert await tool_approval_arguments("card-first", acting_user_id=_REQUESTER) is None


@pytest.mark.parametrize(
    ("field", "value", "error", "message"),
    [
        pytest.param("approval_id", 5, TypeError, "must be a str", id="non-string-approval"),
        pytest.param("acting_user_id", None, TypeError, "must be a str", id="non-string-actor"),
        pytest.param("approval_id", "  ", ValueError, "must not be blank", id="blank-approval"),
        pytest.param("acting_user_id", "\n", ValueError, "must not be blank", id="blank-actor"),
    ],
)
async def test_approval_arguments_reject_invalid_ids(
    field: str,
    value: object,
    error: type[Exception],
    message: str,
) -> None:
    """Input is validated before requiring a bound runtime."""
    arguments: dict[str, Any] = {"approval_id": "card-first", "acting_user_id": _REQUESTER, field: value}
    with pytest.raises(error, match=f"^{field} {message}$"):
        await tool_approval_arguments(**arguments)


async def test_approval_arguments_require_live_runtime_outside_tool_calls() -> None:
    """The API is available only in the primary runtime and not from either tool-call context."""
    with pytest.raises(RuntimeError, match="until MindRoom has started"):
        await tool_approval_arguments("card-first", acting_user_id=_REQUESTER)
    message = r"^tool_approval_arguments\(\) cannot be called from a tool call$"
    with bind_current_tool_call(Mock(spec=ToolCall)), pytest.raises(RuntimeError, match=message):
        await tool_approval_arguments("card-first", acting_user_id=_REQUESTER)
    with tool_runtime_context(Mock(spec=ToolRuntimeContext)), pytest.raises(RuntimeError, match=message):
        await tool_approval_arguments("card-first", acting_user_id=_REQUESTER)


_ARGUMENTS_MXC = "mxc://localhost/full-args"
_SIDECAR_SECRET = b"never-return-this-secret"


@pytest.fixture
def sidecar_download(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Intercept the read of approval evidence without contacting Matrix."""
    download = AsyncMock()
    monkeypatch.setattr(approval_events, "download_mxc_bytes", download)
    return download


async def _publish_sidecar_card(
    approvals: _Approvals,
    raw_body: bytes,
    *,
    mode: str,
) -> bytes:
    journal, manager, _heard = approvals
    encrypted = mode == "encrypted"
    media = prepare_media_upload(raw_body, filename="args.json", mimetype="application/json", encrypt=encrypted)

    async def prepare(_room: str, _thread: str | None, content: dict, _sender: str) -> dict:
        content.pop("full_arguments")
        if encrypted:
            content["full_arguments_file"] = media.encrypted_file_content(url=_ARGUMENTS_MXC)
        else:
            info = media.info()
            if mode == "legacy-hashed":
                info["sha256"] = sha256(raw_body).hexdigest()
            content.update(full_arguments_url=_ARGUMENTS_MXC, full_arguments_info=info)
        return content

    manager.transport.prepare_approval_event = prepare
    await _card(journal, manager, "sidecar", command=_LONG_COMMAND)
    return media.data


@pytest.mark.parametrize("mode", ["encrypted", "legacy", "legacy-hashed"])
async def test_approval_arguments_read_a_sidecar_after_rebinding_the_manager(
    approvals: _Approvals,
    approval_client: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    sidecar_download: AsyncMock,
    mode: str,
) -> None:
    """Only the frozen card evidence survives into a fresh approval manager; no fetch of the event is needed."""
    expected = {"command": _LONG_COMMAND}
    raw_body = json.dumps(expected).encode()
    body = await _publish_sidecar_card(approvals, raw_body, mode=mode)
    journal, manager, _heard = approvals
    await manager.shutdown()
    replacement = _manager(journal, tmp_path)
    replacement.transport.sender_bot = manager.transport.sender_bot
    replacement.transport.prove_pending_card = manager.transport.prove_pending_card
    monkeypatch.setattr(approval_manager, "_MANAGER", replacement)
    sidecar_download.return_value = body
    assert await tool_approval_arguments("card-sidecar", acting_user_id=_REQUESTER) == expected
    sidecar_download.assert_awaited_once_with(approval_client, _ARGUMENTS_MXC, max_bytes=len(raw_body))
    assert approval_client.joined_members.await_count == 2


@pytest.mark.parametrize(
    ("raw", "mode", "download_failure"),
    [
        pytest.param(b'{"exact":true}', "encrypted", "extend", id="size"),
        pytest.param(b'{"exact":true}', "encrypted", "corrupt", id="encrypted hash"),
        pytest.param(b'{"exact":true}', "legacy-hashed", "corrupt", id="plaintext hash"),
        pytest.param(_SIDECAR_SECRET, "encrypted", None, id="json"),
        pytest.param(b"[]", "encrypted", None, id="non-object"),
        pytest.param(b'{"exact":true}', "encrypted", "timeout", id="transport"),
    ],
)
async def test_approval_argument_sidecar_failures_do_not_surface_secrets(
    approvals: _Approvals,
    sidecar_download: AsyncMock,
    raw: bytes,
    mode: str,
    download_failure: str | None,
) -> None:
    """An exact byte count, authenticated digest, and valid JSON object all matter."""
    body = await _publish_sidecar_card(approvals, raw, mode=mode)
    if download_failure == "extend":
        body += b"x"
    elif download_failure == "corrupt":
        body = bytes([body[0] ^ 1]) + body[1:]
    elif download_failure == "timeout":
        sidecar_download.side_effect = TimeoutError(_SIDECAR_SECRET.decode())
    sidecar_download.return_value = body
    with pytest.raises(RuntimeError, match="Could not read the full arguments") as error:
        await tool_approval_arguments("card-sidecar", acting_user_id=_REQUESTER)
    assert _SIDECAR_SECRET.decode() not in str(error.value)
    assert error.value.__context__ is None


@pytest.mark.parametrize("change", ["decided", "left", "lost access", "unbound", "manager replaced", "redacted"])
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_approval_arguments_recheck_access_after_sidecar_io(
    approvals: _Approvals,
    approval_client: SimpleNamespace,
    approval_runtime: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    sidecar_download: AsyncMock,
    change: str,
) -> None:
    """Download completion cannot publish evidence under a stale authorization or runtime."""
    body = await _publish_sidecar_card(approvals, b'{"exact":true}', mode="encrypted")
    journal, manager, _heard = approvals

    async def download(_client: nio.AsyncClient, _mxc: str, *, max_bytes: int) -> bytes:
        assert max_bytes == len(body)
        if change == "decided":
            assert (await _approve(manager, "$card-sidecar", seconds=None)).consumed
        elif change == "redacted":
            await _redact_approval_card(journal, "$card-sidecar")
        elif change == "left":
            approval_client.joined_members.return_value = joined_members_response("!room:test")
        elif change == "lost access":
            approval_runtime.config.agents["code"].access = ResponderAccessConfig(
                current_room_members=False,
                members_of_rooms=[],
            )
        elif change == "unbound":
            bind_plugin_runtime(None)
        else:
            await manager.shutdown()
            monkeypatch.setattr(approval_manager, "_MANAGER", _manager(journal, tmp_path))
        return body

    sidecar_download.side_effect = download
    if change in {"unbound", "manager replaced"}:
        with pytest.raises(RuntimeError, match="after MindRoom has stopped"):
            await tool_approval_arguments("card-sidecar", acting_user_id=_REQUESTER)
    else:
        assert await tool_approval_arguments("card-sidecar", acting_user_id=_REQUESTER) is None


async def _redact_approval_card(journal: EventJournalStore, card_event_id: str) -> None:
    """Observe the Matrix redaction under a different journal principal than the card's owner."""
    room = "!room:test"
    await admit(
        journal.principal("observer@shared"),
        "$redaction",
        room_id=room,
        sender="@moderator:test",
        kind=EventKind.REDACTION,
        redacts=card_event_id,
    )
    card = await journal.principal("router@shared").approvals.approval_card_for_delivery(
        delivery_id=card_event_id.removeprefix("$"),
    )
    assert card is not None
    assert card.current
    assert (room, card_event_id) in await journal.redacted_event_ids(((room, card_event_id),))


@pytest.mark.parametrize("sidecar", [False, True], ids=["inline", "encrypted-sidecar"])
async def test_redacted_approval_card_skips_membership_and_evidence_reads(
    approvals: _Approvals,
    approval_client: SimpleNamespace,
    sidecar_download: AsyncMock,
    sidecar: bool,
) -> None:
    """A moderator's redaction hides evidence even if the application approval is still pending."""
    journal, manager, _heard = approvals
    if sidecar:
        await _publish_sidecar_card(approvals, b'{"exact":true}', mode="encrypted")
        event_id = "$card-sidecar"
    else:
        event_id = await _card(journal, manager, "inline")
    await _redact_approval_card(journal, event_id)
    assert await tool_approval_arguments(event_id.removeprefix("$"), acting_user_id=_REQUESTER) is None
    approval_client.joined_members.assert_not_awaited()
    sidecar_download.assert_not_awaited()


def _approval_gap_bot(runtime: _MultiAgentOrchestrator, name: str, client: SimpleNamespace) -> MagicMock:
    user_id = f"@{name}:localhost"
    principal = runtime.event_journal_store().principal(journal_principal_id(name, user_id))
    client.user_id = user_id
    client.room_messages = AsyncMock()
    hydrator = ConversationHydrator(store=principal, runtime=MagicMock(client=client), self_sender=user_id)
    bot = MagicMock(
        agent_name=name,
        matrix_id=SimpleNamespace(full_id=user_id),
        client=client,
        running=True,
        first_sync_complete=True,
        conversation_reader=SimpleNamespace(hydrator=hydrator),
        quiesce_matrix_ingestion=AsyncMock(),
        stop=AsyncMock(),
        deferred_stop_required=False,
        pending_response_owner_count=0,
    )
    bot.journal_principal.return_value = principal
    bot.interactive_projection_ready.return_value = True
    install_bots(runtime, {name: bot})
    return bot


@pytest_asyncio.fixture
async def journal_approval_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[tuple[_MultiAgentOrchestrator, ApprovalManager]]:
    """Bind the plugin to a real journal and orchestration redaction audit."""
    runtime = _MultiAgentOrchestrator(
        runtime_paths=test_runtime_paths(tmp_path),
        config=_config(tmp_path),
        api_enabled=False,
    )
    await runtime._bind_event_journal()
    journal = runtime.event_journal_store()
    manager = _manager(journal, tmp_path)
    transport = runtime._approval_transport
    transport.prepare_approval_event = manager.transport.prepare_approval_event
    transport.pinned_delivery = manager.transport.pinned_delivery
    manager.transport = transport
    runtime.running = True
    bind_plugin_runtime(runtime)
    monkeypatch.setattr(approval_manager, "_MANAGER", manager)
    try:
        yield runtime, manager
    finally:
        bind_plugin_runtime(None)
        await approval_manager.shutdown_approval_manager()
        await runtime.stop()


@pytest.mark.parametrize(
    ("gap", "sidecar"),
    [
        ("redacted", False),
        ("redacted", True),
        ("unavailable", False),
        ("unavailable", True),
        ("clean", False),
        ("observer-gap", True),
        ("observer-first-sync", True),
    ],
)
async def test_approval_arguments_hide_evidence_until_room_history_is_repaired(
    journal_approval_runtime: tuple[_MultiAgentOrchestrator, ApprovalManager],
    approval_client: SimpleNamespace,
    sidecar_download: AsyncMock,
    gap: str,
    sidecar: bool,
) -> None:
    """Use the dashboard's real redaction audit before serving either form of stored approval evidence."""
    room_id = "!room:test"
    runtime, manager = journal_approval_runtime
    journal = runtime.event_journal_store()
    poster = _approval_gap_bot(runtime, "code", approval_client)
    if sidecar:
        sidecar_download.return_value = await _publish_sidecar_card(
            (journal, manager, _Heard()),
            b'{"exact":true}',
            mode="encrypted",
        )
        event_id = "$card-sidecar"
    else:
        event_id = await _card(journal, manager, "inline", command="exact")

    affected = poster
    if gap.startswith("observer-"):
        observer_client = SimpleNamespace(rooms={room_id: nio.MatrixRoom(room_id, "@observer:localhost")})
        affected = _approval_gap_bot(runtime, "observer", observer_client)
    if gap == "observer-first-sync":
        affected.first_sync_complete = False
    else:
        assert await record_room_history_recovery(affected.journal_principal(), room_id) is not None
    events: list[nio.Event] = []
    if gap == "redacted":
        redaction = nio.Event.parse_event(
            {
                "event_id": "$redaction",
                "sender": _REQUESTER,
                "origin_server_ts": 4000,
                "type": "m.room.redaction",
                "redacts": event_id,
                "content": {},
            },
        )
        assert isinstance(redaction, nio.Event)
        events.append(redaction)
    if gap in {"unavailable", "observer-gap"}:
        affected.client.room_messages.side_effect = TimeoutError
    else:
        affected.client.room_messages.return_value = nio.RoomMessagesResponse(room_id, events, "start", None)
    if gap == "clean":
        approval_client.room_get_event = AsyncMock(
            return_value=await _pending_card_point_read(manager, approval_client, event_id),
        )
        approval_client.room_get_state = AsyncMock(
            return_value=_approval_proof_state(room_id, approval_client.user_id, ""),
        )

    result = await tool_approval_arguments(event_id.removeprefix("$"), acting_user_id=_REQUESTER)
    assert result == ({"command": "exact"} if gap == "clean" else None)
    if gap in {"clean", "redacted"}:
        assert await affected.journal_principal().room_history_recovery(room_id) is None
    assert await journal.redacted_event_ids(((room_id, event_id),)) == (
        {(room_id, event_id)} if gap == "redacted" else set()
    )
    if gap == "observer-first-sync":
        affected.client.room_messages.assert_not_awaited()
    else:
        affected.client.room_messages.assert_awaited_once()
    sidecar_download.assert_not_awaited()


def _approval_point_read(source: dict[str, Any], visibility: str) -> nio.RoomGetEventResponse | nio.RoomGetEventError:
    """Reply as Matrix would for one event lookup."""
    if visibility == "encrypted":
        source.update(
            type="m.room.encrypted",
            content={
                "algorithm": "m.megolm.v1.aes-sha2",
                "ciphertext": "ciphertext",
                "session_id": "session",
                "sender_key": "key",
                "device_id": "device",
            },
        )
    elif visibility == "redacted":
        source["unsigned"] = {"redacted_because": {"event_id": "$redaction"}}
    elif visibility == "wrong-sender":
        source["sender"] = "@someone:test"
    elif visibility == "wrong-id":
        source["event_id"] = "$not-the-card"
    elif visibility == "wrong-status":
        source["content"]["status"] = "denied"
    elif visibility == "mismatch":
        source["content"].pop("full_arguments_file")
    return (
        nio.RoomGetEventError("unreadable", "M_FORBIDDEN")
        if visibility == "forbidden"
        else nio.RoomGetEventResponse.from_dict(source)
    )


async def _pending_card_point_read(
    manager: ApprovalManager,
    client: SimpleNamespace,
    event_id: str,
    visibility: str = "inline",
) -> nio.RoomGetEventResponse | nio.RoomGetEventError:
    assert manager.cards is not None
    delivery = await manager.cards.load_matrix_delivery(
        delivery_id=event_id.removeprefix("$"),
        stage=WriteStage.INITIAL,
    )
    assert delivery is not None
    assert delivery.payload is not None
    return _approval_point_read(
        {
            "room_id": delivery.room_id,
            "event_id": event_id,
            "sender": client.user_id,
            "origin_server_ts": 4000,
            "type": "io.mindroom.tool_approval",
            "content": delivery.payload.copy(),
        },
        visibility,
    )


def _approval_proof_state(room_id: str, sender: str, visibility: str) -> nio.RoomGetStateResponse:
    events: list[dict[str, Any]] = [
        {
            "type": "m.room.member",
            "state_key": user_id,
            "event_id": f"$join-{user_id}",
            "sender": user_id,
            "origin_server_ts": 5000 if user_id == _REQUESTER and visibility == "late-join" else 3000,
            "content": {"membership": "join"},
        }
        for user_id in (_REQUESTER, sender)
    ]
    if visibility != "missing-create":
        events.append(
            {
                "type": "m.room.create",
                "state_key": "",
                "event_id": "$create",
                "sender": sender,
                "origin_server_ts": 2000,
                "content": {"room_version": "11"},
            },
        )
    encryption = {
        "type": "m.room.encryption",
        "event_id": "$encryption",
        "sender": sender,
        "origin_server_ts": 2500,
        "state_key": "unrelated",
        "content": {"algorithm": "m.megolm.v1.aes-sha2"},
    }
    match visibility:
        case "joined-history":
            events.append(
                {
                    **encryption,
                    "type": "m.room.history_visibility",
                    "event_id": "$joined-history",
                    "state_key": "",
                    "content": {"history_visibility": "joined"},
                },
            )
        case "nonempty-encryption":
            events.append(encryption)
        case "invalid-encryption":
            return nio.RoomGetStateResponse([*events, {**encryption, "content": []}], room_id)
        case "dropped-encryption":
            encryption.pop("state_key")
            events.append(encryption)
    response = _RoomStateResponse.from_dict(events, room_id)
    assert isinstance(response, nio.RoomGetStateResponse)
    return response


@pytest.mark.parametrize("form", ["inline", "before-download", "during-download", "old-shared"])
async def test_ready_approval_arguments_follow_current_join_history(
    journal_approval_runtime: tuple[_MultiAgentOrchestrator, ApprovalManager],
    approval_client: SimpleNamespace,
    sidecar_download: AsyncMock,
    form: str,
) -> None:
    """A leave and rejoin can hide a card even though both live rosters still list the requester."""
    runtime, manager = journal_approval_runtime
    journal = runtime.event_journal_store()
    room_id = "!room:test"
    _approval_gap_bot(runtime, "code", approval_client)
    if form in {"inline", "old-shared"}:
        event_id = await _card(journal, manager, "inline", command="exact")
    else:
        body = await _publish_sidecar_card((journal, manager, _Heard()), b'{"command":"exact"}', mode="encrypted")
        sidecar_download.return_value = body
        event_id = "$card-sidecar"
    approval_id = event_id.removeprefix("$")
    sender = approval_client.user_id
    approval_client.room_get_event = AsyncMock(
        return_value=await _pending_card_point_read(manager, approval_client, event_id),
    )
    before = _approval_proof_state(room_id, sender, "" if form == "old-shared" else "joined-history")
    after = nio.RoomGetStateResponse(
        [{**event, "origin_server_ts": 5000} if event["state_key"] == _REQUESTER else event for event in before.events],
        room_id,
    )
    approval_client.room_get_state = AsyncMock(return_value=before if form == "during-download" else after)

    async def download(*_args: object, **_kwargs: object) -> bytes:
        approval_client.room_get_state.return_value = after
        return body

    if form == "during-download":
        sidecar_download.side_effect = download
    assert not await runtime.audit_redactions(((room_id, event_id),))
    assert await tool_approval_arguments(approval_id, acting_user_id=_REQUESTER) == (
        {"command": "exact"} if form == "old-shared" else None
    )
    assert sidecar_download.await_count == (1 if form == "during-download" else 0)


@pytest.mark.parametrize(
    ("readiness", "deleted"),
    [("classic-wal", True), ("unobserved-sliding", True), ("unobserved-sliding", False), ("healthy", False)],
)
async def test_approval_arguments_require_fresh_room_evidence_even_without_a_gap(
    journal_approval_runtime: tuple[_MultiAgentOrchestrator, ApprovalManager],
    approval_client: SimpleNamespace,
    sidecar_download: AsyncMock,
    readiness: str,
    deleted: bool,
) -> None:
    """A joined but not yet caught-up bot cannot vouch for the pending card's evidence."""
    runtime, manager = journal_approval_runtime
    room_id, event_id = "!room:test", "$card-sidecar"
    journal = runtime.event_journal_store()
    poster = _approval_gap_bot(runtime, "code", approval_client)
    if readiness == "classic-wal":
        poster.interactive_projection_ready.return_value = False
    elif readiness == "unobserved-sliding":
        observer_client = SimpleNamespace(rooms={room_id: nio.MatrixRoom(room_id, "@observer:localhost")})
        observer = _approval_gap_bot(runtime, "observer", observer_client)
        observer.interactive_projection_ready.return_value = False

    sidecar = await _publish_sidecar_card((journal, manager, _Heard()), b'{"command":"full"}', mode="encrypted")
    response = await _pending_card_point_read(
        manager,
        approval_client,
        event_id,
        "redacted" if deleted else "sidecar",
    )
    approval_client.room_get_event = AsyncMock(return_value=response)
    approval_client.room_get_state = AsyncMock(return_value=_approval_proof_state(room_id, approval_client.user_id, ""))

    async def download(*_args: object, **_kwargs: object) -> bytes:
        assert approval_client.room_get_event.await_count == 1
        return sidecar

    sidecar_download.return_value = sidecar
    if not deleted:
        sidecar_download.side_effect = download

    assert not await runtime.audit_redactions(((room_id, event_id),))
    arguments = await tool_approval_arguments("card-sidecar", acting_user_id=_REQUESTER)
    assert arguments == (None if deleted else {"command": "full"})
    assert sidecar_download.await_count == (0 if deleted else 1)
    if not deleted:
        assert approval_client.room_get_event.await_count == 2


@pytest.mark.parametrize(
    "visibility",
    [
        "inline",
        "nonempty-encryption",
        "sidecar",
        "forbidden",
        "encrypted",
        "redacted",
        "wrong-sender",
        "wrong-id",
        "wrong-status",
        "mismatch",
        "late-join",
        "plaintext-in-encrypted",
        "invalid-encryption",
        "dropped-encryption",
        "missing-create",
        "during-proof",
    ],
)
async def test_approval_arguments_require_exact_card_proof_after_an_exhausted_gap(
    journal_approval_runtime: tuple[_MultiAgentOrchestrator, ApprovalManager],
    approval_client: SimpleNamespace,
    sidecar_download: AsyncMock,
    visibility: str,
) -> None:
    """A bounded room walk cannot vouch for this card, but Matrix can vouch for its exact evidence."""
    runtime, manager = journal_approval_runtime
    room_id = "!room:test"
    poster = _approval_gap_bot(runtime, "code", approval_client)
    principal = poster.journal_principal()
    hydrator = poster.conversation_reader.hydrator
    hydrator.max_requests = 1
    approval_client.room_messages.return_value = nio.RoomMessagesResponse(room_id, [], "start", "next")
    assert await record_room_history_recovery(principal, room_id) is not None
    await hydrator.repair_room_history(room_id)
    recovery = await principal.room_history_recovery(room_id)
    assert recovery is not None
    assert recovery.state is HistoryRecoveryState.TRUNCATED

    journal = runtime.event_journal_store()
    if visibility in {"inline", "nonempty-encryption"}:
        event_id = await _card(journal, manager, "inline", command="exact")
        expected = {"command": "exact"}
    else:
        sidecar_download.return_value = await _publish_sidecar_card(
            (journal, manager, _Heard()),
            b'{"command":"full"}',
            mode="encrypted",
        )
        event_id = "$card-sidecar"
        expected = {"command": "full"}
    approval_id = event_id.removeprefix("$")
    response = await _pending_card_point_read(manager, approval_client, event_id, visibility)
    if visibility in {"sidecar", "late-join", "plaintext-in-encrypted", "invalid-encryption"}:
        approval_client.rooms[room_id].encrypted = True
        assert isinstance(response, nio.RoomGetEventResponse)
        response.event.decrypted = visibility != "plaintext-in-encrypted"
    approval_client.room_get_event = AsyncMock(return_value=response)
    approval_client.room_get_state = AsyncMock(
        return_value=_approval_proof_state(room_id, approval_client.user_id, visibility),
    )
    if visibility == "during-proof":

        async def redact_during_final_proof(
            _room: str,
            _event_id: str,
        ) -> nio.RoomGetEventResponse | nio.RoomGetEventError:
            if sidecar_download.await_count:
                await _redact_approval_card(journal, event_id)
            return response

        approval_client.room_get_event.side_effect = redact_during_final_proof

    ref = (room_id, event_id)
    assert await runtime.audit_redactions((ref,)) == {ref}
    results = [await tool_approval_arguments(approval_id, acting_user_id=_REQUESTER) for _ in range(2)]
    assert (await decide_tool_approval(approval_id, acting_user_id=_REQUESTER, approve=False)).status == "decided"
    assert results == (
        [expected, expected] if visibility in {"inline", "nonempty-encryption", "sidecar"} else [None, None]
    )
    assert sidecar_download.await_count == {"sidecar": 2, "during-proof": 1}.get(visibility, 0)
    assert await principal.room_history_recovery(room_id) == recovery
    approval_client.room_messages.assert_awaited_once()
