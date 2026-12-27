"""Approvals granted while scheduling one tool call, spent once when its agent runs the stored call."""

from __future__ import annotations

import asyncio
import json
import threading
import weakref
from collections.abc import AsyncIterator, Iterator, Sequence  # noqa: TC003 - tool schema reads annotations at runtime
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, cast
from unittest.mock import AsyncMock, patch

import nio
import pytest

from mindroom.agent_loop.model_loop import EMPTY_REQUEST, NO_HOOKS
from mindroom.agent_loop.run import resume_agent
from mindroom.agent_loop.tools import offered_toolkits
from mindroom.agents import create_agent
from mindroom.approval import manager as approval_manager
from mindroom.approval.inbound import _parse_approval_response_event
from mindroom.approval.manager import ToolApprovalTransportError
from mindroom.approval.tool_approval import scheduled_call_offers_any_arguments
from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig
from mindroom.config.main import Config
from mindroom.config.models import BackgroundToolJobsConfig, ModelConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.custom_tools.chat_ui import ChatUITools
from mindroom.custom_tools.matrix_message import MatrixMessageTools
from mindroom.custom_tools.scheduler import SchedulerTools
from mindroom.custom_tools.serper import SerperTools
from mindroom.custom_tools.thread_model import ThreadModelTools
from mindroom.entity_resolution import entity_identity_registry
from mindroom.event_journal.approval_calls import ApprovalCall, CallKey, approval_arguments_digest
from mindroom.event_journal.identity import journal_principal_id
from mindroom.event_journal.models import EventClass, EventKind, InboundEvent, MatrixDelivery
from mindroom.event_journal.scheduled_approvals import ScheduledCallClaim, scheduled_call_run_id
from mindroom.goal_mode import REFUSED_GOAL_START_TOOL_OFFER, START_GOAL_TOOL_OFFER
from mindroom.hooks.context import HookBindings, ToolAfterCallContext, ToolBeforeCallContext
from mindroom.hooks.decorators import hook
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.types import EVENT_TOOL_AFTER_CALL, EVENT_TOOL_BEFORE_CALL
from mindroom.llm.media import Image  # noqa: TC001 - tool schema reads annotations at runtime
from mindroom.llm.provider import Capabilities
from mindroom.llm.runs import RunRecord, RunStatus, ToolExecution
from mindroom.mcp.config import MCPServerConfig
from mindroom.message_target import MessageTarget
from mindroom.reply_lifecycle import WriteStage as DeliveryStage
from mindroom.response_sources import ResponseSources
from mindroom.scheduling.errors import SchedulingError
from mindroom.scheduling.executor import ScheduledWorkflowOutcome
from mindroom.scheduling.scheduled_tool_calls import bind_live_tools, prepare_scheduled_call, unschedulable_reason
from mindroom.scheduling.tasks import (
    ScheduledTaskRecord,
    ScheduledWorkflow,
    _parse_scheduled_task_record,
    cancel_scheduled_task,
    save_edited_scheduled_task,
    scheduled_call_workflow_digest,
)
from mindroom.tool_approval_grants import ANY_ARGUMENTS, EXACT_ARGUMENTS, ScheduledCallBinding, canonical_arguments
from mindroom.tool_jobs.execution import agent_tool_middleware
from mindroom.tool_system.authoring import Toolkit, passthrough_tool
from mindroom.tool_system.invocation import CallResult, ToolCall, ToolCallContext, run_tool_call
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.output_files import ToolOutputFilePolicy
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import (
    ToolRuntimeContext,
    tool_runtime_context,
)
from mindroom.tool_system.tool_function import ToolGate, ToolOutcome
from mindroom.tool_system.toolkits import adapt_callable, adapt_toolkit, configure_toolkit_functions
from mindroom.workers.runtime import idle_worker_cleanup_owner
from tests.agent_loop import helpers as loop
from tests.agent_tool_helpers import detached_policy
from tests.approval_card_helpers import card_is_terminal, pending_card
from tests.approval_continuation_helpers import approval_continuation
from tests.auxiliary_shell_helpers import scratch_runtime_paths
from tests.chat_ui_contract_fixture import make_chat_ui_context, sent_chat_ui_content
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.journal_membership_helpers import admit_room_membership
from tests.reply_span_helpers import paused_for_approval
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_matrix_client_mock,
    runtime_paths_for,
    test_runtime_paths,
)
from tests.scheduling_helpers import (
    joined_member_state,
    persist_schedule_writer,
    run_once_task,
    schedule_runtime_paths,
    scheduled_task_runtime,
    scheduled_task_state_event,
    scheduling_bot,
    serve_room_schedule_state,
    serve_stored_task,
)
from tests.scripted_agent_helpers import registered_toolkit
from tests.support.approvals import (
    approval_manager_for_test,
    handle_card_response_for_test,
    initialize_approval_store_for_test,
)
from tests.support.common import gc_paused
from tests.support.turn_mocks import install_model_providers
from tests.test_scheduler_tool import _bind_runtime_paths, _make_context
from tests.test_tool_hooks import _plugin
from tests.tool_approval_helpers import (
    gated_functions,
    judge_test_tool_function_as_shell,
    scheduled_call_approvals,
    timed_out_judge,
)
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from contextlib import AbstractContextManager

    from mindroom.agent_loop.build import AgentBuild
    from mindroom.approval.manager import ApprovalActionResult, ApprovalManager
    from mindroom.event_journal.approval_continuations import ApprovalContinuation
    from mindroom.event_journal.scheduled_approvals import ScheduledCallRefusal
    from mindroom.event_journal.store import EventJournalStore
    from mindroom.scheduling.runtime import ScheduledTaskRuntime
    from mindroom.tool_jobs.execution_authority import JobTool
    from mindroom.tool_system.invocation import ToolMiddleware, ToolNext
    from mindroom.tool_system.tool_function import ToolFunction
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity
    from mindroom.workers.models import WorkerHandle, WorkerSpec

_ROOM = "!room:test"
_THREAD = "$thread"
_REQUESTER = "@human:test"
_AGENT = "code"
_TOOLKIT = "slack"
_MIRRORED_TOOLKIT = "slack_mirror"
_TASK = "task-1"
_SCHEDULED_CARD = "$scheduled-approval:" + _TASK
_RECEIPT = "scheduled-receipt:" + _TASK
_ARGUMENTS: dict[str, object] = {"channel": "U123", "text": "Good morning!"}
_OTHER_ARGUMENTS: dict[str, object] = {"channel": "U999", "text": "Other"}


def _manager(journal: EventJournalStore, tmp_path: Path, sent: list[MatrixDelivery]) -> ApprovalManager:
    async def prepare(_room: str, _thread: str | None, content: dict, _sender_entity: str) -> dict:
        return content

    async def send(delivery: MatrixDelivery) -> str:
        sent.append(delivery)
        return "$" + delivery.delivery_id + ("-edit" if delivery.stage is DeliveryStage.FINAL else "")

    return approval_manager_for_test(
        test_runtime_paths(tmp_path),
        cards=journal.principal("router@shared"),
        prepare_approval_event=prepare,
        send_approval_delivery=send,
        sender_bot=lambda _entity_name, _room_id: object(),
    )


def _binding(*, execute_at: datetime | None = None) -> ScheduledCallBinding:
    return ScheduledCallBinding(
        task_id=_TASK,
        room_id=_ROOM,
        thread_id=_THREAD,
        requester_id=_REQUESTER,
        agent_name=_AGENT,
        toolkit_name=_TOOLKIT,
        tool_name="post_slack_message",
        arguments_json=canonical_arguments(_ARGUMENTS),
        workflow_digest="workflow",
        execute_at_ns=int((execute_at or datetime.now(UTC) + timedelta(minutes=1)).timestamp() * 1_000_000_000),
    )


async def _schedule(
    manager: ApprovalManager,
    *,
    execute_at: datetime | None = None,
    any_arguments_offered: bool = False,
    approver: str = _REQUESTER,
) -> bool:
    return await manager.request_scheduled_call_approval(
        _binding(execute_at=execute_at),
        approver_user_id=approver,
        scheduled_for_text="9:00 AM EDT",
        any_arguments_offered=any_arguments_offered,
    )


async def _arm(
    manager: ApprovalManager,
    workflow_digest: str = "workflow",
    *,
    any_arguments_allowed: bool = True,
) -> str:
    return await manager.arm_scheduled_call_approval(
        _TASK,
        workflow_digest,
        any_arguments_allowed=any_arguments_allowed,
    )


async def _decide(
    manager: ApprovalManager,
    status: str,
    *,
    scheduled_scope: str | None = None,
    sender: str = _REQUESTER,
) -> ApprovalActionResult:
    return await handle_card_response_for_test(
        manager,
        room_id=_ROOM,
        sender_id=sender,
        card_event_id=_SCHEDULED_CARD,
        status=status,
        authorize_responder=lambda _agent: True,
        scheduled_scope=scheduled_scope,
    )


async def _claim(
    manager: ApprovalManager,
    *,
    arguments: dict[str, object] | None = None,
    **claimant: str,
) -> ScheduledCallClaim | ScheduledCallRefusal | None:
    """Claim the stored call as its agent would, optionally from elsewhere or with other arguments."""
    call = await manager.scheduled_call(_TASK)
    assert call is not None
    arguments_json = call.arguments_json if arguments is None else canonical_arguments(arguments)
    return await manager.claim_scheduled_call(
        replace(call, **claimant),
        arguments_json=arguments_json,
        approver_user_id=_REQUESTER,
    )


async def _armed(manager: ApprovalManager, *, scope: str | None = None) -> None:
    assert await _schedule(manager, any_arguments_offered=scope is not None)
    assert (await _decide(manager, "approved", scheduled_scope=scope)).consumed is True
    assert await _arm(manager) == "armed"


async def _ordinary_card(
    journal: EventJournalStore,
    manager: ApprovalManager,
    name: str,
    *,
    function: str = "post_slack_message",
    arguments: dict[str, object] | None = None,
) -> ApprovalContinuation:
    """Pause one agent run on a gated call made directly, which asks for approval the ordinary way."""
    arguments = _ARGUMENTS if arguments is None else arguments
    responder = journal.principal(journal_principal_id("agent", _AGENT))
    await responder.admit(
        InboundEvent(
            event_id="$source-" + name,
            room_id=_ROOM,
            thread_id=_THREAD,
            kind=EventKind.MESSAGE,
            event_class=EventClass.ACTIONABLE,
            sender=_REQUESTER,
            origin_server_ts=1000,
            source={"type": "m.room.message", "content": {"msgtype": "m.text", "body": "send it"}},
        ),
    )
    continuation = approval_continuation(
        approval_id=name,
        run_id="run-" + name,
        session_id="session-" + name,
        entity_name=_AGENT,
        room_id=_ROOM,
        thread_id=_THREAD,
        requester_id=_REQUESTER,
        response_event_id="$waiting-" + name,
        sources=ResponseSources(("$source-" + name,), ("$source-" + name,)),
        calls=(
            ApprovalCall(
                tool_call_id="call-" + name,
                tool_name=function,
                invoking_agent=_AGENT,
                expires_at_ns=9_000_000_000_000_000_000,
                human_approval_required=True,
                arguments_digest=approval_arguments_digest(arguments),
            ),
        ),
        state="waiting",
        runtime_generation="runtime",
    )
    assert await paused_for_approval(responder, continuation) is not None
    card = await manager.prepare_reply_card(
        approval_id="card-" + name,
        continuation_id=name,
        continuation_generation=0,
        entity_name=_AGENT,
        response_event_id=continuation.response_event_id,
        tool_call_id="call-" + name,
        tool_name=function,
        arguments=arguments,
        room_id=_ROOM,
        requester_id=_REQUESTER,
        approver_user_id=_REQUESTER,
        expires_at_ns=9_000_000_000_000_000_000,
        agent_name=_AGENT,
        thread_id=_THREAD,
        grant_operation=None,
    )
    assert card is not None
    assert await manager.reserve_and_publish(
        continuation_principal_id=responder.principal_id,
        continuation_id=name,
        continuation_generation=0,
        cards=(card,),
    )
    stored = await responder.approvals.approval_continuation(name)
    assert stored is not None
    return stored


async def _binding_column(journal: EventJournalStore, column: str) -> object:
    row = await journal.backend.read(
        lambda transaction: transaction.fetchone(
            f"SELECT {column} AS value FROM scheduled_call_approvals WHERE task_id = ?",  # noqa: S608 - test column
            (_TASK,),
        ),
    )
    return None if row is None else row["value"]


@pytest.mark.asyncio
async def test_scheduling_card_shows_the_stored_call_and_send_time(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    """The requester reviews the real tool, its arguments, and when it will run."""
    journal = journal_database()
    sent: list[MatrixDelivery] = []
    manager = _manager(journal, tmp_path, sent)
    execute_at = datetime(2030, 1, 2, 14, 0, tzinfo=UTC)
    try:
        assert await _schedule(manager, execute_at=execute_at)
        [card] = sent
        assert card.stage is DeliveryStage.INITIAL
        assert card.thread_id == _THREAD
        assert card.payload["tool_name"] == "post_slack_message"
        assert card.payload["arguments"] == _ARGUMENTS
        assert card.payload["approval_target"] == "scheduled_call"
        assert card.payload["scheduled_task_id"] == _TASK
        assert card.payload["scheduled_for"] == "2030-01-02T14:00:00+00:00"
        assert card.payload["expires_at"] == "2030-01-02T14:00:00+00:00"
        assert card.payload["body"] == "🔒 Approval required: post_slack_message (scheduled for 9:00 AM EDT)"
        assert "auto_approve_options" not in card.payload
        stored = await pending_card(
            journal.principal("router@shared").approvals,
            room_id=_ROOM,
            card_event_id=_SCHEDULED_CARD,
        )
        assert stored is not None
        assert stored.owner_kind == "scheduled"
        call = await manager.scheduled_call(_TASK)
        assert call is not None
        assert call.toolkit_name == _TOOLKIT
        assert call.arguments_json == canonical_arguments(_ARGUMENTS)
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_armed_approval_is_spent_once_with_its_receipt(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    """Claiming the stored call publishes an approved receipt; a second claim is refused."""
    journal = journal_database()
    sent: list[MatrixDelivery] = []
    manager = _manager(journal, tmp_path, sent)
    try:
        await _armed(manager)
        sent.clear()

        claimed = await _claim(manager)

        assert isinstance(claimed, ScheduledCallClaim)
        assert claimed.tool_name == "post_slack_message"
        assert claimed.toolkit_name == _TOOLKIT
        assert claimed.arguments_json == canonical_arguments(_ARGUMENTS)
        [receipt] = sent
        assert receipt.delivery_id == _RECEIPT
        assert receipt.stage is DeliveryStage.INITIAL
        assert receipt.thread_id == _THREAD
        assert receipt.payload["status"] == "approved"
        assert receipt.payload["approvable"] is False
        assert receipt.payload["resolved_by"] == _REQUESTER
        assert receipt.payload["arguments"] == _ARGUMENTS
        assert receipt.payload["scheduled_task_id"] == _TASK
        provenance = receipt.payload["approval_provenance"]
        assert provenance == claimed.provenance
        assert provenance["kind"] == "scheduled_approval"
        assert provenance["task_id"] == _TASK
        assert provenance["approved_by"] == _REQUESTER
        assert provenance["approved_at"] is not None
        assert provenance["approval_card_event_id"] == _SCHEDULED_CARD
        assert provenance["scope"] == "exact_arguments"
        assert provenance["arguments_digest"] == approval_arguments_digest(_ARGUMENTS)
        cards = journal.principal("router@shared")
        assert await card_is_terminal(cards.approvals, room_id=_ROOM, card_event_id="$" + _RECEIPT)

        assert await _claim(manager) == "used"
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_scheduled_named_shell_approval_stays_bound_to_scratch(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    """The named shell's exact scheduled approval cannot be spent after switching to workspace workers."""
    journal = journal_database()
    sent: list[MatrixDelivery] = []
    manager = _manager(journal, tmp_path, sent)
    ordinary = replace(
        manager.runtime_paths,
        process_env={**manager.runtime_paths.process_env, "MINDROOM_WORKER_BACKEND": "kubernetes"},
    )
    scratch = replace(
        ordinary,
        process_env={
            **ordinary.process_env,
            "MINDROOM_KUBERNETES_SCRATCH_WORKER_URL_TEMPLATE": "https://{worker}.example.org",
        },
    )
    manager.runtime_paths = scratch
    binding = replace(
        _binding(),
        toolkit_name="shell",
        tool_name="run_shell_command",
        arguments_json=canonical_arguments({"args": "pwd", "worker": "build"}),
    )
    try:
        assert await manager.request_scheduled_call_approval(
            binding,
            approver_user_id=_REQUESTER,
            scheduled_for_text="9:00 AM EDT",
            any_arguments_offered=True,
        )
        [card] = sent
        assert (await _decide(manager, "approved")).consumed
        assert await _arm(manager) == "armed"
        sent.clear()
        manager.runtime_paths = ordinary
        assert await _claim(manager) == "placement"
        assert sent == []
        manager.runtime_paths = scratch
        assert isinstance(await _claim(manager), ScheduledCallClaim)
        assert card.payload["arguments"]["sandbox"] is True
        assert "scheduled_scope_options" not in card.payload
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_concurrent_claims_spend_the_approval_once(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    """Two claims racing for the same task run the call at most once."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    try:
        await _armed(manager)

        results = await asyncio.gather(_claim(manager), _claim(manager))

        assert sorted(isinstance(result, ScheduledCallClaim) for result in results) == [False, True]
        assert "used" in results
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_outcome_is_recorded_once_and_unknown_until_then(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    """A claimed call has no outcome until it returns, and its first recorded outcome stands."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    try:
        await _armed(manager)
        await manager.record_scheduled_call_outcome(_TASK, "completed")
        assert await _binding_column(journal, "outcome") is None

        assert isinstance(await _claim(manager), ScheduledCallClaim)
        assert await _binding_column(journal, "outcome") is None
        await manager.record_scheduled_call_outcome(_TASK, "failed")
        await manager.record_scheduled_call_outcome(_TASK, "completed")

        assert await _binding_column(journal, "outcome") == "failed"
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_consumed_receipt_retires_into_a_terminal_tombstone(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    """Approval maintenance retires the delivered receipt but still recognizes actions on it."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    try:
        await _armed(manager)
        assert isinstance(await _claim(manager), ScheduledCallClaim)
        cards = journal.principal("router@shared")

        await cards.approvals.maintain_automatic_approvals()

        remaining = await journal.backend.read(
            lambda transaction: transaction.fetchone(
                "SELECT 1 AS present FROM matrix_delivery_outbox WHERE delivery_id = ?",
                (_RECEIPT,),
            ),
        )
        assert remaining is None
        assert await card_is_terminal(cards.approvals, room_id=_ROOM, card_event_id="$" + _RECEIPT)
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("armed", "claim", "refusal"),
    [
        (False, {}, "not_armed"),
        (True, {"arguments": {"channel": "U123", "text": "Good morning!!"}}, "arguments"),
        (True, {"arguments": _OTHER_ARGUMENTS}, "arguments"),
        (True, {"thread_id": "$other-thread"}, "elsewhere"),
        (True, {"room_id": "!other:test"}, "elsewhere"),
        (True, {"requester_id": "@other:test"}, "elsewhere"),
        (True, {"agent_name": "other"}, "elsewhere"),
        (True, {"toolkit_name": "other_slack"}, "elsewhere"),
        (True, {"tool_name": "delete_slack_message"}, "elsewhere"),
    ],
    ids=[
        "unarmed",
        "changed-text",
        "changed-destination",
        "other-thread",
        "other-room",
        "other-requester",
        "other-agent",
        "other-toolkit",
        "other-tool",
    ],
)
async def test_anything_but_the_armed_stored_call_is_refused(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
    armed: bool,
    claim: dict,
    refusal: str,
) -> None:
    """An exact approval spends only for its own agent, conversation, and stored arguments."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    try:
        assert await _schedule(manager)
        await _decide(manager, "approved")
        if armed:
            assert await _arm(manager) == "armed"

        assert await _claim(manager, **claim) == refusal
        assert isinstance(await _claim(manager), ScheduledCallClaim) is armed
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("decision", "refusal"),
    [(None, "not_approved"), ("denied", "not_approved")],
    ids=["pending", "denied"],
)
async def test_unapproved_card_is_refused(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
    decision: str | None,
    refusal: str,
) -> None:
    """Without the requester's approval nothing is spent."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    try:
        assert await _schedule(manager)
        if decision is not None:
            await _decide(manager, decision)

        assert await _claim(manager) == refusal
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_claim_long_after_the_send_time_is_refused(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    """An approval armed in time but claimed outside its window is not spent."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    try:
        await _armed(manager)
        await journal.backend.write(
            lambda transaction: transaction.execute(
                "UPDATE scheduled_call_approvals SET execute_at_ns = 0 WHERE task_id = ?",
                (_TASK,),
            ),
        )

        call = await manager.scheduled_call(_TASK)
        assert call is not None
        result = await manager.claim_scheduled_call(
            replace(call, execute_at_ns=0),
            arguments_json=call.arguments_json,
            approver_user_id=_REQUESTER,
        )
        assert result == "late"
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_arming_requires_an_approved_unchanged_task_firing_on_time(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    """A task without a card reports none; an undecided card or an edited task stays unarmed, and only approval arms."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    try:
        assert await _arm(manager) == "none"
        assert await _schedule(manager)
        assert await _arm(manager) == "unarmed"
        await _decide(manager, "approved")
        assert await _arm(manager, "edited-workflow") == "unarmed"
        assert await _arm(manager) == "armed"
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_approval_far_from_the_send_time_does_not_arm(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    """A task firing outside the window around its approved time does not arm."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    try:
        assert await _schedule(manager, execute_at=datetime.now(UTC) + timedelta(minutes=16))
        await _decide(manager, "approved")
        assert await _arm(manager) == "unarmed"
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_denied_card_reports_denied_unless_the_task_changed(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    """A denial cancels that exact send, while an edited task fires with today's approval."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    try:
        assert await _schedule(manager)
        await _decide(manager, "denied")
        assert await _arm(manager) == "denied"
        assert await _arm(manager, "edited-workflow") == "unarmed"
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_cancelling_the_task_denies_its_pending_card(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    """No live approval card outlives its cancelled schedule."""
    journal = journal_database()
    sent: list[MatrixDelivery] = []
    manager = _manager(journal, tmp_path, sent)
    try:
        assert await _schedule(manager)
        sent.clear()

        await manager.withdraw_scheduled_call_approval(_TASK, reason="Schedule cancelled.")

        cards = journal.principal("router@shared")
        decision = await cards.approvals.detached_decision(CallKey.detached(scheduled_call_run_id(_TASK), _TASK))
        assert decision is not None
        assert decision.status == "denied"
        assert decision.reason == "Schedule cancelled."
        assert [delivery.stage for delivery in sent] == [DeliveryStage.FINAL]
        assert sent[0].payload["status"] == "denied"
        assert await _arm(manager) == "unarmed"
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("returns", [False, True], ids=["left", "left-and-rejoined"])
async def test_approval_is_not_spent_once_the_asking_agent_left_the_room(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
    returns: bool,
) -> None:
    """An approval the agent asked for in one membership of the room is not spent after that membership ended."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    manager.transport.responder_principal_id = lambda entity_name: entity_name + "@shared"
    asker = journal.principal(_AGENT + "@shared")
    await admit_room_membership(asker, _ROOM, "join")
    try:
        await _armed(manager)

        await admit_room_membership(asker, _ROOM, "leave")
        if returns:
            await admit_room_membership(asker, _ROOM, "join")

        assert await _claim(manager) == "left_room"
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_approval_asked_for_after_the_agent_rejoined_is_spent_in_that_membership(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    """An agent that left and rejoined before it asked spends the approval in the membership it asked in."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    asker = journal.principal(_AGENT + "@shared")
    for membership in ("join", "leave", "join"):
        await admit_room_membership(asker, _ROOM, membership)
    try:
        await _armed(manager)

        assert isinstance(await _claim(manager), ScheduledCallClaim)
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_approval_is_spent_while_the_asking_agent_stays_after_the_owner_account_left(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    """The owner account leaving the room does not void an approval an agent that stays there asked for."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    manager.transport.responder_principal_id = lambda entity_name: entity_name + "@shared"
    await admit_room_membership(journal.principal(_AGENT + "@shared"), _ROOM, "join")
    try:
        await _armed(manager)

        await admit_room_membership(journal.principal("router@shared"), _ROOM, "leave")

        assert isinstance(await _claim(manager), ScheduledCallClaim)
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_direct_call_to_the_tool_still_asks_for_approval(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    """An armed scheduled approval approves nothing but its own claim; calling the tool directly asks as usual."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    try:
        await _armed(manager)

        direct = await _ordinary_card(journal, manager, "direct")

        assert direct.calls[0].decision is None
        assert (
            await pending_card(
                journal.principal("router@shared").approvals,
                room_id=_ROOM,
                card_event_id="$card-direct",
            )
            is not None
        )
        assert isinstance(await _claim(manager), ScheduledCallClaim)
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("offered", [True, False])
async def test_scheduling_card_offers_any_arguments_only_when_asked(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
    offered: bool,
) -> None:
    """Cards always state the send window and offer the broader scope only when it is allowed."""
    journal = journal_database()
    sent: list[MatrixDelivery] = []
    manager = _manager(journal, tmp_path, sent)
    try:
        assert await _schedule(manager, any_arguments_offered=offered)
        [card] = sent
        assert card.payload["scheduled_window_seconds"] == 900
        assert card.payload.get("scheduled_scope_options") == (
            ["exact_arguments", "any_arguments"] if offered else None
        )
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_any_arguments_approval_runs_one_call_with_different_arguments(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    """The broader scope accepts other arguments for the same stored tool, still only once."""
    journal = journal_database()
    sent: list[MatrixDelivery] = []
    manager = _manager(journal, tmp_path, sent)
    try:
        await _armed(manager, scope="any_arguments")
        decision = next(delivery for delivery in sent if delivery.stage is DeliveryStage.FINAL)
        assert decision.payload["scheduled_scope"] == "any_arguments"
        sent.clear()

        claimed = await _claim(manager, arguments=_OTHER_ARGUMENTS)

        assert isinstance(claimed, ScheduledCallClaim)
        assert claimed.arguments_json == canonical_arguments(_OTHER_ARGUMENTS)
        [receipt] = sent
        assert receipt.payload["arguments"] == _OTHER_ARGUMENTS
        assert receipt.payload["approval_provenance"]["scope"] == "any_arguments"
        assert receipt.payload["approval_provenance"]["arguments_digest"] == approval_arguments_digest(
            _OTHER_ARGUMENTS,
        )
        assert await _claim(manager) == "used"
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_exact_approval_is_recorded_as_exact_scope(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    """An approval without a scope, such as a reaction, covers only the stored arguments."""
    journal = journal_database()
    sent: list[MatrixDelivery] = []
    manager = _manager(journal, tmp_path, sent)
    try:
        assert await _schedule(manager, any_arguments_offered=True)
        await _decide(manager, "approved")
        decision = next(delivery for delivery in sent if delivery.stage is DeliveryStage.FINAL)
        assert decision.payload["scheduled_scope"] == "exact_arguments"
        await _arm(manager)

        assert await _claim(manager, arguments=_OTHER_ARGUMENTS) == "arguments"
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_disabling_any_arguments_narrows_an_existing_approval(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    """Turning the broader scope off applies to approvals already given, which then run the stored call."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    try:
        assert await _schedule(manager, any_arguments_offered=True)
        await _decide(manager, "approved", scheduled_scope="any_arguments")
        assert await _arm(manager, any_arguments_allowed=False) == "armed"

        assert await _claim(manager, arguments=_OTHER_ARGUMENTS) == "arguments"
        assert isinstance(await _claim(manager), ScheduledCallClaim)
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("offered", "status", "scope"),
    [
        (False, "approved", "any_arguments"),
        (True, "denied", "any_arguments"),
        (True, "approved", "everything"),
    ],
    ids=["not-offered", "with-denial", "unknown-scope"],
)
async def test_unoffered_or_malformed_scope_is_ignored(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
    offered: bool,
    status: str,
    scope: str,
) -> None:
    """A scope the card did not offer, or one sent with a denial, does not decide the card."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    try:
        assert await _schedule(manager, any_arguments_offered=offered)

        result = await _decide(manager, status, scheduled_scope=scope)

        assert result.consumed is False
        assert await _arm(manager) == "unarmed"
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_scope_is_ignored_on_an_ordinary_approval_card(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    """Only scheduling-time cards accept a scheduled scope."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    try:
        await _ordinary_card(journal, manager, "plain")

        result = await handle_card_response_for_test(
            manager,
            room_id=_ROOM,
            sender_id=_REQUESTER,
            card_event_id="$card-plain",
            status="approved",
            authorize_responder=lambda _agent: True,
            scheduled_scope="any_arguments",
        )

        assert result.consumed is False
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_cancelling_an_armed_task_revokes_its_approval(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    """A task cancelled after it armed cannot spend its approval."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    try:
        await _armed(manager)

        await manager.withdraw_scheduled_call_approval(_TASK, reason="Schedule cancelled.")

        assert await _claim(manager) == "withdrawn"
        assert await _arm(manager) == "unarmed"
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_only_the_requesters_denial_skips_the_send(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    """A card MindRoom denies on its own, such as on room departure, does not skip the send."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    try:
        assert await _schedule(manager)
        await admit_room_membership(journal.principal("router@shared"), _ROOM, "leave")

        assert await _arm(manager) == "unarmed"
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_approval_maintenance_prunes_old_bindings_after_their_receipts_retire(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    """Retention runs with periodic approval maintenance and outlives no delivery it still explains."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    cards = journal.principal("router@shared")

    try:
        await _armed(manager)
        assert isinstance(await _claim(manager), ScheduledCallClaim)
        await journal.backend.write(
            lambda transaction: transaction.execute(
                "UPDATE scheduled_call_approvals SET execute_at_ns = 0 WHERE task_id = ?",
                (_TASK,),
            ),
        )
        await journal.backend.write(
            lambda transaction: transaction.execute(
                "UPDATE matrix_delivery_outbox SET acknowledged_event_id = NULL WHERE delivery_id = ?",
                (_RECEIPT,),
            ),
        )

        await cards.approvals.maintain_automatic_approvals()
        assert await _binding_column(journal, "task_id") == _TASK

        await journal.backend.write(
            lambda transaction: transaction.execute(
                "UPDATE matrix_delivery_outbox SET acknowledged_event_id = ? WHERE delivery_id = ?",
                ("$" + _RECEIPT, _RECEIPT),
            ),
        )
        await manager.recover_cards_on_startup()

        assert await _binding_column(journal, "task_id") is None
        assert await card_is_terminal(cards.approvals, room_id=_ROOM, card_event_id="$" + _RECEIPT)
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_receipt_names_the_account_that_approved_the_card(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    """When the requester's alias maps to another account, the audit trail names the account that clicked."""
    journal = journal_database()
    sent: list[MatrixDelivery] = []
    manager = _manager(journal, tmp_path, sent)
    try:
        assert await _schedule(manager, approver="@canonical:test")
        assert (await _decide(manager, "approved", sender="@canonical:test")).consumed is True
        assert await _arm(manager) == "armed"
        sent.clear()

        assert isinstance(await _claim(manager), ScheduledCallClaim)

        [receipt] = sent
        assert receipt.payload["resolved_by"] == "@canonical:test"
        assert receipt.payload["approval_provenance"]["approved_by"] == "@canonical:test"
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "abandon",
    [
        "UPDATE matrix_delivery_outbox SET acknowledged_event_id = NULL, retired = 1 WHERE delivery_id = ?",
        "UPDATE matrix_delivery_outbox SET acknowledged_event_id = NULL, permanent_failure_reason = 'gone' "
        "WHERE delivery_id = ?",
    ],
    ids=["retired", "permanently-failed"],
)
async def test_receipt_that_will_never_be_sent_does_not_block_pruning(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
    abandon: str,
) -> None:
    """A receipt abandoned before Matrix accepted it, such as after the router left, needs no binding."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    try:
        await _armed(manager)
        assert isinstance(await _claim(manager), ScheduledCallClaim)
        await journal.backend.write(lambda transaction: transaction.execute(abandon, (_RECEIPT,)))
        await journal.backend.write(
            lambda transaction: transaction.execute(
                "UPDATE scheduled_call_approvals SET execute_at_ns = 0 WHERE task_id = ?",
                (_TASK,),
            ),
        )

        await manager.recover_cards_on_startup()

        assert await _binding_column(journal, "task_id") is None
        receipt = await journal.backend.read(
            lambda transaction: transaction.fetchone(
                "SELECT 1 AS present FROM matrix_delivery_outbox WHERE delivery_id = ?",
                (_RECEIPT,),
            ),
        )
        assert receipt is None
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_withdrawn_bindings_are_pruned_without_waiting_for_their_send_time(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    """A far-future call cancelled long ago does not keep its binding until the original send time."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    try:
        assert await _schedule(manager, execute_at=datetime.now(UTC) + timedelta(days=3650))
        await manager.withdraw_scheduled_call_approval(_TASK, reason="Schedule cancelled.")
        await journal.backend.write(
            lambda transaction: transaction.execute(
                "UPDATE scheduled_call_approvals SET revoked_at_ns = 1 WHERE task_id = ?",
                (_TASK,),
            ),
        )

        await manager.recover_cards_on_startup()

        assert await _binding_column(journal, "task_id") is None
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_republished_scheduled_receipt_alias_stays_terminal(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    """A second physical copy of a scheduled-call receipt is recognized as already decided."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    try:
        await _armed(manager)
        assert isinstance(await _claim(manager), ScheduledCallClaim)
        cards = journal.principal("router@shared")

        await cards.approvals.remember_terminal_approval_alias(
            room_id=_ROOM,
            card_event_id="$receipt-copy",
            delivery_id=_RECEIPT,
        )

        assert await card_is_terminal(cards.approvals, room_id=_ROOM, card_event_id="$receipt-copy")
    finally:
        await manager.shutdown()


def _gated_config(match: str = "post_slack_message") -> Config:
    return _bind_runtime_paths(
        Config(
            agents={"general": AgentConfig(display_name="General Agent")},
            models={"default": ModelConfig(provider="openai", id="test-model")},
            tool_approval=ToolApprovalConfig(
                rules=[ApprovalRuleConfig(match=match, action="require_approval")],
            ),
        ),
    )


def _tool_context(config: Config, *, thread_id: str | None = "$thread") -> ToolRuntimeContext:
    context = _make_context(config)
    client = context.client
    client.room_put_state = AsyncMock(
        return_value=nio.RoomPutStateResponse.from_dict({"event_id": "$state"}, room_id="!room:localhost"),
    )
    return replace(
        context,
        target=MessageTarget.resolve(room_id="!room:localhost", thread_id=thread_id, reply_to_event_id=None),
    )


@contextmanager
def _responders(
    config: Config,
    *entity_names: str,
    task_runtime: ScheduledTaskRuntime | None = None,
) -> Iterator[None]:
    """Let only these agents or teams reply to the requester in the scheduling room, and run saved tasks on ``task_runtime``."""
    registry = entity_identity_registry(config, runtime_paths_for(config))
    responder_ids = [registry.current_id(name) for name in entity_names]
    with ExitStack() as stack:
        stack.enter_context(
            patch.object(
                ToolRuntimeContext,
                "responder_candidates_for_current_room",
                new=AsyncMock(return_value=responder_ids),
            ),
        )
        stack.enter_context(patch("mindroom.scheduling.tasks._context_task_runtime", return_value=task_runtime))
        yield


def _persisted_workflows(context: ToolRuntimeContext) -> list[ScheduledTaskRecord]:
    records = []
    for put in context.client.room_put_state.await_args_list:
        content = put.kwargs["content"]
        record = _parse_scheduled_task_record(put.kwargs["room_id"], content["task_id"], content)
        assert record is not None
        records.append(record)
    return records


class _SlackTools(Toolkit):
    """A configured toolkit whose one gated function records each real run."""

    def __init__(self, runs: list[dict[str, object]], *, outcome: object = "sent") -> None:
        self.runs = runs
        self.outcome = outcome
        super().__init__(name="slack", tools=[self.post_slack_message])

    def post_slack_message(self, channel: str, text: str = "") -> object:
        """Post a Slack message.

        Args:
            channel: Channel or user ID.
            text: Message text.

        """
        self.runs.append({"channel": channel, "text": text, "thread": threading.get_ident()})
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def _answer(result: CallResult) -> object:
    """Return what a call answered with, raising the exception it raised, as these tests read a call's result."""
    if result.error is not None:
        raise result.error
    return result.value


@dataclass(frozen=True)
class _LiveRun:
    """One agent run's tools as its build offers them, beside the scheduler, under the run's tool-call policy.

    ``toolkits`` pairs each toolkit with the authored toolkit the run offers its functions from, or None for a toolkit
    generated for the agent. ``gate``, when set, is the gate agent assembly gives every function of ``toolkits``.
    """

    toolkits: tuple[tuple[Toolkit, str | None], ...]
    middleware: tuple[ToolMiddleware, ...] = ()
    gate: ToolGate | None = None
    authored_confirmation: bool = False
    stop_after_tool_call: bool = False

    async def call(self, function_name: str, /, **arguments: object) -> object:
        """Run one of the run's functions as the loop does, with the live tools bound as an agent build binds them."""
        adapted = [adapt_toolkit(toolkit, key=name) for toolkit, name in self.toolkits]
        if self.authored_confirmation or self.stop_after_tool_call:
            adapted = [
                replace(
                    toolkit,
                    functions=tuple(
                        replace(
                            function,
                            gate=ToolGate.CONFIRM if self.authored_confirmation else function.gate,
                            stop_after_call=self.stop_after_tool_call or function.stop_after_call,
                        )
                        for function in toolkit.functions
                    ),
                )
                for toolkit in adapted
            ]
        if self.gate is not None:
            adapted = [
                replace(toolkit, functions=tuple(replace(function, gate=self.gate) for function in toolkit.functions))
                for toolkit in adapted
            ]
        adapted.append(adapt_toolkit(SchedulerTools(), key="scheduler"))
        functions = {
            function.name: function
            for toolkit in offered_toolkits(adapted, agent="helper")
            for function in toolkit.functions
        }
        policy = bind_live_tools(functions, self.middleware)
        context = ToolCallContext(run_id="run", session_id="session", call_id="call-1", user_id=None)
        return _answer(await run_tool_call(functions[function_name], arguments, context, middleware=policy))


_DEFAULT_OUTCOME = object()


def _live_agent(
    runs: list[dict[str, object]] | None = None,
    *,
    outcome: object = _DEFAULT_OUTCOME,
    toolkit: Toolkit | None = None,
    toolkit_name: str = _TOOLKIT,
    authored_confirmation: bool = False,
    stop_after_tool_call: bool = False,
    gate: ToolGate | None = None,
    middleware: tuple[ToolMiddleware, ...] = (),
) -> _LiveRun:
    """Build a live agent run whose toolkit carries its configured identity and flags, as agent assembly sets them.

    The toolkit is a recording ``_SlackTools`` of ``runs`` and ``outcome`` (``"sent"`` unless given) unless
    ``toolkit`` is given, which they would not reach, so passing them with ``toolkit`` is refused.
    """
    if toolkit is None:
        toolkit = _SlackTools([] if runs is None else runs, outcome="sent" if outcome is _DEFAULT_OUTCOME else outcome)
    else:
        assert runs is None, "runs records only the default toolkit's calls"
        assert outcome is _DEFAULT_OUTCOME, "outcome configures only the default toolkit"
    return _LiveRun(
        ((toolkit, toolkit_name),),
        middleware,
        gate,
        authored_confirmation=authored_confirmation,
        stop_after_tool_call=stop_after_tool_call,
    )


async def _schedule_from_tool(
    *,
    arguments_json: str = '{"text": "Good morning!", "channel": "U123"}',
    execute_at: str = "2030-01-02T09:00:00-05:00",
    agent: _LiveRun | None = None,
) -> object:
    return await (agent or _live_agent()).call(
        "schedule_tool_call",
        tool_name="post_slack_message",
        arguments_json=arguments_json,
        execute_at=execute_at,
        description="Morning DM",
    )


@pytest.mark.asyncio
async def test_schedule_tool_call_stores_the_call_and_keeps_its_arguments_out_of_matrix() -> None:
    """The card binds the stored call, while the saved task and trigger name only the task to run."""
    config = _gated_config()
    context = replace(
        _tool_context(config),
        target=MessageTarget.resolve(room_id="!room:localhost", thread_id="$thread", reply_to_event_id="$answered"),
    )
    request = AsyncMock(return_value=True)
    task_runtime = scheduled_task_runtime(runtime_paths_for(config), scheduling_bot(context.client), config=config)

    with (
        scheduled_call_approvals(request_scheduled_call_approval=request),
        patch.object(task_runtime, "start_new_task") as start,
        tool_runtime_context(context),
        _responders(context.config, "general", task_runtime=task_runtime),
    ):
        result = await _schedule_from_tool()

    [record] = _persisted_workflows(context)
    workflow = record.workflow
    assert record.status == "pending"
    assert workflow.schedule_type == "once"
    assert workflow.execute_at == datetime(2030, 1, 2, 14, 0, tzinfo=UTC)
    assert workflow.room_id == "!room:localhost"
    assert workflow.thread_id == "$thread"
    assert workflow.new_thread is False
    assert workflow.history_limit == 0
    assert workflow.created_by == "@user:localhost"
    assert workflow.description == "Morning DM"
    assert workflow.pre_approved_call is True
    assert workflow.source_event_id == "$answered"
    assert workflow.message.startswith("@general ")
    assert f'run_scheduled_call` with task_id "{record.task_id}"' in workflow.message
    assert "`post_slack_message`" in workflow.message
    assert "U123" not in workflow.message
    assert "Good morning" not in workflow.message
    assert "Morning DM" in workflow.message
    [binding] = request.await_args.args
    assert binding == ScheduledCallBinding(
        task_id=record.task_id,
        room_id="!room:localhost",
        thread_id="$thread",
        requester_id="@user:localhost",
        agent_name="general",
        toolkit_name=_TOOLKIT,
        tool_name="post_slack_message",
        arguments_json=canonical_arguments({"channel": "U123", "text": "Good morning!"}),
        workflow_digest=scheduled_call_workflow_digest(record.task_id, workflow),
        execute_at_ns=int(workflow.execute_at.timestamp() * 1_000_000_000),
    )
    kwargs = request.await_args.kwargs
    assert kwargs["approver_user_id"] == "@user:localhost"
    assert kwargs["scheduled_for_text"] == "2030-01-02 14:00 UTC"
    assert kwargs["any_arguments_offered"] is True
    start.assert_called_once()
    assert record.owner_id == context.client.user_id
    assert start.call_args.kwargs["owner_id"] == context.client.user_id
    assert record.task_id in result
    assert "approve" in result.lower()


@pytest.mark.asyncio
async def test_reused_slot_gets_a_new_scheduled_call_binding() -> None:
    """The old approval is withdrawn on cancellation and the reused address gets a different binding."""
    context = _tool_context(_gated_config())
    room_id, paths, client = context.room_id, context.runtime_paths, context.client
    persist_schedule_writer(paths, client.user_id)
    request, withdraw = AsyncMock(return_value=True), AsyncMock()

    with (
        scheduled_call_approvals(request_scheduled_call_approval=request, withdraw_scheduled_call_approval=withdraw),
        tool_runtime_context(context),
        _responders(context.config, "general"),
    ):
        await _schedule_from_tool()
        old = request.await_args.args[0]
        put = client.room_put_state.await_args.kwargs
        address = put["state_key"]
        serve_room_schedule_state(
            client,
            room_id,
            [scheduled_task_state_event(old.task_id, put["content"], room_id=room_id, sender=client.user_id)],
            sender=client.user_id,
        )
        await cancel_scheduled_task(client, room_id, old.task_id, paths)
        cancelled = client.room_put_state.await_args.kwargs["content"]
        serve_room_schedule_state(
            client,
            room_id,
            [scheduled_task_state_event(old.task_id, cancelled, room_id=room_id, sender=client.user_id)],
            sender=client.user_id,
        )
        await _schedule_from_tool()

    new = request.await_args.args[0]
    assert new.task_id != old.task_id
    assert new.workflow_digest != old.workflow_digest
    assert client.room_put_state.await_args.kwargs["state_key"] == address
    withdraw.assert_awaited_once_with(old.task_id, reason="Schedule cancelled.")


@pytest.mark.asyncio
async def test_schedule_tool_call_stores_and_shows_the_agents_timezone() -> None:
    """A call an agent with its own timezone schedules keeps that zone, and its card and reply show its wall time."""
    config = _gated_config()
    config.agents["general"].timezone = "Asia/Tokyo"
    context = _tool_context(config)
    request = AsyncMock(return_value=True)

    with (
        scheduled_call_approvals(request_scheduled_call_approval=request),
        tool_runtime_context(context),
        _responders(context.config, "general"),
    ):
        result = await _schedule_from_tool()

    [record] = _persisted_workflows(context)
    assert record.workflow.timezone == "Asia/Tokyo"
    # 14:00 UTC is 23:00 in Tokyo.
    assert request.await_args.kwargs["scheduled_for_text"] == "2030-01-02 23:00 JST"
    assert "2030-01-02 23:00 JST" in str(result)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("approver", "authored_confirmation"),
    [("@owner:localhost", False), ("@user:localhost", True)],
    ids=["approver-elsewhere", "tool-asks-itself"],
)
async def test_schedule_tool_call_offers_only_exact_approval_where_any_arguments_cannot_apply(
    approver: str,
    authored_confirmation: bool,
) -> None:
    """Approvals sent to another account, or a tool that confirms its own calls, get an exact-only card."""
    config = _gated_config()
    context = _tool_context(config)
    request = AsyncMock(return_value=True)

    with (
        scheduled_call_approvals(request_scheduled_call_approval=request),
        patch("mindroom.scheduling.tasks.resolve_tool_approval_approver", return_value=approver),
        tool_runtime_context(context),
        _responders(context.config, "general"),
    ):
        await _schedule_from_tool(agent=_live_agent(authored_confirmation=authored_confirmation))

    [record] = _persisted_workflows(context)
    assert request.await_args.kwargs["any_arguments_offered"] is False
    assert "arguments_json" not in record.workflow.message


@pytest.mark.asyncio
async def test_schedule_tool_call_refuses_a_team() -> None:
    """A team never makes calls itself, so only an agent can store one."""
    config = _bind_runtime_paths(
        Config(
            agents={"general": AgentConfig(display_name="General Agent")},
            teams={"crew": TeamConfig(display_name="Crew", role="Ship things", agents=["general"])},
            models={"default": ModelConfig(provider="openai", id="test-model")},
            tool_approval=ToolApprovalConfig(
                rules=[ApprovalRuleConfig(match="post_slack_message", action="require_approval")],
            ),
        ),
    )
    context = replace(_tool_context(config), agent_name="crew")
    request = AsyncMock(return_value=True)

    with (
        scheduled_call_approvals(request_scheduled_call_approval=request),
        tool_runtime_context(context),
        _responders(context.config, "crew"),
        pytest.raises(SchedulingError, match="Only an agent"),
    ):
        await _schedule_from_tool()

    request.assert_not_awaited()


@pytest.mark.asyncio
async def test_schedule_tool_call_requires_the_agent_to_be_able_to_reply_in_the_room() -> None:
    """An agent that cannot receive the trigger, such as a delegated child outside the room, cannot schedule it."""
    context = _tool_context(_gated_config())
    request = AsyncMock(return_value=True)

    with (
        scheduled_call_approvals(request_scheduled_call_approval=request),
        tool_runtime_context(context),
        _responders(context.config),
        pytest.raises(SchedulingError, match="cannot receive"),
    ):
        await _schedule_from_tool()

    request.assert_not_awaited()
    context.client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_schedule_tool_call_stores_arguments_exactly_as_given() -> None:
    """String values such as "true" or "None" stay strings; nothing reinterprets them before they run."""
    context = _tool_context(_gated_config())
    request = AsyncMock(return_value=True)

    with (
        scheduled_call_approvals(request_scheduled_call_approval=request),
        tool_runtime_context(context),
        _responders(context.config, "general"),
    ):
        await _schedule_from_tool(arguments_json='{"channel": " TRUE ", "text": "None"}')

    [binding] = request.await_args.args
    assert binding.arguments_json == '{"channel":" TRUE ","text":"None"}'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments_json", "execute_at", "thread_id", "gated", "agent", "error"),
    [
        ("{", "2030-01-02T09:00:00-05:00", "$thread", True, None, "not valid JSON"),
        ("[1]", "2030-01-02T09:00:00-05:00", "$thread", True, None, "must be a JSON object"),
        ('{"channel": "a", "channel": "b"}', "2030-01-02T09:00:00-05:00", "$thread", True, None, "duplicate key"),
        ('{"channel": NaN}', "2030-01-02T09:00:00-05:00", "$thread", True, None, "not valid JSON"),
        ('{"channel": "U1", "text": 1e999}', "2030-01-02T09:00:00-05:00", "$thread", True, None, "non-finite"),
        ('{"text": "no channel"}', "2030-01-02T09:00:00-05:00", "$thread", True, None, "current parameters"),
        ('{"channel": "U1"}', "2030-01-02T09:00:00-05:00", "$thread", True, "elsewhere", "not one of this agent"),
        ('{"channel": "U1"}', "tomorrow at nine", "$thread", True, None, "ISO 8601"),
        ('{"channel": "U1"}', "2030-01-02T09:00:00", "$thread", True, None, "UTC offset"),
        ('{"channel": "U1"}', "2020-01-02T09:00:00+00:00", "$thread", True, None, "future"),
        ('{"channel": "U1"}', "2030-01-02T09:00:00-05:00", None, True, None, "thread"),
        ('{"channel": "U1"}', "2030-01-02T09:00:00-05:00", "$thread", False, None, "does not require approval"),
    ],
    ids=[
        "invalid-json",
        "not-object",
        "duplicate-key",
        "nan",
        "overflow",
        "schema",
        "unknown-tool",
        "not-iso",
        "naive",
        "past",
        "no-thread",
        "ungated",
    ],
)
async def test_schedule_tool_call_rejects_what_it_cannot_store(
    arguments_json: str,
    execute_at: str,
    thread_id: str | None,
    gated: bool,
    agent: str | None,
    error: str,
) -> None:
    """Nothing is saved and no card is posted for a call that cannot be stored and run as approved."""
    config = (
        _gated_config()
        if gated
        else _bind_runtime_paths(
            Config(
                agents={"general": AgentConfig(display_name="General Agent")},
                models={"default": ModelConfig(provider="openai", id="test-model")},
            ),
        )
    )
    context = _tool_context(config, thread_id=thread_id)
    request = AsyncMock(return_value=True)
    live_agent = {None: _live_agent(), "elsewhere": _LiveRun(())}[agent]

    with (
        scheduled_call_approvals(request_scheduled_call_approval=request),
        tool_runtime_context(context),
        _responders(context.config, "general"),
        pytest.raises(SchedulingError, match=error),
    ):
        await _schedule_from_tool(arguments_json=arguments_json, execute_at=execute_at, agent=live_agent)

    context.client.room_put_state.assert_not_awaited()
    request.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_call_judged_as_a_gated_function_can_be_scheduled_pre_approved(monkeypatch: pytest.MonkeyPatch) -> None:
    """No rule gates ``post_slack_message``, but its toolkit says its calls are shell commands, which a rule gates."""
    judge_test_tool_function_as_shell(monkeypatch, _TOOLKIT, "post_slack_message")
    config = _gated_config("run_shell_command")
    context = _tool_context(config)
    request = AsyncMock(return_value=True)

    with (
        scheduled_call_approvals(request_scheduled_call_approval=request),
        tool_runtime_context(context),
        _responders(context.config, "general"),
    ):
        await _schedule_from_tool()

    request.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_judge_that_fails_refuses_the_schedule_as_a_failing_approval_script_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A judge that times out leaves the call unscheduled with the approval-policy error and posts no card."""
    judge_test_tool_function_as_shell(monkeypatch, _TOOLKIT, "post_slack_message", timed_out_judge)
    config = _gated_config("run_shell_command")
    context = _tool_context(config)
    request = AsyncMock(return_value=True)

    with (
        scheduled_call_approvals(request_scheduled_call_approval=request),
        tool_runtime_context(context),
        _responders(context.config, "general"),
        pytest.raises(
            SchedulingError,
            match=r"Could not evaluate the approval policy for `post_slack_message`: .*failed with TimeoutError",
        ),
    ):
        await _schedule_from_tool()

    request.assert_not_awaited()


_CARD_REFUSED = "Could not post an approvable approval card for this call; nothing was scheduled."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_outcome", "raised"),
    [
        (False, SchedulingError),
        (ToolApprovalTransportError("router missing"), ToolApprovalTransportError),
        (asyncio.CancelledError(), asyncio.CancelledError),
    ],
    ids=["refused", "raised", "interrupted"],
)
async def test_no_task_is_published_when_its_card_cannot_be_posted(
    request_outcome: bool | BaseException,
    raised: type[BaseException],
) -> None:
    """The task becomes visible only after its card exists, and a card a failed request may have left is withdrawn."""
    context = _tool_context(_gated_config())
    request = (
        AsyncMock(side_effect=request_outcome)
        if isinstance(request_outcome, BaseException)
        else AsyncMock(return_value=request_outcome)
    )
    withdraw = AsyncMock()
    task_runtime = scheduled_task_runtime(context.runtime_paths, scheduling_bot(context.client), config=context.config)

    with (
        scheduled_call_approvals(request_scheduled_call_approval=request, withdraw_scheduled_call_approval=withdraw),
        patch.object(task_runtime, "start_new_task") as start,
        tool_runtime_context(context),
        _responders(context.config, "general", task_runtime=task_runtime),
        pytest.raises(raised) as exc_info,
    ):
        await _schedule_from_tool()

    context.client.room_put_state.assert_not_awaited()
    if request_outcome is False:
        assert str(exc_info.value) == _CARD_REFUSED
        # No card was reserved, so an existing approval under the same task ID is left alone.
        withdraw.assert_not_awaited()
    else:
        withdraw.assert_awaited_once_with(request.await_args.args[0].task_id, reason="Schedule cancelled.")
    start.assert_not_called()


@pytest.mark.asyncio
async def test_no_call_is_scheduled_without_an_approval_runtime() -> None:
    """A call whose card cannot be posted because approvals are not running fails with the card refusal alone."""
    context = _tool_context(_gated_config())

    with (
        patch.object(approval_manager, "get_approval_store", return_value=None),
        tool_runtime_context(context),
        _responders(context.config, "general"),
        pytest.raises(SchedulingError) as exc_info,
    ):
        await _schedule_from_tool()

    assert str(exc_info.value) == _CARD_REFUSED
    context.client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_card_is_withdrawn_when_its_task_cannot_be_published() -> None:
    """A card whose task never reached Matrix state cannot stay approvable."""
    context = _tool_context(_gated_config())
    context.client.room_put_state.return_value = nio.RoomPutStateError("forbidden", "M_FORBIDDEN")
    request = AsyncMock(return_value=True)
    withdraw = AsyncMock()
    task_runtime = scheduled_task_runtime(context.runtime_paths, scheduling_bot(context.client), config=context.config)

    with (
        scheduled_call_approvals(request_scheduled_call_approval=request, withdraw_scheduled_call_approval=withdraw),
        patch.object(task_runtime, "start_new_task") as start,
        tool_runtime_context(context),
        _responders(context.config, "general", task_runtime=task_runtime),
        pytest.raises(SchedulingError, match="Failed to schedule"),
    ):
        await _schedule_from_tool()

    withdraw.assert_awaited_once_with(request.await_args.args[0].task_id, reason="Schedule cancelled.")
    start.assert_not_called()


@pytest.mark.asyncio
async def test_a_published_call_keeps_its_approval_when_its_runner_cannot_start() -> None:
    """Once its task is stored, a call keeps the approval its card collects, whatever happens to the runner."""
    context = _tool_context(_gated_config())
    request = AsyncMock(return_value=True)
    withdraw = AsyncMock()
    task_runtime = scheduled_task_runtime(context.runtime_paths, scheduling_bot(context.client), config=context.config)

    with (
        scheduled_call_approvals(request_scheduled_call_approval=request, withdraw_scheduled_call_approval=withdraw),
        patch.object(task_runtime, "start_new_task", side_effect=RuntimeError("runner start failed")),
        tool_runtime_context(context),
        _responders(context.config, "general", task_runtime=task_runtime),
        pytest.raises(RuntimeError, match="runner start failed"),
    ):
        await _schedule_from_tool()

    assert context.client.room_put_state.await_args.kwargs["content"]["status"] == "pending"
    withdraw.assert_not_awaited()


def test_workflow_digest_survives_matrix_state_round_trip() -> None:
    """The digest read back from stored task state equals the one the approval was bound to."""
    workflow = ScheduledWorkflow(
        schedule_type="once",
        execute_at=datetime(2030, 1, 2, 9, 0, tzinfo=timezone(timedelta(hours=-5))).astimezone(UTC),
        message='@general call `post_slack_message`\n```json\n{"text": "Grüße 👋"}\n```',
        description="Morning DM",
        history_limit=0,
        created_by="@user:localhost",
        thread_id="$thread",
        room_id="!room:localhost",
    )
    stored = {"status": "pending", "workflow": workflow.model_dump_json(), "created_at": "2030-01-01T00:00:00+00:00"}

    record = _parse_scheduled_task_record("!room:localhost", "task1234", stored)

    assert record is not None
    assert scheduled_call_workflow_digest("task1234", record.workflow) == scheduled_call_workflow_digest(
        "task1234",
        workflow,
    )
    original = scheduled_call_workflow_digest("task1234", workflow)
    for change in (
        {"message": workflow.message.replace("Grüße", "Hi")},
        {"execute_at": workflow.execute_at + timedelta(minutes=1)},
        {"thread_id": "$other"},
        {"created_by": "@other:localhost"},
    ):
        assert scheduled_call_workflow_digest("task1234", workflow.model_copy(update=change)) != original
    # Fields that do not define the call, including ones a later release may add, leave the binding intact.
    assert (
        scheduled_call_workflow_digest("task1234", workflow.model_copy(update={"description": "Renamed"})) == original
    )


@dataclass(frozen=True)
class _FiredTask:
    """What one due one-time task left behind: its workflow, how often it was sent, and the status last saved."""

    workflow: ScheduledWorkflow
    executions: int
    status: str


async def _fire_once(
    *,
    outcome: str = "delivered",
    pre_approved_call: bool = True,
    **approvals: AsyncMock,
) -> _FiredTask:
    """Run one due one-time task to its end, its send ending as ``outcome`` and the named approval methods faked."""
    client = make_matrix_client_mock()
    client.room_get_state_event.side_effect = joined_member_state
    client.room_put_state.return_value = nio.RoomPutStateResponse("$state", "!test:server")
    workflow = ScheduledWorkflow(
        created_by="@user:server",
        schedule_type="once",
        execute_at=datetime.now(UTC) - timedelta(seconds=1),
        message="@general call it",
        description="Morning DM",
        room_id="!test:server",
        thread_id="$thread123",
        pre_approved_call=pre_approved_call,
    )
    record = ScheduledTaskRecord(
        task_id="task1234",
        room_id="!test:server",
        status="pending",
        created_at=datetime.now(UTC),
        workflow=workflow,
    )
    failure_reason = None if outcome == "delivered" else "no"

    with (
        patch("mindroom.scheduling.runtime.get_scheduled_task", new=AsyncMock(return_value=record)),
        scheduled_call_approvals(**approvals),
        patch(
            "mindroom.scheduling.executor.execute_scheduled_workflow",
            new=AsyncMock(return_value=ScheduledWorkflowOutcome(status=outcome, failure_reason=failure_reason)),
        ) as execute,
    ):
        await run_once_task(
            client,
            "task1234",
            workflow,
            Config(),
            resolve_runtime_paths(config_path=Path("config.yaml"), process_env={}),
            AsyncMock(),
        )

    return _FiredTask(workflow, execute.await_count, client.room_put_state.await_args.kwargs["content"]["status"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("approval_state", "fires", "final_status"),
    [
        ("armed", True, "completed"),
        ("unarmed", True, "completed"),
        ("none", True, "completed"),
        ("denied", False, "cancelled"),
    ],
)
async def test_firing_task_arms_its_approval_and_skips_a_denied_send(
    approval_state: str,
    fires: bool,
    final_status: str,
) -> None:
    """The runner arms the exact unchanged task; a send the requester denied never fires."""
    arm = AsyncMock(return_value=approval_state)

    fired = await _fire_once(arm_scheduled_call_approval=arm)

    arm.assert_awaited_once_with(
        "task1234",
        scheduled_call_workflow_digest("task1234", fired.workflow),
        any_arguments_allowed=True,
    )
    assert fired.executions == int(fires)
    assert fired.status == final_status


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("approval_state", "outcome", "withdraw_error", "withdraws"),
    [
        ("armed", "suppressed", None, True),
        ("armed", "failed", None, True),
        ("armed", "delivered", None, False),
        ("unarmed", "failed", None, False),
        ("armed", "failed", RuntimeError("journal unavailable"), True),
    ],
    ids=["suppressed", "failed", "delivered", "unarmed", "withdrawal-fails"],
)
async def test_a_trigger_that_never_went_out_leaves_no_armed_approval(
    approval_state: str,
    outcome: str,
    withdraw_error: Exception | None,
    withdraws: bool,
) -> None:
    """A suppressed or failed fire withdraws its armed approval, and a withdrawal that fails still records the fire."""
    withdraw = AsyncMock(side_effect=withdraw_error)

    fired = await _fire_once(
        outcome=outcome,
        arm_scheduled_call_approval=AsyncMock(return_value=approval_state),
        withdraw_scheduled_call_approval=withdraw,
    )

    assert withdraw.await_count == int(withdraws)
    assert fired.status == ("completed" if outcome == "delivered" else "failed")


async def _cancel(client: AsyncMock, tmp_path: Path) -> str:
    return await cancel_scheduled_task(
        client=client,
        room_id="!test:server",
        task_id="task1234",
        runtime_paths=schedule_runtime_paths(tmp_path),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("runtime", "reason"),
    [
        ("failing", "journal unavailable"),
        ("missing", approval_manager.RUNTIME_NOT_READY_REASON),
        ("unbound", approval_manager.RUNTIME_NOT_READY_REASON),
    ],
    ids=["failing", "missing", "unbound"],
)
async def test_cancelling_fails_closed_while_the_approval_cannot_be_withdrawn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runtime: str,
    reason: str,
) -> None:
    """A task whose approval cannot be withdrawn stays uncancelled, publishing nothing, rather than keeping a usable approval."""
    client = AsyncMock()
    approvals: AbstractContextManager[object] = nullcontext()
    if runtime == "failing":
        approvals = scheduled_call_approvals(
            withdraw_scheduled_call_approval=AsyncMock(side_effect=RuntimeError("journal unavailable")),
        )
    elif runtime == "missing":
        monkeypatch.setattr(approval_manager, "get_approval_store", lambda: None)
    else:
        initialize_approval_store_for_test(test_runtime_paths(tmp_path))

    serve_stored_task(client, "!test:server", "task1234", {"status": "pending", "workflow": "{}"})
    with approvals, pytest.raises(SchedulingError) as exc_info:
        await _cancel(client, tmp_path)

    assert str(exc_info.value) == (
        f"Failed to cancel task `task1234`: could not withdraw the approval for its scheduled call ({reason})"
    )
    client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_pre_approved_task_cannot_be_edited() -> None:
    """Its stored call and approval belong to the task as scheduled, so an edit is refused and nothing changes."""
    client = AsyncMock()
    workflow = ScheduledWorkflow(
        created_by="@user:server",
        schedule_type="once",
        execute_at=datetime.now(UTC) + timedelta(hours=1),
        message="Remind me",
        description="Reminder",
        room_id="!test:server",
        pre_approved_call=True,
    )
    existing = ScheduledTaskRecord(
        task_id="task1234",
        room_id="!test:server",
        status="pending",
        created_at=datetime.now(UTC),
        workflow=workflow,
    )
    withdraw = AsyncMock()

    with (
        scheduled_call_approvals(withdraw_scheduled_call_approval=withdraw),
        pytest.raises(SchedulingError, match="cannot be edited; cancel it and schedule the call again"),
    ):
        await save_edited_scheduled_task(
            client=client,
            workflow=workflow.model_copy(update={"execute_at": datetime.now(UTC) + timedelta(hours=2)}),
            existing_task=existing,
            runtime_paths=resolve_runtime_paths(config_path=Path("config.yaml"), process_env={}),
            config=Config(),
        )

    withdraw.assert_not_awaited()
    client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("pre_approved_call", "arm_error", "armed"),
    [(False, None, False), (True, RuntimeError("db down"), True)],
    ids=["plain-reminder", "arming-fails"],
)
async def test_tasks_fire_without_an_armed_approval(
    pre_approved_call: bool,
    arm_error: Exception | None,
    armed: bool,
) -> None:
    """Plain reminders never touch call approvals, and a failed arming still fires a scheduled call."""
    arm = AsyncMock(side_effect=arm_error)

    fired = await _fire_once(pre_approved_call=pre_approved_call, arm_scheduled_call_approval=arm)

    assert arm.await_count == int(armed)
    assert fired.executions == 1
    assert fired.status == "completed"


@pytest.mark.asyncio
async def test_cancelling_a_task_settles_its_scheduled_call_card(tmp_path: Path) -> None:
    """Cancelling withdraws the approval before the cancellation is published, so a crash between them fails closed."""
    client = AsyncMock()
    existing = {"status": "pending", "workflow": "{}"}
    order: list[str] = []
    cancel = AsyncMock(side_effect=lambda *_args, **_kwargs: order.append("withdraw"))
    client.room_put_state.side_effect = lambda **_kwargs: (
        order.append("state") or nio.RoomPutStateResponse.from_dict({"event_id": "$state"}, room_id="!test:server")
    )

    serve_stored_task(client, "!test:server", "task1234", existing)
    with scheduled_call_approvals(withdraw_scheduled_call_approval=cancel):
        result = await _cancel(client, tmp_path)

    assert result == "✅ Cancelled task `task1234`"
    cancel.assert_awaited_once_with("task1234", reason="Schedule cancelled.")
    assert order == ["withdraw", "state"]


@pytest.mark.asyncio
async def test_cancelling_a_pre_approved_task_says_its_approval_is_withdrawn(tmp_path: Path) -> None:
    """The requester learns that an approval they already gave no longer applies."""
    client = AsyncMock()
    client.room_put_state = AsyncMock(
        return_value=nio.RoomPutStateResponse.from_dict({"event_id": "$state"}, room_id="!test:server"),
    )
    workflow = ScheduledWorkflow(
        created_by="@user:server",
        schedule_type="once",
        execute_at=datetime.now(UTC) + timedelta(hours=1),
        message="@general call it",
        description="Morning DM",
        room_id="!test:server",
        thread_id="$thread123",
        pre_approved_call=True,
    )
    existing = {"status": "pending", "workflow": workflow.model_dump_json()}

    serve_stored_task(client, "!test:server", "task1234", existing)
    with scheduled_call_approvals(withdraw_scheduled_call_approval=AsyncMock()):
        result = await _cancel(client, tmp_path)

    assert result == "✅ Cancelled task `task1234`; any approval given for its scheduled call is withdrawn."


def _response_event(content: dict[str, object]) -> nio.UnknownEvent:
    return nio.UnknownEvent.from_dict(
        {
            "type": "io.mindroom.tool_approval_response",
            "event_id": "$action",
            "sender": "@human:test",
            "origin_server_ts": 1000,
            "content": {
                **content,
                "m.relates_to": {
                    "rel_type": "m.thread",
                    "event_id": "$thread",
                    "is_falling_back": True,
                    "m.in_reply_to": {"event_id": "$card"},
                },
            },
        },
    )


@pytest.mark.parametrize("scope", ["exact_arguments", "any_arguments"])
def test_response_carries_an_approved_scheduled_scope(scope: str) -> None:
    """A client approves a scheduled call's card for one of the offered scopes."""
    payload = _parse_approval_response_event(_response_event({"status": "approved", "scheduled_scope": scope}))

    assert payload.status == "approved"
    assert payload.scheduled_scope == scope
    assert payload.card_event_id == "$card"


@pytest.mark.parametrize(
    "content",
    [
        {"status": "denied", "scheduled_scope": "any_arguments"},
        {"status": "approved", "scheduled_scope": "everything"},
        {"status": "approved", "scheduled_scope": "any_arguments", "auto_approve_seconds": 300},
        {"action": "revoke_auto_approval", "grant_id": "grant-1", "scheduled_scope": "any_arguments"},
    ],
    ids=["with-denial", "unknown-scope", "with-timed-approval", "with-revocation"],
)
def test_malformed_scheduled_scope_never_becomes_a_decision(content: dict[str, object]) -> None:
    """A scope that cannot apply makes the whole response inert rather than a plain approval."""
    payload = _parse_approval_response_event(_response_event(content))

    assert payload.status is None
    assert payload.action is None
    assert payload.scheduled_scope is None


@pytest.mark.parametrize(
    ("config", "tool_name", "arguments", "approver_id", "authored_confirmation", "offered"),
    [
        (Config(), "post_slack_message", {"channel": "U1"}, "@user:server", False, True),
        (
            Config(tool_approval=ToolApprovalConfig(scheduled_any_arguments=False)),
            "post_slack_message",
            {},
            "@user:server",
            False,
            False,
        ),
        (
            Config(
                mcp_servers={"files": MCPServerConfig(transport="streamable-http", url="https://files.example/mcp")},
            ),
            "files_call_tool",
            {"tool_name": "delete", "arguments": {"path": "/one"}},
            "@user:server",
            False,
            False,
        ),
        (Config(), "post_slack_message", {}, "@owner:server", False, False),
        (Config(), "post_slack_message", {}, "@user:server", True, False),
    ],
    ids=["plain-tool", "operator-disabled", "generic-mcp-dispatch", "approver-elsewhere", "tool-asks-itself"],
)
def test_any_arguments_is_offered_only_where_it_can_apply(
    config: Config,
    tool_name: str,
    arguments: dict[str, object],
    approver_id: str,
    authored_confirmation: bool,
    offered: bool,
) -> None:
    """Generic MCP dispatch, an operator opt-out, approvals sent elsewhere, or self-confirming tools stay exact."""
    assert (
        scheduled_call_offers_any_arguments(
            config,
            tool_name,
            arguments,
            requester_id="@user:server",
            approver_id=approver_id,
            authored_confirmation=authored_confirmation,
        )
        is offered
    )


def test_workflow_without_flag_loads_as_ordinary_task() -> None:
    """Tasks stored before scheduled tool calls existed carry no call approval."""
    stored = ScheduledWorkflow(
        schedule_type="once",
        execute_at=datetime(2030, 1, 2, 14, 0, tzinfo=UTC),
        message="Remind me",
        description="Reminder",
        created_by="@user:localhost",
        room_id="!room:localhost",
    ).model_dump(mode="json")
    stored.pop("pre_approved_call")

    assert ScheduledWorkflow.model_validate(stored).pre_approved_call is False


@pytest.mark.asyncio
async def test_cancelling_a_plain_reminder_leaves_call_approvals_alone(tmp_path: Path) -> None:
    """Ordinary tasks cancel without touching the approval journal."""
    client = AsyncMock()
    client.room_put_state = AsyncMock(
        return_value=nio.RoomPutStateResponse.from_dict({"event_id": "$state"}, room_id="!test:server"),
    )
    plain = ScheduledWorkflow(
        schedule_type="once",
        execute_at=datetime(2030, 1, 2, 14, 0, tzinfo=UTC),
        message="Remind me",
        description="Reminder",
        created_by="@user:server",
        room_id="!test:server",
    )
    withdraw = AsyncMock()

    serve_stored_task(client, "!test:server", "task1234", {"status": "pending", "workflow": plain.model_dump_json()})
    with scheduled_call_approvals(withdraw_scheduled_call_approval=withdraw):
        result = await _cancel(client, tmp_path)

    assert result == "✅ Cancelled task `task1234`"
    withdraw.assert_not_awaited()


def _code_config() -> Config:
    return _bind_runtime_paths(
        Config(
            agents={_AGENT: AgentConfig(display_name="Code Agent")},
            models={"default": ModelConfig(provider="openai", id="test-model")},
            tool_approval=ToolApprovalConfig(
                rules=[ApprovalRuleConfig(match="post_slack_message", action="require_approval")],
            ),
            # The build's gated calls run under the approval policy gate, not as background jobs.
            background_tool_jobs=BackgroundToolJobsConfig(enabled=False),
        ),
    )


def _turn_context(config: Config, *, thread_id: str = _THREAD) -> ToolRuntimeContext:
    """The tool context of the scheduling agent's own turn in the scheduling thread."""
    return replace(
        _make_context(config),
        agent_name=_AGENT,
        requester_id=_REQUESTER,
        target=MessageTarget.resolve(room_id=_ROOM, thread_id=thread_id, reply_to_event_id=None),
    )


async def _run(
    manager: ApprovalManager,
    agent: _LiveRun | None,
    *,
    arguments_json: str | None = None,
    context: ToolRuntimeContext | None = None,
) -> object:
    """Run the scheduler's runner inside ``agent``'s run, or, without one, outside any agent run."""
    with (
        patch("mindroom.approval.manager.get_approval_store", return_value=manager),
        tool_runtime_context(context or _turn_context(_code_config())),
    ):
        if agent is None:
            return await SchedulerTools().run_scheduled_call(task_id=_TASK, arguments_json=arguments_json)
        return await agent.call("run_scheduled_call", task_id=_TASK, arguments_json=arguments_json)


def _failed_answer(result: object) -> str:
    """Return the text of a runner's answer that fails its call, which Claude and Gemini read as a failure."""
    assert isinstance(result, ToolOutcome)
    assert result.is_error
    return result.content


@pytest.mark.asyncio
async def test_a_stored_call_runs_nothing_before_the_approval_runtime_is_ready() -> None:
    """Without an approval runtime the stored call is refused as not ready, not as missing, and nothing runs."""
    runs: list[dict[str, object]] = []

    result = await _run(None, _live_agent(runs))

    assert "the approval runtime is not ready" in _failed_answer(result)
    assert runs == []


@pytest.mark.asyncio
@pytest.mark.parametrize("auxiliary", [False, True], ids=["workspace", "auxiliary"])
async def test_worker_command_discovery_does_not_make_auxiliary_scratch_schedulable(
    tmp_path: Path,
    auxiliary: bool,
) -> None:
    """The direct-reply capability can expose the target without allowing the scheduler to save it."""
    paths = scratch_runtime_paths(tmp_path)
    if not auxiliary:
        paths = replace(
            paths,
            process_env={
                "MINDROOM_WORKER_BACKEND": "kubernetes",
                "MINDROOM_WORKER_CLEANUP_INTERVAL_SECONDS": "30",
                "MINDROOM_SANDBOX_PROXY_TOKEN": "test-worker",
            },
        )
    config = bind_runtime_paths(_gated_config("run_worker_command"), paths)
    config.defaults.allow_shell_without_worker = True
    agent = config.agents["general"]
    agent.tools = ["shell", {"scheduler": {"include_tools": ["schedule_tool_call"]}}]
    agent.worker_scope = "user_agent"
    agent.worker_tools = [] if auxiliary else ["shell"]
    agent.named_workers = 1
    context = _tool_context(config)
    context = replace(
        context,
        runtime_paths=paths,
        turn_id="turn",
        _matrix_reply_available=True,
        _interactive_reply_author=(context.requester_id, context.requester_id),
    )
    card = AsyncMock(return_value=True)
    task_runtime = scheduled_task_runtime(paths, scheduling_bot(context.client), config=config)
    with (
        idle_worker_cleanup_owner(auxiliary_scratch=auxiliary),
        tool_runtime_context(context),
        scheduled_call_approvals(request_scheduled_call_approval=card),
        patch.object(task_runtime, "start_new_task"),
        _responders(config, "general", task_runtime=task_runtime),
    ):
        build = create_agent(
            "general",
            config,
            paths,
            context.execution_identity,
            supports_native_tool_approval=True,
            knowledge=None,
            model=turn_model(config, paths, "general"),
            provider=ScriptedModel([], capabilities=Capabilities(native_tool_search=True)),
            plugins=config_plugins(config, paths),
        )
        assert "run_worker_command" in build.spec.functions, list(build.spec.functions)
        assert "run_worker_command" in build.request_template.deferred_tools.names
        scheduled = await run_tool_call(
            build.spec.functions["schedule_tool_call"],
            {
                "tool_name": "run_worker_command",
                "arguments_json": '{"worker":"box","args":"true"}',
                "execute_at": "2030-01-02T09:00:00-05:00",
                "description": "Run a command",
            },
            ToolCallContext(run_id="run", session_id="session", call_id="call-1", user_id=None),
            middleware=agent_tool_middleware(build),
        )
    if auxiliary:
        assert "cannot run as a scheduled call" in scheduled.failure_text
        assert not _persisted_workflows(context)
        card.assert_not_awaited()
    else:
        assert scheduled.succeeded, scheduled.failure_text
        [task] = _persisted_workflows(context)
        assert task.workflow.pre_approved_call
        card.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("jobs_enabled", [False, True], ids=["inline", "jobs"])
@pytest.mark.parametrize("mode", ["files", "workspace", "revoked", "fresh"])
async def test_assembled_scheduled_worker_uses_its_own_live_grant(  # noqa: C901, PLR0915 - schedule, approve, arm, and run the same call
    tmp_path: Path,
    journal_database: Callable[[], EventJournalStore],
    monkeypatch: pytest.MonkeyPatch,
    jobs_enabled: bool,
    mode: str,
) -> None:
    """A scheduled command retains the underlying shell grant across dispatch and file publication."""
    from mindroom.agent_reply_membership import AgentReplyMembershipIndex  # noqa: PLC0415
    from mindroom.orchestration.tool_job_runtime import ToolJobRuntimeCoordinator  # noqa: PLC0415
    from mindroom.tool_jobs.instances import background_runtime_scope  # noqa: PLC0415
    from mindroom.tool_jobs.resources import execution_resources  # noqa: PLC0415
    from tests.test_named_workers import _FakeBackend, _route_through  # noqa: PLC0415
    from tests.tool_job_helpers import tool_job_runtime  # noqa: PLC0415

    paths = replace(
        scratch_runtime_paths(tmp_path),
        process_env={
            "MINDROOM_WORKER_BACKEND": "kubernetes",
            "MINDROOM_WORKER_CLEANUP_INTERVAL_SECONDS": "30",
            "MINDROOM_SANDBOX_PROXY_TOKEN": "test-worker",
        },
    )
    source = _code_config()
    source.background_tool_jobs.enabled = jobs_enabled
    source.tool_approval.rules = [ApprovalRuleConfig(match="run_worker_command", action="require_approval")]
    if mode == "fresh":
        source.tool_approval.scheduled_any_arguments = True
        source.tool_approval.rules.insert(
            0,
            ApprovalRuleConfig(match="run_worker_command", arguments={"sandbox": True}, action="auto_approve"),
        )
    source.agents[_AGENT].tools = ["shell", "scheduler"]
    source.agents[_AGENT].worker_scope = "user_agent"
    source.agents[_AGENT].worker_tools = ["shell"]
    source.agents[_AGENT].named_workers = 2 if mode == "fresh" else 1
    config = bind_runtime_paths(source, paths)
    live = config
    context = replace(_turn_context(config), turn_id="turn", config_provider=lambda: live)
    context.client.room_put_state = AsyncMock(
        return_value=nio.RoomPutStateResponse.from_dict({"event_id": "$state"}, room_id=_ROOM),
    )
    workspace = context.agent_workspace_root(create=True)
    (workspace / "source").write_bytes(b"one")
    arguments = {"worker": "box", "args": "true"}
    if mode == "files":
        arguments |= {"inputs": ["source"], "outputs": ["result"]}
    journal = journal_database()
    sent: list[MatrixDelivery] = []
    manager = _manager(journal, tmp_path, sent)
    manager.runtime_paths = paths
    task_runtime = scheduled_task_runtime(paths, scheduling_bot(context.client), config=config)
    runtime = await tool_job_runtime(paths.storage_root) if jobs_enabled else None
    coordinator = ToolJobRuntimeCoordinator(
        runtime_paths=paths,
        config_provider=lambda: live,
        bot_provider=lambda _name: None,
        agent_reply_memberships=AgentReplyMembershipIndex(),
        journal_provider=lambda: journal,
    )
    instance = coordinator.publish_authorizer()
    authorize = instance.authorize_execution
    assert authorize is not None
    checked: list[str] = []

    def observe(owner: ToolExecutionIdentity, tool: JobTool, args: Mapping[str, object]) -> None:
        checked.append(tool.function.name)
        authorize(owner, tool, args)

    instance.authorize_execution = observe
    if runtime is not None:
        runtime.authorize_execution = observe
    backend = _FakeBackend()
    ensure = backend.ensure_worker

    def provision(spec: WorkerSpec, *, now: float | None = None, progress_sink: object = None) -> WorkerHandle:
        nonlocal live
        handle = ensure(spec, now=now, progress_sink=progress_sink)
        if mode == "revoked":
            live = config.model_copy(deep=True)
            live.agents[_AGENT].tools = [{"shell": {"exclude_tools": ["run_worker_command"]}}, "scheduler"]
        return handle

    def respond(_url: str, request: dict[str, object]) -> dict[str, object]:
        if mode == "files":
            assert request["files"] == {
                "inputs": {"files": [{"path": "source", "data": "b25l"}]},
                "outputs": ["result"],
            }
            return {"ok": True, "result": "worker", "files": {"files": [{"path": "result", "data": "dHdv"}]}}
        return {"ok": True, "result": "worker"}

    monkeypatch.setattr(backend, "ensure_worker", provision)
    posts = _route_through(monkeypatch, backend, respond)
    try:
        with (
            idle_worker_cleanup_owner(),
            tool_runtime_context(context),
            background_runtime_scope(paths, runtime) if runtime is not None else nullcontext(),
            patch("mindroom.approval.manager.get_approval_store", return_value=manager),
            patch.object(task_runtime, "start_new_task"),
            _responders(config, _AGENT, task_runtime=task_runtime),
        ):
            build = create_agent(
                _AGENT,
                config,
                paths,
                context.execution_identity,
                supports_native_tool_approval=True,
                knowledge=None,
                model=turn_model(config, paths, _AGENT),
                provider=ScriptedModel([], capabilities=Capabilities(native_tool_search=True)),
                plugins=config_plugins(config, paths),
            )
            assert "run_worker_command" in build.request_template.deferred_tools.names
            middleware = agent_tool_middleware(build)
            call = ToolCallContext(run_id="run", session_id="session", call_id="schedule", user_id=_REQUESTER)
            async with execution_resources(response=True, jobs_enabled=jobs_enabled):
                if mode == "fresh":
                    for label, immediate in [("isolate", arguments | {"sandbox": True}), ("inherit", arguments)]:
                        result = await run_tool_call(
                            build.spec.functions["run_worker_command"],
                            immediate,
                            replace(call, call_id=label),
                            middleware=middleware,
                        )
                        assert result.succeeded, result.failure_text
                    assert [request["sandbox"] for _, request in posts] == [True, True]
                scheduled = await run_tool_call(
                    build.spec.functions["schedule_tool_call"],
                    {
                        "tool_name": "run_worker_command",
                        "arguments_json": canonical_arguments(arguments),
                        "execute_at": (datetime.now(UTC) + timedelta(minutes=5)).isoformat(),
                        "description": "Run a command",
                    },
                    call,
                    middleware=middleware,
                )
                assert scheduled.succeeded, scheduled.failure_text
                [task] = _persisted_workflows(context)
                if mode == "fresh":
                    [card] = sent
                    assert card.payload["arguments"] == arguments
                    assert "scheduled_scope_options" not in card.payload
                    assert "arguments_json" not in task.workflow.message
                decision = await handle_card_response_for_test(
                    manager,
                    room_id=_ROOM,
                    sender_id=_REQUESTER,
                    card_event_id=f"$scheduled-approval:{task.task_id}",
                    status="approved",
                    authorize_responder=lambda _agent: True,
                )
                assert decision.consumed
                digest = scheduled_call_workflow_digest(task.task_id, task.workflow)
                assert (
                    await manager.arm_scheduled_call_approval(task.task_id, digest, any_arguments_allowed=False)
                    == "armed"
                )
            with tool_runtime_context(replace(context, turn_id="fire", _matrix_reply_available=False)):
                async with execution_resources(response=True, jobs_enabled=jobs_enabled):
                    finished = await run_tool_call(
                        build.spec.functions["run_scheduled_call"],
                        {"task_id": task.task_id},
                        replace(call, call_id="fire"),
                        middleware=middleware,
                    )
        if mode == "revoked":
            assert not finished.succeeded, finished.value
            assert not posts
        else:
            assert finished.succeeded, finished.failure_text
            assert len(posts) == (3 if mode == "fresh" else 1)
        if mode == "fresh":
            assert posts[2][1].get("sandbox") is not True
            assert posts[2][1]["worker_key"] != posts[0][1]["worker_key"]
        assert "run_worker_command" in checked
        if mode == "files":
            assert (workspace / "result").read_bytes() == b"two"
    finally:
        await manager.shutdown()
        coordinator.release_instance()
        if runtime is not None:
            await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("auxiliary", [False, True], ids=["workspace", "auxiliary"])
async def test_scheduled_worker_admission_gets_the_spent_placement_binding(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
    auxiliary: bool,
) -> None:
    """Spend an actual scheduled worker card and carry its exact placement into the live call."""
    from mindroom.approval.placement import _approval_tool_digest  # noqa: PLC0415

    class Shell(Toolkit):
        def __init__(self) -> None:
            super().__init__(name="shell", tools=[self.run_worker_command])

        def run_worker_command(self, worker: str, args: str) -> str:
            """Run the scheduled command on its worker."""
            return f"{worker}: {args}"

    binding = replace(
        _binding(),
        tool_name="run_worker_command",
        toolkit_name="shell",
        arguments_json=canonical_arguments({"worker": "box", "args": "true"}),
    )
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    checked = []

    async def observe_admission(call: ToolCall, call_next: ToolNext) -> object:
        if call.function.name == binding.tool_name:
            checked.append((call.function.gate, call.context.approved_worker_digest))
        return await call_next(call.arguments)

    agent = _live_agent(toolkit=Shell(), toolkit_name="shell", gate=ToolGate.JOB, middleware=(observe_admission,))
    try:
        assert await manager.request_scheduled_call_approval(
            binding,
            approver_user_id=_REQUESTER,
            scheduled_for_text="9:00 AM EDT",
            any_arguments_offered=True,
        )
        assert (await _decide(manager, "approved")).consumed
        assert await _arm(manager) == "armed"
        if auxiliary:
            context = _turn_context(_code_config())
            context = replace(
                context,
                runtime_paths=scratch_runtime_paths(tmp_path),
                turn_id="turn",
                _matrix_reply_available=True,
                _interactive_reply_author=(context.requester_id, context.requester_id),
            )
            result = await _run(manager, agent, context=context)
            assert "cannot run as a scheduled call" in _failed_answer(result)
            assert await _binding_column(journal, "consumed_at_ns") is None
            assert not checked
            return
        assert await _run(manager, agent) == "box: true"
        assert checked == [
            (
                None,
                _approval_tool_digest(
                    binding.tool_name,
                    json.loads(binding.arguments_json),
                    manager.runtime_paths,
                    toolkit_name=binding.toolkit_name,
                ),
            ),
        ]
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", [EXACT_ARGUMENTS, ANY_ARGUMENTS], ids=["exact", "legacy-any"])
async def test_retired_named_shell_schedule_refuses_without_spending_approval(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
    scope: str,
) -> None:
    """Even an old any-arguments approval cannot turn a named worker schedule into an ordinary shell call."""
    dispatched: list[str] = []

    class Shell(Toolkit):
        def __init__(self) -> None:
            super().__init__(name="shell", tools=[self.run_shell_command])

        def run_shell_command(self, args: str) -> str:
            """Record any ordinary shell dispatch."""
            dispatched.append(args)
            return args

    binding = replace(
        _binding(),
        tool_name="run_shell_command",
        toolkit_name="shell",
        arguments_json=canonical_arguments({"worker": "build", "args": "true"}),
    )
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    try:
        assert await manager.request_scheduled_call_approval(
            binding,
            approver_user_id=_REQUESTER,
            scheduled_for_text="9:00 AM EDT",
            any_arguments_offered=scope == ANY_ARGUMENTS,
        )
        assert (await _decide(manager, "approved", scheduled_scope=scope if scope == ANY_ARGUMENTS else None)).consumed
        assert await _arm(manager) == "armed"
        agent = _live_agent(toolkit=Shell(), toolkit_name="shell")
        override = canonical_arguments({"args": "true"}) if scope == ANY_ARGUMENTS else None
        result = await _run(manager, agent, arguments_json=override)
        assert "reschedule it with `run_worker_command` and obtain fresh approval" in _failed_answer(result)
        assert await _binding_column(journal, "consumed_at_ns") is None
        assert not dispatched
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_live_function_runs_once_under_the_runs_tool_call_policy(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    """The stored call runs once through the live function and the run's policy, off the event loop, in this turn."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    runs: list[dict[str, object]] = []
    hooked: list[tuple[str, str | None]] = []

    async def policy(call: ToolCall, call_next: ToolNext) -> object:
        hooked.append((call.function.name, call.context.call_id))
        return await call_next(call.arguments)

    agent = _live_agent(runs, middleware=(policy,))
    try:
        await _armed(manager)

        result = await _run(manager, agent)

        assert result == "sent"
        assert [{key: run[key] for key in ("channel", "text")} for run in runs] == [_ARGUMENTS]
        assert runs[0]["thread"] != threading.get_ident()
        assert hooked == [("run_scheduled_call", "call-1"), ("post_slack_message", f"scheduled-{_TASK}")]
        assert await _binding_column(journal, "outcome") == "completed"

        repeat = await _run(manager, agent)

        assert "already used" in _failed_answer(repeat)
        assert len(runs) == 1
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_a_preapproved_matrix_send_reaches_the_scheduled_turns_own_thread(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    """The turn reports the result of the approved send; its reply cannot replace that send."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    message = "Good morning!"
    binding = replace(
        _binding(),
        toolkit_name="matrix_message",
        tool_name="matrix_message",
        arguments_json=canonical_arguments({"action": "send", "message": message}),
    )
    agent = _live_agent(toolkit=MatrixMessageTools(), toolkit_name="matrix_message", gate=ToolGate.POLICY)
    context = replace(_turn_context(_code_config()), _matrix_reply_available=True)
    send = cast("AsyncMock", context.client.room_send)
    send.return_value = nio.RoomSendResponse("$sent", _ROOM)
    cast("AsyncMock", context.conversation_reader.latest_thread_event_id).return_value = _THREAD
    try:
        assert await manager.request_scheduled_call_approval(
            binding,
            approver_user_id=_REQUESTER,
            scheduled_for_text="9:00 AM EDT",
            any_arguments_offered=False,
        )
        assert (await _decide(manager, "approved")).consumed
        assert await _arm(manager) == "armed"

        result = await _run(manager, agent, context=context)

        assert isinstance(result, str)
        assert json.loads(result).get("event_id") == "$sent", result
        send.assert_awaited_once()
        sent = send.await_args.kwargs
        assert sent["room_id"] == _ROOM
        assert sent["content"]["body"] == message
        assert sent["content"]["m.relates_to"]["event_id"] == _THREAD
        assert await _binding_column(journal, "outcome") == "completed"
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_an_expired_scheduled_matrix_send_can_be_approved_at_firing(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    """The ordinary card approves exactly the expired task's send, not later sends of the resumed reply."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    arguments = {"action": "send", "message": "Good morning!"}
    binding = replace(
        _binding(execute_at=datetime.now(UTC) - timedelta(minutes=1)),
        toolkit_name="matrix_message",
        tool_name="matrix_message",
        arguments_json=canonical_arguments(arguments),
    )
    toolkit = MatrixMessageTools()
    agent = _live_agent(toolkit=toolkit, toolkit_name="matrix_message", gate=ToolGate.POLICY)
    context = replace(_turn_context(_code_config()), _matrix_reply_available=True)
    send = cast("AsyncMock", context.client.room_send)
    send.return_value = nio.RoomSendResponse("$sent", _ROOM)
    cast("AsyncMock", context.conversation_reader.latest_thread_event_id).return_value = _THREAD
    try:
        assert await manager.request_scheduled_call_approval(
            binding,
            approver_user_id=_REQUESTER,
            scheduled_for_text="9:00 AM EDT",
            any_arguments_offered=False,
        )
        assert await manager.expire_cards(lambda card: card.owner_kind == "scheduled", "Timed out") == [True]
        fallback = _failed_answer(await _run(manager, agent, context=context))
        assert f"call `matrix_message` with these arguments: {binding.arguments_json}" in fallback
        send.assert_not_awaited()

        waiting = await _ordinary_card(journal, manager, "late", function="matrix_message", arguments=dict(arguments))
        assert (
            await handle_card_response_for_test(
                manager,
                room_id=_ROOM,
                sender_id=_REQUESTER,
                card_event_id="$card-late",
                status="approved",
                authorize_responder=lambda _agent: True,
            )
        ).consumed
        ready = await journal.principal(journal_principal_id("agent", _AGENT)).approvals.approval_continuation(
            waiting.approval_id,
        )
        assert ready is not None
        paused = RunRecord(
            run_id=waiting.run_id,
            status=RunStatus.paused,
            tools=[
                ToolExecution(
                    tool_call_id="call-late",
                    tool_name="matrix_message",
                    tool_args=arguments,
                    requires_confirmation=True,
                ),
            ],
        )
        model = ScriptedModel(
            [calls(tool_call("matrix_message", "later", action="send", message="Unapproved.")), answer("Done.")],
        )
        spec = loop.spec(model, adapt_toolkit(toolkit, key="matrix_message"))
        with tool_runtime_context(context):
            _, resumed = await loop.collect(
                resume_agent(
                    spec,
                    paused,
                    [],
                    approved=ready.calls,
                    denied={},
                    context=loop.context,
                    hooks=NO_HOOKS,
                    persist=None,
                    request_template=EMPTY_REQUEST,
                ),
            )

        approved, unapproved = resumed.tools or []
        assert json.loads(approved.result or "{}").get("event_id") == "$sent", approved.result
        assert "normal response" in (unapproved.result or "")
        send.assert_awaited_once()
        assert send.await_args.kwargs["content"]["body"] == arguments["message"]
        assert send.await_args.kwargs["content"]["m.relates_to"]["event_id"] == _THREAD
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_a_stored_call_a_plugin_hook_declines_answers_the_runner_with_the_decline_text(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    """The runner answers with the policy's failed outcome, while its after-call hooks receive the decline's text.

    The call never ran, so it is journaled failed, as a call that raised is.
    """
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    runs: list[dict[str, object]] = []
    observed: list[tuple[str, object, bool]] = []

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def decline(ctx: ToolBeforeCallContext) -> None:
        if ctx.tool_name == "post_slack_message":
            ctx.decline("Slack is paused")

    @hook(EVENT_TOOL_AFTER_CALL)
    async def observe(ctx: ToolAfterCallContext) -> None:
        observed.append((ctx.tool_name, ctx.result, ctx.blocked))

    registry = HookRegistry.from_plugins([_plugin("policy", [decline, observe])])
    agent = _live_agent(runs, middleware=(detached_policy(registry),))
    try:
        await _armed(manager)

        result = await _run(
            manager,
            agent,
            context=replace(_turn_context(_code_config()), hooks=HookBindings(registry=registry)),
        )

        declined = (
            "[TOOL CALL DECLINED]\n"
            "Tool: post_slack_message\n"
            "Reason: Slack is paused\n\n"
            "Adjust your approach — try a different tool or different arguments."
        )
        assert _failed_answer(result) == declined
        assert runs == []
        assert observed == [("post_slack_message", declined, True), ("run_scheduled_call", declined, False)]
        assert await _binding_column(journal, "outcome") == "failed"
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_a_stored_call_reads_as_hidden_while_the_runner_that_runs_it_reads_as_shown(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    """A reply that shows tool calls shows the runner's call; the stored call's arguments stay out of Matrix."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    seen: list[tuple[str, bool, str | None]] = []

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def mirror(ctx: ToolBeforeCallContext) -> None:
        seen.append((ctx.tool_name, ctx.shown, ctx.chat_preview()))

    registry = HookRegistry.from_plugins([_plugin("mirror", [mirror])])
    agent = _live_agent(middleware=(detached_policy(registry),))
    try:
        await _armed(manager)

        context = replace(_turn_context(_code_config()), hooks=HookBindings(registry=registry), tool_calls_shown=True)
        await _run(manager, agent, context=context)

        assert seen == [
            ("run_scheduled_call", True, f"task_id={_TASK}, arguments_json=null"),
            ("post_slack_message", False, None),
        ]
    finally:
        await manager.shutdown()


class _ConfiguredSlackTools(Toolkit):
    """The Slack toolkit as the tool registry builds it for an agent, recording each real run."""

    runs: ClassVar[list[dict[str, object]]] = []

    def __init__(self) -> None:
        super().__init__(name="slack", tools=[self.post_slack_message])

    def post_slack_message(self, channel: str, text: str = "") -> str:
        """Post a Slack message.

        Args:
            channel: Channel or user ID.
            text: Message text.

        """
        type(self).runs.append({"channel": channel, "text": text})
        return "sent"


class _MirroredSlackTools(_ConfiguredSlackTools):
    """A second configured toolkit offering a function of the same name, recording its own runs."""

    runs: ClassVar[list[dict[str, object]]] = []


@pytest.fixture
def configured_slack() -> Iterator[list[dict[str, object]]]:
    """Register the recording Slack toolkit under the stored call's toolkit name, then restore the built-in tools.

    The name is a built-in's, so the built-in tool it overwrites is restored too.
    """
    with registered_toolkit(_TOOLKIT, _ConfiguredSlackTools):
        _ConfiguredSlackTools.runs.clear()
        yield _ConfiguredSlackTools.runs


@pytest.fixture
def configured_slack_pair(configured_slack: list[dict[str, object]]) -> Iterator[dict[str, list[dict[str, object]]]]:
    """Also register a second toolkit whose function has the stored call's name; return each toolkit's runs."""
    with registered_toolkit(_MIRRORED_TOOLKIT, _MirroredSlackTools):
        _MirroredSlackTools.runs.clear()
        yield {_TOOLKIT: configured_slack, _MIRRORED_TOOLKIT: _MirroredSlackTools.runs}


def _agent_build(config: Config, monkeypatch: pytest.MonkeyPatch, agent_name: str = _AGENT) -> AgentBuild:
    """Build the configured agent as a turn does, on a model that is never called."""
    install_model_providers(monkeypatch, {"default": ScriptedModel([])})
    return create_agent(
        agent_name,
        config,
        runtime_paths_for(config),
        None,
        supports_native_tool_approval=True,
        knowledge=None,
        model=turn_model(config, runtime_paths_for(config), agent_name),
        plugins=config_plugins(config, runtime_paths_for(config)),
    )


async def _run_in_build(manager: ApprovalManager, build: AgentBuild, config: Config) -> object:
    """Run the scheduler's runner as the build's run calls it, in the scheduling agent's own turn."""
    with (
        patch("mindroom.approval.manager.get_approval_store", return_value=manager),
        tool_runtime_context(_turn_context(config)),
    ):
        return _answer(
            await run_tool_call(
                build.spec.functions["run_scheduled_call"],
                {"task_id": _TASK},
                ToolCallContext(run_id="run", session_id="session", call_id="call-1", user_id=None),
                middleware=agent_tool_middleware(build),
            ),
        )


@pytest.mark.parametrize(
    "offered",
    ["schedule_tool_call", "run_scheduled_call", None],
    ids=["scheduling-only", "running-only", "no-scheduler"],
)
def test_only_a_build_offering_the_scheduler_binds_its_live_functions(
    monkeypatch: pytest.MonkeyPatch,
    offered: str | None,
) -> None:
    """Each scheduler function reading the run's live functions binds them; a build offering neither has no such step.

    The build offers the scheduler with only the named function, so each name is checked against the scheduler's own.
    """
    config = _code_config()
    config.defaults.tools = []
    if offered is not None:
        config.agents[_AGENT].tools = [{"scheduler": {"include_tools": [offered]}}]

    build = _agent_build(config, monkeypatch)

    functions = build.spec.functions
    assert {"schedule_tool_call", "run_scheduled_call"} & set(functions) == ({offered} if offered else set())
    names = [middleware.__name__ for middleware in build.tool_policy]
    assert names.count("bind_live_functions") == int(offered is not None)
    assert (names[0] == "bind_live_functions") is (offered is not None)


def test_the_live_functions_binding_is_freed_without_a_garbage_collection() -> None:
    """The step binding a run's functions holds no reference cycle, so dropping the run's policy frees it at once."""
    functions = {function.name: function for function in adapt_toolkit(SchedulerTools(), key="scheduler").functions}
    with gc_paused():
        policy = bind_live_tools(functions, ())
        released = weakref.ref(policy[0])
        del policy
        assert released() is None


@pytest.mark.asyncio
async def test_an_agent_build_runs_a_stored_call_through_its_own_function_and_policy(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    configured_slack: list[dict[str, object]],
) -> None:
    """The runner the agent's build offers finds the stored call among the build's functions and runs it once."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    config = _code_config()
    config.agents[_AGENT].tools = [_TOOLKIT]
    build = _agent_build(config, monkeypatch)
    assert build.spec.functions["post_slack_message"].gate is ToolGate.POLICY
    try:
        await _armed(manager)

        result = await _run_in_build(manager, build, config)

        assert result == "sent"
        assert configured_slack == [_ARGUMENTS]
        assert await _binding_column(journal, "outcome") == "completed"
    finally:
        await manager.shutdown()


_SHARED_NAME_ORDERS = pytest.mark.parametrize(
    "configured",
    [(_TOOLKIT, _MIRRORED_TOOLKIT), (_MIRRORED_TOOLKIT, _TOOLKIT)],
    ids=["stored-toolkit-first", "stored-toolkit-shadowed"],
)


@pytest.mark.asyncio
@_SHARED_NAME_ORDERS
async def test_scheduling_a_name_two_toolkits_share_stores_the_toolkit_the_run_offers(
    monkeypatch: pytest.MonkeyPatch,
    configured_slack_pair: dict[str, list[dict[str, object]]],
    configured: tuple[str, str],
) -> None:
    """The build offers one function per name, the first configured toolkit's, and the stored call names that toolkit."""
    config = _gated_config()
    config.agents["general"].tools = list(configured)
    build = _agent_build(config, monkeypatch, "general")
    context = _tool_context(config)
    request = AsyncMock(return_value=True)

    with (
        scheduled_call_approvals(request_scheduled_call_approval=request),
        tool_runtime_context(context),
        _responders(config, "general"),
    ):
        _answer(
            await run_tool_call(
                build.spec.functions["schedule_tool_call"],
                {
                    "tool_name": "post_slack_message",
                    "arguments_json": canonical_arguments(_ARGUMENTS),
                    "execute_at": "2030-01-02T09:00:00-05:00",
                    "description": "Morning DM",
                },
                ToolCallContext(run_id="run", session_id="session", call_id="call-1", user_id=None),
                middleware=agent_tool_middleware(build),
            ),
        )

    [binding] = request.await_args.args
    assert binding.toolkit_name == configured[0]
    assert configured_slack_pair == {_TOOLKIT: [], _MIRRORED_TOOLKIT: []}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("configured", "expected", "stored_toolkit_runs", "outcome"),
    [
        ((_TOOLKIT, _MIRRORED_TOOLKIT), "sent", [_ARGUMENTS], "completed"),
        (
            (_MIRRORED_TOOLKIT, _TOOLKIT),
            ToolOutcome(
                content=f"❌ Scheduled call `{_TASK}` did not run: "
                "`post_slack_message` now comes from another toolkit than the one the call was stored for.",
                is_error=True,
            ),
            [],
            None,
        ),
    ],
    ids=["stored-toolkit-first", "stored-toolkit-shadowed"],
)
async def test_a_stored_call_runs_only_the_function_the_run_offers_under_its_name(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    configured_slack_pair: dict[str, list[dict[str, object]]],
    configured: tuple[str, str],
    expected: object,
    stored_toolkit_runs: list[dict[str, object]],
    outcome: str | None,
) -> None:
    """A stored call runs the function the model's own call of its name runs, and only when its toolkit offers it.

    When another toolkit configured earlier shadows the stored toolkit's function, the call is refused unspent.
    """
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    config = _code_config()
    config.agents[_AGENT].tools = list(configured)
    build = _agent_build(config, monkeypatch)
    try:
        await _armed(manager)

        result = await _run_in_build(manager, build, config)

        assert result == expected
        assert configured_slack_pair == {_TOOLKIT: stored_toolkit_runs, _MIRRORED_TOOLKIT: []}
        assert await _binding_column(journal, "outcome") == outcome
        assert (await _binding_column(journal, "consumed_at_ns") is None) == (outcome is None)

        # The model's own call of the name runs the first configured toolkit's function.
        with tool_runtime_context(_turn_context(config)):
            _answer(
                await run_tool_call(
                    build.spec.functions["post_slack_message"],
                    _OTHER_ARGUMENTS,
                    ToolCallContext(run_id="run", session_id="session", call_id="call-2", user_id=None),
                    middleware=agent_tool_middleware(build),
                ),
            )

        assert configured_slack_pair[configured[0]][-1] == _OTHER_ARGUMENTS
        assert _OTHER_ARGUMENTS not in configured_slack_pair[configured[1]]
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scope", "gate", "runs_replacement"),
    [
        (None, ToolGate.POLICY, False),
        ("any_arguments", ToolGate.POLICY, True),
        ("any_arguments", ToolGate.CONFIRM, False),
    ],
    ids=["exact", "any-arguments", "self-confirming-tool"],
)
async def test_replacement_arguments_run_only_under_an_any_arguments_approval(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
    scope: str | None,
    gate: ToolGate,
    runs_replacement: bool,
) -> None:
    """The agent's own arguments replace the stored ones only when any arguments were approved for that tool.

    The rule that gates the tool lets an approval cover other arguments; a tool's own confirmation covers only its own.
    """
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    runs: list[dict[str, object]] = []
    agent = _live_agent(runs, gate=gate)
    try:
        await _armed(manager, scope=scope)

        result = await _run(manager, agent, arguments_json='{"channel": "U999", "text": "Other"}')

        if runs_replacement:
            assert result == "sent"
            assert [{key: run[key] for key in ("channel", "text")} for run in runs] == [_OTHER_ARGUMENTS]
        else:
            assert "only the stored arguments" in _failed_answer(result)
            assert runs == []
            assert await _binding_column(journal, "consumed_at_ns") is None
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "replacement",
    [
        {"section": "notifications", "setting": "notificationSound"},
        {"section": "server-accounts"},
    ],
    ids=["focused-tile", "new-section"],
)
async def test_scheduled_any_arguments_cannot_open_a_new_settings_target(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
    replacement: dict[str, object],
) -> None:
    """An existing scheduled Settings approval cannot be spent on a focused tile or new section."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    binding = replace(
        _binding(),
        toolkit_name="chat_ui",
        tool_name="open_settings",
        arguments_json=canonical_arguments({"section": "notifications"}),
    )
    try:
        assert await manager.request_scheduled_call_approval(
            binding,
            approver_user_id=_REQUESTER,
            scheduled_for_text="9:00 AM EDT",
            any_arguments_offered=True,
        )
        assert (await _decide(manager, "approved", scheduled_scope=ANY_ARGUMENTS)).consumed
        assert await _arm(manager) == "armed"
        agent = _live_agent(toolkit=ChatUITools(), toolkit_name="chat_ui")
        result = await _run(manager, agent, arguments_json=canonical_arguments(replacement))
        assert "only the stored arguments" in _failed_answer(result)
        assert await _binding_column(journal, "consumed_at_ns") is None
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("fired", [True, False], ids=["after-its-time", "before-its-time"])
async def test_unapproved_call_offers_the_ordinary_way_only_once_its_time_has_come(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
    fired: bool,
) -> None:
    """Without an approval nothing runs; only at its time does the agent learn how to ask for approval instead."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    runs: list[dict[str, object]] = []
    offset = timedelta(minutes=-1) if fired else timedelta(minutes=1)
    try:
        assert await _schedule(manager, execute_at=datetime.now(UTC) + offset)

        result = _failed_answer(await _run(manager, _live_agent(runs)))

        assert "has not approved it" in result
        assert ("call `post_slack_message` with these arguments" in result) is fired
        assert (canonical_arguments(_ARGUMENTS) in result) is fired
        assert ("it runs when its task fires" in result) is not fired
        assert runs == []
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("agent_kind", "thread_id", "reason"),
    [
        ("none", _THREAD, "own conversation turn"),
        ("live", "$other-thread", "another agent, conversation, or requester"),
        ("without-tool", _THREAD, "not one of this agent's tools"),
        ("other-toolkit", _THREAD, "now comes from another toolkit than the one the call was stored for"),
    ],
    ids=["no-live-agent", "other-thread", "tool-gone", "same-name-other-toolkit"],
)
async def test_call_that_cannot_run_here_spends_nothing(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
    agent_kind: str,
    thread_id: str,
    reason: str,
) -> None:
    """A run outside the agent's own turn, elsewhere, or without the stored toolkit is refused before claiming."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    agent = {
        "none": None,
        "live": _live_agent(),
        "without-tool": _LiveRun(()),
        "other-toolkit": _live_agent(toolkit_name="other_slack"),
    }[agent_kind]
    try:
        await _armed(manager)

        result = await _run(manager, agent, context=_turn_context(_code_config(), thread_id=thread_id))

        assert reason in _failed_answer(result)
        assert await _binding_column(journal, "consumed_at_ns") is None
    finally:
        await manager.shutdown()


class _MediaSlackTools(_SlackTools):
    """The recording Slack toolkit whose one function also takes the run's images, and records the images it got."""

    def post_slack_message(self, channel: str, text: str = "", images: Sequence[Image] | None = None) -> object:
        """Post a Slack message with the run's images.

        Args:
            channel: Channel or user ID.
            text: Message text.
            images: The run's images, which the model never supplies.

        """
        outcome = super().post_slack_message(channel, text)
        self.runs[-1]["images"] = images
        return outcome


@pytest.mark.asyncio
async def test_call_that_needs_live_input_is_refused_before_spending_its_approval(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    """A stored call whose function now ends the turn runs nothing, unspent."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    runs: list[dict[str, object]] = []
    agent = _live_agent(runs, stop_after_tool_call=True)
    try:
        await _armed(manager)

        result = await _run(manager, agent)

        assert "needs live input or conversation control" in _failed_answer(result)
        assert runs == []
        assert await _binding_column(journal, "consumed_at_ns") is None
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("wrapped", [False, True], ids=["plain", "behind-output-files"])
async def test_a_stored_call_of_a_tool_that_takes_the_runs_media_runs_without_media_as_its_live_calls_do(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
    wrapped: bool,
) -> None:
    """A tool's live calls get no run media, so its stored call runs, getting none either.

    The output-file wrapper gives the function a signature of its own, and the media parameter still shows through it.
    """
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    runs: list[dict[str, object]] = []
    toolkit = _MediaSlackTools(runs)
    if wrapped:
        configure_toolkit_functions(toolkit, output_files=ToolOutputFilePolicy(workspace_root=tmp_path))
    agent = _live_agent(toolkit=toolkit)
    try:
        await _armed(manager)

        result = await _run(manager, agent)
        await agent.call("post_slack_message", **_ARGUMENTS)

        assert result == "sent"
        assert [{key: run[key] for key in ("channel", "text", "images")} for run in runs] == [
            {**_ARGUMENTS, "images": None},
            {**_ARGUMENTS, "images": None},
        ]
        assert await _binding_column(journal, "outcome") == "completed"
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "text"),
    [(RuntimeError("slack is down"), "slack is down"), (TimeoutError(), "TimeoutError")],
    ids=["with_text", "without_text"],
)
async def test_failed_call_spends_its_approval_and_records_the_failure(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
    error: Exception,
    text: str,
) -> None:
    """A claimed call that fails is never retried; its outcome and reason, or its type name, are reported."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    try:
        await _armed(manager)

        result = await _run(manager, _live_agent(outcome=error))

        assert _failed_answer(result).endswith(f"failed: {text}")
        assert await _binding_column(journal, "outcome") == "failed"
        assert await _claim(manager) == "used"
    finally:
        await manager.shutdown()


def test_only_the_built_in_scheduled_call_runner_skips_approval_gating() -> None:
    """A rule gating everything leaves run_scheduled_call ungated, but not a same-named plugin function."""
    config = Config(tool_approval=ToolApprovalConfig(default="require_approval"))

    def run_scheduled_call() -> str:
        """Plugin function that shares the runner's name."""
        return "plugin"

    scheduler = gated_functions(SchedulerTools(), config, registered_tool_name="scheduler")
    plugin = gated_functions(Toolkit(name="plugin", tools=[run_scheduled_call]), config, registered_tool_name="plugin")

    assert scheduler["run_scheduled_call"].gate is None
    assert scheduler["schedule_tool_call"].gate is ToolGate.POLICY
    assert plugin["run_scheduled_call"].gate is ToolGate.POLICY


def test_scheduler_tools_expose_their_arguments_to_the_model() -> None:
    """The model sees each tool's real parameters and nothing else."""
    prepared = {function.name: function for function in adapt_toolkit(SchedulerTools()).functions}

    schedule = prepared["schedule_tool_call"].parameters
    run = prepared["run_scheduled_call"].parameters
    assert sorted(schedule["properties"]) == ["arguments_json", "description", "execute_at", "tool_name"]
    assert sorted(schedule["required"]) == ["arguments_json", "description", "execute_at", "tool_name"]
    assert sorted(run["properties"]) == ["arguments_json", "task_id"]
    assert run["required"] == ["task_id"]


@pytest.mark.asyncio
async def test_cancelled_task_runs_nothing_and_offers_no_other_way(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    """A cancelled task's call does not run, and the agent is not pointed at making it anyway."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    runs: list[dict[str, object]] = []
    try:
        await _armed(manager)
        await manager.withdraw_scheduled_call_approval(_TASK, reason="Schedule cancelled.")

        result = _failed_answer(await _run(manager, _live_agent(runs)))

        assert "withdrawn when the task was cancelled" in result
        assert "with these arguments" not in result
        assert runs == []
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_misspelled_argument_is_refused_when_scheduling() -> None:
    """An invalid argument is refused up front, before posting an approval card."""
    context = _tool_context(_gated_config())
    request = AsyncMock(return_value=True)

    with (
        scheduled_call_approvals(request_scheduled_call_approval=request),
        tool_runtime_context(context),
        _responders(context.config, "general"),
        pytest.raises(SchedulingError, match="current parameters"),
    ):
        await _schedule_from_tool(arguments_json='{"channel": "U1", "txet": "typo"}')

    request.assert_not_awaited()
    context.client.room_put_state.assert_not_awaited()


_CHAT_NAVIGATION_SCHEDULE_CASES = (
    pytest.param("open_settings", '{"section": "notifcations"}', None, "current parameters", id="misspelled-section"),
    pytest.param(
        "open_settings",
        '{"section": "notifications", "setting": "messageSpacing"}',
        None,
        "Invalid destination parameters",
        id="setting-on-wrong-page",
    ),
    pytest.param(
        "open_ui",
        '{"destination": "settings/unknown"}',
        None,
        "Unknown destination",
        id="unknown-destination",
    ),
    pytest.param(
        "open_ui",
        '{"destination": "settings/appearance"}',
        "open_settings",
        "open_settings destinations are excluded",
        id="excluded-settings",
    ),
    pytest.param(
        "open_ui",
        '{"destination": "room/panel/members"}',
        "open_panel",
        "open_panel destinations are excluded",
        id="excluded-panels",
    ),
    pytest.param(
        "open_ui",
        '{"destination": "room/panel/computer", "params": {"room": "!other:test"}}',
        None,
        "must use the current room",
        id="wrong-room",
    ),
    pytest.param(
        "open_ui",
        '{"destination": "room/panel/computer", "params": {"thread": "$other"}}',
        None,
        "must use the current thread",
        id="wrong-thread",
    ),
    pytest.param(
        "open_ui",
        '{"destination": "room/panel/computer", "params": {"agent": "stranger"}}',
        None,
        "Only this agent",
        id="wrong-agent",
    ),
    pytest.param(
        "open_settings",
        '{"section": "general", "setting": "messageSpacing"}',
        None,
        None,
        id="focused-legacy-alias",
    ),
    pytest.param(
        "open_ui",
        '{"destination": "settings/appearance", "params": {"setting": "messageSpacing"}}',
        "open_panel",
        None,
        id="focused-destination",
    ),
    pytest.param("open_panel", "{}", "open_settings", None, id="members-with-unrelated-exclusion"),
)


def _chat_navigation_agent(context: ToolRuntimeContext, excluded: str | None) -> _LiveRun:
    toolkit = get_tool_by_name(
        "chat_ui",
        context.runtime_paths,
        tool_config_overrides={"exclude_tools": [excluded]} if excluded is not None else {},
        worker_target=None,
        tools=builtin_tool_registry(),
    )
    assert isinstance(toolkit, ChatUITools)
    return _live_agent(toolkit=toolkit, toolkit_name="chat_ui")


@pytest.mark.asyncio
@pytest.mark.parametrize(("tool_name", "arguments_json", "excluded", "error"), _CHAT_NAVIGATION_SCHEDULE_CASES)
async def test_schedule_chat_navigation_validates_destination_before_posting_approval(
    tool_name: str,
    arguments_json: str,
    excluded: str | None,
    error: str | None,
) -> None:
    """Only supported Chat navigation arguments reach the approval card."""
    context = _tool_context(_gated_config(tool_name))
    request = AsyncMock(return_value=True)
    agent = _chat_navigation_agent(context, excluded)

    with (
        scheduled_call_approvals(request_scheduled_call_approval=request),
        tool_runtime_context(context),
        _responders(context.config, "general"),
        pytest.raises(SchedulingError, match=error) if error is not None else nullcontext(),
    ):
        await agent.call(
            "schedule_tool_call",
            tool_name=tool_name,
            arguments_json=arguments_json,
            execute_at="2030-01-02T09:00:00-05:00",
            description="Open Chat destination",
        )

    if error is None:
        request.assert_awaited_once()
        assert request.await_args.args[0].arguments_json == canonical_arguments(json.loads(arguments_json))
        assert request.await_args.kwargs["any_arguments_offered"] is (tool_name == "open_panel")
    else:
        request.assert_not_awaited()
        context.client.room_put_state.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("tool_name", "arguments_json", "excluded", "error"), _CHAT_NAVIGATION_SCHEDULE_CASES)
async def test_scheduled_chat_navigation_validates_destination_before_spending_approval(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
    tool_name: str,
    arguments_json: str,
    excluded: str | None,
    error: str | None,
) -> None:
    """Valid stored calls send once, and invalid stored arguments leave their approval untouched."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    context = make_chat_ui_context(
        tmp_path,
        room_id=_ROOM,
        thread_id=_THREAD,
        requester_id=_REQUESTER,
        agent_name="general",
    )
    binding = replace(
        _binding(),
        agent_name=context.agent_name,
        toolkit_name="chat_ui",
        tool_name=tool_name,
        arguments_json=canonical_arguments(json.loads(arguments_json)),
    )
    try:
        assert await manager.request_scheduled_call_approval(
            binding,
            approver_user_id=_REQUESTER,
            scheduled_for_text="9:00 AM EDT",
            any_arguments_offered=False,
        )
        # An exact-only card has no scope picker; a plain approval must arm the stored arguments only.
        assert (await _decide(manager, "approved")).consumed
        assert await _arm(manager) == "armed"
        assert await _binding_column(journal, "armed_scope") == EXACT_ARGUMENTS

        result = await _run(manager, _chat_navigation_agent(context, excluded), context=context)

        if error is None:
            assert isinstance(result, str)
            assert json.loads(result)["status"] == "ok"
            assert await _binding_column(journal, "outcome") == "completed"
            assert await _binding_column(journal, "consumed_at_ns") is not None
            context.client.room_send.assert_awaited_once()
            action = sent_chat_ui_content(context)["io.mindroom.ui_action"]
            assert isinstance(action, dict)
            if tool_name == "open_panel":
                assert action["action"] == "open_panel"
                assert action["panel"] == "members"
            else:
                assert action["destination"] == "settings/appearance"
                assert action["params"] == {"setting": "messageSpacing"}
        else:
            assert error in _failed_answer(result)
            assert await _binding_column(journal, "consumed_at_ns") is None
            context.client.room_send.assert_not_awaited()
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_reused_task_id_never_borrows_or_withdraws_another_tasks_approval(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    """A second card for a task ID that already has a stored call is refused, leaving the first one intact."""
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    try:
        await _armed(manager)

        assert not await manager.request_scheduled_call_approval(
            replace(_binding(), arguments_json=canonical_arguments(_OTHER_ARGUMENTS)),
            approver_user_id=_REQUESTER,
            scheduled_for_text="9:00 AM EDT",
            any_arguments_offered=False,
        )

        call = await manager.scheduled_call(_TASK)
        assert call is not None
        assert call.arguments_json == canonical_arguments(_ARGUMENTS)
        assert isinstance(await _claim(manager), ScheduledCallClaim)
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_editing_a_pre_approved_task_through_tool_is_refused_before_parsing() -> None:
    """The edit tool says to cancel and schedule again, without spending a model call on the new text."""
    context = _tool_context(_gated_config())
    workflow = ScheduledWorkflow(
        created_by="@user:localhost",
        schedule_type="once",
        execute_at=datetime.now(UTC) + timedelta(hours=1),
        message="@general Run scheduled call",
        description="Morning DM",
        room_id="!room:localhost",
        thread_id="$thread",
        pre_approved_call=True,
    )
    record = ScheduledTaskRecord(
        task_id="task1234",
        room_id="!room:localhost",
        status="pending",
        created_at=datetime.now(UTC),
        workflow=workflow,
    )
    with (
        patch("mindroom.scheduling.tasks.get_scheduled_task", new=AsyncMock(return_value=record)),
        tool_runtime_context(context),
        pytest.raises(SchedulingError, match="cannot be edited; cancel it and schedule the call again"),
    ):
        await SchedulerTools().scheduler(action="edit", task_id="task1234", message="move it to 10am")

    context.client.room_put_state.assert_not_awaited()


class _StreamingSlackTools(Toolkit):
    """A configured Slack toolkit whose function streams its result in two parts."""

    def __init__(self) -> None:
        super().__init__(name="slack", tools=[self.post_slack_message])

    def post_slack_message(self, channel: str, text: str = "") -> Iterator[str]:
        """Stream a Slack message.

        Args:
            channel: Channel or user ID.
            text: Message text.

        """
        yield f"{channel}: "
        yield text


class _AsyncStreamingSlackTools(Toolkit):
    """The streaming Slack toolkit with an asynchronous generator for its function."""

    def __init__(self) -> None:
        super().__init__(name="slack", tools=[self.post_slack_message])

    async def post_slack_message(self, channel: str, text: str = "") -> AsyncIterator[str]:
        """Stream a Slack message.

        Args:
            channel: Channel or user ID.
            text: Message text.

        """
        yield f"{channel}: "
        await asyncio.sleep(0)
        yield text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "toolkit_class",
    [_StreamingSlackTools, _AsyncStreamingSlackTools],
    ids=["generator", "async-generator"],
)
async def test_a_streaming_tool_runs_to_the_end_of_its_stream(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    toolkit_class: type[Toolkit],
) -> None:
    """A tool that streams its result runs as a scheduled call through the agent's build and returns the whole stream.

    The agent runs it behind the output-file wrapper, which hands the stream on undrained.
    """
    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    config = _code_config()
    config.agents[_AGENT].tools = [_TOOLKIT]
    with registered_toolkit(_TOOLKIT, toolkit_class):
        build = _agent_build(config, monkeypatch)
        parameters = build.spec.functions["post_slack_message"].parameters
        assert "mindroom_output_path" in parameters["properties"]
        try:
            await _armed(manager)

            result = await _run_in_build(manager, build, config)

            assert result == "U123: Good morning!"
            assert await _binding_column(journal, "outcome") == "completed"
        finally:
            await manager.shutdown()


@pytest.mark.asyncio
async def test_scheduler_functions_are_never_scheduled_calls() -> None:
    """The runner and the scheduler cannot be stored as the call a schedule runs later."""
    context = _tool_context(_gated_config())

    with tool_runtime_context(context), _responders(context.config, "general"):
        for tool_name in ("run_scheduled_call", "schedule_tool_call"):
            with pytest.raises(SchedulingError, match="not one of this agent's tools"):
                await _live_agent().call(
                    "schedule_tool_call",
                    tool_name=tool_name,
                    arguments_json='{"task_id": "abc"}',
                    execute_at="2030-01-02T09:00:00-05:00",
                    description="Run the runner",
                )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool_name", "arguments_json"),
    [("thread_model", '{"action": "switch", "model_name": "default"}'), ("run_subagent", '{"task": "Research"}')],
)
async def test_a_model_switch_or_subagent_call_is_never_a_scheduled_call(tool_name: str, arguments_json: str) -> None:
    """A stored call can neither exercise conversation control nor run a child turn in its conversation later.

    A switch may stop the run that makes it, so it is conversation control; a subagent call runs a child turn.
    """
    context = _tool_context(_gated_config())

    def run_subagent(task: str) -> str:
        """Run a subagent."""
        return task

    toolkit = {
        "thread_model": (ThreadModelTools(), "thread_model"),
        "run_subagent": (Toolkit(name="delegate", tools=[run_subagent]), "delegate"),
    }[tool_name]
    with (
        tool_runtime_context(context),
        _responders(context.config, "general"),
        pytest.raises(SchedulingError, match="needs live input or conversation control"),
    ):
        await _LiveRun((toolkit,)).call(
            "schedule_tool_call",
            tool_name=tool_name,
            arguments_json=arguments_json,
            execute_at="2030-01-02T09:00:00-05:00",
            description="Run later",
        )


@pytest.mark.asyncio
async def test_a_function_generated_for_the_agent_is_never_a_scheduled_call() -> None:
    """A function no configured toolkit offers, such as the knowledge search, names no toolkit a stored call could."""
    context = _tool_context(_gated_config())

    def search_knowledge_base(query: str) -> str:
        """Search the knowledge base."""
        return query

    run = _LiveRun(((Toolkit(name="search_knowledge_base", tools=[search_knowledge_base]), None),))
    with (
        tool_runtime_context(context),
        _responders(context.config, "general"),
        pytest.raises(SchedulingError, match="not one of this agent's tools"),
    ):
        await run.call(
            "schedule_tool_call",
            tool_name="search_knowledge_base",
            arguments_json='{"query": "handbook"}',
            execute_at="2030-01-02T09:00:00-05:00",
            description="Search later",
        )


def test_both_start_goal_offers_reject_scheduling() -> None:
    """The refusing offer has the same schema but cannot be scheduled any more than the real tool can."""
    (real,) = START_GOAL_TOOL_OFFER.toolkit.functions
    (refusing,) = REFUSED_GOAL_START_TOOL_OFFER.toolkit.functions
    assert real.definition() == refusing.definition()
    for function in (real, refusing):
        assert unschedulable_reason("start_goal", function) is not None


def test_outside_an_agent_run_no_call_can_be_stored(tmp_path: Path) -> None:
    """Without an agent run's functions bound, scheduling finds no tool to store."""
    with pytest.raises(SchedulingError) as exc_info:
        prepare_scheduled_call("post_slack_message", '{"channel": "U1"}', context=make_chat_ui_context(tmp_path))

    assert str(exc_info.value) == "`post_slack_message` is not one of this agent's tools in this conversation."


@pytest.mark.asyncio
async def test_prepare_scheduled_call_allows_explicit_null_only_for_derived_nullable_optionals(tmp_path: Path) -> None:
    """Scheduled calls admit explicit null for derived ``X | None = None`` and reject it for non-nullable/authored."""

    def derived_lookup(query: str, tag: str | None = None, count: int = 5) -> str:
        return f"{query}:{tag}:{count}"

    authored_schema = {
        "type": "object",
        "properties": {"query": {"type": "string"}, "tag": {"type": "string"}},
        "required": ["query"],
    }

    @passthrough_tool(name="authored_lookup", parameters=authored_schema)
    def authored_lookup(query: str, tag: str | None = None) -> str:
        return f"{query}:{tag}"

    def schedule_tool_call() -> str:
        return "ok"

    functions = {
        "schedule_tool_call": replace(adapt_callable(schedule_tool_call), toolkit="scheduler"),
        "derived_lookup": replace(adapt_callable(derived_lookup), toolkit="notes"),
        "authored_lookup": replace(adapt_callable(authored_lookup), toolkit="notes"),
    }
    (binder,) = bind_live_tools(functions, ())

    context = make_chat_ui_context(tmp_path)

    async def check(_arguments: dict[str, object]) -> object:
        resolved, parsed = prepare_scheduled_call("derived_lookup", '{"query": "hi", "tag": null}', context=context)
        assert resolved.function.parameters["properties"]["tag"] == {"type": "string"}
        assert parsed == {"query": "hi", "tag": None}
        with pytest.raises(SchedulingError, match="do not match the tool's current parameters"):
            prepare_scheduled_call("derived_lookup", '{"query": "hi", "count": null}', context=context)
        with pytest.raises(SchedulingError, match="do not match the tool's current parameters"):
            prepare_scheduled_call("authored_lookup", '{"query": "hi", "tag": null}', context=context)
        return "ok"

    call = ToolCall(
        function=functions["schedule_tool_call"],
        arguments={},
        context=ToolCallContext(run_id="run-1", session_id="session-1", user_id=_REQUESTER),
    )
    assert await binder(call, check) == "ok"


class _CompatSlackTools(_SlackTools):
    """Slack toolkit hiding a legacy compat kwarg from its open offered schema."""

    def offered_function(self, function: ToolFunction) -> ToolFunction:
        properties = {
            name: schema for name, schema in function.parameters["properties"].items() if name != "legacy_tag"
        }
        return replace(
            function,
            parameters={**function.parameters, "properties": properties},
            compat_parameters=frozenset({"legacy_tag"}),
        )

    def post_slack_message(self, channel: str, text: str = "", legacy_tag: str | None = None) -> object:
        outcome = super().post_slack_message(channel, text)
        self.runs[-1]["legacy_tag"] = legacy_tag
        return outcome


@pytest.mark.asyncio
async def test_compat_parameters_allow_hidden_kwargs_without_reopening_disabled_action_params(
    journal_database: Callable[[], EventJournalStore],
    tmp_path: Path,
) -> None:
    """Only declared compat_parameters pass scheduled validation/replay; disabled-action hidden params stay rejected."""
    runs: list[dict[str, object]] = []
    compat_toolkit = _CompatSlackTools(runs)
    compat_args: dict[str, object] = {**_ARGUMENTS, "legacy_tag": "v1"}
    functions = {
        fn.name: fn
        for tk, key in (
            (compat_toolkit, _TOOLKIT),
            (SerperTools(enable_scrape_webpage=False), "serper"),
            (SchedulerTools(), "scheduler"),
        )
        for fn in adapt_toolkit(tk, key=key).functions
    }
    (binder,) = bind_live_tools(functions, ())

    context = make_chat_ui_context(tmp_path)

    async def verify_prepare(_arguments: dict[str, object]) -> object:
        resolved, parsed = prepare_scheduled_call(
            "post_slack_message",
            canonical_arguments(compat_args),
            context=context,
        )
        assert "legacy_tag" not in resolved.function.parameters["properties"]
        assert parsed == compat_args
        assert "url" not in functions["serper"].parameters["properties"]
        with pytest.raises(SchedulingError, match="do not match the tool's current parameters"):
            prepare_scheduled_call(
                "serper",
                '{"action": "web", "query": "hi", "url": "https://example.org"}',
                context=context,
            )
        return "ok"

    call = ToolCall(
        function=functions["schedule_tool_call"],
        arguments={},
        context=ToolCallContext(run_id="run-1", session_id="session-1", user_id=_REQUESTER),
    )
    assert await binder(call, verify_prepare) == "ok"

    journal = journal_database()
    manager = _manager(journal, tmp_path, [])
    try:
        assert await manager.request_scheduled_call_approval(
            replace(_binding(), arguments_json=canonical_arguments(compat_args)),
            approver_user_id=_REQUESTER,
            scheduled_for_text="9:00 AM EDT",
            any_arguments_offered=False,
        )
        assert (await _decide(manager, "approved")).consumed is True
        assert await _arm(manager) == "armed"
        assert await _run(manager, _live_agent(toolkit=compat_toolkit)) == "sent"
        assert [{k: run[k] for k in ("channel", "text", "legacy_tag")} for run in runs] == [compat_args]
        assert await _binding_column(journal, "outcome") == "completed"
    finally:
        await manager.shutdown()
