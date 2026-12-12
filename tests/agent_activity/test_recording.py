"""Exercise forward recording at the primary's existing committed boundaries."""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import pytest

from mindroom.agent_activity.classify import action_id
from mindroom.agent_activity.models import now_ms
from mindroom.agent_activity.recorder import AgentActivityRecorder
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.automations.runner import AutomationRunner, _Chain
from mindroom.automations.steps import Ask
from mindroom.background_tasks import wait_for_background_tasks
from mindroom.config.automations import PluginAutomation
from mindroom.config.generated_agents import GeneratedAgentInfo
from mindroom.config.main import Config
from mindroom.custom_tools import matrix_user_writes
from mindroom.custom_tools.matrix_user_authority import MatrixUserActor
from mindroom.delegation.records import DelegationMetadata, DelegationRecordOwner
from mindroom.entity_resolution import persist_offline_entity_accounts
from mindroom.event_journal import approval_signals
from mindroom.event_journal.approval_calls import ApprovalCall, CallKey, approval_arguments_digest
from mindroom.event_journal.approval_cards import ApprovalCardReservation
from mindroom.event_journal.models import EventClass, EventKind, InboundEvent
from mindroom.event_journal.projection import ProjectedEvent
from mindroom.external_triggers import executor as external_executor
from mindroom.external_triggers.models import ExternalTriggerPayload
from mindroom.external_triggers.store import ExternalTriggerTarget, TriggerDeliverySnapshot
from mindroom.final_delivery import Completed, Failed, FailureCause, FinalDeliveryOutcome, Owed
from mindroom.hooks.registry import HookRegistry, HookRegistryState
from mindroom.matrix.client_delivery import DeliveredMatrixEvent
from mindroom.message_target import MessageTarget
from mindroom.orchestrator import _MultiAgentOrchestrator
from mindroom.post_response_effects import PostResponseEffectsDeps, ResponseOutcome, apply_post_response_effects
from mindroom.reactive_triggers import dispatch
from mindroom.reactive_triggers.models import (
    ReactiveTriggerRecord,
    RoomMessageSourceSpec,
    TriggerEvent,
    TriggerTargetSpec,
)
from mindroom.reactive_triggers.service import ReactiveTriggerService
from mindroom.reactive_triggers.store import ReactiveTriggerStore
from mindroom.reply_lifecycle import WriteStage as DeliveryStage
from mindroom.reply_turn.locked_turn import LockedTurns
from mindroom.scheduling import executor as scheduling_executor
from mindroom.scheduling.executor import ScheduledWorkflowOutcome
from mindroom.scheduling.tasks import ScheduledWorkflow
from mindroom.tool_system.invocation import ToolCallContext, run_tool_call
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.tool_hooks import build_tool_hook_middleware
from mindroom.tool_system.toolkits import adapt_callable
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from tests.agent_activity.helpers import ALIAS, ALICE, ROOM
from tests.approval_continuation_helpers import approval_continuation
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.reply_span_helpers import paused_for_approval
from tests.runtime_fixture_helpers import make_conversation_reader_mock, make_relation_lookup
from tests.runtime_fixture_helpers import test_runtime_paths as runtime_paths_for
from tests.support.common import SETTLE_TIMEOUT_SECONDS

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.event_journal.backend import Transaction


def _config() -> Config:
    return Config.model_validate({"agents": {"helper": {"display_name": "Helper"}}, "memory": {"backend": "none"}})


@pytest.mark.asyncio
async def test_runtime_follows_only_committed_approval_signals_and_drains_on_shutdown(tmp_path: Path) -> None:
    """Shown, approved, denied, and expired cards share the lifecycle of the runtime-owned index."""
    paths = runtime_paths_for(tmp_path)
    config = _config()
    runtime = _MultiAgentOrchestrator(runtime_paths=paths, config=config, api_enabled=False)
    await runtime._bind_event_journal()
    journal = runtime.event_journal_store()
    bound = runtime.embedded_runtime()
    assert bound.redacted_event_ids is not None
    assert bound.activity_store is not None
    payload = {
        "agent_name": "helper",
        "requester_id": ALICE,
        "tool_name": "example_tool",
        "thread_id": "$thread",
        "requested_at": datetime.now(UTC).isoformat(),
        "arguments": {"password": "fixture-password", "path": "notes"},
        "full_arguments": {"extra": "not part of the preview"},
    }
    key = CallKey.detached("run", "call")

    def send_then_rollback(tx: Transaction) -> None:
        approval_signals.shown(tx, approval_signals.ShownCard("lost", "$lost", ROOM, payload))
        msg = "write refused"
        raise ValueError(msg)

    try:
        with pytest.raises(ValueError, match="write refused"):
            await journal.backend.write(send_then_rollback)
        for status in ("pending", "approved", "denied", "expired"):
            card = approval_signals.ShownCard(status, f"${status}", ROOM, payload, "journal-owner", "helper@account")
            await journal.backend.write(lambda tx, card=card: approval_signals.shown(tx, card))
            if status != "pending":
                decision = approval_signals.DecidedCard(
                    card.delivery_id,
                    card.card_event_id,
                    ROOM,
                    status,
                    None,
                    None,
                    False,
                    payload,
                    card.principal_id,
                    card.sender_principal_id,
                )
                await journal.backend.write(lambda tx, decision=decision: approval_signals.decided(tx, key, decision))
                await journal.backend.write(lambda tx, card=card: approval_signals.shown(tx, card))
    finally:
        await runtime.stop()
    records = await bound.activity_store.read("1", (), 20)
    assert len(records) == 4
    actions = {record.detail.action_id: record.detail for record in records}
    for status, expected in (
        ("pending", ("running", {"raw_status": "pending_approval"})),
        ("approved", ("approved", {})),
        ("denied", ("denied", {"raw_status": "denied"})),
        ("expired", ("denied", {"raw_status": "expired"})),
    ):
        row = actions[action_id("approval", "journal-owner", status)]
        assert (row.status, row.metadata) == expected
        assert row.redacted_args_preview
        assert "notes" in row.redacted_args_preview
        assert "fixture-password" not in row.model_dump_json()
        assert "not part of the preview" not in row.model_dump_json()


@pytest.mark.asyncio
async def test_approval_settles_after_requester_alias_changes_on_reload(tmp_path: Path) -> None:
    """A terminal signal settles the same card without changing its original attribution or preview."""
    runtime = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(tmp_path), config=_config(), api_enabled=False)
    await runtime._bind_event_journal()
    journal = runtime.event_journal_store()
    store = runtime.embedded_runtime().activity_store
    assert store is not None
    requested_at = datetime.now(UTC)
    payload = {
        "agent_name": "helper",
        "requester_id": ALIAS,
        "tool_name": "example_tool",
        "requested_at": requested_at.isoformat(),
        "arguments": {"path": "original-preview"},
    }
    card = approval_signals.ShownCard("card", "$card", ROOM, payload, "journal-owner", "helper@account")
    try:
        await journal.backend.write(lambda tx: approval_signals.shown(tx, card))
        runtime.config = Config.model_validate(
            {
                "agents": {"helper": {"display_name": "Helper", "private": {"per": "user"}}},
                "authorization": {"aliases": {ALICE: [ALIAS]}},
            },
        )
        decision = approval_signals.DecidedCard(
            card.delivery_id,
            card.card_event_id,
            ROOM,
            "expired",
            None,
            None,
            False,
            payload | {"arguments": {"path": "later-preview"}},
            card.principal_id,
            card.sender_principal_id,
        )
        await journal.backend.write(lambda tx: approval_signals.decided(tx, CallKey.detached("run", "call"), decision))
    finally:
        await runtime.stop()
    [row] = await store.read("1", (), 2)
    assert row.timestamp_ms == int(requested_at.timestamp() * 1000)
    assert (row.agent_scope, row.detail.requester_user_id, row.detail.event_id) == ("shared", ALIAS, "$card")
    assert (row.detail.status, row.detail.metadata) == ("denied", {"raw_status": "expired"})
    assert row.detail.redacted_args_preview is not None
    assert "original-preview" in row.detail.redacted_args_preview
    assert "later-preview" not in row.detail.model_dump_json()


@pytest.mark.asyncio
async def test_approval_expired_before_card_ack_has_no_preview_after_redaction(tmp_path: Path) -> None:
    """An expiry before the request card has an event ID must not leave an unmaskable preview."""
    paths = runtime_paths_for(tmp_path)
    runtime = _MultiAgentOrchestrator(runtime_paths=paths, config=_config(), api_enabled=False)
    await runtime._bind_event_journal()
    journal = runtime.event_journal_store()
    store = runtime.embedded_runtime().activity_store
    assert store is not None
    agent = journal.principal("helper@alice")
    router = journal.principal("router@shared")
    shown = Mock()
    journal.approval_signals.follow_shown_cards(shown)
    arguments = {"path": "fixture-approval-preview"}
    continuation = approval_continuation(
        entity_name="helper",
        room_id=ROOM,
        requester_id=ALICE,
        runtime_generation="runtime-a",
        state="waiting",
        calls=(
            ApprovalCall(
                tool_call_id="call",
                tool_name="read_notes",
                invoking_agent="helper",
                expires_at_ns=1,
                human_approval_required=True,
                arguments_digest=approval_arguments_digest(arguments),
            ),
        ),
    )
    stamp = now_ms()
    try:
        await agent.admit(
            InboundEvent("$source", ROOM, "$thread", EventKind.MESSAGE, EventClass.ACTIONABLE, ALICE, stamp, {}),
            ProjectedEvent("$source", ROOM, "$thread", ALICE, stamp, {"body": "Read notes"}, None, None),
        )
        assert await paused_for_approval(agent, continuation) is not None
        assert await router.approvals.reserve_reply_cards(
            continuation_principal_id="helper@alice",
            continuation_id=continuation.approval_id,
            expected_generation=0,
            cards=(
                ApprovalCardReservation(
                    delivery_id="card",
                    tool_call_id="call",
                    event_type="io.mindroom.tool_approval",
                    approver_user_id=ALICE,
                    approvable=True,
                    payload={
                        "approval_id": "card",
                        "continuation_id": continuation.approval_id,
                        "continuation_generation": 0,
                        "tool_call_id": "call",
                        "agent_name": "helper",
                        "requester_id": ALICE,
                        "tool_name": "read_notes",
                        "requested_at": datetime.now(UTC).isoformat(),
                        "status": "pending",
                        "arguments": arguments,
                    },
                ),
            ),
        )
        assert await router.claim_matrix_delivery(delivery_id="card", stage=DeliveryStage.INITIAL)
        decision = await router.approvals.resolve_approval_call(
            CallKey(continuation.approval_id, 0, "call"),
            requested_status="expired",
            reason=None,
        )
        assert decision.recorded
        await router.acknowledge_matrix_delivery(
            delivery_id="card",
            stage=DeliveryStage.INITIAL,
            event_id="$card",
            delivered_projections=(),
        )
        shown.assert_not_called()
        await agent.admit(
            InboundEvent("$redaction", ROOM, None, EventKind.REDACTION, EventClass.ACTIONABLE, ALICE, stamp + 1, {}),
            ProjectedEvent("$redaction", ROOM, None, ALICE, stamp + 1, {}, None, "$card"),
        )
        assert await journal.redacted_event_ids([(ROOM, "$card")]) == {(ROOM, "$card")}
    finally:
        await runtime.stop()
    [row] = await store.read("1", (), 2)
    assert row.detail.status == "denied"
    assert row.detail.metadata == {"raw_status": "expired"}
    assert row.detail.event_id is None
    assert row.detail.redacted_args_preview is None
    assert b"fixture-approval-preview" not in store.path.read_bytes()


@pytest.mark.asyncio
async def test_tool_bridge_records_actual_outcomes_and_deduplicates_matrix_user_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Actual tool middleware records without plugins or debug logs, and a Matrix write carries its sent event."""
    paths, config = runtime_paths_for(tmp_path), _config()
    config.record_generated_agents(
        {"helper": GeneratedAgentInfo(created=False, allowed_tools=(), owners=(ALICE,))},
        added_agents_section=False,
    )
    context = make_test_tool_runtime_context(
        agent_name="helper",
        target=MessageTarget(ROOM, None, None, "$request", "session"),
        requester_id=ALICE,
        client=AsyncMock(),
        config=config,
        runtime_paths=paths,
        conversation_reader=AsyncMock(),
        relations=make_relation_lookup(),
    )
    middleware = [build_tool_hook_middleware(context.hooks, config, paths)]
    recorder = AgentActivityRecorder(paths.storage_root)
    await recorder.start()

    async def read_notes(path: str) -> dict[str, str]:
        return {"path": path, "authorization": "fixture-auth"}

    async def fail() -> str:
        msg = "not returned to the audit"
        raise ValueError(msg)

    async def fake_write(
        _client: object,
        _actor: object,
        _turn: object,
        _write: object,
        written: matrix_user_writes._Written,
    ) -> dict[str, object]:
        written.event_id = "$committed"
        return {"event_id": "$committed"}

    monkeypatch.setattr(matrix_user_writes, "_write", fake_write)

    async def matrix_user_write() -> dict[str, object]:
        return await matrix_user_writes.write_as_person(
            context.client,
            MatrixUserActor("helper", "@mindroom_helper:localhost", ALICE),
            context,
            matrix_user_writes.MatrixUserWrite(action="send", room_id="!destination:localhost", message="omitted"),
        )

    try:
        with tool_runtime_context(context):
            for entry, arguments, expected in (
                (read_notes, {"path": "notes"}, "ok"),
                (fail, {}, "failed"),
                (matrix_user_write, {}, "ok"),
            ):
                result = await run_tool_call(
                    adapt_callable(entry),
                    arguments,
                    ToolCallContext(run_id="run", session_id="session", call_id=entry.__name__, user_id=ALICE),
                    middleware=middleware,
                )
                assert result.status == expected
    finally:
        await recorder.stop()
    records = await recorder.store.read("1", (), 20)
    assert len(records) == 3
    actions = {record.detail.tool_name: record.detail for record in records}
    assert actions["read_notes"].status == "completed"
    assert actions["read_notes"].redacted_args_preview is None
    assert actions["read_notes"].redacted_result_preview is None
    assert actions["fail"].status == "failed"
    assert actions["fail"].redacted_error_preview == "ValueError"
    sent = actions["matrix_user_write"]
    assert sent.category == "external_write"
    assert sent.status == "completed"
    assert (sent.room_id, sent.event_id) == ("!destination:localhost", "$committed")
    assert all(row.agent_scope == "personal" for row in records)
    assert not (paths.storage_root / "tracking" / "agent_activity.sqlite").is_relative_to(paths.storage_root / "agents")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("room_id", "thread_id"),
    [(ROOM, "$same_room_thread"), ("!other:localhost", "$other_room_thread"), (ROOM, None)],
)
async def test_matrix_user_sends_record_destination_thread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    room_id: str,
    thread_id: str | None,
) -> None:
    """Audit references the same destination as the emitted Matrix message, not the invocation thread."""
    paths, config = runtime_paths_for(tmp_path), _config()
    persist_offline_entity_accounts(config, paths)
    client = AsyncMock()
    context = make_test_tool_runtime_context(
        agent_name="helper",
        target=MessageTarget(ROOM, "$invocation_thread", "$invocation_thread", "$request", "session"),
        requester_id=ALICE,
        client=client,
        config=config,
        runtime_paths=paths,
        conversation_reader=AsyncMock(),
        relations=make_relation_lookup(),
    )
    monkeypatch.setattr(matrix_user_writes, "_require_unencrypted", AsyncMock())
    monkeypatch.setattr(matrix_user_writes, "_newest_in_thread", AsyncMock(return_value="$latest"))
    sender = AsyncMock(return_value=DeliveredMatrixEvent("$sent", {}))
    monkeypatch.setattr(matrix_user_writes, "send_message_outcome", sender)
    recorder = AgentActivityRecorder(paths.storage_root)
    await recorder.start()
    try:
        await matrix_user_writes.write_as_person(
            client,
            MatrixUserActor("helper", "@mindroom_helper:localhost", ALICE),
            context,
            matrix_user_writes.MatrixUserWrite(action="send", room_id=room_id, thread_id=thread_id, message="Hello"),
        )
    finally:
        await recorder.stop()
    _, sent_room, content = sender.await_args.args
    assert sent_room == room_id
    assert content.get("m.relates_to", {}).get("event_id") == thread_id
    [row] = await recorder.store.read("1", (), 2)
    assert (row.detail.room_id, row.detail.thread_id, row.detail.event_id) == (room_id, thread_id, "$sent")


@pytest.mark.asyncio
async def test_delegation_owner_projects_start_and_first_committed_terminal_transition(tmp_path: Path) -> None:
    """A replay of the primary record owner cannot change a terminal action."""
    paths, config = runtime_paths_for(tmp_path), _config()
    persist_offline_entity_accounts(config, paths)
    recorder = AgentActivityRecorder(paths.storage_root)
    await recorder.start()
    identity = ToolExecutionIdentity("matrix", "helper", ALICE, ROOM, "$thread", "$thread", "session")
    metadata = DelegationMetadata("helper", "helper", ALICE, "run", "call", ROOM, "$thread", "default", "task", "child")
    owner = DelegationRecordOwner(config, paths)
    try:
        handle = await owner.start(
            metadata,
            caller_execution_identity=identity,
            child_execution_identity=identity,
            delegation_id="a" * 32,
        )
        await owner.finish(handle, status="cancelled", error="Do not index arbitrary subagent output")
        await owner.finish(handle, status="completed")
    finally:
        await recorder.stop()
    [saved] = await recorder.store.read("1", (), 5)
    assert saved.detail.category == "delegation"
    assert saved.detail.status == "failed"
    assert saved.detail.metadata == {"raw_status": "cancelled"}
    assert saved.detail.redacted_error_preview is None


@pytest.mark.asyncio
async def test_record_schedules_on_settlement_and_not_on_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Delivery, terminal refusal, and retries keep their existing semantics and do not index the prompt."""
    paths, config = runtime_paths_for(tmp_path), _config()
    persist_offline_entity_accounts(config, paths)
    recorder = AgentActivityRecorder(paths.storage_root)
    await recorder.start()
    client = AsyncMock(user_id="@mindroom_helper:localhost")
    workflow = ScheduledWorkflow(
        schedule_type="once",
        room_id=ROOM,
        message="@helper Fixture prompt",
        description="Not indexed",
        created_by=ALICE,
    )
    outcomes = (
        ScheduledWorkflowOutcome(status="retry"),
        ScheduledWorkflowOutcome(status="delivered", event_id="$trigger"),
        ScheduledWorkflowOutcome(status="failed", failure_reason="Fixture failure"),
    )
    monkeypatch.setattr(scheduling_executor, "_deliver_scheduled_trigger", AsyncMock(side_effect=outcomes))
    notice = AsyncMock()
    monkeypatch.setattr(scheduling_executor, "_notify_scheduled_workflow_failure", notice)
    try:
        for task_id, outcome in zip(("first", "first", "second"), outcomes, strict=True):
            result = await scheduling_executor.execute_scheduled_workflow(
                client,
                workflow,
                config,
                paths,
                make_conversation_reader_mock(),
                HookRegistryState(HookRegistry.empty()),
                task_id,
            )
            assert result == outcome
    finally:
        await recorder.stop()
    notice.assert_awaited_once()
    rows = [record.detail for record in await recorder.store.read("1", (), 5)]
    assert {row.status for row in rows} == {"completed", "failed"}
    assert all(row.category == "schedule" and row.agent_name == "helper" for row in rows)
    assert next(row.event_id for row in rows if row.status == "completed") == "$trigger"
    assert all("Fixture" not in row.model_dump_json() for row in rows)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("run_ok", "ending", "follow_up", "expected"),
    [
        (False, Completed(), False, "failed"),
        (True, Completed(), True, "failed"),
        (True, Completed(), False, "completed"),
        (True, Failed(FailureCause.DELIVERY_FAILED), False, "failed"),
        (True, Owed(), False, "completed"),
    ],
)
async def test_automation_records_agent_outcome_and_follow_up_post_failure(
    tmp_path: Path,
    *,
    run_ok: bool,
    ending: Completed | Failed | Owed,
    follow_up: bool,
    expected: str,
) -> None:
    """Carry the finished response to the runner; a requested follow-up that cannot post also fails the step."""
    paths, config = runtime_paths_for(tmp_path), _config()
    sender = AsyncMock(side_effect=["$prompt", None])
    bot = Mock(client=None, hook_context=Mock(send_message=sender))
    runner = AutomationRunner(paths, lambda: config, lambda _name: bot, lambda _name: None, AgentReplyMembershipIndex())
    budgets = Mock()
    locked = LockedTurns(Mock(runtime=Mock(orchestrator=Mock(automations=runner, budgets=budgets))))
    chain = _Chain("helper:check", ("helper", None), None, PluginAutomation(name="check", cron="0 0 * * *"), ROOM)
    ask = Ask(
        "Review notes",
        new_thread=False,
        then=Mock(return_value=Ask("Check another note", new_thread=False)) if follow_up else None,
    )
    recorder = AgentActivityRecorder(paths.storage_root)
    await recorder.start()
    try:
        assert await runner._post(config, bot, chain, "$thread", ask, timedelta(0))
        await apply_post_response_effects(
            FinalDeliveryOutcome(ending),
            ResponseOutcome(run_succeeded=run_ok),
            PostResponseEffectsDeps(
                logger=Mock(),
                notify_response_finished=locked.response_finished_notifier(("$prompt",), ALICE, None),
            ),
        )
        assert await wait_for_background_tasks(SETTLE_TIMEOUT_SECONDS)
    finally:
        await recorder.stop()
    assert sender.await_count == (2 if follow_up else 1)
    budgets.response_finished.assert_called_once()
    [row] = await recorder.store.read("1", (), 2)
    assert (row.detail.source_kind, row.detail.event_id, row.detail.status) == ("automation", "$prompt", expected)


@pytest.mark.asyncio
async def test_external_trigger_audit_distinguishes_deliveries_that_reuse_upstream_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same upstream ID can be accepted again without replacing either delivery or collapsing failed sends."""
    paths, config = runtime_paths_for(tmp_path), _config()
    persist_offline_entity_accounts(config, paths)
    snapshot = TriggerDeliverySnapshot(
        trigger_id="test-delivery",
        uid="test-uid",
        version=1,
        auth_epoch=1,
        config_generation=1,
        enabled=True,
        description="Fixture",
        owner_user_id=ALICE,
        created_by_agent_name="helper",
        created_in_room_id=ROOM,
        target=ExternalTriggerTarget(room_id=ROOM, agent="helper"),
        resolved_room_id=ROOM,
        auth="ed25519",
        key_id=None,
        public_key=None,
        public_key_fingerprint=None,
        capability_token_hash=None,
        delivery_mode="reusable",
        allowed_kinds=("test.delivery",),
        replay_window_seconds=30,
        max_body_bytes=4096,
        replay_scope="test-uid:1",
    )
    payload = ExternalTriggerPayload(kind="test.delivery", message="Fixture delivery", event_id="upstream")
    outcome = [DeliveredMatrixEvent("$first", {}), None, None, DeliveredMatrixEvent("$second", {})]
    monkeypatch.setattr(external_executor, "send_matrix_message", AsyncMock(side_effect=outcome))
    recorder = AgentActivityRecorder(paths.storage_root)
    await recorder.start()
    try:
        delivered = [
            await external_executor.execute_external_trigger(
                client=AsyncMock(),
                snapshot=snapshot,
                payload=payload,
                config=config,
                runtime_paths=paths,
                conversation_reader=AsyncMock(),
            )
            for _ in outcome
        ]
    finally:
        await recorder.stop()
    assert delivered == ["$first", None, None, "$second"]
    rows = [row.detail for row in await recorder.store.read("1", (), 5)]
    assert len(rows) == 4
    assert len({row.action_id for row in rows}) == 4
    assert {row.event_id for row in rows if row.status == "completed"} == {"$first", "$second"}
    assert [row.event_id for row in rows if row.status == "failed"] == [None, None]


@pytest.mark.asyncio
async def test_reactive_trigger_records_only_after_delivery_retries_are_exhausted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The audit follows the firing ledger, not a single Matrix send attempt."""
    paths, config = runtime_paths_for(tmp_path), _config()
    persist_offline_entity_accounts(config, paths)
    store = ReactiveTriggerStore(paths)
    now = time.time()
    rule = store.create_trigger(
        ReactiveTriggerRecord(
            trigger_id="test_retry",
            owner_user_id=ALICE,
            source=RoomMessageSourceSpec(room_id=ROOM),
            target=TriggerTargetSpec(agent="helper", room_id=ROOM, thread_id="origin", prompt="A room message"),
            created_at=now,
            updated_at=now,
        ),
    )
    event = TriggerEvent(
        source_type="room_message",
        source_id=ROOM,
        event_id="$source",
        thread_id="$thread",
        room_id=ROOM,
        kind="message",
        timestamp=now,
    )
    assert store.enqueue_firing(rule.trigger_id, event.event_id, event)
    [pending] = store.list_due_firings()
    assert store.claim_firing(pending.id) == "claimed"
    bot = Mock(client=AsyncMock())
    service = ReactiveTriggerService(
        runtime_paths=paths,
        config_provider=lambda: config,
        bots=lambda: {"helper": bot},
        memberships=AgentReplyMembershipIndex(),
        store=store,
    )
    monkeypatch.setattr(dispatch, "_check_dispatch_preconditions", AsyncMock(return_value=None))
    monkeypatch.setattr(dispatch, "_latest_thread_event_id", AsyncMock(return_value="$thread"))
    send = AsyncMock(return_value=None)
    monkeypatch.setattr(dispatch, "send_matrix_message", send)
    recorder = AgentActivityRecorder(paths.storage_root)
    enqueue = Mock(wraps=recorder.enqueue)
    monkeypatch.setattr(recorder, "enqueue", enqueue)
    await recorder.start()
    try:
        for attempt in range(1, 6):
            firing = store._get_firing(pending.id)
            assert firing is not None
            assert firing.status == "claimed"
            await service._process_firing(firing)
            settled = store._get_firing(pending.id)
            assert settled is not None
            assert settled.error_message == "matrix_send_failed"
            assert settled.attempt_count == attempt
            if attempt < 5:
                assert settled.status == "claimed"
                enqueue.assert_not_called()
        assert settled.status == "failed"
        enqueue.assert_called_once()
    finally:
        await recorder.stop()
    [row] = await recorder.store.read("1", (), 5)
    transactions = {call.kwargs["transaction_id"] for call in send.await_args_list}
    assert send.await_count == 5
    [transaction] = transactions
    assert row.detail.action_id == action_id("reactive_trigger", transaction)
    assert (row.detail.status, row.detail.room_id, row.detail.thread_id) == ("failed", ROOM, "$thread")
