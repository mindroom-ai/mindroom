"""Audit delegation, schedules, automations, and triggers at their durable boundaries."""

from __future__ import annotations

import time
from datetime import timedelta
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import pytest

from mindroom.agent_activity.classify import action_id
from mindroom.agent_activity.recorder import AgentActivityRecorder
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.automations.runner import AutomationRunner, _Chain
from mindroom.automations.steps import Ask
from mindroom.background_tasks import wait_for_background_tasks
from mindroom.config.automations import PluginAutomation
from mindroom.delegation.records import DelegationMetadata, DelegationRecordOwner
from mindroom.entity_resolution import persist_offline_entity_accounts
from mindroom.external_triggers import executor as external_executor
from mindroom.external_triggers.models import ExternalTriggerPayload
from mindroom.external_triggers.store import ExternalTriggerTarget, TriggerDeliverySnapshot
from mindroom.final_delivery import Completed, Failed, FailureCause, FinalDeliveryOutcome, Owed
from mindroom.hooks.registry import HookRegistry, HookRegistryState
from mindroom.matrix.client_delivery import DeliveredMatrixEvent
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
from mindroom.reply_turn.locked_turn import LockedTurns
from mindroom.scheduling import executor as scheduling_executor
from mindroom.scheduling.executor import ScheduledWorkflowOutcome
from mindroom.scheduling.tasks import ScheduledWorkflow
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from tests.agent_activity.helpers import ALICE, ROOM, activity_config
from tests.runtime_fixture_helpers import make_conversation_reader_mock
from tests.runtime_fixture_helpers import test_runtime_paths as runtime_paths_for
from tests.support.common import SETTLE_TIMEOUT_SECONDS

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.asyncio
async def test_delegation_owner_projects_start_and_first_committed_terminal_transition(tmp_path: Path) -> None:
    """A replay of the primary record owner cannot change a terminal action."""
    paths, config = runtime_paths_for(tmp_path), activity_config()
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
    paths, config = runtime_paths_for(tmp_path), activity_config()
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
    paths, config = runtime_paths_for(tmp_path), activity_config()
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
    paths, config = runtime_paths_for(tmp_path), activity_config()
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
    paths, config = runtime_paths_for(tmp_path), activity_config()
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
