"""Exercise forward recording at the primary's existing committed boundaries."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import pytest

from mindroom.agent_activity.classify import action_id
from mindroom.agent_activity.recorder import AgentActivityRecorder
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.config.generated_agents import GeneratedAgentInfo
from mindroom.config.main import Config
from mindroom.custom_tools import matrix_user_writes
from mindroom.custom_tools.matrix_user_authority import MatrixUserActor
from mindroom.delegation.records import DelegationMetadata, DelegationRecordOwner
from mindroom.entity_resolution import persist_offline_entity_accounts
from mindroom.event_journal import approval_signals
from mindroom.event_journal.approval_calls import CallKey
from mindroom.hooks.registry import HookRegistry, HookRegistryState
from mindroom.message_target import MessageTarget
from mindroom.orchestrator import _MultiAgentOrchestrator
from mindroom.reactive_triggers import dispatch
from mindroom.reactive_triggers.models import (
    ReactiveTriggerRecord,
    RoomMessageSourceSpec,
    TriggerEvent,
    TriggerTargetSpec,
)
from mindroom.reactive_triggers.service import ReactiveTriggerService
from mindroom.reactive_triggers.store import ReactiveTriggerStore
from mindroom.scheduling import executor as scheduling_executor
from mindroom.scheduling.executor import ScheduledWorkflowOutcome
from mindroom.scheduling.tasks import ScheduledWorkflow
from mindroom.tool_system.invocation import ToolCallContext, run_tool_call
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.tool_hooks import build_tool_hook_middleware
from mindroom.tool_system.toolkits import adapt_callable
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from tests.agent_activity.helpers import ALICE, ROOM
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.runtime_fixture_helpers import make_conversation_reader_mock, make_relation_lookup
from tests.runtime_fixture_helpers import test_runtime_paths as runtime_paths_for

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
