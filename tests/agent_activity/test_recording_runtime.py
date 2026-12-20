"""Audit delegation, schedules, automations, and triggers at their durable boundaries."""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import pytest

from mindroom.agent_activity import store as activity_store
from mindroom.agent_activity.classify import action_id
from mindroom.agent_activity.recorder import expire_automation_activity
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.automations.registry import AutomationDefinition
from mindroom.automations.runner import AutomationRunner, _Chain
from mindroom.automations.steps import Ask, Done
from mindroom.background_tasks import wait_for_background_tasks
from mindroom.config.agent import AgentConfig
from mindroom.config.automations import PluginAutomation
from mindroom.config.generated_agents import GeneratedAgentInfo
from mindroom.config.main import Config
from mindroom.delegation import records
from mindroom.delegation.records import DelegationMetadata, DelegationRecordOwner
from mindroom.entity_resolution import persist_offline_entity_accounts
from mindroom.external_triggers import executor as external_executor
from mindroom.external_triggers.models import ExternalTriggerPayload
from mindroom.external_triggers.store import ExternalTriggerTarget, TriggerDeliverySnapshot
from mindroom.final_delivery import Completed, Failed, FailureCause, FinalDeliveryOutcome, Owed
from mindroom.hooks.registry import HookRegistry, HookRegistryState
from mindroom.matrix.client_delivery import DeliveredMatrixEvent
from mindroom.orchestrator import _MultiAgentOrchestrator
from mindroom.post_response_effects import PostResponseEffectsDeps, ResponseOutcome, apply_post_response_effects
from mindroom.reactive_triggers import dispatch
from mindroom.reactive_triggers import service as reactive_service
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
from mindroom.thread_tags import ThreadTagsPermissionError
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from tests.agent_activity.helpers import ALIAS, ALICE, ROOM, activity_config, recording
from tests.runtime_fixture_helpers import make_conversation_reader_mock
from tests.runtime_fixture_helpers import test_runtime_paths as runtime_paths_for
from tests.support.common import SETTLE_TIMEOUT_SECONDS

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.orchestration.entity_fleet import _FleetShutdown


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupted", [False, True], ids=["normal", "interrupted-export"])
async def test_delegation_owner_projects_first_committed_terminal_transition(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    interrupted: bool,
) -> None:
    """A replay projects the first disk outcome even if it never reached the index."""
    paths, config = runtime_paths_for(tmp_path), activity_config()
    persist_offline_entity_accounts(config, paths)
    identity = ToolExecutionIdentity("matrix", "helper", ALICE, ROOM, "$thread", "$thread", "session")
    metadata = DelegationMetadata("helper", "helper", ALICE, "run", "call", ROOM, "$thread", "default", "task", "child")
    owner = DelegationRecordOwner(config, paths)
    async with recording(paths.storage_root) as recorder:
        handle = await owner.start(
            metadata,
            caller_execution_identity=identity,
            child_execution_identity=identity,
            delegation_id="a" * 32,
        )
        if interrupted:
            with monkeypatch.context() as fault:
                fault.setattr(records, "_write_exports", Mock(side_effect=OSError("interrupted export")))
                with pytest.raises(OSError, match="interrupted export"):
                    await owner.finish(handle, status="cancelled")
        else:
            await owner.finish(handle, status="cancelled", error="Do not index arbitrary subagent output")
    [pending] = await recorder.store.read("1", (), 2)
    assert pending.detail.status == ("running" if interrupted else "failed")
    restarted = DelegationRecordOwner(config, paths)
    async with recording(paths.storage_root) as recorder:
        await restarted.finish(await restarted.reopen(handle.locator), status="completed")
    [saved] = await recorder.store.read("1", (), 5)
    assert saved.detail.category == "delegation"
    assert saved.detail.status == "failed"
    assert saved.detail.metadata == {"raw_status": "cancelled"}
    assert saved.detail.redacted_error_preview is None


@pytest.mark.asyncio
@pytest.mark.parametrize("related_agent_removed", [False, True], ids=["retained-agent", "removed-agent"])
async def test_delegation_settles_without_reattributing_existing_activity(
    tmp_path: Path,
    related_agent_removed: bool,
) -> None:
    """Reload may change the scope and the canonical requester, but not the running row's attribution."""
    paths = runtime_paths_for(tmp_path)
    config = Config.model_validate(
        {
            "agents": {"helper": {"display_name": "Helper"}, "planner": {"display_name": "Planner"}},
            "authorization": {"aliases": {ALICE: [ALIAS]}},
            "memory": {"backend": "none"},
        },
    )
    config.record_generated_agents(
        {"helper": GeneratedAgentInfo(created=False, allowed_tools=(), owners=(ALICE,))},
        added_agents_section=False,
    )
    persist_offline_entity_accounts(config, paths)
    owner = DelegationRecordOwner(config, paths)
    identity = ToolExecutionIdentity("matrix", "helper", ALIAS, ROOM, "$t", "$t", "s", transport_agent_name="planner")
    metadata = DelegationMetadata("helper", "helper", ALIAS, "run", "call", ROOM, "$t", "default", "task", "child")

    async def start(delegation_id: str) -> records.DelegationRecordHandle:
        return await owner.start(
            metadata,
            caller_execution_identity=identity,
            child_execution_identity=identity,
            delegation_id=delegation_id,
        )

    unrecorded = await start("unrecorded")
    async with recording(paths.storage_root) as recorder:
        recorded = await start("recorded")
        reloaded = activity_config()
        if not related_agent_removed:
            reloaded.agents["planner"] = AgentConfig(display_name="Planner")
        recovered = DelegationRecordOwner(reloaded, paths)
        for handle in (recorded, unrecorded):
            await recovered.finish(await recovered.reopen(handle.locator), status="completed")
    rows = {row.detail.action_id: row for row in await recorder.store.read("source_kind = 'delegation'", (), 3)}
    original = rows.pop(action_id("delegation", "recorded"))
    assert original.detail.status == "completed"
    assert (original.detail.requester_user_id, original.agent_scope, original.personal_agents) == (
        ALICE,
        "personal",
        ("helper",),
    )
    assert (original.detail.room_id, original.detail.thread_id) == (ROOM, "$t")
    if not related_agent_removed:
        inserted = rows.pop(action_id("delegation", "unrecorded"))
        assert (inserted.detail.status, inserted.detail.requester_user_id, inserted.agent_scope) == (
            "completed",
            ALIAS,
            "shared",
        )
    assert rows == {}


@pytest.mark.asyncio
async def test_record_schedules_on_settlement_and_not_on_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Delivery, terminal refusal, and retries keep their existing semantics and do not index the prompt."""
    paths, config = runtime_paths_for(tmp_path), activity_config()
    persist_offline_entity_accounts(config, paths)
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
    async with recording(paths.storage_root) as recorder:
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
    notice.assert_awaited_once()
    rows = [record.detail for record in await recorder.store.read("1", (), 5)]
    assert {row.status for row in rows} == {"completed", "failed"}
    assert all(row.category == "schedule" and row.agent_name == "helper" for row in rows)
    assert next(row.event_id for row in rows if row.status == "completed") == "$trigger"
    assert all("Fixture" not in row.model_dump_json() for row in rows)


@pytest.mark.asyncio
async def test_automation_noop_tick_does_not_record_activity(tmp_path: Path) -> None:
    """An idle check isn't an automation run and must not fill the activity feed."""
    paths, config = runtime_paths_for(tmp_path), activity_config()
    check = Mock(return_value=None)
    bot = Mock(hook_context=Mock(send_message=AsyncMock()))
    definition = AutomationDefinition("check", check, requires_file_memory=False)
    memberships = AgentReplyMembershipIndex()
    runner = AutomationRunner(paths, lambda: config, lambda _name: bot, lambda _name: definition, memberships)
    automation = PluginAutomation(name="check", cron="0 0 * * *", room=ROOM)
    async with recording(paths.storage_root) as recorder:
        await runner._fire(config, ("helper", None), automation, "helper:check", timedelta(0))
    check.assert_called_once()
    assert await recorder.store.read("1", (), 2) == []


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
    async with recording(paths.storage_root) as recorder:
        assert await runner._post(config, bot, chain, "$thread", ask, timedelta(0))
        locked.response_cost_recorder(ALICE, None)(FinalDeliveryOutcome(ending).response_cost_usd)
        await apply_post_response_effects(
            FinalDeliveryOutcome(ending),
            ResponseOutcome(run_succeeded=run_ok),
            PostResponseEffectsDeps(
                logger=Mock(),
                notify_response_finished=locked.response_finished_notifier(("$prompt",)),
            ),
        )
        assert await wait_for_background_tasks(SETTLE_TIMEOUT_SECONDS)
    assert sender.await_count == (2 if follow_up else 1)
    budgets.response_finished.assert_called_once()
    [row] = await recorder.store.read("1", (), 2)
    assert (row.detail.source_kind, row.detail.event_id, row.detail.status) == ("automation", "$prompt", expected)


@pytest.mark.asyncio
@pytest.mark.parametrize(("notice_event_id", "expected"), [(None, "failed"), ("$notice", "completed")])
async def test_automation_audit_records_final_notice_delivery(
    tmp_path: Path,
    notice_event_id: str | None,
    expected: str,
) -> None:
    """A successful response still fails the audit run if its final notice cannot post."""
    paths, config = runtime_paths_for(tmp_path), activity_config()
    sender = AsyncMock(side_effect=["$prompt", notice_event_id])
    bot = Mock(client=None, hook_context=Mock(send_message=sender))
    runner = AutomationRunner(paths, lambda: config, lambda _name: bot, lambda _name: None, AgentReplyMembershipIndex())
    chain = _Chain("helper:check", ("helper", None), None, PluginAutomation(name="check", cron="0 0 * * *"), ROOM)
    ask = Ask("Review notes", new_thread=False, then=lambda *_args: Done("Finished"))
    async with recording(paths.storage_root) as recorder:
        assert await runner._post(config, bot, chain, "$thread", ask, timedelta(0))
        runner.response_finished(["$prompt"], succeeded=True)
        assert await wait_for_background_tasks(SETTLE_TIMEOUT_SECONDS)
    assert sender.await_count == 2
    [row] = await recorder.store.read("1", (), 2)
    assert (row.detail.event_id, row.detail.status) == ("$prompt", expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("delivered", [False, True], ids=["during-send", "after-send"])
async def test_automation_shutdown_joins_initial_firing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    delivered: bool,
) -> None:
    """Join initial firings before the fleet stops, without losing confirmed prompts or auditing unsent ones."""
    paths, config = runtime_paths_for(tmp_path), activity_config()
    config.agents["helper"].automations = [PluginAutomation(name="check", cron="0 0 * * *", room=ROOM)]
    orchestrator = _MultiAgentOrchestrator(runtime_paths=paths, config=config, api_enabled=False)
    runner = orchestrator.automations
    blocked, release, joined = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def block(*_args: object, **_kwargs: object) -> None:
        blocked.set()
        try:
            await release.wait()
        finally:
            await asyncio.sleep(0)
            joined.set()

    sender = AsyncMock(return_value="$prompt", side_effect=None if delivered else block)
    bot = Mock(client=None, hook_context=Mock(send_message=sender))
    definition = AutomationDefinition("check", Mock(return_value=Ask("Review notes", new_thread=True)), False)
    monkeypatch.setattr(runner, "bot_provider", lambda _name: bot)
    monkeypatch.setattr(runner, "definition_provider", lambda _name: definition)
    if delivered:
        monkeypatch.setattr(runner, "_tag_thread", block)

    stop_fleet = orchestrator.fleet.stop_all
    joined_before_fleet = False

    async def observe_fleet_stop() -> _FleetShutdown:
        nonlocal joined_before_fleet
        joined_before_fleet = joined.is_set()
        return await stop_fleet()

    monkeypatch.setattr(orchestrator.fleet, "stop_all", observe_fleet_stop)
    try:
        await orchestrator._bind_event_journal()
        store = orchestrator.embedded_runtime().activity_store
        assert store is not None
        now = datetime.now(UTC)
        await runner._tick(now - timedelta(days=1))
        await runner._tick(now)
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            await blocked.wait()
    finally:
        try:
            await orchestrator.stop()
        finally:
            release.set()
            assert await wait_for_background_tasks(SETTLE_TIMEOUT_SECONDS)
    assert joined_before_fleet
    rows = await store.read("1", (), 2)
    assert [(row.detail.event_id, row.detail.status) for row in rows] == ([("$prompt", "running")] if delivered else [])
    if not delivered:
        assert not runner._active
        assert not runner._pending


@pytest.mark.asyncio
@pytest.mark.parametrize("follow_up", [True, False], ids=["blocked-follow-up", "no-follow-up"])
async def test_automation_settles_reply_finished_during_shutdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    follow_up: bool,
) -> None:
    """Settle a run reported by the fleet during shutdown, before the recorder unbinds."""
    paths, config = runtime_paths_for(tmp_path), activity_config()
    orchestrator = _MultiAgentOrchestrator(runtime_paths=paths, config=config, api_enabled=False)
    runner = orchestrator.automations
    sender = AsyncMock(return_value="$prompt")
    bot = Mock(client=None, hook_context=Mock(send_message=sender))
    monkeypatch.setattr(runner, "bot_provider", lambda _name: bot)
    chain = _Chain("helper:check", ("helper", None), None, PluginAutomation(name="check", cron="0 0 * * *"), ROOM)
    ask = Ask("Review notes", new_thread=False, then=Mock(return_value=Done("Finished")) if follow_up else None)
    sending, release_send = asyncio.Event(), asyncio.Event()
    stop_fleet = orchestrator.fleet.stop_all

    async def blocked_send(*_args: object) -> None:
        sending.set()
        await release_send.wait()

    async def stop_with_response() -> _FleetShutdown:
        stopped = await stop_fleet()
        runner.response_finished(["$prompt"], succeeded=True)
        if follow_up:
            async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
                await sending.wait()
        return stopped

    monkeypatch.setattr(orchestrator.fleet, "stop_all", stop_with_response)
    try:
        await orchestrator._bind_event_journal()
        store = orchestrator.embedded_runtime().activity_store
        assert store is not None
        assert await runner._post(config, bot, chain, "$thread", ask, timedelta(0))
        sender.side_effect = blocked_send
    finally:
        try:
            await orchestrator.stop()
        finally:
            release_send.set()
            assert await wait_for_background_tasks(SETTLE_TIMEOUT_SECONDS)
    [row] = await store.read("1", (), 2)
    assert (row.detail.event_id, row.detail.status) == ("$prompt", "failed" if follow_up else "completed")


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["completed", "failed", "startup-expired", "tick-expired"])
async def test_automation_restart_settles_the_posted_prompt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    """Persist prompts without their in-memory chains, then recover replies or expire unanswered prompts."""
    paths, config = runtime_paths_for(tmp_path), activity_config()
    bot = Mock(client=None, hook_context=Mock(send_message=AsyncMock(side_effect=["$prompt", "$complete"])))
    runner = AutomationRunner(paths, lambda: config, lambda _name: bot, lambda _name: None, AgentReplyMembershipIndex())
    automation = PluginAutomation(name="check", cron="0 0 * * *")
    chain = _Chain("helper:check", ("helper", None), ALICE, automation, ROOM)
    ask = Ask("Review notes", new_thread=False)

    async with recording(paths.storage_root) as recorder:
        for _ in range(2):
            assert await runner._post(config, bot, chain, "$thread", ask, timedelta(0))
        runner.response_finished(["$complete"], succeeded=True)
        assert await wait_for_background_tasks(SETTLE_TIMEOUT_SECONDS)
        await runner.stop()
    before = {row.detail.event_id: row for row in await recorder.store.read("1", (), 3)}
    running = before["$prompt"]
    assert running.detail.action_id == action_id("automation", "$prompt")
    assert running.detail.status == "running"
    assert before["$complete"].detail.status == "completed"

    # The original agent is gone and there are no cron deadlines or pending prompts.
    recovered = AutomationRunner(paths, Config, lambda _name: None, lambda _name: None, AgentReplyMembershipIndex())
    assert not recovered._pending
    expired = outcome.endswith("-expired")
    later = running.detail.timestamp + timedelta(hours=1, seconds=1)
    later_ms = int(later.timestamp() * 1000)
    if outcome == "startup-expired":
        monkeypatch.setattr(activity_store, "now_ms", lambda: later_ms)
    async with recording(paths.storage_root) as recorder:
        [at_startup] = await recorder.store.read("event_id = ?", ("$prompt",), 2)
        assert at_startup.detail.status == ("failed" if outcome == "startup-expired" else "running")
        if outcome == "tick-expired":
            await recovered._tick(later)
        enqueue = Mock(wraps=recorder.enqueue)
        monkeypatch.setattr(recorder, "enqueue", enqueue)
        recovered.response_finished(["$unrelated", "$complete"], succeeded=True)
        enqueue.assert_not_called()
        succeeded = expired or outcome == "completed"
        recovered.response_finished(["$prompt"], succeeded=succeeded)
        recovered.response_finished(["$prompt"], succeeded=not succeeded)
        assert enqueue.call_count == (0 if outcome == "startup-expired" else 1)
    after = {row.detail.event_id: row for row in await recorder.store.read("1", (), 3)}
    assert set(after) == set(before)
    settled = after["$prompt"]
    assert settled.detail == running.detail.model_copy(
        update={
            "status": "failed" if expired else outcome,
            "metadata": {"raw_status": "expired"} if expired else {},
        },
    )
    if expired:
        assert settled.updated_at_ms == later_ms
    assert (settled.agent_scope, settled.personal_agents) == (running.agent_scope, running.personal_agents)
    assert after["$complete"] == before["$complete"]


@pytest.mark.asyncio
@pytest.mark.parametrize("passive_first", [False, True])
async def test_delivered_automation_does_not_rewrite_a_live_timeout(tmp_path: Path, *, passive_first: bool) -> None:
    """A real tick measures a live timeout despite expiry; subsequent delivery cannot change it."""
    paths, config = runtime_paths_for(tmp_path), activity_config()
    bot = Mock(client=None, hook_context=Mock(send_message=AsyncMock(return_value="$prompt")))
    runner = AutomationRunner(paths, lambda: config, lambda _name: bot, lambda _name: None, AgentReplyMembershipIndex())
    chain = _Chain("helper:check", ("helper", None), None, PluginAutomation(name="check", cron="0 0 * * *"), ROOM)
    then = Mock(return_value=Done("Timed out"))
    async with recording(paths.storage_root) as recorder:
        ask = Ask("Review notes", new_thread=False, then=then)
        assert await runner._post(config, bot, chain, "$thread", ask, timedelta(0))
        pending = runner._pending["$prompt"]
        later = pending.deadline + timedelta(seconds=1)
        stamp = int(later.timestamp() * 1000)
        if passive_first:
            # Model a retention pass a moment before the scheduler observes the timeout.
            expire_automation_activity(paths, updated_at_ms=stamp, cutoff_ms=pending.started_ms)
        await runner._tick(later)
        assert await wait_for_background_tasks(SETTLE_TIMEOUT_SECONDS)
    then.assert_called_once_with(config, "$thread", True)
    [timed_out] = await recorder.store.read("1", (), 2)
    assert timed_out.detail.status == "failed"
    assert timed_out.detail.metadata == {"raw_status": "expired"}
    assert timed_out.detail.duration_ms == stamp - pending.started_ms

    async with recording(paths.storage_root):
        observed = AsyncMock(return_value={"$prompt": True})
        await runner.reconcile_delivered_responses("helper", observed)
        observed.assert_not_awaited()
    assert await recorder.store.read("1", (), 2) == [timed_out]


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
    send = AsyncMock(side_effect=[DeliveredMatrixEvent("$first", {}), None, None, DeliveredMatrixEvent("$second", {})])
    monkeypatch.setattr(external_executor, "send_matrix_message", send)
    reader = AsyncMock()
    reader.latest_thread_event_id.return_value = "$thread"

    async def execute(delivery: TriggerDeliverySnapshot = snapshot) -> str | None:
        return await external_executor.execute_external_trigger(
            client=AsyncMock(),
            snapshot=delivery,
            payload=payload,
            config=config,
            runtime_paths=paths,
            conversation_reader=reader,
        )

    async with recording(paths.storage_root) as recorder:
        assert [await execute() for _ in range(4)] == ["$first", None, None, "$second"]
        send.side_effect = OSError("Fixture send exception")
        with pytest.raises(OSError, match="Fixture send exception"):
            await execute()

        threaded = snapshot.model_copy(
            update={"target": ExternalTriggerTarget(room_id=ROOM, agent="helper", thread_id="$thread")},
        )
        reader.latest_thread_event_id.side_effect = OSError("Fixture lookup exception")
        with pytest.raises(OSError, match="Fixture lookup exception"):
            await execute(threaded)

        reader.latest_thread_event_id.side_effect = None
        monkeypatch.setattr(
            external_executor,
            "reopen_thread_if_resolved",
            AsyncMock(side_effect=ThreadTagsPermissionError("Fixture permission exception")),
        )
        draft = threaded.model_copy(
            update={"target": threaded.target.model_copy(update={"reopen_on_fire": True, "draft_only": True})},
        )
        with pytest.raises(external_executor.ExternalTriggerReopenPermissionError):
            await execute(draft)
    rows = [row.detail for row in await recorder.store.read("1", (), 10)]
    assert len(rows) == len({row.action_id for row in rows}) == 7
    assert {row.event_id for row in rows if row.status == "completed"} == {"$first", "$second"}
    assert [row.event_id for row in rows if row.status == "failed"] == [None] * 5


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
    async with recording(paths.storage_root) as recorder:
        enqueue = Mock(wraps=recorder.enqueue)
        monkeypatch.setattr(recorder, "enqueue", enqueue)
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
    [row] = await recorder.store.read("1", (), 5)
    transactions = {call.kwargs["transaction_id"] for call in send.await_args_list}
    assert send.await_count == 5
    [transaction] = transactions
    assert row.detail.action_id == action_id("reactive_trigger", transaction)
    assert (row.detail.status, row.detail.room_id, row.detail.thread_id) == ("failed", ROOM, "$thread")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    ["disabled-pending", "disabled-claimed", "target-skip", "target-retry", "target-error"],
)
async def test_reactive_trigger_early_exit_only_audits_terminal_outcomes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """A known rule gets an audit row for a committed skip or exhausted pending retry, not for backoff."""
    paths, config = runtime_paths_for(tmp_path), activity_config()
    store = ReactiveTriggerStore(paths)
    now = time.time()
    rule = store.create_trigger(
        ReactiveTriggerRecord(
            trigger_id="early_exit",
            owner_user_id=ALICE,
            source=RoomMessageSourceSpec(room_id=ROOM),
            target=TriggerTargetSpec(agent="helper", room_id=ROOM, prompt="A room message"),
            created_at=now,
            updated_at=now,
        ),
    )
    event = TriggerEvent(
        source_type="room_message",
        source_id=ROOM,
        event_id="$source",
        room_id=ROOM,
        kind="message",
        timestamp=now,
    )
    assert store.enqueue_firing(rule.trigger_id, event.event_id, event)
    [firing] = store.list_due_firings()
    if case == "disabled-claimed":
        assert store.claim_firing(firing.id) == "claimed"
        [firing] = store.list_due_firings()
    if case.startswith("disabled"):
        assert store.set_enabled(rule.trigger_id, False) is not None
    elif case == "target-skip":
        rejection = dispatch.DispatchResult("skipped", reason=case)
        monkeypatch.setattr(reactive_service, "check_reactive_target_access", AsyncMock(return_value=rejection))
    elif case == "target-error":
        monkeypatch.setattr(
            reactive_service,
            "check_reactive_target_access",
            AsyncMock(side_effect=RuntimeError("Fixture target lookup failed")),
        )
    service = ReactiveTriggerService(
        runtime_paths=paths,
        config_provider=lambda: config,
        bots=dict,
        memberships=AgentReplyMembershipIndex(),
        store=store,
    )
    retry_reason = {"target-retry": "target_bot_unavailable", "target-error": "unexpected_error:RuntimeError"}.get(case)
    attempts = 5 if retry_reason is not None else 1
    async with recording(paths.storage_root) as recorder:
        enqueue = Mock(wraps=recorder.enqueue)
        monkeypatch.setattr(recorder, "enqueue", enqueue)
        for attempt in range(1, attempts + 1):
            await service._process_firing(firing)
            saved = store._get_firing(firing.id)
            assert saved is not None
            if retry_reason is not None:
                assert (saved.attempt_count, saved.error_message) == (attempt, retry_reason)
            if attempt < attempts:
                assert saved.status == "pending"
                enqueue.assert_not_called()
            firing = saved
        enqueue.assert_called_once()
    terminal = "failed" if retry_reason is not None else "skipped"
    assert firing.status == terminal
    [row] = await recorder.store.read("1", (), 2)
    assert row.detail.action_id == action_id("reactive_trigger", dispatch.reactive_trigger_transaction_id(firing))
    assert row.detail.status == "failed"
    if terminal == "skipped":
        assert row.detail.metadata == {"raw_status": "skipped"}
