"""End-to-end durable Matrix approvals for background-script calls."""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Literal
from unittest.mock import AsyncMock

import pytest

from mindroom.approval.placement import scratch_approval_digest
from mindroom.approval.tool_approval import BackgroundScriptToolOrigin
from mindroom.config.agent import AgentConfig
from mindroom.event_journal.approval_calls import JOB_ENDED_REASON, BackgroundApprovalDecision, CallKey, tool_job_run_id
from mindroom.event_journal.approval_cards import ApprovalCardReservation, ApprovalCardView, ApprovalDecisionMetadata
from mindroom.event_journal.approval_store import ApprovalStore
from mindroom.event_journal.models import DepartureSource, MatrixDelivery
from mindroom.event_journal.store import EventJournalStore
from mindroom.reply_lifecycle import WriteStage as DeliveryStage
from mindroom.script_runs.broker import ScriptToolBroker, ScriptToolCallRequest
from mindroom.script_runs.models import ScriptCallState, ScriptToolGrant
from tests.approval_card_helpers import card_is_terminal, wait_for_pending_card
from tests.journal_membership_helpers import admit_room_membership
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.support.approvals import approval_manager_for_test, handle_card_response_for_test
from tests.support.turn_inputs import bound_worker_launch_config
from tests.test_script_run_manager import _config as _manager_config
from tests.test_script_run_manager import _context as _manager_context
from tests.test_script_run_manager import _manager
from tests.test_script_tool_broker import _call_through_gateway, _RuntimeResolver

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.approval.manager import ApprovalManager

# An approval card send and a background approval waiter each finish as soon as
# their journal writes commit; this bound only keeps a lost send or wake from
# hanging the test, and it stays below the call's 30-second deadline, which would
# end a decision wait on its own.
_SETTLED_DECISION_WAIT_SECONDS = 5.0


@pytest.mark.asyncio
@pytest.mark.parametrize("worker_tools", [[], None], ids=["explicit-local", "missing-static-proxy"])
async def test_launch_preapproval_does_not_expand_from_live_script_config(
    tmp_path: Path,
    worker_tools: list[str] | None,
) -> None:
    """A live allowlist added after launch cannot bypass Matrix approval."""
    manager, _backend, worker_client = _manager(tmp_path)
    launch_context = _manager_context(tmp_path)
    with bound_worker_launch_config(_manager_config()):
        launched = await manager.run(launch_context, source="print('ok')\n")
    durable_run = manager.store.get_run(launched.run_id)
    assert durable_run.preapprove_launch_grants is False

    live_watcher = AgentConfig(
        display_name="Watcher",
        worker_scope="user_agent",
        # Tool routing remains independent of the faked script-process worker.
        worker_tools=worker_tools,
        tools=["calculator", {"script": {"allowed_tools": ["calculator"]}}],
    )
    live_config = launch_context.config.model_copy(
        update={"agents": {**launch_context.config.agents, "watcher": live_watcher}},
    )
    approval_events: list[str] = []
    broker = ScriptToolBroker(
        store=manager.store,
        runtime_resolver=_RuntimeResolver(
            replace(launch_context, config_provider=lambda: live_config),
            approval_events=approval_events,
            worker_id=durable_run.worker_id,
        ),
    )
    broker.open_call_admission()
    token_path = worker_client.launch_paths[durable_run.run_id][1]
    request = ScriptToolCallRequest(
        run_id=durable_run.run_id,
        call_id="live-allowlist",
        grant=ScriptToolGrant("calculator", "calculate"),
        arguments={"action": "add", "a": 1, "b": 2},
    )

    receipt = await _call_through_gateway(broker, request, token_path.read_text(encoding="utf-8"))

    assert approval_events == [f"approval:{durable_run.run_id}:live-allowlist"]
    if worker_tools is None:
        assert receipt.state is ScriptCallState.FAILED
        assert receipt.error == {
            "kind": "tool_failure",
            "message": "MINDROOM_SANDBOX_PROXY_URL must be set when sandbox proxying is enabled.",
            "retryable": False,
        }
    else:
        assert receipt.state is ScriptCallState.COMPLETED
        assert receipt.result == '{"operation": "addition", "result": 3.0}'


def _origin(*, run_id: str = "run-1", call_id: str = "call-1") -> BackgroundScriptToolOrigin:
    return BackgroundScriptToolOrigin(
        run_id=run_id,
        call_id=call_id,
        requester_id="@alice:localhost",
        toolkit_name="calculator",
        function_name="calculate",
    )


async def _approval_manager(
    tmp_path: Path,
    *,
    database_name: str = "background-approval.db",
    fail_final: bool = False,
    unique_event_ids: bool = False,
    expected_initial_count: int = 1,
    sent: list[MatrixDelivery] | None = None,
) -> tuple[ApprovalManager, EventJournalStore, asyncio.Event]:
    journal = EventJournalStore.open_sqlite(tmp_path / database_name)
    cards = journal.principal("router@shared")
    initial_sent = asyncio.Event()
    initial_count = 0

    async def prepare_event(
        _room_id: str,
        _thread_id: str | None,
        content: dict[str, object],
        _sender_entity: str,
    ) -> dict[str, object]:
        return content

    async def send(delivery: MatrixDelivery) -> str:
        nonlocal initial_count
        if sent is not None:
            sent.append(delivery)
        if delivery.stage is DeliveryStage.INITIAL:
            initial_count += 1
            if initial_count >= expected_initial_count:
                initial_sent.set()
            return f"$approval:{delivery.delivery_id}" if unique_event_ids else "$approval"
        if fail_final:
            message = "homeserver unavailable"
            raise RuntimeError(message)
        return f"$terminal:{delivery.delivery_id}" if unique_event_ids else "$terminal"

    manager = approval_manager_for_test(
        test_runtime_paths(tmp_path),
        prepare_approval_event=prepare_event,
        send_approval_delivery=send,
        cards=cards,
        sender_bot=lambda _entity_name, _room_id: object(),
        sender_device_id=AsyncMock(return_value="DEVICE"),
    )
    return manager, journal, initial_sent


async def _wait_for_pending_card(journal: EventJournalStore) -> ApprovalCardView:
    return await wait_for_pending_card(
        journal.principal("router@shared").approvals,
        room_id="!room:localhost",
        card_event_id="$approval",
    )


@pytest.mark.asyncio
async def test_background_approval_fails_closed_when_room_departure_is_fenced(tmp_path: Path) -> None:
    """A room the asking account left cannot publish its card and must not hold the script call until timeout."""
    manager, journal, initial_sent = await _approval_manager(tmp_path)
    cards = journal.principal("router@shared")
    manager.transport.responder_principal_id = lambda _entity_name: "watcher@shared"
    watcher = journal.principal("watcher@shared")
    await admit_room_membership(watcher, "!room:localhost", "leave", source=DepartureSource.LOCAL)

    try:
        decision = await asyncio.wait_for(
            manager.request_background_approval(
                owner_kind="script",
                origin=_origin(),
                room_id="!room:localhost",
                thread_id="$thread",
                agent_name="watcher",
                requester_id="@alice:localhost",
                approver_user_id="@alice:localhost",
                tool_name="calculate",
                arguments={"action": "add", "a": 1, "b": 2},
                timeout_seconds=30.0,
            ),
            timeout=1.0,
        )

        assert decision.status == "denied"
        assert decision.reason == "Approval card could not be published in this room."
        assert initial_sent.is_set() is False
        assert await cards.approvals.detached_decision(CallKey.detached("run-1", "call-1")) is None
    finally:
        await manager.shutdown()
        await journal.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status",
    ["approved", "denied"],
)
async def test_background_script_approval_uses_exact_matrix_actor_and_first_decision(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    status: Literal["approved", "denied"],
) -> None:
    """Only the exact Matrix actor can commit the first decision for one call."""
    manager, journal, initial_sent = await _approval_manager(tmp_path)
    cards = journal.principal("router@shared")
    read_started = asyncio.Event()
    decision_committed = asyncio.Event()
    original_read = ApprovalStore.detached_decision
    decision_task: asyncio.Task[BackgroundApprovalDecision] | None = None

    async def read_after_commit(approvals: ApprovalStore, call: CallKey) -> BackgroundApprovalDecision | None:
        if asyncio.current_task() is decision_task and approvals == cards.approvals:
            read_started.set()
            await decision_committed.wait()
        return await original_read(approvals, call)

    monkeypatch.setattr(ApprovalStore, "detached_decision", read_after_commit)
    decision_task = asyncio.create_task(
        manager.request_background_approval(
            owner_kind="script",
            origin=_origin(),
            room_id="!room:localhost",
            thread_id="$thread",
            agent_name="watcher",
            requester_id="@alice:localhost",
            approver_user_id="@alice:localhost",
            tool_name="calculate",
            arguments={"action": "add", "a": 1, "b": 2},
            timeout_seconds=30.0,
        ),
    )
    try:
        await initial_sent.wait()
        stored = await _wait_for_pending_card(journal)
        await read_started.wait()
        assert stored.owner_kind == "script"
        wrong_actor = await handle_card_response_for_test(
            manager,
            room_id="!room:localhost",
            sender_id="@mallory:localhost",
            card_event_id="$approval",
            status="approved",
            authorize_responder=lambda _entity_name: True,
        )
        assert wrong_actor.consumed is False
        assert decision_task.done() is False
        assert await cards.approvals.detached_decision(CallKey.detached("run-1", "call-1")) is None

        result = await handle_card_response_for_test(
            manager,
            room_id="!room:localhost",
            sender_id="@alice:localhost",
            card_event_id="$approval",
            status=status,
            reason="operator decision",
            authorize_responder=lambda _entity_name: True,
        )
        assert result.consumed is True
        committed = await cards.approvals.detached_decision(CallKey.detached("run-1", "call-1"))
        assert committed is not None
        assert committed.status == status
        assert committed.reason == "operator decision"
        decision_committed.set()
        decision = await decision_task
        assert decision.status == status
        assert decision.reason == "operator decision"
        assert await card_is_terminal(
            journal.principal("router@shared").approvals,
            room_id="!room:localhost",
            card_event_id="$approval",
        )
        repeated = await handle_card_response_for_test(
            manager,
            room_id="!room:localhost",
            sender_id="@alice:localhost",
            card_event_id="$approval",
            status="denied" if status == "approved" else "approved",
            reason="late conflicting decision",
            authorize_responder=lambda _entity_name: True,
        )
        assert repeated.consumed is True
        persisted = await journal.principal("router@shared").approvals.detached_decision(
            CallKey.detached("run-1", "call-1"),
        )
        assert persisted is not None
        assert persisted.status == status
        assert persisted.reason == "operator decision"
    finally:
        if not decision_task.done():
            decision_task.cancel()
            await asyncio.gather(decision_task, return_exceptions=True)
        await manager.shutdown()
        await journal.close()


@pytest.mark.asyncio
async def test_background_script_approval_expires_and_retires_without_a_response(tmp_path: Path) -> None:
    """An unanswered exact-call card expires through the shared deadline sweep."""
    manager, journal, _initial_sent = await _approval_manager(tmp_path)
    try:
        decision = await manager.request_background_approval(
            owner_kind="script",
            origin=_origin(),
            room_id="!room:localhost",
            thread_id="$thread",
            agent_name="watcher",
            requester_id="@alice:localhost",
            approver_user_id="@alice:localhost",
            tool_name="calculate",
            arguments={"action": "add", "a": 1, "b": 2},
            timeout_seconds=0.01,
        )

        assert decision.status == "expired"
        assert decision.reason == "Tool approval request timed out."
        assert await card_is_terminal(
            journal.principal("router@shared").approvals,
            room_id="!room:localhost",
            card_event_id="$approval",
        )
    finally:
        await manager.shutdown()
        await journal.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("response_event_id", ["$reply", None])
async def test_a_job_card_names_the_reply_whose_call_started_the_job(
    tmp_path: Path,
    response_event_id: str | None,
) -> None:
    """A job's card and its terminal edit name the reply that made the job's call, and omit it when none is known."""
    sent: list[MatrixDelivery] = []
    manager, journal, _initial_sent = await _approval_manager(tmp_path, sent=sent)
    try:
        decision = await manager.request_background_approval(
            owner_kind="job",
            origin=_origin(run_id=tool_job_run_id("job-1")),
            room_id="!room:localhost",
            thread_id="$thread",
            agent_name="watcher",
            requester_id="@alice:localhost",
            approver_user_id="@alice:localhost",
            tool_name="calculate",
            arguments={"action": "add", "a": 1, "b": 2},
            timeout_seconds=0.01,
            response_event_id=response_event_id,
        )
        assert decision.status == "expired"
    finally:
        await manager.shutdown()
        await journal.close()
    assert [delivery.stage for delivery in sent] == [DeliveryStage.INITIAL, DeliveryStage.FINAL]
    for delivery in sent:
        assert delivery.payload["background_run_id"] == tool_job_run_id("job-1")
        assert delivery.payload.get("response_event_id") == response_event_id
        assert ("response_event_id" in delivery.payload) is (response_event_id is not None)


@pytest.mark.asyncio
async def test_a_detached_delegation_card_cannot_authorize_a_different_placement_after_restart(tmp_path: Path) -> None:
    """An explicitly local workflow's child may reattach its approval, but under the same placement only."""
    manager, journal, initial_sent = await _approval_manager(tmp_path)
    ordinary_paths = replace(
        manager.runtime_paths,
        process_env={**manager.runtime_paths.process_env, "MINDROOM_WORKER_BACKEND": "kubernetes"},
    )
    scratch_paths = replace(
        ordinary_paths,
        process_env={
            **ordinary_paths.process_env,
            "MINDROOM_WORKER_BACKEND": "kubernetes",
            "MINDROOM_KUBERNETES_SCRATCH_WORKER_URL_TEMPLATE": "https://{worker}.example.org",
        },
    )
    manager.runtime_paths = scratch_paths
    arguments = {"dedicated_worker": True, "task": "Check the draft"}

    async def ask(owner: ApprovalManager) -> BackgroundApprovalDecision:
        return await owner.request_background_approval(
            owner_kind="job",
            origin=replace(
                _origin(run_id=tool_job_run_id("worker")),
                toolkit_name="delegate",
                function_name="run_subagent",
            ),
            room_id="!room:localhost",
            thread_id="$thread",
            agent_name="watcher",
            requester_id="@alice:localhost",
            approver_user_id="@alice:localhost",
            tool_name="run_subagent",
            arguments=arguments,
            timeout_seconds=30.0,
        )

    task = asyncio.create_task(ask(manager))
    try:
        await asyncio.wait_for(initial_sent.wait(), timeout=_SETTLED_DECISION_WAIT_SECONDS)
        decided = await journal.principal("router@shared").approvals.resolve_approval_call(
            CallKey.detached(tool_job_run_id("worker"), "call-1"),
            requested_status="approved",
            reason=None,
            metadata=ApprovalDecisionMetadata(resolved_by="@alice:localhost"),
        )
        assert decided.recorded
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await manager.shutdown()
        await journal.close()

    recovered, reopened, _initial = await _approval_manager(tmp_path)
    try:
        key = (tool_job_run_id("worker"), "call-1")
        recovered.runtime_paths = scratch_paths
        assert await recovered.background_approval_matches(
            *key,
            scratch_approval_digest("run_subagent", arguments, scratch_paths),
        )
        assert (await ask(recovered)).status == "approved"
        recovered.runtime_paths = ordinary_paths
        assert not await recovered.background_approval_matches(
            *key,
            scratch_approval_digest("run_subagent", arguments, ordinary_paths),
        )
        assert (await ask(recovered)).status == "denied"
    finally:
        await recovered.shutdown()
        await reopened.close()


@pytest.mark.asyncio
async def test_background_script_terminal_edit_is_recovered_after_restart(tmp_path: Path) -> None:
    """Restart recovery retries a failed terminal edit and retires the card."""
    first, first_journal, _initial_sent = await _approval_manager(tmp_path, fail_final=True)
    decision = await first.request_background_approval(
        owner_kind="script",
        origin=_origin(),
        room_id="!room:localhost",
        thread_id="$thread",
        agent_name="watcher",
        requester_id="@alice:localhost",
        approver_user_id="@alice:localhost",
        tool_name="calculate",
        arguments={"action": "add", "a": 1, "b": 2},
        timeout_seconds=0.01,
    )
    assert decision.status == "expired"
    await first.shutdown()
    await first_journal.close()

    recovered, recovered_journal, _initial_sent = await _approval_manager(tmp_path)
    try:
        sweep = await recovered.recover_cards_on_startup()

        assert sweep.complete is True
        assert await card_is_terminal(
            recovered_journal.principal("router@shared").approvals,
            room_id="!room:localhost",
            card_event_id="$approval",
        )
    finally:
        await recovered.shutdown()
        await recovered_journal.close()


@pytest.mark.asyncio
async def test_cancelled_background_call_is_denied_retired_and_pruned_with_run(tmp_path: Path) -> None:
    """Broker cancellation closes the exact card through shared resolution and recovery."""
    manager, journal, initial_sent = await _approval_manager(tmp_path)
    decision_task = asyncio.create_task(
        manager.request_background_approval(
            owner_kind="script",
            origin=_origin(),
            room_id="!room:localhost",
            thread_id="$thread",
            agent_name="watcher",
            requester_id="@alice:localhost",
            approver_user_id="@alice:localhost",
            tool_name="calculate",
            arguments={"action": "add", "a": 1, "b": 2},
            timeout_seconds=30.0,
        ),
    )
    try:
        await asyncio.wait_for(initial_sent.wait(), timeout=_SETTLED_DECISION_WAIT_SECONDS)

        settled = await manager.settle_background_approval(
            _origin(),
            reason="Background script ownership was cancelled.",
        )
        decision = await asyncio.wait_for(decision_task, timeout=_SETTLED_DECISION_WAIT_SECONDS)

        assert settled is True
        assert decision.status == "denied"
        assert decision.reason == "Background script ownership was cancelled."
        assert await card_is_terminal(
            journal.principal("router@shared").approvals,
            room_id="!room:localhost",
            card_event_id="$approval",
        )
        assert await manager.prune_background_approvals("run-1") is True
        assert (
            await journal.principal("router@shared").approvals.detached_decision(CallKey.detached("run-1", "call-1"))
            is None
        )
    finally:
        if not decision_task.done():
            decision_task.cancel()
            await asyncio.gather(decision_task, return_exceptions=True)
        await manager.shutdown()
        await journal.close()


@pytest.mark.asyncio
async def test_a_waiting_call_wakes_as_its_decision_commits(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A waiter that already read no decision ends when one commits, long before its deadline."""
    manager, journal, _initial_sent = await _approval_manager(tmp_path)
    waiting = asyncio.Event()
    original_read = ApprovalStore.detached_decision

    async def note_undecided(approvals: ApprovalStore, call: CallKey) -> BackgroundApprovalDecision | None:
        decision = await original_read(approvals, call)
        if decision is None:
            waiting.set()
        return decision

    monkeypatch.setattr(ApprovalStore, "detached_decision", note_undecided)
    decision_task = asyncio.create_task(
        manager.request_background_approval(
            owner_kind="script",
            origin=_origin(),
            room_id="!room:localhost",
            thread_id="$thread",
            agent_name="watcher",
            requester_id="@alice:localhost",
            approver_user_id="@alice:localhost",
            tool_name="calculate",
            arguments={"action": "add", "a": 1, "b": 2},
            timeout_seconds=30.0,
        ),
    )
    try:
        await asyncio.wait_for(waiting.wait(), timeout=_SETTLED_DECISION_WAIT_SECONDS)
        assert await manager.settle_background_approval(_origin(), reason="Cancelled.") is True
        decision = await asyncio.wait_for(decision_task, timeout=_SETTLED_DECISION_WAIT_SECONDS)
        assert decision == BackgroundApprovalDecision(status="denied", reason="Cancelled.")
    finally:
        if not decision_task.done():
            decision_task.cancel()
            await asyncio.gather(decision_task, return_exceptions=True)
        await manager.shutdown()
        await journal.close()


def _recording_sends(manager: ApprovalManager) -> tuple[list[tuple[str, DeliveryStage]], asyncio.Event]:
    """Record every approval delivery the manager sends, and set the returned event at the first terminal edit."""
    sent: list[tuple[str, DeliveryStage]] = []
    final_sent = asyncio.Event()
    send = manager.transport.send_approval_delivery

    async def record(delivery: MatrixDelivery) -> str:
        sent.append((delivery.delivery_id, delivery.stage))
        if delivery.stage is DeliveryStage.FINAL:
            final_sent.set()
        return await send(delivery)

    manager.transport.send_approval_delivery = record
    return sent, final_sent


@pytest.mark.asyncio
async def test_an_ended_jobs_card_shows_its_denial_as_the_end_commits(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The save of a job's end denies its card in the journal, and the card's terminal edit is sent at once."""
    manager, journal, _initial_sent = await _approval_manager(tmp_path)
    sent, final_sent = _recording_sends(manager)
    origin = _origin(run_id=tool_job_run_id("job-1"))
    waiting = asyncio.Event()
    original_read = ApprovalStore.detached_decision

    async def note_undecided(approvals: ApprovalStore, call: CallKey) -> BackgroundApprovalDecision | None:
        decision = await original_read(approvals, call)
        if decision is None:
            waiting.set()
        return decision

    monkeypatch.setattr(ApprovalStore, "detached_decision", note_undecided)
    decision_task = asyncio.create_task(
        manager.request_background_approval(
            owner_kind="job",
            origin=origin,
            room_id="!room:localhost",
            thread_id="$thread",
            agent_name="watcher",
            requester_id="@alice:localhost",
            approver_user_id="@alice:localhost",
            tool_name="calculate",
            arguments={"action": "add", "a": 1, "b": 2},
            timeout_seconds=30.0,
        ),
    )
    jobs = journal.tool_jobs("runtime-1")
    try:
        await asyncio.wait_for(waiting.wait(), timeout=_SETTLED_DECISION_WAIT_SECONDS)
        await jobs.take_ownership()
        await jobs.accept("job-1", "{}")
        # No manager decides this call: the job's own save does.
        await jobs.save("job-1", "{}", approval_end_reason=JOB_ENDED_REASON)

        await asyncio.wait_for(final_sent.wait(), timeout=_SETTLED_DECISION_WAIT_SECONDS)
        decision = await asyncio.wait_for(decision_task, timeout=_SETTLED_DECISION_WAIT_SECONDS)
        assert decision == BackgroundApprovalDecision(status="denied", reason=JOB_ENDED_REASON)
        assert sent == [
            (f"script-approval:{origin.run_id}:call-1", DeliveryStage.INITIAL),
            (f"script-approval:{origin.run_id}:call-1", DeliveryStage.FINAL),
        ]
    finally:
        if not decision_task.done():
            decision_task.cancel()
            await asyncio.gather(decision_task, return_exceptions=True)
        await manager.shutdown()
        await journal.close()


@pytest.mark.asyncio
async def test_a_decision_the_manager_writes_sends_its_cards_terminal_edit_once(tmp_path: Path) -> None:
    """The manager's own flush and the one its decided-card signal starts are one send, whichever runs first."""
    manager, journal, initial_sent = await _approval_manager(tmp_path)
    sent, _final_sent = _recording_sends(manager)
    decision_task = asyncio.create_task(
        manager.request_background_approval(
            owner_kind="script",
            origin=_origin(),
            room_id="!room:localhost",
            thread_id="$thread",
            agent_name="watcher",
            requester_id="@alice:localhost",
            approver_user_id="@alice:localhost",
            tool_name="calculate",
            arguments={"action": "add", "a": 1, "b": 2},
            timeout_seconds=30.0,
        ),
    )
    try:
        await asyncio.wait_for(initial_sent.wait(), timeout=_SETTLED_DECISION_WAIT_SECONDS)
        await _wait_for_pending_card(journal)
        result = await handle_card_response_for_test(
            manager,
            room_id="!room:localhost",
            sender_id="@alice:localhost",
            card_event_id="$approval",
            status="approved",
            authorize_responder=lambda _entity_name: True,
        )
        assert result.consumed is True
        decision = await asyncio.wait_for(decision_task, timeout=_SETTLED_DECISION_WAIT_SECONDS)
        assert decision.status == "approved"
        # The decided-card send the commit started has finished too.
        await asyncio.gather(*manager._decided_flushes)

        assert sent == [
            ("script-approval:run-1:call-1", DeliveryStage.INITIAL),
            ("script-approval:run-1:call-1", DeliveryStage.FINAL),
        ]
    finally:
        if not decision_task.done():
            decision_task.cancel()
            await asyncio.gather(decision_task, return_exceptions=True)
        await manager.shutdown()
        await journal.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["call", "run", "timeout"])
async def test_a_detached_ending_delivers_only_the_cards_it_decided(tmp_path: Path, ending: str) -> None:
    """A call's denial, its run's settlement, or its timeout sends its own card's edit; other owed edits wait for the sweep."""
    manager, journal, initial_sent = await _approval_manager(tmp_path, unique_event_ids=True)
    sent: list[tuple[str, DeliveryStage]] = []
    send = manager.transport.send_approval_delivery

    async def record(delivery: MatrixDelivery) -> str:
        sent.append((delivery.delivery_id, delivery.stage))
        return await send(delivery)

    manager.transport.send_approval_delivery = record
    approvals = journal.principal("router@shared").approvals
    # Another run's card whose decision is committed and whose edit is still owed.
    other = CallKey.detached("run-2", "other")
    assert await approvals.reserve_detached_card(
        call=other,
        owner_kind="script",
        tool_name="calculate",
        toolkit_name="calculator",
        invoking_agent="watcher",
        room_id="!room:localhost",
        thread_id="$thread",
        expires_at_ns=time.time_ns() + 60_000_000_000,
        card=ApprovalCardReservation(
            delivery_id="script-approval:run-2:other",
            tool_call_id="other",
            event_type="io.mindroom.tool_approval",
            approver_user_id="@alice:localhost",
            approvable=True,
            payload={"tool_name": "calculate", "status": "pending"},
        ),
    )
    assert (await approvals.resolve_approval_call(other, requested_status="denied", reason="decided")).recorded
    decision_task = asyncio.create_task(
        manager.request_background_approval(
            owner_kind="script",
            origin=_origin(),
            room_id="!room:localhost",
            thread_id="$thread",
            agent_name="watcher",
            requester_id="@alice:localhost",
            approver_user_id="@alice:localhost",
            tool_name="calculate",
            arguments={"action": "add", "a": 1, "b": 2},
            timeout_seconds=0.2 if ending == "timeout" else 30.0,
        ),
    )
    try:
        await asyncio.wait_for(initial_sent.wait(), timeout=_SETTLED_DECISION_WAIT_SECONDS)
        if ending == "call":
            assert await manager.settle_background_approval(_origin(), reason="Cancelled.") is True
        elif ending == "run":
            assert await manager.settle_pending_background_approvals("run-1", reason="Cancelled.") == 1
        decision = await asyncio.wait_for(decision_task, timeout=_SETTLED_DECISION_WAIT_SECONDS)

        assert decision.status == ("expired" if ending == "timeout" else "denied")
        assert ("script-approval:run-1:call-1", DeliveryStage.FINAL) in sent
        assert [delivery for delivery in sent if delivery[0] == "script-approval:run-2:other"] == []
    finally:
        if not decision_task.done():
            decision_task.cancel()
            await asyncio.gather(decision_task, return_exceptions=True)
        await manager.shutdown()
        await journal.close()


@pytest.mark.asyncio
async def test_run_settlement_denies_only_pending_calls_without_revisiting_history(tmp_path: Path) -> None:
    """One run-level settlement ignores historical decisions and other runs."""
    historical_count = 20
    manager, journal, all_initial_sent = await _approval_manager(
        tmp_path,
        unique_event_ids=True,
        expected_initial_count=2,
    )
    run_cards = journal.principal("router@shared")
    pending_run_origin = _origin(call_id="pending")
    other_run_origin = _origin(run_id="run-2", call_id="pending")
    pending_run_task: asyncio.Task[BackgroundApprovalDecision] | None = None
    other_run_task: asyncio.Task[BackgroundApprovalDecision] | None = None
    try:
        for index in range(historical_count):
            call_id = f"history-{index}"
            assert await run_cards.approvals.reserve_detached_card(
                call=CallKey.detached("run-1", call_id),
                owner_kind="script",
                tool_name="shell",
                toolkit_name="shell",
                invoking_agent="agent",
                room_id="!room:localhost",
                thread_id="$thread",
                expires_at_ns=0,
                card=ApprovalCardReservation(
                    delivery_id=f"script-approval:run-1:{call_id}",
                    tool_call_id=call_id,
                    event_type="m.room.message",
                    approver_user_id="@user:example.org",
                    approvable=True,
                    payload={
                        "approval_target": "background_script",
                        "background_run_id": "run-1",
                        "background_call_id": call_id,
                        "tool_name": "calculate",
                        "status": "pending",
                    },
                ),
            )
            recorded = await run_cards.approvals.resolve_approval_call(
                CallKey.detached("run-1", call_id),
                requested_status="expired",
                reason="historical timeout",
            )
            assert recorded.recorded is True

        pending_run_task = asyncio.create_task(
            manager.request_background_approval(
                owner_kind="script",
                origin=pending_run_origin,
                room_id="!room:localhost",
                thread_id="$thread",
                agent_name="watcher",
                requester_id="@alice:localhost",
                approver_user_id="@alice:localhost",
                tool_name="calculate",
                arguments={"action": "add", "a": 1, "b": 2},
                timeout_seconds=30.0,
            ),
        )
        other_run_task = asyncio.create_task(
            manager.request_background_approval(
                owner_kind="script",
                origin=other_run_origin,
                room_id="!room:localhost",
                thread_id="$thread",
                agent_name="watcher",
                requester_id="@alice:localhost",
                approver_user_id="@alice:localhost",
                tool_name="calculate",
                arguments={"a": 2, "b": 3},
                timeout_seconds=30.0,
            ),
        )
        await asyncio.wait_for(all_initial_sent.wait(), timeout=2.0)

        settled = await manager.settle_pending_background_approvals(
            "run-1",
            reason="Background script ownership was cancelled.",
        )
        decision = await asyncio.wait_for(pending_run_task, timeout=_SETTLED_DECISION_WAIT_SECONDS)

        assert settled == 1
        assert decision.status == "denied"
        assert other_run_task.done() is False
        for index in range(historical_count):
            historical = await run_cards.approvals.detached_decision(CallKey.detached("run-1", f"history-{index}"))
            assert historical is not None
            assert historical.status == "expired"
        assert await manager.settle_pending_background_approvals("run-1", reason="repeated") == 0
    finally:
        await manager.settle_pending_background_approvals("run-2", reason="test cleanup")
        for task in (pending_run_task, other_run_task):
            if task is not None and not task.done():
                task.cancel()
        await asyncio.gather(
            *(task for task in (pending_run_task, other_run_task) if task is not None),
            return_exceptions=True,
        )
        await manager.shutdown()
        await journal.close()
