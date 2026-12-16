"""A recovered Matrix answer settles the original automation's audit, not its follow-up chain."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from datetime import timedelta
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import nio
import pytest

from mindroom.agent_activity import store as activity_store
from mindroom.agent_activity.models import AUTOMATION_RUN_FALLBACK_MS
from mindroom.automations.runner import _Chain
from mindroom.automations.steps import Ask, Done
from mindroom.config.automations import PluginAutomation
from mindroom.delivery_gateway import DeliveryGateway
from mindroom.event_journal.views import MatrixDeliveryView
from mindroom.matrix.users import AgentMatrixUser
from mindroom.reply_lifecycle import WriteStage
from mindroom.response_turn import CompletedApprovalRun
from tests.agent_activity.helpers import ROOM
from tests.approval_continuation_helpers import admit_approval_source, approval_continuation
from tests.bot_helpers import make_test_agent_bot
from tests.reply_span_helpers import paused_for_approval
from tests.response_attempt_helpers import install_direct_response_admission
from tests.response_runner_helpers import _config, _noop_typing, _plain_request, _target, failed_answer, streamed_answer
from tests.runtime_fakes import ready_runtime
from tests.runtime_fixture_helpers import make_matrix_client_mock, runtime_paths_for
from tests.support.common import SETTLE_TIMEOUT_SECONDS, TEST_PASSWORD
from tests.support.turn_deps import install_runtime_journal_support
from tests.support.turn_mocks import patch_response_runner_module

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.bot import AgentBot
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.models import MatrixDelivery, PreparedMatrixDelivery
    from mindroom.matrix.client_delivery import MatrixDeliveryFailure
    from tests.runtime_fakes import ReadyRuntime


def _bot(runtime: ReadyRuntime) -> AgentBot:
    user = AgentMatrixUser(
        agent_name="general",
        password=TEST_PASSWORD,
        display_name="General",
        user_id="@mindroom_general:localhost",
    )
    bot = make_test_agent_bot(user, rooms=[ROOM], orchestrator=runtime)
    client = make_matrix_client_mock(user_id=user.user_id)
    client.begin_process_shutdown_transport_fence = Mock()
    client.room_send.return_value = nio.RoomSendResponse("$placeholder", ROOM)
    bot.client = client
    bot._sending_device_id = client.device_id
    install_runtime_journal_support(bot)
    install_direct_response_admission(bot)
    return bot


async def _restart_delivery(
    config: Config,
    paths: RuntimePaths,
    delivery_id: str,
    monkeypatch: pytest.MonkeyPatch,
    *,
    interrupt_audit: bool = False,
    expect_send: bool = True,
) -> None:
    audit_read_reached = asyncio.Event()

    async def hold_audit_read(_view: MatrixDeliveryView, _sources: tuple[str, ...]) -> dict[str, bool]:
        audit_read_reached.set()
        await asyncio.Future()
        return {}

    restarted = ready_runtime(config, paths)
    await restarted._bind_event_journal()
    try:
        recovered = _bot(restarted)
        assert recovered.client is not None
        send = AsyncMock(return_value=nio.RoomSendResponse("$answer", ROOM))
        recovered.client.room_send = send
        with monkeypatch.context() as fault:
            if interrupt_audit:
                fault.setattr(MatrixDeliveryView, "acknowledged_response_outcomes", hold_audit_read)
            recovered._schedule_delivery_recovery()
            recovery = recovered._delivery_recovery_task
            assert recovery is not None
            if interrupt_audit:
                await asyncio.wait_for(audit_read_reached.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
                recovery.cancel()
                with suppress(asyncio.CancelledError):
                    await recovery
            else:
                await asyncio.wait_for(recovery, timeout=SETTLE_TIMEOUT_SECONDS)
            row = await recovered.journal_principal().load_matrix_delivery(
                delivery_id=delivery_id,
                stage=WriteStage.FINAL,
            )
            assert row is not None
            assert row.acknowledged_event_id == "$answer"
            assert send.await_count == int(expect_send)
    finally:
        await restarted.stop()


async def _wait_for_final(recorded: asyncio.Future[str], task: asyncio.Task[None]) -> str:
    reached, _ = await asyncio.wait(
        (recorded, task),
        timeout=SETTLE_TIMEOUT_SECONDS,
        return_when=asyncio.FIRST_COMPLETED,
    )
    assert recorded in reached, task.result() if task in reached else "final preparation was not reached"
    return recorded.result()


async def _resume_approval(bot: AgentBot, monkeypatch: pytest.MonkeyPatch) -> None:
    principal = bot.journal_principal()
    await admit_approval_source(principal)
    assert await paused_for_approval(principal, approval_continuation()) is not None
    await bot._take_over_replies()
    runner = bot._response_runner
    model = AsyncMock(return_value=CompletedApprovalRun("The approved answer", {}))
    monkeypatch.setattr(runner.approvals, "_continue_entity_call", model)
    await runner._resume_approval_source("$source")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario",
    ["answer", "failed-model", "ack-before-restart", "long-downtime", "approval-resumed"],
)
async def test_shutdown_answer_settles_automation_through_startup_outbox(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
) -> None:
    """Shutdown interrupts preparation after commit; a fresh bot owes the answer, not another model run."""
    config = _config(tmp_path)
    paths = runtime_paths_for(config)
    source = "$source"
    target = _target(reply_to_event_id=source)
    request = _plain_request(target, source_event_id=source)
    original = ready_runtime(config, paths)
    await original._bind_event_journal()
    audit = original.embedded_runtime().activity_store
    assert audit is not None
    bot = _bot(original)
    prompt = Mock(hook_context=Mock(send_message=AsyncMock(return_value=source)))
    then = Mock(return_value=Done("Unexpected follow-up"))
    chain = _Chain(
        "general:check",
        ("general", None),
        request.user_id,
        PluginAutomation(name="check", cron="0 0 * * *"),
        ROOM,
    )
    recorded: asyncio.Future[str] = asyncio.get_running_loop().create_future()
    stream = Mock(
        side_effect=(
            failed_answer("The model failed")
            if scenario == "failed-model"
            else streamed_answer(AsyncMock(return_value="The recovered answer"))
        ),
    )
    prepare = DeliveryGateway._prepare_unattempted_delivery

    async def hold_final(
        gateway: DeliveryGateway,
        pending: MatrixDelivery,
        *,
        resolved_edits_event_id: str | None,
        for_recovery: bool,
        on_failure: Callable[[MatrixDeliveryFailure], None] | None = None,
    ) -> PreparedMatrixDelivery | None:
        if pending.stage is WriteStage.FINAL:
            recorded.set_result(pending.delivery_id)
            await asyncio.Future()
        return await prepare(
            gateway,
            pending,
            resolved_edits_event_id=resolved_edits_event_id,
            for_recovery=for_recovery,
            on_failure=on_failure,
        )

    try:
        assert await original.automations._post(
            config,
            prompt,
            chain,
            "$thread",
            Ask("Review notes", new_thread=False, then=then),
            timedelta(0),
        )
        with (
            monkeypatch.context() as fault,
            patch_response_runner_module(
                typing_indicator=_noop_typing,
                should_use_streaming=AsyncMock(return_value=False),
                stream_agent_response=stream,
            ),
        ):
            fault.setattr(DeliveryGateway, "_prepare_unattempted_delivery", hold_final)
            runner = bot._response_runner
            task = runner.inbox.track_inbox_response(
                _resume_approval(bot, fault) if scenario == "approval-resumed" else runner.generate_response(request),
                name="automation_reply",
                room_id=ROOM,
                recovery_proof_ready=lambda: True,
            )
            delivery_id = await _wait_for_final(recorded, task)
            pending = await bot.journal_principal().load_matrix_delivery(
                delivery_id=delivery_id,
                stage=WriteStage.FINAL,
            )
            assert pending is not None
            assert not pending.resolved
            await original.stop()
            assert (task.done(), task.cancelled()) == (True, scenario != "approval-resumed")
    finally:
        if original._activity is not None:
            await original.stop()

    [before] = await audit.read("event_id = ?", (source,), 2)
    assert before.detail.status == "running"
    if scenario in ("long-downtime", "approval-resumed"):
        # Startup's fallback expiry can already be due before Matrix recovery even begins.
        monkeypatch.setattr(activity_store, "now_ms", lambda: before.timestamp_ms + AUTOMATION_RUN_FALLBACK_MS + 1)
    if scenario == "ack-before-restart":
        await _restart_delivery(config, paths, delivery_id, monkeypatch, interrupt_audit=True)
        assert await audit.read("event_id = ?", (source,), 2) == [before]
    await _restart_delivery(config, paths, delivery_id, monkeypatch, expect_send=scenario != "ack-before-restart")

    [after] = await audit.read("event_id = ?", (source,), 2)
    status = "failed" if scenario == "failed-model" else "completed"
    assert after.detail == before.detail.model_copy(update={"status": status})
    assert stream.call_count == int(scenario != "approval-resumed")
    then.assert_not_called()
