"""Callable goal mode across Matrix approval, interruption, and replay."""

# ruff: noqa: PLR0915

from __future__ import annotations

import asyncio
import functools
import json
import time
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import nio
import pytest

from mindroom import ai
from mindroom.active_runs import pause_current_active_run
from mindroom.agent_cli import cli_approval_waits
from mindroom.agent_cli.protocol import ContextReadOperation, ToolCallOperation
from mindroom.agent_cli.session import RELOAD_STOPPED, TurnToolRegistry
from mindroom.agent_modes import resolve_agent_mode, set_agent_mode
from mindroom.approval import execution as approval_execution
from mindroom.approval import manager as approval_manager
from mindroom.approval.auto_approve_windows import end_auto_approve, start_auto_approve
from mindroom.approval.response import plan_approval_calls, timed_grant_operation
from mindroom.cancellation import request_task_cancel
from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig
from mindroom.dispatch_source import SCHEDULED_SOURCE_KIND, SILENT_SCHEDULE_SOURCE_KIND
from mindroom.event_journal.approval_calls import ApprovalCall, ApprovalDecision, CallKey, approval_arguments_digest
from mindroom.event_journal.approval_continuations import ApprovalFailure
from mindroom.final_delivery import AwaitingApproval, Completed, FinalDeliveryOutcome, TurnProgress
from mindroom.goal_mode import GOAL_CONTINUATION_NOTICE_TEXT
from mindroom.history.conversation_text import is_draft_run
from mindroom.history.run_checkpoint import is_recovered_run, link_response_event, recover_interrupted_turn
from mindroom.history.storage import remove_history_of_redacted_events
from mindroom.history.types import HistoryScope
from mindroom.hooks.decorators import hook
from mindroom.hooks.types import EVENT_SYSTEM_ENRICH, EVENT_TOOL_AFTER_CALL, EVENT_TOOL_BEFORE_CALL, EnrichmentItem
from mindroom.llm.events import ReportedCall
from mindroom.llm.messages import system_text
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.matrix.users import AgentMatrixUser
from mindroom.owner_run_options import (
    OwnerRun,
    OwnerRunOption,
)
from mindroom.reply_lifecycle import ApprovalFailureKind, ReplyState
from mindroom.reply_scope import current_span
from mindroom.response_runner import _paused_with_committed_presentation
from mindroom.response_sources import Owned, ResponseSources
from mindroom.response_turn import (
    CompletedApprovalRun,
    PausedAnswer,
    PausedAttempt,
    ResponsePausedForApproval,
    ResponseTurnContext,
    TurnResume,
)
from mindroom.run_metadata_keys import MATRIX_SOURCE_EVENT_IDS_METADATA_KEY
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.tool_jobs.control import JobControl, job_control_context
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.turn_continuation import TURN_CONTINUATION_LIMIT
from mindroom.turn_restrictions import DENY_ALL, NO_TOOLS_DENIAL_MESSAGE, TurnRestrictions
from tests.approval_continuation_helpers import (
    approval_continuation,
    resumed_approval,
)
from tests.bot_helpers import make_test_agent_bot
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.minimal_agent_fixtures import (  # noqa: F401 - agent_cli_api is a pytest fixture
    ScriptedProvider,
    agent_cli_api,
    checkpoint_loop_state,
    cli_window,
    install_scripted_shell,
    offered_tools,
    settled_receipt,
    shell_cli_owner,
)
from tests.reply_span_helpers import response_span, seed_finished_reply
from tests.response_attempt_helpers import install_direct_response_admission
from tests.response_runner_helpers import _plain_request, _target
from tests.runtime_fixture_helpers import make_matrix_client_mock
from tests.support.common import TEST_PASSWORD
from tests.support.turn_deps import install_runtime_journal_support, unwrap_extracted_collaborator
from tests.support.turn_inputs import message_origin, request_envelope
from tests.support.turn_mocks import install_model_providers
from tests.test_agent_cli_authority import _turn_context
from tests.test_cli_approval_recovery import _approval_execution, _helper_runtime
from tests.test_reply_records_turns import _streaming_bot
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator
    from pathlib import Path

    from mindroom.ai import AIStreamChunk
    from mindroom.bot import AgentBot
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.approval_continuations import ApprovalContinuation
    from mindroom.hooks.context import SystemEnrichContext, ToolAfterCallContext, ToolBeforeCallContext
    from mindroom.reply_turn.request import ResponseRequest
    from mindroom.response_turn import TurnSinks
    from mindroom.tool_system.runtime_context import ToolRuntimeContext


def _observe_cli_approval_wait(monkeypatch: pytest.MonkeyPatch) -> asyncio.Event:
    parked = asyncio.Event()

    @contextmanager
    def mark_parked() -> Iterator[None]:
        with pause_current_active_run():
            # The CLI task reaches its unset waiter without yielding after this signal.
            parked.set()
            yield

    monkeypatch.setattr(cli_approval_waits, "pause_current_active_run", mark_parked)
    return parked


async def _accept_published_call(
    bot: AgentBot,
    waiting: ApprovalContinuation,
    *,
    approved: bool = True,
) -> ApprovalContinuation:
    approvals = bot.journal_principal().approvals
    [call] = waiting.calls
    accepted = await approvals.resolve_approval_call(
        CallKey(waiting.approval_id, waiting.generation, call.tool_call_id),
        requested_status="approved" if approved else "denied",
        reason=None,
    )
    assert accepted.continuation_ready
    ready = await approvals.approval_continuation(waiting.approval_id)
    assert ready is not None
    assert ready.state == "ready"
    return ready


@pytest.fixture
def card_publication(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[AgentBot], asyncio.Queue[tuple[int, dict[str, object]]]]:
    """Fake the card transport but keep real publication and journal activation."""

    def install(bot: AgentBot) -> asyncio.Queue[tuple[int, dict[str, object]]]:
        approvals = bot.journal_principal().approvals
        published: asyncio.Queue[tuple[int, dict[str, object]]] = asyncio.Queue()

        async def reserve_cards(
            *,
            continuation_id: str,
            continuation_generation: int,
            cards: tuple[dict[str, object], ...],
            continuation_principal_id: str,
        ) -> bool:
            assert continuation_principal_id == approvals.principal_id
            activated = await approvals.activate_approval_continuation(
                continuation_id,
                expected_generation=continuation_generation,
            )
            assert activated is not None
            [card] = cards
            published.put_nowait((continuation_generation, card))
            return True

        manager = SimpleNamespace(
            prepare_reply_card=AsyncMock(side_effect=lambda **card: card),
            reserve_and_publish=reserve_cards,
            expire_continuation_cards=AsyncMock(),
        )
        monkeypatch.setattr(approval_manager, "get_approval_store", lambda: manager)
        return published

    return install


def _approval_reply(
    runtime: ToolRuntimeContext,
    model: ScriptedModel,
    mode: Literal["standard", "minimal"],
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[AgentBot, ResponseRequest, ResponseTurnContext]:
    config, paths, target = runtime.config, runtime.runtime_paths, runtime.target
    config.defaults.enable_streaming = False
    config.background_tool_jobs.enabled = False
    install_model_providers(monkeypatch, {"default": model})
    user = AgentMatrixUser(
        agent_name="helper",
        user_id="@mindroom_helper:example.test",
        display_name="Helper",
        password=TEST_PASSWORD,
    )
    bot = make_test_agent_bot(user, config, paths, rooms=[target.room_id])
    bot.client = make_matrix_client_mock(user_id=user.user_id)
    bot.client.room_send.side_effect = lambda *_args, **_kwargs: nio.RoomSendResponse(
        event_id=f"$edit-{uuid4().hex}",
        room_id=target.room_id,
    )
    install_direct_response_admission(bot)
    install_runtime_journal_support(bot)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    monkeypatch.setattr(
        type(runner.deps.tool_runtime),
        "build_turn_context",
        Mock(
            side_effect=lambda *_args, source_envelope=None, **_kwargs: (
                runtime.with_turn_restrictions(source_envelope.origin.restrictions)
                if source_envelope is not None
                else runtime
            ),
        ),
    )
    monkeypatch.setattr(runner.locked, "request_remains_authorized", AsyncMock(return_value=True))
    source = "$goal-source"
    request = replace(
        _plain_request(target, source_event_id=source),
        user_id=runtime.requester_id,
        response_envelope=request_envelope(
            target=target,
            reply_to_event_id=source,
            user_id=runtime.requester_id,
            agent_name="helper",
            prompt="Investigate.",
        ),
    )
    ctx = replace(
        _turn_context(),
        agent_mode=mode,
        session_id=target.session_id,
        prompt=request.prompt,
        execution_identity=runtime.execution_identity,
        supports_native_tool_approval=True,
        goal_start_invocation=request.owner_run_invocation,
        matrix_run_metadata=request.matrix_run_metadata,
    )
    return bot, request, ctx


async def _publish_goal_proposal(
    runtime: ToolRuntimeContext,
    model: ScriptedModel,
    mode: Literal["standard", "minimal"],
    monkeypatch: pytest.MonkeyPatch,
    card_publication: Callable[[AgentBot], asyncio.Queue[tuple[int, dict[str, object]]]],
    *,
    approved: bool = True,
    regenerated: bool = False,
    before_decision: Callable[[], None] | None = None,
    resume_restrictions: TurnRestrictions | None = None,
) -> tuple[AgentBot, ApprovalContinuation, ResponseTurnContext, asyncio.Queue[tuple[int, dict[str, object]]]]:
    bot, request, ctx = _approval_reply(runtime, model, mode, monkeypatch)
    target = runtime.target
    published = card_publication(bot)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    with tool_runtime_context(runtime), pytest.raises(ResponsePausedForApproval) as raised:
        await ai.ai_response(replace(ctx, show_tool_calls=False), runtime.runtime_paths, runtime.config)
    paused = _paused_with_committed_presentation(raised.value, show_tool_calls=False)
    assert paused.cli_call is None
    if resume_restrictions is not None:
        envelope = request.response_envelope
        request = replace(
            request,
            response_envelope=replace(envelope, origin=replace(envelope.origin, restrictions=resume_restrictions)),
        )
    if regenerated:
        principal = bot.journal_principal()
        previous = await seed_finished_reply(
            principal,
            "$goal-reply",
            sources=request.sources,
            room_id=request.room_id,
            thread_id=request.thread_id,
            entity_name="helper",
        )
        await principal.replies.stop(previous.reply_id, receipt_order=1, now_ns=time.time_ns())
        request = replace(request, edit_regeneration=True, existing_event_id="$goal-reply")
    async with response_span(runner, request, placeholder_event_id="$goal-reply", show_tool_calls=False):
        await runner.approvals.suspend_for_approval(
            paused,
            request=request,
            target=target,
            execution_identity=runtime.execution_identity,
            entity_kind="agent",
            history_scope=runner.deps.state_writer.history_scope(),
            show_tool_calls=False,
        )
    generation, card = published.get_nowait()
    assert card["tool_name"] == "start_goal"
    assert card["explicit_confirmation"] is True
    waiting = await bot.journal_principal().approvals.approval_continuation_for_source("$goal-source")
    assert waiting is not None
    assert waiting.generation == generation
    if before_decision is not None:
        before_decision()
    return bot, await _accept_published_call(bot, waiting, approved=approved), ctx, published


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["scheduled", "wildcard-approval", "denies-all", "inside-job"])
async def test_a_turn_without_goal_authority_refuses_without_a_card(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    card_publication: Callable[[AgentBot], asyncio.Queue[tuple[int, dict[str, object]]]],
    case: str,
) -> None:
    """The tool surface stays available without granting authority to propose a goal."""
    bot = await _streaming_bot(tmp_path)
    if case == "wildcard-approval":
        bot.config.tool_approval = ToolApprovalConfig(rules=[ApprovalRuleConfig(match="*", action="require_approval")])
    cards = card_publication(bot)
    model = ScriptedModel([calls(tool_call("start_goal", "proposal", goal="Check the deployment.")), answer("Done.")])
    install_model_providers(monkeypatch, {"default": model})
    request = _plain_request(_target())
    origin = request.response_envelope.origin
    if case in {"scheduled", "wildcard-approval"}:
        origin = message_origin(source_kind=SCHEDULED_SOURCE_KIND)
    elif case == "denies-all":
        origin = replace(origin, restrictions=DENY_ALL)
    request = replace(request, response_envelope=replace(request.response_envelope, origin=origin))
    runner = unwrap_extracted_collaborator(bot._response_runner)

    with job_control_context(JobControl()) if case == "inside-job" else nullcontext():
        assert await runner.generate_response(request) == Owned()
    first, second = model.requests
    assert "start_goal" in offered_tools(first)
    assert any(
        "This turn cannot start a goal. Continue without one." in m.get_content_string() for m in second.messages
    )
    assert cards.empty()
    assert await bot.journal_principal().goals.get(request.room_id, request.thread_id) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("interruption", ["shutdown", "stop", "crash", "stop-before-resume"])
async def test_interruption_before_goal_tool_runs_never_activates_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    interruption: str,
    card_publication: Callable[[AgentBot], asyncio.Queue[tuple[int, dict[str, object]]]],
) -> None:
    """A claim or a cancelled native resume is not a successful tool receipt."""
    runtime = _helper_runtime(tmp_path, tools=["calculator"])
    model = ScriptedModel([calls(tool_call("start_goal", "proposal", goal="Review the incident."))])
    bot, ready, ctx, _cards = await _publish_goal_proposal(runtime, model, "standard", monkeypatch, card_publication)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    principal = bot.journal_principal()
    store = create_session_storage("helper", runtime.config, runtime.runtime_paths, runtime.execution_identity)
    failure = ApprovalFailure(ApprovalFailureKind.SHUTDOWN)
    stopped = interruption in {"stop", "stop-before-resume"}

    async with resumed_approval(bot, ready) as claimed:
        handle = current_span()
        assert handle is not None

        async def stop_reply() -> None:
            applied = await principal.replies.stop(handle.reply_id, receipt_order=1, now_ns=time.time_ns())
            assert applied is not None
            await handle.runtime.committed(applied, handle)

        if interruption in {"shutdown", "stop"}:
            connecting = asyncio.Event()

            async def wait_for_connection(*_args: object) -> None:
                connecting.set()
                await asyncio.Future()

            with monkeypatch.context() as patches:
                patches.setattr("mindroom.agent_loop.run.connect_toolkits", wait_for_connection)
                request = runner.approvals.approval_response_request(claimed, target=runtime.target)
                task = asyncio.create_task(
                    runner.approvals._execute_claimed_approval(
                        claimed,
                        request=request,
                        target=runtime.target,
                        identity=runner.locked.build_lifecycle(request, response_kind="ai").identity,
                    ),
                )
                handle.register(task)
                try:
                    await asyncio.wait_for(connecting.wait(), timeout=3)
                finally:
                    if interruption == "stop":
                        await stop_reply()
                    else:
                        request_task_cancel(task, process_shutdown=True)
                    with pytest.raises(asyncio.CancelledError):
                        await task
            row = store.get_run(claimed.run_id)
            assert isinstance(row, RunRecord)
            assert row.status is (RunStatus.completed if stopped else RunStatus.cancelled)
            assert is_recovered_run(row) is stopped
            assert not row.requirements
        elif stopped:
            await stop_reply()
        current = await principal.approvals.approval_continuation(claimed.approval_id)
        assert current is not None
        await runner.approvals._release_to_replay(current, current.failure or failure)

    replay = recover_interrupted_turn(
        store,
        ready.session_id,
        HistoryScope(kind="agent", scope_id="helper"),
        set(ready.source_event_ids),
        natively=False,
        owner_run_invocation=ctx.goal_start_invocation,
    )
    assert replay.owner_run is None
    assert len(model.requests) == 1
    if stopped:
        reply = await principal.replies.for_event(ready.response_event_id)
        assert reply is not None
        assert reply.state is ReplyState.CANCELLED
        assert not await principal.is_pending("$goal-source")
    else:
        assert await principal.is_pending("$goal-source")


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize("no_tools", [False, True], ids=["new-cli-approval", "tool-free-recovery"])
async def test_minimal_native_goal_resume_respects_tool_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    card_publication: Callable[[AgentBot], asyncio.Queue[tuple[int, dict[str, object]]]],
    *,
    no_tools: bool,
) -> None:
    """A native card advances to a CLI approval only if the resumed turn still allows tools."""
    registry = TurnToolRegistry()
    runtime = _helper_runtime(tmp_path, cli_registry=registry, tools=["shell", "calculator"])
    runtime.config.tool_approval = ToolApprovalConfig(
        rules=[ApprovalRuleConfig(match="calculate", action="require_approval")],
    )

    async def shell(args: str, kill_after: int = 120, tail: int = 100) -> str:  # noqa: ARG001
        owner = shell_cli_owner(registry)
        queued = await owner.operation(
            window=cli_window(),
            operation=ToolCallOperation(
                operation="tools.call",
                call_id=uuid4(),
                toolkit="calculator",
                function="calculate",
                arguments={"action": "add", "a": 2, "b": 3},
            ),
        )
        assert (await settled_receipt(owner, queued["call_id"]))["status"] == "completed"
        return "Calculation confirmed."

    install_scripted_shell(monkeypatch, shell)
    follow_up = (
        [answer("The saved call did not run.")]
        if no_tools
        else [
            calls(tool_call("bash", "bash", command="verify")),
            calls(tool_call("complete_goal", "receipt", status="achieved")),
            answer("Done."),
        ]
    )
    model = ScriptedModel(
        [calls(tool_call("start_goal", "goal", goal="Check the total.")), *follow_up],
    )
    bot, ready, _ctx, cards = await _publish_goal_proposal(
        runtime,
        model,
        "minimal",
        monkeypatch,
        card_publication,
        resume_restrictions=TurnRestrictions(no_tools=True) if no_tools else None,
    )
    if no_tools:
        assert ready.cli_call is None
        assert ready.origin.restrictions.no_tools
        prepare_cli = AsyncMock(side_effect=AssertionError("A tool-free recovery must not prepare a catalog"))
        monkeypatch.setattr(ai, "minimal_attempt", prepare_cli)
        result = await _resume_claimed(bot, ready, runtime)

        assert isinstance(result.ending, Completed)
        assert result.final_visible_body == "The saved call did not run."
        store = create_session_storage("helper", runtime.config, runtime.runtime_paths, runtime.execution_identity)
        resumed = store.get_run(ready.run_id)
        assert resumed is not None
        assert is_draft_run(resumed)
        _, request = model.requests
        assert request.tool_choice == "none"
        assert request.tools == ()
        assert NO_TOOLS_DENIAL_MESSAGE in [
            message.get_content_string() for message in request.messages if message.role == "tool"
        ]
        prepare_cli.assert_not_called()
        assert cards.empty()
        return

    runner = unwrap_extracted_collaborator(bot._response_runner)
    parked = _observe_cli_approval_wait(monkeypatch)
    async with resumed_approval(bot, ready) as claimed:
        request = runner.approvals.approval_response_request(claimed, target=runtime.target)
        async with asyncio.TaskGroup() as group:
            task = group.create_task(
                runner.approvals._execute_claimed_approval(
                    claimed,
                    request=request,
                    target=runtime.target,
                    identity=runner.locked.build_lifecycle(request, response_kind="ai").identity,
                ),
            )
            generation, card = await asyncio.wait_for(cards.get(), timeout=4)
            await asyncio.wait_for(parked.wait(), timeout=4)
            assert generation == claimed.generation + 1
            assert card["tool_name"] == "calculate"
            assert card["continuation_id"] == claimed.approval_id
            waiting = await bot.journal_principal().approvals.approval_continuation(claimed.approval_id)
            assert waiting is not None
            assert waiting.cli_call is not None
            assert waiting.continuation_count == 1
            await _accept_published_call(bot, waiting)
            assert not runner.approvals.cli_waiters.wake(claimed.source_event_ids)
            result, resumed = await asyncio.wait_for(task, timeout=4)
    assert resumed.generation == ready.generation + 1
    assert isinstance(result.ending, Completed)
    assert result.final_visible_body == "Done."
    assert "complete_goal" in offered_tools(model.requests[2])


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
async def test_live_minimal_cli_approval_can_advance_to_native_goal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    card_publication: Callable[[AgentBot], asyncio.Queue[tuple[int, dict[str, object]]]],
) -> None:
    """Advance the same source claim, rather than inserting a second approval row."""
    registry = TurnToolRegistry()
    runtime = _helper_runtime(tmp_path, cli_registry=registry, tools=["shell", "calculator"])
    runtime.config.tool_approval = ToolApprovalConfig(
        rules=[ApprovalRuleConfig(match="calculate", action="require_approval")],
    )

    async def shell(args: str, kill_after: int = 120, tail: int = 100) -> str:  # noqa: ARG001
        owner = shell_cli_owner(registry)
        queued = await owner.operation(window=cli_window(), operation=_calculate())
        assert (await settled_receipt(owner, queued["call_id"]))["status"] == "completed"
        return "Calculation confirmed."

    install_scripted_shell(monkeypatch, shell)
    model = ScriptedModel(
        [
            calls(tool_call("bash", "bash", command="verify")),
            calls(tool_call("start_goal", "goal", goal="Check the total.")),
            calls(tool_call("complete_goal", "receipt", status="achieved")),
            answer("Done."),
        ],
    )
    bot, request, ctx = _approval_reply(runtime, model, "minimal", monkeypatch)
    cards = card_publication(bot)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    scope = runner.deps.state_writer.history_scope()
    approvals = bot.journal_principal().approvals

    async def run_live() -> FinalDeliveryOutcome:
        target = runtime.target
        async with response_span(runner, request, placeholder_event_id="$goal-reply", show_tool_calls=False):
            progress = TurnProgress()
            async with runner.approvals._cli_approval_handler_scope(
                request=request,
                progress=progress,
                history_scope=scope,
                target=target,
                execution_identity=runtime.execution_identity,
                show_tool_calls=False,
                settle_terminal=True,
                budget_fallback_from=None,
                routing_metadata=None,
            ) as handler:
                with (
                    tool_runtime_context(replace(runtime, cli_approval_handler=handler)),
                    pytest.raises(ResponsePausedForApproval) as raised,
                ):
                    await ai.ai_response(ctx, runtime.runtime_paths, runtime.config)
                assert raised.value.paused.cli_call is None
                outcome = await runner.approvals.suspend_for_approval(
                    raised.value.paused,
                    request=request,
                    target=target,
                    execution_identity=runtime.execution_identity,
                    entity_kind="agent",
                    history_scope=scope,
                    show_tool_calls=False,
                )
                progress.ending = outcome.ending
                return outcome

    parked = _observe_cli_approval_wait(monkeypatch)
    async with asyncio.TaskGroup() as group:
        live = group.create_task(run_live())
        generation, card = await asyncio.wait_for(cards.get(), timeout=5)
        await asyncio.wait_for(parked.wait(), timeout=5)
        assert card["tool_name"] == "calculate"
        waiting = await approvals.approval_continuation_for_source("$goal-source")
        assert waiting is not None
        assert waiting.cli_call is not None
        await _accept_published_call(bot, waiting)
        assert not runner.approvals.cli_waiters.wake(waiting.source_event_ids)
        next_generation, card = await asyncio.wait_for(cards.get(), timeout=5)
        assert card["tool_name"] == "start_goal"
        assert card["continuation_id"] == waiting.approval_id
        assert next_generation == generation + 1
        assert isinstance((await live).ending, AwaitingApproval)
    waiting_goal = await approvals.approval_continuation(waiting.approval_id)
    assert waiting_goal is not None
    assert waiting_goal.cli_call is None
    ready = await _accept_published_call(bot, waiting_goal)
    result = await _resume_claimed(bot, ready, runtime)
    assert result.final_visible_body == "Done."
    assert "complete_goal" in offered_tools(model.requests[2])


def _calculate() -> ToolCallOperation:
    return ToolCallOperation(
        operation="tools.call",
        call_id=uuid4(),
        toolkit="calculator",
        function="calculate",
        arguments={"action": "add", "a": 2, "b": 3},
    )


async def _resume_claimed(
    bot: AgentBot,
    ready: ApprovalContinuation,
    runtime: ToolRuntimeContext,
) -> FinalDeliveryOutcome:
    runner = unwrap_extracted_collaborator(bot._response_runner)
    async with resumed_approval(bot, ready) as claimed:
        request = runner.approvals.approval_response_request(claimed, target=runtime.target)
        result, _ = await runner.approvals._execute_claimed_approval(
            claimed,
            request=request,
            target=runtime.target,
            identity=runner.locked.build_lifecycle(request, response_kind="ai").identity,
        )
        return result


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
async def test_minimal_silent_turn_gets_quiet_delivery_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Minimal mode must still put the quiet guidance on the wire, outside its system prompt."""
    runtime = _helper_runtime(tmp_path, cli_registry=TurnToolRegistry(), tools=["shell"])
    model = ScriptedModel([answer("Found a change.")])
    bot, request, ctx = _approval_reply(runtime, model, "minimal", monkeypatch)
    paths = runtime.runtime_paths
    state_root = resolve_agent_storage("helper", runtime.config, paths, runtime.execution_identity).state_root
    set_agent_mode(paths, state_root, "helper", ctx.session_id, "minimal")
    runner = unwrap_extracted_collaborator(bot._response_runner)
    origin = message_origin(sender_id=runtime.requester_id, source_kind=SILENT_SCHEDULE_SOURCE_KIND)
    request = replace(
        request,
        correlation_id=runtime.correlation_id,
        response_envelope=replace(request.response_envelope, origin=origin),
    )

    assert await runner.generate_response(request) == Owned()
    [sent] = model.requests
    assert "bash" in offered_tools(sent)
    assert 'key="silent_schedule_delivery"' not in system_text(sent.messages)
    assert sum(m.get_content_string().count('key="silent_schedule_delivery"') for m in sent.messages) == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize("cache_policy", ["stable", "volatile"])
async def test_denied_minimal_goal_resume_enrichment_document(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    card_publication: Callable[[AgentBot], asyncio.Queue[tuple[int, dict[str, object]]]],
    cache_policy: Literal["stable", "volatile"],
) -> None:
    """The resumed Bash can read optional hook instructions; required ones are already inline."""
    registry = TurnToolRegistry()
    runtime = _helper_runtime(tmp_path, cli_registry=registry, tools=["shell"])
    marker = "The deployment log is in the workspace."
    required = "Report from the deployment log."
    command = "mindroom-agent context read enrichment"

    @hook(EVENT_SYSTEM_ENRICH)
    async def add_context(ctx: SystemEnrichContext) -> EnrichmentItem:
        ctx.add_instruction("deployment_log", marker, cache_policy=cache_policy)
        return EnrichmentItem(key="deployment_report", text=required, minimal_required=True)

    async def shell(args: str, kill_after: int = 120, tail: int = 100) -> str:  # noqa: ARG001
        assert args == command
        document = await shell_cli_owner(registry).operation(
            ContextReadOperation(operation="context.read", name="enrichment"),
            window=cli_window(),
        )
        return str(document["text"])

    install_scripted_shell(monkeypatch, shell)
    model = ScriptedModel(
        [
            calls(tool_call("start_goal", "goal", goal="Check the deployment.")),
            calls(tool_call("bash", "read", command=command)),
            answer("Continuing normally."),
        ],
    )
    bot, request, ctx = _approval_reply(runtime, model, "minimal", monkeypatch)
    hooks = bot.orchestrator.hook_registry_state
    hooks.registry = hooks.registry.with_callbacks((add_context,))
    paths = runtime.runtime_paths
    state_root = resolve_agent_storage("helper", runtime.config, paths, runtime.execution_identity).state_root
    set_agent_mode(paths, state_root, "helper", ctx.session_id, "minimal")
    cards = card_publication(bot)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    await runner.generate_response(replace(request, correlation_id=runtime.correlation_id))
    generation, card = cards.get_nowait()
    assert card["tool_name"] == "start_goal"
    waiting = await bot.journal_principal().approvals.approval_continuation_for_source("$goal-source")
    assert waiting is not None
    assert waiting.generation == generation
    ready = await _accept_published_call(bot, waiting, approved=False)
    result = await _resume_claimed(bot, ready, runtime)

    tool_results = "\n".join(m.get_content_string() for m in model.requests[-1].messages if m.role == "tool")
    assert marker in tool_results
    assert required not in tool_results
    assert sum(m.get_content_string().count(required) for m in model.requests[-1].messages) == 1
    assert all(marker not in system_text(sent.messages) for sent in model.requests)
    assert isinstance(result.ending, Completed)


@pytest.mark.asyncio
@pytest.mark.parametrize("approved", [False, True], ids=["resumed", "new-goal"])
async def test_volatile_hook_context_in_resumed_and_new_goal_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    card_publication: Callable[[AgentBot], asyncio.Queue[tuple[int, dict[str, object]]]],
    *,
    approved: bool,
) -> None:
    """Both an approved goal run and a resumed run keep the turn's original hook note once."""
    runtime = _helper_runtime(tmp_path, tools=["calculator"])
    model = ScriptedModel(
        [
            calls(tool_call("start_goal", "goal", goal="Check the deployment.")),
            *([calls(tool_call("complete_goal", "receipt", status="achieved"))] if approved else []),
            answer("Done."),
        ],
    )
    bot, request, _ctx = _approval_reply(runtime, model, "standard", monkeypatch)
    notes = iter(("Original hook note.", "Refreshed hook note."))

    @hook(EVENT_SYSTEM_ENRICH)
    async def add_context(ctx: SystemEnrichContext) -> None:
        ctx.add_instruction("goal_note", next(notes))

    hooks = bot.orchestrator.hook_registry_state
    hooks.registry = hooks.registry.with_callbacks((add_context,))
    cards = card_publication(bot)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    await runner.generate_response(replace(request, correlation_id=runtime.correlation_id))
    assert cards.get_nowait()[1]["tool_name"] == "start_goal"
    waiting = await bot.journal_principal().approvals.approval_continuation_for_source("$goal-source")
    assert waiting is not None
    ready = await _accept_published_call(bot, waiting, approved=approved)
    result = await _resume_claimed(bot, ready, runtime)

    assert isinstance(result.ending, Completed)
    assert len(model.requests) == (3 if approved else 2)
    for sent in model.requests:
        [context] = [message for message in sent.messages if 'key="goal_note"' in message.get_content_string()]
        assert context.is_turn_context
        assert context.get_content_string().count("Original hook note.") == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
async def test_reloaded_minimal_native_resume_reports_why_it_stopped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    card_publication: Callable[[AgentBot], asyncio.Queue[tuple[int, dict[str, object]]]],
) -> None:
    """A reload blocks the CLI call and ends the reply ahead of a model-switch control call."""
    registry = TurnToolRegistry()
    runtime = _helper_runtime(tmp_path, cli_registry=registry, tools=["shell", "calculator"])
    reloaded: list[Config] = []
    runtime = replace(runtime, config_provider=lambda: reloaded[-1] if reloaded else runtime.config)
    stopped: list[dict[str, object]] = []

    async def shell(args: str, kill_after: int = 120, tail: int = 100) -> str:  # noqa: ARG001
        owner = shell_cli_owner(registry)
        updated = runtime.config.model_copy(deep=True)
        updated.defaults.file_access = "unrestricted"
        reloaded.append(updated)
        queued = await owner.operation(window=cli_window(), operation=_calculate())
        stopped.append(await settled_receipt(owner, queued["call_id"]))
        owner.control_calls.append(
            ReportedCall(
                "switch",
                "thread_model",
                None,
                json.dumps(
                    {
                        "tool": "thread_model",
                        "action": "switch",
                        "status": "ok",
                        "when": "after-toolcall",
                        "model": "default",
                    },
                ),
            ),
        )
        return ""

    install_scripted_shell(monkeypatch, shell)
    model = ScriptedModel(
        [calls(tool_call("start_goal", "goal", goal="Check.")), calls(tool_call("bash", "bash", command="verify"))],
    )
    bot, ready, _ctx, _cards = await _publish_goal_proposal(
        runtime,
        model,
        "minimal",
        monkeypatch,
        card_publication,
        approved=False,
    )
    result = await _resume_claimed(bot, ready, runtime)
    assert result.final_visible_body == RELOAD_STOPPED
    assert len(model.requests) == 2
    [receipt] = stopped
    assert receipt["status"] == "failed"
    assert "did not run" in str(receipt["outcome"])


@pytest.mark.asyncio
async def test_toolless_matrix_reply_offers_no_functions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A standard reply with no configured tools sends no tool declarations."""
    runtime = _helper_runtime(tmp_path, include_default_tools=False, tools=[])
    model = ScriptedModel([answer("Tool-free reply.")])
    _bot, _request, ctx = _approval_reply(runtime, model, "standard", monkeypatch)
    assert ctx.goal_start_invocation is not None
    with tool_runtime_context(runtime):
        await ai.ai_response(ctx, runtime.runtime_paths, runtime.config)
    [request] = model.requests
    assert not request.tools


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
async def test_minimal_reply_fails_before_request_when_shell_is_removed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A conversation's pinned minimal mode still applies after the agent loses shell access."""
    runtime = _helper_runtime(tmp_path, cli_registry=TurnToolRegistry(), include_default_tools=False, tools=["shell"])
    model = ScriptedModel([])
    _bot, _request, ctx = _approval_reply(runtime, model, "standard", monkeypatch)
    paths, config = runtime.runtime_paths, runtime.config
    state_root = resolve_agent_storage("helper", config, paths, runtime.execution_identity).state_root
    set_agent_mode(paths, state_root, "helper", ctx.session_id, "minimal")
    runtime.config.agents["helper"].tools = []
    ctx = replace(ctx, agent_mode=resolve_agent_mode(paths, state_root, "helper", ctx.session_id))
    with tool_runtime_context(runtime):
        result = await ai.ai_response(ctx, paths, config)
    assert result.stop_reason == "error"
    assert "requires the agent's `run_shell_command` shell permission" in result.text
    assert not model.requests


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [1, 2])
async def test_goal_proposal_requires_budget_for_a_followup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    limit: int,
) -> None:
    """Both requests advertise start_goal, but only a turn with budget left may ask for approval."""
    runtime = _helper_runtime(tmp_path, tools=["calculator"], max_model_calls_per_turn=limit)
    model = ScriptedModel([calls(tool_call("start_goal", "proposal", goal="Check the deployment."))])
    _bot, _request, ctx = _approval_reply(runtime, model, "standard", monkeypatch)
    approval = pytest.raises(ResponsePausedForApproval) if limit == 2 else nullcontext()
    with tool_runtime_context(runtime), approval:
        result = await ai.ai_response(ctx, runtime.runtime_paths, runtime.config)
        assert result.completed is not None
        assert any(call.is_error and call.tool_name == "start_goal" for call in result.completed.tool_executions)
    [request] = model.requests
    assert "start_goal" in offered_tools(request)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("check_delivery", "limit"),
    [(True, "model-call"), (False, "model-call"), (True, "continuation")],
)
async def test_goal_approval_reports_model_budget_lowered_while_waiting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    card_publication: Callable[[AgentBot], asyncio.Queue[tuple[int, dict[str, object]]]],
    *,
    check_delivery: bool,
    limit: str,
) -> None:
    """A pending proposal can be accepted after a reload, even if no follow-up request is now allowed."""
    runtime = _helper_runtime(tmp_path, tools=["calculator"], max_model_calls_per_turn=2)
    model = ScriptedModel(
        [
            calls(tool_call("start_goal", "goal", goal="Check the totals."), content="I can check the totals."),
        ],
    )

    def lower_limit() -> None:
        if limit == "continuation":
            monkeypatch.setattr("mindroom.turn_continuation.TURN_CONTINUATION_LIMIT", 0)
        else:
            runtime.config.agents["helper"].max_model_calls_per_turn = 1

    bot, ready, _ctx, _cards = await _publish_goal_proposal(
        runtime,
        model,
        "standard",
        monkeypatch,
        card_publication,
        before_decision=lower_limit,
    )
    if check_delivery:
        result = await _resume_claimed(bot, ready, runtime)
        assert result.final_visible_body == (
            f"I can check the totals.\n\nGoal mode was approved, but this turn reached its {limit} limit."
        )
    else:
        runner = unwrap_extracted_collaborator(bot._response_runner)
        async with resumed_approval(bot, ready) as claimed:
            ending = await runner.approvals._run_claimed_approval_lifecycle(claimed, target=runtime.target)
        assert isinstance(ending, Completed)
        goal = await bot.journal_principal().goals.get(ready.room_id, ready.thread_id)
        assert goal
        assert (goal.status, goal.reason) == ("paused", "budget_limit")
    assert len(model.requests) == 1


@pytest.mark.asyncio
async def test_goal_offer_stays_unchanged_when_a_later_attempt_loses_proposal_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The final attempt after a model switch still offers the same schema but refuses a goal proposal."""
    runtime = _helper_runtime(tmp_path, tools=["thread_model"], max_model_calls_per_turn=2)
    model = ScriptedModel(
        [
            calls(tool_call("thread_model", "switch", action="switch", model_name="default", when="after-toolcall")),
            calls(tool_call("start_goal", "proposal", goal="Check the deployment.")),
        ],
    )
    _bot, _request, ctx = _approval_reply(runtime, model, "standard", monkeypatch)
    config, paths = runtime.config, runtime.runtime_paths
    with tool_runtime_context(runtime):
        runtime_model = turn_model(config, paths, "helper")
        build = ai.build_turn_agent(ctx, config, paths, runtime_model=runtime_model, provider=model)
        result = await ai.ai_response(replace(ctx, reusable_build=build, active_model_name="default"), paths, config)
    first, last = model.requests
    assert "start_goal" in offered_tools(first)
    assert first.tools == last.tools
    assert result.completed is not None
    [call] = result.completed.tool_executions
    assert call.tool_name == "start_goal"
    assert call.is_error


@pytest.mark.asyncio
async def test_goal_proposal_is_refused_at_the_continuation_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reaching the continuation limit keeps the schema but cannot authorize a goal."""
    runtime = _helper_runtime(tmp_path, tools=["calculator"])
    model = ScriptedModel([calls(tool_call("start_goal", "proposal", goal="Check.")), answer("Final reply.")])
    _bot, _request, ctx = _approval_reply(runtime, model, "standard", monkeypatch)
    with tool_runtime_context(runtime):
        await ai.ai_response(
            ctx,
            runtime.runtime_paths,
            runtime.config,
            resume=TurnResume(continuation_count=TURN_CONTINUATION_LIMIT),
        )
    [first, last] = model.requests
    assert "start_goal" in offered_tools(first)
    assert any("This turn cannot start a goal. Continue without one." in m.get_content_string() for m in last.messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("shutdown", [False, True])
async def test_native_goal_veto_does_not_activate_even_during_after_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    shutdown: bool,
    card_publication: Callable[[AgentBot], asyncio.Queue[tuple[int, dict[str, object]]]],
) -> None:
    """A real before-call veto cannot become a goal, even if shutdown interrupts reporting it."""
    runtime = _helper_runtime(tmp_path, tools=["calculator"])
    blocked = asyncio.Event()

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def veto(ctx: ToolBeforeCallContext) -> None:
        assert ctx.tool_name == "start_goal"
        ctx.decline("Goal mode blocked by policy.")

    @hook(EVENT_TOOL_AFTER_CALL, timeout_ms=10_000)
    async def after_veto(ctx: ToolAfterCallContext) -> None:
        assert ctx.tool_name == "start_goal"
        assert ctx.blocked
        blocked.set()
        if shutdown:
            await asyncio.Future()

    runtime = replace(
        runtime,
        hooks=replace(runtime.hooks, registry=runtime.hooks.registry.with_callbacks((veto, after_veto))),
    )
    model = ScriptedModel(
        [
            calls(tool_call("start_goal", "goal", goal="Check the deployment.")),
            *([] if shutdown else [answer("Continuing normally.")]),
        ],
    )
    bot, ready, ctx, _cards = await _publish_goal_proposal(runtime, model, "standard", monkeypatch, card_publication)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    store = create_session_storage("helper", runtime.config, runtime.runtime_paths, runtime.execution_identity)
    async with resumed_approval(bot, ready) as claimed:
        request = runner.approvals.approval_response_request(claimed, target=runtime.target)
        resume = runner.approvals._execute_claimed_approval(
            claimed,
            request=request,
            target=runtime.target,
            identity=runner.locked.build_lifecycle(request, response_kind="ai").identity,
        )
        if shutdown:
            task = asyncio.create_task(resume)
            try:
                await asyncio.wait_for(blocked.wait(), timeout=3)
            finally:
                request_task_cancel(task, process_shutdown=True)
                with pytest.raises(asyncio.CancelledError):
                    await task
            await runner.approvals._release_to_replay(claimed, ApprovalFailure(ApprovalFailureKind.SHUTDOWN))
            assert await bot.journal_principal().is_pending("$goal-source")
        else:
            result, _ = await resume
            assert result.final_visible_body == "Continuing normally."
            assert "complete_goal" not in offered_tools(model.requests[1])
        assert blocked.is_set()
    replay = recover_interrupted_turn(
        store,
        ready.session_id,
        HistoryScope(kind="agent", scope_id="helper"),
        set(ready.source_event_ids),
        natively=False,
        owner_run_invocation=ctx.goal_start_invocation,
    )
    assert replay.owner_run is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize("mode", ["standard", "minimal"])
@pytest.mark.parametrize("decision", ["approve", "deny", "restart"])
async def test_native_goal_proposal_resume(  # noqa: C901 - follow one reply across its proposal and later approval
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: Literal["standard", "minimal"],
    decision: str,
) -> None:
    """Explicit approval changes the same reply's tool surface; denial still has a working native wire."""
    registry = TurnToolRegistry()
    runtime = _helper_runtime(tmp_path, cli_registry=registry, tools=["shell", "calculator"])
    config, paths, identity = runtime.config, runtime.runtime_paths, runtime.execution_identity
    config.background_tool_jobs.enabled = False
    config.tool_approval = ToolApprovalConfig(rules=[ApprovalRuleConfig(match="calculate", action="require_approval")])
    objective = "Verify the deployment."
    shell_calls: list[str] = []
    later_approvals: list[str] = []
    calculation = {"action": "add", "a": 2, "b": 3}

    async def shell(args: str, kill_after: int = 120, tail: int = 100) -> str:  # noqa: ARG001
        shell_calls.append(args)
        return "Scripted shell result."

    install_scripted_shell(monkeypatch, shell)
    bash = (
        tool_call("bash", "shell", command="printf ready")
        if mode == "minimal"
        else tool_call(
            "run_shell_command",
            "shell",
            args="printf ready",
        )
    )
    steps = (
        [calls(bash), answer("Done.")]
        if decision == "deny"
        else [
            answer("Checking."),
            calls(bash),
            *(
                [calls(tool_call("calculate", "check", **calculation))]
                if decision == "approve" and mode == "standard"
                else []
            ),
            calls(tool_call("complete_goal", "receipt", status="achieved")),
            answer("Done."),
        ]
    )
    model = ScriptedModel([calls(tool_call("start_goal", "proposal", goal=f"  {objective}\n")), *steps])
    install_model_providers(monkeypatch, {"default": model})
    sources = ResponseSources(("$source",), ("$source",))
    ctx = replace(
        _turn_context(),
        prompt="Investigate this.",
        agent_mode=mode,
        supports_native_tool_approval=True,
        execution_identity=identity,
        goal_start_invocation=sources.delivery_id,
        matrix_run_metadata={MATRIX_SOURCE_EVENT_IDS_METADATA_KEY: list(sources.logical_source_event_ids)},
    )
    with tool_runtime_context(runtime), pytest.raises(ResponsePausedForApproval) as raised:
        await ai.ai_response(ctx, paths, config)
    paused = raised.value.paused
    assert paused.cli_call is None
    assert "start_goal" in offered_tools(model.requests[0])
    [tool] = paused.tools
    start_auto_approve(
        paths,
        room_id=ctx.room_id,
        thread_id=ctx.thread_id,
        requester_id=runtime.requester_id,
        duration=timedelta(minutes=5),
    )
    plan = await plan_approval_calls(
        ((tool, "helper"),),
        config=config,
        runtime_paths=paths,
        requester_id=runtime.requester_id,
        toolkit_owners=paused.toolkit_owners,
        room_id=ctx.room_id,
        thread_id=ctx.thread_id,
    )
    [call] = plan.calls
    assert plan.waiting_text
    assert call.decision is None
    assert call.human_approval_required is True
    assert timed_grant_operation(config, tool, call, runtime_paths=paths) is None
    end_auto_approve(paths, room_id=runtime.room_id, thread_id=ctx.thread_id, requester_id=runtime.requester_id)

    def approve_check(pause: PausedAttempt) -> ApprovalCall:
        [check] = pause.tools
        later_approvals.append(check.tool_name)
        assert check.tool_name == "calculate"
        assert check.requires_confirmation
        return ApprovalCall(
            check.tool_call_id,
            check.tool_name,
            "helper",
            call.expires_at_ns,
            decision=ApprovalDecision.APPROVED,
            human_approval_required=True,
            toolkit_name="calculator",
            arguments_digest=approval_arguments_digest(calculation),
        )

    continuation = approval_continuation(
        entity_name="helper",
        execution_identity=identity,
        requester_id=runtime.requester_id,
        room_id=ctx.room_id,
        thread_id=ctx.thread_id,
        session_id=paused.session_id,
        run_id=paused.run_id,
        request_body=ctx.prompt,
        sources=sources,
        calls=(call,),
        state="claimed",
        show_tool_calls=False,
    )
    execution = _approval_execution(tmp_path, runtime, monkeypatch, None)
    store = create_session_storage("helper", config, paths, identity)
    scope = HistoryScope(kind="agent", scope_id="helper")
    recover = functools.partial(
        recover_interrupted_turn,
        store,
        paused.session_id,
        scope,
        {"$source"},
        natively=False,
        owner_run_invocation=sources.delivery_id,
    )
    assert recover().owner_run is None
    decision_call = replace(call, decision=ApprovalDecision.DENIED if decision == "deny" else ApprovalDecision.APPROVED)
    continuation = replace(continuation, calls=(decision_call,))

    async def resume(current: ApprovalContinuation) -> CompletedApprovalRun | PausedAttempt:
        return await execution.continue_run(
            current,
            paused_answer=PausedAnswer(),
            tool_context=runtime,
            progress=None,
            system_enrichment_items=(),
            quiet=False,
        )

    if decision == "approve":
        wrong_toolkit = replace(decision_call, toolkit_name="shell")
        with pytest.raises(RuntimeError, match="toolkit"):
            await resume(replace(continuation, calls=(wrong_toolkit,)))
        assert len(model.requests) == 1
    if decision == "restart":
        tampered = replace(decision_call, arguments_digest="not-the-approved-goal")
        with pytest.raises(RuntimeError, match="no longer matches"):
            await resume(replace(continuation, calls=(tampered,)))
        assert recover().owner_run is None

        # Interrupt the next attempt before it can send a request, after the consent row was saved.
        def interrupt_followup(
            ctx: ResponseTurnContext,
            runtime_paths: RuntimePaths,
            config: Config,
            *,
            sinks: TurnSinks,
            resume: TurnResume,
        ) -> AsyncIterator[AIStreamChunk]:
            async def interrupt(run_id: str, _model_name: str) -> None:
                if run_id != paused.run_id:
                    raise asyncio.CancelledError

            return ai.stream_agent_response(
                ctx,
                runtime_paths,
                config,
                sinks=replace(sinks, on_attempt_start=interrupt),
                resume=resume,
            )

        with monkeypatch.context() as patches:
            patches.setattr(approval_execution, "stream_agent_response", interrupt_followup)
            with pytest.raises(asyncio.CancelledError):
                await resume(continuation)
        row = store.get_run(paused.run_id)
        assert isinstance(row, RunRecord)
        assert row.status is RunStatus.completed
        assert row.tools
        assert row.tools[0].is_error is False
        assert row.tools[0].stop_after_call
        owner = recover().owner_run
        assert owner == OwnerRun(OwnerRunOption.GOAL, sources.delivery_id, objective=objective)
        with tool_runtime_context(runtime):
            await ai.ai_response(replace(ctx, run_id=None, owner_run=owner), paths, config)
    else:
        result = await resume(continuation)
        if decision == "approve" and mode == "standard":
            assert isinstance(result, PausedAttempt)
            assert result.continuation_count == 1
            result = await execution.continue_run(
                replace(continuation, run_id=result.run_id, calls=(approve_check(result),), continuation_count=1),
                paused_answer=PausedAnswer(text=result.response_text),
                tool_context=runtime,
                progress=None,
                system_enrichment_items=(),
                quiet=False,
            )
        assert isinstance(result, CompletedApprovalRun)
        assert result.response_text.endswith("Done.")
    assert not model.turns
    assert shell_calls == ["printf ready"]
    assert later_approvals == (["calculate"] if decision == "approve" and mode == "standard" else [])
    after = model.requests[1:]
    assert all(("complete_goal" in offered_tools(request)) is (decision != "deny") for request in after)
    assert all(
        (any(objective in m.get_content_string() for m in request.messages if m.is_turn_context))
        is (decision != "deny")
        for request in after
    )
    if mode == "minimal":
        assert all(
            "bash" in offered_tools(request) and "run_shell_command" not in offered_tools(request) for request in after
        )
    owner = recover().owner_run
    if decision == "deny":
        assert owner is None
        row = store.get_run(paused.run_id)
        assert row is not None
        assert row.tools
        assert row.tools[0].is_error
        assert not row.tools[0].stop_after_call
    else:
        assert owner is not None
        assert owner.fulfilled
        assert owner.objective == objective
        assert GOAL_CONTINUATION_NOTICE_TEXT in "\n".join(m.get_content_string() for m in after[1].messages)
    if decision == "approve":
        final_run = store.list_runs(paused.session_id)[-1]
        link_response_event(store, paused.session_id, final_run.run_id, "$reply")
        session = store.load_session(paused.session_id)
        assert session is not None
        deleted = "$source" if mode == "standard" else "$reply"

        async def redacted(ids: tuple[str, ...]) -> dict[str, None]:
            return {deleted: None} if deleted in ids else {}

        assert await remove_history_of_redacted_events(store, session, redacted) == [deleted]
        assert store.get_run(paused.run_id) is None
        assert store.get_run(final_run.run_id) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("conflict", [False, True])
async def test_approved_start_is_bound_to_a_conversation_slot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    card_publication: Callable[[AgentBot], asyncio.Queue[tuple[int, dict[str, object]]]],
    *,
    conflict: bool,
) -> None:
    """An accepted card starts exactly its approved task, unless another start won the conversation."""
    runtime = _helper_runtime(tmp_path, cli_registry=TurnToolRegistry(), tools=["calculator"])
    model = ScriptedModel(
        [
            calls(tool_call("start_goal", "proposal", goal="Watch deployment")),
            calls(tool_call("wait_goal", "wait", reason="pending")),
            answer("Waiting."),
        ],
    )
    bot, ready, _, _ = await _publish_goal_proposal(
        runtime,
        model,
        "standard",
        monkeypatch,
        card_publication,
        regenerated=not conflict,
    )
    goals = bot.journal_principal().goals
    assert await goals.get(ready.room_id, ready.thread_id) is None
    if conflict:
        winner = await goals.start(
            ready.room_id,
            ready.thread_id,
            owner_entity="other",
            owner_entity_kind="agent",
            requester_id="@other:test",
            objective="another task",
            invocation="another",
            reply_id="other",
        )
        assert winner
        with pytest.raises(RuntimeError, match="another goal is already open"):
            await _resume_claimed(bot, ready, runtime)
        assert await goals.get(ready.room_id, ready.thread_id) == winner
        assert len(model.requests) == 1
        return
    result = await _resume_claimed(bot, ready, runtime)
    assert isinstance(result.ending, Completed)
    goal = await goals.get(ready.room_id, ready.thread_id)
    assert goal
    assert goal.status == "waiting"
    assert goal.owner_entity == ready.entity_name
    assert goal.requester_id == ready.requester_id
    assert goal.objective == "Watch deployment"
    assert goal.reason == "pending"
