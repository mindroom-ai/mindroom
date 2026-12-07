"""CLI approval recovery uses the existing claim and normal response driver."""

# ruff: noqa: ANN001, ANN002, ANN003, ANN202, ARG002, PLR0915

from __future__ import annotations

import asyncio
import functools
import json
import re
import time
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import nio
import pytest

from mindroom import agents, ai
from mindroom.agent_cli import cli_approval_recovery, response_owner
from mindroom.agent_cli.approval import CliApprovalCall
from mindroom.agent_cli.bash import minimal_bash_toolkit
from mindroom.agent_cli.checkpoint import BatchCheckpoint
from mindroom.agent_cli.delegation import advance_cli_delegation, approval_calls_for_cli_pause
from mindroom.agent_cli.events import emit_cli_suspension
from mindroom.agent_cli.lifetime import current_cli_lifetime
from mindroom.agent_cli.minimal_agent import prepare_minimal_catalog
from mindroom.agent_cli.protocol import ToolCallOperation
from mindroom.agent_cli.session import CONFIG_RELOAD_CALL, RELOAD_STOPPED, CliAuthenticationError, TurnToolRegistry
from mindroom.agent_cli.shell_access import agent_cli_shell_env
from mindroom.agent_cli.shell_contract import current_agent_cli_shell_env
from mindroom.agent_loop.spec import RunContext
from mindroom.agent_loop.tools import PlannedCall, dispatch_tool_calls
from mindroom.ai import stream_agent_response as ai_stream_agent_response
from mindroom.ai_run_metadata import with_prior_usage
from mindroom.approval import execution as approval_execution
from mindroom.approval import manager as approval_manager
from mindroom.approval import tool_owners as approval_tools
from mindroom.approval.auto_approve_windows import end_auto_approve, start_auto_approve
from mindroom.approval.receipt_readers import approval_receipt_context
from mindroom.approval.response import plan_approval_calls, require_ordered_pause_presentation, timed_grant_operation
from mindroom.cancellation import request_task_cancel
from mindroom.config.agent import AgentConfig
from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig
from mindroom.config.models import CompactionConfig, ModelConfig
from mindroom.constants import AI_RUN_METADATA_KEY, MATRIX_SOURCE_EVENT_IDS_METADATA_KEY
from mindroom.delegation.cost import SubagentCost
from mindroom.dispatch_source import ScheduledHistoryBudget
from mindroom.event_journal.approval_calls import ApprovalCall, ApprovalDecision, CallKey, approval_arguments_digest
from mindroom.event_journal.approval_continuations import ApprovalFailure
from mindroom.final_delivery import Completed
from mindroom.goal_mode import GOAL_CONTINUATION_NOTICE_TEXT, GOAL_INSTRUCTIONS
from mindroom.history.run_checkpoint import link_response_event, recover_interrupted_turn
from mindroom.history.storage import read_fold_basis, remove_history_of_redacted_events, update_pruned_tool_outputs
from mindroom.history.summary_message import compaction_summary_message, is_scope_summary, summary_follows
from mindroom.history.types import HistoryScope
from mindroom.hooks.decorators import hook
from mindroom.hooks.types import EVENT_TOOL_AFTER_CALL, EVENT_TOOL_BEFORE_CALL, EnrichmentItem
from mindroom.knowledge.read_protocol import SearchHit
from mindroom.knowledge.search import AgentKnowledge, KnowledgeSource, KnowledgeSourceDescription
from mindroom.llm.events import ToolCallOrigin
from mindroom.llm.media import Audio, Image
from mindroom.llm.message_meta import MessageMeta
from mindroom.llm.messages import Message, is_continuation_notice, system_text
from mindroom.llm.runs import RunRecord, RunRequirement, RunStatus, ToolExecution
from mindroom.llm.usage import RunMetrics, TokenCounts
from mindroom.matrix.users import AgentMatrixUser
from mindroom.media_inputs import MediaInputs
from mindroom.message_target import MessageTarget
from mindroom.owner_run_options import (
    OwnerRun,
    OwnerRunOption,
    owner_run_metadata,
    resolve_owner_run,
    restore_owner_run,
)
from mindroom.prompts import BACKGROUND_JOBS_FOLLOW_UP_PROMPT
from mindroom.reply_lifecycle import ApprovalFailureKind, ReplyState
from mindroom.reply_scope import current_span
from mindroom.response_sources import ResponseSources
from mindroom.response_turn import (
    CompletedApprovalRun,
    PausedAnswer,
    PausedAttempt,
    ResponsePausedForApproval,
    ResponseTurnContext,
    TurnResume,
    apply_exact_approval_decisions,
)
from mindroom.run_storage import RunStorage
from mindroom.session_storage.agent_storage import create_agent_state_storage, create_session_storage
from mindroom.session_storage.store import persist_to
from mindroom.session_storage.summary_rows import append_summary
from mindroom.session_storage.types import ConversationSession
from mindroom.tool_jobs.conversation_key import ConversationKey
from mindroom.tool_system.agent_tool_calls import PreparedAgentToolCatalog
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.context_scope import current_call, current_tool_call, get_tool_runtime_context
from mindroom.tool_system.events import CollectedStreamPresentation
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.tool_access import ToolKey
from mindroom.tool_system.tool_function import AdaptedToolkit, ToolGate, ToolOutcome, ToolValue
from mindroom.tool_system.toolkits import adapt_callable, adapt_toolkit
from mindroom.turn_origin import TurnIntent
from tests.access_schema_support import with_responder_access
from tests.approval_continuation_helpers import (
    RECEIPT_CALLS,
    RECEIPT_TEXT,
    approval_continuation,
    carries_approval_receipt,
    claim_continuation,
    receipts,
    resumed_approval,
)
from tests.bot_helpers import make_test_agent_bot
from tests.conftest import (
    TEST_PASSWORD,
    install_model_providers,
    install_runtime_journal_support,
    make_matrix_client_mock,
    message_origin,
    request_envelope,
    stored_session_state,
    unwrap_extracted_collaborator,
)
from tests.delegation_helpers import ScriptedAgents, default_delegation_executor
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call, usage
from tests.fakes.summary_model import summary_model
from tests.history_helpers import SummaryCalls, store_fold
from tests.identity_helpers import persist_entity_accounts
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
from tests.reply_span_helpers import response_span
from tests.response_attempt_helpers import install_direct_response_admission
from tests.response_runner_helpers import _bot, _plain_request
from tests.test_agent_cli_authority import _runtime_context, _turn_context
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.agent_loop.build import AgentBuild
    from mindroom.bot import AgentBot
    from mindroom.config.main import Config
    from mindroom.event_journal.approval_continuations import ApprovalContinuation
    from mindroom.hooks.context import ToolAfterCallContext, ToolBeforeCallContext
    from mindroom.session_storage.store import ConversationStore
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.turn_origin import TurnOrigin
    from tests.minimal_agent_fixtures import Step


def _job_follow_up_origin(runtime: ToolRuntimeContext) -> TurnOrigin:
    return replace(message_origin(sender_id=runtime.requester_id), intent=TurnIntent.JOB_FOLLOW_UP)


def _minimal_build(runtime: ToolRuntimeContext, **options) -> AgentBuild:
    """Build the helper as approval recovery rebuilds a minimal agent."""
    return agents.create_agent(
        "helper",
        runtime.config,
        runtime.runtime_paths,
        runtime.execution_identity,
        agent_mode="minimal",
        supports_native_tool_approval=True,
        **(
            {
                "knowledge": None,
                "model": turn_model(runtime.config, runtime.runtime_paths, "helper"),
                "plugins": config_plugins(runtime.config, runtime.runtime_paths),
            }
            | options
        ),
    )


def _with_toolkit(build: AgentBuild, toolkit: AdaptedToolkit) -> AgentBuild:
    """Return ``build`` also offering ``toolkit``, each of its functions authored under its name."""
    authored = replace(
        toolkit,
        functions=tuple(
            replace(function, toolkit=toolkit.name, registered_toolkit=toolkit.name) for function in toolkit.functions
        ),
    )
    return replace(build, spec=replace(build.spec, toolkits=(*build.spec.toolkits, authored)))


def _saved(store: ConversationStore, session_id: str, record: RunRecord) -> tuple[RunRecord, ConversationSession]:
    """Store ``record`` as the run an approval paused in, and return it with its session as recovery reads them."""
    store.save_run(
        ConversationSession(session_id=session_id, kind="agent", owner_id="helper"),
        record,
        record_usage=False,
    )
    session = store.load_session(session_id)
    persisted = store.get_run(record.run_id)
    assert session is not None
    assert isinstance(persisted, RunRecord)
    return persisted, session


def _helper_runtime(tmp_path: Path, *, cli_registry: TurnToolRegistry | None = None, **helper) -> ToolRuntimeContext:
    runtime = _runtime_context(tmp_path, cli_registry=cli_registry)
    runtime.config.agents["helper"] = AgentConfig(display_name="Helper", memory_backend="file", **helper)
    runtime.config.administrators = [runtime.requester_id]
    return runtime


@pytest.mark.asyncio
async def test_approval_tool_restore_requires_current_tool_search_assignment(tmp_path: Path) -> None:
    """A saved approval owned by the search toolkit restores only while deferred tools remain assigned."""
    runtime = _runtime_context(tmp_path)
    runtime.config.agents["helper"] = AgentConfig(
        display_name="Helper",
        tools=["shell", {"sleep": {"defer": True}}],
    )
    call = ApprovalCall("search", "tool_search", "helper", 100, toolkit_name="dynamic_tools")
    identity = runtime.execution_identity
    required = await approval_tools.required_approval_tool_names(
        "helper",
        (call,),
        config=runtime.config,
        runtime_paths=runtime.runtime_paths,
        tools=config_plugins(runtime.config, runtime.runtime_paths).tools,
        execution_identity=identity,
        delegation_depth=0,
    )
    assert required == ("dynamic_tools",)
    runtime.config.agents["helper"].tools = ["shell"]
    with pytest.raises(RuntimeError, match="no longer permitted"):
        await approval_tools.required_approval_tool_names(
            "helper",
            (call,),
            config=runtime.config,
            runtime_paths=runtime.runtime_paths,
            tools=config_plugins(runtime.config, runtime.runtime_paths).tools,
            execution_identity=identity,
            delegation_depth=0,
        )


class _Index:
    """A published index whose every search is recorded and answered with one chunk."""

    def __init__(self, searches: list[str]) -> None:
        self.searches = searches

    async def asearch(self, query: str, *, limit: int) -> list[SearchHit]:
        self.searches.append(query)
        return [SearchHit(content="saved generated memory")]


def _knowledge(searches: list[str]) -> AgentKnowledge:
    description = KnowledgeSourceDescription(base_id="notes", description="Saved notes")
    return AgentKnowledge(sources=(KnowledgeSource(description=description, index=_Index(searches)),))


def _approval_execution(tmp_path: Path, runtime: ToolRuntimeContext, monkeypatch, knowledge: AgentKnowledge | None):
    runner = unwrap_extracted_collaborator(_bot(tmp_path / "runner")._response_runner)
    execution = replace(
        runner.approvals._approval_execution,
        config=lambda: runtime.config,
        runtime_paths=runtime.runtime_paths,
    )
    monkeypatch.setattr(
        execution.knowledge_access,
        "resolve_for_agent_async",
        AsyncMock(return_value=SimpleNamespace(knowledge=knowledge)),
    )
    return execution


async def _accept_published_call(bot: AgentBot, waiting: ApprovalContinuation) -> ApprovalContinuation:
    approvals = bot.journal_principal().approvals
    [call] = waiting.calls
    accepted = await approvals.resolve_approval_call(
        CallKey(waiting.approval_id, waiting.generation, call.tool_call_id),
        requested_status="approved",
        reason=None,
    )
    assert accepted.continuation_ready
    ready = await approvals.approval_continuation(waiting.approval_id)
    assert ready is not None
    assert ready.state == "ready"
    return ready


async def _publish_goal_proposal(
    runtime: ToolRuntimeContext,
    model: ScriptedModel,
    mode: Literal["standard", "minimal"],
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[AgentBot, ApprovalContinuation, ResponseTurnContext, asyncio.Queue[tuple[int, dict[str, object]]]]:
    """Set up a real reply and journal; fake only the approval-card transport."""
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
    monkeypatch.setattr(type(runner.deps.tool_runtime), "build_turn_context", Mock(return_value=runtime))
    monkeypatch.setattr(runner.locked, "request_remains_authorized", AsyncMock(return_value=True))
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
    with tool_runtime_context(runtime), pytest.raises(ResponsePausedForApproval) as raised:
        await ai.ai_response(ctx, paths, config)
    paused = raised.value.paused
    assert paused.cli_call is None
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
    waiting = await approvals.approval_continuation_for_source(source)
    assert waiting is not None
    assert waiting.generation == generation
    return bot, await _accept_published_call(bot, waiting), ctx, published


@pytest.mark.asyncio
@pytest.mark.parametrize("interruption", ["shutdown", "stop", "crash", "stop-before-resume"])
async def test_interruption_before_goal_tool_runs_never_activates_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    interruption: str,
) -> None:
    """A claim or a cancelled native resume is not a successful tool receipt."""
    runtime = _helper_runtime(tmp_path)
    model = ScriptedModel([calls(tool_call("start_goal", "proposal", goal="Review the incident."))])
    bot, ready, ctx, _cards = await _publish_goal_proposal(runtime, model, "standard", monkeypatch)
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
            assert row.status is RunStatus.cancelled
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
async def test_minimal_native_goal_resume_publishes_next_cli_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bash advances a claimed native card through real publication, decision, and in-place CLI claim."""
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
    model = ScriptedModel(
        [
            calls(tool_call("start_goal", "goal", goal="Check the total.")),
            calls(tool_call("bash", "bash", command="verify")),
            calls(tool_call("complete_goal", "receipt")),
            answer("Done."),
        ],
    )
    bot, ready, _ctx, cards = await _publish_goal_proposal(runtime, model, "minimal", monkeypatch)
    runner = unwrap_extracted_collaborator(bot._response_runner)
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
@pytest.mark.parametrize("shutdown", [False, True])
async def test_native_goal_veto_does_not_activate_even_during_after_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    shutdown: bool,
) -> None:
    """A real before-call veto cannot become a goal, even if shutdown interrupts reporting it."""
    runtime = _helper_runtime(tmp_path)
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
    bot, ready, ctx, _cards = await _publish_goal_proposal(runtime, model, "standard", monkeypatch)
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
        if decision == "approve" and mode == "minimal":
            owner = shell_cli_owner(registry)
            pending = await owner.operation(
                window=cli_window(),
                operation=ToolCallOperation(
                    operation="tools.call",
                    call_id=uuid4(),
                    toolkit="calculator",
                    function="calculate",
                    arguments=calculation,
                ),
            )
            assert (await settled_receipt(owner, pending["call_id"]))["status"] == "completed"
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
            calls(tool_call("complete_goal", "receipt")),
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

    async def approve_cli(pause: PausedAttempt) -> tuple[RunRequirement, ...]:
        assert pause.cli_call is not None
        return tuple(apply_exact_approval_decisions(pause.requirements, (approve_check(pause),)))

    runtime = replace(runtime, cli_approval_handler=approve_cli)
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
            tool_trace_collector=[],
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
        # Interrupt the handoff to the next attempt, after the native receipt and owner state have been saved.
        with monkeypatch.context() as patches:
            patches.setattr(
                approval_execution,
                "_stream_continuation_turn",
                AsyncMock(side_effect=asyncio.CancelledError),
            )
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
                tool_trace_collector=[],
                progress=None,
                system_enrichment_items=(),
                quiet=False,
            )
        assert isinstance(result, CompletedApprovalRun)
        assert result.response_text.endswith("Done.")
    assert not model.turns
    assert shell_calls == ["printf ready"]
    assert later_approvals == (["calculate"] if decision == "approve" else [])
    after = model.requests[1:]
    assert all(("complete_goal" in offered_tools(request)) is (decision != "deny") for request in after)
    assert all((objective in system_text(request.messages)) is (decision != "deny") for request in after)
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
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize(
    ("continuation_count", "prompt_state"),
    [(2, "ordinary"), (2, "unfolded"), (2, "folded"), (2, "restarted"), (4, "ordinary")],
)
async def test_recovered_model_switch_call_retains_response_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    continuation_count: int,
    prompt_state: Literal["ordinary", "unfolded", "folded", "restarted"],
) -> None:
    """Recovery preserves knowledge, cancellation registration and the remaining budget.

    The follow-up turn, built afresh after the switch, sends the approval receipt the runner binds and the resume's
    system enrichment.
    """
    runtime = _helper_runtime(tmp_path, cli_registry=TurnToolRegistry(), tools=["shell", "thread_model"])
    persist_entity_accounts(runtime.config, runtime.runtime_paths)
    identity = runtime.execution_identity
    knowledge = _knowledge([])
    builds = []
    real_create = agents.create_agent

    def build(*args, **kwargs):
        built = real_create(*args, **kwargs)
        builds.append(built)
        return built

    monkeypatch.setattr(approval_execution, "create_agent", build)
    monkeypatch.setattr(ai, "create_agent", build)
    model = ScriptedModel([answer("Recovered with knowledge.")])
    install_model_providers(monkeypatch, {"default": model})
    resumed_counts = []
    real_shell_env = agent_cli_shell_env

    def shell_env(config, runtime_paths, agent_name, token, *, headless_base_url=None):
        # The resumed response issues its grant with the remaining continuation budget.
        lifetime = current_cli_lifetime()
        assert lifetime is not None
        resumed_counts.append(lifetime.continuation_count)
        return real_shell_env(config, runtime_paths, agent_name, token, headless_base_url=headless_base_url)

    monkeypatch.setattr(response_owner, "agent_cli_shell_env", shell_env)
    store = create_session_storage("helper", runtime.config, runtime.runtime_paths, identity)
    prompt = {
        "ordinary": "Keep this model and answer using knowledge",
        "unfolded": BACKGROUND_JOBS_FOLLOW_UP_PROMPT,
        "folded": BACKGROUND_JOBS_FOLLOW_UP_PROMPT,
        "restarted": "[SYSTEM NOTICE - INTERRUPTED TURN RESUMED] Continue from the compacted history.",
    }[prompt_state]
    _saved(
        store,
        runtime.session_id,
        RunRecord(
            run_id="saved-run",
            session_id=runtime.session_id,
            agent_id="helper",
            status=RunStatus.cancelled,
            metadata={"agent_mode": "minimal"},
            messages=[
                compaction_summary_message("Job was already collected.", run_local=True)
                if prompt_state == "folded"
                else Message(
                    role="user",
                    content=prompt,
                    meta=MessageMeta(runtime_event="wake" if prompt_state == "unfolded" else None),
                ),
            ],
        ),
    )
    switch_arguments = {"action": "switch", "model_name": "default", "when": "after-toolcall"}
    requirement = RunRequirement(
        ToolExecution(
            tool_call_id="switch",
            tool_name="thread_model",
            tool_args=switch_arguments,
            requires_confirmation=True,
        ),
    )
    continuation = approval_continuation(
        correlation_id=runtime.correlation_id,
        run_id="saved-run",
        session_id=runtime.session_id,
        entity_name="helper",
        room_id=runtime.room_id,
        thread_id=runtime.thread_id,
        requester_id=runtime.requester_id,
        sources=ResponseSources((runtime.reply_to_event_id,), (runtime.reply_to_event_id,)),
        state="claimed",
        request_body=prompt,
        origin=_job_follow_up_origin(runtime)
        if prompt_state in {"folded", "unfolded"}
        else message_origin(sender_id=runtime.requester_id),
        continuation_count=continuation_count,
        calls=(
            ApprovalCall(
                "switch",
                "thread_model",
                "helper",
                100,
                decision=ApprovalDecision.APPROVED,
                toolkit_name="thread_model",
                arguments_digest=approval_arguments_digest(switch_arguments),
            ),
        ),
        cli_call={
            "kind": "agent_cli",
            "toolkit": "thread_model",
            "function": "thread_model",
            "call_id": "switch",
            "parent_bash_call_id": "interrupted-bash",
            "arguments": switch_arguments,
            "pending_calls": [requirement.tool_execution.to_dict()],
            "delegation_depth": 2,
        },
    )
    execution = _approval_execution(tmp_path, runtime, monkeypatch, knowledge)
    run_ids = []
    stream_agent_response = ai_stream_agent_response
    monkeypatch.setattr(
        approval_execution,
        "stream_agent_response",
        lambda *args, sinks, **kwargs: stream_agent_response(
            *args,
            sinks=replace(sinks, on_attempt_start=lambda run_id, _model_name: run_ids.append(run_id)),
            **kwargs,
        ),
    )
    instruction = EnrichmentItem(key="plugin", text="Answer in one sentence.", minimal_required=True)
    with approval_receipt_context(RECEIPT_CALLS, run_id=continuation.run_id):
        result = await execution.continue_run(
            continuation,
            paused_answer=PausedAnswer(),
            tool_context=runtime,
            tool_trace_collector=[],
            quiet=False,
            progress=None,
            system_enrichment_items=(instruction,),
        )
    if continuation_count == 4:
        assert "Model switching did not produce a final answer" in result.response_text
        assert model.requests == []
        assert run_ids == []
    else:
        assert "Recovered with knowledge." in result.response_text
        assert len(model.requests) == 1
        assert carries_approval_receipt(model.requests[0])
        contents = [message.get_content_string() for message in model.requests[0].messages]
        assert any(BACKGROUND_JOBS_FOLLOW_UP_PROMPT in text for text in contents) == (prompt_state == "unfolded")
        if prompt_state == "unfolded":
            assert any(m.meta.runtime_event == "wake" for m in model.requests[0].messages if not m.from_history)
        if prompt_state == "restarted":
            assert any(prompt in text and "MODEL SWITCH TOOL CALL COMPLETED" in text for text in contents)
        assert instruction.text in system_text(model.requests[0].messages)
        assert len(builds) == 2
        # The fresh minimal turn is built with the knowledge the recovery resolved.
        assert [source.description for source in builds[-1].surface.knowledge_sources] == ["Saved notes"]
        assert resumed_counts == [3]
        assert len(run_ids) == 1
        assert run_ids[0] != "saved-run"
    assert all(built.surface.mode == "minimal" for built in builds)


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
async def test_a_recovered_call_s_follow_up_publishes_the_usage_its_turn_spent_before_the_pause(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The follow-up turn of a call recovered after a restart publishes the attempts its turn spent before the pause.

    The checkpointed run's record carries that usage, as the turn stored it on the run, such as a model switch the
    turn continued.
    """
    runtime = _helper_runtime(tmp_path, cli_registry=TurnToolRegistry(), tools=["shell", "thread_model"])
    persist_entity_accounts(runtime.config, runtime.runtime_paths)
    identity = runtime.execution_identity
    install_model_providers(monkeypatch, {"default": ScriptedModel([answer("Recovered.", usage(30, 3))])})
    store = create_session_storage("helper", runtime.config, runtime.runtime_paths, identity)
    spent = RunMetrics(tokens=TokenCounts(input_tokens=100, output_tokens=5))
    _saved(
        store,
        runtime.session_id,
        RunRecord(
            run_id="saved-run",
            session_id=runtime.session_id,
            agent_id="helper",
            status=RunStatus.cancelled,
            metadata=with_prior_usage({"agent_mode": "minimal"}, {"run-1": spent}),
            messages=[Message(role="user", content="Switch, then answer")],
        ),
    )
    switch_arguments = {"action": "switch", "model_name": "default", "when": "after-toolcall"}
    requirement = RunRequirement(
        ToolExecution(
            tool_call_id="switch",
            tool_name="thread_model",
            tool_args=switch_arguments,
            requires_confirmation=True,
        ),
    )
    continuation = approval_continuation(
        correlation_id=runtime.correlation_id,
        run_id="saved-run",
        session_id=runtime.session_id,
        entity_name="helper",
        room_id=runtime.room_id,
        thread_id=runtime.thread_id,
        requester_id=runtime.requester_id,
        sources=ResponseSources((runtime.reply_to_event_id,), (runtime.reply_to_event_id,)),
        state="claimed",
        request_body="Switch, then answer",
        calls=(
            ApprovalCall(
                "switch",
                "thread_model",
                "helper",
                100,
                decision=ApprovalDecision.APPROVED,
                toolkit_name="thread_model",
                arguments_digest=approval_arguments_digest(switch_arguments),
            ),
        ),
        cli_call={
            "kind": "agent_cli",
            "toolkit": "thread_model",
            "function": "thread_model",
            "call_id": "switch",
            "parent_bash_call_id": "interrupted-bash",
            "arguments": switch_arguments,
            "pending_calls": [requirement.tool_execution.to_dict()],
            "delegation_depth": 0,
        },
    )
    execution = _approval_execution(tmp_path, runtime, monkeypatch, _knowledge([]))

    with approval_receipt_context(RECEIPT_CALLS, run_id=continuation.run_id):
        result = await execution.continue_run(
            continuation,
            paused_answer=PausedAnswer(),
            tool_context=runtime,
            tool_trace_collector=[],
            quiet=False,
            progress=None,
            system_enrichment_items=(),
        )

    assert isinstance(result, CompletedApprovalRun)
    assert "Recovered." in result.response_text
    published = result.metadata_content[AI_RUN_METADATA_KEY]["usage"]
    assert (published["input_tokens"], published["output_tokens"]) == (130, 8)


@pytest.mark.asyncio
@pytest.mark.parametrize("named_build", [True, False], ids=["named", "unnamed"])
async def test_a_reusable_build_only_serves_its_own_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    named_build: bool,
) -> None:
    """The first attempt uses the supplied build, but a later model switch builds and invokes the new provider."""
    runtime = _helper_runtime(tmp_path, tools=["thread_model"])
    config, paths = runtime.config, runtime.runtime_paths
    config.models["alternate"] = ModelConfig(provider="openai", id="alternate-model")
    switch = tool_call("thread_model", "switch", action="switch", model_name="alternate", when="after-toolcall")
    default = ScriptedModel([calls(switch), answer("Wrong provider after switching.")])
    alternate = ScriptedModel([answer("Switched provider.")])
    install_model_providers(monkeypatch, {"default": default, "alternate": alternate})
    build = agents.create_agent(
        "helper",
        config,
        paths,
        runtime.execution_identity,
        model=turn_model(config, paths, "helper"),
        plugins=config_plugins(config, paths),
        knowledge=None,
    )
    if not named_build:
        build = replace(build, model_name=None)
    built_models: list[str] = []

    def create_agent(*args, **kwargs):
        built_models.append(kwargs["model"].model_name)
        return agents.create_agent(*args, **kwargs)

    monkeypatch.setattr(ai, "create_agent", create_agent)
    turn = replace(
        _turn_context(),
        execution_identity=runtime.execution_identity,
        active_model_name="default",
        prompt="Switch models, then answer.",
        reusable_build=build,
        show_tool_calls=False,
    )
    with tool_runtime_context(runtime):
        result = await ai.ai_response(turn, paths, config)

    assert result.text == "Switched provider."
    assert built_models == ["alternate"]
    assert len(default.requests) == len(alternate.requests) == 1


def _actions(
    name: str,
    entrypoint,
    *,
    requires_confirmation: bool = False,
    stop_after_tool_call: bool = False,
) -> AdaptedToolkit:
    adapted = replace(
        adapt_callable(entrypoint),
        name=name,
        gate=ToolGate.CONFIRM if requires_confirmation else None,
        stop_after_call=stop_after_tool_call,
    )
    return AdaptedToolkit(name="actions", functions=(adapted,), instructions=None)


# A decision the requester took on a call, as (approved, the reason given, the note the call is denied with).
APPROVED = (True, None, None)
DENIED = (False, "Denied", "Denied")
DENIED_WITHOUT_A_REASON = (False, None, "Not approved by requester")


@pytest.mark.asyncio
@pytest.mark.parametrize(("approved", "reason", "denial"), [APPROVED, DENIED, DENIED_WITHOUT_A_REASON])
@pytest.mark.parametrize("control", [None, "after-toolcall", "next-turn", "invalid"])
async def test_restart_resolves_hidden_call_and_never_replays_parent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    approved: bool,
    reason: str | None,
    denial: str | None,
    control: str | None,
) -> None:
    """Real prepared execution keeps arguments, while normal response gets an honest notice."""
    effects = []
    control_result = json.dumps(
        {
            "tool": "thread_model",
            "action": "switch",
            "status": "error" if control == "invalid" else "ok",
            "model": "new-model",
            "when": control,
        },
    )

    def action(value: str) -> str:
        call = current_tool_call()
        assert call is not None
        assert call.context.metadata == {"source": "original"}
        effects.append(value)
        return control_result if control else "action result: " + "x" * 600

    name = "thread_model" if control else "action"
    runtime = _helper_runtime(tmp_path, tools=["shell"])
    persist_entity_accounts(runtime.config, runtime.runtime_paths)
    build = _with_toolkit(
        _minimal_build(runtime),
        _actions(name, action, requires_confirmation=True, stop_after_tool_call=bool(control)),
    )
    has_folded_wake = Mock(return_value=True)
    monkeypatch.setattr("mindroom.history.run_checkpoint.has_folded_wake", has_folded_wake)
    store = create_agent_state_storage("helper", tmp_path)
    persisted, session = _saved(
        store,
        "session",
        RunRecord(
            run_id="run",
            session_id="session",
            agent_id="helper",
            status=RunStatus.cancelled,
            metadata={"source": "original"},
            messages=[
                Message(
                    role="assistant",
                    tool_calls=[
                        {
                            "id": "bash-parent",
                            "type": "function",
                            "function": {"name": "bash", "arguments": '{"command":"never replay"}'},
                        },
                        {
                            "id": "bash-sibling",
                            "type": "function",
                            "function": {"name": "bash", "arguments": '{"command":"also interrupted"}'},
                        },
                    ],
                    provider_data={"signature": "kept"},
                ),
            ],
        ),
    )
    requirement = RunRequirement(
        ToolExecution(
            tool_call_id="hidden",
            tool_name=name,
            tool_args={"value": "exact\nargument"},
            requires_confirmation=True,
        ),
    )
    continuation = approval_continuation(
        run_id="run",
        session_id="session",
        entity_name="helper",
        room_id=runtime.room_id,
        requester_id=runtime.requester_id,
        response_event_id="$response",
        request_body="Hello",
        state="claimed",
        calls=(
            ApprovalCall(
                "hidden",
                name,
                "helper",
                100,
                decision=ApprovalDecision.APPROVED if approved else ApprovalDecision.DENIED,
                reason=reason,
                toolkit_name="actions",
                arguments_digest=approval_arguments_digest({"value": "exact\nargument"}),
            ),
        ),
        cli_call={
            "kind": "agent_cli",
            "delegation_depth": 0,
            "toolkit": "actions",
            "function": name,
            "arguments": {"value": "exact\nargument"},
            "call_id": "hidden",
            "parent_bash_call_id": "bash-parent",
            "pending_calls": [requirement.tool_execution.to_dict()],
        },
    )

    presentation = CollectedStreamPresentation(show_tool_calls=True, track_hidden_tools=True)
    presentation.start_tool(
        requirement.tool_execution.call,
        origin=ToolCallOrigin("bash-parent", "actions"),
    )
    published = []

    async def publish(chunk) -> None:
        published.append(chunk)

    async def authorize(binding) -> None:
        assert binding.key.function == name

    with tool_runtime_context(runtime):
        follow_up = await cli_approval_recovery.continue_cli_approval(
            build,
            continuation,
            CliApprovalCall.from_dict(continuation.cli_call),
            persisted,
            RunStorage(store, session, None),
            paused_answer=PausedAnswer(text=presentation.final_text(), tool_trace=tuple(presentation.tool_trace)),
            runtime_context=runtime,
            tool_trace_collector=[],
            refresh_scheduler=None,
            authorize=authorize,
            progress=publish,
        )
    assert isinstance(follow_up, cli_approval_recovery.CliFollowUpTurn)
    assert follow_up.ctx.prompt_meta.runtime_event is None
    # The turn after the recovered call answers the event its tools answer, which a routed turn's source is not.
    assert follow_up.ctx.reply_to_event_id == runtime.reply_to_event_id != continuation.source_event_ids[0]
    if control == "after-toolcall" and approved:
        assert follow_up.reusable_build is None
        assert follow_up.ctx.active_model_name == "new-model"
        assert "SYSTEM NOTICE" in follow_up.prompt
        assert continuation.request_body in follow_up.prompt
    else:
        # Any other call's result reaches the follow-up turn on its build through the recovery notice below.
        assert follow_up.reusable_build is build
        assert follow_up.prompt == continuation.request_body
    has_folded_wake.assert_not_called()
    trace = follow_up.presentation.tool_trace
    assert len(trace) == 1
    assert trace[0].type == "tool_call_completed"
    assert trace[0].tool_call_id == "hidden"
    assert trace[0].parent_bash_call_id == "bash-parent"
    assert trace[0].toolkit_name == "actions"
    # The turn's completed tools keep where the recovered call ran as well.
    [completed] = follow_up.presentation.tool_tracker.completed_tools
    assert (completed.tool_call_id, completed.parent_bash_call_id, completed.toolkit_name) == (
        "hidden",
        "bash-parent",
        "actions",
    )
    assert "⏳" not in follow_up.presentation.final_text()
    if not approved:
        assert trace[0].result_preview == denial
    else:
        # The hidden call's own start and completion reach the continued reply live.
        assert published[-1].tool_trace[0].type == "tool_call_completed"
    assert effects == (["exact\nargument"] if approved else [])
    notice = follow_up.ctx.transient_enrichment_items[0].text
    assert "interrupted" in notice
    assert ((control_result if control else "action result") if approved else denial) in notice
    saved = store.get_run("run")
    assert saved is not None
    assert saved.metadata["mindroom_replay_state"] == "interrupted"
    assert all(not message.tool_calls for message in saved.messages)
    assert saved.messages[0].role == "user"
    assert saved.messages[0].content == continuation.request_body
    replayed = saved.messages[-1].get_content_string()
    assert "turn stopped before completion" in replayed
    # Later turns see the recovered call whole, as the tool got and returned it.
    outcome, result_kind = ("finished", "output") if approved else ("failed", "error")
    recovered = (control_result if control else "action result: " + "x" * 600) if approved else denial
    arguments = json.dumps({"value": "exact\nargument"})
    assert (
        f"- The `{name}` tool {outcome} with input {arguments} and {result_kind} {json.dumps(recovered)}." in replayed
    )


@pytest.mark.asyncio
async def test_a_later_save_of_the_recovered_session_keeps_the_state_the_recovered_call_wrote(tmp_path: Path) -> None:
    """The recovered call changes the session's own state, so a later run save of that session stores it too."""

    def action(value: str) -> str:
        call = current_call()
        assert call is not None
        context = get_tool_runtime_context()
        assert context is not None
        call.session_state["model"] = context.active_model_name
        call.session_state["recovered"] = value
        return "action result"

    runtime = _helper_runtime(tmp_path, tools=["shell"])
    persist_entity_accounts(runtime.config, runtime.runtime_paths)
    build = _with_toolkit(_minimal_build(runtime), _actions("action", action, requires_confirmation=True))
    store = create_agent_state_storage("helper", tmp_path)
    persisted, session = _saved(
        store,
        "session",
        RunRecord(
            run_id="run",
            session_id="session",
            agent_id="helper",
            status=RunStatus.cancelled,
            messages=[
                Message(
                    role="assistant",
                    tool_calls=[
                        {
                            "id": "bash-parent",
                            "type": "function",
                            "function": {"name": "bash", "arguments": '{"command":"never replay"}'},
                        },
                    ],
                ),
            ],
        ),
    )
    requirement = RunRequirement(
        ToolExecution(tool_call_id="hidden", tool_name="action", tool_args={"value": "v"}, requires_confirmation=True),
    )
    continuation = approval_continuation(
        run_id="run",
        session_id="session",
        entity_name="helper",
        room_id=runtime.room_id,
        requester_id=runtime.requester_id,
        response_event_id="$response",
        state="claimed",
        runtime_model_name=None,
        calls=(
            ApprovalCall(
                "hidden",
                "action",
                "helper",
                100,
                decision=ApprovalDecision.APPROVED,
                toolkit_name="actions",
                arguments_digest=approval_arguments_digest({"value": "v"}),
            ),
        ),
        cli_call={
            "kind": "agent_cli",
            "delegation_depth": 0,
            "toolkit": "actions",
            "function": "action",
            "arguments": {"value": "v"},
            "call_id": "hidden",
            "parent_bash_call_id": "bash-parent",
            "pending_calls": [requirement.tool_execution.to_dict()],
        },
    )

    async def authorize(binding) -> None:
        assert binding.key.function == "action"

    with tool_runtime_context(runtime):
        follow_up = await cli_approval_recovery.continue_cli_approval(
            build,
            continuation,
            CliApprovalCall.from_dict(continuation.cli_call),
            persisted,
            RunStorage(store, session, None),
            paused_answer=PausedAnswer(text="", tool_trace=()),
            runtime_context=runtime,
            tool_trace_collector=[],
            refresh_scheduler=None,
            authorize=authorize,
            progress=None,
        )
    assert isinstance(follow_up, cli_approval_recovery.CliFollowUpTurn)

    await persist_to(store, session)(RunRecord(run_id="later", session_id="session", agent_id="helper"))

    assert (stored_session_state(store, "session"), follow_up.ctx.active_model_name) == (
        {"recovered": "v", "model": "default"},
        "default",
    )


def _outer_bash_approval(arguments: dict[str, object]) -> RunRequirement:
    """Return the waiting approval of the outer Bash's own shell command."""
    return RunRequirement(
        ToolExecution(
            tool_call_id="bash",
            tool_name="run_shell_command",
            tool_args=arguments,
            requires_confirmation=True,
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("approved", "reason", "denial"), [APPROVED, DENIED, DENIED_WITHOUT_A_REASON])
async def test_restart_settles_outer_bash_approval_without_running_it(
    tmp_path: Path,
    approved: bool,
    reason: str | None,
    denial: str | None,
) -> None:
    """A shell approval rule on the outer Bash recovers as an honest notice, never a replay."""
    runtime = _helper_runtime(tmp_path, tools=["shell"])
    persist_entity_accounts(runtime.config, runtime.runtime_paths)
    build = _minimal_build(runtime)
    store = create_agent_state_storage("helper", tmp_path)
    marker = tmp_path / "ran"
    arguments = {"command": f"touch {marker}"}
    requirement = _outer_bash_approval(arguments)
    persisted, session = _saved(
        store,
        "session",
        RunRecord(run_id="run", session_id="session", agent_id="helper", status=RunStatus.cancelled),
    )
    presentation = CollectedStreamPresentation(show_tool_calls=True, track_hidden_tools=True)
    presentation.start_tool(requirement.tool_execution.call, origin=ToolCallOrigin("bash", "shell"))
    continuation = approval_continuation(
        run_id="run",
        session_id="session",
        entity_name="helper",
        room_id=runtime.room_id,
        requester_id=runtime.requester_id,
        response_event_id="$response",
        state="claimed",
        calls=(
            ApprovalCall(
                "bash",
                "run_shell_command",
                "helper",
                100,
                decision=ApprovalDecision.APPROVED if approved else ApprovalDecision.DENIED,
                reason=reason,
                toolkit_name="shell",
                arguments_digest=approval_arguments_digest(arguments),
            ),
        ),
        cli_call=CliApprovalCall(
            toolkit="shell",
            function="run_shell_command",
            arguments=arguments,
            call_id="bash",
            parent_bash_call_id="bash",
            requirements=(requirement,),
            delegation_depth=0,
        ).to_dict(),
    )
    with tool_runtime_context(runtime):
        follow_up = await cli_approval_recovery.continue_cli_approval(
            build,
            continuation,
            CliApprovalCall.from_dict(continuation.cli_call),
            persisted,
            RunStorage(store, session, None),
            paused_answer=PausedAnswer(text=presentation.final_text(), tool_trace=tuple(presentation.tool_trace)),
            runtime_context=runtime,
            tool_trace_collector=[],
            refresh_scheduler=None,
            authorize=AsyncMock(),
            progress=None,
        )
    assert isinstance(follow_up, cli_approval_recovery.CliFollowUpTurn)
    trace = follow_up.presentation.tool_trace
    assert [(entry.tool_call_id, entry.type) for entry in trace] == [("bash", "tool_call_completed")]
    assert not marker.exists()
    assert ("saved command was not resumed" if approved else denial) in follow_up.ctx.transient_enrichment_items[0].text


@pytest.mark.asyncio
async def test_a_recovered_approval_keeps_the_thread_messages_its_paused_turn_read(tmp_path: Path) -> None:
    """The saved record keeps what others posted before the agent was addressed, which the paused run marked seen.

    It keeps them before the prompt, as the paused run sent them, and no other message the paused request held.
    """
    runtime = _helper_runtime(tmp_path, tools=["shell"])
    persist_entity_accounts(runtime.config, runtime.runtime_paths)
    build = _minimal_build(runtime)
    store = create_agent_state_storage("helper", tmp_path)
    arguments = {"command": "touch never"}
    requirement = _outer_bash_approval(arguments)
    earlier = Message(
        role="user",
        content='<msg event_id="$alice" from="@alice:localhost"><![CDATA[The deploy key is in vault slot 7.]]></msg>',
    )
    bash_call = {"id": "bash", "type": "function", "function": {"name": "bash", "arguments": json.dumps(arguments)}}
    persisted, session = _saved(
        store,
        "session",
        RunRecord(
            run_id="run",
            session_id="session",
            agent_id="helper",
            status=RunStatus.cancelled,
            metadata={
                "requester_id": runtime.requester_id,
                "matrix_event_id": "$source",
                "matrix_seen_event_ids": ["$source", "$alice"],
            },
            messages=[
                earlier,
                Message(role="user", content="Current message:\nHello"),
                Message(role="user", content="Jobs: none.", is_turn_context=True),
                Message(role="assistant", tool_calls=[bash_call]),
            ],
        ),
    )
    presentation = CollectedStreamPresentation(show_tool_calls=True, track_hidden_tools=True)
    presentation.start_tool(requirement.tool_execution.call, origin=ToolCallOrigin("bash", "shell"))
    continuation = approval_continuation(
        run_id="run",
        session_id="session",
        entity_name="helper",
        room_id=runtime.room_id,
        requester_id=runtime.requester_id,
        response_event_id="$response",
        state="claimed",
        request_body="Hello",
        calls=(
            ApprovalCall(
                "bash",
                "run_shell_command",
                "helper",
                100,
                decision=ApprovalDecision.DENIED,
                reason="Denied",
                toolkit_name="shell",
                arguments_digest=approval_arguments_digest(arguments),
            ),
        ),
        cli_call=CliApprovalCall(
            toolkit="shell",
            function="run_shell_command",
            arguments=arguments,
            call_id="bash",
            parent_bash_call_id="bash",
            requirements=(requirement,),
            delegation_depth=0,
        ).to_dict(),
    )

    with tool_runtime_context(runtime):
        await cli_approval_recovery.continue_cli_approval(
            build,
            continuation,
            CliApprovalCall.from_dict(continuation.cli_call),
            persisted,
            RunStorage(store, session, None),
            paused_answer=PausedAnswer(text=presentation.final_text(), tool_trace=tuple(presentation.tool_trace)),
            runtime_context=runtime,
            tool_trace_collector=[],
            refresh_scheduler=None,
            authorize=AsyncMock(),
            progress=None,
        )

    saved = store.get_run("run")
    assert saved is not None
    context, prompt, answer = [(message.id, message.get_content_string()) for message in saved.messages]
    assert context == (earlier.id, earlier.content)
    assert prompt[1] == f'<msg event_id="$source" from="{runtime.requester_id}"><![CDATA[Hello]]></msg>'
    assert "turn stopped before completion" in answer[1]


@pytest.mark.asyncio
async def test_a_recovered_approval_saves_no_tool_call_its_fold_already_summarized(tmp_path: Path) -> None:
    """The paused reply's trace still lists the folded shell call and its nested tool; the saved record does not."""
    runtime = _helper_runtime(tmp_path, tools=["shell"])
    persist_entity_accounts(runtime.config, runtime.runtime_paths)
    build = _minimal_build(runtime)
    store = create_agent_state_storage("helper", tmp_path)
    folded = ToolExecution(
        tool_call_id="folded-bash",
        tool_name="run_shell_command",
        tool_args={"command": "echo folded"},
        result="folded shell output",
        is_error=False,
    )
    nested = ToolExecution(
        tool_call_id="nested-call",
        tool_name="read_file",
        tool_args={"path": "notes.md"},
        result="nested tool output",
        is_error=False,
    )
    # A fold took the earlier shell call's result out of the run's replay view, and its summary holds it.
    store_fold(store, "session", HistoryScope(kind="agent", scope_id="helper"), "run", tool_call_ids=["folded-bash"])
    arguments = {"command": "touch never"}
    requirement = _outer_bash_approval(arguments)
    persisted, session = _saved(
        store,
        "session",
        RunRecord(
            run_id="run",
            session_id="session",
            agent_id="helper",
            status=RunStatus.cancelled,
            tools=[folded],
            messages=[compaction_summary_message("Job was already collected.", run_local=True)],
        ),
    )
    presentation = CollectedStreamPresentation(show_tool_calls=True, track_hidden_tools=True)
    for execution, parent in ((folded, None), (nested, "folded-bash")):
        origin = ToolCallOrigin(parent, "shell")
        presentation.start_tool(execution.call, origin=origin)
        presentation.complete_tool(execution.call, origin=origin)
    presentation.start_tool(requirement.tool_execution.call, origin=ToolCallOrigin("bash", "shell"))
    continuation = approval_continuation(
        run_id="run",
        session_id="session",
        entity_name="helper",
        room_id=runtime.room_id,
        requester_id=runtime.requester_id,
        response_event_id="$response",
        request_body=BACKGROUND_JOBS_FOLLOW_UP_PROMPT,
        origin=_job_follow_up_origin(runtime),
        state="claimed",
        calls=(
            ApprovalCall(
                "bash",
                "run_shell_command",
                "helper",
                100,
                decision=ApprovalDecision.DENIED,
                reason="Denied",
                toolkit_name="shell",
                arguments_digest=approval_arguments_digest(arguments),
            ),
        ),
        cli_call=CliApprovalCall(
            toolkit="shell",
            function="run_shell_command",
            arguments=arguments,
            call_id="bash",
            parent_bash_call_id="bash",
            requirements=(requirement,),
            delegation_depth=0,
        ).to_dict(),
    )

    with tool_runtime_context(runtime):
        follow_up = await cli_approval_recovery.continue_cli_approval(
            build,
            continuation,
            CliApprovalCall.from_dict(continuation.cli_call),
            persisted,
            RunStorage(store, session, None),
            paused_answer=PausedAnswer(text=presentation.final_text(), tool_trace=tuple(presentation.tool_trace)),
            runtime_context=runtime,
            tool_trace_collector=[],
            refresh_scheduler=None,
            authorize=AsyncMock(),
            progress=None,
        )

    stored = store.load_session("session")
    assert stored is not None
    saved = "\n".join(
        message.get_content_string() for run in stored.runs if run.run_id == "run" for message in run.messages
    )
    # The denied call is recorded, and no folded result returns beside the summary that holds it.
    assert "Denied" in saved
    assert "folded shell output" not in saved
    assert "nested tool output" not in saved
    assert BACKGROUND_JOBS_FOLLOW_UP_PROMPT not in saved
    assert isinstance(follow_up, cli_approval_recovery.CliFollowUpTurn)
    assert follow_up.prompt.startswith("[SYSTEM NOTICE - CLI APPROVAL RECOVERY]")
    assert BACKGROUND_JOBS_FOLLOW_UP_PROMPT not in follow_up.prompt


@pytest.mark.asyncio
async def test_recovered_hidden_delegation_keeps_a_new_anchor_for_a_reused_call_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reused call ID gets a new anchor and each approval fills its own slot with its own result."""
    runtime = _helper_runtime(tmp_path, tools=["shell"], delegate_to=["code"])
    config, paths = runtime.config, runtime.runtime_paths
    config.memory.backend = "none"
    config.agents["code"] = AgentConfig(display_name="Code", delegate_to=["writer"])
    config.agents["writer"] = AgentConfig(display_name="Writer")
    for agent in ("code", "writer"):
        with_responder_access(config, agent, users=[runtime.requester_id])
    config.tool_approval = ToolApprovalConfig(
        rules=[ApprovalRuleConfig(match="run_subagent", agents="code", action="require_approval")],
    )
    persist_entity_accounts(config, paths)
    code = ScriptedModel(
        [
            calls(tool_call("run_subagent", "same-id", task="First report", agent_name="writer")),
            calls(tool_call("run_subagent", "same-id", task="Second report", agent_name="writer")),
            answer("Code done"),
        ],
    )
    writer = ScriptedModel([answer("First written")])
    ScriptedAgents({"helper": ScriptedModel([]), "code": code, "writer": writer}).install(monkeypatch)
    executor = default_delegation_executor()
    build = _minimal_build(runtime, delegation_executor=executor)
    store = create_session_storage("helper", config, paths, runtime.execution_identity)
    record, session = _saved(
        store,
        runtime.session_id,
        RunRecord(run_id="saved-run", session_id=runtime.session_id, agent_id="helper", status=RunStatus.cancelled),
    )
    storage = RunStorage(store, session, None)
    requirement = RunRequirement(
        ToolExecution(
            tool_call_id="hidden",
            tool_name="run_subagent",
            tool_args={"agent_name": "code", "task": "Write reports"},
            external_execution_required=True,
        ),
    )
    with tool_runtime_context(runtime):
        catalog = await prepare_minimal_catalog(
            build,
            run=RunContext(run_id=record.run_id, user_id=runtime.requester_id, session=session),
            storage=storage,
            delegation_depth=0,
            record=record,
        )
        try:
            paused = await advance_cli_delegation(
                await catalog.bind(ToolKey("delegate", "run_subagent")),
                requirement,
                parent_bash_call_id="bash-parent",
                delegation_depth=0,
                refresh_scheduler=None,
                approval_calls=None,
                on_event=lambda _event: None,
                run_child=ai.run_delegated_child_response,
            )
        finally:
            await catalog.close()

    async def recover(
        pause: PausedAttempt,
        paused_answer: PausedAnswer,
        *,
        approved: bool,
    ) -> CompletedApprovalRun | PausedAttempt | cli_approval_recovery.CliFollowUpTurn:
        assert pause.cli_call is not None
        [tool] = pause.tools
        continuation = approval_continuation(
            approval_id=f"approval-{tool.pause_id}",
            run_id=record.run_id,
            session_id=session.session_id,
            entity_name="helper",
            room_id=runtime.room_id,
            thread_id=runtime.thread_id,
            requester_id=runtime.requester_id,
            state="claimed",
            show_tool_calls=True,
            calls=approval_calls_for_cli_pause(pause, "helper", [RunRequirement(replace(tool, confirmed=approved))]),
            cli_call=pause.cli_call,
        )
        saved = store.get_run(record.run_id)
        assert isinstance(saved, RunRecord)
        with tool_runtime_context(runtime):
            return await cli_approval_recovery.continue_cli_approval(
                build,
                continuation,
                CliApprovalCall.from_dict(pause.cli_call),
                saved,
                storage,
                paused_answer=paused_answer,
                runtime_context=runtime,
                tool_trace_collector=[],
                refresh_scheduler=None,
                authorize=AsyncMock(),
                progress=None,
                run_child=ai.run_delegated_child_response,
            )

    assert isinstance(paused, PausedAttempt)
    [first] = paused.tools
    presentation = CollectedStreamPresentation(show_tool_calls=True)
    presentation.start_tool(first.call, origin=ToolCallOrigin("bash-parent", "delegate"))
    recovered = await recover(
        paused,
        PausedAnswer(text=presentation.final_text(), tool_trace=tuple(presentation.tool_trace)),
        approved=True,
    )

    assert isinstance(recovered, PausedAttempt)
    [second] = recovered.tools
    assert first.tool_call_id == second.tool_call_id
    assert first.pause_id is not None
    assert second.pause_id is not None
    assert first.pause_id != second.pause_id
    assert [(entry.tool_call_id, entry.type) for entry in recovered.tool_trace] == [
        (first.tool_call_id, "tool_call_completed"),
        (second.tool_call_id, "tool_call_started"),
    ]
    require_ordered_pause_presentation(recovered, show_tool_calls=True)

    continued = await recover(
        recovered,
        PausedAnswer(text=recovered.response_text, tool_trace=recovered.tool_trace),
        approved=False,
    )

    assert isinstance(continued, cli_approval_recovery.CliFollowUpTurn)
    completed_trace = continued.presentation.tool_trace
    assert [(entry.tool_call_id, entry.type) for entry in completed_trace] == [
        (first.tool_call_id, "tool_call_completed"),
        (second.tool_call_id, "tool_call_completed"),
    ]
    written, denied = completed_trace
    assert written.result_preview is not None
    assert written.result_preview.startswith("First written")
    assert written.is_error is False
    assert (denied.result_preview, denied.is_error) == ("Delegation denied by requester; child was not executed.", True)
    assert len(writer.requests) == 1


async def _checkpointed_batch(
    runtime: ToolRuntimeContext,
    store: ConversationStore,
    sibling_image: Image,
    *,
    goal: Literal["active", "completed"] | None = None,
) -> tuple[RunRecord, ConversationSession]:
    """Checkpoint the waiting Bash with a finished Bash sibling and optionally a native goal receipt."""
    owner = None
    if goal is not None:
        assert runtime.reply_to_event_id is not None
        owner = OwnerRun(OwnerRunOption.GOAL, runtime.reply_to_event_id)
    session = ConversationSession(session_id=runtime.session_id, kind="agent", owner_id="helper")
    record = RunRecord(
        run_id="saved-run",
        session_id=runtime.session_id,
        agent_id="helper",
        status=RunStatus.running,
        metadata=owner_run_metadata({"agent_mode": "minimal"}, owner),
    )
    catalog = PreparedAgentToolCatalog(
        run=RunContext(
            run_id="saved-run",
            user_id=runtime.requester_id,
            session=session,
        ),
        authority=runtime,
        store=store,
        middleware=(),
        max_tool_calls_per_turn=None,
    )
    checkpoint = BatchCheckpoint(catalog)
    batch = [("call_completed", "completed sibling"), ("old-bash", "never replay outer")]
    assistant = Message(
        role="assistant",
        tool_calls=[
            {"id": call_id, "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": c})}}
            for call_id, c in batch
        ],
    )
    [bash] = minimal_bash_toolkit().functions
    planned = [
        PlannedCall(
            function=bash,
            execution=ToolExecution(tool_call_id=call_id, tool_name="bash", tool_args={"command": command}),
        )
        for call_id, command in batch
    ]
    completion = None
    if goal == "completed":
        [offer] = resolve_owner_run(owner).owner_tool_offers
        [function] = offer.project().functions
        completion = PlannedCall(function=function, execution=function.planned_execution("goal-receipt", {}))
        assert assistant.tool_calls is not None
        assistant.tool_calls.append(tool_call("complete_goal", "goal-receipt"))
        planned.append(completion)
    state = checkpoint_loop_state([assistant], catalog.run, record)
    await checkpoint.capture(state, planned)
    checkpoint.complete("call_completed", ToolOutcome(content="completed sibling result", images=(sibling_image,)))
    completed_receipt = None
    if completion is not None:
        [(_, result)] = [item async for item in dispatch_tool_calls([completion], run=catalog.run, middleware=())]
        assert isinstance(result, Message)
        assert (result.role, result.tool_call_error) == ("tool", False)
        completed_receipt = result
    await checkpoint.persist_approval("old-bash")
    persisted = store.get_run("saved-run")
    saved_session = store.load_session(runtime.session_id)
    assert isinstance(persisted, RunRecord)
    assert saved_session is not None
    assert restore_owner_run(persisted) == (replace(owner, fulfilled=goal == "completed") if owner else None)
    if completed_receipt is not None:
        receipt = next(message for message in persisted.messages if message.tool_call_id == "goal-receipt")
        assert receipt.to_dict() == completed_receipt.to_dict()
    return persisted, saved_session


@pytest.mark.asyncio
async def test_bash_approval_checkpoint_keeps_finished_direct_sibling_and_its_result(tmp_path: Path) -> None:
    """A direct call's exact result is already recoverable while its Bash sibling waits."""
    runtime = _helper_runtime(tmp_path)
    store = create_agent_state_storage("helper", tmp_path)
    session = ConversationSession(session_id=runtime.session_id, kind="agent", owner_id="helper")
    catalog = PreparedAgentToolCatalog(
        run=RunContext(run_id="siblings", user_id=runtime.requester_id, session=session),
        authority=runtime,
        store=store,
        middleware=(),
        max_tool_calls_per_turn=None,
    )
    checkpoint = BatchCheckpoint(catalog)
    image = Image(id="image", content=b"sibling media", mime_type="image/png")

    def lookup() -> ToolValue:
        """Return one direct result with media."""
        return ToolValue(content="finished direct result", images=(image,))

    [bash] = minimal_bash_toolkit().functions
    direct = PlannedCall(
        function=adapt_callable(lookup),
        execution=ToolExecution(tool_call_id="direct", tool_name="lookup"),
    )
    waiting = PlannedCall(function=bash, execution=ToolExecution(tool_call_id="shell", tool_name="bash"))
    record = RunRecord(
        run_id="siblings",
        session_id=session.session_id,
        agent_id="helper",
        tools=[direct.execution, waiting.execution],
    )
    assistant = Message(role="assistant", tool_calls=[tool_call("lookup", "direct"), tool_call("bash", "shell")])
    await checkpoint.capture(checkpoint_loop_state([assistant], catalog.run, record), [direct, waiting])
    [(_, result)] = [item async for item in dispatch_tool_calls([direct], run=catalog.run, middleware=())]
    await checkpoint.persist_approval("shell")

    saved = store.get_run(record.run_id)
    assert isinstance(saved, RunRecord)
    assert [(tool.tool_call_id, tool.result, tool.is_error) for tool in saved.tools or ()] == [
        ("direct", "finished direct result", False),
        ("shell", None, None),
    ]
    assert isinstance(result, Message)
    assert saved.messages[-1].to_dict() == result.to_dict()
    assert saved.messages[-1].images == [image]


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize(
    ("shell", "missing_shell_function", "nested", "preset", "goal"),
    [(shell, missing, None, False, None) for shell in (False, True) for missing in (None, "run_shell_command")]
    + [(True, None, nested, False, None) for nested in ("media", "approval", "suspend", "reload", "saved_stop")]
    + [(True, None, None, True, None)]
    + [(False, None, None, False, goal) for goal in ("active", "completed")],
)
async def test_minimal_recovery_keeps_mode_media_and_uses_fresh_shell_grant(  # noqa: C901 - checkpoint through real resumed provider
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shell: bool,
    missing_shell_function: str | None,
    nested: str | None,
    preset: bool,
    goal: Literal["active", "completed"] | None,
) -> None:
    """An approved saved call keeps its exact owner, and its old Bash stays interrupted.

    The follow-up turn reads the approval receipt the runner binds after its input and keeps it for its later
    requests. A shell that ``openclaw_compat`` brings in is approved under the preset and still runs as the agent's
    shell.
    """
    registry = TurnToolRegistry()
    runtime = _helper_runtime(tmp_path, cli_registry=registry, tools=["openclaw_compat"] if preset else ["shell"])
    runtime = replace(runtime, storage_path=tmp_path / "attachments")
    persist_entity_accounts(runtime.config, runtime.runtime_paths)
    effects = []
    shell_tokens = []
    reloaded: list[Config] = []

    async def run_shell_command(args: str, kill_after: int = 120, tail: int = 100) -> str:  # noqa: ARG001
        assert args in {"exact approved shell", "later model shell"}
        effects.append(args)
        token = current_agent_cli_shell_env().token
        if token not in shell_tokens:
            shell_tokens.append(token)
        if nested == "reload":
            # The config reloads while the recovered command runs, before its CLI call.
            updated = runtime.config.model_copy(deep=True)
            updated.defaults.file_access = "unrestricted"
            reloaded.append(updated)
        if nested:
            owner = shell_cli_owner(registry)
            queued = await owner.operation(
                window=cli_window(),
                operation=ToolCallOperation(
                    operation="tools.call",
                    call_id=uuid4(),
                    toolkit="media",
                    function="media",
                    arguments={"value": "nested media"},
                ),
            )
            async with asyncio.timeout(5):
                receipt = await settled_receipt(owner, queued["call_id"])
            if nested not in {"suspend", "reload"}:
                assert receipt["status"] == "completed"
        return "fresh shell result"

    def assert_fresh_grant_revoked() -> None:
        # The recovery's Bash ran with its own grant, which ended with the recovery.
        assert len(shell_tokens) == 1
        with pytest.raises(CliAuthenticationError):
            registry.resolve("Bearer " + shell_tokens[0], now_ns=time.time_ns())

    install_scripted_shell(monkeypatch, run_shell_command)
    sibling_image = Image(url="https://example.test/completed-sibling.png")
    image = Image(content=b"saved-image", mime_type="image/png")
    audio = Audio(content=b"saved-audio", mime_type="audio/wav")

    def media(value: str) -> ToolValue:
        effects.append(value)
        return ToolValue(
            content="media result",
            images=(Image(content=image.content, mime_type=image.mime_type),),
            audios=(Audio(content=audio.content, mime_type=audio.mime_type),),
        )

    media_toolkit = adapt_toolkit(Toolkit(name="media", tools=[media]))
    if nested in {"approval", "suspend"}:
        media_toolkit = replace(
            media_toolkit,
            functions=tuple(replace(fn, gate=ToolGate.CONFIRM) for fn in media_toolkit.functions),
        )
    name = "run_shell_command" if shell else "media"
    namespace = "shell" if shell else "media"
    approval_toolkit = "openclaw_compat" if preset else namespace
    arguments = {"args": "exact approved shell"} if shell else {"value": "exact approved media"}
    tool = ToolExecution(tool_call_id="hidden", tool_name=name, tool_args=arguments, requires_confirmation=True)
    requirement = RunRequirement(tool)
    presentation = CollectedStreamPresentation(show_tool_calls=True, track_hidden_tools=True)
    presentation.start_tool(tool.call, origin=ToolCallOrigin("old-bash", namespace))
    store = create_session_storage(
        "helper",
        runtime.config,
        runtime.runtime_paths,
        runtime.execution_identity,
    )
    persisted, session = await _checkpointed_batch(runtime, store, sibling_image, goal=goal)
    owner = restore_owner_run(persisted)
    # Only a top-level reply owns a goal; the other cases keep testing delegated CLI recovery.
    delegation_depth = 0 if owner is not None else 2
    if nested == "saved_stop":
        # A reload refused a sibling call of the paused command before the restart, which the saved run records.
        persisted.metadata = {**(persisted.metadata or {}), CONFIG_RELOAD_CALL: RELOAD_STOPPED}
    continuation = approval_continuation(
        approval_id="approved",
        run_id="saved-run",
        session_id=runtime.session_id,
        entity_name="helper",
        room_id=runtime.room_id,
        thread_id=runtime.resolved_thread_id,
        requester_id=runtime.requester_id,
        response_event_id="$response",
        correlation_id=runtime.correlation_id,
        sources=ResponseSources((runtime.reply_to_event_id,), (runtime.reply_to_event_id,)),
        state="claimed",
        show_tool_calls=True,
        request_body="recover actual request",
        runtime_model_name="default",
        calls=(
            ApprovalCall(
                "hidden",
                name,
                "helper",
                100,
                decision=ApprovalDecision.APPROVED,
                toolkit_name=approval_toolkit,
                arguments_digest=approval_arguments_digest(arguments),
            ),
        ),
        cli_call={
            "kind": "agent_cli",
            "toolkit": approval_toolkit,
            "function": name,
            "arguments": arguments,
            "call_id": "hidden",
            "parent_bash_call_id": "old-bash",
            "pending_calls": [requirement.tool_execution.to_dict()],
            "delegation_depth": delegation_depth,
        },
    )
    approvals = []
    pauses = []
    responses = []

    async def approve(paused):
        # The batch of the Bash call waiting for approval is saved before the wait.
        stored = store.load_session(runtime.session_id)
        assert stored is not None
        assert any(
            item.get("id") == paused.cli_call["parent_bash_call_id"]
            for message in stored.runs[-1].messages
            for item in message.tool_calls or ()
        )
        approvals.append(paused.cli_call["call_id"])
        if nested == "suspend":
            pauses.append(paused)
            error = ResponsePausedForApproval(paused)
            emit_cli_suspension(error)
            raise error
        return tuple(
            apply_exact_approval_decisions(
                list(paused.requirements),
                (
                    ApprovalCall(
                        paused.cli_call["call_id"],
                        paused.cli_call["function"],
                        "helper",
                        100,
                        decision=ApprovalDecision.APPROVED,
                    ),
                ),
            ),
        )

    runtime = replace(
        runtime,
        cli_approval_handler=approve,
        config_provider=lambda: reloaded[-1] if reloaded else runtime.config,
    )
    if missing_shell_function:
        runtime.config.agents["helper"].tools = [{"shell": {"exclude_tools": [missing_shell_function]}}]
    steps: list[Step] = []
    if nested == "approval":
        steps.append([("bash", {"command": "later model shell"})])
    if goal == "active":
        steps.extend(["Checked the result.", [("complete_goal", {})]])
    provider = ScriptedProvider(steps=[*steps, "finished"])
    provider.install(monkeypatch)
    build = _with_toolkit(
        _minimal_build(runtime, owner_tool_offers=resolve_owner_run(record=persisted).owner_tool_offers),
        media_toolkit,
    )

    def check_follow_up(follow_up: cli_approval_recovery.CliFollowUpTurn) -> None:
        assert follow_up.ctx.agent_mode == "minimal"
        assert follow_up.ctx.owner_run == owner
        assert follow_up.delegation_depth == delegation_depth
        trace = follow_up.presentation.tool_trace
        assert len(trace) == (2 if nested else 1)
        assert trace[0].type == "tool_call_completed"
        assert trace[0].parent_bash_call_id == "old-bash"
        if nested:
            assert trace[1].tool_name == "media"
            assert trace[1].type == "tool_call_completed"
            assert trace[1].toolkit_name == "media"
            assert trace[1].parent_bash_call_id == "old-bash"
        if shell:
            assert_fresh_grant_revoked()
        if not shell or nested:
            assert follow_up.media.images[-1].content == image.content
            assert follow_up.media.audio[0].content == b"saved-audio"
            assert runtime.runtime_attachment_ids

    async def authorize(binding, **_kwargs):
        assert binding.catalog.runtime_context.requester_id == runtime.requester_id

    if nested:
        monkeypatch.setattr(response_owner, "authorize_prepared_tool_call", authorize)
    published = []

    async def publish(chunk) -> None:
        published.append(chunk)

    async def recover():
        recovered = await cli_approval_recovery.continue_cli_approval(
            build,
            continuation,
            CliApprovalCall.from_dict(continuation.cli_call),
            persisted,
            RunStorage(store, session, None),
            paused_answer=PausedAnswer(text=presentation.response_text, tool_trace=tuple(presentation.tool_trace)),
            runtime_context=runtime,
            tool_trace_collector=[],
            refresh_scheduler=None,
            authorize=authorize,
            progress=publish,
        )
        if not isinstance(recovered, cli_approval_recovery.CliFollowUpTurn):
            return recovered
        responses.append(recovered.ctx)
        check_follow_up(recovered)
        return await approval_execution._stream_continuation_turn(
            recovered.ctx,
            recovered.presentation,
            prompt=recovered.prompt,
            reusable_build=recovered.reusable_build,
            resume=TurnResume(continuation_count=recovered.initial_continuation_count),
            delegation_depth=recovered.delegation_depth,
            media=MediaInputs(images=recovered.media.images),
            config=runtime.config,
            runtime_paths=runtime.runtime_paths,
            knowledge=None,
            refresh_scheduler=None,
            tool_trace_collector=[],
            tool_context=runtime,
            progress=publish,
            system_enrichment_items=(),
            quiet=False,
            subagent_cost=SubagentCost(),
        )

    def stored_runs() -> list[dict]:
        stored = store.load_session(runtime.session_id)
        assert stored is not None
        return [run.to_dict() for run in stored.runs]

    with (
        tool_runtime_context(runtime),
        approval_receipt_context(RECEIPT_CALLS, run_id=continuation.run_id),
    ):
        if missing_shell_function:
            saved_before = stored_runs()
            # A saved shell call loses its own toolkit first; any other call loses minimal mode's shell.
            with pytest.raises(RuntimeError, match=r"no longer has its original toolkit|`run_shell_command` shell"):
                await recover()
            assert shell_tokens == []
            assert provider.requests == []
            assert effects == []
            assert stored_runs() == saved_before
            assert continuation.state == "claimed"
            return
        result = await recover()
    if nested == "suspend":
        assert len(pauses) == 1
        assert result == pauses[0]
        # The recovered run keeps the model its approval was saved with, which a second approval saves again.
        assert result.runtime_model_name == "default"
        assert result.cli_call["parent_bash_call_id"] == "old-bash"
        assert result.cli_call["toolkit"] == "media"
        assert result.cli_call["arguments"] == {"value": "nested media"}
        assert result.cli_call["call_id"] == approvals[0]
        assert responses == []
        assert effects == ["exact approved shell"]
        assert_fresh_grant_revoked()
        saved = store.get_run("saved-run")
        assert saved is not None
        assert any(item.get("id") == "old-bash" for message in saved.messages for item in message.tool_calls or ())
        return
    if nested in {"reload", "saved_stop"}:
        # A call the reload refused, now or before the restart, ends the recovered turn with the reason: the model is
        # not asked again.
        assert RELOAD_STOPPED in result.response_text
        assert provider.requests == []
        assert responses == []
        assert effects == ["exact approved shell", *(["nested media"] if nested == "saved_stop" else [])]
        return
    assert "finished" in result.response_text
    # Like a standard recovery, the hidden call and the fresh model text stream into the continued reply.
    assert published[0].tool_trace
    assert any("finished" in chunk.content for chunk in published)
    assert len(provider.requests) == (3 if goal == "active" else 2 if nested == "approval" else 1)
    # The follow-up run reads the receipt after its input and keeps it, unchanged, in its later request.
    first = provider.requests[0]
    assert (first.messages[-1].role, first.messages[-1].content) == ("user", RECEIPT_TEXT)
    assert all(request.messages[: len(first.messages)] == first.messages for request in provider.requests[1:])
    assert [len(receipts(request)) for request in provider.requests] == [1] * len(provider.requests)
    assert offered_tools(first) == ["bash", *(["complete_goal"] if goal == "active" else [])]
    assert (GOAL_INSTRUCTIONS in system_text(first.messages)) is (goal == "active")
    if goal == "active":
        notice = provider.requests[1].messages[-1]
        assert is_continuation_notice(notice)
        assert GOAL_CONTINUATION_NOTICE_TEXT in notice.get_content_string()
        assert "Checked the result." in result.response_text
    if goal == "completed":
        receipt = next(message for message in persisted.messages if message.tool_call_id == "goal-receipt")
        assert receipt.get_content_string() in "\n".join(message.get_content_string() for message in first.messages)
    assert sibling_image.url in str(first.messages)
    assert "completed sibling result" in str(first.messages)
    assert "interrupted" in str(first.messages)
    assert effects == (
        ["exact approved shell", "nested media", "later model shell", "nested media"]
        if nested == "approval"
        else ["exact approved shell", "nested media"]
        if nested
        else ["exact approved shell" if shell else "exact approved media"]
    )
    assert len(approvals) == (2 if nested == "approval" else 0)
    saved = store.get_run("saved-run")
    assert saved is not None
    assert restore_owner_run(saved) == owner
    if owner is not None:
        [follow_up_run] = [run for run in store.list_runs(runtime.session_id) if run.run_id != saved.run_id]
        assert restore_owner_run(follow_up_run) == replace(owner, fulfilled=True)
    assert saved.metadata["mindroom_replay_state"] == "interrupted"
    assert all(not message.tool_calls for message in saved.messages)
    assert "turn stopped before completion" in saved.messages[-1].get_content_string()


@pytest.mark.asyncio
@pytest.mark.parametrize("available", [True, False])
@pytest.mark.parametrize("permitted", [True, False])
async def test_generated_cli_approval_rebuilds_and_authorizes_exact_function(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    available: bool,
    permitted: bool,
) -> None:
    """Generated approvals bypass toolkit restoration only, never rebuilt binding authorization."""
    runtime = _helper_runtime(tmp_path, tools=["shell"])
    runtime = replace(
        runtime,
        tool_function_filter=lambda function: permitted or function.name != "search_knowledge_base",
    )
    persist_entity_accounts(runtime.config, runtime.runtime_paths)
    identity = runtime.execution_identity
    searches: list[str] = []
    store = create_session_storage("helper", runtime.config, runtime.runtime_paths, identity)
    _saved(
        store,
        runtime.session_id,
        RunRecord(
            run_id="generated-run",
            session_id=runtime.session_id,
            agent_id="helper",
            status=RunStatus.cancelled,
            metadata={"agent_mode": "minimal"},
            messages=[Message(role="user", content="Search my notes")],
        ),
    )
    arguments = {"query": "exact saved note"}
    requirement = RunRequirement(
        ToolExecution(
            tool_call_id="search-id",
            tool_name="search_knowledge_base",
            tool_args=arguments,
            requires_confirmation=True,
        ),
    )
    continuation = approval_continuation(
        approval_id="generated-approval",
        run_id="generated-run",
        session_id=runtime.session_id,
        entity_name="helper",
        room_id=runtime.room_id,
        thread_id=runtime.thread_id,
        requester_id=runtime.requester_id,
        state="claimed",
        calls=(
            ApprovalCall(
                "search-id",
                "search_knowledge_base",
                "helper",
                100,
                decision=ApprovalDecision.APPROVED,
                toolkit_name="agent",
            ),
        ),
        cli_call={
            "kind": "agent_cli",
            "delegation_depth": 0,
            "toolkit": "agent",
            "function": "search_knowledge_base",
            "call_id": "search-id",
            "parent_bash_call_id": "interrupted-bash",
            "arguments": arguments,
            "pending_calls": [requirement.tool_execution.to_dict()],
        },
    )
    execution = _approval_execution(tmp_path, runtime, monkeypatch, _knowledge(searches) if available else None)
    response = AsyncMock(
        return_value=CompletedApprovalRun(response_text="Recovered generated call", metadata_content={}),
    )
    monkeypatch.setattr(approval_execution, "_stream_continuation_turn", response)

    async def recover():
        return await execution.continue_run(
            continuation,
            paused_answer=PausedAnswer(),
            tool_context=runtime,
            tool_trace_collector=[],
            quiet=False,
            progress=None,
            system_enrichment_items=(),
        )

    if available and permitted:
        result = await recover()
        assert result.response_text == "Recovered generated call"
        assert searches == ["exact saved note"]
        response.assert_awaited_once()
    else:
        with pytest.raises((ValueError, PermissionError)):
            await recover()
        assert searches == []
        response.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize(
    ("deferred", "saved_trace"),
    [(True, True), (False, True), (False, False)],
    ids=["deferred", "eager", "eager-without-saved-trace"],
)
async def test_an_approved_call_of_an_implied_toolkit_runs_after_its_bash_stopped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    deferred: bool,
    saved_trace: bool,
) -> None:
    """A toolkit an authored tool brings in is called under its own name and approved under that tool.

    The model calls ``attachments``, which ``matrix_message`` brings in, and the approval arrives after its Bash
    stopped waiting, so the call runs in the rebuilt agent, which attaches ``matrix_message`` and offers the call as
    ``attachments`` again. The saved approval names ``matrix_message`` as approvals saved before toolkits answered
    to their own tool name did, so those resume the same way. The resumed call keeps that name in the reply's tool
    trace, also when the reply's records lost the paused trace.
    """
    registry = TurnToolRegistry()
    runtime = _helper_runtime(
        tmp_path,
        cli_registry=registry,
        tools=["shell", {"matrix_message": {"defer": deferred}}],
    )
    runtime.config.tool_approval = ToolApprovalConfig(
        rules=[ApprovalRuleConfig(match="attachment", action="require_approval")],
    )
    persist_entity_accounts(runtime.config, runtime.runtime_paths)
    identity = runtime.execution_identity

    async def run_shell_command(args: str, kill_after: int = 120, tail: int = 100) -> str:  # noqa: ARG001
        owner = shell_cli_owner(registry)
        queued = await owner.operation(
            window=cli_window(),
            operation=ToolCallOperation(
                operation="tools.call",
                call_id=uuid4(),
                toolkit="attachments",
                function="attachment",
                arguments={"action": "list"},
            ),
        )
        await settled_receipt(owner, queued["call_id"])
        return "Bash stopped waiting"

    install_scripted_shell(monkeypatch, run_shell_command)

    async def stop_waiting(paused):
        error = ResponsePausedForApproval(paused)
        emit_cli_suspension(error)
        raise error

    runtime = replace(runtime, cli_approval_handler=stop_waiting)
    ScriptedProvider(steps=[[("bash", {"command": "list my attachments"})]]).install(monkeypatch)
    with tool_runtime_context(runtime), pytest.raises(ResponsePausedForApproval) as raised:
        await ai.ai_response(
            replace(
                _turn_context(),
                agent_mode="minimal",
                run_id=None,
                prompt="list my attachments",
                execution_identity=identity,
                supports_native_tool_approval=True,
            ),
            runtime.runtime_paths,
            runtime.config,
        )
    paused = raised.value.paused
    assert paused.cli_call is not None
    # The call is shown under the toolkit the model called; its approval names the tool that brings it in.
    assert [entry.toolkit_name for entry in paused.tool_trace] == ["attachments"]
    assert paused.toolkit_owners == {("helper", "attachment"): "matrix_message"}
    assert (paused.cli_call["toolkit"], paused.cli_call["function"]) == ("matrix_message", "attachment")
    [waiting] = paused.requirements
    continuation = approval_continuation(
        approval_id="implied-approval",
        run_id=paused.run_id,
        session_id=runtime.session_id,
        entity_name="helper",
        room_id=runtime.room_id,
        thread_id=runtime.resolved_thread_id,
        requester_id=runtime.requester_id,
        state="claimed",
        calls=approval_calls_for_cli_pause(
            paused,
            "helper",
            (RunRequirement(replace(waiting.tool_execution, confirmed=True)),),
        ),
        cli_call=paused.cli_call,
    )
    execution = _approval_execution(tmp_path, runtime, monkeypatch, None)
    response = AsyncMock(return_value=CompletedApprovalRun(response_text="Listed", metadata_content={}))
    monkeypatch.setattr(approval_execution, "_stream_continuation_turn", response)

    with tool_runtime_context(runtime):
        result = await execution.continue_run(
            continuation,
            paused_answer=PausedAnswer(text=paused.response_text, tool_trace=paused.tool_trace if saved_trace else ()),
            tool_context=runtime,
            tool_trace_collector=[],
            quiet=False,
            progress=None,
            system_enrichment_items=(),
        )

    assert result.response_text == "Listed"
    [follow_up] = response.await_args.args[0].transient_enrichment_items
    assert "Exact saved tool attachments.attachment decision/result:" in follow_up.text
    assert [entry.toolkit_name for entry in response.await_args.args[1].tool_trace] == ["attachments"]
    assert '"status": "ok"' in follow_up.text


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize("mode", ["standard", "minimal"])
async def test_scheduled_zero_history_stays_local_through_saved_approval_and_model_switch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: Literal["standard", "minimal"],
) -> None:
    """Journal the real pause; neither the resumed call nor any replacement attempt may read old pruned outputs."""
    registry = TurnToolRegistry()
    runtime = _helper_runtime(tmp_path, cli_registry=registry, tools=["shell", "calculator", "thread_model"])
    config, paths = runtime.config, runtime.runtime_paths
    config.background_tool_jobs.enabled = False
    config.models["alternate"] = ModelConfig(provider="synthetic", id="alternate")
    config.tool_approval = ToolApprovalConfig(
        rules=[ApprovalRuleConfig(match="calculate", action="require_approval")],
    )
    source = "$schedule"
    budget = ScheduledHistoryBudget(limit=0, source_event_id=source)
    marker = "prior retained copper"
    miss = "No matches in retained tool output."

    async def stop_waiting(paused):
        error = ResponsePausedForApproval(paused)
        emit_cli_suspension(error)
        raise error

    runtime = replace(
        runtime,
        target=MessageTarget.resolve(runtime.room_id, runtime.resolved_thread_id, None),
        membership_turn_id=source,
        cli_approval_handler=stop_waiting,
    )
    persist_entity_accounts(config, paths)
    store = create_session_storage("helper", config, paths, runtime.execution_identity)
    result_message = Message(role="tool", tool_call_id="old", tool_name="probe", content=(marker + " ") * 200)
    _, session = _saved(
        store,
        runtime.session_id,
        RunRecord(
            run_id="prior",
            session_id=runtime.session_id,
            agent_id="helper",
            status=RunStatus.completed,
            messages=[result_message],
        ),
    )
    update_pruned_tool_outputs(store, session=session, add_ids=[result_message.id])
    cli_recovery_reads = []
    prepare = prepare_minimal_catalog

    async def observe_recovered_catalog(*args, **kwargs):
        catalog = await prepare(*args, **kwargs)
        reader = catalog.run.tool_output_reader
        assert reader is not None
        cli_recovery_reads.append(await reader.search(re.compile(marker), 0, None, 1))
        return catalog

    monkeypatch.setattr(cli_approval_recovery, "prepare_minimal_catalog", observe_recovered_catalog)

    async def run_shell_command(args: str, kill_after: int = 120, tail: int = 100) -> str:  # noqa: ARG001
        toolkit, function, arguments = json.loads(args)
        owner = shell_cli_owner(registry)
        queued = await owner.operation(
            window=cli_window(),
            operation=ToolCallOperation(
                operation="tools.call",
                call_id=uuid4(),
                toolkit=toolkit,
                function=function,
                arguments=arguments,
            ),
        )
        receipt = await settled_receipt(owner, queued["call_id"])
        assert receipt["status"] == "completed"
        return str(receipt["outcome"])

    install_scripted_shell(monkeypatch, run_shell_command)

    def call(toolkit: str, function: str, **arguments):
        return (
            [("bash", {"command": json.dumps([toolkit, function, arguments])})]
            if mode == "minimal"
            else [(function, arguments)]
        )

    lookup = call("read_tool_output", "read_tool_output", query=marker)
    default = ScriptedProvider(
        steps=[
            lookup,
            call("calculator", "calculate", action="add", a=2, b=3),
            lookup,
            call("thread_model", "thread_model", action="switch", model_name="alternate", when="after-toolcall"),
        ],
    )
    alternate = ScriptedProvider(steps=[lookup, "Done."])
    install_model_providers(monkeypatch, {"default": default, "alternate": alternate})
    user = AgentMatrixUser(
        agent_name="helper",
        user_id="@mindroom_helper:example.test",
        display_name="Helper",
        password=TEST_PASSWORD,
    )
    bot = make_test_agent_bot(user, config, paths, rooms=[runtime.room_id])
    bot.client = make_matrix_client_mock(user_id=user.user_id)
    bot.client.room_send.side_effect = lambda *_args, **_kwargs: nio.RoomSendResponse(
        event_id=f"$approval-edit-{uuid4().hex}",
        room_id=runtime.room_id,
    )
    install_direct_response_admission(bot)
    install_runtime_journal_support(bot)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    approvals = bot.journal_principal().approvals
    prompt = "Run the scheduled check."
    request = replace(
        runner._job_follow_up_request(
            ConversationKey("helper", runtime.room_id, runtime.resolved_thread_id, runtime.requester_id, silent=False),
            source,
        ),
        scheduled_history_budget=budget,
        correlation_id=runtime.correlation_id,
        prompt=prompt,
    )
    request = replace(
        request,
        response_envelope=replace(
            request.response_envelope,
            body=prompt,
            origin=replace(request.response_envelope.origin, intent=TurnIntent.SCHEDULED_FIRE),
        ),
    )
    with tool_runtime_context(runtime), pytest.raises(ResponsePausedForApproval) as raised:
        await ai.ai_response(
            replace(
                _turn_context(),
                agent_mode=mode,
                session_id=runtime.session_id,
                reply_to_event_id=runtime.reply_to_event_id,
                prompt=prompt,
                execution_identity=runtime.execution_identity,
                supports_native_tool_approval=True,
                scheduled_history_budget=budget,
            ),
            paths,
            config,
        )
    pause = raised.value.paused

    async def publish_cards(continuation, *_args, **_kwargs):
        await approvals.activate_approval_continuation(
            continuation.approval_id,
            expected_generation=continuation.generation,
        )

    monkeypatch.setattr("mindroom.approval.response._publish_cards", publish_cards)
    async with response_span(runner, request, placeholder_event_id="$waiting", show_tool_calls=False):
        await runner.approvals.suspend_for_approval(
            pause,
            request=request,
            target=runtime.target,
            execution_identity=runtime.execution_identity,
            entity_kind="agent",
            history_scope=runner.deps.state_writer.history_scope(),
            show_tool_calls=False,
        )
        if mode == "minimal":
            await runner.approvals._end_expired_in_place_wait()
    waiting = await approvals.approval_continuation_for_source(source)
    assert waiting is not None
    [saved_call] = waiting.calls
    decision = await approvals.resolve_approval_call(
        CallKey(waiting.approval_id, waiting.generation, saved_call.tool_call_id),
        requested_status="approved",
        reason=None,
    )
    assert decision.continuation_ready
    ready = await approvals.approval_continuation(waiting.approval_id)
    assert ready is not None
    assert ready.scheduled_history_budget == budget
    execution = _approval_execution(tmp_path / "restart", runtime, monkeypatch, None)
    async with resumed_approval(bot, ready) as claimed:
        result = await execution.continue_run(
            claimed,
            paused_answer=PausedAnswer(text=pause.response_text, tool_trace=pause.tool_trace),
            tool_context=runtime,
            tool_trace_collector=[],
            quiet=False,
            progress=None,
            system_enrichment_items=(),
        )
    assert isinstance(result, CompletedApprovalRun)
    assert result.response_text.endswith("Done.")
    assert cli_recovery_reads == ([[]] if mode == "minimal" else [])
    for provider, expected in ((default, 2), (alternate, 1)):
        recalls = {
            message.id: message.content
            for req in provider.requests
            for message in req.messages
            if message.role == "tool" and isinstance(message.content, str) and miss in message.content
        }
        assert len(recalls) == expected
        assert all(message.id != result_message.id for req in provider.requests for message in req.messages)


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
async def test_a_chained_cli_approval_recovers_the_folded_wake_on_the_new_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recover the paused switch attempt's own compacted prefix without repeating the source's folded wake."""
    registry = TurnToolRegistry()
    runtime = _helper_runtime(
        tmp_path,
        cli_registry=registry,
        tools=["shell", "matrix_message", "compact_context", "thread_model"],
    )
    runtime.config.defaults.compaction = CompactionConfig(model="summary")
    runtime.config.models["default"].context_window = 48_000
    runtime.config.models["alternate"] = ModelConfig(provider="synthetic", id="alternate", context_window=48_000)
    runtime.config.models["summary"] = ModelConfig(provider="synthetic", id="summary", context_window=48_000)
    runtime.config.tool_approval = ToolApprovalConfig(
        rules=[ApprovalRuleConfig(match="attachment", action="require_approval")],
    )

    async def stop_waiting(paused):
        error = ResponsePausedForApproval(paused)
        emit_cli_suspension(error)
        raise error

    source = "$job-wake"
    runtime = replace(
        runtime,
        target=MessageTarget.resolve(runtime.room_id, runtime.resolved_thread_id, None),
        membership_turn_id=source,
        cli_approval_handler=stop_waiting,
    )
    persist_entity_accounts(runtime.config, runtime.runtime_paths)
    store = create_session_storage(
        "helper",
        runtime.config,
        runtime.runtime_paths,
        execution_identity=runtime.execution_identity,
    )
    original_output = "retained disk output from an earlier turn"
    _, prior_session = _saved(
        store,
        runtime.session_id,
        RunRecord(
            run_id="previous-turn",
            session_id=runtime.session_id,
            agent_id="helper",
            status=RunStatus.completed,
            messages=[Message(role="tool", tool_name="probe", tool_call_id="original", content=original_output)],
        ),
    )
    basis = read_fold_basis(store, prior_session)
    assert basis is not None
    assert (
        append_summary(
            store,
            session_id=runtime.session_id,
            scope_key="agent:helper",
            proof=basis.proof,
            summary="An earlier turn was summarized.",
        )
        is not None
    )
    recall_outcomes: list[str] = []

    async def run_shell_command(args: str, kill_after: int = 120, tail: int = 100) -> str:  # noqa: ARG001
        toolkit, function, arguments = {
            "attachments": ("attachments", "attachment", {"action": "list"}),
            "compact": ("compact_context", "compact_context", {}),
            "switch": (
                "thread_model",
                "thread_model",
                {"action": "switch", "model_name": "alternate", "when": "after-toolcall"},
            ),
        }[args]
        owner = shell_cli_owner(registry)
        if args in {"attachments", "compact"}:
            read = await owner.operation(
                window=cli_window(),
                operation=ToolCallOperation(
                    operation="tools.call",
                    call_id=uuid4(),
                    toolkit="read_tool_output",
                    function="read_tool_output",
                    arguments={"tool_call_id": "original"},
                ),
            )
            receipt = await settled_receipt(owner, read["call_id"])
            assert receipt["status"] == "completed"
            recall_outcomes.append(str(receipt["outcome"]))
        queued = await owner.operation(
            window=cli_window(),
            operation=ToolCallOperation(
                operation="tools.call",
                call_id=uuid4(),
                toolkit=toolkit,
                function=function,
                arguments=arguments,
            ),
        )
        await settled_receipt(owner, queued["call_id"])
        return "Bash stopped waiting"

    install_scripted_shell(monkeypatch, run_shell_command)
    default = ScriptedProvider(steps=[[("bash", {"command": cmd})] for cmd in ("attachments", "compact", "switch")])
    alternate = ScriptedProvider(steps=[[("bash", {"command": cmd})] for cmd in ("compact", "attachments")] + ["Done."])
    install_model_providers(monkeypatch, {"default": default, "alternate": alternate, "summary": summary_model()})
    summaries = SummaryCalls()
    monkeypatch.setattr("mindroom.history.summarizer.generate_compaction_summary", summaries)
    user = AgentMatrixUser(
        agent_name="helper",
        user_id="@mindroom_helper:example.test",
        display_name="Helper",
        password=TEST_PASSWORD,
    )
    bot = make_test_agent_bot(user, runtime.config, runtime.runtime_paths, rooms=[runtime.room_id])
    client = make_matrix_client_mock(user_id=user.user_id)
    client.room_send.side_effect = lambda *_args, **_kwargs: nio.RoomSendResponse(
        event_id=f"$approval-edit-{uuid4().hex}",
        room_id=runtime.room_id,
    )
    bot.client = client
    install_direct_response_admission(bot)
    install_runtime_journal_support(bot)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    principal = bot.journal_principal()
    approvals = principal.approvals
    request = replace(
        runner._job_follow_up_request(
            ConversationKey("helper", runtime.room_id, runtime.resolved_thread_id, runtime.requester_id, silent=False),
            source,
        ),
        correlation_id=runtime.correlation_id,
    )
    wake = request.response_envelope.body
    with tool_runtime_context(runtime), pytest.raises(ResponsePausedForApproval) as raised:
        await ai.ai_response(
            replace(
                _turn_context(),
                agent_mode="minimal",
                session_id=runtime.session_id,
                reply_to_event_id=None,
                matrix_run_metadata=request.matrix_run_metadata,
                prompt=wake,
                prompt_meta=MessageMeta(runtime_event="wake"),
                execution_identity=runtime.execution_identity,
                supports_native_tool_approval=True,
            ),
            runtime.runtime_paths,
            runtime.config,
        )
    first = raised.value.paused
    assert not summaries.inputs

    async def publish_cards(continuation: ApprovalContinuation, *_args: object, **_kwargs: object) -> None:
        # Matrix cards are outside this fixture, but publication, activation and the decision use the real journal.
        activated = await approvals.activate_approval_continuation(
            continuation.approval_id,
            expected_generation=continuation.generation,
        )
        assert activated is not None
        assert activated.state == "waiting"

    async def approve_generation() -> ApprovalContinuation:
        waiting = await approvals.approval_continuation_for_source(source)
        assert waiting is not None
        assert waiting.state == "waiting"
        [call] = waiting.calls
        decision = await approvals.resolve_approval_call(
            CallKey(waiting.approval_id, waiting.generation, call.tool_call_id),
            requested_status="approved",
            reason=None,
        )
        assert decision.continuation_ready
        ready = await approvals.approval_continuation(waiting.approval_id)
        assert ready is not None
        return ready

    monkeypatch.setattr("mindroom.approval.response._publish_cards", publish_cards)
    async with response_span(runner, request, placeholder_event_id="$waiting", show_tool_calls=False):
        await runner.approvals.suspend_for_approval(
            first,
            request=request,
            target=runtime.target,
            execution_identity=runtime.execution_identity,
            entity_kind="agent",
            history_scope=runner.deps.state_writer.history_scope(),
            show_tool_calls=False,
        )
        await runner.approvals._end_expired_in_place_wait()
    gen1 = await approve_generation()
    execution = _approval_execution(tmp_path / "first", runtime, monkeypatch, None)
    async with resumed_approval(bot, gen1) as claimed:
        second = await execution.continue_run(
            claimed,
            paused_answer=PausedAnswer(text=first.response_text, tool_trace=first.tool_trace),
            tool_context=runtime,
            tool_trace_collector=[],
            quiet=False,
            progress=None,
            system_enrichment_items=(),
        )
        assert isinstance(second, PausedAttempt)
        assert second.run_id != first.run_id
        assert second.runtime_model_name == "alternate"
        await runner.approvals._advance_pause(claimed, second, target=runtime.target)
    fresh, recovered_default, recovered_alternate, alternate_before_pause = recall_outcomes
    assert original_output in fresh
    for blocked in (recovered_default, recovered_alternate, alternate_before_pause):
        assert "No retained tool output is available" in blocked
        assert original_output not in blocked
    folded_wake, folded_switch = summaries.inputs
    assert wake in folded_wake
    assert wake not in folded_switch
    switched, compacted = alternate.requests
    texts = [message.get_content_string() for message in switched.messages]
    assert any("MODEL SWITCH TOOL CALL COMPLETED" in text for text in texts)
    assert all(wake not in text for text in texts)
    prompt, standing, summary, *_ = [message for message in compacted.messages if message.role != "system"]
    assert "MODEL SWITCH TOOL CALL COMPLETED" in prompt.get_content_string()
    assert standing.is_turn_context
    assert summary_follows(prompt)
    assert summary_follows(standing)
    assert is_scope_summary(summary)
    ready = await approve_generation()
    assert ready.approval_id == gen1.approval_id
    assert ready.generation == gen1.generation + 1
    assert ready.run_id == second.run_id

    # Claim the published generation from a fresh runtime; no in-memory fold marker survives.
    gen2 = await claim_continuation(principal, ready.approval_id, runtime_generation="after-restart")
    assert gen2 is not None
    restarted_runner = unwrap_extracted_collaborator(_bot(tmp_path / "restart")._response_runner)
    request = restarted_runner.approvals.approval_response_request(gen2, target=runtime.target)
    preparer = restarted_runner.deps.request_preparer
    instruction = EnrichmentItem(key="plugin", text="Answer in one sentence.", minimal_required=True)
    enrich = AsyncMock(return_value=[instruction])
    monkeypatch.setattr(type(preparer.ingress_hook_runner), "apply_system_enrichment", enrich)
    request = await preparer.with_system_enrichment(request, target_member_names=None)
    assert enrich.await_args.args[0].body == wake
    runtime = replace(
        runtime,
        orchestrator=SimpleNamespace(config=runtime.config, agent_cli_registry=TurnToolRegistry(), budgets=None),
    )
    restarted = _approval_execution(tmp_path / "second", runtime, monkeypatch, None)
    result = await restarted.continue_run(
        gen2,
        paused_answer=PausedAnswer(text=second.response_text, tool_trace=second.tool_trace),
        tool_context=runtime,
        tool_trace_collector=[],
        quiet=False,
        progress=None,
        system_enrichment_items=request.system_enrichment_items,
    )
    assert isinstance(result, CompletedApprovalRun)
    assert result.response_text.endswith("Done.")
    _, _, recovered = alternate.requests
    assert instruction.text in system_text(recovered.messages)
    replay = [message for message in recovered.messages if message.role != "system"]
    assert [(m.content, m.meta, m.is_turn_context) for m in replay[:3]] == [
        (m.content, m.meta, m.is_turn_context) for m in (prompt, standing, summary)
    ]
    assert any(
        not m.from_history and "[SYSTEM NOTICE - CLI APPROVAL RECOVERY]" in m.get_content_string() for m in replay[3:]
    )
    assert all(wake not in message.get_content_string() for message in recovered.messages)
