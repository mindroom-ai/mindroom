"""Agent reconstruction and execution for native approval continuations."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from mindroom.agent_cli.approval import CliApprovalCall
from mindroom.agent_cli.cli_approval_recovery import CliFollowUpTurn, continue_cli_approval
from mindroom.agent_cli.events import stream_cli_events
from mindroom.agent_cli.lifetime import cli_control_calls, response_cli_lifetime
from mindroom.agent_cli.minimal_agent import minimal_attempt, minimal_context_documents
from mindroom.agent_cli.session import reload_stop_text
from mindroom.agent_loop.build import tool_owners_by_agent
from mindroom.agents import create_agent
from mindroom.ai import run_delegated_child_response, stream_agent_response
from mindroom.ai_policy import entity_ai_policy_scope, with_ai_policy_scope
from mindroom.ai_run_metadata import ai_run_error_from_metadata, build_ai_run_metadata_content, model_payload
from mindroom.ai_runtime import reply_ended_for_follow_up
from mindroom.approval.receipt_readers import add_approval_receipt_reader
from mindroom.approval.resume import ResumeRunner
from mindroom.approval.tool_owners import (
    authorize_prepared_tool_call,
    required_approval_tool_names,
    validate_approval_tool_owners,
)
from mindroom.background_tasks import run_blocking_until_complete
from mindroom.cancellation import current_task_is_process_shutdown
from mindroom.delegation.cost import SubagentCost, receiving_subagent_cost
from mindroom.delegation.execution import (
    answered_delegation_calls,
    delegation_call_job,
    drive_delegation_stream,
    resume_from_approval,
)
from mindroom.delegation.state import DelegationExecutor
from mindroom.error_handling import StructuredReplyError
from mindroom.goal_mode import START_GOAL_TOOL_OFFER, is_goal_start
from mindroom.helper_usage import helper_usage_context
from mindroom.history.interrupted_replay import stored_turn_input
from mindroom.history.run_checkpoint import recover_failed_run, wake_was_folded
from mindroom.history.session_context import ScopeSessionContext
from mindroom.history.types import HistoryScope
from mindroom.llm.events import ToolCompleted, ToolProgress, ToolStarted
from mindroom.llm.message_meta import EMPTY_META, MessageMeta
from mindroom.llm.provider import TextDelta
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.logging_config import get_logger
from mindroom.owner_run_options import (
    OwnerRun,
    OwnerRunOption,
    can_offer_goal_start,
    owner_run_invocation,
    owner_run_metadata,
    restore_owner_run,
    resume_owner_run,
)
from mindroom.providers.login_notices import FallbackLoginCapture
from mindroom.reply_scope import current_reply_event_id, current_span, current_span_stopped
from mindroom.response_turn import (
    CompletedApprovalRun,
    CompletedAttempt,
    PausedAnswer,
    PausedAttempt,
    ResponsePausedForApproval,
    ResponseTurnContext,
    TurnResume,
    TurnSinks,
    collect_streamed_response_content,
    is_recoverable_failure_error,
    own_approved_calls,
    pause_without_approval_error,
    paused_attempt_from_response,
    pending_approval_requirements,
)
from mindroom.run_metadata_keys import (
    CONTINUED_RUNS_METADATA_KEY,
    GOAL_START_INVOCATION_METADATA_KEY,
    GRAPH_MEMORY_INPUT_KEY,
)
from mindroom.run_storage import TerminalRecord, scope_run_storage
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.lanes import run_session_storage_operation
from mindroom.tool_jobs.consumption import finalize_consumption, set_consumption_storage
from mindroom.tool_jobs.execution_scope import owned_tool_execution
from mindroom.tool_jobs.settings import background_tool_jobs_enabled
from mindroom.tool_system.context_bound_streams import closing_async_stream
from mindroom.tool_system.events import CollectedStreamPresentation, append_stream_text, with_stored_calls
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.tool_function import EXPLICIT_CONFIRMATION_APPROVAL_TYPE
from mindroom.turn_model import ModelScope, resolve_turn_model
from mindroom.turn_origin import TurnIntent
from mindroom.turn_restrictions import restamp_derived_turn_restrictions
from mindroom.usage.turn_storage import prior_approval_provider_calls

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
    from contextlib import AbstractAsyncContextManager

    from mindroom.agent_loop.build import AgentBuild
    from mindroom.agent_loop.model_loop import ContinueAfterTextHook
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.approval_calls import ApprovalCall
    from mindroom.event_journal.approval_continuations import ApprovalContinuation
    from mindroom.history.turn_recorder import TurnRecorder
    from mindroom.hooks.types import EnrichmentItem
    from mindroom.knowledge.refresh_scheduler import KnowledgeRefreshScheduler
    from mindroom.knowledge.utils import KnowledgeAccessSupport
    from mindroom.llm.events import RunEvent
    from mindroom.llm.messages import Message
    from mindroom.llm.runs import AnyRunRecord, RunRequirement, ToolExecution
    from mindroom.reply_ai_run_progress import ReplyAiRunProgress
    from mindroom.run_storage import RunStorage
    from mindroom.streaming import ProgressPublisher
    from mindroom.tool_system.events import ToolTraceEntry
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.turn_model import TurnModel

__all__ = ["AgentApprovalExecution", "continuation_model", "note_reply_model"]

logger = get_logger(__name__)
_GOAL_START = START_GOAL_TOOL_OFFER.toolkit.functions[0]


def _is_goal_start_approval(continuation: ApprovalContinuation) -> bool:
    """Whether this generation names a native goal proposal; not evidence of consent by itself."""
    return (
        continuation.entity_kind == "agent"
        and continuation.cli_call is None
        and any(
            call.tool_name == _GOAL_START.name and call.toolkit_name == _GOAL_START.toolkit
            for call in continuation.calls
        )
    )


def _eligible_goal_invocation(
    config: Config,
    runtime_paths: RuntimePaths,
    continuation: ApprovalContinuation,
    persisted: RunRecord,
    *,
    delegation_depth: int = 0,
) -> str | None:
    """Recheck the exact Matrix reply's recorded eligibility independently of what the card names."""
    metadata = persisted.metadata or {}
    invocation = owner_run_invocation(continuation.sources.delivery_id, metadata)
    if (
        persisted.parent_run_id is None
        and metadata.get(GOAL_START_INVOCATION_METADATA_KEY) == invocation
        and metadata.get("requester_id") == continuation.requester_id == continuation.execution_identity.requester_id
        and can_offer_goal_start(
            config,
            runtime_paths,
            owner_run=restore_owner_run(persisted),
            delegation_depth=delegation_depth,
            supports_native_tool_approval=continuation.entity_kind == "agent",
            execution_identity=continuation.execution_identity,
            origin=continuation.origin,
            requester_id=continuation.requester_id,
        )
    ):
        return invocation
    return None


def _approved_goal_start(
    continuation: ApprovalContinuation,
    persisted: RunRecord,
    invocation: str | None,
    approved_calls: tuple[ApprovalCall, ...],
) -> tuple[OwnerRun, ApprovalCall] | None:
    """Bind consent to the one exact, still-waiting native proposal in this run."""
    if invocation is None or not _is_goal_start_approval(continuation) or len(continuation.calls) != 1:
        return None
    (call,) = continuation.calls
    requirements = persisted.requirements
    if (
        call not in approved_calls
        or call.human_approval_required is not True
        or call.invoking_agent != continuation.entity_name
        or len(requirements) != 1
    ):
        return None
    (requirement,) = requirements
    tool = requirement.tool_execution
    if (
        not requirement.needs_confirmation
        or requirement.needs_external_execution
        or tool.approval_type != EXPLICIT_CONFIRMATION_APPROVAL_TYPE
        or tool.is_error is not None
        or tool.tool_call_id != call.tool_call_id
        or tool.tool_name != call.tool_name
        or not call.binds_arguments(tool.tool_args)
    ):
        return None
    arguments = tool.tool_args or {}
    goal = arguments.get("goal")
    if len(arguments) != 1 or not isinstance(goal, str) or not goal.strip():
        return None
    return OwnerRun(OwnerRunOption.GOAL, invocation, objective=goal.strip()), call


async def _stamp_goal_start(
    continuation: ApprovalContinuation,
    owner: OwnerRun,
    call: ApprovalCall,
    record: AnyRunRecord,
) -> None:
    """Persist goal activation only with the successful native tool receipt."""
    if (
        record.parent_run_id is None
        and not current_span_stopped()
        and any(
            tool.tool_call_id == call.tool_call_id
            and tool.tool_name == call.tool_name
            and tool.human_approved
            and tool.is_error is False
            and tool.stop_after_call
            and tool.approval_type == EXPLICIT_CONFIRMATION_APPROVAL_TYPE
            and call.binds_arguments(tool.tool_args)
            for tool in record.tools or ()
        )
    ):
        if (span := current_span()) is not None:
            assert owner.objective
            assert continuation.requester_id
            goal = await span.runtime.store.goals.start(
                continuation.room_id,
                continuation.thread_id,
                owner_entity=continuation.entity_name,
                owner_entity_kind="agent",
                requester_id=continuation.requester_id,
                objective=owner.objective,
                invocation=owner.invocation,
                reply_id=span.reply_id,
                sources=continuation.sources,
                run_metadata=record.metadata,
            )
            if goal is None:
                msg = "Goal not started: the reply stopped or another goal is already open. Check /goal."
                raise RuntimeError(msg)
            owner = OwnerRun.project(owner.invocation, goal)
        record.metadata = owner_run_metadata(record.metadata, owner)


@dataclass(frozen=True)
class _CollectedAgentContinuation:
    """Provider facts awaiting settlement by the shared response lifecycle."""

    response: RunRecord
    tool_executions: tuple[ToolExecution, ...]
    terminal_content: str
    has_visible_content: bool


async def _collect_agent_continuation(
    events: AsyncIterator[RunEvent],
    presentation: CollectedStreamPresentation,
    *,
    run_id: str,
    progress: ProgressPublisher | None,
) -> _CollectedAgentContinuation:
    """Collect ordered events of run ``run_id`` while leaving terminal fallback text for lifecycle settlement.

    A failure of the resumed run propagates as its exception once the stream has reported it, and a failure while
    the events are presented closes the stream before it propagates.
    """
    finished = TerminalRecord(RunRecord)
    saw_content_delta = False
    completed_ids: set[str] = set()
    await presentation.publish(progress)
    async with closing_async_stream(events):
        async for event in events:
            if finished.collect(event):
                continue
            if isinstance(event, TextDelta):
                presentation.append_text(event.text, separate=event.separate)
                saw_content_delta = saw_content_delta or bool(event.text)
                await presentation.publish(progress)
            elif isinstance(event, ToolStarted):
                presentation.start_tool(event.call, origin=event.origin)
                await presentation.publish(progress)
            elif isinstance(event, ToolCompleted):
                presentation.complete_tool(event.call, origin=event.origin)
                if event.origin is None:
                    completed_ids.add(event.call.tool_call_id)
                await presentation.publish(progress)
            elif isinstance(event, ToolProgress):
                presentation.show_tool_progress(event.tool_call_id, event.text)
                await presentation.publish(progress)
    response = finished.terminal(run_id)
    # The run's own calls this continuation completed; child approval results are projected into the root
    # presentation too, but only the parent run's calls can continue its turn.
    completed = tuple(tool for tool in response.tools or () if tool.tool_call_id in completed_ids)
    _reconcile_agent_tools(presentation, response)
    # A run that completed without streaming its text hands the text it wrote since the resume over for the lifecycle
    # to append; the reply it continues already shows what it wrote before the pause.
    hands_over_text = response.status is RunStatus.completed and not saw_content_delta
    return _CollectedAgentContinuation(
        response=response,
        tool_executions=completed,
        terminal_content=(response.new_handover_content or "") if hands_over_text else "",
        has_visible_content=saw_content_delta,
    )


def _reconcile_agent_tools(presentation: CollectedStreamPresentation, response: RunRecord) -> None:
    """Retain exact delegated approval anchors alongside the parent's own tools."""
    paused = paused_attempt_from_response(
        response,
        toolkit_owners={},
    )
    if paused is not None:
        for tool in paused.tools:
            presentation.start_tool(tool.call)
    completed_call_ids = {
        entry.tool_call_id for entry in presentation.tool_tracker.completed_tools if entry.tool_call_id is not None
    }
    # A delegation answered on an earlier entry no longer waits, though its stored call still names the pause.
    answered = answered_delegation_calls(response)
    for tool in response.tools or ():
        # An agent's own calls name no member.
        if tool.is_paused and (None, tool.tool_call_id) not in answered:
            presentation.start_tool(tool.call)
        elif tool.tool_call_id not in completed_call_ids:
            # Repeated terminal completions must not match older public slots by name.
            presentation.complete_tool(tool.call)


def note_reply_model(config: Config, model_name: str) -> None:
    """Name the model the current span's reply runs on, which its live writes and error notes carry."""
    if (handle := current_span()) is not None:
        handle.set_reply_model(model_payload(config, model_name))


def continuation_model(config: Config, runtime_paths: RuntimePaths, continuation: ApprovalContinuation) -> TurnModel:
    """Return the model a paused run resumes on: the one it ran, else the one its room and thread choose now."""
    return resolve_turn_model(
        config,
        runtime_paths,
        ModelScope(
            entity=continuation.entity_name,
            room_id=continuation.room_id,
            thread_id=continuation.thread_id,
            explicit=continuation.runtime_model_name,
        ),
        None,
    )


async def _continue_persisted_agent(  # noqa: C901, PLR0912, PLR0915 - settle the resumed run and its possible follow-up
    build: AgentBuild,
    continuation: ApprovalContinuation,
    persisted: RunRecord,
    ctx: ResponseTurnContext,
    *,
    storage: RunStorage,
    paused_answer: PausedAnswer,
    config: Config,
    runtime_paths: RuntimePaths,
    tool_trace_collector: list[ToolTraceEntry],
    tool_context: ToolRuntimeContext,
    progress: ProgressPublisher | None,
    subagent_cost: SubagentCost,
    continue_after_text: tuple[ContinueAfterTextHook, ...] = (),
    proposal: tuple[OwnerRun, ApprovalCall] | None = None,
    live_ai_run: ReplyAiRunProgress | None = None,
    turn_recorder: TurnRecorder | None = None,
) -> CompletedApprovalRun | PausedAttempt:
    """Resume a persisted agent with event streaming so presentation order is retained.

    ``subagent_cost`` collects what the resumed turn's subagents cost, and its reply reports it.
    """
    if tool_context.turn_restrictions.no_tools:
        # The resumed run reuses the paused record; persist the effective policy with the new outcome.
        metadata = dict(persisted.metadata or {})
        restamp_derived_turn_restrictions(metadata, tool_context.turn_restrictions)
        persisted = replace(persisted, metadata=metadata)
    model_name = ctx.active_model_name
    assert model_name is not None
    on_usage_updated = None
    if live_ai_run is not None:

        def _note_resumed_usage(record: AnyRunRecord, messages: Sequence[Message]) -> None:
            live_ai_run.update_from_run(
                config,
                model_name=model_name,
                record=record,
                messages=messages,
            )

        on_usage_updated = _note_resumed_usage
    login_fallback = FallbackLoginCapture()
    cli_enabled = ctx.agent_mode == "minimal" and not tool_context.turn_restrictions.no_tools
    if proposal is not None:
        storage = replace(storage, before_persist=partial(_stamp_goal_start, continuation, *proposal))
    runner = ResumeRunner(
        build=build,
        config=config,
        runtime_paths=runtime_paths,
        model_name=model_name,
        storage=storage,
        user_id=continuation.requester_id,
        execution_identity=continuation.execution_identity,
        steering=True,
        replay_stored_history=not continuation.history_replay_disabled,
        continue_after_text=continue_after_text,
        checkpoints=bool(continue_after_text),
        prepare_wire=partial(
            minimal_attempt,
            build,
            storage=storage,
            response_context=ctx,
            context_documents=minimal_context_documents(
                build,
                enrichment=[*ctx.system_enrichment_items, *ctx.transient_enrichment_items],
            ),
            delegation_depth=0,
            refresh_scheduler=ctx.refresh_scheduler,
            run_child=run_delegated_child_response,
        )
        if cli_enabled
        else None,
        turn_recorder=turn_recorder,
        on_usage_updated=on_usage_updated,
        on_login_fallback=login_fallback.note,
    )
    native_events, driver_calls = resume_from_approval(persisted, continuation.calls, runner, runtime_paths)
    events = drive_delegation_stream(
        native_events,
        record_type=RunRecord,
        continue_parent=runner,
        run_child=run_delegated_child_response,
        agent_name=continuation.entity_name,
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=tool_context.execution_identity,
        refresh_scheduler=ctx.refresh_scheduler,
        approval_calls=driver_calls,
    )
    presentation = CollectedStreamPresentation(
        show_tool_calls=continuation.show_tool_calls,
        response_text=paused_answer.text,
        # The calls before the pause stay whole, so a stop later in the turn replays them as a finished turn would.
        tool_trace=with_stored_calls(paused_answer.tool_trace, persisted.tools or ()),
        track_hidden_tools=True,
        preview_limits=config.defaults.tool_trace_preview.to_limits(),
    )
    try:
        async with response_cli_lifetime() if cli_enabled else nullcontext() as lifetime:
            if lifetime is not None:
                lifetime.continuation_count = continuation.continuation_count
            collected = await _collect_agent_continuation(
                stream_cli_events(events) if cli_enabled else events,
                presentation,
                run_id=continuation.run_id,
                progress=progress,
            )
            controls = cli_control_calls(continuation.run_id) if cli_enabled else ()
    except ResponsePausedForApproval as error:
        return replace(error.paused, response_text=presentation.final_text(), tool_trace=tuple(presentation.tool_trace))
    except Exception as error:
        # Collection drains the native driver, which has already saved the failed run and its approved tool results.
        if not current_task_is_process_shutdown() and storage.store is not None and is_recoverable_failure_error(error):
            try:
                await run_blocking_until_complete(
                    recover_failed_run,
                    storage.store,
                    storage.session,
                    continuation.run_id,
                    current_reply_event_id() or continuation.response_event_id,
                )
            except Exception:
                logger.exception("Failed to recover approval resume history", run_id=continuation.run_id)
        raise
    response = collected.response
    paused = paused_attempt_from_response(
        response,
        toolkit_owners=tool_owners_by_agent(build),
    )
    if paused is not None:
        return replace(
            paused,
            response_text=presentation.final_text(),
            tool_trace=tuple(presentation.tool_trace),
            continuation_count=continuation.continuation_count,
            runtime_model_name=continuation.runtime_model_name,
        )
    if response.status is not RunStatus.completed:
        # Paused on a call no approval asks about and no delegation answers, such as a plugin's externally executed
        # call: nothing can resume it, so the resume fails naming that call, as a live turn does.
        raise pause_without_approval_error(response, entity_label="agent")
    owner = restore_owner_run(response)
    goal_started = proposal is not None and owner is not None and owner.invocation == proposal[0].invocation
    stopped = reload_stop_text(controls)
    text = append_stream_text(collected.terminal_content, stopped, separate=True)
    attempt = CompletedAttempt(
        response_text=text or ("" if presentation.final_text() else "Tool approval continuation completed"),
        # Text the run handed over whole is its answer too, which a quiet turn must not read as reporting nothing.
        replayable_text=append_stream_text(presentation.final_text(), text, separate=True),
        has_visible_content=collected.has_visible_content or bool(stopped),
        run_id=response.run_id,
        attempt_run_id=response.run_id,
        record=response,
        status=response.status,
        tool_executions=collected.tool_executions,
        owner_run=owner,
        goal_started=goal_started,
        control_calls=controls,
        completed_tools=tuple(presentation.tool_trace),
        login_fallback=login_fallback.notice,
        build_run_metadata=partial(
            build_ai_run_metadata_content,
            config,
            response,
            model_name=model_name,
            session_id=continuation.session_id,
            status=response.status,
            ended_for_follow_up=reply_ended_for_follow_up(),
        ),
    )
    persisted_input = stored_turn_input(persisted.messages)
    response_input = stored_turn_input(response.messages)
    prompt_folded = persisted_input.prompt_folded or response_input.prompt_folded
    prompt_folded |= bool(turn_recorder and turn_recorder.prompt_folded)
    if (
        continuation.origin.intent is TurnIntent.JOB_FOLLOW_UP
        and not prompt_folded
        and (store := storage.store) is not None
        and (scope := storage.scope) is not None
    ):
        prompt_folded = await wake_was_folded(store, continuation.session_id, scope, continuation.source_event_ids)
    if prompt_folded and turn_recorder is not None:
        turn_recorder.prompt_folded = True
    prompt = "" if prompt_folded else continuation.request_body
    runtime_event = persisted_input.prompt_runtime_event or response_input.prompt_runtime_event
    meta = MessageMeta(runtime_event=runtime_event) if prompt and runtime_event is not None else EMPTY_META
    metadata = dict(response.metadata or {})
    if goal_started:
        # Link the consent row even on providers that reported no usage for it.
        metadata[CONTINUED_RUNS_METADATA_KEY] = [*metadata.get(CONTINUED_RUNS_METADATA_KEY, ()), response.run_id]
    ctx = replace(
        ctx,
        matrix_run_metadata=metadata,
        prompt=prompt,
        prompt_meta=meta,
        owner_run=owner,
    )
    return await _stream_continuation_turn(
        ctx,
        presentation,
        resume=TurnResume(
            attempt,
            continuation_count=continuation.continuation_count,
            model_calls=response.model_calls or 0,
        ),
        config=config,
        runtime_paths=runtime_paths,
        tool_trace_collector=tool_trace_collector,
        progress=progress,
        subagent_cost=subagent_cost,
        turn_recorder=turn_recorder,
    )


def _continuation_turn_context(
    continuation: ApprovalContinuation,
    *,
    model_name: str | None,
    metadata: dict[str, Any] | None,
) -> ResponseTurnContext:
    """Identify the resumed turn by the original response's sources and mode."""
    return ResponseTurnContext(
        entity_label=continuation.entity_name,
        session_id=continuation.session_id,
        run_id=continuation.run_id,
        correlation_id=continuation.correlation_id or uuid4().hex,
        reply_to_event_id=continuation.reply_to_event_id,
        room_id=continuation.room_id,
        thread_id=continuation.thread_id,
        requester_id=continuation.requester_id,
        matrix_run_metadata=deepcopy(metadata),
        agent_mode="minimal" if (metadata or {}).get("agent_mode") == "minimal" else "standard",
        active_model_name=model_name,
        active_event_ids=frozenset(continuation.source_event_ids),
        scheduled_history_budget=continuation.scheduled_history_budget,
    )


async def _stream_continuation_turn(
    ctx: ResponseTurnContext,
    presentation: CollectedStreamPresentation,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    tool_trace_collector: list[ToolTraceEntry],
    progress: ProgressPublisher | None,
    resume: TurnResume,
    subagent_cost: SubagentCost,
    turn_recorder: TurnRecorder | None = None,
) -> CompletedApprovalRun | PausedAttempt:
    """Stream resumed work and any fresh attempts into the continued reply through the shared response driver.

    The reply shows tool calls when ``presentation`` does. A recovered CLI call runs without a model request, so its
    follow-up, the turn whose ``resume`` restores no attempt, reads the approval receipt in its first attempt's run; a
    resumed run already read it. A resumed run keeps its stored system prompt; each fresh attempt renders
    the turn context into its own. A quiet turn may end without an answer, as its turn could. A fresh
    attempt the reply's user stops is stored as any reply's stopped run is, linked to the reply it continues.
    """
    if resume.attempt is None:
        run_id = str(uuid4())
        ctx = replace(ctx, run_id=run_id)
        add_approval_receipt_reader(run_id)
    run_metadata: dict[str, Any] = {}
    completed: list[CompletedAttempt] = []

    def note_resolved_model(model_name: str) -> None:
        if turn_recorder is not None and turn_recorder.telemetry is not None:
            turn_recorder.telemetry.model_name = model_name
        note_reply_model(config, model_name)

    stream = stream_agent_response(
        ctx,
        runtime_paths,
        config,
        sinks=TurnSinks(
            turn_recorder=turn_recorder,
            run_metadata_collector=run_metadata,
            on_completed=completed.append,
            on_model_resolved=note_resolved_model,
            active_model=lambda: span_handle.reply_model if (span_handle := current_span()) is not None else None,
            subagent_cost=subagent_cost,
            response_event_id=current_reply_event_id,
            stopped_by_user=current_span_stopped,
            live_ai_run=(
                span_handle.ai_run_progress
                if ctx.delegation_depth == 0 and (span_handle := current_span()) is not None
                else None
            ),
        ),
        resume=replace(resume, include_folded_tool_outputs=False),
    )
    try:
        response_text, tool_trace = await collect_streamed_response_content(
            stream,
            presentation=presentation,
            on_update=lambda _chunk: presentation.publish(progress),
        )
    except ResponsePausedForApproval as error:
        if error.presentation is None:
            raise
        return replace(
            error.paused,
            response_text=error.presentation.response_text,
            tool_trace=error.presentation.tool_trace,
        )
    # A quiet turn's empty attempt reports nothing, which completes the turn.
    if not completed or (
        completed[-1].status is not RunStatus.completed
        and not (ctx.allow_no_report_response and completed[-1].is_empty)
    ):
        message = response_text or "Approval continuation did not complete"
        error_info = ai_run_error_from_metadata(run_metadata)
        if error_info is not None:
            raise StructuredReplyError(message, error_info=error_info)
        raise RuntimeError(message)
    if presentation.show_tool_calls:
        tool_trace_collector.extend(tool_trace)
    return CompletedApprovalRun(
        response_text=response_text,
        metadata_content=run_metadata,
        login_fallback=completed[-1].login_fallback or (resume.attempt.login_fallback if resume.attempt else None),
        completed_run_id=completed[-1].run_id if completed[-1].status is RunStatus.completed else None,
        memory_input=(record.metadata or {}).get(GRAPH_MEMORY_INPUT_KEY) if (record := completed[-1].record) else None,
    )


def _check_resume_thread_placement(
    persisted: RunRecord,
    tool_context: ToolRuntimeContext,
    config: Config,
    runtime_paths: RuntimePaths,
) -> None:
    """Check both the dispatch context and the config used to rebuild tools before any resume effects."""
    persisted.check_thread_worker_key(tool_context.resolve_worker_target().thread_worker_key)
    if config is not tool_context.config:
        live_context = replace(tool_context, config=config, runtime_paths=runtime_paths)
        persisted.check_thread_worker_key(live_context.worker_target().thread_worker_key)


@dataclass(frozen=True)
class AgentApprovalExecution:
    """Rebuild and continue one persisted paused agent run."""

    config: Callable[[], Config]
    runtime_paths: RuntimePaths
    knowledge_access: KnowledgeAccessSupport
    refresh_scheduler: Callable[[], KnowledgeRefreshScheduler | None]

    @owned_tool_execution(
        enabled=lambda self, *_args, **_kwargs: background_tool_jobs_enabled(self.config(), self.runtime_paths),
    )
    @with_ai_policy_scope(
        lambda *, self, continuation, **_: entity_ai_policy_scope(
            self.config(),
            continuation.entity_name,
            continuation.team_member_names,
        ),
    )
    async def continue_run(  # noqa: PLR0915 - rebuild once, then dispatch either the CLI or native resume
        self,
        continuation: ApprovalContinuation,
        *,
        paused_answer: PausedAnswer,
        tool_context: ToolRuntimeContext,
        tool_trace_collector: list[ToolTraceEntry],
        progress: ProgressPublisher | None,
        system_enrichment_items: tuple[EnrichmentItem, ...],
        quiet: bool,
        cli_approval_scope: AbstractAsyncContextManager[
            Callable[[PausedAttempt], Awaitable[tuple[RunRequirement, ...]]]
        ]
        | None = None,
        turn_recorder: TurnRecorder | None = None,
    ) -> CompletedApprovalRun | PausedAttempt:
        """Apply exact decisions and continue the matching persisted paused run under ``tool_context``'s identity.

        ``progress``, when given, shows the resumed presentation live in the
        reply being continued; the terminal delivery stays with the caller. A
        ``quiet`` turn's fresh attempts may end without an answer.
        """
        config = self.config()
        execution_identity = tool_context.execution_identity
        cli_call = CliApprovalCall.from_dict(continuation.cli_call) if continuation.cli_call is not None else None
        if continuation.entity_name not in config.agents:
            msg = f"Agent {continuation.entity_name!r} is no longer configured"
            raise RuntimeError(msg)
        storage_factory = partial(
            create_session_storage,
            continuation.entity_name,
            config,
            self.runtime_paths,
            execution_identity,
        )
        store, session, persisted = await run_session_storage_operation(
            storage_factory,
            lambda opened: (opened, opened.load_session(continuation.session_id), opened.get_run(continuation.run_id)),
            session_id=continuation.session_id,
        )
        set_consumption_storage(storage_factory)
        if (
            session is None
            or not isinstance(persisted, RunRecord)
            or persisted.session_id != continuation.session_id
            or (cli_call is None and persisted.status is not RunStatus.paused)
        ):
            msg = f"Paused run {continuation.run_id!r} is no longer available"
            raise RuntimeError(msg)
        _check_resume_thread_placement(persisted, tool_context, config, self.runtime_paths)
        knowledge = (
            await self.knowledge_access.resolve_for_agent_async(
                continuation.entity_name,
                execution_identity=execution_identity,
            )
        ).knowledge
        approved_calls = own_approved_calls(persisted, continuation.calls)
        delegation_depth = cli_call.delegation_depth if cli_call is not None else 0
        minimal = cli_call is not None or (
            persisted.parent_run_id is None and (persisted.metadata or {}).get("agent_mode") == "minimal"
        )
        goal_start_invocation = _eligible_goal_invocation(
            config,
            self.runtime_paths,
            continuation,
            persisted,
            delegation_depth=delegation_depth,
        )
        proposal = _approved_goal_start(continuation, persisted, goal_start_invocation, approved_calls)
        if (
            goal_start_invocation is not None
            and _is_goal_start_approval(continuation)
            and approved_calls
            and proposal is None
        ):
            msg = "The approved goal no longer matches this reply's native proposal."
            raise RuntimeError(msg)
        # Generated CLI functions have no configured toolkit to restore.
        # Their exact current binding is checked by continue_cli_approval
        # and authorize_prepared_tool_call after this agent is rebuilt.
        toolkit_calls = tuple(
            call
            for call in approved_calls
            if not (
                cli_call is not None
                and call.invoking_agent == continuation.entity_name
                and call.toolkit_name == "agent"
            )
        )
        required_tool_names = await required_approval_tool_names(
            continuation.entity_name,
            toolkit_calls,
            config=config,
            runtime_paths=self.runtime_paths,
            tools=tool_context.plugins.tools,
            execution_identity=execution_identity,
            delegation_depth=delegation_depth,
            runtime_toolkits=("goal",) if goal_start_invocation is not None else (),
        )
        # The build and the resumed run use one model, even if a room or thread override changes meanwhile.
        model = continuation_model(config, self.runtime_paths, continuation)
        # A continuation stored without its model learns it here, before the resume shows any progress.
        note_reply_model(config, model.model_name)
        telemetry = turn_recorder.telemetry if turn_recorder is not None else None
        persisted.prior_provider_calls = await prior_approval_provider_calls(persisted, store)
        if telemetry is not None:
            telemetry.model_name = model.model_name
            telemetry.observe(persisted)
        owner_effects = await resume_owner_run(persisted)
        # Tool assembly reads live reply capabilities, including the shell's named-worker schema.
        with tool_runtime_context(tool_context):
            build = await asyncio.to_thread(
                create_agent,
                continuation.entity_name,
                config,
                self.runtime_paths,
                execution_identity,
                model=model,
                knowledge=knowledge,
                # The turn's capture, so the rebuilt tools and the tool hooks around them come from one generation.
                plugins=tool_context.plugins,
                refresh_scheduler=self.refresh_scheduler(),
                supports_native_tool_approval=True,
                tool_function_filter=tool_context.tool_function_filter,
                required_tool_names=required_tool_names,
                owner_tool_offers=(START_GOAL_TOOL_OFFER,)
                if goal_start_invocation is not None
                else owner_effects.owner_tool_offers,
                agent_mode="minimal" if minimal else "standard",
                delegation_depth=delegation_depth,
                delegation_executor=DelegationExecutor(
                    run_child=run_delegated_child_response,
                    run_direct_child=run_delegated_child_response,
                    build_job=delegation_call_job,
                ),
            )
        scope_context = ScopeSessionContext(
            scope=HistoryScope(kind="agent", scope_id=continuation.entity_name),
            storage=store,
            session=session,
            session_id=continuation.session_id,
            storage_factory=storage_factory,
            execution_identity=execution_identity,
        )
        storage = scope_run_storage(scope_context, telemetry=telemetry)
        if proposal is not None and not is_goal_start(build.spec.model_functions.get(_GOAL_START.name)):
            msg = "The native goal proposal is no longer offered."
            raise RuntimeError(msg)
        # The resumed turn goes on from what its subagents had cost before the pause.
        subagent_cost = SubagentCost.from_metadata(persisted.metadata)
        span_handle = current_span()
        live_ai_run = span_handle.ai_run_progress if delegation_depth == 0 and span_handle is not None else None
        if live_ai_run is not None:
            live_ai_run.seed_from_paused(
                config,
                model_name=model.model_name,
                persisted=persisted,
                subagent_cost=subagent_cost,
            )
        try:
            async with cli_approval_scope if minimal and cli_approval_scope is not None else nullcontext() as handler:
                if handler is not None:
                    tool_context = replace(tool_context, cli_approval_handler=handler)
                ctx = replace(
                    _continuation_turn_context(continuation, model_name=model.model_name, metadata=persisted.metadata),
                    agent_mode=build.surface.mode,
                    correlation_id=tool_context.correlation_id
                    or continuation.correlation_id
                    or continuation.approval_id,
                    reply_to_event_id=tool_context.reply_to_event_id,
                    execution_identity=tool_context.execution_identity,
                    tool_function_filter=tool_context.tool_function_filter,
                    show_tool_calls=continuation.show_tool_calls,
                    supports_native_tool_approval=True,
                    system_enrichment_items=system_enrichment_items,
                    allow_no_report_response=quiet,
                    refresh_scheduler=self.refresh_scheduler(),
                    knowledge=knowledge,
                    delegation_depth=delegation_depth,
                    owner_run=restore_owner_run(persisted) if delegation_depth == 0 else None,
                    goal_start_invocation=goal_start_invocation,
                )
                with helper_usage_context(scope_context):
                    if cli_call is not None:
                        expected_worker_target = tool_context.resolve_worker_target()
                        with tool_runtime_context(tool_context), receiving_subagent_cost(subagent_cost):
                            recovered = await continue_cli_approval(
                                build,
                                continuation,
                                cli_call,
                                persisted,
                                storage,
                                paused_answer=paused_answer,
                                runtime_context=tool_context,
                                tool_trace_collector=tool_trace_collector,
                                run_child=run_delegated_child_response,
                                turn=ctx,
                                authorize=lambda binding: authorize_prepared_tool_call(
                                    binding,
                                    expected_worker_target=expected_worker_target,
                                ),
                                progress=progress,
                            )
                            if not isinstance(recovered, CliFollowUpTurn):
                                return recovered
                            return await _stream_continuation_turn(
                                recovered.ctx,
                                recovered.presentation,
                                resume=TurnResume(
                                    continuation_count=recovered.initial_continuation_count,
                                    model_calls=persisted.model_calls_before_resume,
                                    predecessor=persisted,
                                ),
                                config=config,
                                runtime_paths=self.runtime_paths,
                                tool_trace_collector=tool_trace_collector,
                                progress=progress,
                                subagent_cost=subagent_cost,
                                turn_recorder=turn_recorder,
                            )
                    # The resume itself refuses decisions that do not cover the waiting calls exactly; this binds each
                    # approval to the toolkit it was granted for before the agent's tools are reached.
                    validate_approval_tool_owners(
                        tool_owners_by_agent(build),
                        approved_calls,
                        pending_approval_requirements(persisted),
                        self.runtime_paths,
                    )
                    with tool_runtime_context(tool_context), receiving_subagent_cost(subagent_cost):
                        return await _continue_persisted_agent(
                            build,
                            continuation,
                            persisted,
                            ctx,
                            storage=storage,
                            paused_answer=paused_answer,
                            config=config,
                            runtime_paths=self.runtime_paths,
                            tool_trace_collector=tool_trace_collector,
                            tool_context=tool_context,
                            progress=progress,
                            subagent_cost=subagent_cost,
                            live_ai_run=live_ai_run,
                            continue_after_text=owner_effects.continue_after_text,
                            proposal=proposal,
                            turn_recorder=turn_recorder,
                        )
        finally:
            await finalize_consumption()
