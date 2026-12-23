"""Agent reconstruction and execution for native approval continuations."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from mindroom.agent_cli.approval import CliApprovalCall
from mindroom.agent_cli.cli_approval_recovery import CliFollowUpTurn, continue_cli_approval
from mindroom.ai import build_turn_agent, run_delegated_child_response, stream_agent_response
from mindroom.ai_policy import entity_ai_policy_scope, with_ai_policy_scope
from mindroom.ai_run_metadata import ai_run_error_from_metadata, model_payload
from mindroom.approval.receipt_readers import add_approval_receipt_reader
from mindroom.approval.tool_owners import (
    authorize_prepared_tool_call,
    required_approval_tool_names,
)
from mindroom.delegation.cost import SubagentCost, receiving_subagent_cost
from mindroom.error_handling import StructuredReplyError
from mindroom.goal_mode import START_GOAL_TOOL_OFFER, is_goal_start
from mindroom.helper_usage import helper_usage_context
from mindroom.history.interrupted_replay import stored_turn_input
from mindroom.history.run_checkpoint import wake_was_folded
from mindroom.history.session_context import ScopeSessionContext
from mindroom.history.types import HistoryScope
from mindroom.llm.message_meta import EMPTY_META, MessageMeta
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.owner_run_options import (
    OwnerRun,
    OwnerRunOption,
    can_offer_goal_start,
    owner_run_invocation,
    owner_run_metadata,
    restore_owner_run,
    resume_owner_run,
)
from mindroom.reply_scope import current_reply_event_id, current_span, current_span_stopped
from mindroom.response_turn import (
    CompletedApprovalRun,
    CompletedAttempt,
    PausedAnswer,
    PausedAttempt,
    PausedRun,
    ResponsePausedForApproval,
    ResponseTurnContext,
    TurnResume,
    TurnSinks,
    collect_streamed_response_content,
    own_approved_calls,
)
from mindroom.run_metadata_keys import GOAL_START_INVOCATION_METADATA_KEY
from mindroom.run_storage import scope_run_storage
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.lanes import run_session_storage_operation
from mindroom.tool_jobs.consumption import finalize_consumption, set_consumption_storage
from mindroom.tool_jobs.execution_scope import owned_tool_execution
from mindroom.tool_jobs.settings import background_tool_jobs_enabled
from mindroom.tool_system.context_bound_streams import closing_async_stream
from mindroom.tool_system.events import (
    CollectedStreamPresentation,
    FailedReply,
    format_tool_completed_event,
    with_stored_calls,
)
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.tool_function import EXPLICIT_CONFIRMATION_APPROVAL_TYPE
from mindroom.turn_model import ModelScope, resolve_turn_model
from mindroom.turn_origin import TurnIntent
from mindroom.usage.turn_storage import prior_approval_provider_calls

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from contextlib import AbstractAsyncContextManager

    from mindroom.agent_loop.build import AgentBuild
    from mindroom.ai import AIStreamChunk
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths, ToolTracePreviewLimits
    from mindroom.event_journal.approval_calls import ApprovalCall
    from mindroom.event_journal.approval_continuations import ApprovalContinuation
    from mindroom.history.turn_recorder import TurnRecorder
    from mindroom.hooks.types import EnrichmentItem
    from mindroom.knowledge.refresh_scheduler import KnowledgeRefreshScheduler
    from mindroom.knowledge.utils import KnowledgeAccessSupport
    from mindroom.llm.runs import AnyRunRecord, RunRequirement
    from mindroom.run_telemetry import TurnTelemetry
    from mindroom.streaming import ProgressPublisher
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.turn_model import TurnModel

__all__ = ["AgentApprovalExecution", "continuation_model", "note_reply_model"]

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


async def _check_goal_offer(build: AgentBuild) -> None:
    if not is_goal_start(build.spec.model_functions.get(_GOAL_START.name)):
        msg = "The native goal proposal is no longer offered."
        raise RuntimeError(msg)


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


async def _record_approval_outcomes(
    continuation: ApprovalContinuation,
    proposal: tuple[OwnerRun, ApprovalCall] | None,
    preview_limits: ToolTracePreviewLimits,
    record: AnyRunRecord,
) -> None:
    """Keep the decision in the reply's trace even if terminal delivery is an error note."""
    if record.run_id != continuation.run_id or record.parent_run_id is not None:
        return
    if proposal is not None:
        await _stamp_goal_start(continuation, *proposal, record)
    if (span := current_span()) is None:
        return
    denied = {call.tool_call_id for call in continuation.calls if not call.approved}
    for tool in record.tools or ():
        if tool.tool_call_id in denied and tool.confirmed is False and not tool.is_paused:
            entry = format_tool_completed_event(replace(tool.call, result=tool.answer), preview_limits=preview_limits)
            await span.record_tool_outcome(f"denied:{tool.tool_call_id}", entry)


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


async def _approval_chunks(stream: AsyncIterator[AIStreamChunk]) -> AsyncIterator[AIStreamChunk]:
    """An approval owns the error note, not the answer it was continuing."""
    async with closing_async_stream(stream):
        async for chunk in stream:
            if isinstance(chunk, FailedReply):
                raise chunk.error
            yield chunk


async def _stream_continuation_turn(
    ctx: ResponseTurnContext,
    presentation: CollectedStreamPresentation,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    progress: ProgressPublisher | None,
    resume: TurnResume,
    subagent_cost: SubagentCost,
    turn_recorder: TurnRecorder | None = None,
    response_event_id: str | None = None,
) -> CompletedApprovalRun | PausedAttempt:
    """Stream resumed work and any fresh attempts into the continued reply through the shared response driver.

    A recovered CLI call ran by itself, so its first model attempt has a new id and reads the approval receipt.
    """
    if resume.paused is None:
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
            response_event_id=lambda: current_reply_event_id() or response_event_id,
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
            _approval_chunks(stream),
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
    return CompletedApprovalRun(
        response_text=response_text,
        metadata_content=run_metadata,
        login_fallback=completed[-1].login_fallback,
        tool_trace=tuple(tool_trace),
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


type _ApprovalTurn = tuple[ResponseTurnContext, CollectedStreamPresentation, TurnResume]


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
    async def continue_run(
        self,
        continuation: ApprovalContinuation,
        *,
        paused_answer: PausedAnswer,
        tool_context: ToolRuntimeContext,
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
        scope, persisted = await self._load_paused_run(
            continuation,
            tool_context,
            config,
            hidden_call=cli_call is not None,
        )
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
        persisted.prior_provider_calls = await prior_approval_provider_calls(persisted, scope.storage)
        if telemetry is not None:
            telemetry.model_name = model.model_name
            telemetry.observe(persisted)
        ctx = ResponseTurnContext(
            entity_label=continuation.entity_name,
            session_id=continuation.session_id,
            run_id=continuation.run_id,
            correlation_id=tool_context.correlation_id or continuation.correlation_id or continuation.approval_id,
            reply_to_event_id=tool_context.reply_to_event_id or continuation.reply_to_event_id,
            room_id=continuation.room_id,
            thread_id=continuation.thread_id,
            requester_id=continuation.requester_id,
            matrix_run_metadata=persisted.metadata,
            agent_mode="minimal" if minimal else "standard",
            active_model_name=model.model_name,
            active_event_ids=frozenset(continuation.source_event_ids),
            scheduled_history_budget=continuation.scheduled_history_budget,
            execution_identity=execution_identity,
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
        subagent_cost = SubagentCost.from_metadata(persisted.metadata)
        if delegation_depth == 0 and (span := current_span()) is not None:
            span.ai_run_progress.seed_from_paused(
                config,
                model_name=model.model_name,
                persisted=persisted,
                subagent_cost=subagent_cost,
            )
        try:
            async with cli_approval_scope if minimal and cli_approval_scope is not None else nullcontext() as handler:
                if handler is not None:
                    tool_context = replace(tool_context, cli_approval_handler=handler)
                with tool_runtime_context(tool_context):
                    if cli_call is not None:
                        recovered = await self._prepare_cli_turn(
                            ctx,
                            continuation,
                            cli_call,
                            persisted,
                            scope,
                            config=config,
                            model=model,
                            required_tool_names=required_tool_names,
                            paused_answer=paused_answer,
                            tool_context=tool_context,
                            progress=progress,
                            subagent_cost=subagent_cost,
                            telemetry=telemetry,
                        )
                        if not isinstance(recovered, tuple):
                            return recovered
                        ctx, presentation, resume = recovered
                    else:
                        ctx, presentation, resume = await self._prepare_native_turn(
                            ctx,
                            continuation,
                            persisted,
                            scope,
                            config=config,
                            model=model,
                            required_tool_names=required_tool_names,
                            paused_answer=paused_answer,
                            progress=progress,
                            proposal=proposal,
                            turn_recorder=turn_recorder,
                        )
                    return await _stream_continuation_turn(
                        ctx,
                        presentation,
                        resume=resume,
                        config=config,
                        runtime_paths=self.runtime_paths,
                        progress=progress,
                        subagent_cost=subagent_cost,
                        turn_recorder=turn_recorder,
                        response_event_id=continuation.response_event_id,
                    )
        finally:
            await finalize_consumption()

    async def _load_paused_run(
        self,
        continuation: ApprovalContinuation,
        tool_context: ToolRuntimeContext,
        config: Config,
        *,
        hidden_call: bool,
    ) -> tuple[ScopeSessionContext, RunRecord]:
        """Find the exact run before using any of its approval decisions."""
        if continuation.entity_name not in config.agents:
            msg = f"Agent {continuation.entity_name!r} is no longer configured"
            raise RuntimeError(msg)
        execution_identity = tool_context.execution_identity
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
            or (not hidden_call and persisted.status is not RunStatus.paused)
        ):
            msg = f"Paused run {continuation.run_id!r} is no longer available"
            raise RuntimeError(msg)
        _check_resume_thread_placement(persisted, tool_context, config, self.runtime_paths)
        return ScopeSessionContext(
            scope=HistoryScope(kind="agent", scope_id=continuation.entity_name),
            storage=store,
            session=session,
            session_id=continuation.session_id,
            storage_factory=storage_factory,
            execution_identity=execution_identity,
        ), persisted

    async def _prepare_cli_turn(
        self,
        ctx: ResponseTurnContext,
        continuation: ApprovalContinuation,
        cli_call: CliApprovalCall,
        persisted: RunRecord,
        scope: ScopeSessionContext,
        *,
        config: Config,
        model: TurnModel,
        required_tool_names: tuple[str, ...],
        paused_answer: PausedAnswer,
        tool_context: ToolRuntimeContext,
        progress: ProgressPublisher | None,
        subagent_cost: SubagentCost,
        telemetry: TurnTelemetry | None,
    ) -> _ApprovalTurn | CompletedApprovalRun | PausedAttempt:
        """Recover the hidden call itself before starting a fresh turn to report its result."""
        owner_effects = await resume_owner_run(persisted)
        build = await asyncio.to_thread(
            build_turn_agent,
            ctx,
            config,
            self.runtime_paths,
            runtime_model=model,
            owner_effects=owner_effects,
            required_tool_names=required_tool_names,
        )
        ctx = replace(ctx, agent_mode=build.surface.mode)
        expected_worker_target = tool_context.resolve_worker_target()
        with helper_usage_context(scope), receiving_subagent_cost(subagent_cost):
            recovered = await continue_cli_approval(
                build,
                continuation,
                cli_call,
                persisted,
                scope_run_storage(scope, telemetry=telemetry),
                paused_answer=paused_answer,
                runtime_context=tool_context,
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
        resume = TurnResume(
            continuation_count=recovered.initial_continuation_count,
            model_calls=persisted.model_calls_before_resume,
            predecessor=persisted,
        )
        return recovered.ctx, recovered.presentation, resume

    @staticmethod
    async def _prepare_native_turn(
        ctx: ResponseTurnContext,
        continuation: ApprovalContinuation,
        persisted: RunRecord,
        scope: ScopeSessionContext,
        *,
        config: Config,
        model: TurnModel,
        required_tool_names: tuple[str, ...],
        paused_answer: PausedAnswer,
        progress: ProgressPublisher | None,
        proposal: tuple[OwnerRun, ApprovalCall] | None,
        turn_recorder: TurnRecorder | None,
    ) -> _ApprovalTurn:
        """Restore the visible reply and continue its stored run as the first attempt."""
        turn_input = stored_turn_input(persisted.messages)
        folded = turn_input.prompt_folded or bool(turn_recorder and turn_recorder.prompt_folded)
        if continuation.origin.intent is TurnIntent.JOB_FOLLOW_UP and not folded:
            folded = await wake_was_folded(
                scope.storage,
                scope.session_id,
                scope.scope,
                continuation.source_event_ids,
            )
        if folded and turn_recorder is not None:
            turn_recorder.prompt_folded = True
        runtime_event = turn_input.prompt_runtime_event
        ctx = replace(
            ctx,
            prompt="" if folded else continuation.request_body,
            prompt_meta=MessageMeta(runtime_event=runtime_event) if runtime_event and not folded else EMPTY_META,
        )
        preview_limits = config.defaults.tool_trace_preview.to_limits()
        presentation = CollectedStreamPresentation(
            show_tool_calls=ctx.show_tool_calls,
            response_text=paused_answer.text,
            tool_trace=with_stored_calls(paused_answer.tool_trace, persisted.tools or ()),
            track_hidden_tools=True,
            preview_limits=preview_limits,
        )
        await presentation.publish(progress)
        return (
            ctx,
            presentation,
            TurnResume(
                paused=PausedRun(
                    record=persisted,
                    model=model,
                    calls=continuation.calls,
                    required_tool_names=required_tool_names,
                    answer=paused_answer,
                    replay_history=not continuation.history_replay_disabled,
                    before_resume=_check_goal_offer if proposal else None,
                    before_persist=partial(_record_approval_outcomes, continuation, proposal, preview_limits),
                ),
                continuation_count=continuation.continuation_count,
                model_calls=persisted.model_calls_before_resume,
            ),
        )
