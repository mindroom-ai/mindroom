"""Find the paused reply of a Python session, and continue it or let the conversation go on after it."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING

from mindroom._headless_approvals import PAUSE_RECORD_KEY, PauseRecord, normalized_decision, waiting_requests
from mindroom.agent_loop.build import tool_owners_by_agent
from mindroom.agents import create_agent
from mindroom.ai import TurnResult, ai_response, run_delegated_child_response
from mindroom.ai_policy import agent_ai_policy_scope
from mindroom.ai_run_metadata import build_ai_run_metadata_content
from mindroom.approval.resume import ResumeRunner, approval_decisions
from mindroom.approval.tool_owners import validate_approval_tool_owners
from mindroom.background_tasks import run_blocking_until_complete
from mindroom.delegation.cost import receiving_subagent_cost
from mindroom.delegation.execution import delegation_call_job
from mindroom.delegation.state import DelegationExecutor
from mindroom.error_handling import log_reply_error
from mindroom.event_journal.approval_calls import ApprovalDecision
from mindroom.event_journal.approval_cards import TIMEOUT_REASON
from mindroom.helper_usage import helper_usage_context
from mindroom.history.run_checkpoint import recover_failed_run, recover_interrupted_run
from mindroom.history.session_context import load_scope_session_from_storage
from mindroom.history.types import HistoryScope
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.owner_run_options import restore_owner_run, resume_owner_run
from mindroom.response_turn import (
    CompletedAttempt,
    HandledAttempt,
    ResponsePausedForApproval,
    TurnResume,
    collect_streamed_response_content,
    is_recoverable_failure_error,
    paused_attempt_from_response,
)
from mindroom.run_storage import TerminalRecord, scope_run_storage
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.tool_jobs.consumption import set_consumption_storage
from mindroom.tool_jobs.execution_scope import owned_tool_execution
from mindroom.tool_jobs.settings import background_tool_jobs_enabled
from mindroom.tool_system.context_bound_streams import closing_async_stream
from mindroom.tool_system.events import CollectedStreamPresentation, FailedReply, append_stream_text
from mindroom.tool_system.output_files import current_tool_workdir
from mindroom.tool_system.runtime_context import current_plugins
from mindroom.usage.turn_storage import prior_approval_provider_calls

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Mapping

    from mindroom._headless_approvals import HeadlessApprovalDecision, HeadlessApprovalRequest
    from mindroom.ai import AIStreamChunk
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.history.session_context import ScopeSessionContext
    from mindroom.llm.events import RunEvent
    from mindroom.response_turn import ResponseTurnContext, TurnSinks
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity
    from mindroom.turn_model import TurnModel

__all__ = [
    "PausedReply",
    "continue_reply",
    "decided_reply",
    "load_paused_reply",
    "settle_undecided_reply",
    "unreadable_reply",
]


@dataclass(frozen=True)
class PausedReply:
    """A reply that waits for approval (``paused``), or whose claimed resume never stored an ending (``cancelled``)."""

    scope: ScopeSessionContext
    run: RunRecord
    record: PauseRecord
    requests: tuple[HeadlessApprovalRequest, ...]

    @property
    def pending_approvals(self) -> tuple[HeadlessApprovalRequest, ...]:
        """The calls that still wait for a person."""
        return self.requests if self.run.status is RunStatus.paused else ()

    async def claim(self) -> None:
        """Take the reply's one resume in storage before any effect; whatever happens next, its calls never run again."""
        if not await run_blocking_until_complete(self.scope.storage.claim_paused_run, self.run):
            msg = "The pending approval was decided in another process; its calls do not run again here"
            raise RuntimeError(msg)
        self.run.status = RunStatus.cancelled


def load_paused_reply(
    config: Config,
    paths: RuntimePaths,
    identity: ToolExecutionIdentity,
    session_id: str,
) -> PausedReply | None:
    """Read the session's unsettled reply from storage, loading its history only when there is one."""
    open_store = partial(create_session_storage, identity.agent_name, config, paths, identity)
    for run in reversed(open_store().unsettled_runs(session_id)):
        if isinstance(run, RunRecord) and (record := PauseRecord.of(run)) is not None:
            owner = HistoryScope(kind="agent", scope_id=identity.agent_name)
            scope = load_scope_session_from_storage(owner, session_id, open_store, execution_identity=identity)
            return PausedReply(scope, run, record, waiting_requests(run, record.calls, paths))
    return None


async def unreadable_reply(
    error: Exception,
    ctx: ResponseTurnContext,
    paths: RuntimePaths,
    _config: Config,
    **_options: object,
) -> TurnResult:
    """Answer a send whose conversation cannot be read as the turn driver would, since a call may wait in it."""
    failure = log_reply_error(error, ctx.entity_label, runtime_paths=paths)
    failed = HandledAttempt(FailedReply(failure.plain_text, error), error_info=failure.to_wire())
    return TurnResult(failure.plain_text, failed=failed, stop_reason="error")


async def settle_undecided_reply(paused: PausedReply) -> None:
    """Let a later message through unless a person can still decide, leaving the outcome of each call in history.

    A call nobody decided in time was denied, as on a card. A call whose resume died may have run.
    """
    run, now = paused.run, time.time_ns()
    if run.status is RunStatus.paused:
        if any(call.decision is None and now < call.expires_at_ns for call in paused.record.calls):
            names = ", ".join(f"{request.tool_name} ({request.tool_call_id})" for request in paused.pending_approvals)
            msg = f"The conversation waits for approval of {names}; {run.user_id} must resume() it first"
            raise RuntimeError(msg)
        await paused.claim()
        for requirement in run.requirements:
            requirement.reject(TIMEOUT_REASON)
    session = paused.scope.stored_or_first_session()
    await run_blocking_until_complete(recover_interrupted_run, paused.scope.storage, session, run)


def decided_reply(
    paused: PausedReply | None,
    decisions: Mapping[str, bool | HeadlessApprovalDecision],
    requester_id: str | None,
) -> PausedReply:
    """Record decisions that name exactly the approvals waiting for this requester; a late one counts as a denial."""
    if paused is None:
        msg = "No tool call of this conversation waits for approval"
        raise RuntimeError(msg)
    if requester_id != paused.run.user_id:
        msg = f"Only {paused.run.user_id} can decide the calls of the reply they asked for"
        raise PermissionError(msg)
    if paused.run.status is not RunStatus.paused:
        msg = "This approval was already decided. Its calls may have run, so they never run again; continue with send()"
        raise RuntimeError(msg)
    waiting = {request.approval_id: request.tool_call_id for request in paused.pending_approvals}
    if set(waiting) != set(decisions):
        msg = f"Decide exactly the pending approvals {list(waiting)} by approval_id, not {list(decisions)}"
        raise ValueError(msg)
    calls = {call.tool_call_id: call for call in paused.record.calls}
    now = time.time_ns()
    for approval_id, decision in decisions.items():
        call_id = waiting[approval_id]
        late = now >= calls[call_id].expires_at_ns
        answer = TIMEOUT_REASON if late else normalized_decision(decision)
        calls[call_id] = replace(
            calls[call_id],
            decision=ApprovalDecision.APPROVED if answer is True else ApprovalDecision.DENIED,
            reason=answer if isinstance(answer, str) else None,
        )
    return replace(paused, record=replace(paused.record, calls=tuple(calls.values())))


async def _checked_resume(
    paused: PausedReply,
    model: TurnModel,
    ctx: ResponseTurnContext,
    paths: RuntimePaths,
    config: Config,
    sinks: TurnSinks,
) -> AsyncIterator[RunEvent]:
    """Rebuild the agent, refuse decided calls that no longer match it, and return the resume, which runs once read."""
    run, calls, identity = paused.run, paused.record.calls, ctx.execution_identity
    assert identity is not None
    approved = tuple(call for call in calls if call.approved)
    workdir = current_tool_workdir()
    if approved and paused.record.workdir != (None if workdir is None else str(workdir)):
        there, here = paused.record.workdir or "the agent's workspace", workdir or "the agent's workspace"
        msg = f"The call was approved to run in {there}, but this session works in {here}; reopen it with that workdir"
        raise RuntimeError(msg)
    owner_effects = await resume_owner_run(run)
    run.prior_provider_calls = await prior_approval_provider_calls(run, paused.scope.storage)
    build = await asyncio.to_thread(
        create_agent,
        ctx.entity_label,
        config,
        paths,
        identity,
        knowledge=None,
        model=model,
        # What the session opened with: its plugins here, and its MCP servers and workflow host from the turn's scope.
        plugins=current_plugins(config, paths),
        include_interactive_questions=False,
        inline_tool_approval=sinks.inline_tool_approval,
        owner_tool_offers=owner_effects.owner_tool_offers,
        delegation_executor=DelegationExecutor(
            run_child=run_delegated_child_response,
            run_direct_child=run_delegated_child_response,
            build_job=delegation_call_job,
        ),
    )
    validate_approval_tool_owners(tool_owners_by_agent(build), approved, run.requirements, paths)
    runner = ResumeRunner(
        build=build,
        config=config,
        runtime_paths=paths,
        model_name=model.model_name,
        storage=scope_run_storage(paused.scope),
        user_id=run.user_id,
        execution_identity=identity,
        turn_recorder=sinks.turn_recorder,
        steering=True,
        continue_after_text=owner_effects.continue_after_text,
        # A resume that dies after a call returned then leaves the call's result, not only its start.
        checkpoints=True,
        model_call_budget=sinks.model_call_budget,
        loop_control=sinks.loop_control,
    )
    return runner.events(run, approval_decisions(calls, run.requirements, paths))


@owned_tool_execution(
    enabled=lambda _paused, _model, _charge, _ctx, paths, config, **_: background_tool_jobs_enabled(config, paths),
)
async def continue_reply(
    paused: PausedReply,
    model: TurnModel,
    charge: Callable[[RunRecord], None] | None,
    ctx: ResponseTurnContext,
    paths: RuntimePaths,
    config: Config,
    *,
    sinks: TurnSinks,
    on_update: Callable[[AIStreamChunk], Awaitable[None]] | None,
) -> TurnResult:
    """Run the decided calls, continue the paused run, and settle the reply through the turn driver as any other's.

    A refusal raises before the claim, and before ``charge`` counts what the reply had cost. A failure after it is the reply's result, as the calls may have run.
    """
    run, scope = paused.run, paused.scope
    assert sinks.subagent_cost is not None
    sinks.subagent_cost.add_stored(run.metadata)
    set_consumption_storage(scope.storage_factory)
    finished, error = TerminalRecord(RunRecord), None
    presentation = CollectedStreamPresentation(
        show_tool_calls=False,
        response_text=run.content or "",
        track_hidden_tools=True,
        preview_limits=config.defaults.tool_trace_preview.to_limits(),
    )

    async def stream(events: AsyncIterator[RunEvent]) -> AsyncIterator[AIStreamChunk]:
        nonlocal error
        try:
            async with closing_async_stream(events):
                async for event in events:
                    if not finished.collect(event):
                        yield event
        except Exception as raised:
            # Only the run's own failure is the reply's result; an observer's error propagates to the caller.
            error = raised
            return
        if (again := paused_attempt_from_response(finished.terminal(run.run_id), toolkit_owners={})) is not None:
            raise ResponsePausedForApproval(again)

    with (
        agent_ai_policy_scope(config, ctx.entity_label),
        helper_usage_context(scope),
        receiving_subagent_cost(sinks.subagent_cost),
    ):
        events = await _checked_resume(paused, model, ctx, paths, config, sinks)
        await paused.claim()
        if charge is not None:
            charge(run)
        await collect_streamed_response_content(stream(events), presentation=presentation, on_update=on_update)
    status, failure = RunStatus.completed, None
    if error is not None:
        status, failure = RunStatus.error, log_reply_error(error, ctx.entity_label, runtime_paths=paths)
        if is_recoverable_failure_error(error):
            session = scope.stored_or_first_session()
            await run_blocking_until_complete(recover_failed_run, scope.storage, session, run.run_id, None)
    record, text = finished.record or run, presentation.final_text()
    attempt = CompletedAttempt(
        response_text="" if failure is None else failure.plain_text,
        replayable_text=text,
        has_visible_content=bool(text),
        run_id=run.run_id,
        attempt_run_id=run.run_id,
        record=record,
        tool_executions=tuple(record.tools or ()) if failure is None else (),
        owner_run=restore_owner_run(record),
        completed_tools=tuple(presentation.tool_trace),
        build_run_metadata=partial(
            build_ai_run_metadata_content,
            config,
            record,
            model_name=model.model_name,
            session_id=scope.session_id,
            status=status,
            error_info=None if failure is None else failure.to_wire(),
        ),
        status=status,
    )
    # A further attempt of the reply is not itself waiting for anyone.
    metadata = {key: value for key, value in (record.metadata or {}).items() if key != PAUSE_RECORD_KEY}
    result = await ai_response(
        replace(ctx, matrix_run_metadata=metadata, owner_run=attempt.owner_run),
        paths,
        config,
        sinks=sinks,
        resume=TurnResume(attempt, model_calls=record.model_calls or 0),
        on_update=on_update,
    )
    return replace(result, text=append_stream_text(text, result.text, separate=True))
