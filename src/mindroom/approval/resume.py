"""Resume a persisted agent run with approval decisions and its selected history replay."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING

from mindroom.agent_loop.run import resume_agent
from mindroom.agent_loop.spec import RunContext
from mindroom.approval.placement import approval_binds_tool, worker_approval_digest
from mindroom.event_journal.approval_calls import approval_arguments_digest
from mindroom.history.native import rebase_resumed_native_history
from mindroom.history.request_messages import build_resume_request, replayed_history
from mindroom.history.tool_output_lookup import bind_tool_output_reader
from mindroom.llm.request_context import RequestAttribution
from mindroom.response_turn import stream_with_llm_request_log_context
from mindroom.tool_system.context_scope import get_tool_runtime_context

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Mapping, Sequence

    from mindroom.agent_loop.model_loop import LoopHooks
    from mindroom.agent_loop.run import Persist
    from mindroom.agent_loop.spec import AgentSpec
    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.approval_calls import ApprovalCall
    from mindroom.history.tool_output_lookup import ToolOutputReader
    from mindroom.history.types import (
        HistoryScope,
        MidTurnCompactionRequest,
        ResolvedHistorySettings,
        ResolvedReplayPlan,
    )
    from mindroom.llm.events import RunEvent
    from mindroom.llm.messages import Message
    from mindroom.llm.provider import ModelRequest
    from mindroom.llm.runs import AnyRunRecord, RunRecord, RunRequirement
    from mindroom.run_storage import RunStorage


@dataclass(frozen=True, slots=True)
class ResumeDecisions:
    """The approved calls and the denied calls with their reasons.

    A denial without a reason uses the default note.
    """

    approved: tuple[ApprovalCall, ...] = ()
    denied: Mapping[str, str | None] = field(default_factory=dict)


def approval_decisions(
    calls: Sequence[ApprovalCall],
    requirements: Sequence[RunRequirement],
    runtime_paths: RuntimePaths,
) -> ResumeDecisions:
    """Verify placement up front and retain the original worker binding for the fleet admission check."""
    waiting = {r.tool_execution.tool_call_id: r.tool_execution for r in requirements if r.needs_confirmation}
    approved: list[ApprovalCall] = []
    for call in calls:
        if not call.approved:
            continue
        tool = waiting.get(call.tool_call_id)
        if tool is None:
            msg = "Saved approval calls no longer match the pending requirements; retry the request"
            raise RuntimeError(msg)
        if not approval_binds_tool(call, tool, runtime_paths):
            msg = "Saved approval function or arguments no longer match the pending call; retry the request"
            raise RuntimeError(msg)
        approved.append(
            replace(
                call,
                arguments_digest=approval_arguments_digest(tool.tool_args),
                approved_worker_digest=worker_approval_digest(call),
            ),
        )
    return ResumeDecisions(
        approved=tuple(approved),
        denied={call.tool_call_id: call.reason for call in calls if not call.approved},
    )


def resume_inputs(
    paused: AnyRunRecord,
    storage: RunStorage,
    settings: ResolvedHistorySettings,
    plan: ResolvedReplayPlan | None,
    *,
    user_id: str | None,
    model_name: str,
    history_scope: HistoryScope | None,
    compaction_requests: dict[HistoryScope, MidTurnCompactionRequest] | None = None,
    tool_output_reader: ToolOutputReader | None = None,
) -> tuple[list[Message], Callable[[str], RunContext]]:
    """Return the resume request of ``paused`` where ``storage`` stores it, and the context of its resumed run.

    The request is the paused run's stored messages after the summary and history ``plan`` replays. The context
    shares the stored session's state with the run's tools, carries the paused run's metadata and ``model_name``,
    and names ``history_scope``: a team run's scope, or None for an agent's own run.
    """
    session = storage.session
    history, summary = replayed_history(session, storage.scope, settings, plan)
    return (
        build_resume_request(paused=paused.messages, summary=summary, history=history),
        lambda run_id: RunContext(
            run_id=run_id,
            user_id=user_id,
            metadata=deepcopy(paused.metadata),
            session=session,
            history_scope=history_scope,
            model_name=model_name,
            compaction_requests={} if compaction_requests is None else compaction_requests,
            tool_output_reader=tool_output_reader or bind_tool_output_reader(storage, replay_plan=plan),
        ),
    )


def resume_from_session(
    spec: AgentSpec,
    paused: RunRecord,
    decisions: ResumeDecisions,
    *,
    storage: RunStorage,
    settings: ResolvedHistorySettings,
    plan: ResolvedReplayPlan | None,
    user_id: str | None,
    hooks: LoopHooks,
    persist: Persist[RunRecord],
    request_template: ModelRequest,
    model_name: str,
    compaction_requests: dict[HistoryScope, MidTurnCompactionRequest] | None = None,
    tool_output_reader: ToolOutputReader | None = None,
) -> AsyncIterator[RunEvent]:
    """Resume ``paused`` where ``storage`` stores it with ``decisions``: the history ``plan`` replays, then the request.

    The resume reuses the paused run's stored system messages and shares the session's state with its tools; the
    stream ends with ``RunFinished`` as ``resume_agent``'s does. ``model_name`` is the configured model the run uses,
    which its tool calls carry.
    """
    request, context = resume_inputs(
        paused,
        storage,
        settings,
        plan,
        user_id=user_id,
        model_name=model_name,
        history_scope=None,
        compaction_requests=compaction_requests,
        tool_output_reader=tool_output_reader,
    )
    template = rebase_resumed_native_history(
        spec.model,
        request_template,
        persisted_run=paused,
        session=storage.session if storage.scope is not None else None,
        replay_plan=plan,
        history_settings=settings,
    )

    return resume_agent(
        spec,
        paused,
        request,
        approved=decisions.approved,
        denied=decisions.denied,
        context=context,
        hooks=hooks,
        persist=persist,
        request_template=template,
    )


def with_resumed_turn_log_context[EventT](
    events: AsyncIterator[EventT],
    *,
    entity_name: str | None = None,
) -> AsyncIterator[EventT]:
    """Return ``events`` with the request-log attribution of the turn it resumes bound around every pull.

    A resume runs under the tool runtime context of the turn it continues, which names the entity, session, room,
    thread, source event, requester, and correlation id a fresh turn of it binds; without one ``events`` is returned
    as is. ``entity_name`` replaces the context's agent when the turn logged another entity: an ad hoc team's
    context names the member whose account handles it, while its requests carry the team's label.
    """
    context = get_tool_runtime_context()
    if context is None:
        return events
    target = context.target
    attribution = asdict(
        RequestAttribution(
            agent_id=context.agent_name if entity_name is None else entity_name,
            session_id=target.session_id,
            room_id=target.room_id,
            thread_id=target.resolved_thread_id,
            reply_to_event_id=target.reply_to_event_id,
            requester_id=context.requester_id,
            correlation_id=context.correlation_id,
        ),
    )
    return stream_with_llm_request_log_context(events, request_context=attribution)


__all__ = [
    "ResumeDecisions",
    "approval_decisions",
    "resume_from_session",
    "resume_inputs",
    "with_resumed_turn_log_context",
]
