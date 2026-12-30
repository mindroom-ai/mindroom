"""Approval cards that a background job posts and owns while it waits for their decisions.

A background subagent's gated calls ask here, and so does a gated tool call that runs as a job. The job stays
`awaiting_approval` while its cards are open. The save of its cancel request denies the cards it posted so far, and
the save of its end denies any card a request still in flight posted after that; an exit before every decision arrives
stops the card requests still open. Timed approvals work as they do for a paused reply:
the cards offer them, and an active one approves a call without a card.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from mindroom.approval import manager as approval_manager
from mindroom.approval.placement import pending_worker_options, requests_approval_placement, scratch_approval_digest
from mindroom.approval.response import plan_approval_calls, timed_grant_operation
from mindroom.approval.tool_approval import BackgroundScriptToolOrigin, resolve_tool_approval_approver
from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.event_journal.approval_calls import (
    ApprovalCall,
    BackgroundApprovalDecision,
    approval_arguments_digest,
    tool_job_run_id,
)
from mindroom.event_journal.approval_cards import TIMEOUT_REASON
from mindroom.llm.runs import ToolExecution
from mindroom.reply_scope import current_reply_event_id
from mindroom.tool_approval_grants import requires_exact_worker_approval
from mindroom.tool_jobs.control import current_job_id, job_checkpoint, job_stopped_by_shutdown
from mindroom.tool_jobs.execution_authority import check_current_execution_authority, current_job_call
from mindroom.tool_jobs.instances import get_background_runtime
from mindroom.tool_jobs.runtime import (
    PRE_EXECUTION_APPROVAL_KEY,
    BackgroundOutcome,
    call_job_id,
    legacy_call_job_id,
)
from mindroom.tool_system.context_scope import current_tool_call, get_tool_runtime_context
from mindroom.tool_system.tool_function import (
    EXPLICIT_CONFIRMATION_APPROVAL_TYPE,
    POLICY_CONFIRMATION_APPROVAL_TYPE,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.tool_jobs.execution_authority import JobCall
    from mindroom.tool_jobs.runtime import BackgroundJob, ToolJobRuntime
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = [
    "ToolJobApproval",
    "ask_job_approvals",
    "ask_tool_call_approval",
    "ask_tool_call_review",
    "end_tool_call_approval",
    "prune_job_approvals",
]

_INTERRUPTED_APPROVAL_REASON = "The runtime stopped while this call waited for its approval, so it did not run."


async def ask_job_approvals(
    runtime: ToolJobRuntime,
    job_id: str,
    tools: Sequence[ToolExecution],
    calls: Sequence[ApprovalCall],
    *,
    owner: ToolExecutionIdentity,
    config: Config,
    runtime_paths: RuntimePaths,
    response_event_id: str | None,
    pre_execution: bool = False,
) -> tuple[BackgroundApprovalDecision, ...]:
    """Ask the requester about each planned call through cards the job owns, and wait for every decision.

    ``response_event_id`` names the reply event whose tool calls these are, which each card then names.
    ``pre_execution`` marks an open wait for a standalone tool job that has not yet run its call.
    Returns each call's decision in order. Any exit before then, a cancellation or a failure,
    stops the card requests still open; the saves of the job's cancel request and end deny the cards already posted.
    """
    gated = any(call.decision is None for call in calls)
    if gated:
        await runtime.set_awaiting_approval(
            job_id,
            awaiting=True,
            pre_execution_approval=True if pre_execution else None,
        )
    decisions = [
        asyncio.ensure_future(
            _decide(
                job_id,
                tool,
                call,
                owner=owner,
                config=config,
                runtime_paths=runtime_paths,
                response_event_id=response_event_id,
                fresh_call=pre_execution,
            ),
        )
        for tool, call in zip(tools, calls, strict=True)
    ]
    try:
        decided = await asyncio.gather(*decisions)
    except BaseException:
        # Cancellation or a failed card ends this wait; the job's end denies its cards, so none may post after it.
        await run_coroutine_until_complete(_end_wait(decisions))
        raise
    # A relaunched workflow child may still be saved as waiting even if policy now decides every call.
    await runtime.set_awaiting_approval(job_id, awaiting=False, pre_execution_approval=False if pre_execution else None)
    job_checkpoint(approval=True)
    return tuple(decided)


@dataclass(frozen=True, slots=True)
class ToolJobApproval:
    """The approval of one exact job call and whether it came from a person's grant."""

    approved: bool
    reason: str | None
    human_approved: bool = False
    approved_worker_digest: str | None = None
    worker_approval_options: dict[str, object] | None = None


async def ask_tool_call_approval(
    runtime: ToolJobRuntime,
    job_id: str,
    call: JobCall,
    *,
    owner: ToolExecutionIdentity,
    config: Config,
    runtime_paths: RuntimePaths,
    response_event_id: str | None,
) -> ToolJobApproval:
    """Decide one gated tool call that runs as a job, from policy or the requester's answer on the job's card.

    The policy, the card, and the execution all read the same frozen arguments. ``response_event_id`` names the event
    of the reply that made the call, for the card to name.
    """
    call_id = call.context.call_id
    assert call_id is not None, "a managed call has its exact call identity"
    if call.tool.function.require_explicit_approval:
        return ToolJobApproval(False, "This tool requires explicit in-turn approval and cannot run as a job.")
    name = call.tool.function.name
    # Only the approval policy gates a call that asks as its job; a tool's own confirmation keeps pausing the reply.
    tool = ToolExecution(
        tool_call_id=call_id,
        tool_name=name,
        tool_args=dict(call.arguments),
        approval_type=POLICY_CONFIRMATION_APPROVAL_TYPE,
    )
    tool.worker_approval_options = pending_worker_options(
        tool,
        runtime_paths,
        agent_name=owner.agent_name,
        toolkit_name=call.tool.function.registered_toolkit,
    )
    plan = await plan_approval_calls(
        ((tool, owner.agent_name),),
        config=config,
        runtime_paths=runtime_paths,
        requester_id=owner.requester_id or "",
        toolkit_owners={(owner.agent_name, name): call.tool.toolkit_name},
        room_id=owner.room_id,
        thread_id=owner.resolved_thread_id,
    )
    [decision] = await ask_job_approvals(
        runtime,
        job_id,
        plan.tools,
        plan.calls,
        owner=owner,
        config=config,
        runtime_paths=runtime_paths,
        response_event_id=response_event_id,
        pre_execution=True,
    )
    approved = decision.status == "approved"
    worker_digest = None
    if approved and requires_exact_worker_approval(name, call.tool.function.registered_toolkit):
        worker_digest = decision.arguments_digest
        if worker_digest is None:
            return ToolJobApproval(False, "The approved worker placement could not be verified; retry the request.")
    return ToolJobApproval(
        approved,
        decision.reason,
        human_approved=approved and plan.calls[0].human_approval_required is True,
        approved_worker_digest=worker_digest,
        worker_approval_options=tool.worker_approval_options,
    )


async def ask_tool_call_review(
    arguments: dict[str, object],
    *,
    approver: str,
    timeout_seconds: float,
) -> tuple[Literal["approved", "declined", "error"], str | None]:
    """Ask once about verified review arguments inside this direct call's own managed job."""
    context, active, bound = get_tool_runtime_context(), current_tool_call(), current_job_call()
    job_id = current_job_id()
    runtime = get_background_runtime(context.runtime_paths) if context is not None else None
    if (
        context is None
        or active is None
        or bound is None
        or active.context is not bound.context
        or not active.function.reviews_in_job
        or runtime is None
        or job_id is None
        or not (call_id := active.context.call_id)
        or job_id
        not in {
            call_job_id(context.execution_identity, active.context.run_id, call_id),
            legacy_call_job_id(context.execution_identity, active.context.run_id, call_id),
        }
    ):
        return "error", "This call needs a managed conversation job."
    owner, paths = context.execution_identity, context.runtime_paths
    if not approval_manager.exact_approval_preview(arguments):
        return "error", "The approval card cannot show the full details of this call for review."
    review_digest = approval_arguments_digest({"review": arguments, "approver": approver})
    tool = ToolExecution(
        tool_call_id=call_id,
        tool_name=active.function.name,
        tool_args=arguments,
        approval_type=EXPLICIT_CONFIRMATION_APPROVAL_TYPE,
    )
    call = ApprovalCall(
        tool_call_id=call_id,
        tool_name=tool.tool_name,
        toolkit_name=bound.tool.toolkit_name,
        invoking_agent=owner.agent_name,
        expires_at_ns=time.time_ns() + round(timeout_seconds * 1_000_000_000),
    )
    await runtime.set_awaiting_approval(job_id, awaiting=True, pre_execution_approval=True)
    decision = await _decide(
        job_id,
        tool,
        call,
        owner=owner,
        config=context.current_config,
        runtime_paths=paths,
        response_event_id=current_reply_event_id(),
        expected_approver=approver,
    )
    await runtime.set_awaiting_approval(job_id, awaiting=False, pre_execution_approval=False)
    job_checkpoint(approval=True)
    if decision.status == "approved":
        if not decision.answered_by_user or decision.arguments_digest != review_digest:
            return "error", "This exact change needs the requester's explicit approval."
        check_current_execution_authority()
        return "approved", None
    if decision.reason == TIMEOUT_REASON or decision.answered_by_user:
        return "declined", decision.reason or "The requester declined."
    return "error", decision.reason


async def _decide(
    job_id: str,
    tool: ToolExecution,
    call: ApprovalCall,
    *,
    owner: ToolExecutionIdentity,
    config: Config,
    runtime_paths: RuntimePaths,
    response_event_id: str | None,
    expected_approver: str | None = None,
    fresh_call: bool = False,
) -> BackgroundApprovalDecision:
    """Return a policy decision or post the job's card and wait for its decision."""
    manager = approval_manager.get_approval_store()
    arguments = dict(tool.tool_args or {})
    if call.decision is not None:
        worker_policy = (
            requires_exact_worker_approval(call.tool_name, call.toolkit_name) and call.human_approval_required is False
        )
        worker_digest = call.arguments_digest if worker_policy else None
        if call.approved and requests_approval_placement(call.tool_name, arguments, toolkit_name=call.toolkit_name):
            if manager is None:
                # Only standalone tool jobs cannot be resumed with earlier detached cards.
                matches = fresh_call and worker_policy
            else:
                digest = (
                    worker_digest
                    if worker_policy
                    else scratch_approval_digest(
                        call.tool_name,
                        arguments,
                        runtime_paths,
                        toolkit_name=call.toolkit_name,
                    )
                )
                matches = await manager.background_approval_matches(tool_job_run_id(job_id), call.tool_call_id, digest)
            if not matches:
                return BackgroundApprovalDecision("denied", "Saved approval no longer matches the pending placement.")
        return BackgroundApprovalDecision(
            "approved" if call.approved else "denied",
            call.reason,
            arguments_digest=worker_digest,
        )
    approver = resolve_tool_approval_approver(config, runtime_paths, owner.requester_id)
    # A live alias change must not expose the preflight diff to a different person.
    if expected_approver is not None and approver != expected_approver:
        return BackgroundApprovalDecision("denied", "The person who can approve this call changed.")
    if manager is None or approver is None or owner.room_id is None or owner.requester_id is None:
        return BackgroundApprovalDecision("denied", approval_manager.RUNTIME_NOT_READY_REASON)
    assert call.toolkit_name is not None
    job_checkpoint(approval=True)
    return await manager.request_background_approval(
        origin=BackgroundScriptToolOrigin(
            run_id=tool_job_run_id(job_id),
            call_id=call.tool_call_id,
            requester_id=owner.requester_id,
            toolkit_name=call.toolkit_name,
            function_name=call.tool_name,
        ),
        owner_kind="job",
        room_id=owner.room_id,
        thread_id=owner.resolved_thread_id,
        agent_name=call.invoking_agent,
        requester_id=owner.requester_id,
        approver_user_id=approver,
        tool_name=call.tool_name,
        arguments=arguments,
        timeout_seconds=max(0.0, (call.expires_at_ns - time.time_ns()) / 1_000_000_000),
        # Timed approvals bind to the conversation the job's reply answered, exactly as a paused reply's do.
        entity_name=owner.recipient,
        grant_operation=timed_grant_operation(
            config,
            tool,
            call,
            runtime_paths=runtime_paths,
            agent_name=call.invoking_agent,
            requester_id=owner.requester_id,
        ),
        response_event_id=response_event_id,
        explicit_confirmation=tool.approval_type == EXPLICIT_CONFIRMATION_APPROVAL_TYPE,
        exact_review=expected_approver is not None,
        expected_worker_digest=call.arguments_digest
        if requires_exact_worker_approval(call.tool_name, call.toolkit_name)
        else None,
        worker_options=tool.worker_approval_options,
    )


async def _end_wait(decisions: Sequence[asyncio.Future[BackgroundApprovalDecision]]) -> None:
    """Stop every card request of an ended wait, so none posts after the job's end denies its cards."""
    for decision in decisions:
        decision.cancel()
    await asyncio.gather(*decisions, return_exceptions=True)


def end_tool_call_approval(job: BackgroundJob) -> BackgroundOutcome | None:
    """Leave a stopped tool call unrun when a shutdown or restart stopped the job while it waited for its approval."""
    if (
        job.status == "awaiting_approval"
        and job.adapter.get(PRE_EXECUTION_APPROVAL_KEY) is True
        and job_stopped_by_shutdown()
    ):
        # The approval is the job's first phase, so unlike other interrupted work its call has no effects to check.
        return BackgroundOutcome("interrupted", _INTERRUPTED_APPROVAL_REASON)
    return None


async def prune_job_approvals(jobs: Iterable[BackgroundJob]) -> None:
    """Forget the settled approval targets of the jobs retention deleted; their cards retired long before."""
    manager = approval_manager.get_approval_store()
    if manager is None:
        return
    for job in jobs:
        await manager.prune_background_approvals(tool_job_run_id(job.job_id))
