"""Own child execution outcomes and publish their runtime and audit projections."""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from math import inf
from time import monotonic
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from mindroom.agent_cli.session import CONFIG_RELOAD_CALL
from mindroom.agent_loop.model_loop import ContinueText, EndRun, PassText, SendRequest, StopText
from mindroom.ai_policy import agent_ai_policy_scope
from mindroom.ai_run_metadata import model_payload, prompt_input_tokens
from mindroom.authorization import ReplyMembershipPendingError, is_sender_allowed_for_responder
from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.budgets.limits import validate_max_cost_usd
from mindroom.budgets.run_budget import (
    BudgetLimit,
    RunCostBudget,
    binding_budget_facts,
    caller_budget_headroom,
    current_run_cost_budget,
    lookup_workflow_budget_binding,
    run_cost_budget_scope,
)
from mindroom.config.model_policy import ModelPolicyError
from mindroom.config.models import split_model_reference, unsupported_level_message
from mindroom.constants import MAX_DELEGATION_DEPTH, runtime_matrix_homeserver, subagent_sessions_dir
from mindroom.delegation.activity import ActivityFeed
from mindroom.delegation.audit import (
    ChildAudit,
    child_response_usage,
    finish_child_record,
    flush_child_audit,
    open_child_audit,
    record_child_event,
    record_child_response,
    record_child_steering,
    record_undelivered_child_steering,
    start_child_record,
)
from mindroom.delegation.cost import SubagentCost, receiving_subagent_cost
from mindroom.delegation.parent_updates import ParentChannelState, scoped_parent_attachment
from mindroom.delegation.personas import caller_toolkit_names
from mindroom.delegation.records import DelegationRecordLimitError
from mindroom.delegation.sessions import (
    SUBAGENT_STORAGE_CHANGED,
    PausedChildTools,
    load_paused_child_tools,
    reserve_subagent_turn,
    update_subagent_turn,
)
from mindroom.delegation.state import (
    PARENT_DELEGATION_ID_KEY,
    RESTART_INTERRUPTION_REASON,
    TERMINAL_CHILD_STATUSES,
    DelegationChild,
    child_execution_identity,
)
from mindroom.delegation.steering import SteeringNote, format_steering_message
from mindroom.delegation.storage import (
    delegation_storage_config,
    delegation_storage_matches,
    freeze_delegation_storage,
    open_child_storage,
    read_child_predecessor_calls,
    read_child_record,
)
from mindroom.delegation.workers import child_placement
from mindroom.failure_text import failure_text
from mindroom.hooks.context import DelegationDispatch
from mindroom.live_frames import subagents as subagent_frames
from mindroom.llm.events import RunFinished, ToolCompleted, ToolProgress, ToolStarted
from mindroom.llm.message_meta import MessageMeta, ModelProvenance
from mindroom.llm.messages import Message, is_own_model_message
from mindroom.llm.provider import TextDelta
from mindroom.llm.runs import CHILD_BUDGET_STOP, CHILD_CONTEXT_PEAK, PROVIDER_CALLS_INCOMPLETE, RunRecord, RunStatus
from mindroom.llm.usage import Decoded
from mindroom.logging_config import get_logger
from mindroom.model_usage import message_context_tokens
from mindroom.redaction import REDACTION_FAILED, redact_sensitive_text
from mindroom.requester_identity import is_access_checked_requester_id
from mindroom.run_metadata_keys import LEGACY_COST_ID
from mindroom.session_storage.checkpoint import checkpoint_read_errors, retry_checkpoint_read
from mindroom.session_storage.lanes import run_session_storage_operation
from mindroom.shell.background_scope import shell_background_scope
from mindroom.tool_jobs.control import current_job_control, job_stopped_by_shutdown
from mindroom.tool_system.context_scope import get_detached_requester_context, get_tool_runtime_context
from mindroom.tool_system.output_files import finalize_tool_output_file_async
from mindroom.tool_system.progress import append_bounded_text, report_tool_progress, structured_tool_result
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import attachment_id_available_in_tool_runtime_context
from mindroom.tool_system.tool_environment import shell_scratch_scope
from mindroom.tool_system.tool_hooks import check_delegation_dispatch
from mindroom.tool_system.worker_routing import serialize_tool_execution_identity
from mindroom.turn_model import ModelScope, TurnBudget, resolve_turn_model
from mindroom.usage.turn import predecessor_run_ids, project_turn_usage, turn_metrics
from mindroom.workers.placements import dedicated_worker_placement
from mindroom.workflow_constants import (
    WORKFLOW_PEER_CONTINUED,
    WORKFLOW_PEER_CONTINUED_ANSWER,
    workflow_agent_scratch_dir,
    workflow_runs_dir,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator, Sequence
    from pathlib import Path
    from typing import TypeGuard

    import nio

    from mindroom.agent_loop.model_loop import BeforeRequestHook, ContinueAfterTextHook, LoopState, TextContinuation
    from mindroom.agent_modes import AgentMode
    from mindroom.bot import AgentBot
    from mindroom.budgets.monitor import BudgetMonitor
    from mindroom.budgets.run_budget import BudgetStatus, PendingReceipts
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.delegation.activity import SubagentSink
    from mindroom.delegation.forking import SubagentForkCut
    from mindroom.delegation.state import DelegationTerminalStatus, SubagentPersona
    from mindroom.delegation.steering import SteeringChannel
    from mindroom.event_journal.approval_calls import ApprovalCall
    from mindroom.llm.events import RunEvent
    from mindroom.llm.provider import TurnCompleted
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.session_storage.store import ConversationStore
    from mindroom.tool_jobs.control import JobControl
    from mindroom.tool_jobs.runtime import ToolJobRuntime
    from mindroom.tool_system.output_files import ToolOutputFileRequest
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity
    from mindroom.workers.models import ScriptResourceProfileName, WorkerSandboxConfig

__all__ = [
    "ChildJobTurn",
    "ChildRunObservation",
    "DelegationPendingError",
    "NodeAdmission",
    "NodeAdmissionRefusal",
    "active_delegation_edges",
    "authorize_delegation",
    "bind_child_run",
    "bot_in_room",
    "budget_for_child_admission",
    "caller_grants_child",
    "check_child_dispatch_policy",
    "check_dispatch_policy",
    "child_own_usage",
    "child_run_context",
    "child_steering_before_request_hook",
    "child_steering_continue_hook",
    "child_terminal_answer",
    "child_tool_result",
    "child_tool_runtime_context",
    "child_usage_hook",
    "delegation_cost_limit",
    "delegation_grant",
    "detached_child_run_scope",
    "finish_child_turn",
    "live_delegation_config",
    "note_child_run_id",
    "observe_child_event",
    "original_prompt",
    "prepare_child_turn",
    "price_child",
    "reauthorize_child",
    "receiving_budget_status",
    "record_child_budget_stop",
    "reload_stopped_child_result",
    "remind_lead_about_jobs",
    "report_child_approval_wait",
    "reported_context_peak",
    "reserve_child_turn",
    "retained_child_own_usage",
    "running_child_id",
    "running_child_job_turn",
    "running_child_run",
    "settle_child_response",
    "start_child_turn",
    "workflow_call_prompt",
    "workflow_node_admission",
    "workflow_runs_agent",
    "workflow_work_left",
]

logger = get_logger(__name__)

type _DelegationGrant = Literal["delegate", "workflow"]
# What a delegation call asks MindRoom to do with the child: run it, ask it again, or redirect its next step.
type _DelegationOperation = Literal["start", "continue", "steer"]


@dataclass
class ChildJobTurn:
    """Keep a managed subagent's budget and unread spend across its approval pauses."""

    runtime: ToolJobRuntime
    child: DelegationChild
    cost: SubagentCost | None = None
    budget: RunCostBudget | None = None
    reminded: bool = False
    noticed_jobs: set[str] = field(default_factory=set)

    async def drain(self) -> None:
        """Join children before pricing this turn, including when it ends at an approval card."""
        if job_stopped_by_shutdown():
            return
        owner, depth = child_execution_identity(self.child), self.child.depth
        jobs = await self.runtime.cancel_and_drain_owned(owner=owner, depth=depth)
        if self.cost is None:
            return
        for job in jobs:
            if (
                job.consumed
                or not job.is_terminal
                or job.adapter.get(PARENT_DELEGATION_ID_KEY) != self.child.delegation_id
            ):
                continue
            child = DelegationChild.from_dict(job.adapter["child"])
            if child.has_job_cost(job.adapter):
                self.cost.record_receipt(child.delegation_id, child.cost_usd, unknown=child.cost_unknown)
        self.child.subagents_cost_usd, self.child.subagents_cost_unknown = self.cost.usd, self.cost.unknown

    def release_budget(self) -> None:
        """Release the turn's slot even if its last attempt paused for approval."""
        if self.budget is not None:
            self.budget.unregister_child(self.child.delegation_id)


@dataclass
class ChildRunObservation:
    """Exact terminal evidence collected while one child response envelope runs, and the child's live audit.

    ``response`` is the terminal record of the child's latest run: the record its stream ended with when it ran in
    this context, completed, paused, or failed, else the outcome the envelope returned without running it. A child
    that is cancelled leaves no record here: the loop stores its terminal row, which the interruption reads, and the
    cancellation propagates to the caller.
    """

    child: DelegationChild
    audit: ChildAudit
    parent: ChildRunObservation | None = None
    job_turn: ChildJobTurn | None = None
    steering: SteeringChannel | None = None
    parent_channel: ParentChannelState = field(default_factory=ParentChannelState)
    retained_attachment_ids: tuple[str, ...] = ()
    tool_context: ToolRuntimeContext | None = None
    dispatch_config: Config | None = None
    runtime_paths: RuntimePaths | None = None
    inflight_steering: tuple[SteeringNote, ...] = ()
    response: RunRecord | None = None
    # The live record of the child's own run that last reached a request, in which the loop counts each request that
    # ends, a cut-off one too; what an attempt that hands over no terminal record, such as a cancelled one, used is
    # read here. Another run's loop in this context, such as a turn one of the child's tools runs, never replaces it.
    running: RunRecord | None = None
    # Keep the original chunks for redaction at the listener: a credential can span multiple text deltas.
    activity: str | None = ""
    # The ID the child's turn carries in its hooks and tool calls, also across a continuation that starts a new run.
    turn_id: str = field(default_factory=lambda: uuid4().hex)
    # Whether the child's published tool rows carry previews: whether the turn in the room that started its chain shows
    # its tool calls.
    previews: bool = False
    # What the subagent turns whose results the child's run received cost, which its settlement adds to its own.
    subagent_cost: SubagentCost = field(default_factory=SubagentCost)
    caller_budget: RunCostBudget | None = None
    caller_budget_key: str | None = None
    # This working leg only, even when the resumed record's duration carries earlier legs.
    started_monotonic: float = field(default_factory=monotonic)
    job_control: JobControl | None = field(default_factory=current_job_control)
    work_paused_baseline: float = field(init=False, default=0.0)
    release_start_slot: Callable[[], None] | None = None

    def __post_init__(self) -> None:
        """Snapshot the job's wait clock so earlier legs' waits do not reduce this leg's work."""
        if self.job_control is not None:
            self.work_paused_baseline = self.job_control.total_human_wait_seconds(now=self.started_monotonic)

    def work_elapsed_seconds(self, *, now: float | None = None) -> float:
        """Return the working time of this leg, excluding in-turn human decisions."""
        current = monotonic() if now is None else now
        elapsed = current - self.started_monotonic
        if self.job_control is not None:
            elapsed -= max(0.0, self.job_control.total_human_wait_seconds(now=current) - self.work_paused_baseline)
        return max(0.0, elapsed)

    def restore_approval_spend(self, carried_cost: SubagentCost | None) -> None:
        """Charge settled descendants of this paused run, excluding receipts already deducted at restart."""
        if (budget := current_run_cost_budget()) is None:
            return
        parent = self.child.delegation_id
        carried = carried_cost.receipts if carried_cost is not None else {}
        receipts = {
            f"{parent}:{key}" if key == LEGACY_COST_ID else key: current_usd
            for key, usd in self.subagent_cost.receipts.items()
            if (current_usd := usd - carried.get(key, 0.0)) > 0
        }
        budget.restore_child_receipts(parent, receipts, unknown=self.subagent_cost.unknown)

    async def approval_budget_stop(
        self,
        response: RunRecord,
        config: Config,
        paths: RuntimePaths,
    ) -> tuple[BudgetLimit | None, bool] | None:
        """Meter a paused workflow turn after restoring its receipts, without consuming a wrap-up."""
        if self.child.workflow_run_id is None or current_run_cost_budget() is None:
            return None
        evidence = await _read_child_billing(self.child, response, config, paths, verify_paused=True)
        _price_child(self.child, evidence, config)
        return self.live_approval_budget_stop(unreadable=not evidence.complete)

    def live_approval_budget_stop(self, *, unreadable: bool = False) -> tuple[BudgetLimit | None, bool] | None:
        """Check the current workflow ledger without reading storage or consuming a wrap-up."""
        if self.child.workflow_run_id is None or (budget := current_run_cost_budget()) is None:
            return None
        if self.caller_budget is not None:
            shared = budget.child_admission_limit(self.caller_budget_key)
            if shared.remaining_usd <= 0:
                return shared, True
        limit = budget.child_admission_limit(self.child.delegation_id)
        if limit.remaining_usd <= 0:
            return limit, False
        return (None, False) if unreadable or budget.has_unreadable_spend() else None

    def owns(self, record: AnyRunRecord | None) -> TypeGuard[RunRecord]:
        """Return whether a record is of the child's current run and session, the run this context streams."""
        child = self.child
        return isinstance(record, RunRecord) and record.run_id == child.run_id and record.session_id == child.session_id

    def current_record(self) -> RunRecord | None:
        """Return the terminal record of the child's current run, None while that run has handed over none."""
        response = self.response
        return response if response is not None and response.run_id == self.child.run_id else None

    def fail_current(self, reason: str) -> None:
        """Promote the child's current observed record to ``RunStatus.error`` when its turn envelope failed it."""
        record = self.current_record()
        if record is not None and record.status is not RunStatus.error:
            self.response = replace(record, status=RunStatus.error, error=reason)


_CHILD_RUN: ContextVar[ChildRunObservation | None] = ContextVar("delegation_child_run", default=None)


def running_child_run() -> ChildRunObservation | None:
    """Return the child run running in this context, or None outside one."""
    return _CHILD_RUN.get()


def running_child_job_turn() -> ChildJobTurn | None:
    """Return the live turn of a Matrix subagent that can manage its own jobs."""
    observation = _CHILD_RUN.get()
    return None if observation is None else observation.job_turn


@contextmanager
def bind_child_run(observation: ChildRunObservation | None) -> Iterator[None]:
    """Carry a live delegation observation across a private dispatch boundary."""
    token = _CHILD_RUN.set(observation)
    try:
        yield
    finally:
        _CHILD_RUN.reset(token)


@contextmanager
def detached_child_run_scope() -> Iterator[None]:
    """Begin an independent library invocation without the caller's delegation ancestry."""
    with bind_child_run(None), shell_scratch_scope(None):
        yield


def running_child_id() -> str | None:
    """Return the delegation id of the child turn running in this context, or None outside one."""
    observation = _CHILD_RUN.get()
    return None if observation is None else observation.child.delegation_id


def active_delegation_edges(owner: ToolExecutionIdentity) -> tuple[tuple[str, str, _DelegationGrant], ...]:
    """Return the exact active native ancestry for a retained leaf execution owner, with each edge's grant."""
    observation = _CHILD_RUN.get()
    if observation is None or child_execution_identity(observation.child) != owner:
        return ()
    edges = []
    while observation is not None:
        child = observation.child
        edges.append((child.caller_agent_name, child.child_agent_name, delegation_grant(child)))
        observation = observation.parent
    return tuple(reversed(edges))


def child_tool_runtime_context(
    context: ToolRuntimeContext,
    child: DelegationChild,
    *,
    config: Config,
) -> ToolRuntimeContext:
    """Rebind a caller's tool context to the child turn running here, carrying its persona as the cap on copies it authors.

    The child's turn carries the ID of its child run and names the caller's turn as its parent. It hides its tool calls
    whatever its caller's reply shows, so they never read as shown. ``config`` is the live config the child runs under:
    the caller's turn may hold an older snapshot, against which a prepared CLI catalog would refuse every call.
    """
    observation = _CHILD_RUN.get()
    assert observation is not None, "A child's tool context is built inside the child's run"
    # A model switch can rebuild the context without starting a new child turn.
    previous = observation.tool_context
    # A workflow self-copy keeps its caller's grant, but cannot regain team access once delegated.
    is_workflow_self_copy = (
        not context.is_delegated_child
        and delegation_grant(child) == "workflow"
        and child.child_agent_name == child.caller_agent_name
    )
    observation.tool_context = replace(
        context,
        agent_name=child.child_agent_name,
        config=config,
        active_model_name=child.model_name,
        target=replace(context.target, session_id=child.session_id),
        persona=child.persona,
        turn_id=observation.turn_id,
        parent_turn_id=context.turn_id,
        _background_worker=False,
        _memory_exposure_turn_id=(
            (context._memory_exposure_turn_id or context.turn_id) if context._memory_exposures is not None else None
        ),
        turn_restrictions=context.turn_restrictions.derived(),
        _delegated_child=not is_workflow_self_copy,
        tool_calls_shown=False,
        _matrix_reply_available=False,
        runtime_attachment_ids=(
            previous.runtime_attachment_ids
            if previous is not None
            else list(dict.fromkeys((*context.runtime_attachment_ids, *observation.retained_attachment_ids)))
        ),
        runtime_media_attachments=(
            previous.runtime_media_attachments if previous is not None else dict(context.runtime_media_attachments)
        ),
    )
    return observation.tool_context


def _paused_child_tools(observation: ChildRunObservation, caller: ToolRuntimeContext | None) -> PausedChildTools:
    context = observation.tool_context
    ids = observation.retained_attachment_ids
    if context is not None:
        ids = tuple(
            aid
            for aid in context.runtime_attachment_ids
            if (aid in ids or caller is None or not attachment_id_available_in_tool_runtime_context(caller, aid))
            and aid not in context.runtime_media_attachments
            and scoped_parent_attachment(context, aid) is not None
        )
    return PausedChildTools(ids, observation.parent_channel)


async def reserve_child_turn(
    child: DelegationChild,
    *,
    owner: ToolExecutionIdentity,
    runtime_paths: RuntimePaths,
) -> None:
    """Claim a turn and adopt an exact retained attempt if its parent snapshot is stale."""
    retained = await reserve_subagent_turn(child, owner=owner, runtime_paths=runtime_paths)
    if retained is not None:
        child.adopt_retained_attempt(retained)


async def note_child_run_id(
    child: DelegationChild,
    run_id: str,
    runtime_paths: RuntimePaths,
    *,
    model_name: str,
    requested_model_name: str | None = None,
) -> None:
    """Publish the exact attempt and the model it runs on before it can execute tools."""
    child.run_id = run_id
    model_changed = model_name != child.model_name
    if requested_model_name is not None:
        child.requested_model_name = requested_model_name
    elif model_changed:
        # A model switch during the run is what the child's follow-ups ask for next.
        child.requested_model_name = model_name
    if model_changed:
        child.model_name = model_name
        _publish(child.delegation_id, lambda feed: feed.model(model_name))
    await update_subagent_turn(child, runtime_paths)


async def start_child_turn(
    child: DelegationChild,
    *,
    parent_run_id: str | None,
    config: Config,
    runtime_paths: RuntimePaths,
    caller_execution_identity: ToolExecutionIdentity | None,
) -> None:
    """Create and bind the audit record before startup cancellation can propagate."""
    parent_delegation_id = running_child_id()

    async def create_record() -> None:
        locator = await start_child_record(
            child,
            parent_run_id=parent_run_id,
            config=config,
            runtime_paths=runtime_paths,
            caller_execution_identity=caller_execution_identity,
            parent_delegation_id=parent_delegation_id,
        )
        child.record_locator = locator.to_dict()

    await run_coroutine_until_complete(create_record())


async def settle_child_response(
    child: DelegationChild,
    response: RunRecord,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    approval_calls: Sequence[ApprovalCall] = (),
    paused_tools: PausedChildTools | None = None,
    undelivered_steers: int = 0,
) -> None:
    """Derive operational state from one exact run, then publish its audit view.

    A finished run hands over its terminal answer, or why it ended without one. A finished turn's usage is the run's
    with that of the turn's earlier runs, which its record
    carries (``prior_usage_by_run``), however many pauses and restarts lay between them. The child's cost prices that
    usage and adds what the subagent turns whose results the turn received cost (``price_child``), so settling the
    same run again sets the same cost.
    """
    if response.run_id != child.run_id or response.session_id != child.session_id:
        msg = "Delegation child response does not match its retained run"
        raise ValueError(msg)
    tokens, own_usd = await price_child(child, response, config, runtime_paths)
    _publish(child.delegation_id, lambda feed: feed.usage(tokens, own_usd))
    content = child_terminal_answer(response)
    reloaded = reload_stopped_child_result(child, response)
    decision = _restore_budget_outcome(child, response)
    stopped = "Child stopped at its cost limit." if decision == "stop" else reloaded
    reason = "cost_limit" if child.budget_stopped else "config_reload" if reloaded else response.loop_stop_reason
    child.runtime_facts = _response_facts(response, reason)
    if stopped and response.status != RunStatus.cancelled:
        child.status, child.result = "failed", response.unfinished_handoff(stopped)
    elif response.status == RunStatus.completed:
        child.status = "completed" if content is not None else "failed"
        child.result = content if content is not None else response.unfinished_handoff()
        if undelivered_steers:
            child.runtime_facts["undelivered_steers"] = undelivered_steers
    elif response.status == RunStatus.cancelled:
        child.status = "cancelled"
        child.result = response.unfinished_handoff()
    elif response.status == RunStatus.error:
        child.status = "failed"
        child.result = response.unfinished_handoff()
    else:
        child.status = "paused" if response.status == RunStatus.paused else "running"
        child.result = None
    await update_subagent_turn(child, runtime_paths, paused_tools=paused_tools)
    try:
        await record_child_response(
            child,
            response,
            config=config,
            runtime_paths=runtime_paths,
            approval_calls=approval_calls,
        )
    except DelegationRecordLimitError:
        # A full record keeps room for its terminal event, so a terminal child is settled without the remaining
        # ordinary events.
        if child.status not in TERMINAL_CHILD_STATUSES:
            raise
    if child.status in TERMINAL_CHILD_STATUSES:
        await finish_child_record(
            child,
            config=config,
            runtime_paths=runtime_paths,
            usage=child_response_usage(response),
        )


def child_terminal_answer(response: RunRecord) -> str | None:
    """Project the terminal answer, recovering an accepted peer answer folded into a summary."""
    metadata = response.metadata or {}
    fallback = metadata.get(WORKFLOW_PEER_CONTINUED_ANSWER) if metadata.get(WORKFLOW_PEER_CONTINUED) else None
    return response.terminal_answer(folded_answer=fallback if isinstance(fallback, str) else None)


def _restore_budget_outcome(child: DelegationChild, response: RunRecord) -> Literal["wrap_up", "stop"] | None:
    """Project the saved decision; live settlement may already have more current caller headroom."""
    decision = response.child_budget_stop
    child.budget_stopped = child.budget_stopped or (decision is not None)
    if decision is not None and child.budget_status is None:
        child.budget_status = (_saved_budget_facts(response) or {}) | caller_budget_headroom(None)
    return decision


def record_child_budget_stop(
    response: RunRecord,
    decision: Literal["wrap_up", "stop"],
    limit: BudgetLimit,
    *,
    workflow_scope: bool = False,
) -> None:
    """Attach the binding decision to the run before it is saved."""
    response.metadata = {
        **(response.metadata or {}),
        CHILD_BUDGET_STOP: {
            "decision": decision,
            "facts": limit.facts(),
            **({"workflow_scope": True} if workflow_scope else {}),
        },
    }


def _saved_budget_facts(response: RunRecord) -> BudgetStatus | None:
    stop = (response.metadata or {}).get(CHILD_BUDGET_STOP)
    if isinstance(stop, dict) and isinstance(facts := stop.get("facts"), dict):
        return binding_budget_facts(facts)
    return None


def _response_facts(response: RunRecord, reason: str | None) -> dict[str, int | float | str]:
    usage = turn_metrics(response)
    elapsed = usage.duration if usage is not None else None
    peak = reported_context_peak(response)
    return {
        **({"elapsed_seconds": round(elapsed, 3)} if elapsed is not None else {}),
        **({"steps": response.model_calls} if response.model_calls is not None else {}),
        **({"ctx_peak_tokens": peak} if peak is not None else {}),
        **({"stop_reason": reason} if reason is not None else {}),
    }


def _message_context_peak(messages: Sequence[Message]) -> int | None:
    return max(
        (
            context.tokens
            for message in messages
            if is_own_model_message(message)
            and isinstance(model := message.meta.model, ModelProvenance)
            and (
                context := message_context_tokens(
                    message,
                    provider=model.provider,
                    model_id=model.model_id,
                    configured_provider=None,
                )
            )
            is not None
        ),
        default=None,
    )


def reported_context_peak(record: RunRecord) -> int | None:
    """Return the largest reported context, including own requests a fold removed."""
    retained = (record.metadata or {}).get(CHILD_CONTEXT_PEAK)
    current = _message_context_peak(record.messages)
    return max(retained, current or 0) if type(retained) is int else current


async def finish_child_turn(
    child: DelegationChild,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    status: DelegationTerminalStatus | None = None,
    reason: str | None = None,
    interrupted_run: RunRecord | None = None,
) -> str:
    """Settle an interruption without overwriting an already retained terminal outcome.

    A child interrupted outside its run, such as one whose job was cancelled while it waited for an approval, is
    published with this outcome; one whose run already published its end has no feed left.
    """
    if status is not None and child.status not in TERMINAL_CHILD_STATUSES:
        child.status = status
        child.result = reason
        if interrupted_run is not None:
            decision = _restore_budget_outcome(child, interrupted_run)
            stop_reason = "cost_limit" if decision else "restart" if reason == RESTART_INTERRUPTION_REASON else status
            child.runtime_facts = _response_facts(interrupted_run, stop_reason)
            if reason == RESTART_INTERRUPTION_REASON and decision is not None:
                child.result = interrupted_run.unfinished_handoff("Restart interrupted the cost-limited child.")
            elif reason != RESTART_INTERRUPTION_REASON:
                # Recovery recognizes a continuable restart by its exact cause.
                child.result = interrupted_run.unfinished_handoff(reason)
    if child.status not in TERMINAL_CHILD_STATUSES:
        msg = f"Cannot finish active delegation: {child.delegation_id}"
        raise ValueError(msg)
    _publish(child.delegation_id, lambda feed: feed.status(child.status, result=child.result))
    await update_subagent_turn(child, runtime_paths)
    if not child.record_locator:
        return ""
    return await finish_child_record(child, config=config, runtime_paths=runtime_paths)


async def price_child(
    child: DelegationChild,
    response: RunRecord,
    config: Config,
    paths: RuntimePaths,
) -> tuple[tuple[int, int] | None, float | None]:
    """Set the turn's cost from its attempts and received subagents, returning its own usage for the activity feed."""
    return _price_child(child, await _read_child_billing(child, response, config, paths), config)


async def retained_child_own_usage(
    child: DelegationChild,
    response: RunRecord,
    config: Config,
    paths: RuntimePaths,
) -> tuple[tuple[int, int] | None, float | None, bool]:
    """Price a retained child turn without updating its receipts or the active budget."""
    evidence = await _read_child_billing(child, response, config, paths)
    return _price_own_spend(child, evidence, config)


async def _read_child_billing(
    child: DelegationChild,
    response: RunRecord,
    config: Config,
    paths: RuntimePaths,
    *,
    verify_paused: bool = False,
) -> Decoded[RunRecord]:
    """Read named predecessors, and verify the raw current row before admitting a paused turn."""
    live = Decoded(response, (response.metadata or {}).get(PROVIDER_CALLS_INCOMPLETE) is not True)
    if not verify_paused and not predecessor_run_ids(response.metadata):
        return live
    identity = child_execution_identity(child)

    def storage() -> ConversationStore:
        return open_child_storage(delegation_storage_config(config, child.storage_bindings), paths, identity)

    def read(store: ConversationStore) -> Decoded[RunRecord]:
        current = read_child_record(store, response.run_id, identity) if verify_paused else live
        if current.value is None or (verify_paused and current.value.status is not RunStatus.paused):
            return Decoded(response, False)
        retry_as = DelegationPendingError if verify_paused else None
        earlier = read_child_predecessor_calls(store, current.value, retry_as=retry_as)
        prior = current.value.prior_provider_calls
        merged = Decoded((*earlier.value, *prior.value), earlier.complete and prior.complete)
        return Decoded(replace(current.value, prior_provider_calls=merged), current.complete and merged.complete)

    try:
        with retry_checkpoint_read(DelegationPendingError) if verify_paused else nullcontext():
            return await run_session_storage_operation(storage, read, session_id=child.session_id)
    except checkpoint_read_errors():
        logger.exception("child_billing_checkpoint_unavailable", session_id=child.session_id)
        return Decoded(response, False)


def _price_own_spend(
    child: DelegationChild,
    evidence: Decoded[RunRecord],
    config: Config,
) -> tuple[tuple[int, int] | None, float | None, bool]:
    tokens, own_usd, unknown = child_own_usage(evidence.value, config)
    if not evidence.complete:
        own_usd = child.retained_own_cost(own_usd)
    return tokens, own_usd, unknown or not evidence.complete


def _price_child(
    child: DelegationChild,
    evidence: Decoded[RunRecord],
    config: Config,
) -> tuple[tuple[int, int] | None, float | None]:
    response = evidence.value
    tokens, own_usd, own_unknown = _price_own_spend(child, evidence, config)
    budget = current_run_cost_budget()
    if budget is not None:
        budget.set_unreadable(child.delegation_id, not evidence.complete)
    # Keep the larger receipt subtotal: a crash can leave either the snapshot or the run row behind.
    received = SubagentCost.from_metadata(response.metadata)
    costs = (child.subagents_cost_usd, received.usd)
    child.subagents_cost_usd = max((usd for usd in costs if usd is not None), default=None)
    known = [usd for usd in (own_usd, child.subagents_cost_usd) if usd is not None]
    child.cost_usd = sum(known) if known else None
    child.own_cost_unknown = own_unknown
    child.subagents_cost_unknown |= received.unknown
    if budget is not None and (observation := running_child_run()) is not None and observation.child is child:
        budget.record_spend(child.delegation_id, own_usd, is_child=True, unknown=own_unknown)
    return tokens, own_usd


def child_own_usage(
    record: RunRecord,
    config: Config,
) -> tuple[tuple[int, int] | None, float | None, bool]:
    """Return the input and output tokens the turn of ``record``'s run has used, its earlier runs included, and their cost.

    The input tokens are whole prompts, cached tokens included, so runs on providers that count their cache
    differently compare; the tokens are None for a record without usage. The cost is at ``config``'s prices, None
    when there is no known spend, and leaves out what the turn's subagents cost. The flag marks partial or unknown spend.
    """
    usage = project_turn_usage(record, config, scope="turn")
    tokens = None
    if usage.metrics is not None:
        input_tokens = prompt_input_tokens(
            usage.metrics,
            provider=record.model_provider,
            model_id=record.model,
            config=config,
        )
        tokens = (input_tokens, usage.metrics.tokens.output_tokens)
    return tokens, usage.ledger_cost_usd, usage.cost_unknown


def _record_child_spend(
    budget: RunCostBudget,
    observation: ChildRunObservation,
    record: RunRecord,
    config: Config,
) -> None:
    _, cost, unknown = child_own_usage(record, config)
    budget.record_spend(observation.child.delegation_id, cost, is_child=True, unknown=unknown)


def budget_for_child_admission(
    config: Config,
    *,
    parent_workflow_id: str | None = None,
) -> tuple[RunCostBudget | None, float, str | None]:
    """Charge the caller's completed request before checking whether it may start more child work.

    Tools dispatch after the loop updates usage in the live run record and before the next request hook runs.
    A workflow script's RPC uses its workflow's binding when there is no running child in context.
    """
    budget = current_run_cost_budget()
    observation = running_child_run()
    if budget is not None and observation is not None:
        caller = observation.running
        if observation.owns(caller):
            _record_child_spend(budget, observation, caller, config)
        key = observation.child.delegation_id
        return budget, budget.remaining_for_child(key), key
    if parent_workflow_id is not None and (binding := lookup_workflow_budget_binding(parent_workflow_id)) is not None:
        key = binding.scope_key or binding.parent_child_id
        return binding.budget, binding.budget.remaining_for_child(key), key
    return budget, inf if budget is None else budget.remaining_for_child(None), None


def receiving_budget_status(
    budget: RunCostBudget | None,
    *,
    scope_key: str | None,
    pending_receipts: PendingReceipts | None = None,
) -> BudgetStatus:
    """Show the receiver's own ledger and scoped admission headroom."""
    if budget is None:
        return caller_budget_headroom(None)
    status = budget.format_budget_status(scope_key=scope_key, pending_receipts=pending_receipts)
    del status["limiting_scope"]  # The binding scope belongs to the stop, not to its receiver.
    return status


def child_usage_hook(config: Config) -> BeforeRequestHook:
    """Return the loop hook that publishes what a child's turn has used so far before each request of its run.

    The loop has counted every request that ended by then in the run's record, so a request's usage shows once the
    tool calls it made have ended; the last request's shows when the attempt ends, however it ends
    (``child_run_context``). The hook does nothing outside a child's run, or for a run the child does not own, and a
    failure to publish is logged and never reaches the run.
    """

    async def publish_usage(state: LoopState) -> SendRequest | EndRun:
        observation, record = _CHILD_RUN.get(), state.record
        if observation is None or not observation.owns(record):
            return SendRequest()
        observation.running = record
        _publish_usage(observation, config)
        # The next hook can fold away these reports; retain the actual provider peak, not estimated request size.
        peak = _message_context_peak(state.messages)
        if peak is not None and peak > ((record.metadata or {}).get(CHILD_CONTEXT_PEAK) or 0):
            record.metadata = {**(record.metadata or {}), CHILD_CONTEXT_PEAK: peak}
        child = observation.child
        budget = current_run_cost_budget()
        if budget is None:
            return SendRequest()
        _record_child_spend(budget, observation, record, config)
        decision, stop = budget.child_limit_decision(child.delegation_id, request_index=state.request_index)
        if decision == "allow" or stop is None:
            return SendRequest()
        record_child_budget_stop(record, decision, stop)
        if decision == "stop":
            return EndRun("interrupted")
        state.no_tools = True
        state.offered = replace(state.offered, functions={})
        state.messages.append(
            Message(
                role="user",
                content=(
                    "[Steering update: cost limit reached] Stop using tools and immediately synthesize your "
                    "partial findings concisely. If the task asked for JSON, return only valid JSON matching its schema."
                ),
                meta=MessageMeta(parent_steering=True),
            ),
        )
        return SendRequest()

    return publish_usage


def delegation_cost_limit(value: object, *, remaining_usd: float) -> float | None:
    """Validate an explicit child cap and clamp it to the headroom used for admission."""
    limit = validate_max_cost_usd(value)
    # Admission handles exhausted budgets separately, including calls already in flight.
    return min(limit, remaining_usd) if limit is not None and remaining_usd > 0 else limit


async def child_tool_result(
    child: DelegationChild,
    text: str,
    receipt: str,
    *,
    failed: bool,
    request: ToolOutputFileRequest | None = None,
    handoff: str = "",
    saved_handoff: Callable[[], str] | None = None,
) -> str | dict[str, object]:
    """Render facts and handoff notes beside the answer or file receipt, not inside the artifact."""
    runtime = child.runtime_summary
    if failed and child.status not in TERMINAL_CHILD_STATUSES:
        runtime["status"] = "failed"
    extras = (
        {"budget_stopped": child.budget_status or {"cost_unknown": child.cost_unknown}} if child.budget_stopped else {}
    )
    if request is not None:
        # Drain an accepted file write before a cancelled delegation's cleanup can publish the terminal outcome.
        saved = await run_coroutine_until_complete(
            finalize_tool_output_file_async(replace(request, path=None) if failed else request, text),
        )
        if isinstance(saved, dict):
            notes = saved_handoff() if saved_handoff is not None else handoff
            return {
                "mindroom_tool_output": saved["mindroom_tool_output"]
                | {"runtime": runtime, "subagent_receipt": receipt, **extras, **({"handoff": notes} if notes else {})},
            }
    return json.dumps(
        {"result": text, "runtime": runtime, "receipt": receipt, **extras, **({"handoff": handoff} if handoff else {})},
        ensure_ascii=False,
    )


def child_steering_before_request_hook() -> BeforeRequestHook:
    """Append unread steering to the owning child run before sizing and checkpointing its request.

    A note carries the child's model the dispatch policy approved it for. The child can switch models before the
    note is delivered, so a note whose approved model pair differs from the child's current model is asked again
    before it joins the request; a denial drops the note instead of delivering it to the new route.
    """

    async def inject(state: LoopState) -> SendRequest:
        observation = _CHILD_RUN.get()
        if observation is None or not observation.owns(state.record) or observation.steering is None:
            return SendRequest()
        observation.steering.released.clear()
        if notes := observation.steering.drain():
            observation.inflight_steering = notes
            notes = await _recheck_steering_models(observation, notes)
            if notes:
                state.messages.append(
                    Message(
                        role="user",
                        content=format_steering_message(notes),
                        meta=MessageMeta(parent_steering=True),
                    ),
                )
                await record_child_steering(observation.audit, notes)
            observation.inflight_steering = ()
        return SendRequest()

    return inject


async def _recheck_steering_models(
    observation: ChildRunObservation,
    notes: tuple[SteeringNote, ...],
) -> tuple[SteeringNote, ...]:
    """Drop queued notes the dispatch policy would refuse on the child's current model.

    A note approved for one model must not reach a different one: when the child's requested or resolved model
    changed since the note was queued, the policy is asked again with the current pair, and a denial audits the
    note undelivered instead of appending it to the request.
    """
    child = observation.child
    current_requested, current_resolved = child.requested_model_name, child.model_name
    stale = [
        note
        for note in notes
        if not note.sender_id
        and (note.approved_requested_model, note.approved_resolved_model) != (current_requested, current_resolved)
    ]
    if not stale:
        return notes
    context = observation.tool_context
    snapshot = context.config if context is not None else observation.dispatch_config
    runtime_paths = context.runtime_paths if context is not None else observation.runtime_paths
    if snapshot is None or runtime_paths is None:
        if observation.audit is not None:
            await record_child_steering(observation.audit, stale, delivered=False)
        return tuple(note for note in notes if note not in stale)
    config = live_delegation_config(snapshot)
    owner_identity = child_execution_identity(child)
    delivered: list[SteeringNote] = []
    dropped: list[SteeringNote] = []
    for note in notes:
        if note not in stale:
            delivered.append(note)
            continue
        denial = await check_dispatch_policy(
            caller_name=note.caller_agent_name,
            agent_name=child.child_agent_name,
            task=note.message,
            config=config,
            runtime_paths=runtime_paths,
            execution_identity=replace(owner_identity, agent_name=note.caller_agent_name),
            depth=note.caller_depth,
            operation="steer",
            requested_model=current_requested,
            resolved_model=current_resolved,
            subagent_id=child.subagent_id,
            session_id=child.session_id,
            grant=delegation_grant(child),
            has_persona_override=child.persona is not None,
            has_tool_override=child.persona is not None and child.persona.tools is not None,
            dedicated_worker=child.dedicated_worker,
            has_fork=child.forked_from_subagent_id is not None or child.workflow_fork_policy is not None,
        )
        if denial is None:
            delivered.append(note)
        else:
            dropped.append(note)
    if dropped:
        await record_undelivered_child_steering(
            child,
            dropped,
            config=config,
            runtime_paths=runtime_paths,
        )
    return tuple(delivered)


async def remind_lead_about_jobs(state: LoopState) -> TextContinuation:
    """Give a lead one chance to collect its jobs before its answer ends their turn."""
    observation = _CHILD_RUN.get()
    if (
        observation is None
        or not observation.owns(state.record)
        or (lead := observation.job_turn) is None
        or lead.reminded
        or not state.can_request
        or state.no_tools
    ):
        return PassText()
    owner = child_execution_identity(lead.child)
    running, unread = lead.runtime.owned_job_counts(owner, lead.child.depth, lead.child.delegation_id)
    if not (running or unread):
        return PassText()
    lead.reminded = True
    return ContinueText(
        Message(
            role="user",
            content=(
                f"Subagents still running: {running}. Unread results: {unread}. "
                'Use job(action="wait") or job(action="collect") if you need them, '
                "or answer again to stop any remaining jobs."
            ),
            meta=MessageMeta(parent_steering=True),
        ),
    )


def child_steering_continue_hook() -> ContinueAfterTextHook:
    """Continue for pending steering, or atomically stop accepting it when the child is done."""

    async def continue_after_text(state: LoopState, _turn: TurnCompleted) -> TextContinuation:
        observation = _CHILD_RUN.get()
        if observation is None or not observation.owns(state.record) or observation.steering is None:
            return PassText()
        if not state.can_request:
            observation.steering.seal()
            return StopText()
        notes = observation.steering.pending_or_close()
        if not notes:
            return StopText()
        if any(note.sender_id for note in notes):
            return ContinueText(
                Message(
                    role="user",
                    content=(
                        "A message from another subagent arrived. Read it, then give the complete final answer again. "
                        "Only your last answer is returned."
                    ),
                    meta=MessageMeta(parent_steering=True),
                ),
            )
        return ContinueText()

    return continue_after_text


def _publish_usage(observation: ChildRunObservation, config: Config) -> None:
    """Publish what the child's turn has used as its live record counts it, unless the child has moved to a new run."""
    record = observation.running
    if observation.owns(record):
        _publish(
            observation.child.delegation_id,
            lambda feed: feed.usage(*child_own_usage(record, config)[:2]),
        )


def _publish(delegation_id: str, update: Callable[[ActivityFeed], object]) -> None:
    """Apply one update to a child's open feed, if any; a failure is logged and dropped, so it never reaches the child."""
    feed = ActivityFeed.find(delegation_id)
    if feed is None:
        return
    try:
        update(feed)
    except Exception:
        logger.exception("Sub-agent activity update failed", delegation_id=delegation_id)


def _subagent_sink(context: ToolRuntimeContext, observation: ChildRunObservation) -> SubagentSink | None:
    """Return the sink that streams the child's snapshots as frames to its caller's room.

    None outside a Matrix room or a managed runtime, in a silent turn, or when the operator has live frames off as
    the feed opens. Switching them off later does not stop an open feed. The account answering the caller's turn
    sends the frames through its bot's client at each send: a bot that logs in again has a new client, and a stopped
    bot has none.
    """
    orchestrator = context.orchestrator
    if (
        orchestrator is None
        or not context.room_id
        or context.silent
        or not context.current_config.defaults.streaming.live_frames
    ):
        return None
    account, room_id, previews = context.recipient, context.room_id, observation.previews
    homeserver_url = runtime_matrix_homeserver(context.runtime_paths)

    def client() -> nio.AsyncClient | None:
        bot = orchestrator.agent_bots.get(account)
        return None if bot is None else bot.client

    return lambda snapshot: subagent_frames.publish(
        account,
        room_id,
        replace(snapshot, model=model_payload(context.current_config, snapshot.model_name)),
        previews=previews,
        client=client,
        homeserver_url=homeserver_url,
    )


def _open_feed(observation: ChildRunObservation, context: ToolRuntimeContext | None) -> None:
    """Publish the attempt as running, to the sink of its caller's turn ``context`` or else on the feed a pause left.

    Switching live frames off does not stop a feed already open, so a resumed attempt without a sink keeps its feed's.
    """
    child, parent = observation.child, observation.parent
    # The outermost child of the chain was delegated by the agent in the room whose turn started it.
    root = parent
    while root is not None and root.parent is not None:
        root = root.parent
    try:
        sink = None if context is None else _subagent_sink(context, observation)
        if sink is None:
            _publish(child.delegation_id, lambda feed: feed.model(child.model_name))
            _publish(child.delegation_id, lambda feed: feed.status("running"))
        else:
            ActivityFeed.open(
                child,
                parent_delegation_id=None if parent is None else parent.child.delegation_id,
                root_caller_agent_name=(child if root is None else root.child).caller_agent_name,
                sink=sink,
            )
    except Exception:
        logger.exception("Sub-agent activity feed failed to open", delegation_id=child.delegation_id)


def _publish_exit(child: DelegationChild, *, cancelled: bool, reason: str) -> None:
    """Publish how an attempt ended: its settled pause or outcome, else cancelled or failed with ``reason``."""
    if child.status == "paused" or child.status in TERMINAL_CHILD_STATUSES:
        _publish(child.delegation_id, lambda feed: feed.status(child.status, result=child.result))
    elif cancelled and job_stopped_by_shutdown():
        # A restart or shutdown cut it short, which its job may continue; published here, as no later settlement may run.
        _publish(
            child.delegation_id,
            lambda feed: feed.status("failed", result=RESTART_INTERRUPTION_REASON, interrupted_by_restart=True),
        )
    else:
        _publish(child.delegation_id, lambda feed: feed.status("cancelled" if cancelled else "failed", result=reason))


def _child_shell_scratch(child: DelegationChild, runtime_paths: RuntimePaths) -> Path:
    """Share a scratch path across continuations of the same durable session."""
    if child.workflow_run_id is None:
        # Ordinary child sessions have no independent close operation; scratch belongs to their handle directory.
        return subagent_sessions_dir(runtime_paths) / f"{child.subagent_id}.scratch"
    return workflow_agent_scratch_dir(workflow_runs_dir(runtime_paths), child.workflow_run_id) / child.subagent_id


@asynccontextmanager
async def child_run_context(  # noqa: PLR0915 - Drain owned work before settling the attempt.
    child: DelegationChild,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    carried_cost: SubagentCost | None = None,
    resume: bool = False,
    steering: SteeringChannel | None = None,
    job_turn: ChildJobTurn | None = None,
    release_start_slot: Callable[[], None] | None = None,
) -> AsyncIterator[ChildRunObservation]:
    """Observe and audit one child attempt, then settle it even when its last buffered output fails to record.

    The attempt is published to its sub-agent sink as it starts and with how it ended, after its settlement, or at once
    as interrupted when a shutdown stopped it. ``carried_cost`` is what a job's continuation after a restart starts from
    having received; an attempt that resumes a stored run adds what that run's row holds (``_execute_child``).
    """
    started = monotonic()
    audit = await open_child_audit(child, config=config, runtime_paths=runtime_paths)
    parent = _CHILD_RUN.get()
    # The caller's context is current until the child's run rebinds it. A nested child's caller is a child, whose context
    # always hides its calls, so the nested child takes its parent's previews instead.
    context = get_tool_runtime_context()
    previews = parent.previews if parent is not None else context is not None and context.tool_calls_shown
    # Keep the pre-restart receipts unchanged for subsequent approval resumes of this turn.
    received = (
        SubagentCost(unknown=child.subagents_cost_unknown)
        if carried_cost is None
        else replace(
            carried_cost,
            receipts=carried_cost.receipts.copy(),
            received=carried_cost.received.copy(),
            direct=carried_cost.direct.copy(),
        )
    )
    if job_turn is not None:
        if job_turn.cost is None:
            job_turn.cost = received
        received = job_turn.cost
    retained = await load_paused_child_tools(child, runtime_paths) if resume else PausedChildTools()
    observation = ChildRunObservation(
        child,
        audit,
        parent=parent,
        steering=steering,
        job_turn=job_turn,
        previews=previews,
        subagent_cost=received,
        parent_channel=retained.parent_channel,
        retained_attachment_ids=retained.attachment_ids,
        dispatch_config=config,
        runtime_paths=runtime_paths,
        started_monotonic=started,
        release_start_slot=release_start_slot,
    )
    _open_feed(observation, context)
    budget = _register_child_budget(observation)
    token = _CHILD_RUN.set(observation)
    # What an attempt that settles no outcome is published with; the text its caller is handed for the same exit.
    cancelled, reason = False, "Delegated run ended without a retained terminal outcome."
    try:
        # The operator's current setting decides, not the snapshot the parent's response started with.
        live = live_delegation_config(config)
        placement = child_placement(child, live, runtime_paths)
        # The child's run collects what its subagents cost, a resumed run too, which has no turn of its own.
        # A parent's structured result request is for the delegation call, not the child's tools.
        async with shell_background_scope():
            with (
                run_cost_budget_scope(budget),
                agent_ai_policy_scope(live, child.caller_agent_name),
                agent_ai_policy_scope(live, child.child_agent_name),
                dedicated_worker_placement(child.session_id, placement),
                shell_scratch_scope(_child_shell_scratch(child, runtime_paths) if placement is None else None),
                receiving_subagent_cost(observation.subagent_cost),
                structured_tool_result(enabled=False),
            ):
                yield observation
    except BaseException as error:
        cancelled = isinstance(error, asyncio.CancelledError)
        reason = "Delegation cancelled." if cancelled else redact_sensitive_text(failure_text(error))
        raise
    finally:
        try:
            try:
                _finish_budget_attempt(budget, observation, config)
            finally:
                await flush_child_audit(audit)
        finally:
            try:
                response = observation.current_record()
                if job_turn is not None and (response is None or response.status != RunStatus.paused):
                    await job_turn.drain()
                child.subagents_cost_usd, child.subagents_cost_unknown = received.usd, received.unknown
                # The record won't accept more events after terminal settlement. An approval pause keeps the mailbox open.
                undelivered = observation.inflight_steering
                if steering is not None and (response is None or response.status != RunStatus.paused):
                    undelivered += steering.close()
                if undelivered:
                    await record_child_steering(audit, undelivered, delivered=False)
                    observation.inflight_steering = ()
                if response is not None:
                    await settle_child_response(
                        child,
                        response,
                        config=config,
                        runtime_paths=runtime_paths,
                        undelivered_steers=sum(not note.sender_id for note in undelivered),
                        paused_tools=_paused_child_tools(observation, context)
                        if response.status == RunStatus.paused
                        else None,
                    )
            finally:
                _CHILD_RUN.reset(token)
                # An attempt cancelled during a tool call reaches no further request and hands over no record.
                _publish_usage(observation, config)
                _publish_exit(child, cancelled=cancelled, reason=reason)


def _register_child_budget(observation: ChildRunObservation) -> RunCostBudget | None:
    """Keep workflow nodes under their scope cap, and ordinary delegates under their running parent."""
    child, parent = observation.child, observation.parent
    binding = None if child.workflow_run_id is None else lookup_workflow_budget_binding(child.workflow_run_id)
    budget = current_run_cost_budget() if binding is None else binding.budget
    parent_key = parent.child.delegation_id if parent is not None else None
    if parent_key is None and binding is not None:
        parent_key = binding.parent_child_id
    observation.caller_budget = budget
    observation.caller_budget_key = (binding.scope_key if binding is not None else None) or parent_key
    if observation.job_turn is not None and observation.job_turn.budget is not None:
        return observation.job_turn.budget
    if budget is None:
        if child.max_cost_usd is None:
            return None
        budget = RunCostBudget(child.max_cost_usd, child_budget_fraction=1)
        parent_key = None
    budget.register_child(
        child.delegation_id,
        parent_key,
        child.max_cost_usd,
        workflow_branch=child.workflow_branch,
        cap_parent=None if binding is None else binding.scope_key,
    )
    if observation.job_turn is not None:
        observation.job_turn.budget = budget
    return budget


def _finish_budget_attempt(budget: RunCostBudget | None, observation: ChildRunObservation, config: Config) -> None:
    if budget is None:
        return
    key = observation.child.delegation_id
    try:
        record = observation.current_record() or observation.running
        if observation.owns(record):
            _record_child_spend(budget, observation, record, config)
            if record.child_budget_stop is not None and (facts := _saved_budget_facts(record)) is not None:
                caller = observation.caller_budget
                status = receiving_budget_status(caller, scope_key=observation.caller_budget_key)
                if caller is None:
                    # Here the private ledger counts just this child and its descendants, not a caller cap.
                    status["child_spend_usd"] = budget.child_spend_usd
                observation.child.budget_status = facts | status
    finally:
        if observation.job_turn is None:
            budget.unregister_child(key)


def report_child_approval_wait(child: DelegationChild, *, awaiting: bool) -> None:
    """Show a paused child as awaiting the approvals its job asks for, or running again once they are decided."""
    _publish(child.delegation_id, lambda feed: feed.status("awaiting_approval" if awaiting else "running"))


def _report_child_activity(observation: ChildRunObservation, text: str) -> None:
    if not text:
        return
    observation.activity = append_bounded_text(observation.activity, text)
    report_tool_progress(REDACTION_FAILED if observation.activity is None else observation.activity)


async def observe_child_event(event: RunEvent) -> None:
    """Retain execution evidence and report the child's activity, to its caller and its feed, before auditing the event.

    The loop's events carry no run identity; they are the events of the child turn running in this context, whose
    terminal record, which ends the stream of every run that is not cancelled, names the run it ended. A terminal
    record the child does not own is neither its evidence nor in its audit.
    """
    observation = _CHILD_RUN.get()
    if observation is None:
        return
    delegation_id = observation.child.delegation_id
    if isinstance(event, TextDelta):
        _report_child_activity(observation, event.text)
        _publish(delegation_id, lambda feed: feed.text(event.text))
    elif isinstance(event, ToolStarted):
        # One start for the caller's progress and the feed's row, the first announcement's for a call that resumes
        # after a pause, so a caller can tell how long the call has run.
        started_at = observation.child.tool_started_at.setdefault(event.call.tool_call_id, time.time())
        started = datetime.fromtimestamp(started_at, UTC).strftime("%H:%M:%S")
        _report_child_activity(observation, f"\nCalling {event.call.tool_name} (started {started} UTC)\n")
        _publish(delegation_id, lambda feed: feed.tool_started(event, now=started_at))
    elif isinstance(event, ToolProgress):
        _publish(delegation_id, lambda feed: feed.tool_progress(event.tool_call_id, event.text))
        return
    elif isinstance(event, RunFinished):
        if not observation.owns(record := event.record):
            return
        observation.response = record
    elif isinstance(event, ToolCompleted):
        observation.child.tool_started_at.pop(event.call.tool_call_id, None)
        _publish(delegation_id, lambda feed: feed.tool_completed(event))
    else:
        return
    await record_child_event(observation.audit, event)


def delegation_grant(child: DelegationChild) -> _DelegationGrant:
    """Name the caller permission that authorizes this child: its delegate allowlist, or the workflow tool it runs under."""
    return "workflow" if child.workflow_run_id is not None else "delegate"


def reauthorize_child(
    child: DelegationChild,
    task: str,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity | None,
) -> Config | str:
    """Recheck a started child's saved model, storage scope, and caller's grant against live policy."""
    authorized = authorize_delegation(
        child.caller_agent_name,
        child.child_agent_name,
        task,
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=execution_identity,
        depth=child.depth - 1,
        saved_model=child.requested_model_name,
        grant=delegation_grant(child),
    )
    if not isinstance(authorized, str) and not delegation_storage_matches(authorized, child.storage_bindings):
        return SUBAGENT_STORAGE_CHANGED
    return authorized


def reload_stopped_child_result(child: DelegationChild, response: RunRecord) -> str | None:
    """Return what a child hands its caller when a config reload stopped its run ``response``, else None.

    The stopped run is stored completed, so a follow-up turn replays it, and names how its caller resumes the child.
    A run a refused call marked that ended another way, as one cancelled while its command still ran, was not stopped.
    """
    reason = (response.metadata or {}).get(CONFIG_RELOAD_CALL) if response.status == RunStatus.completed else None
    if reason is None or delegation_grant(child) != "delegate":
        # A workflow participant cannot be continued outside its workflow.
        return reason
    resume = f'continue_subagent(subagent_id="{child.subagent_id}", message="continue")'
    return f"{reason} Resume this subagent with {resume}."


def caller_grants_child(caller_name: str, agent_name: str, config: Config, grant: _DelegationGrant) -> bool:
    """Return whether the caller's current config still grants this child, by delegation or its workflow tool."""
    caller = config.agents.get(caller_name)
    if caller is None:
        return False
    if grant == "delegate":
        return agent_name in caller.delegate_to
    # The workflow tool is built in, so the built-in tools decide whether the caller is offered it. Which agents
    # a `workflow` run may run depends on its room, which only `workflow_runs_agent` is asked with.
    return grant in caller_toolkit_names(caller_name, config, builtin_tool_registry(), delegation_depth=0)


def workflow_runs_agent(caller_name: str, agent_name: str, config: Config, joined: bool | None) -> bool | None:
    """Return whether a workflow run of the caller may run the agent, apart from the requester's access to that agent.

    Itself and the agents it may delegate to, always. Any other agent while its bot is in the run's room, which
    *joined* says: None while that bot's rooms are not known, which is then the answer.
    """
    caller = config.agents.get(caller_name)
    return agent_name == caller_name or (caller is not None and agent_name in caller.delegate_to) or joined


class DelegationPendingError(Exception):
    """Whether a workflow run may run an agent cannot be told yet: the question is to be asked again."""


def bot_in_room(bot: AgentBot | None, room_id: str | None) -> bool | None:
    """Return whether *bot* is in the room, None while it does not know its rooms.

    A bot knows the rooms it is in once it has completed its first sync: one that is not built yet, or is still
    logging in, is starting as well.
    """
    if bot is None:
        return None
    client = bot.client
    if client is None or not bot.first_sync_complete:
        return None
    return room_id in client.rooms


def _run_runs_agent(caller_name: str, agent_name: str, config: Config, context: ToolRuntimeContext | None) -> bool:
    """Return whether a workflow run of the caller may run the agent now; raise while its bot cannot say yet.

    Where no orchestrator holds the bots, nobody can say whether the agent's own bot is in the room, which is no.
    """
    orchestrator = context.orchestrator if context is not None else None
    joined = (
        bot_in_room(orchestrator.agent_bots.get(agent_name), context.room_id)
        if context is not None and orchestrator is not None
        else False
    )
    runs = workflow_runs_agent(caller_name, agent_name, config, joined)
    if runs is None:
        msg = f"The bot of '{agent_name}' is still starting. Try again in a moment."
        raise DelegationPendingError(msg)
    return runs


def _answers_requester(grant: _DelegationGrant, requester_id: str, agent_name: str, *access: Any) -> bool:  # noqa: ANN401
    """Return whether the agent may reply to the requester; for a workflow run, raise while that is undecided."""
    try:
        options = {"require_resolved_membership": True} if grant == "workflow" else {}
        return is_sender_allowed_for_responder(requester_id, agent_name, *access, **options)
    except ReplyMembershipPendingError as exc:
        msg = f"Whether '{agent_name}' may reply to you is still loading. Try again in a moment."
        raise DelegationPendingError(msg) from exc


def _target_refusal(
    caller_name: str,
    agent_name: str,
    task: str,
    *,
    config: Config,
    grant: _DelegationGrant,
) -> str | None:
    """Return why this caller cannot start this target at all, before any requester check."""
    if not task.strip():
        return "Cannot delegate an empty task. Please provide a task description."
    caller = config.agents.get(caller_name)
    allowed_targets = caller.delegate_to if caller is not None else []
    if agent_name in allowed_targets or grant == "workflow":
        # Which agents a workflow may run depends on the requester and the room, which `authorize_delegation` sees.
        return None
    return f"Cannot delegate to '{agent_name}'. Allowed subagents: {', '.join(allowed_targets)}."


def live_delegation_config(config: Config) -> Config:
    """Return the live config that authorization and execution use, not a toolkit's or response's snapshot."""
    context = get_tool_runtime_context()
    if context is not None:
        return context.current_config
    detached = get_detached_requester_context()
    live = detached.config_provider() if detached is not None else None
    return live if live is not None else config


def _model_refusal(
    model: str | None,
    *,
    saved_model: str | None,
    allowed: list[str] | None,
    config: Config,
    runtime_paths: RuntimePaths,
    scope: ModelScope,
) -> str | None:
    if allowed is None:
        if model is not None and (not isinstance(model, str) or model not in config.models):
            reason = unsupported_level_message(config.models, model)
            detail = reason or f"Unknown model '{model}'"
            return f"Cannot delegate: {detail}."
        return None

    # A resumed child runs its saved choice, which can differ from the original call's model.
    effective = saved_model if saved_model is not None else model
    if effective is None:
        try:
            effective = resolve_turn_model(config, runtime_paths, scope, budget=None).requested_model_name
        except ModelPolicyError as error:
            return str(error)
    detail = "model is not allowed"
    if isinstance(effective, str) and split_model_reference(effective)[0] in allowed:
        if effective in config.models:
            return None
        if saved_model is None and model is not None:
            detail = unsupported_level_message(config.models, effective) or detail
    return f"Cannot delegate: {detail}."


def authorize_delegation(  # noqa: PLR0911
    caller_name: str,
    agent_name: str,
    task: str,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity | None,
    depth: int,
    model: str | None = None,
    saved_model: str | None = None,
    grant: _DelegationGrant = "delegate",
) -> Config | str:
    """Recheck the caller's current grant and requester authority, returning the live config."""
    refusal = _target_refusal(
        caller_name,
        agent_name,
        task,
        config=config,
        grant=grant,
    )
    if refusal is not None:
        return refusal

    runtime_context = get_tool_runtime_context()
    detached_context = get_detached_requester_context()
    if runtime_context is not None:
        active_config = runtime_context.current_config
        requester_id = runtime_context.requester_id
        authorization_room_id = runtime_context.room_id
        membership_index = runtime_context.require_agent_reply_memberships()
    elif (
        detached_context is not None
        and execution_identity is not None
        and execution_identity.channel in ("openai_compat", "headless")
        and execution_identity.requester_id == detached_context.requester_id
        and runtime_paths == detached_context.runtime_paths
    ):
        active_config = detached_context.config_provider()
        requester_id = detached_context.requester_id
        authorization_room_id = None
        membership_index = detached_context.agent_reply_memberships
    else:
        return f"Cannot delegate to '{agent_name}': requester authorization is unavailable."
    if active_config is None or agent_name not in active_config.agents:
        return f"Cannot delegate to '{agent_name}': that agent is not allowed to reply to you."
    if not caller_grants_child(caller_name, agent_name, active_config, grant) or (
        grant == "workflow" and not _run_runs_agent(caller_name, agent_name, active_config, runtime_context)
    ):
        return f"Cannot delegate to '{agent_name}': it is no longer an allowed target."
    # A workflow participant is the caller's own copy inside the caller's tool call, so the requester
    # the caller already serves, possibly only through a team's access, keeps that access. So does the copy of
    # itself that a workflow run's script runs; any other agent of a run must answer the requester, as a subagent.
    if (grant == "delegate" or (grant == "workflow" and agent_name != caller_name)) and not _answers_requester(
        grant,
        requester_id,
        agent_name,
        authorization_room_id,
        active_config,
        runtime_paths,
        membership_index,
    ):
        return f"Cannot delegate to '{agent_name}': that agent is not allowed to reply to you."
    if active_config.agents[agent_name].private is not None and not is_access_checked_requester_id(
        requester_id,
        active_config,
        runtime_paths,
    ):
        return f"Cannot delegate to '{agent_name}': a private agent runs only for a person or bot account."

    if depth >= MAX_DELEGATION_DEPTH:
        return "Cannot delegate: the maximum delegation depth was reached."
    location = execution_identity if execution_identity is not None else runtime_context
    refusal = _model_refusal(
        model,
        saved_model=saved_model,
        allowed=active_config.agents[caller_name].allowed_subagent_models,
        config=active_config,
        runtime_paths=runtime_paths,
        scope=ModelScope(
            entity=agent_name,
            room_id=location.room_id if location is not None else None,
            thread_id=location.resolved_thread_id if location is not None else None,
        ),
    )
    return refusal if refusal is not None else active_config


async def check_child_dispatch_policy(
    child: DelegationChild,
    *,
    task: str,
    operation: _DelegationOperation,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity | None,
) -> str | None:
    """Ask the live deny-only policy about an authorized child before admitting its work."""
    return await check_dispatch_policy(
        caller_name=child.caller_agent_name,
        agent_name=child.child_agent_name,
        task=task,
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=execution_identity,
        depth=child.depth - 1,
        operation=operation,
        grant=delegation_grant(child),
        requested_model=child.requested_model_name,
        resolved_model=child.model_name,
        subagent_id=child.subagent_id,
        session_id=child.session_id,
        has_persona_override=child.persona is not None,
        has_tool_override=child.persona is not None and child.persona.tools is not None,
        dedicated_worker=child.dedicated_worker,
        has_fork=child.forked_from_subagent_id is not None or child.workflow_fork_policy is not None,
    )


async def check_dispatch_policy(
    *,
    caller_name: str,
    agent_name: str,
    task: str,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity | None,
    depth: int,
    operation: _DelegationOperation,
    grant: _DelegationGrant = "delegate",
    requested_model: str | None = None,
    resolved_model: str | None = None,
    subagent_id: str | None = None,
    session_id: str | None = None,
    has_persona_override: bool = False,
    has_tool_override: bool = False,
    dedicated_worker: bool = False,
    has_fork: bool = False,
) -> str | None:
    """Refuse one delegation the plugins' ``delegation:before_dispatch`` hooks deny, else return None.

    Call this once ``authorize_delegation`` has returned the live config and before any child record, session, or job
    exists, so a denial creates nothing. The facts come from what MindRoom resolved, not from the call's arguments,
    and no plugin may change them: it can only refuse.
    """
    location = execution_identity if execution_identity is not None else get_tool_runtime_context()
    denial = await check_delegation_dispatch(
        execution_identity=execution_identity,
        config=config,
        runtime_paths=runtime_paths,
        delegation=DelegationDispatch(
            caller_agent_name=caller_name,
            target_agent_name=agent_name,
            operation=operation,
            task=task,
            requested_model=requested_model,
            resolved_model=resolved_model,
            room_id=location.room_id if location is not None else None,
            thread_id=location.resolved_thread_id if location is not None else None,
            requester_id=location.requester_id if location is not None else None,
            session_id=session_id,
            subagent_id=subagent_id,
            grant=grant,
            depth=depth,
            has_persona_override=has_persona_override,
            has_tool_override=has_tool_override,
            dedicated_worker=dedicated_worker,
            has_fork=has_fork,
        ),
    )
    if denial is None:
        return None
    logger.info(
        "Delegation policy denied a dispatch",
        caller_agent_name=caller_name,
        target_agent_name=agent_name,
        operation=operation,
        grant=grant,
        depth=depth,
    )
    return denial


def prepare_child_turn(
    caller_name: str,
    agent_name: str,
    task: str,
    *,
    owner: ToolExecutionIdentity,
    config: Config,
    runtime_paths: RuntimePaths,
    depth: int,
    budget_monitor: BudgetMonitor | None,
    model: str | None,
    agent_mode: AgentMode,
    previous: DelegationChild | None,
    persona: SubagentPersona | None,
    dedicated_worker: bool = False,
    worker_resource_profile: ScriptResourceProfileName | None = None,
    worker_sandbox: WorkerSandboxConfig | None = None,
    parent_tool_call_id: str = "",
    title: str = "",
    max_cost_usd: float | None = None,
    fork: SubagentForkCut | None = None,
) -> DelegationChild:
    """Prepare the same scoped fresh/follow-up turn for direct and native callers.

    A follow-up keeps the child's title, mode, persona, and worker choice. It keeps the requested model unless
    the caller names another; either choice is checked against the owner's budget.
    """
    delegation_id = uuid4().hex
    if previous is None:
        session_id = f"delegate:{caller_name}:{agent_name}:{delegation_id}"
        identity = replace(owner, agent_name=agent_name, session_id=session_id)
        subagent_id, previous_delegation_id = delegation_id, None
        forked_from_subagent_id = fork.source_subagent_id if fork is not None else None
        forked_at_turn = fork.at_turn if fork is not None else None
        bindings = fork.storage_bindings if fork is not None else {}
    else:
        session_id = previous.session_id
        identity = child_execution_identity(previous)
        subagent_id, previous_delegation_id = previous.subagent_id, previous.delegation_id
        model = previous.requested_model_name if model is None else model
        agent_mode, persona = previous.agent_mode, previous.persona
        dedicated_worker, worker_resource_profile, worker_sandbox = (
            previous.dedicated_worker,
            previous.worker_resource_profile,
            previous.worker_sandbox,
        )
        title = previous.title
        bindings = previous.storage_bindings
        forked_from_subagent_id, forked_at_turn = previous.forked_from_subagent_id, previous.forked_at_turn
    # Each turn checks the budget against the requested model, so a follow-up recovers once spend is under the cap.
    live = live_delegation_config(config)
    with agent_ai_policy_scope(live, caller_name), agent_ai_policy_scope(live, agent_name):
        turn_model = resolve_turn_model(
            config,
            runtime_paths,
            ModelScope(
                entity=agent_name,
                room_id=identity.room_id,
                thread_id=identity.resolved_thread_id,
                explicit=model,
            ),
            TurnBudget(monitor=budget_monitor, requester_id=owner.requester_id),
        )
    return DelegationChild(
        delegation_id=delegation_id,
        parent_tool_call_id=parent_tool_call_id,
        caller_agent_name=caller_name,
        child_agent_name=agent_name,
        task=task,
        title=title,
        session_id=session_id,
        run_id=uuid4().hex,
        model_name=turn_model.model_name,
        requested_model_name=turn_model.requested_model_name,
        depth=depth + 1,
        execution_identity=serialize_tool_execution_identity(identity),
        subagent_id=subagent_id,
        previous_delegation_id=previous_delegation_id,
        storage_bindings=bindings or freeze_delegation_storage(config, (caller_name, agent_name)),
        agent_mode=agent_mode,
        persona=persona,
        dedicated_worker=dedicated_worker,
        worker_resource_profile=worker_resource_profile,
        worker_sandbox=worker_sandbox,
        workflow_fork_policy=previous.workflow_fork_policy if previous is not None else None,
        forked_from_subagent_id=forked_from_subagent_id,
        forked_at_turn=forked_at_turn,
        max_cost_usd=max_cost_usd,
    )


async def workflow_call_prompt(child: DelegationChild) -> str | None:
    """Return the prompt of the workflow run's call that *child* is the agent of, None once nothing waits for it.

    The task of such a child is only the label of its call. The run keeps the prompt, and the run's engine, which
    the orchestrator of the current tool context holds, is asked for it.
    """
    context = get_tool_runtime_context()
    if child.workflow_run_id is None or context is None or context.orchestrator is None:
        return None
    return await context.orchestrator.workflow_engine.node_prompt(
        child.workflow_run_id,
        child.workflow_node_key,
        child.workflow_generation,
    )


@dataclass(frozen=True, slots=True)
class NodeAdmission:
    """The ledger and cap ancestry available for a workflow agent turn."""

    budget: RunCostBudget | None
    parent: str | None


@dataclass(frozen=True, slots=True)
class NodeAdmissionRefusal:
    """Why a workflow turn cannot start, with binding facts for budget decisions."""

    reason: str
    limit: BudgetLimit | None = None
    workflow_scope: bool = False
    status: Literal["cancelled", "failed"] = "cancelled"


async def workflow_node_admission(child: DelegationChild, job_id: str) -> NodeAdmission | NodeAdmissionRefusal:
    """Ask the workflow engine before continuing any retained workflow agent job."""
    context = get_tool_runtime_context()
    if context is None or context.orchestrator is None:
        msg = "The workflow engine is not ready to continue its agent."
        raise DelegationPendingError(msg)
    if (branch := child.workflow_branch) is None:
        return NodeAdmissionRefusal("Its workflow call has no saved node identity.")
    return await context.orchestrator.workflow_engine.admit_node_turn(*branch, job_id=job_id, child=child)


async def workflow_work_left(child: DelegationChild, job_id: str) -> float | None:
    """Return the remaining working time the workflow will give this job's next leg."""
    context = get_tool_runtime_context()
    branch = child.workflow_branch
    if branch is None or context is None or context.orchestrator is None:
        return None
    return await context.orchestrator.workflow_engine.node_work_left(*branch, job_id)


async def original_prompt(child: DelegationChild) -> str:
    """Return what the child's turn was first sent: its task, or for the agent of a workflow run its call's prompt."""
    prompt = await workflow_call_prompt(child)
    return child.task if prompt is None else prompt
