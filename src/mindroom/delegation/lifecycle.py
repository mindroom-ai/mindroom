"""Own child execution outcomes and publish their runtime and audit projections."""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from mindroom.agent_cli.session import CONFIG_RELOAD_CALL
from mindroom.agent_loop.model_loop import SendRequest
from mindroom.ai_run_metadata import model_payload, prior_usage_by_run, prompt_input_tokens, turn_usage
from mindroom.authorization import ReplyMembershipPendingError, is_sender_allowed_for_responder
from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.budgets.pricing import model_prices, run_cost_usd
from mindroom.config.models import unsupported_level_message
from mindroom.constants import MAX_DELEGATION_DEPTH, runtime_matrix_homeserver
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
    start_child_record,
)
from mindroom.delegation.cost import SubagentCost, receiving_subagent_cost, stored_receipts
from mindroom.delegation.parent_updates import ParentChannelState, scoped_parent_attachment
from mindroom.delegation.personas import caller_toolkit_names
from mindroom.delegation.records import DelegationRecordLimitError
from mindroom.delegation.sessions import (
    PausedChildTools,
    load_paused_child_tools,
    reserve_subagent_turn,
    update_subagent_turn,
    update_subagent_turn_sync,
)
from mindroom.delegation.state import (
    RESTART_INTERRUPTION_REASON,
    TERMINAL_CHILD_STATUSES,
    DelegationChild,
    child_execution_identity,
)
from mindroom.delegation.steering import format_steering_message
from mindroom.delegation.storage import freeze_delegation_storage
from mindroom.delegation.workers import child_placement
from mindroom.dispatch_source import SILENT_SCHEDULE_SOURCE_KIND
from mindroom.failure_text import failure_text
from mindroom.live_frames import subagents as subagent_frames
from mindroom.llm.events import RunFinished, TextDelta, ToolCompleted, ToolProgress, ToolStarted
from mindroom.llm.messages import Message, MessageMeta
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.logging_config import get_logger
from mindroom.redaction import redact_sensitive_text
from mindroom.requester_identity import is_access_checked_requester_id
from mindroom.room_model_policy import (
    RoomModelPolicy,
    RoomModelPolicyViolation,
    active_lock_policy,
    current_room_model_policy,
    intersect_policies,
    redirect_model_for_policy,
    resolve_origin_rooms_policy,
)
from mindroom.shell.background_scope import shell_background_scope
from mindroom.tool_jobs.control import job_stopped_by_shutdown
from mindroom.tool_system.progress import cap_report, report_tool_progress, structured_tool_result
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.room_policy import live_tool_room_policy, tool_origin_room_ids
from mindroom.tool_system.runtime_context import (
    attachment_id_available_in_tool_runtime_context,
    current_budget_monitor,
    get_detached_requester_context,
    get_tool_runtime_context,
)
from mindroom.tool_system.worker_routing import serialize_tool_execution_identity
from mindroom.turn_model import ModelScope, TurnBudget, resolve_turn_model
from mindroom.workers.placements import dedicated_worker_placement

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
    from typing import TypeGuard

    import nio

    from mindroom.agent_loop.model_loop import BeforeRequestHook, ContinueAfterTextHook, LoopState
    from mindroom.agent_modes import AgentMode
    from mindroom.bot import AgentBot
    from mindroom.budgets.monitor import BudgetMonitor
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.delegation.activity import SubagentSink
    from mindroom.delegation.state import DelegationTerminalStatus, SubagentPersona
    from mindroom.delegation.steering import SteeringChannel
    from mindroom.event_journal import ApprovalCall
    from mindroom.llm.events import RunEvent
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity
    from mindroom.workers.models import ScriptResourceProfileName, WorkerSandboxConfig

logger = get_logger(__name__)

type _DelegationGrant = Literal["delegate", "workflow"]


@dataclass
class ChildRunObservation:
    """Exact terminal evidence collected while one child response envelope runs, and the child's live audit.

    ``response`` is the terminal record of the child's latest run: the record its stream ended with when it ran in
    this context, completed, paused, or failed, else the outcome the envelope returned without running it. A child
    that is cancelled leaves no record here: the loop stores its terminal row, which the interruption reads, and the
    cancellation propagates to the driver.
    """

    child: DelegationChild
    audit: ChildAudit
    parent: ChildRunObservation | None = None
    steering: SteeringChannel | None = None
    parent_channel: ParentChannelState = field(default_factory=ParentChannelState)
    retained_attachment_ids: tuple[str, ...] = ()
    tool_context: ToolRuntimeContext | None = None
    response: RunRecord | None = None
    # The live record of the child's own run that last reached a request, in which the loop counts each request that
    # ends, a cut-off one too; what an attempt that hands over no terminal record, such as a cancelled one, used is
    # read here. Another run's loop in this context, such as a turn one of the child's tools runs, never replaces it.
    running: RunRecord | None = None
    # The tail of what the child said and which tools it called, reported as its caller's progress.
    activity: str = ""
    # The ID the child's turn carries in its hooks and tool calls, also across a continuation that starts a new run.
    turn_id: str = field(default_factory=lambda: uuid4().hex)
    # Whether the child's published tool rows carry previews: whether the turn in the room that started its chain shows
    # its tool calls.
    previews: bool = False
    # What the subagent turns whose results the child's run received cost, which its settlement adds to its own.
    subagent_cost: SubagentCost = field(default_factory=SubagentCost)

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


@contextmanager
def detached_child_run_scope() -> Iterator[None]:
    """Begin an independent library invocation without the caller's delegation ancestry."""
    token = _CHILD_RUN.set(None)
    try:
        yield
    finally:
        _CHILD_RUN.reset(token)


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
    observation.tool_context = replace(
        context,
        agent_name=child.child_agent_name,
        config=config,
        active_model_name=child.model_name,
        target=replace(context.target, session_id=child.session_id),
        persona=child.persona,
        turn_id=observation.turn_id,
        parent_turn_id=context.turn_id,
        tool_calls_shown=False,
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
        if (
            retained.dedicated_worker,
            retained.worker_resource_profile,
            retained.worker_sandbox,
        ) != (
            child.dedicated_worker,
            child.worker_resource_profile,
            child.worker_sandbox,
        ):
            msg = "Delegation worker placement no longer matches its retained session"
            raise RuntimeError(msg)
        child.run_id = retained.run_id
        child.model_name = retained.model_name


def note_child_run_id(
    child: DelegationChild,
    run_id: str,
    runtime_paths: RuntimePaths,
    *,
    model_name: str,
) -> None:
    """Publish the exact attempt and the model it runs on before it can execute tools."""
    child.run_id = run_id
    if model_name != child.model_name:
        # A model switch during the run is what the child's follow-ups ask for next.
        child.requested_model_name = model_name
        child.model_name = model_name
        _publish(child.delegation_id, lambda feed: feed.model(model_name))
    update_subagent_turn_sync(child, runtime_paths)


async def start_child_turn(
    child: DelegationChild,
    *,
    parent_run_id: str | None,
    config: Config,
    runtime_paths: RuntimePaths,
    caller_execution_identity: ToolExecutionIdentity | None,
    parent_delegation_id: str | None = None,
) -> None:
    """Create and bind the audit record before startup cancellation can propagate."""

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

    A finished run's result is what it hands over (``handover_content``), so a failed run's is why it failed, a run
    recovery cancelled hands over why, and a resumed run's is what it wrote before its pause and since, else the
    completion note. A finished turn's usage is the run's with that of the turn's earlier runs, which its record
    carries (``prior_usage_by_run``), however many pauses and restarts lay between them. The child's cost prices that
    usage and adds what the subagent turns whose results the turn received cost (``price_child``), so settling the
    same run again sets the same cost.
    """
    if response.run_id != child.run_id or response.session_id != child.session_id:
        msg = "Delegation child response does not match its retained run"
        raise ValueError(msg)
    tokens, own_usd = child_own_usage(response, config)
    _publish(child.delegation_id, lambda feed: feed.usage(tokens, own_usd))
    price_child(child, response, own_usd)
    content = response.handover_content
    if stopped := reload_stopped_child_result(child, response):
        child.status, child.result = "failed", stopped
    elif response.status == RunStatus.completed:
        child.status = "completed"
        child.result = content or "Agent completed the task but returned no content."
        if undelivered_steers:
            child.result += (
                f"\n\nNote: {undelivered_steers} parent steering message(s) arrived too late to be processed "
                "before this turn ended."
            )
    elif response.status == RunStatus.cancelled:
        child.status = "cancelled"
        child.result = content or "Delegation cancelled."
    elif response.status == RunStatus.error:
        child.status = "failed"
        child.result = content or "Delegation failed."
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
            usage=child_response_usage(response, tuple(prior_usage_by_run(response.metadata).values())),
        )


async def finish_child_turn(
    child: DelegationChild,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    status: DelegationTerminalStatus | None = None,
    reason: str | None = None,
) -> str:
    """Settle an interruption without overwriting an already retained terminal outcome.

    A child interrupted outside its run, such as one whose job was cancelled while it waited for an approval, is
    published with this outcome; one whose run already published its end has no feed left.
    """
    if status is not None and child.status not in TERMINAL_CHILD_STATUSES:
        child.status = status
        child.result = reason
    if child.status not in TERMINAL_CHILD_STATUSES:
        msg = f"Cannot finish active delegation: {child.delegation_id}"
        raise ValueError(msg)
    _publish(child.delegation_id, lambda feed: feed.status(child.status, result=child.result))
    await update_subagent_turn(child, runtime_paths)
    if not child.record_locator:
        return ""
    return await finish_child_record(child, config=config, runtime_paths=runtime_paths)


def price_child(child: DelegationChild, response: RunRecord, own_usd: float | None) -> None:
    """Set what the child's turn cost so far: ``own_usd`` (``child_own_usage``) plus what its subagents cost.

    That is the larger of what the handle kept and what run ``response``'s row stores: a crash leaves either behind.
    """
    costs = (child.subagents_cost_usd, SubagentCost(stored_receipts(response.metadata)).usd)
    child.subagents_cost_usd = max((usd for usd in costs if usd is not None), default=None)
    known = [usd for usd in (own_usd, child.subagents_cost_usd) if usd is not None]
    child.cost_usd = sum(known) if known else None


def child_own_usage(record: RunRecord, config: Config) -> tuple[tuple[int, int] | None, float | None]:
    """Return the input and output tokens the turn of ``record``'s run has used, its earlier runs included, and their cost.

    The input tokens are whole prompts, cached tokens included, so runs on providers that count their cache
    differently compare; the tokens are None for a record without usage. The cost is at ``config``'s prices, None
    when none of the usage is of a priced model, and leaves out what the turn's subagents cost.
    """
    usage = turn_usage(tuple(prior_usage_by_run(record.metadata).values()), record.metrics)
    provider, model_id = record.model_provider, record.model
    cost = run_cost_usd(usage, model_provider=provider, model_id=model_id, prices=model_prices(config))
    if usage is None:
        return None, cost
    input_tokens = prompt_input_tokens(usage, provider=provider, model_id=model_id, config=config)
    return (input_tokens, usage.tokens.output_tokens), cost


def child_usage_hook(config: Config) -> BeforeRequestHook:
    """Return the loop hook that publishes what a child's turn has used so far before each request of its run.

    The loop has counted every request that ended by then in the run's record, so a request's usage shows once the
    tool calls it made have ended; the last request's shows when the attempt ends, however it ends
    (``child_run_context``). The hook does nothing outside a child's run, or for a run the child does not own, and a
    failure to publish is logged and never reaches the run.
    """

    async def publish_usage(state: LoopState) -> SendRequest:
        observation, record = _CHILD_RUN.get(), state.record
        if observation is not None and observation.owns(record):
            observation.running = record
            _publish_usage(observation, config)
        return SendRequest()

    return publish_usage


def child_steering_before_request_hook() -> BeforeRequestHook:
    """Append unread steering to the owning child run before sizing and checkpointing its request."""

    async def inject(state: LoopState) -> SendRequest:
        observation = _CHILD_RUN.get()
        if observation is None or not observation.owns(state.record) or observation.steering is None:
            return SendRequest()
        if notes := observation.steering.drain():
            state.messages.append(
                Message(role="user", content=format_steering_message(notes), meta=MessageMeta(parent_steering=True)),
            )
            await record_child_steering(observation.audit, notes)
        return SendRequest()

    return inject


def child_steering_continue_hook() -> ContinueAfterTextHook:
    """Continue for pending steering, or atomically stop accepting it when the child is done."""

    def continue_after_text(state: LoopState, can_request: bool) -> bool:
        observation = _CHILD_RUN.get()
        if observation is None or not observation.owns(state.record) or observation.steering is None:
            return False
        if not can_request:
            observation.steering.seal()
            return False
        return not observation.steering.try_close_if_empty()

    return continue_after_text


def _publish_usage(observation: ChildRunObservation, config: Config) -> None:
    """Publish what the child's turn has used as its live record counts it, unless the child has moved to a new run."""
    record = observation.running
    if observation.owns(record):
        _publish(observation.child.delegation_id, lambda feed: feed.usage(*child_own_usage(record, config)))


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

    None outside a Matrix room or a managed runtime, in a silent schedule's turn, which shows nothing in the room while
    it runs, or when the operator has live frames off as the feed opens; switching them off later does not stop a feed
    already open. The account answering the caller's turn sends the frames, through its bot's client at each send: a
    bot that logs in again has a new client, and a stopped bot none.
    """
    orchestrator = context.orchestrator
    if (
        orchestrator is None
        or not context.room_id
        or context.source_kind == SILENT_SCHEDULE_SOURCE_KIND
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


@asynccontextmanager
async def child_run_context(
    child: DelegationChild,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    receipts: Mapping[str, float] | None = None,
    resume: bool = False,
    steering: SteeringChannel | None = None,
) -> AsyncIterator[ChildRunObservation]:
    """Observe and audit one child attempt, then settle it even when its last buffered output fails to record.

    The attempt is published to its sub-agent sink as it starts and with how it ended, after its settlement, or at once
    as interrupted when a shutdown stopped it. ``receipts`` is what a job's continuation after a restart starts from
    having received; an attempt that resumes a stored run adds what that run's row holds (``_execute_child``).
    """
    audit = await open_child_audit(child, config=config, runtime_paths=runtime_paths)
    parent = _CHILD_RUN.get()
    # The caller's context is current until the child's run rebinds it. A nested child's caller is a child, whose context
    # always hides its calls, so the nested child takes its parent's previews instead.
    context = get_tool_runtime_context()
    previews = parent.previews if parent is not None else context is not None and context.tool_calls_shown
    received = SubagentCost(dict(receipts or {}), unknown=child.subagents_cost_unknown)
    retained = await load_paused_child_tools(child, runtime_paths) if resume else PausedChildTools()
    observation = ChildRunObservation(
        child,
        audit,
        parent=parent,
        steering=steering,
        previews=previews,
        subagent_cost=received,
        parent_channel=retained.parent_channel,
        retained_attachment_ids=retained.attachment_ids,
    )
    _open_feed(observation, context)
    token = _CHILD_RUN.set(observation)
    # What an attempt that settles no outcome is published with; the text its caller is handed for the same exit.
    cancelled, reason = False, "Delegated run ended without a retained terminal outcome."
    try:
        # The operator's current setting decides, not the snapshot the parent's response started with.
        live_config = live_delegation_config(config)
        placement = child_placement(child, live_config, runtime_paths)
        room_id = child_execution_identity(child).room_id
        origins = tool_origin_room_ids(room_id, *child.origin_room_ids)
        # The child's run collects what its subagents cost, a resumed run too, which has no turn of its own.
        # A parent's structured result request is for the delegation call, not the child's tools.
        async with (
            live_tool_room_policy(live_config, runtime_paths, origins, context),
            shell_background_scope(),
        ):
            _enforce_child_model(child, live_config, runtime_paths, room_id)
            with (
                dedicated_worker_placement(child.session_id, placement),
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
            await flush_child_audit(audit)
        finally:
            try:
                child.subagents_cost_usd, child.subagents_cost_unknown = received.usd, received.unknown
                response = observation.current_record()
                # The record won't accept more events after terminal settlement. An approval pause keeps the mailbox open.
                undelivered = ()
                if steering is not None and (response is None or response.status != RunStatus.paused):
                    undelivered = steering.close()
                    await record_child_steering(audit, undelivered, delivered=False)
                if response is not None:
                    await settle_child_response(
                        child,
                        response,
                        config=config,
                        runtime_paths=runtime_paths,
                        undelivered_steers=len(undelivered),
                        paused_tools=_paused_child_tools(observation, context)
                        if response.status == RunStatus.paused
                        else None,
                    )
            finally:
                _CHILD_RUN.reset(token)
                # An attempt cancelled during a tool call reaches no further request and hands over no record.
                _publish_usage(observation, config)
                _publish_exit(child, cancelled=cancelled, reason=reason)


def report_child_approval_wait(child: DelegationChild, *, awaiting: bool) -> None:
    """Show a paused child as awaiting the approvals its job asks for, or running again once they are decided."""
    _publish(child.delegation_id, lambda feed: feed.status("awaiting_approval" if awaiting else "running"))


def _report_child_activity(observation: ChildRunObservation, text: str) -> None:
    if text:
        observation.activity = cap_report(observation.activity + text)
        report_tool_progress(observation.activity)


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


def accessed_entities(config: Config, recipient: str, actor: str) -> set[str]:
    """Return the entities the requester must still reach: a configured team's access grants its exact members.

    *recipient* is the bot that answers, and *actor* the agent that acts through it. An ordinary agent's bot is
    no grant for another agent, so both are asked for.
    """
    team = config.teams.get(recipient)
    if team is not None and actor in team.agents:
        return {recipient}
    return {recipient, actor}


def bot_in_room(bot: AgentBot | None, room_id: str | None) -> bool | None:
    """Return whether *bot* is in the room, None while it does not know its rooms.

    A bot knows the rooms it is in once it has completed its first sync: one that is not built yet, or is still
    logging in, is starting as well.
    """
    if bot is None or bot.client is None or not bot.first_sync_complete:
        return None
    return room_id in bot.client.rooms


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
    return _explicit_model_refusal(model, active_config, runtime_paths, authorization_room_id) or active_config


def _explicit_model_refusal(model: str | None, config: Config, paths: RuntimePaths, room_id: str | None) -> str | None:
    if model is None:
        return None
    if not isinstance(model, str) or model not in config.models:
        reason = unsupported_level_message(config.models, model)
        available_models = ", ".join(sorted(config.models))
        detail = reason or f"Unknown model '{model}'. Available models: {available_models}"
        return f"Cannot delegate: {detail}."
    policy = _delegation_policy(config, paths, tool_origin_room_ids(room_id))
    if policy is not None and not policy.allows_model(model):
        return f"Cannot delegate: model {model!r} is not permitted by the room model lock."
    return None


def _delegation_policy(config: Config, paths: RuntimePaths, origins: tuple[str, ...]) -> RoomModelPolicy | None:
    active = current_room_model_policy()
    return intersect_policies(
        active if isinstance(active, RoomModelPolicy) else None,
        resolve_origin_rooms_policy(config, paths, origins),
    )


def _enforce_child_model(child: DelegationChild, config: Config, paths: RuntimePaths, room_id: str | None) -> None:
    policy = active_lock_policy()
    if policy is None:
        return
    requested = child.requested_model_name
    if child.model_is_explicit and not policy.allows_model(requested):
        msg = f"Model {requested!r} is not permitted by the room model lock"
        raise RoomModelPolicyViolation(msg)
    if policy.allows_model(child.model_name):
        return
    if policy.allows_model(requested):
        msg = f"Budget fallback model {child.model_name!r} is not permitted by the room model lock"
        raise RoomModelPolicyViolation(msg)
    redirected = resolve_turn_model(
        config,
        paths,
        ModelScope(
            entity=child.child_agent_name,
            room_id=room_id,
            explicit=redirect_model_for_policy(config, paths, room_id, policy),
        ),
        TurnBudget(monitor=current_budget_monitor(), requester_id=child_execution_identity(child).requester_id),
    )
    child.model_name, child.requested_model_name = redirected.model_name, redirected.requested_model_name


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
    parent_requirement_id: str = "",
    title: str = "",
) -> DelegationChild:
    """Prepare the same scoped fresh/follow-up turn for direct and native callers.

    A follow-up keeps the title, mode, persona, and worker choice of the child it continues, and its requested model, checked
    again against the owner's budget.
    """
    delegation_id = uuid4().hex
    explicit = previous is None and model is not None
    if previous is None:
        session_id = f"delegate:{caller_name}:{agent_name}:{delegation_id}"
        identity = replace(owner, agent_name=agent_name, session_id=session_id)
        subagent_id, previous_delegation_id = delegation_id, None
    else:
        session_id = previous.session_id
        identity = child_execution_identity(previous)
        subagent_id, previous_delegation_id = previous.subagent_id, previous.delegation_id
        model, agent_mode, persona = previous.requested_model_name, previous.agent_mode, previous.persona
        dedicated_worker, worker_resource_profile, worker_sandbox = (
            previous.dedicated_worker,
            previous.worker_resource_profile,
            previous.worker_sandbox,
        )
        title = previous.title
    origins = tool_origin_room_ids(owner.room_id, identity.room_id, *(previous.origin_room_ids if previous else ()))
    # A prior choice is inherited on a follow-up, not a request to bypass a newer lock.
    if previous is not None:
        policy = _delegation_policy(config, runtime_paths, origins)
        if policy is not None and model is not None and not policy.allows_model(model) and not policy.is_fail_closed:
            model = redirect_model_for_policy(config, runtime_paths, identity.room_id, policy)
    # Each turn checks the budget against the requested model, so a follow-up recovers once spend is under the cap.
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
        origin_room_ids=origins,
        model_is_explicit=explicit,
        parent_requirement_id=parent_requirement_id,
        storage_bindings=freeze_delegation_storage(config, (caller_name, agent_name)),
        agent_mode=agent_mode,
        persona=persona,
        dedicated_worker=dedicated_worker,
        worker_resource_profile=worker_resource_profile,
        worker_sandbox=worker_sandbox,
    )


def workflow_call_prompt(child: DelegationChild) -> str | None:
    """Return the prompt of the workflow run's call that *child* is the agent of, None once nothing waits for it.

    The task of such a child is only the label of its call. The run keeps the prompt, and the run's engine, which
    the orchestrator of the current tool context holds, is asked for it.
    """
    context = get_tool_runtime_context()
    if child.workflow_run_id is None or context is None or context.orchestrator is None:
        return None
    return context.orchestrator.workflow_engine.node_prompt(
        child.workflow_run_id,
        child.workflow_node_key,
        child.workflow_generation,
    )


def original_prompt(child: DelegationChild) -> str:
    """Return what the child's turn was first sent: its task, or for the agent of a workflow run its call's prompt."""
    return workflow_call_prompt(child) or child.task
