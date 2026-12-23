"""Run subagents: the children a paused run's delegation calls wait on, and the child a subagent call's job runs."""

from __future__ import annotations

import asyncio
import json
from contextlib import AsyncExitStack, nullcontext
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple, NotRequired, TypedDict, Unpack, cast
from uuid import uuid4

from mindroom.agent_loop.build import tool_owners_by_agent
from mindroom.agent_loop.model_loop import ModelCallBudget
from mindroom.agents import create_agent
from mindroom.approval.placement import approval_tool_digest
from mindroom.approval.receipt_readers import add_approval_receipt_reader, approval_receipt_call_ids
from mindroom.approval.resume import ResumeDecisions, ResumeRunner, approval_decisions, forward_resume
from mindroom.approval.tool_approval import tool_may_require_approval
from mindroom.approval.tool_owners import required_approval_tool_names, validate_approval_tool_owners
from mindroom.delegation.audit import record_undelivered_child_steering
from mindroom.delegation.background import DELEGATION_VETOED_KEY, child_snapshot, delegation_job, delegation_outcome
from mindroom.delegation.cost import SubagentCost, receive_subagent_cost, subagent_cost_metadata
from mindroom.delegation.fork_policy import FORK_POLICY, SessionForkError, executed_fork_policy, validate_fork_policy
from mindroom.delegation.forking import seed_fork_child
from mindroom.delegation.hooks import after_delegation, before_delegation
from mindroom.delegation.job_approvals import request_child_approvals
from mindroom.delegation.lifecycle import (
    DelegationPendingError,
    authorize_delegation,
    budget_for_child_admission,
    child_run_context,
    child_tool_result,
    child_tool_runtime_context,
    delegation_cost_limit,
    finish_child_turn,
    live_delegation_config,
    note_child_run_id,
    observe_child_event,
    original_prompt,
    prepare_child_turn,
    reauthorize_child,
    reserve_child_turn,
    settle_child_response,
    start_child_turn,
)
from mindroom.delegation.parent_updates import ParentChannelState, parent_channel_result
from mindroom.delegation.recovery import confirmation_call_ids, interrupt_child, interrupt_stopped_child, read_child_run
from mindroom.delegation.sessions import SubagentSessionError, load_retained_subagent_turn, subagent_liveness
from mindroom.delegation.state import (
    DELEGATION_FUNCTIONS,
    DELEGATION_STATE_KEY,
    DelegationChild,
    DelegationExecutor,
    DelegationPendingTool,
    DelegationState,
    child_call_id,
    child_card_id,
    child_execution_identity,
    child_scope,
    delegation_card_id,
    member_call_id,
)
from mindroom.delegation.steering import steering_channel
from mindroom.delegation.storage import freeze_delegation_storage
from mindroom.delegation.targets import DelegationTarget, resolve_delegation_target
from mindroom.delegation.workers import validate_sandbox_target
from mindroom.failure_text import failure_text
from mindroom.history.summarizer import summary_config_guard
from mindroom.knowledge.utils import resolve_agent_knowledge_access_async
from mindroom.llm.events import RunFinished, ToolCompleted, ToolStarted
from mindroom.llm.runs import (
    RunRecord,
    RunRequirement,
    RunStatus,
    TeamRunRecord,
    ThreadWorkerPlacementChangedError,
    ToolExecution,
)
from mindroom.logging_config import get_logger
from mindroom.redaction import redact_sensitive_text
from mindroom.response_turn import (
    ResponsePausedForApproval,
    apply_exact_approval_decisions,
    own_approved_calls,
    paused_attempt_from_response,
    pending_approval_requirements,
)
from mindroom.run_storage import RunStorage, TerminalRecord
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.checkpoint import retry_checkpoint_read
from mindroom.session_storage.lanes import run_session_storage_operation
from mindroom.tool_jobs.background_after import BACKGROUND_AFTER, application_arguments, read_background_after
from mindroom.tool_jobs.control import job_owns_execution, job_stopped_by_shutdown
from mindroom.tool_jobs.runtime import parent_channel
from mindroom.tool_jobs.settings import toolkit_is_background_excluded
from mindroom.tool_system.context_bound_streams import callback_event_stream, closing_async_stream
from mindroom.tool_system.context_scope import (
    current_budget_monitor,
    get_detached_requester_context,
    get_tool_runtime_context,
)
from mindroom.tool_system.output_files import (
    ToolOutputFilePolicy,
    ToolOutputFileRequest,
    finalize_tool_output_file,
    prepare_tool_output_file,
)
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.tool_function import (
    OUTPUT_PATH_ARGUMENT,
    POLICY_CONFIRMATION_APPROVAL_TYPE,
    normalize_output_path_argument,
)
from mindroom.turn_continuation import continuation_decision_from_tools, stopped_calls
from mindroom.turn_model import ModelScope, resolve_turn_model
from mindroom.usage.turn_storage import prior_approval_provider_calls
from mindroom.workers.placements import placement_for_session

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
    from contextlib import AbstractContextManager

    from mindroom.approval.resume import ContinueRun, ResumeEvents
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.delegation.lifecycle import ChildRunObservation
    from mindroom.delegation.state import (
        ChildResponseRunner,
        DelegationTerminalStatus,
    )
    from mindroom.delegation.steering import SteeringChannel
    from mindroom.event_journal.approval_calls import ApprovalCall
    from mindroom.knowledge.refresh_scheduler import KnowledgeRefreshScheduler
    from mindroom.llm.events import RunEvent
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.session_storage.store import ConversationStore
    from mindroom.session_storage.types import ConversationSession
    from mindroom.tool_jobs.runtime import BackgroundOutcome, JobSpec, ToolJobRuntime
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = [
    "advance_hidden_delegation_call",
    "answered_delegation_calls",
    "delegation_call_job",
    "drive_delegation_stream",
    "refuse_hidden_delegation_call",
    "resume_from_approval",
]

logger = get_logger(__name__)


class _DelegationOptions(TypedDict):
    """Explicit dependencies shared by blocking and streaming delegation drivers."""

    agent_name: str
    run_child: ChildResponseRunner
    config: Config
    runtime_paths: RuntimePaths
    execution_identity: ToolExecutionIdentity | None
    delegation_depth: NotRequired[int]
    refresh_scheduler: NotRequired[KnowledgeRefreshScheduler | None]
    approval_calls: NotRequired[Sequence[ApprovalCall] | None]
    tag_call_event: NotRequired[_CallEventTag]


# How the driver's own event about the delegation call a requirement holds enters its stream; a team names the member
# whose run made the call there, which only the requirement knows, since members number their calls independently.
type _CallEventTag = Callable[[RunRequirement, ToolStarted | ToolCompleted], RunEvent]


def _untagged(_requirement: RunRequirement, event: ToolStarted | ToolCompleted) -> RunEvent:
    return event


@dataclass(frozen=True)
class _ChildOutcome:
    """Retained outcome and executable ownership observed by its actual envelope."""

    response: RunRecord
    toolkit_owners: Mapping[tuple[str, str], str]
    parent_channel: ParentChannelState = field(default_factory=ParentChannelState)


def _delegation_call(requirement: RunRequirement) -> bool:
    tool = requirement.tool_execution
    return tool.tool_name in DELEGATION_FUNCTIONS and bool(tool.external_execution_required)


def _external_requirements(response: AnyRunRecord) -> list[RunRequirement]:
    """Return the run's delegation calls still waiting for their answers."""
    return [item for item in response.requirements if _delegation_call(item) and item.needs_external_execution]


def _has_delegation_state(response: AnyRunRecord) -> bool:
    """Return whether the native delegation driver owns this run's pause."""
    return bool(_external_requirements(response) or (response.metadata or {}).get(DELEGATION_STATE_KEY))


class _ApprovalResume(NamedTuple):
    """Where a saved approval's paused run resumes from, and the decided calls its delegation driver still answers."""

    events: AsyncIterator[RunEvent]
    driver_calls: Sequence[ApprovalCall] | None


def resume_from_approval[R: AnyRunRecord](
    persisted: R,
    approval_calls: Sequence[ApprovalCall],
    continue_parent: ContinueRun[R],
    runtime_paths: RuntimePaths,
) -> _ApprovalResume:
    """Return how the paused run ``persisted`` resumes with a saved approval's decided calls.

    A run the delegation driver owns resumes through it, with the decisions on its children's calls; any other run
    resumes with the decisions on its own calls, and the driver continues it if it then pauses on a delegation.
    """
    if _has_delegation_state(persisted):
        return _ApprovalResume(_stored_run(persisted), approval_calls)
    decisions = approval_decisions(approval_calls, persisted.requirements, runtime_paths)
    return _ApprovalResume(continue_parent.events(persisted, decisions), None)


async def _stored_run(record: AnyRunRecord) -> AsyncIterator[RunEvent]:
    """Yield a stored run as the end of a stream, for the driver to continue."""
    yield RunFinished(record)


def answered_delegation_calls(response: AnyRunRecord) -> dict[tuple[str | None, str], str]:
    """Return the answer each delegation call of a paused run already holds, by its member and call id.

    The member is the one whose run waits for the call, None for the run's own; a team's members number their calls
    independently, so a call id alone does not name a call, as the driver's own keys say.
    """
    return {
        (requirement.member_agent_id, requirement.tool_execution.tool_call_id): answer
        for requirement in response.requirements
        if _delegation_call(requirement) and (answer := requirement.tool_execution.result) is not None
    }


def _awaiting_answers[R: AnyRunRecord](response: R) -> R:
    """Return a copy of ``response`` with its delegation calls waiting again, for the continuation that answers them.

    The loop answers an external call only from the results it is handed, under its exact-coverage check.
    """
    awaiting = deepcopy(response)
    for requirement in awaiting.requirements:
        if _delegation_call(requirement):
            requirement.tool_execution.result = None
    return awaiting


async def _persist_delegation_state(
    store: ConversationStore | None,
    session: ConversationSession,
    response: AnyRunRecord,
    state: DelegationState,
) -> None:
    """Save native child ownership on its real parent run, including hidden calls, in ``store`` and ``session``.

    A paused run is saved whole, since its delegation calls carry the child answers and the ids their children are
    kept under, and so is each paused member run of a team, which holds its own delegation calls; neither touches the
    usage ledger: the loop recorded each run's usage when it stored the pause, and records the continuation's when
    that ends. Any other run, such as a minimal-mode turn's checkpoint or a continued run, or a paused run the store
    holds as final, gets only its delegation key. ``session`` then holds the run as stored.
    """
    # A run that gets only its delegation key, such as a minimal-mode checkpoint an approval recovery resumes, bypasses
    # the save that stores what its turn's subagents cost, so the key carries it too.
    changes = {DELEGATION_STATE_KEY: state.to_dict(), **subagent_cost_metadata(response.metadata)}
    response.metadata = {**(response.metadata or {}), **changes}
    if store is None:
        msg = "Durable delegation requires persisted session storage"
        raise RuntimeError(msg)
    # The copy is taken before the lane is awaited, so the row lands as it was handed over, whatever the driver
    # changes on the record while the lane is busy.
    handed_over = deepcopy(response)

    def persist(opened: ConversationStore) -> None:
        paused = handed_over.status is RunStatus.paused
        if not paused or opened.save_run(session, handed_over, record_usage=False) == "final":
            opened.patch_run_metadata(session.session_id, handed_over.run_id, changes, session=session)
        elif isinstance(handed_over, TeamRunRecord):
            for member in handed_over.member_responses:
                opened.save_run(session, member, record_usage=False)

    await run_session_storage_operation(lambda: store, persist, session_id=session.session_id)


async def _adopt_owned_retained_attempt(
    child: DelegationChild,
    runtime_paths: RuntimePaths,
    owner: ToolExecutionIdentity,
) -> bool:
    """Verify the exact retained handle before acting on a child from parent metadata."""
    try:
        retained = await load_retained_subagent_turn(child, runtime_paths, owner=owner)
    except SubagentSessionError:
        return False
    if retained is None:
        return False
    child.adopt_retained_attempt(retained)
    return True


async def _run_child(
    child: DelegationChild,
    *,
    run_child: ChildResponseRunner,
    config: Config,
    runtime_paths: RuntimePaths,
    refresh_scheduler: KnowledgeRefreshScheduler | None,
    approval_calls: Sequence[ApprovalCall] | None,
    fresh: bool,
    prompt: str | None = None,
    carried_cost: SubagentCost | None = None,
    steering: SteeringChannel | None = None,
) -> _ChildOutcome:
    """Run the reserved child in its execution scope; the caller holds its liveness through settlement.

    ``approval_calls`` are the decided calls a paused child resumes with, or None when no approval answers it; they
    name the child's calls by its own ids, as ``child_call_id`` gives them, and so does a bound approval receipt within
    the scope. ``prompt`` is what a fresh child's first response is sent in place of its task, and ``carried_cost`` what
    its turn starts from having received.
    """
    async with child_run_context(
        child,
        config=config,
        runtime_paths=runtime_paths,
        carried_cost=carried_cost,
        resume=not fresh,
        steering=steering,
    ) as observation:
        guard: AbstractContextManager[None] = nullcontext()
        # Both new work and approved resumes cross this boundary; receipt-only recovery does not.
        if child.workflow_fork_policy is not None:
            check_config = partial(validate_fork_policy, child)
            check_config(config)
            live = live_delegation_config(config)
            if live is not config:
                check_config(live)
            # Compaction can select a new config snapshot between provider requests in the same turn.
            guard = summary_config_guard(child.session_id, check_config)
        with guard, approval_receipt_call_ids(partial(child_call_id, child.delegation_id)):
            response = await _execute_child(
                child,
                observation=observation,
                run_child=run_child,
                config=config,
                runtime_paths=runtime_paths,
                refresh_scheduler=refresh_scheduler,
                approval_calls=approval_calls,
                fresh=fresh,
                prompt=prompt,
                carried_cost=carried_cost,
            )
        # The child's latest record: the one its run's stream ended with, or, for a child that did not run, the one
        # retained for it.
        observation.response = response.response
        return replace(response, parent_channel=observation.parent_channel)


def _require_child_context(
    identity: ToolExecutionIdentity,
    runtime_paths: RuntimePaths,
    *,
    allow_detached: bool,
) -> ToolRuntimeContext | None:
    context = get_tool_runtime_context()
    if context is not None:
        matches = (context.requester_id, context.room_id) == (identity.requester_id, identity.room_id)
    else:
        authority = get_detached_requester_context()
        matches = (
            allow_detached
            and identity.channel == "headless"
            and identity.room_id is None
            and authority is not None
            and authority.runtime_paths == runtime_paths
            and authority.requester_id == identity.requester_id
        )
    if not matches:
        msg = "Delegation requester context does not match its retained wait"
        raise RuntimeError(msg)
    return context


async def _execute_child(  # noqa: C901, PLR0911 - fresh and retained turns share the execution boundary
    child: DelegationChild,
    *,
    observation: ChildRunObservation,
    run_child: ChildResponseRunner,
    config: Config,
    runtime_paths: RuntimePaths,
    refresh_scheduler: KnowledgeRefreshScheduler | None,
    approval_calls: Sequence[ApprovalCall] | None,
    fresh: bool,
    prompt: str | None,
    carried_cost: SubagentCost | None,
) -> _ChildOutcome:
    """Start a fresh envelope or resume the exact stored child under its own scope."""
    identity = child_execution_identity(child)
    context = _require_child_context(identity, runtime_paths, allow_detached=fresh)
    if fresh:
        return await _start_child_envelope(
            child,
            observation,
            run_child,
            config,
            runtime_paths,
            prompt=child.task if prompt is None else prompt,
            refresh_scheduler=refresh_scheduler,
        )
    assert context is not None
    persisted = await _await_checkpoint(partial(read_child_run, child, config, runtime_paths))
    if persisted is None:
        msg = "Delegated run was interrupted before retaining an outcome"
        raise RuntimeError(msg)
    # The attempt goes on collecting from what the turn's earlier attempts, before its pauses, received.
    observation.subagent_cost.add_stored(persisted.metadata)
    if persisted.status != RunStatus.paused or approval_calls is None:
        # A retained pause must never acquire ownership from a later reconstruction.
        return _ChildOutcome(persisted, {})
    if child.worker_sandbox is not None:
        active_placement = placement_for_session(child.session_id)
        if (
            active_placement is None
            or active_placement.subagent_id != child.subagent_id
            or active_placement.resource_profile != child.worker_resource_profile
            or active_placement.sandbox != child.worker_sandbox
        ):
            msg = "Sandboxed subagent placement does not match its retained child before approval resume"
            raise RuntimeError(msg)
    child_context = child_tool_runtime_context(context, child, config=config)
    persisted.check_thread_worker_key(child_context.worker_target().thread_worker_key)
    approved_calls = own_approved_calls(persisted, approval_calls)
    required_tool_names = await required_approval_tool_names(
        child.child_agent_name,
        approved_calls,
        config=config,
        runtime_paths=runtime_paths,
        tools=context.plugins.tools,
        execution_identity=identity,
        delegation_depth=child.depth,
        runtime_toolkits=(
            ("workflow_peers",)
            if child.workflow_run_id and child.workflow_node_key and child.worker_sandbox is None
            else ()
        ),
    )
    observation.running = persisted
    observation.restore_approval_spend(carried_cost)
    if (refused := await _stop_before_approved_tools(observation, persisted, config, runtime_paths)) is not None:
        return _ChildOutcome(refused, {})
    await settle_child_response(
        child,
        persisted,
        config=config,
        runtime_paths=runtime_paths,
        approval_calls=approval_calls,
    )
    knowledge = (
        None
        if child.worker_sandbox is not None
        else (
            await resolve_agent_knowledge_access_async(
                child.child_agent_name,
                config,
                runtime_paths,
                refresh_scheduler=refresh_scheduler,
                execution_identity=identity,
                only=child.persona.kept_knowledge if child.persona is not None else None,
            )
        ).knowledge
    )
    store, session = await run_session_storage_operation(
        partial(create_session_storage, child.child_agent_name, config, runtime_paths, execution_identity=identity),
        lambda opened: (opened, opened.load_session(child.session_id)),
        session_id=child.session_id,
    )
    if session is None:
        msg = "Delegated run's session is no longer available"
        raise RuntimeError(msg)
    build = await asyncio.to_thread(
        create_agent,
        child.child_agent_name,
        config,
        runtime_paths,
        identity,
        model=resolve_turn_model(
            config,
            runtime_paths,
            ModelScope(entity=child.child_agent_name, explicit=child.model_name),
            None,
        ),
        knowledge=knowledge,
        plugins=context.plugins,
        refresh_scheduler=refresh_scheduler,
        delegation_depth=child.depth,
        supports_native_tool_approval=True,
        include_interactive_questions=False,
        tool_function_filter=context.tool_function_filter,
        required_tool_names=required_tool_names,
        persona=child.persona,
        require_persona_tool_routes=False,
        worker_sandbox=child.worker_sandbox,
        delegation_executor=DelegationExecutor(run_child=run_child, build_job=delegation_call_job),
    )
    toolkit_owners = tool_owners_by_agent(build)
    validate_approval_tool_owners(
        toolkit_owners,
        approved_calls,
        pending_approval_requirements(persisted),
        runtime_paths,
    )
    earlier_calls = observation.earlier_calls
    persisted.prior_provider_calls = (
        earlier_calls if earlier_calls is not None else await prior_approval_provider_calls(persisted, store)
    )
    runner = ResumeRunner(
        build=build,
        config=config,
        runtime_paths=runtime_paths,
        model_name=child.model_name,
        storage=RunStorage(store, session, child_scope(child)),
        user_id=identity.requester_id,
        execution_identity=identity,
        # A job asks for its child's approvals and resumes each paused row once, so nothing settles from that row and
        # the resume checkpoints as the child's fresh run does: a crash then keeps its work for its continuation.
        checkpoints=job_owns_execution(),
    )
    # A sibling can spend the remaining workflow budget while resume setup awaits.
    refused = await _stop_before_approved_tools(observation, persisted, config, runtime_paths, live_only=True)
    if refused is not None:
        return _ChildOutcome(refused, {})
    with tool_runtime_context(child_context):
        response = await _continue_child(
            runner,
            run_child,
            child,
            persisted,
            refresh_scheduler=refresh_scheduler,
            approval_calls=approval_calls,
        )

    if response.status == RunStatus.completed:
        decision = continuation_decision_from_tools(
            stopped_calls(response.tools or ()),
            original_prompt=await original_prompt(child),
            continuation_count=0,
        )
        if decision.continuation is not None and (switched_model := decision.continuation.model_name) is not None:
            model_calls = response.model_calls_before_resume
            budget = ModelCallBudget(build.spec.max_model_calls_per_turn, started=model_calls)
            if budget.stop_if_exhausted(entity=child.child_agent_name):
                return _ChildOutcome(response, toolkit_owners)
            await note_child_run_id(
                child,
                uuid4().hex,
                runtime_paths,
                model_name=switched_model,
                requested_model_name=decision.continuation.requested_model_name,
            )
            return await _start_child_envelope(
                child,
                observation,
                run_child,
                config,
                runtime_paths,
                prompt=decision.continuation.prompt,
                refresh_scheduler=refresh_scheduler,
                predecessor=response,
            )
    return _ChildOutcome(response, toolkit_owners)


async def _await_checkpoint[T](read: Callable[[], Awaitable[T]]) -> T:
    """Wait for a contended approval read without authorizing or refusing the work."""
    while not job_stopped_by_shutdown():
        try:
            with retry_checkpoint_read(DelegationPendingError):
                return await read()
        except DelegationPendingError:
            await asyncio.sleep(0.08)
    raise asyncio.CancelledError


async def _stop_before_approved_tools(
    observation: ChildRunObservation,
    persisted: RunRecord,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    live_only: bool = False,
) -> RunRecord | None:
    """Retry transient spend reads early; settle without dispatch if the cap binds or spend cannot be verified."""
    stop = (
        observation.live_approval_budget_stop()
        if live_only
        else await _await_checkpoint(partial(observation.approval_budget_stop, persisted, config, runtime_paths))
    )
    if stop is None:
        return None
    limit, shared = stop
    if limit is None:
        reason, status = "Could not verify child spend before executing approved tools.", "failed"
    else:
        reason, status = "Child stopped at its cost limit before executing approved tools.", "cancelled"
    if job_stopped_by_shutdown():
        raise asyncio.CancelledError
    settled = await interrupt_child(
        observation.child,
        config=config,
        runtime_paths=runtime_paths,
        reason=reason,
        status=status,
        budget_stop=limit,
        workflow_budget_stop=shared,
        undispatched_call_ids=confirmation_call_ids(persisted),
    )
    return settled or persisted


async def _start_child_envelope(
    child: DelegationChild,
    observation: ChildRunObservation,
    run_child: ChildResponseRunner,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    prompt: str,
    refresh_scheduler: KnowledgeRefreshScheduler | None,
    predecessor: RunRecord | None = None,
) -> _ChildOutcome:
    """Run the normal response loop in the child's retained conversation scope.

    The outcome is the record the stream of the turn's last run ended with, which ``observation`` kept; a turn whose
    last run handed over none fails with the turn's reply.
    """
    result = None
    toolkit_owners = {}
    try:
        result = await run_child(
            child,
            prompt=prompt,
            config=config,
            runtime_paths=runtime_paths,
            refresh_scheduler=refresh_scheduler,
            predecessor=predecessor,
        )
    except ResponsePausedForApproval as suspension:
        # The paused attempt published its run id and model when it started, through ``run_child``.
        toolkit_owners = suspension.paused.toolkit_owners
    response = observation.current_record()
    if response is None:
        msg = result or "Delegated execution did not retain its exact run outcome"
        raise RuntimeError(msg)
    return _ChildOutcome(response, toolkit_owners)


async def _observed_child_events(events: AsyncIterator[RunEvent]) -> AsyncIterator[RunEvent]:
    """Pass a child's resume through its audit and progress observers; its events are this context's own."""
    async with closing_async_stream(events):
        async for event in events:
            await observe_child_event(event)
            yield event


@dataclass(frozen=True)
class _ObservedChildResume:
    """A delegated child's resume under ``runner``, its events passed through the child's observers."""

    runner: ResumeRunner

    @property
    def storage(self) -> RunStorage:
        """Where the child's row lives."""
        return self.runner.storage

    def events(self, paused: RunRecord, decisions: ResumeDecisions) -> AsyncIterator[RunEvent]:
        """Resume ``paused`` with ``decisions``, its events observed as this context's own."""
        return _observed_child_events(self.runner.events(paused, decisions))


async def _continue_child(
    runner: ResumeRunner,
    run_child: ChildResponseRunner,
    child: DelegationChild,
    persisted: RunRecord,
    *,
    refresh_scheduler: KnowledgeRefreshScheduler | None,
    approval_calls: Sequence[ApprovalCall],
) -> RunRecord:
    """Apply child decisions and drive any further nested delegations under the config ``runner`` resumes with."""
    if child.workflow_run_id is not None and child.workflow_fork_policy is None:
        metadata = persisted.metadata or {}
        if (saved := metadata.get(FORK_POLICY)) is not None and saved != executed_fork_policy(child, runner.config):
            # Invalidate the paused row before a tool receipt can outlive a crash during this resume.
            changes = {FORK_POLICY: None}
            store, session = runner.storage.store, runner.storage.session
            assert store is not None
            if not await run_session_storage_operation(
                lambda: store,
                lambda opened: opened.patch_run_metadata(
                    session.session_id,
                    persisted.run_id,
                    changes,
                    session=session,
                ),
                session_id=session.session_id,
            ):
                msg = "Cannot verify the paused workflow child before approval resume."
                raise RuntimeError(msg)
            persisted.metadata = metadata | changes
    resume = _ObservedChildResume(runner)
    events, driver_calls = resume_from_approval(persisted, approval_calls, resume, runner.runtime_paths)
    return await _drive_delegations(
        await forward_resume(events, None, paused=persisted),
        continue_parent=resume,
        agent_name=child.child_agent_name,
        run_child=run_child,
        config=runner.config,
        runtime_paths=runner.runtime_paths,
        execution_identity=runner.execution_identity,
        delegation_depth=child.depth,
        refresh_scheduler=refresh_scheduler,
        approval_calls=driver_calls,
    )


def _same_tool_args(left: object, right: object) -> bool:
    """Compare JSON arguments without conflating booleans and numbers."""
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def _pending_child(
    state: DelegationState,
    child: DelegationChild,
    outcome: _ChildOutcome,
    previous: DelegationState,
) -> None:
    response = outcome.response
    paused = paused_attempt_from_response(
        response,
        toolkit_owners=outcome.toolkit_owners,
    )
    if paused is None:
        msg = "Delegated child paused without supported exact approval requirements"
        raise RuntimeError(msg)
    child_state = DelegationState.from_metadata(response.metadata)
    state.pending_child_id = child.delegation_id
    state.pending_agent_name = paused.approval_agent_name or child.child_agent_name
    for tool in paused.tools:
        card_id = child_card_id(child.delegation_id, tool.tool_call_id)
        projected_dict = replace(tool, tool_call_id=card_id).to_dict()
        state.pending_tools.append(projected_dict)
        source = child_state.pending_tool_sources.get(tool.tool_call_id) or DelegationPendingTool(
            child=child,
            tool_call_id=tool.tool_call_id,
            toolkit_name=paused.toolkit_owners.get((child.child_agent_name, tool.tool_name)),
        )
        # Re-reading the same pause without a decision has no live toolkit catalog. A reused call ID alone
        # does not prove that this is the same pause.
        if source.toolkit_name is None:
            prior = previous.pending_tool_sources.get(card_id)
            if (
                prior is not None
                and prior.child.delegation_id == source.child.delegation_id
                and prior.child.run_id == source.child.run_id
                and prior.tool_call_id == source.tool_call_id
                and any(
                    prev_tool.get("tool_call_id") == card_id
                    and prev_tool.get("tool_name") == projected_dict.get("tool_name")
                    and prev_tool.get("pause_id") == projected_dict.get("pause_id")
                    and _same_tool_args(prev_tool.get("tool_args"), projected_dict.get("tool_args"))
                    for prev_tool in previous.pending_tools
                )
            ):
                source = replace(source, toolkit_name=prior.toolkit_name)
        state.pending_tool_sources[card_id] = deepcopy(source)


async def _complete_approved_child_tools(
    pending_tools: Sequence[dict[str, object]],
    tool_sources: Mapping[str, DelegationPendingTool],
    on_event: ResumeEvents,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
) -> None:
    """Publish each resumed tool's result, read from its exact approved attempt, in the parent's live trace."""
    for pending_tool in pending_tools:
        pending_exec = ToolExecution.from_dict(pending_tool)
        call_id = pending_exec.tool_call_id
        source = tool_sources[call_id]
        response = await read_child_run(source.child, config, runtime_paths)
        if response is None:
            continue
        # Provider call IDs can recur; use the latest completion of this exact pause or decided confirmation.
        for tool in reversed(response.tools or ()):
            if tool.tool_call_id != source.tool_call_id or tool.is_paused:
                continue
            if pending_exec.pause_id is not None:
                matches = tool.pause_id == pending_exec.pause_id
            else:
                matches = (
                    tool.confirmed is not None
                    and tool.tool_name == pending_exec.tool_name
                    and _same_tool_args(tool.tool_args, pending_exec.tool_args)
                )
            if matches:
                # A denied confirmation answers with its note without executing the tool.
                result = tool.confirmation_note if tool.confirmed is False and tool.result is None else tool.result
                on_event(ToolCompleted(replace(tool.call, tool_call_id=call_id, result=result)))
                break


def _settle_pending_child_tools(
    pending_tools: Sequence[dict[str, object]],
    on_event: ResumeEvents,
    *,
    reason: str,
) -> None:
    """Close the current approval generation's visible tools after an interruption."""
    for pending_tool in pending_tools:
        on_event(ToolCompleted(replace(ToolExecution.from_dict(pending_tool).call, result=reason, is_error=True)))


def _prepare_delegation_output(
    identity: ToolExecutionIdentity,
    config: Config,
    runtime_paths: RuntimePaths,
    raw_path: object,
    tool_name: str,
) -> ToolOutputFileRequest | str:
    """Resolve the output policy of the caller ``identity`` names, or return why its output path is refused.

    It neither scaffolds nor reconciles the caller's workspace.
    """
    storage = resolve_agent_storage(identity.agent_name, config, runtime_paths, execution_identity=identity)
    workspace = storage.workspace(config, runtime_paths)
    policy = ToolOutputFilePolicy.from_runtime(
        workspace.root,
        runtime_paths,
        auto_save_threshold_bytes=config.defaults.tool_output_auto_save_threshold_bytes,
    )
    request = prepare_tool_output_file(policy, tool_name=tool_name, output_path=raw_path)
    return json.dumps(request) if isinstance(request, dict) else request


def _resolve_delegation_requirement(
    requirement: RunRequirement,
    result: str,
    emit_call: Callable[[ToolStarted | ToolCompleted], None],
    *,
    failed: bool,
) -> str:
    """Answer one external call with its finished result and close its live tool trace, including rejections.

    Every answer says whether it ``failed``: a call delegation refused, or whose child did not complete, is marked
    failed so Claude and Gemini read it as a failure.
    The answer stays on the parent's call, so a later entry never advances the call again; the parent's continuation
    hands every answer to the loop's own decision check.
    """
    requirement.tool_execution.is_error = failed
    requirement.set_external_execution_result(result)
    emit_call(ToolCompleted(requirement.tool_execution.call))
    return result


def _child_result_text(child: DelegationChild) -> str:
    result = child.result or "Agent completed the task but returned no content."
    if child.status != "completed":
        result = f"Delegation to '{child.child_agent_name}' {child.status}: {result}"
    return result


def _require_interactive_approval(owner: ToolExecutionIdentity) -> None:
    if owner.channel == "headless":
        msg = "Headless workflows cannot request human approval."
        raise RuntimeError(msg)


async def _run_job_child(  # noqa: C901
    child: DelegationChild,
    *,
    job_id: str,
    owner: ToolExecutionIdentity,
    parent_run_id: str | None,
    run_child: ChildResponseRunner,
    config: Config,
    runtime_paths: RuntimePaths,
    refresh_scheduler: KnowledgeRefreshScheduler | None,
    runtime: ToolJobRuntime,
    prompt: str | None,
    paused: _ChildOutcome | None = None,
    carried_cost: SubagentCost | None = None,
) -> tuple[DelegationTerminalStatus, str, str]:
    """Settle a child inside its job, returning its status, result text, and audit receipt separately.

    With ``paused``, the turn of a workflow run's agent that waited for approvals when a restart came, nothing
    starts: the job asks about that turn's calls again, on the cards they have, and resumes it.
    """

    def failed_unsettled(primary_error: str, stage: str, error: Exception) -> tuple[DelegationTerminalStatus, str, str]:
        logger.warning(
            f"Subagent job {stage} failed after execution failure",
            delegation_id=child.delegation_id,
            error=str(error),
            exc_info=error,
        )
        return (
            "failed",
            (
                f"{primary_error}\n\nDelegation {stage} did not complete; recovery may still be required: "
                f"{redact_sensitive_text(failure_text(error))}"
            ),
            "",
        )

    run = partial(
        _run_child,
        child,
        run_child=run_child,
        runtime_paths=runtime_paths,
        refresh_scheduler=refresh_scheduler,
        carried_cost=carried_cost,
    )
    # Settlement stays inside this claim, so recovery cannot take a child that failed before its terminal state.
    async with subagent_liveness(child, runtime_paths), AsyncExitStack() as stack:
        steering: SteeringChannel | None = None
        primary_error: str | None = None

        async def audit_unread_steering() -> None:
            if steering is not None:
                await record_undelivered_child_steering(
                    child,
                    steering.close(),
                    config=config,
                    runtime_paths=runtime_paths,
                )

        try:
            if paused is None:
                await start_child_turn(
                    child,
                    parent_run_id=parent_run_id,
                    config=config,
                    runtime_paths=runtime_paths,
                    caller_execution_identity=owner,
                )
                # From here on, recovery after a crash settles the child's audit record from the job's saved child.
                await runtime.save_adapter(job_id, child=child_snapshot(child))
            # Publish only after reserving the turn, so a competing follow-up cannot replace its mailbox.
            await reserve_child_turn(child, owner=owner, runtime_paths=runtime_paths)
            if child.workflow_run_id is None:
                steering = stack.enter_context(
                    steering_channel(
                        storage_root=runtime_paths.storage_root,
                        subagent_id=child.subagent_id,
                        child_agent_name=child.child_agent_name,
                        caller_agent_name=child.caller_agent_name,
                        owner=owner,
                        caller_depth=child.depth - 1,
                        storage_bindings=child.storage_bindings,
                        model_provider=lambda: child.requested_model_name,
                        status_provider=lambda: (
                            "awaiting_approval"
                            if (job := runtime.retained_job(job_id)) is not None and job.status == "awaiting_approval"
                            else "running"
                        ),
                    ),
                )
            outcome = paused or await run(
                config=config,
                approval_calls=None,
                fresh=True,
                prompt=prompt,
                steering=steering,
            )
            while outcome.response.status == RunStatus.paused:
                _require_interactive_approval(owner)
                calls = await request_child_approvals(
                    child,
                    outcome.response,
                    outcome.toolkit_owners,
                    runtime=runtime,
                    job_id=job_id,
                    owner=owner,
                    config=config,
                    runtime_paths=runtime_paths,
                )
                # Approval does not override a delegation grant or model policy changed since the child paused.
                live_config = live_delegation_config(config)
                authorized = reauthorize_child(
                    child,
                    child.task,
                    config=live_config,
                    runtime_paths=runtime_paths,
                    execution_identity=owner,
                )
                if isinstance(authorized, str):
                    await audit_unread_steering()
                    await interrupt_child(
                        child,
                        config=live_config,
                        runtime_paths=runtime_paths,
                        reason=authorized,
                        status="failed",
                    )
                    break
                outcome = await run(
                    config=authorized,
                    approval_calls=calls,
                    fresh=False,
                    steering=steering,
                )
        except asyncio.CancelledError:
            try:
                await audit_unread_steering()
            finally:
                await interrupt_stopped_child(child, config=config, runtime_paths=runtime_paths)
            raise
        except Exception as error:
            await audit_unread_steering()
            # What the failed child hands its caller, credentials redacted, however its cleanup ends.
            primary_error = redact_sensitive_text(failure_text(error))
            try:
                await interrupt_child(
                    child,
                    config=config,
                    runtime_paths=runtime_paths,
                    reason=primary_error,
                    status="failed",
                )
            except Exception as cleanup_error:
                return failed_unsettled(primary_error, "cleanup", cleanup_error)
        try:
            receipt = await finish_child_turn(child, config=config, runtime_paths=runtime_paths)
        except Exception as settlement_error:
            if primary_error is None:
                raise
            return failed_unsettled(primary_error, "settlement", settlement_error)
        status = child.status
        assert status != "running"
        assert status != "paused"
        return status, _child_result_text(child), receipt


def delegation_call_job(  # noqa: C901 - Native workflow file receipts and ordinary child results differ.
    child: DelegationChild,
    *,
    job_id: str,
    runtime: ToolJobRuntime,
    owner: ToolExecutionIdentity,
    parent_run_id: str | None,
    tool_name: str,
    arguments: dict[str, Any],
    run_child: ChildResponseRunner,
    config: Config,
    runtime_paths: RuntimePaths,
    refresh_scheduler: KnowledgeRefreshScheduler | None,
    prompt: str | None = None,
    paused: tuple[RunRecord, Sequence[Sequence[str]]] | None = None,
    carried_cost: SubagentCost | None = None,
    seed_history: Callable[[], Awaitable[None]] | None = None,
) -> JobSpec | str:
    """Return the job a prepared subagent call runs as, known as its child, or why the call cannot run.

    The job runs the child with the call's plugin hooks around it. The child's status decides the job's: the output
    policy shapes only the text, so a saved failure still fails the job and the call. ``prompt`` is
    what the child's first response is sent in place of its task, which stays its label; no other child receives it,
    nor ``carried_cost``, what its turn starts from having received (``child_run_context``). ``paused`` is the paused run
    of ``child``'s turn and the owners its job saved (`APPROVAL_TOOLKITS_KEY`): the job then resumes that turn
    instead of starting one. ``seed_history`` copies a fresh fork after its hooks allow it to start.
    """
    resumed = None
    if paused is not None:
        resumed = _ChildOutcome(paused[0], {(agent, tool): toolkit for agent, tool, toolkit in paused[1]})
    output_path = normalize_output_path_argument(arguments.get(OUTPUT_PATH_ARGUMENT))
    output_request = (
        None
        if child.workflow_run_id is not None and output_path is None
        else _prepare_delegation_output(
            owner,
            config,
            runtime_paths,
            output_path,
            tool_name=tool_name,
        )
    )
    if isinstance(output_request, str):
        return output_request

    async def operation() -> BackgroundOutcome:
        hook_state = await before_delegation(
            execution_identity=owner,
            arguments=arguments,
            tool_name=tool_name,
            config=config,
            runtime_paths=runtime_paths,
        )
        if hook_state.blocked_result is not None:
            # A fresh turn ran nothing; a vetoed resume still owns its paused run's spend.
            job.adapter[DELEGATION_VETOED_KEY] = resumed is None
            await after_delegation(hook_state, config=config, runtime_paths=runtime_paths, result=None)
            return delegation_outcome("failed", hook_state.blocked_result)
        try:
            if seed_history is not None:
                await seed_history()
            status, text, receipt = await _run_job_child(
                child,
                job_id=job_id,
                owner=owner,
                parent_run_id=parent_run_id,
                run_child=run_child,
                config=config,
                runtime_paths=runtime_paths,
                refresh_scheduler=refresh_scheduler,
                runtime=runtime,
                prompt=prompt,
                paused=resumed,
                carried_cost=carried_cost,
            )
        except BaseException as error:
            await after_delegation(
                hook_state,
                config=config,
                runtime_paths=runtime_paths,
                result=child.result,
                error=error,
            )
            if seed_history is not None and isinstance(error, SessionForkError) and not child.record_locator:
                return delegation_outcome("failed", str(error))
            raise
        summary = text
        if child.workflow_run_id is None:
            # A saved receipt carries every handed-off note. Inline collection still renders only unread notes.
            def saved_handoff() -> str:
                retained = runtime.retained_job(job_id)
                channel = replace(parent_channel(retained), delivered_seq=0) if retained else ParentChannelState()
                return parent_channel_result(channel, "", grant=False)

            formatted = await child_tool_result(
                child,
                text,
                receipt,
                request=output_request,
                failed=status != "completed",
                saved_handoff=saved_handoff,
            )
            result = formatted if isinstance(formatted, str) else json.dumps(formatted)
            if isinstance(formatted, dict):
                summary = result  # Do not expose redirected file bytes through the job summary.
        elif status == "completed" and output_request is not None:
            formatted = finalize_tool_output_file(output_request, text)
            file_receipt = formatted.get("mindroom_tool_output") if isinstance(formatted, dict) else None
            if isinstance(file_receipt, dict) and file_receipt.get("status") == "error":
                status = "failed"
                result = str(file_receipt.get("error") or json.dumps(formatted))
            else:
                result = formatted if isinstance(formatted, str) else json.dumps(formatted)
            summary = result
        else:
            result = text
        await after_delegation(hook_state, config=config, runtime_paths=runtime_paths, result=result)
        return delegation_outcome(status, summary, delivery=result)

    job = delegation_job(
        child,
        operation,
        cleanup=partial(interrupt_stopped_child, config=config, runtime_paths=runtime_paths),
        config=config,
        runtime_paths=runtime_paths,
    )
    if (output_path := arguments.get(OUTPUT_PATH_ARGUMENT)) is not None:
        # Saved with the job, so a continuation after a restart writes the child's answer where the call asked.
        job.adapter[OUTPUT_PATH_ARGUMENT] = output_path
    return job


def _validate_child_scope(
    child: DelegationChild,
    target: DelegationTarget,
    *,
    caller_identity: ToolExecutionIdentity,
    config: Config,
    depth: int,
) -> None:
    """Reject retained children whose storage, owner, or parent requirement changed."""
    if child.storage_bindings != freeze_delegation_storage(config, child.storage_bindings):
        msg = "Delegation storage scope changed while awaiting approval"
        raise RuntimeError(msg)
    if replace(child_execution_identity(child), thread_id=caller_identity.resolved_thread_id) != replace(
        caller_identity,
        thread_id=caller_identity.resolved_thread_id,
        agent_name=child.child_agent_name,
        session_id=child.session_id,
    ):
        msg = "Delegation child scope no longer matches its parent execution identity"
        raise RuntimeError(msg)
    if (child.caller_agent_name, child.child_agent_name, child.task, child.depth) != (
        caller_identity.agent_name,
        target.agent_name,
        target.task,
        depth + 1,
    ):
        msg = "Delegation child no longer matches its parent requirement"
        raise RuntimeError(msg)
    expected_worker = (
        (
            target.previous_child.dedicated_worker,
            target.previous_child.worker_resource_profile,
            target.previous_child.worker_sandbox,
        )
        if target.previous_child is not None
        else (target.dedicated_worker, target.resource_profile, target.sandbox)
    )
    if (child.dedicated_worker, child.worker_resource_profile, child.worker_sandbox) != expected_worker:
        msg = "Delegation child worker placement no longer matches its parent requirement"
        raise RuntimeError(msg)


async def _advance_delegation_call(  # noqa: C901, PLR0911, PLR0912, PLR0915
    requirement: RunRequirement,
    *,
    response: AnyRunRecord,
    state: DelegationState,
    previous: DelegationState,
    persist: Callable[[DelegationState], Awaitable[None]],
    agent_name: str,
    run_child: ChildResponseRunner,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity,
    delegation_depth: int,
    refresh_scheduler: KnowledgeRefreshScheduler | None,
    approval_calls: Sequence[ApprovalCall] | None,
    on_event: ResumeEvents | None,
    tag_call_event: _CallEventTag = _untagged,
) -> str | None:
    """Advance one existing child operation; return the parent call's result, or None while it waits for approval.

    The native driver owns parent continuation. Hidden callers supply a sink
    that saves the real parent without adding a provider requirement or message.
    The call's own started and completed events reach `on_event` through `tag_call_event`.
    ``execution_identity`` is a Matrix owner's: the driver refuses any other, and a hidden CLI call's is built from
    its Matrix runtime context.
    """
    # Bind this exact parent call and its presentation before resolving the target.
    tool = requirement.tool_execution
    tool_name = tool.tool_name
    requirement_key = delegation_card_id(requirement.member_agent_id, tool.tool_call_id)
    if tool.pause_id is None:
        # The call's child and hooks are kept under this id; the run that holds the call stores it with them.
        tool.pause_id = str(uuid4())
    pause_id = tool.pause_id

    def emit_call(event: ToolStarted | ToolCompleted) -> None:
        if on_event is not None:
            on_event(tag_call_event(requirement, event))

    emit_call(ToolStarted(tool.call))
    # A team member's id is its config name, so its delegations run as that member.
    caller = agent_name if requirement.member_agent_id is None else requirement.member_agent_id
    caller_identity = replace(execution_identity, agent_name=caller)
    # The run that made the call, a member's own run in a team, continues with its result and saves it.
    caller_run_id = requirement.member_run_id or response.run_id
    resolve_result = partial(_resolve_delegation_requirement, requirement, emit_call=emit_call)
    retained = next((item for item in state.children if item.parent_requirement_id == pause_id), None)
    # The retained child whose own approval this call waits on, the pause the presented decisions are about.
    waited_child = retained if retained and retained.delegation_id == previous.pending_child_id else None
    # What the decided calls answer for this call: its own card, or the calls of the child it waits on, which go to
    # that child under its own call ids.
    card = next((call for call in approval_calls or () if call.tool_call_id == requirement_key), None)
    child_calls = None
    if approval_calls is not None and waited_child is not None:
        delegation_id = waited_child.delegation_id
        child_calls = tuple(
            replace(call, tool_call_id=child_call_id(delegation_id, call.tool_call_id)) for call in approval_calls
        )
    if card is not None or child_calls is not None:
        # The run that made the call continues with its result, so that run reads the approval's receipt.
        add_approval_receipt_reader(
            caller_run_id,
            partial(member_call_id, requirement.member_agent_id),
        )

    async def refuse(reason: str, *, interrupt_retained: bool = True) -> str:
        if retained is not None and interrupt_retained:
            await interrupt_child(retained, config=config, runtime_paths=runtime_paths, reason=reason)
        if waited_child is not None and on_event is not None:
            _settle_pending_child_tools(previous.pending_tools, on_event, reason=reason)
        result = resolve_result(reason, failed=True)
        if pause_id in state.hooks:
            await after_delegation(state.hooks[pause_id], config=config, runtime_paths=runtime_paths, result=reason)
        return result

    if retained is not None and not await _adopt_owned_retained_attempt(retained, runtime_paths, caller_identity):
        return await refuse("Subagent ID is not available in this conversation.", interrupt_retained=False)

    if (
        retained is None
        and BACKGROUND_AFTER in (tool.tool_args or {})
        and toolkit_is_background_excluded("delegate", config, runtime_paths)
    ):
        return resolve_result(f"{BACKGROUND_AFTER} is unavailable for the excluded delegate toolkit.", failed=True)
    try:
        # The driver runs its child inline, so it only refuses a wait budget nested execution cannot honor.
        read_background_after(tool.tool_args, owned_execution=job_owns_execution() or delegation_depth > 0)
    except ValueError as error:
        return resolve_result(str(error), failed=True)
    args = application_arguments(tool.tool_args)
    budget, remaining, scope_key = budget_for_child_admission(config, record=response)
    budget_refusal = budget.child_refusal(scope_key) if budget is not None and remaining <= 0 else None
    if retained is None and budget_refusal is not None:
        return resolve_result(budget_refusal, failed=True)
    try:
        max_cost_usd = delegation_cost_limit(args.get("max_cost_usd"), remaining_usd=remaining)
    except ValueError as exc:
        return resolve_result(str(exc), failed=True)
    target = await resolve_delegation_target(
        tool,
        retained,
        caller_identity=caller_identity,
        config=config,
        runtime_paths=runtime_paths,
        depth=delegation_depth,
    )
    if isinstance(target, str):
        return resolve_result(target, failed=True)
    approval_args = tool.tool_args
    normalized = (
        {"subagent_id": target.previous_child.subagent_id}
        if target.previous_child is not None
        else {"fork_of": target.fork.source.subagent_id}
        if target.fork is not None
        else {}
    )
    if normalized:
        args = {**args, **normalized}
        approval_args = {**(approval_args or {}), **normalized}

    # Recheck current authorization and output policy, including resumed calls.
    previous_child = retained or target.previous_child
    authorization = authorize_delegation(
        caller,
        target.agent_name,
        target.task,
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=caller_identity,
        depth=delegation_depth,
        model=target.model,
        saved_model=retained.requested_model_name if retained is not None else target.saved_model,
    )
    # An existing approval still settles its tool; the child's request hook decides if it can ask the model again.
    if retained is not None and retained.result is None and child_calls is None and budget_refusal is not None:
        authorization = budget_refusal
    if not isinstance(authorization, str):
        sandbox_refusal = validate_sandbox_target(
            caller_name=caller,
            target=target,
            previous_child=previous_child,
            owner=caller_identity,
            config=authorization,
            runtime_paths=runtime_paths,
            delegation_depth=delegation_depth,
        )
        if sandbox_refusal is not None:
            authorization = sandbox_refusal
    output_request = None
    if not isinstance(authorization, str):
        prepared_output = _prepare_delegation_output(
            caller_identity,
            config,
            runtime_paths,
            args.get(OUTPUT_PATH_ARGUMENT),
            tool_name=tool_name,
        )
        if isinstance(prepared_output, str):
            authorization = prepared_output
        else:
            output_request = prepared_output
    if isinstance(authorization, str):
        return await refuse(authorization)

    # Approval and the before hook must settle before a child can start.
    gated = tool_may_require_approval(config, tool_name, agent_name=caller)
    card_approved = card is not None and card.approved
    if gated and retained is None and not card_approved and state.gates.get(requirement_key) is not False:
        # Saved gates live in session storage that worker code can write, so only an approval
        # consumed by this continuation can start a fresh child; otherwise ask again.
        state.gates.pop(requirement_key, None)
    if gated and requirement_key not in state.gates:
        projected = deepcopy(tool)
        projected.tool_args = deepcopy(approval_args)
        projected.external_execution_required = False
        projected.requires_confirmation = True
        projected.approval_type = POLICY_CONFIRMATION_APPROVAL_TYPE
        projected.tool_call_id = requirement_key
        state.pending_tools = [projected.to_dict()]
        state.pending_agent_name = caller
        await persist(state)
        return None
    if state.gates.get(requirement_key) is False:
        return resolve_result("Delegation denied by requester; child was not executed.", failed=True)
    if card is not None and card.arguments_digest != approval_tool_digest(tool_name, approval_args, runtime_paths):
        # The approved gate card shows the projected call; the child starts from this separate requirement.
        msg = "Saved delegation approval no longer matches its pending arguments; retry the request"
        raise RuntimeError(msg)
    # Hook records live in storage worker code can write, so only a started child may reuse its stored gate.
    if retained is None or pause_id not in state.hooks:
        state.hooks[pause_id] = await before_delegation(
            execution_identity=caller_identity,
            arguments=args,
            tool_name=tool_name,
            config=config,
            runtime_paths=runtime_paths,
        )
        await persist(state)
    hook_state = state.hooks[pause_id]
    if hook_state.blocked_result is not None:
        blocked_result = resolve_result(hook_state.blocked_result, failed=True)
        await after_delegation(
            hook_state,
            config=config,
            runtime_paths=runtime_paths,
            result=blocked_result,
        )
        await persist(state)
        return blocked_result

    child = retained
    fresh = child is None
    if child is None:
        child = prepare_child_turn(
            caller,
            target.agent_name,
            target.task,
            owner=execution_identity,
            config=authorization,
            runtime_paths=runtime_paths,
            depth=delegation_depth,
            budget_monitor=current_budget_monitor(),
            model=target.model,
            agent_mode=target.agent_mode,
            previous=target.previous_child,
            parent_tool_call_id=tool.tool_call_id,
            parent_requirement_id=pause_id,
            title=target.title,
            persona=target.persona,
            dedicated_worker=target.dedicated_worker,
            worker_resource_profile=target.resource_profile,
            worker_sandbox=target.sandbox,
            max_cost_usd=max_cost_usd,
            forked_from_subagent_id=target.fork.source.subagent_id if target.fork else None,
            forked_at_turn=target.fork.at_turn if target.fork else None,
        )
        state.children.append(child)
    channel = ParentChannelState()
    # The liveness claim spans the child's run and its settlement, so recovery never takes the child mid-failure.
    async with subagent_liveness(child, runtime_paths):
        if child.result is None:
            # Scope violations must propagate; they are not ordinary child failures.
            _validate_child_scope(
                child,
                target,
                caller_identity=caller_identity,
                config=authorization,
                depth=delegation_depth,
            )
            try:
                if fresh:
                    if target.fork is not None:
                        await seed_fork_child(child, target.fork, authorization, runtime_paths)
                    await start_child_turn(
                        child,
                        parent_run_id=caller_run_id,
                        config=authorization,
                        runtime_paths=runtime_paths,
                        caller_execution_identity=caller_identity,
                    )
                    # Persist the child before execution, with startup covered by cleanup.
                    await persist(state)
                authorized_requested_model = child.requested_model_name
                await reserve_child_turn(child, owner=caller_identity, runtime_paths=runtime_paths)
                if not fresh and child.requested_model_name != authorized_requested_model:
                    rechecked = reauthorize_child(
                        child,
                        target.task,
                        config=authorization,
                        runtime_paths=runtime_paths,
                        execution_identity=caller_identity,
                    )
                    if isinstance(rechecked, str):
                        raise RuntimeError(rechecked)  # noqa: TRY301 - settle through the child failure handler below
                    authorization = rechecked
                child_outcome = await _run_child(
                    child,
                    run_child=run_child,
                    config=authorization,
                    runtime_paths=runtime_paths,
                    refresh_scheduler=refresh_scheduler,
                    approval_calls=child_calls,
                    fresh=fresh,
                )
                channel = child_outcome.parent_channel
                if child_calls is not None and on_event is not None:
                    await _complete_approved_child_tools(
                        previous.pending_tools,
                        previous.pending_tool_sources,
                        on_event,
                        config=config,
                        runtime_paths=runtime_paths,
                    )
                if child_outcome.response.status is RunStatus.paused:
                    _pending_child(
                        state,
                        child,
                        child_outcome,
                        previous if child_calls is None else DelegationState(),
                    )
                    await persist(state)
                    return None
            except ThreadWorkerPlacementChangedError:
                # The response owner settles this refusal without dispatching the paused call.
                raise
            except asyncio.CancelledError:
                await interrupt_stopped_child(child, config=config, runtime_paths=runtime_paths)
                await after_delegation(
                    hook_state,
                    config=config,
                    runtime_paths=runtime_paths,
                    result=child.result,
                    error=asyncio.CancelledError("Delegation cancelled."),
                )
                await persist(state)
                raise
            except Exception as error:
                # The cause reaches the parent model and the child's record, so credentials in it are redacted.
                reason = redact_sensitive_text(failure_text(error))
                await interrupt_child(
                    child,
                    config=config,
                    runtime_paths=runtime_paths,
                    reason=reason,
                    status="failed",
                )
                if child_calls is not None and on_event is not None:
                    _settle_pending_child_tools(previous.pending_tools, on_event, reason=reason)
            await persist(state)

        # Completed and failed children both close the parent call and its after hook.
        receipt = await finish_child_turn(child, config=config, runtime_paths=runtime_paths)
    # The turn the parent call's answer reaches receives what the child cost.
    receive_subagent_cost(child.delegation_id, child.cost_usd, unknown=child.cost_unknown)
    failed = child.status != "completed"
    formatted = await child_tool_result(
        child,
        _child_result_text(child),
        receipt,
        request=output_request,
        handoff=parent_channel_result(channel, ""),
        failed=failed,
    )
    result = resolve_result(
        formatted if isinstance(formatted, str) else json.dumps(formatted),
        failed=failed,
    )
    await after_delegation(
        hook_state,
        config=config,
        runtime_paths=runtime_paths,
        result=result,
    )
    return result


def _prepare_delegation_state(
    response: AnyRunRecord,
    *,
    agent_name: str,
    config: Config,
    approval_calls: Sequence[ApprovalCall] | None,
    runtime_paths: RuntimePaths,
) -> tuple[DelegationState, DelegationState, ResumeDecisions]:
    """Consume exact approval decisions and return the parent's state, its pre-decision snapshot, and its own decisions.

    ``approval_calls`` are the decided calls of the approval this entry answers, or None when it answers none; they
    must cover exactly the calls that approval asked about (``pending_approval_requirements``). Decisions on the
    parent's own calls, asked about after its delegations, resume the parent; decisions on a delegation's gate are
    kept as gates for the call they name.
    """
    state = DelegationState.from_metadata(response.metadata)
    if not state.storage_bindings and isinstance(response, RunRecord):
        state.storage_bindings = freeze_delegation_storage(config, (agent_name,))
    previous = deepcopy(state)
    own = ResumeDecisions()
    if approval_calls is not None:
        # Validate every presented identity before touching any child or gate.
        apply_exact_approval_decisions(pending_approval_requirements(response), approval_calls)
        if state.pending_child_id is None:
            ordinary = [item for item in response.requirements if item.needs_confirmation]
            ordinary_ids = {item.tool_execution.tool_call_id for item in ordinary}
            if {call.tool_call_id for call in approval_calls} == ordinary_ids:
                own = approval_decisions(approval_calls, ordinary, runtime_paths)
            else:
                state.gates.update({call.tool_call_id: call.approved for call in approval_calls})
    state.clear_pending()
    return state, previous, own


async def advance_hidden_delegation_call(
    requirement: RunRequirement,
    *,
    response: RunRecord,
    store: ConversationStore | None,
    session: ConversationSession,
    agent_name: str,
    run_child: ChildResponseRunner,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity,
    delegation_depth: int,
    refresh_scheduler: KnowledgeRefreshScheduler | None,
    approval_calls: Sequence[ApprovalCall] | None,
    on_event: ResumeEvents,
) -> str | None:
    """Advance a hidden call on its real parent run without adding it to provider history."""
    state, previous, _ = _prepare_delegation_state(
        response,
        agent_name=agent_name,
        config=config,
        approval_calls=approval_calls,
        runtime_paths=runtime_paths,
    )
    if approval_calls is None:
        # The CLI caller chooses call IDs; a new call never inherits a gate decided under the same bare ID.
        state.gates.pop(requirement.tool_execution.tool_call_id, None)
    persist = partial(_persist_delegation_state, store, session, response)
    result = await _advance_delegation_call(
        requirement,
        response=response,
        state=state,
        previous=previous,
        persist=persist,
        agent_name=agent_name,
        run_child=run_child,
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=execution_identity,
        delegation_depth=delegation_depth,
        refresh_scheduler=refresh_scheduler,
        approval_calls=approval_calls,
        on_event=on_event,
    )
    await persist(state)
    return result


async def refuse_hidden_delegation_call(
    pause_id: str,
    *,
    response: RunRecord,
    store: ConversationStore | None,
    session: ConversationSession,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity,
    reason: str,
    on_event: ResumeEvents,
) -> bool:
    """Settle the exact hidden child whose approval cannot redispatch, leaving other waits intact."""
    state = DelegationState.from_metadata(response.metadata)
    pending = (pause_id, state.pending_child_id)
    child = next(
        (child for child in state.children if (child.parent_requirement_id, child.delegation_id) == pending),
        None,
    )
    if child is None:
        return False
    if await _adopt_owned_retained_attempt(child, runtime_paths, execution_identity):
        await interrupt_child(child, config=config, runtime_paths=runtime_paths, reason=reason)
    _settle_pending_child_tools(state.pending_tools, on_event, reason=reason)
    if hook := state.hooks.get(pause_id):
        await after_delegation(hook, config=config, runtime_paths=runtime_paths, result=reason)
    state.clear_pending()
    await _persist_delegation_state(store, session, response, state)
    return True


async def _drive_delegations[R: AnyRunRecord](
    response: R,
    *,
    continue_parent: ContinueRun[R],
    agent_name: str,
    run_child: ChildResponseRunner,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity | None,
    delegation_depth: int = 0,
    refresh_scheduler: KnowledgeRefreshScheduler | None = None,
    approval_calls: Sequence[ApprovalCall] | None = None,
    on_event: ResumeEvents | None = None,
    tag_call_event: _CallEventTag = _untagged,
) -> R:
    """Advance one durable parent; sequential children preserve completed sibling results.

    ``continue_parent`` resumes the parent with the decisions on its own calls and its children's results, and
    holds where the parent's row lives; the loop behind it refuses anything but exact coverage of the calls the parent
    waits for. The continuation's events reach ``on_event``.
    """
    storage = continue_parent.storage
    if not _has_delegation_state(response):
        return response
    if execution_identity is None or execution_identity.channel != "matrix":
        msg = "Native delegation requires a Matrix execution owner"
        raise RuntimeError(msg)
    state, previous, own = _prepare_delegation_state(
        response,
        agent_name=agent_name,
        config=config,
        approval_calls=approval_calls,
        runtime_paths=runtime_paths,
    )
    while response.status is RunStatus.paused:
        external = _external_requirements(response)
        # Worker code can write the stored run, and one approval binds a call ID, so a copied call must not start twice.
        call_keys = [(item.member_agent_id, item.tool_execution.tool_call_id) for item in external]
        if len(set(call_keys)) < len(call_keys):
            msg = "Paused run holds the same delegation call more than once; retry the request"
            raise RuntimeError(msg)
        # The parent's own calls this resume decided are answered by its continuation, not asked about again.
        decided = {call.tool_call_id for call in own.approved} | set(own.denied)
        ordinary = [
            requirement
            for requirement in response.requirements
            if requirement.needs_confirmation and requirement.tool_execution.tool_call_id not in decided
        ]
        if (
            not external
            and not ordinary
            and any(
                not item.is_resolved() and item.tool_execution.tool_call_id not in decided
                for item in response.requirements
            )
        ):
            return response
        persist = partial(_persist_delegation_state, storage.store, storage.session, response)
        # Calls answered on an earlier entry keep their answers; only the calls still waiting advance.
        for requirement in external:
            result = await _advance_delegation_call(
                requirement,
                response=response,
                state=state,
                previous=previous,
                persist=persist,
                agent_name=agent_name,
                run_child=run_child,
                config=config,
                runtime_paths=runtime_paths,
                execution_identity=execution_identity,
                delegation_depth=delegation_depth,
                refresh_scheduler=refresh_scheduler,
                approval_calls=approval_calls,
                on_event=on_event,
                tag_call_event=tag_call_event,
            )
            if result is None:
                return response
        await persist(state)
        # Ask for ordinary calls last, so the approval that covers them belongs to the continuation that runs them; the
        # approval asks about the parent's own waiting calls, which the parent holds.
        if ordinary:
            return response
        awaiting = _awaiting_answers(response)
        response = await forward_resume(
            continue_parent.events(awaiting, replace(own, external_results=answered_delegation_calls(response))),
            on_event,
            paused=awaiting,
        )
        # A provider can reuse call IDs in the next batch; decisions belong to the batch just answered.
        own = ResumeDecisions()
        approval_calls = None
        previous = DelegationState()
        state.clear_pending()
        # Hidden CLI pauses resume through continue_cli_approval, not this native loop.
        state.gates.clear()
        await _persist_delegation_state(storage.store, storage.session, response, state)
    return response


async def drive_delegation_stream[R: AnyRunRecord](
    events: AsyncIterator[RunEvent],
    *,
    record_type: type[R],
    continue_parent: ContinueRun[R],
    **options: Unpack[_DelegationOptions],
) -> AsyncIterator[RunEvent]:
    """Pass a run's events through; when it ends paused on delegations, drive them and end with the driven record.

    The run's terminal record is a ``record_type`` record, and a run that ends without one fails. A failed run's
    record passes on as it came, before its failure propagates, the record of a failed continuation the driver ran
    included. The driven record is paused when a child waits for approval or the parent's own calls do, else the
    parent's continuation ended it.
    """
    finished = TerminalRecord(record_type)
    async with closing_async_stream(events):
        async for event in events:
            if not finished.collect(event):
                yield event
    record = finished.terminal(options["agent_name"])
    if record.status is not RunStatus.paused or not _has_delegation_state(record):
        yield RunFinished(record)
        return

    async def drive(on_event: Callable[[object], None]) -> R:
        return await _drive_delegations(
            record,
            continue_parent=continue_parent,
            on_event=on_event,
            **options,
        )

    # The driver's events stream first, then the record it returns.
    driven_stream = callback_event_stream(drive)
    async with closing_async_stream(driven_stream):
        async for event in driven_stream:
            yield RunFinished(event) if isinstance(event, RunRecord | TeamRunRecord) else cast("RunEvent", event)
