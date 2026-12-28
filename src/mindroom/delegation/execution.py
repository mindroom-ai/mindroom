"""Run subagent jobs from start through approval and settlement."""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from contextlib import AsyncExitStack, nullcontext
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any

from mindroom.approval.tool_owners import required_approval_tool_names
from mindroom.config.model_policy import ModelPolicyError, check_model_allowed
from mindroom.delegation.audit import record_undelivered_child_steering
from mindroom.delegation.background import child_snapshot, delegation_job, delegation_outcome
from mindroom.delegation.fork_policy import FORK_POLICY, executed_fork_policy, validate_fork_policy
from mindroom.delegation.forking import seed_fork_child
from mindroom.delegation.hooks import after_delegation, before_delegation
from mindroom.delegation.job_approvals import request_child_approvals
from mindroom.delegation.lifecycle import (
    ChildJobTurn,
    DelegationPendingError,
    child_run_context,
    child_tool_result,
    child_tool_runtime_context,
    finish_child_turn,
    original_prompt,
    reauthorize_child,
    reserve_child_turn,
    settle_child_response,
    start_child_turn,
)
from mindroom.delegation.parent_updates import ParentChannelState, parent_channel_result
from mindroom.delegation.policy import (
    SteeringDispatchSnapshot,
    check_child_dispatch_policy,
    delegation_grant,
    live_delegation_config,
)
from mindroom.delegation.recovery import (
    confirmation_call_ids,
    interrupt_child,
    interrupt_stopped_child,
    read_child_evidence,
)
from mindroom.delegation.sessions import load_paused_child_tools, subagent_liveness
from mindroom.delegation.state import (
    DELEGATION_VETOED_KEY,
    DelegationChild,
    child_execution_identity,
)
from mindroom.delegation.steering import retained_parent_steering, steering_channel
from mindroom.delegation.storage import delegation_storage_config, open_child_storage
from mindroom.failure_text import failure_text
from mindroom.history.interrupted_replay import stored_turn_input
from mindroom.history.summarizer import summary_config_guard
from mindroom.llm.runs import (
    RunRecord,
    RunStatus,
)
from mindroom.logging_config import get_logger
from mindroom.redaction import redact_sensitive_text
from mindroom.response_turn import (
    PausedAnswer,
    PausedRun,
    ResponsePausedForApproval,
)
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.session_storage.checkpoint import retry_checkpoint_read
from mindroom.session_storage.lanes import run_session_storage_operation
from mindroom.tool_jobs.control import job_stopped_by_shutdown
from mindroom.tool_jobs.runtime import parent_channel
from mindroom.tool_system.context_scope import (
    get_detached_requester_context,
    get_tool_runtime_context,
)
from mindroom.tool_system.output_files import (
    ToolOutputFilePolicy,
    ToolOutputFileRequest,
    finalize_tool_output_file,
    prepare_tool_output_file,
)
from mindroom.tool_system.tool_function import (
    OUTPUT_PATH_ARGUMENT,
    normalize_output_path_argument,
)
from mindroom.turn_model import ModelScope, resolve_turn_model
from mindroom.workers.named import named_worker_owner
from mindroom.workers.placements import placement_for_session

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence
    from contextlib import AbstractContextManager

    from mindroom.agent_loop.build import AgentBuild
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.delegation.cost import SubagentCost
    from mindroom.delegation.forking import SubagentForkCut
    from mindroom.delegation.lifecycle import ChildRunObservation
    from mindroom.delegation.state import (
        ChildResponseRunner,
        DelegationTerminalStatus,
    )
    from mindroom.delegation.steering import SteeringChannel
    from mindroom.event_journal.approval_calls import ApprovalCall
    from mindroom.knowledge.refresh_scheduler import KnowledgeRefreshScheduler
    from mindroom.tool_jobs.runtime import BackgroundOutcome, JobSpec, ToolJobRuntime
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["delegation_call_job"]

logger = get_logger(__name__)


@dataclass(frozen=True)
class _ChildOutcome:
    """Retained outcome and executable ownership observed by its actual envelope."""

    response: RunRecord
    toolkit_owners: Mapping[tuple[str, str], str]
    parent_channel: ParentChannelState = field(default_factory=ParentChannelState)


async def _run_child(
    child: DelegationChild,
    *,
    run_child: ChildResponseRunner,
    config: Config,
    runtime_paths: RuntimePaths,
    refresh_scheduler: KnowledgeRefreshScheduler | None,
    approval_calls: Sequence[ApprovalCall] | None,
    runtime: ToolJobRuntime,
    turn_prompt: str | None = None,
    policy_prompt: str | None = None,
    approved_steering: tuple[str, ...] = (),
    carried_cost: SubagentCost | None = None,
    steering: SteeringChannel | None = None,
    job_turn: ChildJobTurn | None = None,
) -> _ChildOutcome:
    """Run the reserved child in its execution scope; the caller holds its liveness through settlement.

    ``turn_prompt`` is unrendered. On approval resume, ``policy_prompt`` is the stored input that route policy
    must recheck, not the text to render again if the model switches. ``carried_cost`` is inherited job spend.
    """
    assert approval_calls is None or policy_prompt is not None
    needs_slot = approval_calls is None and child.workflow_run_id is None
    async with (
        runtime.child_start_slot() if needs_slot else nullcontext() as release_start_slot,
        child_run_context(
            child,
            config=config,
            runtime_paths=runtime_paths,
            carried_cost=carried_cost,
            resume=approval_calls is not None,
            approved_steering=approved_steering,
            prompt=policy_prompt if approval_calls is not None else turn_prompt,
            steering=steering,
            job_turn=job_turn,
            release_start_slot=release_start_slot,
        ) as observation,
    ):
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
        with guard, named_worker_owner(child.delegation_id, job_attempt_id=observation.turn_id):
            response = await _execute_child(
                child,
                observation=observation,
                run_child=run_child,
                config=config,
                runtime_paths=runtime_paths,
                refresh_scheduler=refresh_scheduler,
                approval_calls=approval_calls,
                prompt=turn_prompt,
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
        msg = "Delegation requester context does not match the child owner"
        raise RuntimeError(msg)
    return context


async def _execute_child(
    child: DelegationChild,
    *,
    observation: ChildRunObservation,
    run_child: ChildResponseRunner,
    config: Config,
    runtime_paths: RuntimePaths,
    refresh_scheduler: KnowledgeRefreshScheduler | None,
    approval_calls: Sequence[ApprovalCall] | None,
    prompt: str | None,
    carried_cost: SubagentCost | None,
) -> _ChildOutcome:
    """Start a fresh envelope or resume the exact stored child under its own scope."""
    identity = child_execution_identity(child)
    context = _require_child_context(identity, runtime_paths, allow_detached=approval_calls is None)
    if approval_calls is None:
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
    evidence = await _await_checkpoint(
        partial(
            read_child_evidence,
            child,
            config,
            runtime_paths,
            retry_as=DelegationPendingError,
        ),
    )
    persisted = evidence.value
    if persisted is None or persisted.status is not RunStatus.paused:
        msg = "Delegated run no longer has its paused approval checkpoint"
        raise RuntimeError(msg)
    observation.subagent_cost.add_stored(persisted.metadata)
    if child.worker_sandbox is not None and (
        (active_placement := placement_for_session(child.session_id)) is None
        or active_placement.subagent_id != child.subagent_id
        or active_placement.resource_profile != child.worker_resource_profile
        or active_placement.sandbox != child.worker_sandbox
    ):
        msg = "Sandboxed subagent placement does not match its retained child before approval resume"
        raise RuntimeError(msg)
    child_context = child_tool_runtime_context(context, child, config=config)
    persisted.check_thread_worker_key(child_context.worker_target().thread_worker_key)
    approved_calls = tuple(call for call in approval_calls if call.approved)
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

    async def check_budget(_build: AgentBuild) -> None:
        await _stop_before_approved_tools(observation, persisted, config, runtime_paths, live_only=True)

    try:
        await _stop_before_approved_tools(observation, persisted, config, runtime_paths)
        await settle_child_response(
            child,
            persisted,
            config=config,
            runtime_paths=runtime_paths,
            approval_calls=approval_calls,
        )
        await _clear_changed_fork_policy(child, persisted, config, runtime_paths)
        return await _start_child_envelope(
            child,
            observation,
            run_child,
            config,
            runtime_paths,
            prompt=prompt if prompt is not None else await original_prompt(child),
            refresh_scheduler=refresh_scheduler,
            paused=PausedRun(
                record=persisted,
                model=resolve_turn_model(
                    config,
                    runtime_paths,
                    ModelScope(entity=child.child_agent_name, explicit=child.model_name),
                    None,
                ),
                calls=tuple(approval_calls),
                required_tool_names=required_tool_names,
                answer=PausedAnswer(text=persisted.content or ""),
                replay_history=True,
                checkpoints=True,
                before_resume=check_budget,
            ),
        )
    except _ApprovedChildBudgetStopError as error:
        return _ChildOutcome(error.record, {})


class _ApprovedChildBudgetStopError(Exception):
    """A budget refusal already settled the child's stored run."""

    def __init__(self, record: RunRecord, reason: str) -> None:
        super().__init__(reason)
        self.record = record


async def _clear_changed_fork_policy(
    child: DelegationChild,
    persisted: RunRecord,
    config: Config,
    runtime_paths: RuntimePaths,
) -> None:
    """Invalidate the paused row before a tool receipt can outlive a crash during this resume."""
    metadata = persisted.metadata or {}
    saved = metadata.get(FORK_POLICY)
    if child.workflow_run_id is None or child.workflow_fork_policy is not None or saved is None:
        return
    if saved == executed_fork_policy(child, config):
        return
    storage_config = delegation_storage_config(config, child.storage_bindings)
    changes = {FORK_POLICY: None}
    if not await run_session_storage_operation(
        partial(open_child_storage, storage_config, runtime_paths, child_execution_identity(child)),
        lambda opened: opened.patch_run_metadata(child.session_id, persisted.run_id, changes),
        session_id=child.session_id,
    ):
        msg = "Cannot verify the paused workflow child before approval resume."
        raise RuntimeError(msg)
    persisted.metadata = metadata | changes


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
) -> None:
    """Retry transient spend reads early; settle without dispatch if the cap binds or spend cannot be verified."""
    stop = (
        observation.live_approval_budget_stop()
        if live_only
        else await _await_checkpoint(partial(observation.approval_budget_stop, persisted, config, runtime_paths))
    )
    if stop is None:
        return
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
    raise _ApprovedChildBudgetStopError(settled or persisted, reason)


async def _start_child_envelope(
    child: DelegationChild,
    observation: ChildRunObservation,
    run_child: ChildResponseRunner,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    prompt: str,
    refresh_scheduler: KnowledgeRefreshScheduler | None,
    paused: PausedRun | None = None,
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
            paused=paused,
        )
    except ResponsePausedForApproval as suspension:
        # The paused attempt published its run id and model when it started, through ``run_child``.
        toolkit_owners = suspension.paused.toolkit_owners
    response = observation.current_record()
    if response is None:
        msg = result or "Delegated execution did not retain its exact run outcome"
        raise RuntimeError(msg)
    return _ChildOutcome(response, toolkit_owners)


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


def _child_result_text(child: DelegationChild) -> str:
    result = child.result or "Agent completed the task but returned no content."
    if child.status != "completed":
        result = f"Delegation to '{child.child_agent_name}' {child.status}: {result}"
    return result


def _require_interactive_approval(owner: ToolExecutionIdentity) -> None:
    if owner.channel == "headless":
        msg = "Headless workflows cannot request human approval."
        raise RuntimeError(msg)


async def _reauthorize_resumed_child(
    child: DelegationChild,
    prompt: str,
    paused: RunRecord,
    live_config: Config,
    runtime_paths: RuntimePaths,
    owner: ToolExecutionIdentity,
) -> tuple[Config, tuple[str, ...]] | str:
    """Recheck a paused child's grant, prompt and every retained parent task on the resumed route."""
    try:
        authorized = reauthorize_child(
            child,
            prompt,
            config=live_config,
            runtime_paths=runtime_paths,
            execution_identity=owner,
        )
    except ModelPolicyError as error:
        return str(error)
    if isinstance(authorized, str):
        return authorized
    for model in (child.requested_model_name, child.model_name):
        if model is not None and (
            refusal := check_model_allowed(
                authorized,
                child.child_agent_name,
                model,
                site="resumed subagent",
            )
        ):
            return str(refusal)
    steering = retained_parent_steering(paused.messages, child.caller_agent_name)
    # A fold may have absorbed an earlier note into the summary that the resumed request also replays.
    delivered = (await load_paused_child_tools(child, runtime_paths)).delivered_parent_steering
    steering += tuple((Counter(delivered) - Counter(steering)).elements())
    check = partial(
        check_child_dispatch_policy,
        child,
        config=authorized,
        runtime_paths=runtime_paths,
        execution_identity=owner,
    )
    if (denial := await check(task=prompt, operation="continue")) is not None:
        return denial
    for task in steering:
        if (denial := await check(task=task, operation="steer")) is not None:
            return denial
    return authorized, steering


async def _run_job_child(  # noqa: C901, PLR0915 - Reserve, run and settle one job even when it pauses.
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
    turn_prompt: str | None,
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
        runtime=runtime,
    )
    # Settlement stays inside this claim, so recovery cannot take a child that failed before its terminal state.
    async with subagent_liveness(child, runtime_paths), AsyncExitStack() as stack:
        steering: SteeringChannel | None = None
        job_turn: ChildJobTurn | None = None
        primary_error: str | None = None

        async def end_paused_turn() -> None:
            if job_turn is not None:
                await job_turn.drain()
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
            if (
                owner.channel == "matrix"
                and child.agent_mode == "standard"
                and child.worker_sandbox is None
                and child.workflow_run_id is None
            ):
                job_turn = ChildJobTurn(runtime, child)
                stack.callback(job_turn.release_budget)
            if child.workflow_run_id is None:
                steering = stack.enter_context(
                    steering_channel(
                        storage_root=runtime_paths.storage_root,
                        subagent_id=child.subagent_id,
                        job_id=job_id,
                        child_agent_name=child.child_agent_name,
                        caller_agent_name=child.caller_agent_name,
                        owner=owner,
                        caller_depth=child.depth - 1,
                        storage_bindings=child.storage_bindings,
                        title=child.title,
                        peers=lambda prefix: runtime.peer_channels(job_id, runtime_paths.storage_root, prefix),
                        model_provider=lambda: child.requested_model_name,
                        resolved_model_provider=lambda: child.model_name,
                        dispatch_snapshot=SteeringDispatchSnapshot.capture(config, runtime_paths),
                        has_persona_override=child.persona is not None,
                        has_tool_override=child.persona is not None and child.persona.tools is not None,
                        dedicated_worker=child.dedicated_worker,
                        has_fork=child.forked_from_subagent_id is not None or child.workflow_fork_policy is not None,
                        session_id=child.session_id,
                        grant=delegation_grant(child),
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
                turn_prompt=turn_prompt,
                steering=steering,
                job_turn=job_turn,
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
                policy_prompt = stored_turn_input(outcome.response.messages).prompt_text
                authorized = (
                    "Cannot verify the paused delegation prompt."
                    if policy_prompt is None
                    else await _reauthorize_resumed_child(
                        child,
                        policy_prompt,
                        outcome.response,
                        live_config,
                        runtime_paths,
                        owner,
                    )
                )
                if isinstance(authorized, str):
                    await end_paused_turn()
                    await interrupt_child(
                        child,
                        config=live_config,
                        runtime_paths=runtime_paths,
                        reason=authorized,
                        status="failed",
                        undispatched_call_ids=confirmation_call_ids(outcome.response),
                    )
                    break
                config, approved_steering = authorized
                outcome = await run(
                    config=config,
                    approval_calls=calls,
                    turn_prompt=turn_prompt,
                    policy_prompt=policy_prompt,
                    approved_steering=approved_steering,
                    steering=steering,
                    job_turn=job_turn,
                )
        except asyncio.CancelledError:
            try:
                await end_paused_turn()
            finally:
                await interrupt_stopped_child(child, config=config, runtime_paths=runtime_paths)
            raise
        except Exception as error:
            # What the failed child hands its caller, credentials redacted, however its cleanup ends.
            primary_error = redact_sensitive_text(failure_text(error))
            try:
                try:
                    await end_paused_turn()
                finally:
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


def delegation_call_job(  # noqa: C901 - Workflow file receipts and ordinary child results differ.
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
    fork: SubagentForkCut | None = None,
) -> JobSpec | str:
    """Return the job a prepared subagent call runs as, known as its child, or why the call cannot run.

    The job runs the child with the call's plugin hooks around it. The child's status decides the job's: the output
    policy shapes only the text, so a saved failure still fails the job and the call. ``prompt`` is
    what the child's first response is sent in place of its task, which stays its label; no other child receives it,
    nor ``carried_cost``, what its turn starts from having received (``child_run_context``). ``paused`` is the paused run
    of ``child``'s turn and the owners its job saved (`APPROVAL_TOOLKITS_KEY`): the job then resumes that turn
    instead of starting one. A fresh fork copies its history only after its hooks allow it to start.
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
            if fork is not None:
                await seed_fork_child(child, fork, config, runtime_paths)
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
                turn_prompt=prompt,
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
