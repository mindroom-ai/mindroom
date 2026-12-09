"""Recover retained child turns above the handle and conversation stores."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Literal

from mindroom.ai_run_metadata import prior_usage_by_run
from mindroom.constants import LEGACY_COST_ID
from mindroom.delegation.background import delegation_child
from mindroom.delegation.cost import SubagentCost, receiving_subagent_cost
from mindroom.delegation.hooks import after_delegation
from mindroom.delegation.lifecycle import finish_child_turn, price_child, settle_child_response
from mindroom.delegation.sessions import (
    SUBAGENT_BUSY,
    SubagentSessionError,
    continuation_owners,
    load_owned_subagent_turn,
    load_retained_subagent_turn,
    load_subagent,
    matches_subagent_owner,
    subagent_recovery_lock,
)
from mindroom.delegation.state import (
    DELEGATION_STATE_KEY,
    RESTART_INTERRUPTION_REASON,
    TERMINAL_CHILD_STATUSES,
    DelegationChild,
    DelegationState,
    child_execution_identity,
    child_scope,
    interrupted_by_restart,
)
from mindroom.delegation.storage import delegation_storage_config, open_child_storage
from mindroom.event_journal.tool_jobs import TERMINAL_STATUSES
from mindroom.history.run_checkpoint import checkpoint_has_settled_usage, is_recovered_run, recover_interrupted_run
from mindroom.history.session_context import create_scope_session_storage
from mindroom.history.storage import new_scope_session
from mindroom.history.types import HistoryScope
from mindroom.llm.runs import RunRecord, RunStatus, TeamRunRecord
from mindroom.logging_config import get_logger
from mindroom.session_storage.lanes import run_session_storage_operation
from mindroom.tool_jobs.control import job_stopped_by_shutdown
from mindroom.tool_jobs.instances import get_background_runtime
from mindroom.tool_system.worker_routing import parse_tool_execution_identity_payload

if TYPE_CHECKING:
    from collections.abc import Callable, Collection

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.delegation.cost import DirectChildRun
    from mindroom.event_journal.approval_continuations import ApprovalContinuation
    from mindroom.llm.runs import AnyRunRecord, ToolExecution
    from mindroom.session_storage.store import ConversationStore
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = [
    "ChildToolEvidence",
    "cancel_approval_delegations",
    "interrupt_child",
    "interrupt_stopped_child",
    "load_settled_subagent",
    "paused_for_approval",
    "read_child_run",
    "settled_subagent",
]

type ChildToolEvidence = dict[str, list[ToolExecution]]

logger = get_logger(__name__)


async def load_settled_subagent(
    subagent_id: str,
    *,
    owner: ToolExecutionIdentity,
    config: Config,
    runtime_paths: RuntimePaths,
    depth: int,
    settle: bool = True,
) -> DelegationChild:
    """Load a scoped handle for a follow-up, optionally settling an abandoned attempt.

    A handle whose current turn's job has not ended yet is refused as busy.
    """
    load = settled_subagent if settle else load_subagent
    child = await load(subagent_id, owner=owner, config=config, runtime_paths=runtime_paths, depth=depth)
    if _job_still_runs(child, runtime_paths):
        # A settled child's job still delivers its answer, or continues the turn a restart stopped; until that job
        # ends, the subagent is its.
        raise SubagentSessionError(SUBAGENT_BUSY)
    return child


async def settled_subagent(
    subagent_id: str,
    *,
    owner: ToolExecutionIdentity,
    config: Config,
    runtime_paths: RuntimePaths,
    depth: int,
) -> DelegationChild:
    """Load a scoped handle, first settling an abandoned attempt under its recovery lock, so this writes state."""
    load = partial(load_subagent, subagent_id, owner=owner, config=config, runtime_paths=runtime_paths, depth=depth)
    child = await load()
    if child.status == "running":
        with subagent_recovery_lock(subagent_id, runtime_paths) as acquired:
            if acquired:
                child = await load()
                if child.status == "running":
                    await _recover_subagent_turn(child, config=config, runtime_paths=runtime_paths)
    return child


def _job_still_runs(child: DelegationChild, runtime_paths: RuntimePaths) -> bool:
    """Return whether a subagent job of this process holds the child's subagent and has not ended yet.

    The job is matched by the subagent, not by the turn: a job that continues after a restart names its next turn
    before the handle does.
    """
    runtime = get_background_runtime(runtime_paths)
    return runtime is not None and any(
        job.kind == "delegation"
        and job.status not in TERMINAL_STATUSES
        and delegation_child(job).subagent_id == child.subagent_id
        for job in runtime.retained_jobs()
    )


def _with_child_evidence(
    storage: ConversationStore,
    run: RunRecord,
    session_id: str,
    tools: ChildToolEvidence,
) -> RunRecord:
    """Keep predecessor tools in their own run, even when providers repeat a call ID."""
    tools[run.run_id] = run.tools or []
    prior = tuple(key for key in prior_usage_by_run(run.metadata) if key != LEGACY_COST_ID)
    for run_id in prior:
        if (
            run_id not in tools
            and (earlier := storage.get_run(run_id)) is not None
            and earlier.session_id == session_id
        ):
            tools[run_id] = earlier.tools or []
    calls = storage.run_provider_calls(session_id, prior, include_members=False) if prior else ()
    return replace(run, provider_calls=[*calls, *run.provider_calls]) if calls else run


async def _run_child_storage_operation[Result](
    config: Config,
    paths: RuntimePaths,
    identity: ToolExecutionIdentity,
    operation: Callable[[ConversationStore], Result],
    *,
    session_id: str,
) -> Result:
    """Distinguish child store failures from primary-owned handle I/O errors."""
    try:
        return await run_session_storage_operation(
            partial(open_child_storage, config, paths, identity),
            operation,
            session_id=session_id,
        )
    except Exception as error:
        if isinstance(error, (RuntimeError, TypeError, ValueError, KeyError)):
            raise
        msg = f"Cannot access child conversation storage for {identity.agent_name}: {error}"
        raise RuntimeError(msg) from error


async def read_child_run(
    child: DelegationChild | DirectChildRun,
    config: Config,
    paths: RuntimePaths,
    *,
    tool_evidence: ChildToolEvidence | None = None,
) -> RunRecord | None:
    """Read one exact child run, optionally collecting tool evidence by originating run id."""
    if isinstance(child, DelegationChild):
        identity, bindings, run_id = child_execution_identity(child), child.storage_bindings, child.run_id
    else:
        identity = parse_tool_execution_identity_payload(child["execution_identity"])
        bindings, run_id = child["storage_bindings"], child["run_id"]
    session_id = identity.session_id
    if session_id is None:
        msg = "Delegation execution identity has no session"
        raise RuntimeError(msg)

    def read(storage: ConversationStore) -> RunRecord | None:
        # Each turn owns its exact run even after later follow-ups reuse the session.
        response = storage.get_run(run_id)
        if not isinstance(response, RunRecord):
            return None
        if not response.run_id or response.session_id != session_id or response.user_id != identity.requester_id:
            msg = "Delegation session contains an outcome outside its requester identity"
            raise RuntimeError(msg)
        if response.metadata is not None and not isinstance(response.metadata, dict):
            msg = "Delegation run metadata must be a JSON object"
            raise TypeError(msg)
        return response if tool_evidence is None else _with_child_evidence(storage, response, session_id, tool_evidence)

    return await _run_child_storage_operation(
        delegation_storage_config(config, bindings),
        paths,
        identity,
        read,
        session_id=session_id,
    )


async def paused_for_approval(child: DelegationChild, config: Config, paths: RuntimePaths) -> RunRecord | None:
    """Return the run of ``child``'s current turn when it is paused on calls that wait for an approval, and on no other."""
    turn = await load_retained_subagent_turn(child, paths) or child
    run = await read_child_run(turn, config, paths)
    waits = [tool for tool in (run.tools or ()) if tool.is_paused] if run is not None else []
    paused = run is not None and run.status == RunStatus.paused and bool(waits)
    return run if paused and not any(tool.external_execution_required for tool in waits) else None


async def _recover_subagent_turn(child: DelegationChild, *, config: Config, runtime_paths: RuntimePaths) -> None:
    """Reconcile an abandoned running claim while its exclusive liveness lock is held."""
    response = await read_child_run(child, config, runtime_paths)
    if response is not None and response.status == RunStatus.paused:
        await settle_child_response(child, response, config=config, runtime_paths=runtime_paths)
        return
    await interrupt_child(
        child,
        config=config,
        runtime_paths=runtime_paths,
        reason=RESTART_INTERRUPTION_REASON,
        status="failed",
    )


async def interrupt_stopped_child(
    child: DelegationChild,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    cancel_reason: str = "Delegation cancelled.",
) -> None:
    """Settle a child its job stopped: a shutdown or restart interrupts it as crash recovery does, else it is cancelled.

    A job cancelled while it waited to continue a turn a restart had already settled ends cancelled too: its handle
    keeps that turn as the restart left it, for a follow-up to continue. A shutdown or restart leaves the paused turn
    of a workflow run's agent as it is (`paused_for_approval`).
    """
    shutdown = job_stopped_by_shutdown()
    if shutdown and child.workflow_run_id is not None and await paused_for_approval(child, config, runtime_paths):
        # The agent of a workflow run's call that waited for a person keeps its paused turn, which never ran the
        # calls it asked about: the next start resumes it with the decisions its cards hold by then.
        child.status = "paused"
        return
    await interrupt_child(
        child,
        config=config,
        runtime_paths=runtime_paths,
        reason=RESTART_INTERRUPTION_REASON if shutdown else cancel_reason,
        status="failed" if shutdown else "cancelled",
    )
    if not shutdown and interrupted_by_restart(child):
        child.status, child.result = "cancelled", cancel_reason


async def interrupt_child(
    child: DelegationChild,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    reason: str,
    status: Literal["cancelled", "failed"] = "cancelled",
) -> None:
    """Settle retained descendants and preserve any already completed child outcome."""
    retained = await load_retained_subagent_turn(child, runtime_paths)
    if retained is not None:
        child.adopt_retained_attempt(retained)
        # What the saved turn cost so far stands too; a settlement below adds only what it settles.
        child.cost_usd, child.subagents_cost_usd = retained.cost_usd, retained.subagents_cost_usd
        child.own_cost_unknown = retained.own_cost_unknown
        child.subagents_cost_unknown = retained.subagents_cost_unknown
        if retained.status in TERMINAL_CHILD_STATUSES:
            # A settlement saved before a crash stands; only finish projecting it.
            child.status, child.result = retained.status, retained.result
            await finish_child_turn(child, config=config, runtime_paths=runtime_paths)
            return
    config = delegation_storage_config(config, child.storage_bindings)
    response = await read_child_run(child, config, runtime_paths)
    # A run recovery already finished did not complete: only its handle is left to settle.
    recovered = response is not None and is_recovered_run(response)
    if response is not None and response.status == RunStatus.completed and not recovered:
        await settle_child_response(child, response, config=config, runtime_paths=runtime_paths)
        return
    if response is not None and not recovered:
        await _cancel_delegations(
            response,
            parent_run_id=child.run_id,
            parent_owners=(child_execution_identity(child),),
            config=config,
            runtime_paths=runtime_paths,
            reason=reason,
        )

        def persist(storage: ConversationStore) -> None:
            # The run exists; this rewrites its row through a stand-in session.
            stand_in = new_scope_session(session_id=child.session_id, scope=child_scope(child))
            # A run a restart or a stop cut short keeps its work as a turn the child's follow-ups replay.
            if recover_interrupted_run(storage, stand_in, response):
                return
            # Keep non-replayable runs hidden, but record any settled usage their checkpoint left out.
            record_usage = checkpoint_has_settled_usage(response)
            response.status = RunStatus.cancelled if status == "cancelled" else RunStatus.error
            response.error = reason
            for tool in response.tools or ():
                if tool.is_paused:
                    tool.result = reason
                    tool.is_error = True
                tool.requires_confirmation = False
                tool.external_execution_required = False
            storage.save_run(stand_in, response, record_usage=record_usage)

        # The save runs in the parent's context; the child's run keeps its own stored cost, not the parent's.
        with receiving_subagent_cost(SubagentCost()):
            await _run_child_storage_operation(
                config,
                runtime_paths,
                child_execution_identity(child),
                persist,
                session_id=child.session_id,
            )
    if response is not None:
        # What the cut-short turn spent stands as its cost, which the turn that receives its job's result adds.
        await price_child(child, response, config, runtime_paths)
    await finish_child_turn(child, config=config, runtime_paths=runtime_paths, status=status, reason=reason)


async def _cancel_delegations(
    response: AnyRunRecord,
    *,
    parent_run_id: str,
    parent_owners: Collection[ToolExecutionIdentity],
    config: Config,
    runtime_paths: RuntimePaths,
    reason: str,
) -> None:
    """Cancel retained descendants without running any of their pending tools."""
    state = DelegationState.from_metadata(response.metadata)
    verified: dict[str, tuple[DelegationChild, ToolExecutionIdentity]] = {}
    for index, child in enumerate(state.children):
        child_is_terminal = isinstance(child.status, str) and child.status in TERMINAL_CHILD_STATUSES
        match = await load_owned_subagent_turn(
            child,
            owners=parent_owners,
            parent_run_id=parent_run_id,
            runtime_paths=runtime_paths,
        )
        if match is None:
            if not child_is_terminal:
                logger.warning(
                    "delegation_cancel_unverified_child",
                    parent_run_id=parent_run_id,
                    subagent_id=child.subagent_id,
                    delegation_id=child.delegation_id,
                )
            continue
        retained, _ = match
        state.children[index] = retained
        if retained.status not in TERMINAL_CHILD_STATUSES or not child_is_terminal:
            await interrupt_child(retained, config=config, runtime_paths=runtime_paths, reason=reason)
        verified[retained.parent_requirement_id] = match
    for pause_id, hook_state in state.hooks.items():
        if (match := verified.get(pause_id)) is None:
            continue
        retained, owner = match
        if matches_subagent_owner(hook_state.execution_identity, owner):
            await after_delegation(
                hook_state,
                config=config,
                runtime_paths=runtime_paths,
                result=retained.result,
                error=asyncio.CancelledError(reason) if retained.status == "cancelled" else None,
            )
    state.clear_pending()
    if (response.metadata or {}).get(DELEGATION_STATE_KEY):
        response.metadata = {**(response.metadata or {}), DELEGATION_STATE_KEY: state.to_dict()}


async def cancel_approval_delegations(
    continuation: ApprovalContinuation,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    reason: str,
) -> None:
    """Read the frozen root scope and settle its retained child waits on failure."""
    config = delegation_storage_config(config, continuation.delegation_storage_bindings)
    scope = continuation.history_scope
    if scope is None:
        if continuation.entity_kind == "team":
            return
        scope = HistoryScope(kind="agent", scope_id=continuation.entity_name)
    if scope.kind == "agent" and continuation.entity_name not in config.agents:
        return
    storage, response = await run_session_storage_operation(
        partial(
            create_scope_session_storage,
            scope=scope,
            config=config,
            runtime_paths=runtime_paths,
            execution_identity=continuation.execution_identity,
        ),
        lambda opened: (opened, opened.get_run(continuation.run_id)),
        session_id=continuation.session_id,
    )
    if (
        response is None
        or response.session_id != continuation.session_id
        or response.parent_run_id is not None
        or not isinstance(response, TeamRunRecord if continuation.entity_kind == "team" else RunRecord)
        or not isinstance(response.metadata, dict)
        or not response.metadata.get(DELEGATION_STATE_KEY)
    ):
        return
    parent_owners = continuation_owners(continuation)
    await _cancel_delegations(
        response,
        parent_run_id=continuation.run_id,
        parent_owners=parent_owners,
        config=config,
        runtime_paths=runtime_paths,
        reason=reason,
    )
    changes = {DELEGATION_STATE_KEY: (response.metadata or {})[DELEGATION_STATE_KEY]}
    await run_session_storage_operation(
        lambda: storage,
        lambda opened: opened.patch_run_metadata(continuation.session_id, continuation.run_id, changes),
        session_id=continuation.session_id,
    )
