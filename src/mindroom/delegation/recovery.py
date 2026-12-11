"""Recover retained child turns above the handle and conversation stores."""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Literal

from mindroom.ai_run_metadata import prior_usage_by_run
from mindroom.delegation.background import delegation_child
from mindroom.delegation.cost import SubagentCost, receiving_subagent_cost
from mindroom.delegation.hooks import after_delegation
from mindroom.delegation.lifecycle import (
    DelegationPendingError,
    finish_child_turn,
    price_child,
    record_child_budget_stop,
    settle_child_response,
)
from mindroom.delegation.sessions import (
    SUBAGENT_BUSY,
    SubagentSessionError,
    load_retained_subagent_turn,
    load_subagent,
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
from mindroom.delegation.storage import delegation_storage_config, open_child_storage, probe_child_storage
from mindroom.event_journal.tool_jobs import TERMINAL_STATUSES
from mindroom.history.run_checkpoint import checkpoint_has_settled_usage, is_recovered_run, recover_interrupted_run
from mindroom.history.session_context import create_scope_session_storage
from mindroom.history.storage import new_scope_session
from mindroom.history.types import HistoryScope
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.run_metadata_keys import CONTINUED_RUNS_METADATA_KEY, LEGACY_COST_ID
from mindroom.session_storage.lanes import run_session_storage_operation
from mindroom.tool_jobs.control import job_stopped_by_shutdown
from mindroom.tool_jobs.instances import get_background_runtime
from mindroom.tool_system.worker_routing import parse_tool_execution_identity_payload

if TYPE_CHECKING:
    from collections.abc import Iterator

    from mindroom.budgets.run_budget import BudgetLimit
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
    "confirmation_call_ids",
    "interrupt_child",
    "interrupt_stopped_child",
    "load_settled_subagent",
    "paused_for_approval",
    "predecessor_run_ids",
    "read_child_checkpoint",
    "read_child_run",
    "retry_checkpoint_read",
    "settled_subagent",
]

type ChildToolEvidence = dict[str, list[ToolExecution]]


async def load_settled_subagent(
    subagent_id: str,
    *,
    owner: ToolExecutionIdentity,
    config: Config,
    runtime_paths: RuntimePaths,
    depth: int,
) -> DelegationChild:
    """Load a scoped handle for a follow-up, settled as `settled_subagent` settles it.

    A handle whose current turn's job has not ended yet is refused as busy.
    """
    child = await settled_subagent(subagent_id, owner=owner, config=config, runtime_paths=runtime_paths, depth=depth)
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


def predecessor_run_ids(run: RunRecord) -> set[str]:
    """Identify all previous attempts, including billed legs that returned no token metrics."""
    prior = prior_usage_by_run(run.metadata).keys() - {LEGACY_COST_ID}
    continued = (run.metadata or {}).get(CONTINUED_RUNS_METADATA_KEY)
    if isinstance(continued, list):
        prior.update(key for key in continued if isinstance(key, str) and key != LEGACY_COST_ID)
    return prior


def _with_child_evidence(
    storage: ConversationStore,
    run: RunRecord,
    session_id: str,
    tools: ChildToolEvidence | None,
) -> RunRecord:
    """Price predecessor calls, and optionally retain tool evidence by originating run."""
    prior = predecessor_run_ids(run)
    if tools is not None:
        tools[run.run_id] = run.tools or []
        for run_id in prior - tools.keys():
            earlier = storage.get_run(run_id)
            if earlier is not None and earlier.session_id == session_id:
                tools[run_id] = earlier.tools or []
    calls = storage.run_provider_calls(session_id, tuple(prior), include_members=False) if prior else ()
    return replace(run, provider_calls=[*calls, *run.provider_calls]) if calls else run


@contextmanager
def retry_checkpoint_read() -> Iterator[None]:
    """Treat contention as a reason to retry rather than as missing spend."""
    try:
        yield
    except Exception as exc:
        busy = isinstance(exc, BlockingIOError | TimeoutError)
        if isinstance(exc, sqlite3.OperationalError):
            code = vars(exc).get("sqlite_errorcode", 0)
            busy = code & 0xFF in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED} or str(exc) == "database is locked"
        if not busy:
            try:
                from psycopg.errors import LockNotAvailable  # noqa: PLC0415 - optional PostgreSQL extra
                from psycopg_pool import PoolTimeout  # noqa: PLC0415 - optional PostgreSQL extra
            except ImportError:
                pass
            else:
                busy = isinstance(exc, LockNotAvailable | PoolTimeout)
        if not busy:
            raise
        msg = "A delegated run's checkpoint is temporarily unavailable."
        raise DelegationPendingError(msg) from exc


async def read_child_checkpoint(
    child: DelegationChild,
    config: Config,
    paths: RuntimePaths,
    *,
    latest: bool,
) -> tuple[DelegationChild, RunRecord | None]:
    """Read an unfinished turn's billable record, falling back to its retained snapshot on storage loss."""
    try:
        from psycopg import Error as PostgresError  # noqa: PLC0415 - optional PostgreSQL extra
    except ImportError:
        errors = (OSError, sqlite3.DatabaseError, ValueError, KeyError)
    else:
        errors = (OSError, sqlite3.DatabaseError, ValueError, KeyError, PostgresError)
    try:
        with retry_checkpoint_read():
            if latest:
                child = await load_retained_subagent_turn(child, paths) or child
            return child, await read_child_run(child, config, paths, include_predecessor_calls=True)
    except errors:
        return child, None


async def read_child_run(
    child: DelegationChild | DirectChildRun,
    config: Config,
    paths: RuntimePaths,
    *,
    tool_evidence: ChildToolEvidence | None = None,
    include_predecessor_calls: bool = False,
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
    store = await asyncio.to_thread(probe_child_storage, delegation_storage_config(config, bindings), paths, identity)
    if store is None:
        return None

    def read(storage: ConversationStore) -> RunRecord | None:
        # Each turn owns its exact run even after later follow-ups reuse the session.
        response = storage.get_run(run_id)
        if not isinstance(response, RunRecord):
            return None
        if not response.run_id or response.session_id != session_id or response.user_id != identity.requester_id:
            msg = "Delegation session contains an outcome outside its requester identity"
            raise ValueError(msg)
        if tool_evidence is not None or include_predecessor_calls:
            return _with_child_evidence(storage, response, session_id, tool_evidence)
        return response

    try:
        return await run_session_storage_operation(lambda: store, read, session_id=session_id)
    except FileNotFoundError:
        # SQLite may disappear after the probe, including while this read waits for its lane.
        return None


async def paused_for_approval(child: DelegationChild, config: Config, paths: RuntimePaths) -> RunRecord | None:
    """Return the run of ``child``'s current turn when it is paused on calls that wait for an approval, and on no other."""
    turn = await load_retained_subagent_turn(child, paths) or child
    run = await read_child_run(turn, config, paths)
    waits = [tool for tool in (run.tools or ()) if tool.is_paused] if run is not None else []
    paused = run is not None and run.status == RunStatus.paused and bool(waits)
    return run if paused and not any(tool.external_execution_required for tool in waits) else None


def confirmation_call_ids(run: RunRecord | None) -> frozenset[str]:
    """Identify calls in the checkpoint that were still waiting for confirmation."""
    tools = (run.tools or ()) if run is not None else ()
    return frozenset(tool.tool_call_id for tool in tools if tool.requires_confirmation)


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


async def interrupt_child(  # noqa: C901 - persist the exact run before settling its handle
    child: DelegationChild,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    reason: str,
    status: Literal["cancelled", "failed"] = "cancelled",
    budget_stop: BudgetLimit | None = None,
    workflow_budget_stop: bool = False,
    undispatched_call_ids: frozenset[str] = frozenset(),
) -> RunRecord | None:
    """Settle retained descendants and preserve any already completed child outcome."""
    if budget_stop is not None:
        status = "cancelled"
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
            child.runtime_facts = retained.runtime_facts
            await finish_child_turn(child, config=config, runtime_paths=runtime_paths)
            return None
    config = delegation_storage_config(config, child.storage_bindings)
    response = await read_child_run(child, config, runtime_paths)
    # A run recovery already finished did not complete: only its handle is left to settle.
    recovered = response is not None and is_recovered_run(response)
    if response is not None and (
        (response.child_budget_stop == "stop" and response.status != RunStatus.paused)
        or (response.status == RunStatus.completed and not recovered)
    ):
        await settle_child_response(child, response, config=config, runtime_paths=runtime_paths)
        return response
    if response is not None and (not recovered or budget_stop is not None):
        await _cancel_delegations(response, config=config, runtime_paths=runtime_paths, reason=reason)

        def persist(storage: ConversationStore) -> None:
            # The run exists; this rewrites its row through a stand-in session.
            stand_in = new_scope_session(session_id=child.session_id, scope=child_scope(child))
            # A run a restart or a stop cut short keeps its work as a turn the child's follow-ups replay.
            if budget_stop is None and recover_interrupted_run(storage, stand_in, response):
                return
            # Keep non-replayable runs hidden, but record any settled usage their checkpoint left out.
            record_usage = checkpoint_has_settled_usage(response)
            response.status = RunStatus.cancelled if status == "cancelled" else RunStatus.error
            response.error = reason
            if budget_stop is not None:
                record_child_budget_stop(response, "stop", budget_stop, workflow_scope=workflow_budget_stop)
            for tool in response.tools or ():
                if (
                    tool.tool_call_id in undispatched_call_ids
                    and tool.requires_confirmation
                    and tool.confirmed is None
                    and tool.result is None
                    and not tool.external_execution_required
                ):
                    tool.never_started = True
                if tool.is_paused:
                    tool.result = reason
                    tool.is_error = True
                tool.requires_confirmation = False
                tool.external_execution_required = False
            storage.save_run(stand_in, response, record_usage=record_usage)

        # The save runs in the parent's context; the child's run keeps its own stored cost, not the parent's.
        with receiving_subagent_cost(SubagentCost()):
            await run_session_storage_operation(
                partial(open_child_storage, config, runtime_paths, child_execution_identity(child)),
                persist,
                session_id=child.session_id,
            )
    if response is not None:
        # What the cut-short turn spent stands as its cost, which the turn that receives its job's result adds.
        await price_child(child, response, config, runtime_paths)
    await finish_child_turn(
        child,
        config=config,
        runtime_paths=runtime_paths,
        status=status,
        reason=reason,
        interrupted_run=response,
    )
    return response


async def _cancel_delegations(
    response: AnyRunRecord,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    reason: str,
) -> None:
    """Cancel retained descendants without running any of their pending tools."""
    state = DelegationState.from_metadata(response.metadata)
    for child in state.children:
        if child.status not in TERMINAL_CHILD_STATUSES:
            await interrupt_child(child, config=config, runtime_paths=runtime_paths, reason=reason)
    for pause_id, hook_state in state.hooks.items():
        child = next((item for item in state.children if item.parent_requirement_id == pause_id), None)
        await after_delegation(
            hook_state,
            config=config,
            runtime_paths=runtime_paths,
            result=child.result if child is not None else None,
            error=asyncio.CancelledError(reason) if child is None or child.status == "cancelled" else None,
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
    if response is not None and bool((response.metadata or {}).get(DELEGATION_STATE_KEY)):
        await _cancel_delegations(response, config=config, runtime_paths=runtime_paths, reason=reason)
        changes = {DELEGATION_STATE_KEY: (response.metadata or {})[DELEGATION_STATE_KEY]}
        run_id = response.run_id
        await run_session_storage_operation(
            lambda: storage,
            lambda opened: opened.patch_run_metadata(continuation.session_id, run_id, changes),
            session_id=continuation.session_id,
        )
