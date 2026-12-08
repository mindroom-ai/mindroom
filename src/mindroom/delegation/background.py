"""A subagent call's job: the child it is known by, its saved snapshot, outcome, and cleanup."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, replace
from functools import partial
from typing import TYPE_CHECKING, Any, cast

from mindroom.constants import JOB_ACKNOWLEDGED_BY_KEY, LEGACY_COST_ID, WORKFLOW_RECEIPT_PREFIX
from mindroom.delegation.cost import SubagentCost, carried_subagent_cost
from mindroom.delegation.sessions import SubagentSessionError, subagent_recovery_lock
from mindroom.delegation.state import TERMINAL_CHILD_STATUSES, DelegationChild, interrupted_by_restart
from mindroom.event_journal.tool_jobs import job_delegation_id_from_payload
from mindroom.tool_jobs.results import ToolResultPayload, encode_result_payload
from mindroom.tool_jobs.runtime import BackgroundJob, BackgroundOutcome, JobRecoveryBlockedError, JobSpec

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence

    from mindroom.constants import RuntimePaths
    from mindroom.delegation.state import DelegationTerminalStatus
    from mindroom.workflow_runs.store import WorkflowRunStore

__all__ = [
    "DELEGATION_VETOED_KEY",
    "carried_job_cost",
    "child_snapshot",
    "delegation_child",
    "delegation_job",
    "delegation_outcome",
    "reconcile_delegation",
]

DELEGATION_VETOED_KEY = "delegation_vetoed"


def child_snapshot(child: DelegationChild) -> dict[str, Any]:
    """Keep execution identity in metadata; the job outcome owns retained result text."""
    return asdict(replace(child, result=None))


def delegation_child(job: BackgroundJob) -> DelegationChild:
    """Reconstruct the child a subagent job saved in its adapter."""
    if job.kind != "delegation":
        msg = "Job does not represent a native delegation."
        raise SubagentSessionError(msg)
    return DelegationChild.from_dict(job.adapter["child"])


def _job_acknowledgers(
    jobs: Iterable[BackgroundJob],
    workflow_store: WorkflowRunStore | None = None,
) -> dict[str, str | None]:
    """Read who acknowledged each job, from delegation adapters or the workflow ledger."""
    acknowledgers: dict[str, str | None] = {}
    for job in jobs:
        if job.kind == "workflow":
            run_id = job.adapter.get("workflow")
            acknowledgers[f"{WORKFLOW_RECEIPT_PREFIX}{job.job_id}"] = (
                workflow_store.invocation_acknowledger(run_id, job.job_id)
                if job.consumed and isinstance(run_id, str) and workflow_store is not None
                else None
            )
        elif (receipt := job_delegation_id_from_payload(job.kind, job.adapter)) is not None:
            by = job.adapter.get(JOB_ACKNOWLEDGED_BY_KEY) if job.consumed else None
            acknowledgers[receipt] = by if isinstance(by, str) else None
    return acknowledgers


async def carried_job_cost(
    ran: Mapping[str, Mapping[str, Any] | None],
    load_jobs: Callable[[Sequence[str]], Awaitable[Iterable[BackgroundJob]]],
    *,
    workflow_store: WorkflowRunStore | None = None,
) -> SubagentCost:
    """Return what cut-short runs received, loading only the jobs named by their receipts."""
    received = SubagentCost.from_metadata(*ran.values())
    received.receipts.pop(LEGACY_COST_ID, None)
    ids = received.receipts.keys() | received.received
    jobs = await load_jobs(tuple(ids)) if ids else ()
    acknowledgers = (
        await asyncio.to_thread(_job_acknowledgers, jobs, workflow_store)
        if workflow_store is not None and any(receipt.startswith(WORKFLOW_RECEIPT_PREFIX) for receipt in ids)
        else _job_acknowledgers(jobs)
    )
    return carried_subagent_cost(ran, acknowledgers, received)


def delegation_outcome(status: DelegationTerminalStatus, text: str) -> BackgroundOutcome:
    """Keep a child's full text in the job payload; job metadata keeps only its summary."""
    return BackgroundOutcome(status, text, result_payload=encode_result_payload(ToolResultPayload(value=text)))


def _terminal(child: DelegationChild) -> BackgroundOutcome | None:
    # A child rebuilt from its saved snapshot has no result, so cleanup must settle it.
    if child.result is None or child.status not in TERMINAL_CHILD_STATUSES:
        return None
    outcome = delegation_outcome(cast("DelegationTerminalStatus", child.status), child.result)
    if interrupted_by_restart(child):
        # A turn a restart cut short interrupts its job, which the runtime may continue; any other end is the job's.
        outcome.status = "interrupted"
    return outcome


async def reconcile_delegation(
    job: BackgroundJob,
    *,
    cleanup: Callable[[DelegationChild], Awaitable[None]],
    runtime_paths: RuntimePaths | None = None,
    child: DelegationChild | None = None,
) -> BackgroundOutcome | None:
    """Settle a stopped subagent job's child, under its recovery lock when rebuilt from its saved snapshot.

    A live child already settled by its job needs no cleanup.
    """
    if job.kind != "delegation":
        return None
    child = child or delegation_child(job)
    if _terminal(child) is None:
        if runtime_paths is not None:
            with subagent_recovery_lock(child.subagent_id, runtime_paths) as acquired:
                if not acquired:
                    msg = "Native child is still executing; recovery cannot settle it."
                    raise JobRecoveryBlockedError(msg)
                await cleanup(child)
        else:
            await cleanup(child)
    job.adapter["child"] = child_snapshot(child)
    return _terminal(child)


def delegation_job(
    child: DelegationChild,
    operation: Callable[[], Awaitable[BackgroundOutcome]],
    *,
    cleanup: Callable[[DelegationChild], Awaitable[None]],
) -> JobSpec:
    """Return the job that runs ``operation`` for ``child``, known as that child, and settles it with ``cleanup``.

    The saved child is the one admitted until the operation saves a newer one, and the one it ended with once it ends;
    a cancellation or shutdown in this process settles the live child, which recovery after a crash rebuilds from the
    saved one.
    """
    adapter: dict[str, Any] = {"child": child_snapshot(child)}

    async def run() -> BackgroundOutcome:
        try:
            return await operation()
        finally:
            adapter["child"] = child_snapshot(child)

    return JobSpec(
        tool_name=child.child_agent_name,
        kind="delegation",
        adapter=adapter,
        operation=run,
        cancel=partial(reconcile_delegation, cleanup=cleanup, child=child),
    )
