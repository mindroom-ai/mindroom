"""A subagent call's job: the child it is known by, its saved snapshot, outcome, and cleanup."""

from __future__ import annotations

from dataclasses import asdict, replace
from functools import partial
from typing import TYPE_CHECKING, Any, cast

from mindroom.delegation.audit import child_record_receipt
from mindroom.delegation.cost import SubagentCost, carried_subagent_cost
from mindroom.delegation.lifecycle import child_tool_result
from mindroom.delegation.sessions import SubagentSessionError, subagent_recovery_lock
from mindroom.delegation.state import TERMINAL_CHILD_STATUSES, DelegationChild, interrupted_by_restart
from mindroom.event_journal.tool_jobs import job_delegation_id_from_payload
from mindroom.logging_config import get_logger
from mindroom.run_metadata_keys import LEGACY_COST_ID
from mindroom.tool_jobs.results import ToolResultPayload, encode_result_payload
from mindroom.tool_jobs.runtime import BackgroundJob, BackgroundOutcome, JobRecoveryBlockedError, JobSpec
from mindroom.workflow_constants import JOB_ACKNOWLEDGED_BY_KEY, WORKFLOW_RECEIPT_PREFIX

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.delegation.state import DelegationTerminalStatus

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
logger = get_logger(__name__)


def child_snapshot(child: DelegationChild) -> dict[str, Any]:
    """Keep execution identity in metadata; the job outcome owns retained result text."""
    return asdict(replace(child, result=None))


def delegation_child(job: BackgroundJob) -> DelegationChild:
    """Reconstruct the child a subagent job saved in its adapter."""
    if job.kind != "delegation":
        msg = "Job does not represent a native delegation."
        raise SubagentSessionError(msg)
    return DelegationChild.from_dict(job.adapter["child"])


def _job_acknowledgers(jobs: Iterable[BackgroundJob]) -> dict[str, str | None]:
    """Return the saved acknowledging run per receipt; None means no acknowledgement was recorded."""
    acknowledgers: dict[str, str | None] = {}
    for job in jobs:
        receipt = (
            f"{WORKFLOW_RECEIPT_PREFIX}{job.job_id}"
            if job.kind == "workflow"
            else job_delegation_id_from_payload(job.kind, job.adapter)
        )
        if receipt is not None:
            by = job.adapter.get(JOB_ACKNOWLEDGED_BY_KEY) if job.consumed else None
            acknowledgers[receipt] = by if isinstance(by, str) else None
    return acknowledgers


async def carried_job_cost(
    ran: Mapping[str, Mapping[str, Any] | None],
    load_jobs: Callable[[Sequence[str]], Awaitable[Iterable[BackgroundJob]]],
) -> SubagentCost:
    """Return what cut-short runs received, loading only the jobs named by their receipts."""
    received = SubagentCost.from_metadata(*ran.values())
    received.receipts.pop(LEGACY_COST_ID, None)
    ids = received.receipts.keys() | received.received
    return carried_subagent_cost(ran, _job_acknowledgers(await load_jobs(tuple(ids))) if ids else {}, received)


def delegation_outcome(
    status: DelegationTerminalStatus,
    text: str,
    *,
    delivery: str | dict[str, object] | None = None,
    child: DelegationChild | None = None,
) -> BackgroundOutcome:
    """Keep the full delivery in the job payload and summarize its text separately."""
    value = text if delivery is None else delivery
    if child is not None and child.workflow_run_id is not None and status == "cancelled" and child.budget_stopped:
        value = {"error": value, "budget_stopped": child.budget_status}
    payload = encode_result_payload(ToolResultPayload(value=value))
    return BackgroundOutcome(status, text, result_payload=payload)


async def _terminal(
    child: DelegationChild,
    config: Config | None,
    runtime_paths: RuntimePaths | None,
) -> BackgroundOutcome | None:
    # A child rebuilt from its saved snapshot has no result, so cleanup must settle it.
    if child.result is None or child.status not in TERMINAL_CHILD_STATUSES:
        return None
    delivery: dict[str, object] | str | None = None
    if child.workflow_run_id is None:
        receipt = f"Subagent ID: {child.subagent_id}"
        if config is not None and runtime_paths is not None:
            try:
                receipt = await child_record_receipt(child, config=config, runtime_paths=runtime_paths)
            except Exception as exc:
                # Failure to reopen the optional audit record must not replace a known terminal outcome.
                logger.warning(
                    "delegation_record_receipt_unavailable",
                    delegation_id=child.delegation_id,
                    error_type=type(exc).__name__,
                )
        delivery = await child_tool_result(child, child.result, receipt, failed=child.status != "completed")
    outcome = delegation_outcome(
        cast("DelegationTerminalStatus", child.status),
        child.result,
        delivery=delivery,
        child=child,
    )
    if interrupted_by_restart(child):
        # A turn a restart cut short interrupts its job, which the runtime may continue; any other end is the job's.
        outcome.status = "interrupted"
    return outcome


async def reconcile_delegation(
    job: BackgroundJob,
    *,
    cleanup: Callable[[DelegationChild], Awaitable[None]],
    config: Config | None = None,
    runtime_paths: RuntimePaths | None = None,
    child: DelegationChild | None = None,
) -> BackgroundOutcome | None:
    """Settle a stopped subagent job's child, under its recovery lock when rebuilt from its saved snapshot.

    A live child already settled by its job needs no cleanup.
    """
    if job.kind != "delegation":
        return None
    live = child is not None
    child = child or delegation_child(job)
    if child.result is None or child.status not in TERMINAL_CHILD_STATUSES:
        if live or runtime_paths is None:
            await cleanup(child)
        else:
            with subagent_recovery_lock(child.subagent_id, runtime_paths) as acquired:
                if not acquired:
                    msg = "Native child is still executing; recovery cannot settle it."
                    raise JobRecoveryBlockedError(msg)
                await cleanup(child)
    job.adapter["child"] = child_snapshot(child)
    return await _terminal(child, config, runtime_paths)


def delegation_job(
    child: DelegationChild,
    operation: Callable[[], Awaitable[BackgroundOutcome]],
    *,
    cleanup: Callable[[DelegationChild], Awaitable[None]],
    config: Config | None = None,
    runtime_paths: RuntimePaths | None = None,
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
        cancel=partial(reconcile_delegation, cleanup=cleanup, child=child, config=config, runtime_paths=runtime_paths),
    )
