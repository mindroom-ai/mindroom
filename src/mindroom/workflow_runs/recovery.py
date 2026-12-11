"""What happens to workflow runs after their attempts ended without them: a restart, a reload, a lost worker."""

from __future__ import annotations

import asyncio
from functools import partial
from typing import TYPE_CHECKING, Protocol

from mindroom.logging_config import get_logger
from mindroom.workflow_runs.models import LIVE_RUN_STATES, SERVED_RUN_STATES, WorkflowRunState, nested_owner_parent
from mindroom.workflow_runs.replay import RUN_ENDED
from mindroom.workflow_runs.store import WorkflowRunNotFoundError

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mindroom.workflow_runs.engine import WorkflowEngine
    from mindroom.workflow_runs.models import WorkflowRun

__all__ = ["NO_ACCESS", "recover_runs"]

logger = get_logger(__name__)

NO_ACCESS = "The requester no longer has access."
_JOB_STOPPED = "The run's job was stopped before its next attempt started."


class _Offload(Protocol):
    def __call__[T](self, op: str, operation: Callable[[], T], /) -> Awaitable[T]: ...


async def _to_thread[T](_op: str, operation: Callable[[], T], /) -> T:
    return await asyncio.to_thread(operation)


def _owners_first(runs: list[WorkflowRun]) -> list[WorkflowRun]:
    """Visit each run's owners before it, without following cycles indefinitely."""
    pending = {run.run_id: run for run in runs}
    ordered = []
    for run in runs:
        chain = []
        current = pending.pop(run.run_id, None)
        while current is not None:
            chain.append(current)
            parent = current.owner and nested_owner_parent(current.owner, current.parent_run_id)
            current = pending.pop(parent, None) if parent else None
        ordered.extend(reversed(chain))
    return ordered


async def _owner_chain(engine: WorkflowEngine, run: WorkflowRun, offload: _Offload) -> list[WorkflowRun] | None:
    """Find nested owners from parent to root, ignoring ancestry left by independent resumes."""
    owners: list[WorkflowRun] = []
    seen = {run.run_id}
    while run.owner and (parent := nested_owner_parent(run.owner, run.parent_run_id)) is not None:
        if parent in seen:
            return None
        seen.add(parent)
        run = await offload("owner_chain.get_run", partial(engine.store.get_run, parent))
        owners.append(run)
    if engine.store.is_postgres and (run.owner or "").startswith("inline:") and run.room_id.startswith("headless:"):
        # Only the headless supervisor with a local owner lock can reclaim detached work.
        return None
    return owners


async def recover_runs(  # noqa: C901, PLR0912
    engine: WorkflowEngine,
    job_standing: Callable[[str], str],
    admission: Callable[[str], asyncio.Lock],
    *,
    reply_open: Callable[[str, str, str], Awaitable[bool]] | None = None,
    offload: _Offload = _to_thread,
) -> list[str]:
    """Settle ended attempts; return the runs this pass launched under their saved owner.

    An unfinished job or open reply owns its next attempt. Delete an unadmitted job's intent
    under its admission lock, and fence cancellations and launches by the judged owner and epoch.
    """
    resumed, ending = [], []
    stopping_owners: set[str] = set()
    for listed in _owners_first(await offload("list_runs", partial(engine.store.list_runs, include_finished=False))):
        try:
            run = await offload("get_run", partial(engine.store.get_run, listed.run_id))
            if run.state not in LIVE_RUN_STATES or (owners := await _owner_chain(engine, run, offload)) is None:
                continue
            # The closest blocker decides whether an owner's recursive stop can reach this run.
            blocker = next(
                (
                    owner
                    for owner in owners
                    if owner.state not in LIVE_RUN_STATES
                    or owner.run_id in stopping_owners
                    or engine.is_stopping(owner.run_id)
                ),
                None,
            )
            if blocker is not None:
                if blocker.state not in LIVE_RUN_STATES:
                    ending.append(engine.cancel_as_task(run.run_id, owner=run.owner, epoch=run.epoch, reason=RUN_ENDED))
                    stopping_owners.add(run.run_id)
                continue
            owner_run = owners[-1] if owners else run
            reply_owner = owner_run.owner if (owner_run.owner or "").startswith("turn:") else None
            if reply_owner is not None and not engine.attended(reply_owner):
                reply_id, _, delivery_id = reply_owner.removeprefix("turn:").partition(":")
                args = owner_run.agent_name, reply_id, delivery_id
                reclaimable = await reply_open(*args) if reply_open and reply_id and delivery_id else False
                if owners and (
                    not reclaimable
                    or any(owner.run_id in stopping_owners or engine.is_stopping(owner.run_id) for owner in owners)
                ):
                    # Leave cleanup to the owner of a closed reply or an owner that started stopping during the check.
                    continue
                # For an open delivery, only its reply replay starts the next attempt.
                settled = await engine.settle(run, replay=reclaimable)
                if not reclaimable and settled.state in LIVE_RUN_STATES and not engine.attended(reply_owner):
                    ending.append(
                        engine.cancel_as_task(
                            run.run_id,
                            owner=run.owner,
                            epoch=settled.epoch,
                            state=WorkflowRunState.INTERRUPTED,
                            reason="The reply that owned this workflow was interrupted.",
                        ),
                    )
                    stopping_owners.add(run.run_id)
                continue
            if owners and owner_run.job_id is not None and job_standing(owner_run.job_id) == "stopped":
                # Its owner will stop it; do not start an attempt before that stop lands.
                continue
            standing = "ended" if run.job_id is None else job_standing(run.job_id)
            if standing == "stopped":
                # End in an engine task so waiting for its agents holds up no other run.
                ending.append(engine.cancel_as_task(run.run_id, owner=run.owner, **engine.job_stop(run, _JOB_STOPPED)))
                stopping_owners.add(run.run_id)
            elif standing == "absent" and run.attempt == 0:
                # The lock check must not yield after reading the job's standing.
                if not (lock := admission(str(run.job_id))).locked():
                    async with lock:
                        await offload(
                            "delete_intent",
                            partial(engine.store.delete_intent, run.run_id, run.owner, run.epoch),
                        )
            else:
                settled = await engine.settle(run, replay=True)
                await engine.ensure_run_budget(settled)
                # What was asked about is the owner the run had: a run that another one took since is left to it.
                mine = (
                    settled.state is WorkflowRunState.STARTING
                    and standing in ("ended", "absent")
                    and settled.owner == run.owner
                    and not engine.attended(run.owner)
                )
                may_launch = (reply_owner is None or engine.attended(reply_owner)) and all(
                    owner.state in SERVED_RUN_STATES for owner in owners
                )
                launched = (
                    mine
                    and may_launch
                    and await engine.launch(run.run_id, owner=run.owner, epoch=settled.epoch, recovering=True)
                )
                if launched and launched.attempt > settled.attempt:
                    resumed.append(run.run_id)
        except WorkflowRunNotFoundError:
            continue
        except Exception:
            logger.exception("workflow_run_recovery_failed", run_id=listed.run_id)
    # Waited for last, and kept from a pass that runs out of time: each end goes on to its own deadline.
    await asyncio.shield(asyncio.gather(*ending, return_exceptions=True))
    return resumed
