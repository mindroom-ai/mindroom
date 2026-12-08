"""What happens to workflow runs after their attempts ended without them: a restart, a reload, a lost worker."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from mindroom.logging_config import get_logger
from mindroom.script_runs.reasons import (
    AGENT_ISOLATION_CHANGED,
    MAX_RUNTIME_EXCEEDED,
    PLUGIN_TOOLS_CHANGED,
    RUNTIME_RESTARTED,
    RUNTIME_SHUTDOWN,
    SUPERVISOR_UNAVAILABLE,
    WORKER_CONFIGURATION_CHANGED,
)
from mindroom.workflow_runs.models import LIVE_RUN_STATES, WorkflowRunState, nested_owner_parent
from mindroom.workflow_runs.store import WorkflowRunNotFoundError

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mindroom.workflow_runs.engine import WorkflowEngine
    from mindroom.workflow_runs.models import WorkflowRun

__all__ = ["AUTO_RESUME_REASONS", "NO_ACCESS", "recover_runs"]

logger = get_logger(__name__)

# The reasons an attempt ends for that say nothing about its run: the run gets its next attempt on its own.
AUTO_RESUME_REASONS = frozenset(
    {
        RUNTIME_RESTARTED,
        RUNTIME_SHUTDOWN,
        PLUGIN_TOOLS_CHANGED,
        WORKER_CONFIGURATION_CHANGED,
        AGENT_ISOLATION_CHANGED,
        SUPERVISOR_UNAVAILABLE,
        MAX_RUNTIME_EXCEEDED,
    },
)


NO_ACCESS = "The requester no longer has access."
_JOB_STOPPED = "The run's job was stopped before its next attempt started."


async def _owning_run(engine: WorkflowEngine, run: WorkflowRun) -> WorkflowRun | None:
    """Follow nested ownership, not ancestry left by a run resumed as its own job."""
    seen = {run.run_id}
    while run.owner and (parent := nested_owner_parent(run.owner, getattr(run, "parent_run_id", None))) is not None:
        if parent in seen:
            return None
        seen.add(parent)
        run = await asyncio.to_thread(engine.store.get_run, parent)
    if engine.store.is_postgres and (run.owner or "").startswith("inline:") and run.room_id.startswith("headless:"):
        # Only the headless supervisor with a local owner lock can reclaim detached work.
        return None
    return run


async def recover_runs(  # noqa: C901
    engine: WorkflowEngine,
    job_standing: Callable[[str], str],
    admission: Callable[[str], asyncio.Lock],
    *,
    reply_open: Callable[[str, str, str], Awaitable[bool]] | None = None,
) -> list[str]:
    """Settle ended attempts; return the runs this pass launched under their saved owner.

    An unfinished job or open reply owns its next attempt. Delete an unadmitted job's intent
    under its admission lock, and fence cancellations and launches by the judged owner and epoch.
    """
    resumed, ending = [], []
    for listed in await asyncio.to_thread(engine.store.list_runs, include_finished=False):
        try:
            run = await asyncio.to_thread(engine.store.get_run, listed.run_id)
            if (owner_run := await _owning_run(engine, run)) is None:
                continue
            reply_owner = owner_run.owner if (owner_run.owner or "").startswith("turn:") else None
            if reply_owner is not None and not engine.attended(reply_owner):
                reply_id, _, delivery_id = reply_owner.removeprefix("turn:").partition(":")
                args = owner_run.agent_name, reply_id, delivery_id
                reclaimable = await reply_open(*args) if reply_open and reply_id and delivery_id else False
                in_tree = run.parent_run_id is not None and (run.owner or "").startswith("nested:")
                if not reclaimable and in_tree and owner_run.state in LIVE_RUN_STATES:
                    # The root stops its descendants, but not unrelated runs its script resumed.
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
                continue
            standing = "ended" if run.job_id is None else job_standing(run.job_id)
            if standing == "stopped":
                # End in an engine task so waiting for its agents holds up no other run.
                ending.append(engine.cancel_as_task(run.run_id, owner=run.owner, **engine.job_stop(run, _JOB_STOPPED)))
            elif standing == "absent" and run.attempt == 0:
                # The lock check must not yield after reading the job's standing.
                if not (lock := admission(str(run.job_id))).locked():
                    async with lock:
                        await asyncio.to_thread(engine.store.delete_intent, run.run_id, run.owner, run.epoch)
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
                may_launch = reply_owner is None or engine.attended(reply_owner)
                launched = mine and may_launch and await engine.launch(run.run_id, owner=run.owner, epoch=settled.epoch)
                if launched and launched.attempt > settled.attempt:
                    resumed.append(run.run_id)
        except WorkflowRunNotFoundError:
            continue
        except Exception:
            logger.exception("workflow_run_recovery_failed", run_id=listed.run_id)
    # Waited for last, and kept from a pass that runs out of time: each end goes on to its own deadline.
    await asyncio.shield(asyncio.gather(*ending, return_exceptions=True))
    return resumed
