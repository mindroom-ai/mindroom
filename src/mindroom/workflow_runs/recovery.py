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
from mindroom.workflow_runs.models import LIVE_RUN_STATES, WorkflowRunState
from mindroom.workflow_runs.store import WorkflowRunNotFoundError

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mindroom.workflow_runs.engine import WorkflowEngine
    from mindroom.workflow_runs.models import WorkflowRun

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


def _owning_run(engine: WorkflowEngine, run: WorkflowRun) -> WorkflowRun | None:
    """Follow nested ownership, not ancestry left by a run resumed as its own job."""
    seen = {run.run_id}
    while (run.owner or "").startswith("nested:") and (parent := run.parent_run_id) is not None:
        if parent in seen:
            return None
        seen.add(parent)
        run = engine.store.get_run(parent)
    return run


def _reply_owner_parts(owner: str) -> tuple[str, str] | None:
    prefix, _, ids = owner.partition(":")
    reply_id, _, delivery_id = ids.partition(":")
    return (reply_id, delivery_id) if prefix == "turn" and reply_id and delivery_id else None


async def recover_runs(  # noqa: C901
    engine: WorkflowEngine,
    job_standing: Callable[[str], str],
    admission: Callable[[str], asyncio.Lock],
    *,
    reply_open: Callable[[str, str, str], Awaitable[bool]] | None = None,
) -> list[str]:
    """Settle the runs whose attempts ended and return the runs that got their next attempt here.

    Called after the script runtime recorded which attempts ended. An ended attempt is settled whatever else holds:
    its run ends as the attempt left it, or waits for its next attempt when an interruption stopped it. Who starts
    that attempt follows from the run's owner: what the job runtime knows of its job at this moment
    (`workflow_job_standing`), or whether the call that waits for a run with no job is still here.

    - While the job is unfinished, only its operation does (`engine.wait`), which a Stop of the job cancels. The
      same holds while the job runtime cannot be asked, and for a call of this primary that waits for its run.
    - A job that was stopped ends its run. A reservation whose job the runtime does not hold was never admitted and
      is deleted, as that owner's and under the lock *admission* gives for the job. A delivery of the job's call
      holds that lock while the job is admitted, and then the reservation stays.
    - Any other run gets it here, under its saved owner as `engine.admit` allows, and only while it is still the
      owner's at the epoch this pass judged.

    One run's error stops no other.
    """
    resumed, ending = [], []
    for listed in await asyncio.to_thread(engine.store.list_runs, include_finished=False):
        try:
            run = engine.store.get_run(listed.run_id)
            if (owner_run := _owning_run(engine, run)) is None:
                continue
            reply_owner = owner_run.owner if (owner_run.owner or "").startswith("turn:") else None
            nested = owner_run.run_id != run.run_id
            if reply_owner is not None and not engine.attended(reply_owner):
                reclaimable = (
                    reply_open is not None
                    and (parts := _reply_owner_parts(reply_owner)) is not None
                    and await reply_open(owner_run.agent_name, *parts)
                )
                if not reclaimable and nested and owner_run.state in LIVE_RUN_STATES:
                    # Ending the root stops its nested runs too. Do not start any while waiting for its turn in this pass.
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
                # Only while the run is still that job's: a resume may have given it to another one. The end waits
                # for the run's agents, so it is the engine's own task and holds up no other run of this pass.
                ending.append(engine.cancel_as_task(run.run_id, owner=run.owner, **engine.job_stop(run, _JOB_STOPPED)))
            elif standing == "absent" and run.attempt == 0:
                # Taken with no wait since the job was asked about, so no delivery of its call is in between.
                if not (lock := admission(str(run.job_id))).locked():
                    async with lock:
                        await asyncio.to_thread(engine.store.delete_intent, run.run_id, run.owner, run.epoch)
            elif (settled := await engine.settle(run, replay=True)).state is WorkflowRunState.STARTING:
                # What was asked about is the owner the run had: a run that another one took since is left to it.
                mine = standing in ("ended", "absent") and settled.owner == run.owner and not engine.attended(run.owner)
                may_launch = reply_owner is None or (nested and engine.attended(reply_owner))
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
