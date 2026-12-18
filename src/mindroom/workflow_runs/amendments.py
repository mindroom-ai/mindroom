"""Read-only replay at a workflow boundary, followed by a fenced continuation handoff."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Never

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.script_runs.broker import ScriptRuntimeUnavailableError
from mindroom.script_runs.launch_contract import WORKFLOW_INITIAL_CONTINUATION
from mindroom.workflow_runs.models import LIVE_NODE_STATES, SERVED_RUN_STATES, WorkflowNodeState
from mindroom.workflow_runs.replay import Prefix, has_amendment_proof, sdk_transcript
from mindroom.workflow_runs.store import SupersededAttemptError, WorkflowRunStoreError

if TYPE_CHECKING:
    from mindroom.workflow_runs.engine import WorkflowEngine
    from mindroom.workflow_runs.models import WorkflowRun

__all__ = [
    "AmendmentControl",
    "Validation",
    "boundary",
    "complete",
    "reject",
    "require_running",
    "verify_continuation",
]


_OWNER_UNAVAILABLE = "The workflow owner's access is unavailable."


class AmendmentControl(Exception):  # noqa: N818 - A normal gateway control response.
    """Park, resume, or retire a continuation at the gateway boundary."""

    def __init__(self, action: str, **offer: str) -> None:
        super().__init__(action)
        self.detail = {"amendment": action, **offer}


@dataclass(slots=True)
class Validation:
    """The offered cut and the node IDs confirmed by this candidate, guarded by the run condition."""

    revision: str
    source: str
    cut: str
    prefix: Prefix


def require_running(engine: WorkflowEngine, run: WorkflowRun, *, reporting: bool = False) -> None:
    """Fence new work but let an unstopped continuation report during the gateway drain."""
    if engine.closed or (engine.shutting_down and not reporting):
        msg = "The workflow gateway is shutting down."
        raise ScriptRuntimeUnavailableError(msg)
    if (
        run.state not in SERVED_RUN_STATES
        or run.finished_at is not None
        or engine.is_stopping(run.run_id, epoch=run.epoch)
    ):
        raise SupersededAttemptError(run.run_id)


def verify_continuation(
    engine: WorkflowEngine,
    run: WorkflowRun,
    token: str | None,
    write: str | None,
) -> Validation | None:
    """Only the live revision or its outstanding candidate may make SDK requests."""
    if token is not None and token.startswith("v:"):
        require_running(engine, run)
        revision = token[2:]
        if revision == run.revision:
            # Also the answer to a request whose acknowledgement was lost after commit.
            raise AmendmentControl("applied")  # noqa: EM101 - Protocol action, not an error message.
        current = engine.validations.get(run.run_id)
        if current is not None and current.revision == revision:
            return current
        raise AmendmentControl("rejected")  # noqa: EM101 - Protocol action, not an error message.
    if (None if token == WORKFLOW_INITIAL_CONTINUATION else token) != run.revision:
        raise SupersededAttemptError(run.run_id)
    if write is not None and not engine.shutting_down and (active := engine.validations.get(run.run_id)) is not None:
        require_running(engine, run)
        if active.cut == write:
            raise AmendmentControl("offer", revision=active.revision, source=active.source)  # noqa: EM101 - Protocol action, not an error message.
        msg = "The original continuation is parked while its amendment is validated."
        raise WorkflowRunStoreError(msg)
    return None


async def boundary(
    engine: WorkflowEngine,
    run: WorkflowRun,
    cut: str,
    *,
    compatible: bool,
) -> None:
    """Offer one queued proposal at a quiescent root cut of an unparked continuation."""
    pending = await run_blocking_until_complete(engine.store.pending_amendment, run.run_id)
    if pending is None or engine.shutting_down:
        return
    proposal, source = pending
    decide = partial(engine.store.decide_amendment, run, proposal.id)
    if not compatible:
        await run_blocking_until_complete(decide, "rejected", "This worker SDK cannot validate an amendment.")
        return
    if proposal.status == "validating":
        await run_blocking_until_complete(decide, "rejected", "Validation was interrupted; resubmit the amendment.")
        return
    if not engine.has_live_control_access(run):
        await run_blocking_until_complete(decide, "rejected", _OWNER_UNAVAILABLE)
        return
    rows = await run_blocking_until_complete(partial(engine.store.nodes, run.run_id, include_stale=True, light=True))
    if engine.shutting_down or any(
        row.state in LIVE_NODE_STATES
        and not (row.attempt != run.attempt and row.kind == "ask" and row.state is WorkflowNodeState.WAITING)
        for row in rows
    ):
        # Orphan question cards have no effect in flight; live child work is still fenced by its parent call.
        return
    prefix = list(sdk_transcript(rows, run.attempt))
    if (missing := next((row for row in prefix if not has_amendment_proof(row)), None)) is not None:
        await run_blocking_until_complete(decide, "rejected", f"Cannot verify the original request of n{missing.seq}.")
        return
    # Publish the offer on the shielded admission task, so a disconnected HTTP request cannot lose the cut.
    await run_blocking_until_complete(decide, "validating")
    if not engine.shutting_down:
        engine.validations[run.run_id] = Validation(proposal.id, source, cut, Prefix.load(prefix))
        raise AmendmentControl("offer", revision=proposal.id, source=source)  # noqa: EM101 - Protocol action, not an error message.


async def reject(engine: WorkflowEngine, run: WorkflowRun, candidate: Validation, detail: str) -> Never:
    """Make a mismatch sticky even if candidate code catches the gateway refusal."""
    try:
        await run_blocking_until_complete(engine.store.decide_amendment, run, candidate.revision, "rejected", detail)
    finally:
        engine.validations.pop(run.run_id, None)
    raise AmendmentControl("rejected")  # noqa: EM101 - Protocol action, not an error message.


async def complete(engine: WorkflowEngine, run: WorkflowRun, candidate: Validation) -> Never:
    """Commit the revision before its first new operation, never as a second invocation."""
    require_running(engine, run)
    if (missing := candidate.prefix.omitted()) is not None:
        await reject(engine, run, candidate, f"Candidate omitted original call n{missing.seq}.")
    if not engine.has_live_control_access(run):
        await reject(engine, run, candidate, _OWNER_UNAVAILABLE)
    await run_blocking_until_complete(engine.store.decide_amendment, run, candidate.revision, "applied")
    engine.validations.pop(run.run_id, None)
    raise AmendmentControl("applied")  # noqa: EM101 - Protocol action, not an error message.
