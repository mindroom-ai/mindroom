"""Read-only replay at a workflow boundary, followed by a fenced continuation handoff."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Never

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.script_runs.broker import ScriptRuntimeUnavailableError
from mindroom.script_runs.launch_contract import WORKFLOW_INITIAL_CONTINUATION
from mindroom.workflow_runs.models import SERVED_RUN_STATES
from mindroom.workflow_runs.replay import Prefix
from mindroom.workflow_runs.store import SupersededAttemptError, WorkflowRunStoreError

if TYPE_CHECKING:
    from threading import Event

    from mindroom.workflow_runs.engine import WorkflowEngine
    from mindroom.workflow_runs.models import WorkflowRun

__all__ = ["AmendmentControl", "Validation", "cross", "reject", "verify_continuation"]

_OWNER_UNAVAILABLE = "The workflow owner's access is unavailable."


class AmendmentControl(Exception):  # noqa: N818 - A normal gateway control response.
    """Park, resume, or retire a continuation at the gateway boundary."""

    def __init__(self, action: str, **offer: str) -> None:
        super().__init__(action)
        self.detail = {"amendment": action, **offer}


@dataclass(slots=True)
class Validation:
    """The offered cut and the candidate's proof, guarded by the run condition."""

    revision: str
    source: str
    cut: str
    prefix: Prefix


def _require_current(engine: WorkflowEngine, run: WorkflowRun) -> None:
    if (
        run.state not in SERVED_RUN_STATES
        or run.finished_at is not None
        or engine.is_stopping(run.run_id, epoch=run.epoch)
    ):
        raise SupersededAttemptError(run.run_id)


def _require_open(shutdown: Event) -> None:
    if shutdown.is_set():
        msg = "The workflow gateway is shutting down."
        raise ScriptRuntimeUnavailableError(msg)


def verify_continuation(engine: WorkflowEngine, run: WorkflowRun, token: str | None) -> Validation | None:
    """Route the current revision or its candidate, including a lost transfer acknowledgement."""
    current = engine.validations.get(run.run_id)
    if current is not None and current.revision == run.revision:
        # The commit won, even if its caller never saw the return from the store.
        engine.validations.pop(run.run_id)
        current = None
    if token is not None and token.startswith("v:"):
        if token[2:] == run.revision:
            raise AmendmentControl("applied")  # noqa: EM101 - Protocol action, not an error message.
        _require_current(engine, run)
        if current is not None and token[2:] == current.revision:
            return current
        raise AmendmentControl("rejected")  # noqa: EM101 - Protocol action, not an error message.
    if (None if token == WORKFLOW_INITIAL_CONTINUATION else token) != run.revision:
        raise SupersededAttemptError(run.run_id)
    return None


async def cross(  # noqa: C901 - One ordering point for work, reports, parking and transfer.
    engine: WorkflowEngine,
    run: WorkflowRun,
    candidate: Validation | None = None,
    *,
    cut: str | None = None,
    report: bool = False,
    compatible: bool = True,
) -> None:
    """Admit a write under the run condition, offering only at a new root call or successful return."""
    _require_current(engine, run)
    run_id = run.run_id
    if candidate is None and cut is not None and not engine.shutting_down and run_id not in engine.validations:
        pending = await run_blocking_until_complete(engine.store.pending_amendment, run_id)
        if pending is not None and not engine.shutting_down:
            _require_current(engine, run)
            detail = None if engine.has_live_control_access(run) else _OWNER_UNAVAILABLE
            if not compatible:
                detail = "This worker SDK cannot validate an amendment."
            offer = await run_blocking_until_complete(engine.store.decide_amendment, run, pending, "validating", detail)
            if offer is not None:
                source, rows = offer
                engine.validations[run_id] = Validation(pending, source, cut, Prefix.load(rows))
            _require_current(engine, run)
    if report and candidate is None and engine.shutting_down:
        return  # The current report can overtake queued or validating work until actual revocation.
    _require_open(engine.shutdown_signal)
    if candidate is not None:
        if cut is None:
            await reject(engine, run, candidate, "Candidate added a call inside an original group.")
        if (missing := candidate.prefix.omitted(require_delivery=True)) is not None:
            await reject(engine, run, candidate, f"Candidate did not replay original call n{missing.seq}.")
        if not engine.has_live_control_access(run):
            await reject(engine, run, candidate, _OWNER_UNAVAILABLE)
        await _settle(engine, run, candidate, None)
    if (active := engine.validations.get(run.run_id)) is not None:
        if cut == active.cut:
            raise AmendmentControl("offer", revision=active.revision, source=active.source)  # noqa: EM101 - Protocol action, not an error message.
        msg = "The original continuation is parked while its amendment is validated."
        raise WorkflowRunStoreError(msg)


async def reject(engine: WorkflowEngine, run: WorkflowRun, candidate: Validation, detail: str) -> Never:
    """Restore the original's protections, retaining a refusal even when its write needs retrying."""
    await _settle(engine, run, candidate, detail)


async def _settle(engine: WorkflowEngine, run: WorkflowRun, candidate: Validation, detail: str | None) -> Never:
    _require_open(engine.shutdown_signal)
    prefix = candidate.prefix
    prefix.failure = prefix.failure or detail
    status = "rejected" if prefix.failure is not None else "applied"
    settle = partial(
        engine.store.decide_amendment,
        run,
        candidate.revision,
        status,
        prefix.failure,
        offered=[entry.node for entry in prefix.entries.values()] if prefix.failure is not None else (),
        admit_transfer=partial(_require_open, engine.shutdown_signal),
    )
    await run_blocking_until_complete(settle)
    engine.validations.pop(run.run_id, None)
    raise AmendmentControl(status)
