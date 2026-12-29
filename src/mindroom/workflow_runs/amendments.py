"""Read-only replay at a workflow boundary, followed by a fenced continuation handoff."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Never

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.script_runs.broker import ScriptRuntimeUnavailableError
from mindroom.script_runs.launch_contract import WORKFLOW_INITIAL_CONTINUATION
from mindroom.workflow_runs.models import SERVED_RUN_STATES
from mindroom.workflow_runs.replay import Prefix, split_key
from mindroom.workflow_runs.store import SupersededAttemptError, WorkflowRunStoreError

if TYPE_CHECKING:
    from collections.abc import Callable
    from threading import Event

    from mindroom.workflow_runs.engine import WorkflowEngine
    from mindroom.workflow_runs.models import WorkflowRun

__all__ = [
    "AmendmentControl",
    "Validation",
    "offer_at_cut",
    "reject_candidate",
    "transfer_candidate",
    "verify_continuation",
    "write_fence",
]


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


def _admit_while_open(shutdown: Event, refusal: Callable[[], str | None]) -> str | None:
    detail = refusal()
    _require_open(shutdown)
    return detail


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


def _incompatible() -> str:
    return "This worker SDK cannot validate an amendment."


async def _offer(
    engine: WorkflowEngine,
    run: WorkflowRun,
    cut: str,
    *,
    compatible: bool,
    drain_safe: bool,
    skipped_group: str | None,
) -> None:
    pending = await run_blocking_until_complete(engine.store.pending_amendment, run.run_id)
    if pending is None or engine.shutting_down:
        return
    _require_current(engine, run)
    authorize = engine.live_control_refusal(run) if compatible else _incompatible
    admit = partial(_admit_while_open, engine.shutdown_signal, authorize)
    try:
        decide = partial(engine.store.decide_amendment, run, pending, "validating", admit, skipped_group=skipped_group)
        offer = await run_blocking_until_complete(decide)
    except ScriptRuntimeUnavailableError:
        if not (drain_safe and engine.shutting_down):
            raise
    else:
        if isinstance(offer, tuple):
            source, rows = offer
            engine.validations[run.run_id] = Validation(pending, source, cut, Prefix.load(rows))
    _require_current(engine, run)


def _parked_validation(engine: WorkflowEngine, run: WorkflowRun, *, drain_safe: bool) -> Validation | None:
    if drain_safe and engine.shutting_down:
        return None  # Current progress and reports can drain until actual revocation without offering a cut.
    _require_open(engine.shutdown_signal)
    return engine.validations.get(run.run_id)


def _refuse_parked() -> Never:
    msg = "The original continuation is parked while its amendment is validated."
    raise WorkflowRunStoreError(msg)


def write_fence(engine: WorkflowEngine, run: WorkflowRun, *, drain_safe: bool = False) -> None:
    """Allow the current continuation to write under the run condition without offering a cut."""
    _require_current(engine, run)
    if _parked_validation(engine, run, drain_safe=drain_safe) is not None:
        _refuse_parked()


async def offer_at_cut(
    engine: WorkflowEngine,
    run: WorkflowRun,
    cut: str,
    *,
    compatible: bool,
    drain_safe: bool = False,
    skipped_group: str | None = None,
) -> None:
    """Fence a root call or report, parking the original if a safe cut is offered."""
    _require_current(engine, run)
    if not engine.shutting_down and run.run_id not in engine.validations:
        await _offer(engine, run, cut, compatible=compatible, drain_safe=drain_safe, skipped_group=skipped_group)
    if skipped_group is not None and engine.shutting_down:
        # Drain failures with nothing to rescue rather than replay calls an unamended restart need not protect.
        drain_safe = await run_blocking_until_complete(engine.store.pending_amendment, run.run_id) is None
    if (active := _parked_validation(engine, run, drain_safe=drain_safe)) is not None:
        if cut == active.cut:
            raise AmendmentControl("offer", revision=active.revision, source=active.source)  # noqa: EM101 - Protocol action, not an error message.
        _refuse_parked()


async def transfer_candidate(
    engine: WorkflowEngine,
    run: WorkflowRun,
    candidate: Validation,
    *,
    key: str | None = None,
) -> Never:
    """Transfer a proved candidate before its first root call, or at its successful return."""
    _require_current(engine, run)
    detail = None
    if key is not None and split_key(key)[0]:
        detail = "Candidate added a call inside an original group."
    elif (missing := candidate.prefix.omitted(require_delivery=True)) is not None:
        detail = f"Candidate did not replay original call {missing.public_id}."
    await _settle(engine, run, candidate, detail)


async def reject_candidate(engine: WorkflowEngine, run: WorkflowRun, candidate: Validation, detail: str) -> Never:
    """Reject the candidate and leave the original continuation in charge."""
    await _settle(engine, run, candidate, detail)


async def _settle(engine: WorkflowEngine, run: WorkflowRun, candidate: Validation, detail: str | None) -> Never:
    """Transfer authority or restore the original's protections, retaining any refusal across retries."""
    _require_open(engine.shutdown_signal)
    prefix = candidate.prefix
    prefix.failure = prefix.failure or detail
    refusal = engine.live_control_refusal(run) if prefix.failure is None else lambda: prefix.failure
    admit = partial(_admit_while_open, engine.shutdown_signal, refusal)
    commit = partial(engine.store.decide_amendment, offered=[entry.node for entry in prefix.entries.values()])
    decision = await run_blocking_until_complete(commit, run, candidate.revision, "applied", admit)
    assert isinstance(decision, str)
    engine.validations.pop(run.run_id, None)
    raise AmendmentControl(decision)
