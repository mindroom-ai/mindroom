"""Read-only replay at a workflow boundary, followed by a fenced continuation handoff."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Never

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.script_runs.broker import ScriptRuntimeUnavailableError
from mindroom.script_runs.launch_contract import WORKFLOW_INITIAL_CONTINUATION
from mindroom.workflow_runs.models import LIVE_NODE_STATES, SERVED_RUN_STATES, NodeProtection, WorkflowNodeState
from mindroom.workflow_runs.replay import INTERRUPTED, is_sdk_submission, node_digest, parent_group, receipt, split_key
from mindroom.workflow_runs.store import SupersededAttemptError, WorkflowRunStoreError

if TYPE_CHECKING:
    from mindroom.workflow_runs.engine import WorkflowEngine
    from mindroom.workflow_runs.models import NodeReceipt, NodeRequest, WorkflowNode, WorkflowRun

__all__ = [
    "AmendmentApplied",
    "AmendmentOffer",
    "AmendmentRejected",
    "Validation",
    "boundary",
    "complete",
    "fail_recovery",
    "recover_call",
    "reject",
    "replay",
    "require_new_call",
    "require_recovered",
    "require_running",
    "require_unparked",
    "verify_continuation",
    "wire_digest",
]


class AmendmentOffer(Exception):  # noqa: N818 - A normal gateway control response.
    """Ask the worker to park the continuation at this boundary and run the candidate."""

    def __init__(self, revision: str, source: str) -> None:
        super().__init__("Validate workflow amendment.")
        self.revision, self.source = revision, source


class AmendmentApplied(Exception):  # noqa: N818 - A normal gateway control response.
    """The candidate now owns the run and may retry its boundary as the live continuation."""


class AmendmentRejected(Exception):  # noqa: N818 - A normal gateway control response.
    """The candidate must unwind without touching the parked continuation."""


@dataclass(slots=True)
class Validation:
    """The offered cut and the keys confirmed by this candidate, guarded by the run condition."""

    revision: str
    source: str
    boundary: tuple[str, str | None]
    prefix: dict[str, WorkflowNode]
    seen: set[str] = field(default_factory=set)
    next_index: dict[str, int] = field(default_factory=dict)
    results: set[str] = field(default_factory=set)


def wire_digest(request: NodeRequest) -> str | None:
    """Record the request *before* normalization, independent of the ordinary resume digest."""
    if request.meta.get("opaque_inputs") is True:
        return None
    identity = {
        key: request.meta[key]
        for key in ("timeout", "members", "name", "inputs", "max_concurrent")
        if key in request.meta
    }
    identity["cached"] = request.meta.get("cached") is not False
    return node_digest(request.kind, {"args": request.args, "meta": identity})


def require_running(engine: WorkflowEngine, run: WorkflowRun) -> None:
    """Fence new wire writes after report, stop, shutdown or epoch loss."""
    if engine.shutting_down:
        msg = "The workflow gateway is shutting down."
        raise ScriptRuntimeUnavailableError(msg)
    if run.state not in SERVED_RUN_STATES or run.finished_at is not None or engine.is_stopping(run.run_id):
        raise SupersededAttemptError(run.run_id)


def verify_continuation(
    engine: WorkflowEngine,
    run: WorkflowRun,
    token: str | None,
) -> Validation | None:
    """Only the live revision or its outstanding candidate may make SDK requests."""
    if token is not None and token.startswith("v:"):
        require_running(engine, run)
        revision = token[2:]
        if revision == run.revision:
            # Also the answer to a request whose acknowledgement was lost after commit.
            raise AmendmentApplied
        current = engine.validations.get(run.run_id)
        if current is not None and current.revision == revision:
            return current
        raise AmendmentRejected
    if (None if token == WORKFLOW_INITIAL_CONTINUATION else token) != run.revision:
        raise SupersededAttemptError(run.run_id)
    return None


def require_unparked(engine: WorkflowEngine, run: WorkflowRun, kind: str, key: str | None = None) -> None:
    """Re-offer the parked cut on retry and refuse other original writes during validation."""
    if (active := engine.validations.get(run.run_id)) is not None:
        if active.boundary == (kind, key):
            raise AmendmentOffer(active.revision, active.source)
        msg = "The original continuation is parked while its amendment is validated."
        raise WorkflowRunStoreError(msg)


async def boundary(
    engine: WorkflowEngine,
    run: WorkflowRun,
    kind: str,
    key: str | None = None,
    *,
    compatible: bool,
) -> None:
    """Offer one queued proposal at a quiescent root cut of an unparked continuation."""
    pending = await run_blocking_until_complete(engine.store.pending_amendment, run.run_id)
    if pending is None:
        return
    proposal, source = pending
    decide = partial(engine.store.decide_amendment, run, proposal.id)
    if not compatible:
        await run_blocking_until_complete(decide, "rejected", "This worker SDK cannot validate an amendment.")
        return
    if proposal.status == "validating":
        await run_blocking_until_complete(decide, "rejected", "Validation was interrupted; resubmit the amendment.")
        return
    access = engine.authorize(run)
    if access is None or isinstance(access, str) or access.turn_restrictions.no_tools:
        await run_blocking_until_complete(decide, "rejected", "The workflow owner's access is unavailable.")
        return
    rows = await run_blocking_until_complete(partial(engine.store.nodes, run.run_id, include_stale=True, light=True))
    if any(
        row.state in LIVE_NODE_STATES
        and not (row.attempt != run.attempt and row.kind == "ask" and row.state is WorkflowNodeState.WAITING)
        for row in rows
    ):
        # Orphan question cards have no effect in flight; live child work is still fenced by its parent call.
        return
    prefix = {row.key: row for row in rows if row.attempt == run.attempt and not row.stale and is_sdk_submission(row)}
    if (missing := next((row for row in prefix.values() if row.wire_digest is None), None)) is not None:
        await run_blocking_until_complete(decide, "rejected", f"Cannot verify the original request of n{missing.seq}.")
        return
    # Publish the offer on the shielded admission task, so a disconnected HTTP request cannot lose the cut.
    await run_blocking_until_complete(decide, "validating")
    engine.validations[run.run_id] = Validation(proposal.id, source, (kind, key), prefix)
    raise AmendmentOffer(proposal.id, source)


async def reject(engine: WorkflowEngine, run: WorkflowRun, candidate: Validation, detail: str) -> Never:
    """Make a mismatch sticky even if candidate code catches the gateway refusal."""
    try:
        await run_blocking_until_complete(engine.store.decide_amendment, run, candidate.revision, "rejected", detail)
    finally:
        engine.validations.pop(run.run_id, None)
    raise AmendmentRejected


async def complete(engine: WorkflowEngine, run: WorkflowRun, candidate: Validation) -> Never:
    """Commit the revision before its first new operation, never as a second invocation."""
    if remaining := candidate.prefix.keys() - candidate.seen:
        first = min(candidate.prefix[key].seq for key in remaining)
        await reject(engine, run, candidate, f"Candidate omitted original call n{first}.")
    access = engine.authorize(run)
    if access is None or isinstance(access, str) or access.turn_restrictions.no_tools:
        await reject(engine, run, candidate, "The workflow owner's access is unavailable.")
    await run_blocking_until_complete(engine.store.decide_amendment, run, candidate.revision, "applied")
    engine.validations.pop(run.run_id, None)
    raise AmendmentApplied


async def replay(
    engine: WorkflowEngine,
    run: WorkflowRun,
    candidate: Validation,
    request: NodeRequest,
) -> NodeReceipt:
    """Return the exact saved outcome or refuse; an extra descendant never counts as a new root cut."""
    lane, index = split_key(request.key)
    row = candidate.prefix.get(request.key)
    if row is None:
        if lane:
            await reject(engine, run, candidate, "Candidate added a call inside an original group.")
        await complete(engine, run, candidate)
    if row.wire_digest != wire_digest(request) or (
        request.key not in candidate.seen and index != candidate.next_index.get(lane, 0)
    ):
        await reject(engine, run, candidate, f"Candidate changed original call n{row.seq}.")
    original = await run_blocking_until_complete(engine.store.get_node, run.run_id, row.key)
    if original is None or original.state in LIVE_NODE_STATES:
        await reject(engine, run, candidate, f"Original outcome of n{row.seq} is unavailable.")
    if original.result_file is not None:
        try:
            await run_blocking_until_complete(engine.store.result_size, original)
        except FileNotFoundError:
            await reject(engine, run, candidate, f"Original result of n{row.seq} is unavailable.")
    if request.key not in candidate.seen:
        candidate.seen.add(request.key)
        candidate.next_index[lane] = index + 1
        candidate.results.add(f"n{row.seq}")
    return receipt(original)


async def recover_call(
    engine: WorkflowEngine,
    run: WorkflowRun,
    saved: WorkflowNode,
    request: NodeRequest,
) -> NodeReceipt | None:
    """Replay settled work even if uncached or failed, leaving unfinished work to ordinary reconciliation."""
    live = saved.state in LIVE_NODE_STATES
    if (
        saved.wire_digest is None
        or saved.wire_digest != wire_digest(request)
        or (live and saved.protected is NodeProtection.SEALED)
    ):
        fail_recovery(engine, run, f"Cannot verify recovered call n{saved.seq}.")
    if saved.protected is NodeProtection.RECOVERING and saved.error == INTERRUPTED:
        # There is nothing to preserve at this key; a queued amendment may replace it before it starts.
        await engine.stamp(saved, run.epoch, protected=NodeProtection.NONE)
        return None
    if live:
        return None
    if saved.attempt != run.attempt:
        await run_blocking_until_complete(engine.store.reuse_protected, run, saved)
    return replace(receipt(saved), cached=True)


async def require_new_call(engine: WorkflowEngine, run: WorkflowRun, key: str | None) -> None:
    """Keep sealed groups closed; interrupted groups can still reach unstarted calls in their lanes."""
    if run.attempt == 1 and run.revision is None:
        return
    if key is not None and (parent := parent_group(split_key(key)[0])) is not None:
        group = await run_blocking_until_complete(engine.store.get_node, run.run_id, parent)
        if group is not None and group.protected is NodeProtection.SEALED:
            fail_recovery(engine, run, f"Recovered script added work to protected group n{group.seq}.")
    else:
        await require_recovered(engine, run, except_key=key or "")


async def require_recovered(engine: WorkflowEngine, run: WorkflowRun, *, except_key: str = "") -> None:
    """Require the protected prefix before crossing a root boundary or reporting success."""
    if run.attempt > 1 and (
        missing := await run_blocking_until_complete(partial(engine.store.next_protected, run, except_key=except_key))
    ):
        fail_recovery(engine, run, f"Recovered script omitted protected call n{missing}.")


def fail_recovery(engine: WorkflowEngine, run: WorkflowRun, detail: str) -> Never:
    """Refuse subsequent effects even when script code catches this mismatch."""
    engine.failed_replays[run.run_id] = detail
    raise WorkflowRunStoreError(detail)
