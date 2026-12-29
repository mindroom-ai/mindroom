"""Script gateway calls, replay resolution, broker tool dispatch, delegated gates, and node reconciliation."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import secrets
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import TYPE_CHECKING, Any, Never, cast
from uuid import NAMESPACE_OID, uuid5

from mindroom.approval.placement import approval_arguments
from mindroom.background_tasks import run_blocking_until_complete, wait_for_future_until_complete
from mindroom.config.worker_backend import auxiliary_scratch_selected
from mindroom.delegation.fork_policy import SessionForkError
from mindroom.delegation.state import RUN_SUBAGENT, SubagentPersona
from mindroom.delegation.workers import local_sandbox_request, parse_delegation_sandbox
from mindroom.script_runs.broker import ScriptRuntimeUnavailableError
from mindroom.script_runs.faults import hold
from mindroom.script_runs.models import TERMINAL_SCRIPT_RUN_STATES, ScriptToolGrant, utc_timestamp
from mindroom.script_runs.policy import resolve_workflow_function_key
from mindroom.script_runs.store import (
    ScriptCallNotFoundError,
    ScriptCallRateLimitError,
    ScriptRunNotFoundError,
    ScriptRunStoreError,
)
from mindroom.tool_jobs.resources import ExecutionResources, bind_execution_resources, execution_resources
from mindroom.tool_system.tool_function import read_shell_service
from mindroom.tool_system.worker_routing import shared_storage_root, visible_workspace_roots
from mindroom.workers.backend_kinds import project_scratch_sandbox, requests_dedicated_worker
from mindroom.workers.models import SCRIPT_RESOURCE_PROFILE_NAMES
from mindroom.workers.named import (
    LockedWorkerSpec,
    NamedWorkerError,
    deserialize_sandbox_config,
    named_worker_owner,
    parse_named_worker_sandbox,
    resolve_locked_worker_options,
    resolve_named_worker_scope,
    serialize_sandbox_config,
    validate_effective_sandbox,
    validate_named_worker_options,
)
from mindroom.workflow_runs import amendments
from mindroom.workflow_runs.agent_nodes import (
    AgentNodeError,
    delegated_request,
    dispatch_agent,
    load_follow_up_child,
    node_waits,
    register_fork,
    schema_failure,
    settle_agent,
    unreadable_turn_usage,
    wait_for_agent,
    works,
    write_turn_usage,
)
from mindroom.workflow_runs.graph import FAN_OUT_OPS, is_shell_command, node_label
from mindroom.workflow_runs.interactions import asked, close_card, validate_question_options, wait_inbox
from mindroom.workflow_runs.limits import fits_ceiling
from mindroom.workflow_runs.models import (
    ATTEMPT_DURABLE_WAITS,
    LIVE_NODE_STATES,
    RECHECK_SECONDS,
    SERVED_RUN_STATES,
    DispatchHandle,
    NodeReceipt,
    WorkflowNode,
    WorkflowNodeState,
    WorkflowRun,
    WorkflowRunState,
)
from mindroom.workflow_runs.peers import finish_inbox, prepare_script_peer, session_turn_message, valid_wait_seconds
from mindroom.workflow_runs.replay import (
    CALLING_NODE,
    INTERRUPTED,
    NO_AGENTS,
    OWNER_NOT_READY,
    RUN_ENDED,
    Action,
    Outcome,
    Prefix,
    call_outcome,
    changed,
    decide,
    indeterminate,
    is_direct_agent,
    is_dirty_digest,
    mandatory_history,
    nested_key,
    node_digest,
    ordinary_digest,
    receipt,
    result_digest,
    saved_workflow,
    split_key,
    unless_proven,
    wire_digest,
)
from mindroom.workflow_runs.saved import WORKFLOWS_DIR, validate_workflow_name
from mindroom.workflow_runs.session_forks import fork_cut, fork_seed
from mindroom.workflow_runs.store import (
    SupersededAttemptError,
    WorkflowRunNotFoundError,
    WorkflowRunStoreError,
    WorkflowRunWorker,
    is_sandboxed_workflow_request,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Mapping

    from mindroom.delegation.state import DelegationChild
    from mindroom.script_runs.models import ScriptCallRecord, ScriptRunRecord
    from mindroom.tool_system.runtime_context import ToolExecutionContext
    from mindroom.workers.models import ScriptResourceProfileName, WorkerSandboxConfig
    from mindroom.workflow_runs.agent_nodes import AgentRuntime
    from mindroom.workflow_runs.engine import WorkflowEngine
    from mindroom.workflow_runs.models import NodeRequest
    from mindroom.workflow_runs.store import WorkflowRunStore

__all__ = [
    "SavedSourceMissingError",
    "finish",
    "invalid_request",
    "node_receipt",
    "node_record",
    "reconcile",
    "resolve_source",
    "result_delivery",
    "run_info",
    "saved_source",
    "settle_from_handle",
    "sleep_remaining",
    "start_gated",
    "submit_node",
    "write_progress",
]

_CHANGED_WITHOUT_EDIT = (
    "Call n{seq} changed between attempts without a script edit. It probably contains the time or a random value; "
    "use now() or random() from mindroom.workflow."
)
_NO_SESSIONS = (
    "A workflow script cannot call delegate.{function} yet. "
    'Start a fresh agent with agent() or tool("delegate", "run_subagent", ...).'
)
_SESSION_BUSY = "Session '{name}' is already in a turn. Wait for it or spawn another agent."
_STOPPING = "The agent this call replaces is stopping. Try again in a moment."
_NOT_CONTINUED_YET = "The agent of this call has not been continued yet after a restart. Try again in a moment."
_NOT_ANSWERED = "The run ended before the question was answered."
# How long a tool call above its attempt's calls per minute waits before it asks for room again.
_RATE_WAIT_SECONDS = 1.0
# How long after its report a script's exit is looked for, before the script runtime's own pass finds it.
_EXIT_POLL_SECONDS = (0.05, 0.2, 0.5, 1.0, 2.0, 5.0)
_TOOL_UNAVAILABLE = "Tool is unavailable"
_BAD_VALIDATION_REQUEST = "Candidate submitted an invalid workflow request."
_CHANGED_CANDIDATE_CALL = "Candidate changed original call n{seq}."
_DELEGATE_RUN = ScriptToolGrant("delegate", RUN_SUBAGENT)
_SHELL_COMMAND = ScriptToolGrant("shell", "run_shell_command")
_SHELL_WORKER_KEYS = ("worker", "resource_profile", "sandbox", "mount_dir", "mount_read_only")
_UNSUPPORTED_WORKFLOW_SHELL_KEYS = frozenset({"environment", "inputs", "outputs"})


class SavedSourceMissingError(LookupError):
    """An unpinned source lookup missed without admitting the planned call."""


@dataclass(frozen=True, slots=True)
class _ShellExecutionPlan:
    """Resolved worker-routing plan for one workflow shell call."""

    arguments: dict[str, object]
    owner_id: str | None = None
    prelocked: dict[str, LockedWorkerSpec] | None = None
    sandbox: bool = False


@dataclass(frozen=True, slots=True)
class _TurnContext:
    """Resolved session, live sibling turns, earlier turns, last completed turn, and digest for one `turn` call."""

    session: WorkflowNode
    in_attempt: list[WorkflowNode]
    earlier: list[WorkflowNode]
    prev: WorkflowNode | None
    digest: str


@dataclass(frozen=True, slots=True)
class _ForkContext:
    parent: WorkflowNode | str  # A refusal before the parent and cut could be resolved.
    earlier: list[WorkflowNode]
    newer: bool
    digest: str


class _ForkAdmissionError(WorkflowRunStoreError):
    """An expected pre-dispatch fork refusal, not a transient runtime failure."""


async def _lineage_context(
    engine: WorkflowEngine,
    run: WorkflowRun,
    request: NodeRequest,
) -> _TurnContext | _ForkContext | None:
    """Resolve replay identity from server-owned lineage, separately from exact wire evidence."""
    if request.kind == "turn":
        return await run_blocking_until_complete(_turn_context, engine, run, request.key, request.args)
    if request.kind == "session" and "fork" in request.args:
        try:
            return await run_blocking_until_complete(_fork_context, engine, run, request.key, request.args)
        except _ForkAdmissionError as exc:
            return _ForkContext(str(exc), [], False, node_digest(request.kind, request.args))
    return None


def _broker_call_id(node: WorkflowNode) -> str:
    return uuid5(NAMESPACE_OID, f"{node.run_id}:{node.key}:{node.generation}").hex


def _transcript_prefix(earlier: list[tuple[str, str]]) -> str:
    """Prefix the first prompt of a fresh session child with saved earlier exchanges."""
    sections = ["Earlier conversation:", *(f"User: {q}\nAssistant: {a}" for q, a in earlier)]
    return "\n\n".join(sections) + "\n\n"


def _parse_tool_call(kind: str, request: dict[str, object]) -> tuple[ScriptToolGrant | None, dict[str, object]]:
    """Parse tool syntax without resolving its owner in the live catalog."""
    if kind != "tool":
        return None, request
    toolkit, function, arguments = request.get("toolkit", ""), request.get("function"), request.get("arguments")
    if (
        not isinstance(toolkit, str)
        or not isinstance(function, str)
        or (not function and "toolkit" not in request)
        or not isinstance(arguments, dict)
    ):
        msg = "A tool call needs a function and its arguments, with an optional toolkit."
        raise WorkflowRunStoreError(msg)
    return ScriptToolGrant(toolkit, function), arguments


def _request_label(kind: str, args: dict[str, object], label: object) -> str:
    return node_label(kind, args, label or args.get("name"))


def _attempt_label(saved: WorkflowNode, meta: Mapping[str, object]) -> str:
    """Refresh attempt-owned labels even when absent; other calls require a nonblank authored label."""
    label, op = meta.get("label"), saved.request.get("op")
    if (
        saved.kind == "agent"
        or is_shell_command(saved.kind, saved.request)
        or (saved.kind == "group" and isinstance(op, str) and op in FAN_OUT_OPS)
        or (label.strip() if isinstance(label, str) else label)
    ):
        return _request_label(saved.kind, saved.request, label)
    return saved.label


def _timeout(meta: dict[str, object]) -> float | None:
    """Return the seconds of work an agent call gives its turn, which is no part of what the call is."""
    seconds = meta.get("timeout")
    return float(seconds) if isinstance(seconds, (int, float)) and not isinstance(seconds, bool) else None


def _members(request: NodeRequest) -> tuple[str, ...] | None:
    """Read group evidence before replay classification, not just before dispatch."""
    if request.kind != "group":
        return None
    members = request.meta.get("members")
    if not isinstance(members, list) or not all(isinstance(member, str) for member in members):
        msg = "A group call needs the list of its members."
        raise WorkflowRunStoreError(msg)
    return tuple(str(member) for member in members)


def _value(args: dict[str, object]) -> object:
    """Make the value a `now()` or `random()` call of a script gets, once: a resume returns the saved one."""
    if args.get("op") == "now":
        return datetime.now(UTC).isoformat()
    if args.get("op") == "random":
        return secrets.SystemRandom().random()
    msg = f"A value call is now or random, not {args.get('op')!r}."
    raise WorkflowRunStoreError(msg)


def _attempt_run_id(attempt: ScriptRunRecord) -> str:
    if attempt.workflow_run_id is None:
        msg = f"{attempt.run_id} is not a workflow attempt."
        raise LookupError(msg)
    return attempt.workflow_run_id


async def _served_run(engine: WorkflowEngine, attempt: ScriptRunRecord, run_id: str) -> WorkflowRun:
    run = await run_blocking_until_complete(engine.store.get_run, run_id)
    if attempt.run_id != run.script_run_id or engine.launch_for(run) is None:
        msg = f"Attempt {attempt.run_id} is no longer the attempt of {run_id}."
        raise SupersededAttemptError(msg)
    return run


@asynccontextmanager
async def _request_route(
    engine: WorkflowEngine,
    attempt: ScriptRunRecord,
    continuation: str | None,
) -> AsyncIterator[tuple[WorkflowRun, amendments.Validation | None]]:
    """Check the epoch and continuation under the same lock as the admitted request."""
    run_id = _attempt_run_id(attempt)
    async with engine.condition(run_id):
        run = await _served_run(engine, attempt, run_id)
        candidate = amendments.verify_continuation(engine, run, continuation)
        if candidate is not None and candidate.prefix.failure is not None:
            await amendments.reject_candidate(engine, run, candidate, candidate.prefix.failure)
        yield run, candidate


async def _recovery_prefix(engine: WorkflowEngine, run: WorkflowRun) -> Prefix:
    prefix = engine.replays.get(run.run_id)
    if prefix is None:
        prefix = Prefix()
        if run.attempt > 1:
            rows = await run_blocking_until_complete(engine.store.protected_nodes, run.run_id)
            prefix = Prefix.load(rows)
        engine.replays[run.run_id] = prefix
    if prefix.failure is not None:
        raise WorkflowRunStoreError(prefix.failure)
    return prefix


def _recovery_mismatch(prefix: Prefix, detail: str) -> Never:
    prefix.failure = detail
    raise WorkflowRunStoreError(detail)


def _check_recovery_boundary(prefix: Prefix, key: str | None) -> None:
    if key is not None and split_key(key)[0]:
        if (group := prefix.closed_parent(key)) is not None:
            _recovery_mismatch(prefix, f"Recovered script added work to protected group {group.public_id}.")
    elif (missing := prefix.omitted()) is not None:
        _recovery_mismatch(prefix, f"Recovered script omitted protected call {missing.public_id}.")


async def run_info(
    engine: WorkflowEngine,
    attempt: ScriptRunRecord,
    *,
    supports_skip_cut: bool = False,
) -> dict[str, object]:
    """Return what this script starts from and record the optional feature negotiated by this exact attempt."""
    run_id = _attempt_run_id(attempt)
    async with engine.condition(run_id):
        run = await _served_run(engine, attempt, run_id)
        if supports_skip_cut:
            engine.launched[attempt.run_id].supports_skip_cut = True
    return {
        **({"skip_cut": True} if supports_skip_cut else {}),
        "run_id": run.run_id,
        "attempt": run.attempt,
        "args": run.args,
        **({"revision": run.revision} if run.revision is not None else {}),
    }


async def resolve_source(engine: WorkflowEngine, context: ToolExecutionContext, arguments: Mapping[str, Any]) -> bytes:
    """Return the script a start names: inline source, workspace file, or saved workflow."""
    source, path, name = arguments.get("source"), arguments.get("path"), arguments.get("name")
    if sum(value is not None for value in (source, path, name)) != 1:
        msg = "Give exactly one of source, path, or name."
        raise WorkflowRunStoreError(msg)
    if name is not None:
        try:
            validate_workflow_name(str(name))
        except ValueError as exc:
            raise WorkflowRunStoreError(str(exc)) from exc
        path = f"{WORKFLOWS_DIR}/{name}.py"
    return await engine.scripts.resolve_source(context, source=source, path=path, create_workspace=name is None)


def _source_pin(
    store: WorkflowRunStore,
    run: WorkflowRun,
    name: str,
    saved: WorkflowNode | None,
    sha256: str | None,
    *,
    exact: bool,
) -> tuple[bytes, str] | None:
    if not exact and sha256 is not None and saved is not None and saved.digest == "":
        return store.get_source(run.run_id, run.attempt, name)
    if sha256 is not None:
        pin = store.get_pinned_source(run.run_id, name, up_to_attempt=run.attempt, sha256=sha256)
        if pin is not None:
            return pin
    return None if exact else store.get_pinned_source(run.run_id, name, up_to_attempt=run.attempt)


async def _acquire_saved_source(
    engine: WorkflowEngine,
    run: WorkflowRun,
    name: object,
    *,
    saved: WorkflowNode | None,
    candidate: amendments.Validation | None,
    protected: bool,
) -> tuple[bytes, str | None] | None:
    """Read under the request fence without admitting the key or snapshotting the source."""
    if not isinstance(name, str):
        msg = "A saved workflow call needs a name."
        raise WorkflowRunStoreError(msg)
    try:
        validate_workflow_name(name)
    except ValueError as exc:
        raise WorkflowRunStoreError(str(exc)) from exc
    entry = candidate.prefix.entries.get(saved.key) if candidate is not None and saved is not None else None
    offered = entry is not None and saved is not None and entry.node.generation == saved.generation
    sha256 = saved_workflow(saved, name)
    exact = (
        sha256 is not None
        and saved is not None
        and (offered or protected or (saved.attempt == run.attempt and not saved.stale))
    )
    pin = await asyncio.to_thread(_source_pin, engine.store, run, name, saved, sha256, exact=exact)
    deliver = candidate is None or (offered and exact)
    if pin is not None:
        if hashlib.sha256(pin[0]).hexdigest() != pin[1]:
            msg = f"Saved workflow {name!r} failed digest check."
            raise WorkflowRunStoreError(msg)
        return pin if deliver else None
    if exact:
        msg = f"Pinned saved workflow {name!r} is unavailable."
        raise WorkflowRunStoreError(msg)
    context = engine.authorize(run)
    if context is None:
        raise ScriptRuntimeUnavailableError(OWNER_NOT_READY)
    if isinstance(context, str):
        raise WorkflowRunStoreError(context)
    try:
        raw = await resolve_source(engine, context, {"name": name})
    except ValueError as exc:
        if isinstance(exc.__cause__, FileNotFoundError):
            msg = f"Saved workflow {name!r} not found."
            raise SavedSourceMissingError(msg) from exc
        raise WorkflowRunStoreError(str(exc)) from exc
    # A different candidate call can prove availability, not read new input or transfer by GET.
    return (raw, None) if candidate is None else None


async def saved_source(
    engine: WorkflowEngine,
    attempt: ScriptRunRecord,
    name: str,
    *,
    key: str | None = None,
    continuation: str | None = None,
) -> tuple[bytes, str]:
    """Read a saved source, never transferring authority for a prefetch."""
    async with _request_route(engine, attempt, continuation) as (run, candidate):
        saved = await run_blocking_until_complete(engine.store.get_node, run.run_id, key) if key is not None else None
        prefix = candidate.prefix if candidate is not None else await _recovery_prefix(engine, run)
        protected = saved is not None and bool(saved.protected)
        try:
            source = await _acquire_saved_source(
                engine,
                run,
                name,
                saved=saved,
                candidate=candidate,
                protected=protected,
            )
        except WorkflowRunStoreError:
            if candidate is None:
                if protected and saved is not None and saved_workflow(saved, name) is not None:
                    _recovery_mismatch(prefix, f"Cannot read protected saved workflow {saved.public_id}.")
                raise
            source = None
        if source is None:
            assert candidate is not None
            await amendments.reject_candidate(
                engine,
                run,
                candidate,
                "Candidate changed or could not read an original saved workflow.",
            )
        if protected and saved is not None and saved_workflow(saved, name) is None:
            _recovery_mismatch(prefix, f"Cannot read protected saved workflow {saved.public_id}.")
        raw, sha256 = source
        return (raw, sha256) if sha256 is not None else await _snapshot_saved_source(engine, run, name, raw)


async def _snapshot_saved_source(engine: WorkflowEngine, run: WorkflowRun, name: str, raw: bytes) -> tuple[bytes, str]:
    amendments.write_fence(engine, run)
    return await run_blocking_until_complete(
        engine.store.put_source,
        run.run_id,
        run.attempt,
        run.epoch,
        name,
        raw,
        hashlib.sha256(raw).hexdigest(),
    )


async def submit_node(
    engine: WorkflowEngine,
    attempt: ScriptRunRecord,
    request: NodeRequest,
    *,
    continuation: str | None = None,
) -> NodeReceipt:
    """The engine owns admission through recording/dispatch even if the gateway request disconnects."""
    return await asyncio.shield(engine.spawn(None, _admit(engine, attempt, request, continuation)))


async def _admit(
    engine: WorkflowEngine,
    attempt: ScriptRunRecord,
    request: NodeRequest,
    continuation: str | None,
) -> NodeReceipt:
    async with _request_route(engine, attempt, continuation) as (run, candidate):
        if refusal := engine.scratch_mode_refusal(run):
            raise WorkflowRunStoreError(refusal)
        prefix = candidate.prefix if candidate is not None else await _recovery_prefix(engine, run)
        saved = await run_blocking_until_complete(engine.store.get_node, run.run_id, request.key)
        request, snapshot = await _call_source(engine, run, request, saved, prefix, candidate)
        prefix.refresh(saved)
        if candidate is not None:
            return await _admit_candidate(engine, run, request, saved, candidate)
        result = await _admit_live(engine, run, attempt, request, saved, prefix, snapshot, continuation)
        prefix.mark(request.key)
        if result.state not in LIVE_NODE_STATES and run.state is WorkflowRunState.WAITING:
            await engine.restate(run.run_id)
        engine.wake_node(run.run_id, result.id)
        engine.condition(run.run_id).notify_all()
        return result


def _protected_history(saved: WorkflowNode | None) -> WorkflowNode | None:
    return saved if saved is not None and saved.protected and mandatory_history(saved) else None


async def _call_source(
    engine: WorkflowEngine,
    run: WorkflowRun,
    request: NodeRequest,
    saved: WorkflowNode | None,
    prefix: Prefix,
    candidate: amendments.Validation | None,
) -> tuple[NodeRequest, tuple[str, bytes] | None]:
    """Resolve a source before visiting its key; only a live admission may get bytes to snapshot later."""
    if request.kind != "group" or request.args.get("op") != "run" or "source_sha256" in request.args:
        return request, None
    name = request.args.get("name")
    protected = _protected_history(saved)
    try:
        source = await _acquire_saved_source(
            engine,
            run,
            name,
            saved=saved,
            candidate=candidate,
            protected=protected is not None,
        )
    except WorkflowRunStoreError:
        if candidate is not None:
            await amendments.reject_candidate(engine, run, candidate, _BAD_VALIDATION_REQUEST)
        if protected is not None and isinstance(name, str) and saved_workflow(protected, name) is not None:
            _unverified_recovery(prefix, protected)
        raise
    if source is None:
        return request, None
    raw, sha256 = source
    if sha256 is None:
        assert isinstance(name, str)
        return request, (name, raw)
    return replace(request, args=request.args | {"source_sha256": sha256}), None


async def _admit_candidate(
    engine: WorkflowEngine,
    run: WorkflowRun,
    request: NodeRequest,
    saved: WorkflowNode | None,
    candidate: amendments.Validation,
) -> NodeReceipt:
    """Prove a recorded outcome without adopting it, or hand off before any new effect."""
    prefix = candidate.prefix
    entry = prefix.entries.get(request.key)
    if entry is not None:
        if saved is None or saved.generation != entry.node.generation:
            await amendments.reject_candidate(engine, run, candidate, "An original outcome is unavailable.")
        if prefix.out_of_order(saved, strict=True):
            await amendments.reject_candidate(engine, run, candidate, _CHANGED_CANDIDATE_CALL.format(seq=saved.seq))
    try:
        members = _members(request)
        if entry is None:
            # Execution refusals belong to the new continuation, not the validation replay.
            _parse_tool_call(request.kind, request.args)
            _validate_wait(request.kind, request.args, started_at=utc_timestamp())
    except WorkflowRunStoreError:
        await amendments.reject_candidate(engine, run, candidate, _BAD_VALIDATION_REQUEST)
    if entry is None:
        await amendments.transfer_candidate(engine, run, candidate, key=request.key)
    assert saved is not None
    action = decide(
        saved,
        None,
        cached=request.meta.get("cached") is not False,
        attempt=run.attempt,
        wire=wire_digest(request),
        members=members,
        strict=True,
    )
    if action == "mismatch":
        await amendments.reject_candidate(engine, run, candidate, _CHANGED_CANDIDATE_CALL.format(seq=saved.seq))
    assert action == "recorded"
    prefix.mark(request.key)
    return receipt(saved)


def _ordinary_request(run: WorkflowRun, request: NodeRequest) -> NodeRequest:
    if (
        not run.scratch_workers
        and request.kind in ("agent", "session")
        and request.args.get("dedicated_worker") is True
        and request.args.get("sandbox") is False
        and request.args.get("mount_dir") is None
        and request.args.get("mount_read_only") is not True
    ):
        # Keep the old SDK's ordinary identity without weakening exact wire proof.
        return replace(request, args={key: value for key, value in request.args.items() if key != "sandbox"})
    return request


def _unverified_recovery(prefix: Prefix, saved: WorkflowNode) -> Never:
    _recovery_mismatch(prefix, f"Cannot verify recovered call {saved.public_id}.")


async def _admit_live(  # noqa: C901 - one protected replay and dispatch boundary
    engine: WorkflowEngine,
    run: WorkflowRun,
    attempt: ScriptRunRecord,
    request: NodeRequest,
    saved: WorkflowNode | None,
    prefix: Prefix,
    snapshot: tuple[str, bytes] | None,
    continuation: str | None,
) -> NodeReceipt:
    """Adopt, reconcile or dispatch under the current continuation's authority."""
    protected = _protected_history(saved)
    members = _live_members(prefix, request, protected)
    wire = wire_digest(request)
    ordinary = _ordinary_request(run, request)
    action, saved, lineage, prior_live = await _live_replay(engine, run, ordinary, saved, prefix, members, wire)
    if saved is not None and action != "run":
        amendments.write_fence(engine, run)
        if action == "current":
            return receipt(await asked(engine, run, saved, run.epoch))
        try:
            return await _reuse_saved(engine, run, saved, request, members, action)
        except _ForkAdmissionError:
            if action != "hit":
                raise  # A protected successful registration cannot be turned into a refusal.
    if protected is not None:
        # A matching reconciliation can retire this obligation, but cannot skip any other one.
        _check_recovery_boundary(prefix, request.key)
    if split_key(request.key)[0]:
        amendments.write_fence(engine, run)
    else:
        await amendments.offer_at_cut(engine, run, request.key, compatible=continuation is not None)
    if prior_live is not None:
        await _retire_live_call(engine, run, prior_handle=prior_live.handle, reread=saved)
    if snapshot is not None:
        _, sha256 = await _snapshot_saved_source(engine, run, *snapshot)
        ordinary = replace(ordinary, args=ordinary.args | {"source_sha256": sha256})
        wire = wire_digest(ordinary)
    if lineage is None:
        lineage = await _lineage_context(engine, run, ordinary)
    digest = node_digest(ordinary.kind, ordinary.args) if lineage is None else lineage.digest
    previous = (
        saved
        if saved is not None
        and saved.state is WorkflowNodeState.COMPLETED
        and saved.digest
        and not is_dirty_digest(saved.digest)
        else None
    )
    if (
        previous is not None
        and request.meta.get("cached") is not False
        and action == "run"
        and not (lineage and any(not turn.cached for turn in lineage.earlier))
        and run.source_digest == run.previous_source_digest
    ):
        await asyncio.to_thread(
            engine.store.append_log,
            run.run_id,
            run.epoch,
            _CHANGED_WITHOUT_EDIT.format(seq=previous.seq),
        )
    return await _dispatch_new(
        engine,
        run,
        attempt,
        ordinary,
        lineage,
        digest,
        members,
        saved=saved,
        previous=previous,
        wire=wire,
    )


def _live_members(prefix: Prefix, request: NodeRequest, protected: WorkflowNode | None) -> tuple[str, ...] | None:
    """Check protected history before reading group evidence for the live request."""
    if protected is None:
        # Even adoption can attach to live work or expose an outcome outside the required history.
        _check_recovery_boundary(prefix, request.key)
    elif prefix.out_of_order(protected, strict=False):
        _unverified_recovery(prefix, protected)
    try:
        return _members(request)
    except WorkflowRunStoreError:
        if protected is not None:
            _unverified_recovery(prefix, protected)
        raise


async def _live_replay(
    engine: WorkflowEngine,
    run: WorkflowRun,
    request: NodeRequest,
    saved: WorkflowNode | None,
    prefix: Prefix,
    members: tuple[str, ...] | None,
    wire: str,
) -> tuple[Action, WorkflowNode | None, _TurnContext | _ForkContext | None, WorkflowNode | None]:
    """Reclassify from the reread row, keeping any call reconciliation found still live."""
    cached = request.meta.get("cached") is not False
    digest = None
    lineage = None
    prior_live = None
    reconciled = False
    while True:
        action = decide(
            saved,
            digest,
            cached=cached,
            attempt=run.attempt,
            wire=wire,
            members=members,
            reconciled=reconciled,
        )
        if action == "identity" or (action == "reconcile" and digest is None and _protected_history(saved) is None):
            lineage = await _lineage_context(engine, run, request)
            digest = ordinary_digest(request, saved) if lineage is None else lineage.digest
        elif action == "reconcile":
            assert saved is not None
            # Reconciliation can start a schema-correction job before the matching agent is restamped.
            if saved.kind == "agent" and saved.digest == digest:
                saved = replace(saved, label=_attempt_label(saved, request.meta))
            amendments.write_fence(engine, run)
            if await reconcile(engine, run, saved, run.epoch):
                prior_live = saved
            saved = await run_blocking_until_complete(engine.store.get_node, run.run_id, request.key)
            prefix.refresh(saved)
            reconciled = True
        else:
            break
    if action == "mismatch":
        assert saved is not None
        _unverified_recovery(prefix, saved)
    if saved is not None and saved.kind == "session" and ("fork" in saved.request or "fork" in request.args):
        await _prove_fork_replay(engine, run, request, saved, action, prefix, wire)
    return action, saved, lineage, prior_live


async def _prove_fork_replay(
    engine: WorkflowEngine,
    run: WorkflowRun,
    request: NodeRequest,
    saved: WorkflowNode,
    action: Action,
    prefix: Prefix,
    wire: str,
) -> None:
    if action == "current" and saved.wire_digest != wire:
        msg = "This workflow call already registered a different session."
        raise WorkflowRunStoreError(msg)
    if action == "recorded":
        if saved.state is WorkflowNodeState.FAILED:
            if saved.wire_digest != wire:
                _unverified_recovery(prefix, saved)
            return  # A refusal proves only the exact request, not that it registered a lineage.
        fork = await _lineage_context(engine, run, request)
        if not isinstance(fork, _ForkContext) or isinstance(fork.parent, str) or fork.digest != saved.digest:
            _unverified_recovery(prefix, saved)


async def _retire_live_call(
    engine: WorkflowEngine,
    run: WorkflowRun,
    *,
    prior_handle: DispatchHandle | None,
    reread: WorkflowNode | None,
) -> None:
    """Close the latest question card, but cancel the job that reconciliation found live."""
    if reread is not None and reread.kind == "ask":
        await close_card(engine, run, reread, "cancelled")
    if prior_handle is not None:
        await cast("AgentRuntime", engine.agents()).jobs.request_cancel(prior_handle.ref)
        raise ScriptRuntimeUnavailableError(_STOPPING)


async def _reuse_saved(  # noqa: C901, PLR0912 - shared adoption and reattachment
    engine: WorkflowEngine,
    run: WorkflowRun,
    saved: WorkflowNode,
    request: NodeRequest,
    members: tuple[str, ...] | None,
    action: Action,
) -> NodeReceipt:
    """Adopt a saved outcome or live call for this attempt."""
    if (
        saved.attempt != run.attempt
        and saved.kind == "session"
        and saved.state is WorkflowNodeState.COMPLETED
        and "fork" in saved.request
    ):
        await _check_fork_name(engine, run, saved)
    if action == "recorded":
        if saved.attempt != run.attempt:
            await engine.stamp(saved, run.epoch, attempt=run.attempt, stale=False, cached=True)
        return replace(receipt(saved), cached=True)
    meta = request.meta
    evidence = saved.wire_digest if saved.protected else wire_digest(request, reused=saved)
    extra: dict[str, object] = {"wire_digest": evidence}
    can_relabel = action != "raise_indeterminate"
    label = _attempt_label(saved, meta) if can_relabel else saved.label
    if label != saved.label:
        extra["label"] = label
    name = meta.get("name")
    if can_relabel and is_shell_command(saved.kind, saved.request) and name != saved.name:
        extra["name"] = name
    if (phase := cast("str | None", meta.get("phase"))) != saved.phase:
        extra["phase"] = phase
    if regrouped := members != saved.members:
        extra["members"] = members
    await engine.stamp(
        saved,
        run.epoch,
        ignore=False,
        dirty_after=regrouped,
        attempt=run.attempt,
        stale=False,
        cached=action == "hit",
        **extra,
    )
    if action == "raise_indeterminate":
        await engine.check_budget(run)
        return replace(receipt(saved), state=WorkflowNodeState.FAILED)
    if action == "attach":
        if saved.kind == "ask":
            await asked(engine, run, saved, run.epoch)
        elif saved.kind == "inbox":
            if not await engine.check_budget(run):
                _spawn_inbox_wait(engine, run, saved)
        elif saved.kind != "sleep":
            wait_for_agent(engine, run, replace(saved, label=label), run.epoch)
        elif sleep_remaining(saved) <= 0:
            return receipt(await _wake_sleep(engine, saved, run.epoch))
        await engine.restate(run.run_id)
    return replace(receipt(saved), cached=action == "hit")


def _has_shell_worker_options(arguments: Mapping[str, object]) -> bool:
    return bool(_UNSUPPORTED_WORKFLOW_SHELL_KEYS.intersection(arguments)) or any(
        arguments.get(key) is not None for key in _SHELL_WORKER_KEYS
    )


def _verify_locked_worker(
    existing: WorkflowRunWorker,
    *,
    worker_name: str,
    owner_scope: str,
    workspace_root: str,
    profile: ScriptResourceProfileName | None,
    sandbox_config: WorkerSandboxConfig | None,
    sandbox_specified: bool,
) -> LockedWorkerSpec:
    locked_profile: ScriptResourceProfileName | None = None
    if existing.resource_profile is not None:
        if existing.resource_profile not in SCRIPT_RESOURCE_PROFILE_NAMES:
            msg = f"Worker '{worker_name}' has a corrupted persisted resource_profile."
            raise NamedWorkerError(msg)
        locked_profile = existing.resource_profile
    locked_sandbox = deserialize_sandbox_config(existing.sandbox_json)
    if existing.owner_scope != owner_scope:
        msg = f"Worker '{worker_name}' belongs to a different owner scope in this run."
        raise NamedWorkerError(msg)
    if existing.workspace_root != workspace_root:
        msg = f"Worker '{worker_name}' belongs to a different workspace in this run."
        raise NamedWorkerError(msg)
    return resolve_locked_worker_options(
        (locked_profile, locked_sandbox),
        worker_name=worker_name,
        resource_profile=profile,
        sandbox=sandbox_config,
        sandbox_specified=sandbox_specified,
    )


def _prepare_shell_worker(
    engine: WorkflowEngine,
    run: WorkflowRun,
    node: WorkflowNode,
    context: ToolExecutionContext,
    arguments: dict[str, object],
    *,
    commit: bool,
) -> _ShellExecutionPlan:
    """Validate and optionally lock one workflow shell call's worker/sandbox plan before broker dispatch."""
    read_shell_service(arguments, allow=False)
    if _UNSUPPORTED_WORKFLOW_SHELL_KEYS.intersection(arguments):
        msg = "Workflow shell does not accept environments or file transfers."
        raise NamedWorkerError(msg)
    worker, resource_profile = arguments.get("worker"), arguments.get("resource_profile")
    runtime_paths, config = context.runtime_paths, context.current_config
    auxiliary_scratch = auxiliary_scratch_selected(runtime_paths)
    sandbox_config, sandbox_specified = parse_named_worker_sandbox(
        arguments.get("sandbox"),
        arguments.get("mount_dir"),
        arguments.get("mount_read_only"),
        runtime_paths=runtime_paths,
        named=worker is not None or arguments.get("sandbox") is True or arguments.get("mount_dir") is not None,
        auxiliary_scratch=auxiliary_scratch and worker is not None,
    )
    if worker is None and sandbox_config is None:
        if resource_profile is not None:
            msg = "resource_profile requires worker, sandbox=True, or mount_dir."
            raise NamedWorkerError(msg)
        return _ShellExecutionPlan({k: v for k, v in arguments.items() if k not in ("sandbox", "mount_read_only")})
    if context.execution_identity.channel == "headless" and not auxiliary_scratch:
        msg = "Headless workflow shell calls cannot use workers or sandboxes."
        raise WorkflowRunStoreError(msg)

    owner_scope, private_names = resolve_named_worker_scope(
        context.agent_name,
        config,
        context.execution_identity,
        runtime_paths,
    )
    if auxiliary_scratch and worker is None:
        msg = "Auxiliary scratch requires a named worker; set worker too."
        raise NamedWorkerError(msg)
    worker_name, profile = validate_named_worker_options(worker, resource_profile)
    if sandbox_config is not None:
        validate_effective_sandbox(runtime_paths, config, owner_scope, private_names, sandbox_config, arguments)
    if worker_name is None:
        synthetic = f"wf-{hashlib.sha256(f'{node.run_id}:{node.key}:{node.generation}'.encode()).hexdigest()[:24]}"
        return _ShellExecutionPlan(
            {**arguments, "worker": synthetic},
            f"workflow-call:{node.run_id}:{node.key}:{node.generation}",
            sandbox=sandbox_config is not None,
        )

    storage_root = shared_storage_root(runtime_paths.storage_root)
    (workspace,) = visible_workspace_roots(
        storage_root,
        owner_scope,
        config.get_agent_policies(),
        private_agent_names=private_names or frozenset(),
    )
    workspace_root = workspace.relative_to(storage_root).as_posix()
    persisted = engine.store.admit_run_worker(
        run.run_id,
        worker_name,
        run.epoch,
        owner_scope=owner_scope,
        workspace_root=workspace_root,
        resource_profile=profile,
        sandbox_json=serialize_sandbox_config(sandbox_config),
        commit=commit,
    )
    if persisted is None:
        locked_profile, locked_sandbox = profile, sandbox_config
    else:
        locked_profile, locked_sandbox = _verify_locked_worker(
            persisted,
            worker_name=worker_name,
            owner_scope=owner_scope,
            workspace_root=workspace_root,
            profile=profile,
            sandbox_config=sandbox_config,
            sandbox_specified=sandbox_specified,
        )
        if locked_sandbox != sandbox_config:
            validate_effective_sandbox(runtime_paths, config, owner_scope, private_names, locked_sandbox, arguments)
    return _ShellExecutionPlan(
        arguments,
        f"workflow:{node.run_id}",
        prelocked={worker_name: (locked_profile, locked_sandbox)},
        sandbox=locked_sandbox is not None,
    )


async def _new_call_error(  # noqa: C901, PLR0911, PLR0912 - pre-dispatch refusals
    engine: WorkflowEngine,
    run: WorkflowRun,
    attempt: ScriptRunRecord,
    node: WorkflowNode,
    grant: ScriptToolGrant | None,
    arguments: dict[str, object],
    turn_ctx: _TurnContext | None,
) -> dict[str, object] | None:
    """Return a terminal error dict if a new tool/agent/turn call is refused before dispatch, else None."""
    bare = node.kind == "tool" and "toolkit" not in node.request
    authorized: ToolExecutionContext | None = None
    if grant is not None:
        access = engine.authorize(run, grant) if grant.toolkit_name else _TOOL_UNAVAILABLE
        if access is None:
            raise ScriptRuntimeUnavailableError(OWNER_NOT_READY)
        if isinstance(access, str):
            return {"kind": "failed", "message": _TOOL_UNAVAILABLE if bare else access}
        authorized = access
    if grant is not None and grant.toolkit_name == "delegate":
        if grant.function_name != RUN_SUBAGENT:
            return {"kind": "refused", "message": _NO_SESSIONS.format(function=grant.function_name)}
        if "fork_of" in arguments or "at_turn" in arguments:
            return {"kind": "refused", "message": "Workflow scripts fork sessions with Session.fork()."}
    if (
        node.kind == "turn"
        and turn_ctx is not None
        and any(other.key != node.key and other.state in LIVE_NODE_STATES for other in turn_ctx.in_attempt)
    ):
        return {"kind": "failed", "message": _SESSION_BUSY.format(name=node.name or turn_ctx.session.key)}
    if node.kind in ("agent", "session") and local_sandbox_request(node.request, engine.runtime_paths):
        return {"kind": "refused", "message": "Cannot run a local directory sandbox in a workflow."}
    # A contradictory spawn must not advertise a peer-capable session before its first turn.
    if (
        node.kind == "session"
        and run.scratch_workers
        and isinstance(refusal := parse_delegation_sandbox(node.request, runtime_paths=engine.runtime_paths), str)
    ):
        return {"kind": "refused", "message": refusal}
    if node.kind in ("agent", "turn"):
        schema_src = {**turn_ctx.session.request, **node.request} if turn_ctx is not None else node.request
        if (bad_schema := schema_failure(schema_src)) is not None:
            return {"kind": "schema", "message": bad_schema}
    if grant == _SHELL_COMMAND and authorized is not None:
        try:
            read_shell_service(arguments, allow=False)
            if not bare and _has_shell_worker_options(arguments):
                await asyncio.to_thread(_prepare_shell_worker, engine, run, node, authorized, arguments, commit=False)
        except (NamedWorkerError, ValueError) as exc:
            # Bare admission only found a candidate. Prove it live before explaining the service refusal.
            proven = not bare or await asyncio.to_thread(
                engine.broker.workflow_shell_context,
                attempt.run_id,
                _broker_call_id(node),
            )
            return {"kind": "failed", "message": str(exc) if proven else _TOOL_UNAVAILABLE}
    return None


async def _dispatch_new(  # noqa: C901, PLR0911, PLR0912 - dispatch by node kind
    engine: WorkflowEngine,
    run: WorkflowRun,
    attempt: ScriptRunRecord,
    request: NodeRequest,
    lineage: _TurnContext | _ForkContext | None,
    digest: str,
    members: tuple[str, ...] | None,
    *,
    saved: WorkflowNode | None,
    previous: WorkflowNode | None,
    wire: str,
) -> NodeReceipt:
    """Create and dispatch (or save as settled/failed) a new generation of `request.key`."""
    key, kind, meta = request.key, request.kind, request.meta
    turn_ctx = lineage if isinstance(lineage, _TurnContext) else None
    lane, index = split_key(key)
    generation = 1 if saved is None else saved.generation + 1
    grant, arguments = _parse_tool_call(kind, request.args)
    bare = kind == "tool" and "toolkit" not in request.args
    if bare and grant is not None:
        context = engine.authorize(run)
        if context is None:
            raise ScriptRuntimeUnavailableError(OWNER_NOT_READY)
        if not isinstance(context, str):
            kept = cast("list[str] | None", (run.persona or {}).get("tools"))
            with suppress(ValueError):
                owner = await asyncio.to_thread(
                    resolve_workflow_function_key,
                    context,
                    grant.function_name,
                    persona_tools=None if kept is None else tuple(kept),
                )
                if owner is not None:
                    grant = ScriptToolGrant(owner.toolkit, owner.function)
                    digest = node_digest("tool", request.args | {"toolkit": owner.toolkit})
    delegated = grant is not None and grant.toolkit_name == "delegate"
    if grant is not None and grant in (_DELEGATE_RUN, _SHELL_COMMAND):
        arguments = approval_arguments(grant.function_name, arguments, engine.runtime_paths)
    shown, asked_args = ("agent", delegated_request(arguments)) if delegated else (kind, request.args)
    if run.scratch_workers and kind in ("agent", "session"):
        asked_args = project_scratch_sandbox(asked_args, scratch_placement=requests_dedicated_worker(asked_args))
    node_name = cast("str | None", meta.get("name"))
    if turn_ctx is not None:
        node_name = turn_ctx.session.name or node_name
    elif shown == "session":
        node_name = cast("str | None", asked_args.get("name")) or node_name
    node = WorkflowNode(
        run_id=run.run_id,
        key=key,
        kind=shown,
        lane=lane,
        idx=index,
        digest=digest,
        wire_digest=wire,
        request=asked_args,
        generation=generation,
        state=WorkflowNodeState.COMPLETED,
        attempt=run.attempt,
        label=_request_label(shown, asked_args, meta.get("label")),
        name=node_name,
        phase=cast("str | None", meta.get("phase")),
        members=members,
        session_key=None if turn_ctx is None else turn_ctx.session.key,
        started_at=utc_timestamp(),
    )
    if isinstance(lineage, _ForkContext):
        return await _save_fork(engine, run, node, lineage)
    if (error := await _new_call_error(engine, run, attempt, node, grant, arguments, turn_ctx)) is not None:
        failed = replace(node, state=WorkflowNodeState.FAILED, error=error, ended_at=node.started_at)
        return receipt(
            await asyncio.to_thread(
                engine.store.put_node,
                failed,
                run.epoch,
                dirty_after=True,
                withdraw_old_mail=False,
            ),
        )
    if shown in ("agent", "turn"):
        if grant is not None:
            return await _ask_gate(engine, run, attempt, node, (grant, arguments), bare=bare)
        follow_up, prepare = None, None
        if turn_ctx is not None:
            try:
                follow_up, prefix = await _prepare_turn(engine, run, turn_ctx, saved)
            except AgentNodeError as exc:
                return await engine.refuse_dispatch(
                    node,
                    run.epoch,
                    {"kind": "refused", "message": str(exc)},
                    dirty_after=True,
                )
            prepare = partial(session_turn_message, session=turn_ctx.session, prev_turn=turn_ctx.prev, prefix=prefix)
        start = partial(
            dispatch_agent,
            engine,
            run,
            timeout=_timeout(meta),
            follow_up=follow_up,
            session=None if turn_ctx is None else turn_ctx.session,
        )
        return await engine.enter(run, node, start, prepare=prepare)
    if grant is not None:
        cached = meta.get("cached") is not False
        same_as = (
            result_digest(await asyncio.to_thread(engine.store.whole_result, previous))
            if previous is not None and not cached
            else None
        )
        start = partial(_dispatch_tool, engine, run, attempt, tool_call=(grant, arguments), same_as=same_as)
        return await engine.enter(run, node, start, dirty_after=same_as is None)
    return await _save_immediate(engine, run, node)


async def _check_fork_name(engine: WorkflowEngine, run: WorkflowRun, node: WorkflowNode) -> None:
    """Check active peers only when the fork registers in this attempt."""
    peers = await asyncio.to_thread(engine.store.nodes, run.run_id, light=True)
    if any(
        peer.attempt == run.attempt
        and peer.key != node.key
        and peer.kind in ("agent", "session")
        and peer.name == node.name
        for peer in peers
    ):
        msg = "A session fork needs its own peer name."
        raise _ForkAdmissionError(msg)


async def _save_fork(engine: WorkflowEngine, run: WorkflowRun, node: WorkflowNode, fork: _ForkContext) -> NodeReceipt:
    if isinstance(fork.parent, str):
        message = fork.parent
    elif fork.newer:
        message = "Cannot fork a stale session turn boundary."
    else:
        try:
            await _check_fork_name(engine, run, node)
            registered = await register_fork(engine, run, node, fork.parent, fork.earlier)
        except (_ForkAdmissionError, AgentNodeError, SessionForkError) as exc:
            if isinstance(exc, SessionForkError) and exc.__cause__ is not None:
                raise WorkflowRunStoreError(str(exc)) from exc  # A storage read fault is not a replayable refusal.
            message = str(exc)
        else:
            return await _save_immediate(engine, run, registered)
    refused = replace(node, name=None, state=WorkflowNodeState.FAILED, error={"kind": "refused", "message": message})
    return await _save_immediate(engine, run, refused)


def _validate_wait(kind: str, args: dict[str, object], *, started_at: str) -> datetime | None:
    """Validate ask options or return the timer deadline relative to the supplied start."""
    if kind == "ask":
        validate_question_options(args.get("options"))
    if kind != "sleep":
        return None
    if "seconds" in args:
        seconds = args["seconds"]
        if isinstance(seconds, (int, float)) and not isinstance(seconds, bool) and 0 <= seconds < math.inf:
            with suppress(OverflowError):
                return datetime.fromisoformat(started_at) + timedelta(seconds=seconds)
        msg = "seconds must be a finite non-negative duration with a representable deadline."
    else:
        when = args.get("when")
        if isinstance(when, str):
            with suppress(ValueError, OverflowError):
                moment = datetime.fromisoformat(when)
                if moment.tzinfo is not None:
                    return moment.astimezone(UTC)
        msg = "sleep_until() requires an ISO-8601 timestamp with a time zone."
    raise WorkflowRunStoreError(msg)


def sleep_remaining(node: WorkflowNode) -> float:
    """Return seconds to a saved timer's deadline; nonpositive means it is due."""
    return (datetime.fromisoformat(node.links["wake_at"]) - datetime.now(UTC)).total_seconds()


async def _wake_sleep(engine: WorkflowEngine, node: WorkflowNode, epoch: int) -> WorkflowNode:
    result = {"slept_until": node.links["wake_at"]}
    await engine.settle_node(node, epoch, state=WorkflowNodeState.COMPLETED, result=result)
    await engine.restate(node.run_id)
    return replace(node, state=WorkflowNodeState.COMPLETED, result=result)


def _timer_node(node: WorkflowNode, deadline: datetime) -> WorkflowNode:
    wake_at = utc_timestamp(deadline)
    node = replace(node, links={"wake_at": wake_at})
    if deadline <= datetime.now(UTC):
        return replace(node, result={"slept_until": wake_at}, ended_at=node.started_at)
    return replace(node, state=WorkflowNodeState.WAITING, waiting_on="timer")


async def _save_wait(engine: WorkflowEngine, run: WorkflowRun, node: WorkflowNode) -> NodeReceipt:
    if node.kind == "ask" and run.execution_identity.get("channel") == "headless":
        msg = "Headless workflows cannot use ask_user."
        raise WorkflowRunStoreError(msg)
    assert node.started_at is not None
    deadline = _validate_wait(node.kind, node.request, started_at=node.started_at)
    if deadline is None:
        node = replace(node, state=WorkflowNodeState.WAITING, waiting_on="user")
    else:
        node = _timer_node(node, deadline)
    if node.state is WorkflowNodeState.WAITING and await engine.check_budget(run):
        node = replace(node, state=WorkflowNodeState.QUEUED, waiting_on=None)
    saved = await asyncio.to_thread(engine.store.put_node, node, run.epoch, dirty_after=True)
    if saved.state is WorkflowNodeState.WAITING:
        await engine.restate(run.run_id)
    if saved.kind == "ask":
        saved = await asked(engine, run, saved, run.epoch)
    return receipt(saved)


def _spawn_inbox_wait(engine: WorkflowEngine, run: WorkflowRun, node: WorkflowNode) -> None:
    wait = valid_wait_seconds(node.request["wait_seconds"])
    engine.spawn(run.run_id, wait_inbox(engine, node, run.epoch, wait))


async def _save_immediate(
    engine: WorkflowEngine,
    run: WorkflowRun,
    node: WorkflowNode,
) -> NodeReceipt:
    """Save a call that needs no execution slot."""
    kind, args = node.kind, node.request
    if kind in ATTEMPT_DURABLE_WAITS:
        return await _save_wait(engine, run, node)
    if kind in ("send", "inbox", "state"):
        saved = await asyncio.to_thread(
            engine.store.put_node,
            node,
            run.epoch,
            dirty_after=True,
            prepare=prepare_script_peer,
        )
        if saved.state is WorkflowNodeState.WAITING:
            if await engine.check_budget(run):
                await engine.stamp(saved, run.epoch, state=WorkflowNodeState.QUEUED, waiting_on=None)
                saved = replace(saved, state=WorkflowNodeState.QUEUED, waiting_on=None)
            else:
                _spawn_inbox_wait(engine, run, saved)
        return receipt(saved)
    if kind == "value":
        node = replace(node, result=_value(args))
    elif kind == "error":
        message = f"{args.get('type')}: {args.get('message')}"
        node = replace(node, state=WorkflowNodeState.FAILED, error={"kind": "error", "message": message})
    elif kind not in ("group", "session"):
        msg = f"This MindRoom cannot run a '{kind}' call in a workflow yet."
        raise WorkflowRunStoreError(msg)
    done_node = replace(node, ended_at=node.started_at)
    return receipt(await asyncio.to_thread(engine.store.put_node, done_node, run.epoch, dirty_after=True))


def _turn_number(turn: WorkflowNode) -> int:
    value = turn.request["turn"]
    if type(value) is not int:
        msg = "Session turn number must be a whole number of at least 1."
        raise WorkflowRunStoreError(msg)
    return value


def _turn_context(engine: WorkflowEngine, run: WorkflowRun, key: str, args: dict[str, object]) -> _TurnContext:
    """Resolve a `turn` call's session, its earlier turns in this attempt, and its lineage-hashed digest."""
    session_key, turn_num = args.get("session"), args.get("turn")
    session = engine.store.get_node(run.run_id, session_key) if isinstance(session_key, str) else None
    if session is None or session.kind != "session":
        msg = f"Unknown session '{session_key}'."
        raise WorkflowRunStoreError(msg)
    if session.state is not WorkflowNodeState.COMPLETED:
        msg = f"Session '{session_key}' did not register ({session.state.value})."
        raise WorkflowRunStoreError(msg)
    if fork_cut(session) is not None and (session.attempt != run.attempt or session.stale):
        msg = "This session fork must be registered in the current workflow attempt."
        raise WorkflowRunStoreError(msg)
    if type(turn_num) is not int or turn_num < 1:
        msg = "Session turn number must be a whole number of at least 1."
        raise WorkflowRunStoreError(msg)
    in_attempt = [
        turn
        for turn in engine.store.session_turns(run.run_id, session.key)
        if turn.attempt == run.attempt and not turn.stale
    ]
    earlier = sorted(
        (turn for turn in in_attempt if turn.key != key and _turn_number(turn) < turn_num),
        key=lambda turn: (_turn_number(turn), turn.seq),
    )
    prev = next((t for t in reversed(earlier) if t.state is WorkflowNodeState.COMPLETED), None)
    lineage = [(session.digest, session.generation), *((t.key, t.digest, t.generation) for t in earlier)]
    digest = result_digest({"kind": "turn", "args": args, "lineage": lineage})
    return _TurnContext(session, in_attempt, earlier, prev, digest)


def _fork_context(engine: WorkflowEngine, run: WorkflowRun, key: str, args: dict[str, object]) -> _ForkContext:
    parent_key, boundary, name = args.get("fork"), args.get("turn"), args.get("name")
    if (
        args.keys() != {"fork", "turn", "name"}
        or not isinstance(parent_key, str)
        or parent_key == key
        or type(boundary) is not int
        or boundary < 0
        or not isinstance(name, str)
        or name.strip() in ("", "*", "script")
    ):
        msg = "A session fork needs a source session key, a settled turn number and a distinct name."
        raise _ForkAdmissionError(msg)
    parent = engine.store.get_node(run.run_id, parent_key)
    if (
        parent is None
        or parent.kind != "session"
        or parent.state is not WorkflowNodeState.COMPLETED
        or parent.attempt != run.attempt
        or parent.stale
    ):
        msg = "Cannot fork an unknown or stale session."
        raise _ForkAdmissionError(msg)
    if name.strip() == (parent.name or "").strip():
        msg = "A session fork must have a different name from its parent."
        raise _ForkAdmissionError(msg)
    turns = [t for t in engine.store.session_turns(run.run_id, parent_key) if t.attempt == run.attempt and not t.stale]
    if any(t.state in LIVE_NODE_STATES for t in turns):
        raise _ForkAdmissionError(_SESSION_BUSY.format(name=parent.name or parent_key))
    earlier = sorted((t for t in turns if _turn_number(t) <= boundary), key=_turn_number)
    if len(earlier) != boundary or any(
        _turn_number(turn) != number or turn.state is not WorkflowNodeState.COMPLETED
        for number, turn in enumerate(earlier, 1)
    ):
        msg = "Cannot fork a session without a consecutive, settled turn history."
        raise _ForkAdmissionError(msg)
    lineage = [(parent.key, parent.digest, parent.generation), *((t.key, t.digest, t.generation) for t in earlier)]
    digest = result_digest({"kind": "session", "args": args, "lineage": lineage})
    return _ForkContext(parent, earlier, len(turns) > len(earlier), digest)


async def _prepare_turn(
    engine: WorkflowEngine,
    run: WorkflowRun,
    turn_ctx: _TurnContext,
    saved: WorkflowNode | None,
) -> tuple[DelegationChild | None, str]:
    """Decide whether a session turn continues the saved child or starts a fresh child with a transcript."""
    completed = [turn for turn in turn_ctx.earlier if turn.state is WorkflowNodeState.COMPLETED]
    prev = turn_ctx.prev
    prev_sub = prev.links.get("subagent_id") if prev is not None else None
    if prev is not None and isinstance(prev_sub, str):
        context = engine.authorize(run)
        if context is None:
            raise ScriptRuntimeUnavailableError(OWNER_NOT_READY)
        if not isinstance(context, str):
            child = await load_follow_up_child(context, run, prev_sub)
            allowed = {(prev.key, prev.generation)}
            if (
                saved is not None
                and saved.state in (WorkflowNodeState.FAILED, WorkflowNodeState.CANCELLED)
                and not saved.links.get("made")
                and (saved.digest == turn_ctx.digest or fork_cut(turn_ctx.session) is None)
            ):
                allowed.add((saved.key, saved.generation))
            fits = not (
                run.persona
                and child is not None
                and child.child_agent_name == run.agent_name
                and not fits_ceiling(child.persona, SubagentPersona.from_dict(run.persona))
            )
            seed = fork_seed(turn_ctx.session)
            if (
                child is not None
                and (child.workflow_node_key, child.workflow_generation) in allowed
                and fits
                and (seed is None or child.session_id == seed["session_id"])
            ):
                return child, ""
    if not completed or fork_cut(turn_ctx.session) is not None:
        return None, ""
    sandboxed_session = is_sandboxed_workflow_request(turn_ctx.session.request)
    history = [
        (
            str(
                turn.request["message"]
                if sandboxed_session
                else (turn.request.get("effective_message") or turn.request["message"]),
            ),
            res
            if isinstance(res := await asyncio.to_thread(engine.store.whole_result, turn), str)
            else json.dumps(res),
        )
        for turn in completed
    ]
    return None, _transcript_prefix(history)


async def _ask_gate(
    engine: WorkflowEngine,
    run: WorkflowRun,
    attempt: ScriptRunRecord,
    node: WorkflowNode,
    tool_call: tuple[ScriptToolGrant, dict[str, object]],
    *,
    bare: bool,
) -> NodeReceipt:
    """Save the agent call a script made through `tool()`, and ask the broker whether that tool call may be made.

    The node is saved as a queued one is, with no handle: nothing is started before the gate answers, so a
    restart or a stop meanwhile finds a call that never ran. The caller holds the run's lock.
    """
    queued = replace(node, state=WorkflowNodeState.QUEUED)
    node = await asyncio.to_thread(engine.store.put_node, queued, run.epoch, dirty_after=True)
    if not await engine.check_budget(run):

        async def gate() -> Outcome:
            result = await _broker_outcome(engine, attempt, node, run.epoch, tool_call, gate_only=True, bare=bare)
            return result[0]

        engine.spawn(run.run_id, start_gated(engine, run, node, gate))
    return receipt(node)


async def start_gated(
    engine: WorkflowEngine,
    run: WorkflowRun,
    node: WorkflowNode,
    gate: Callable[[], Awaitable[Outcome]],
) -> None:
    """Start the agent of a call the broker let pass, in its turn among the run's calls; a refusal is its end."""
    outcome = await gate()
    async with (cond := engine.condition(run.run_id)):
        now = await asyncio.to_thread(engine.store.get_run, run.run_id)
        if now.epoch != run.epoch or engine.is_stopping(run.run_id, epoch=run.epoch):
            # The run stopped while the gate was open: its end settled the call, and nothing of it starts now.
            return
        if outcome[0] is WorkflowNodeState.COMPLETED:
            if await engine.check_budget(now):
                return
            engine.enqueue(run, node.key, partial(dispatch_agent, engine, run, node, timeout=None))
        else:
            await engine.settle_node(node, run.epoch, state=outcome[0], error=outcome[2], ignore=True)
        await engine.restate(run.run_id)
        cond.notify_all()


async def _dispatch_tool(
    engine: WorkflowEngine,
    run: WorkflowRun,
    attempt: ScriptRunRecord,
    node: WorkflowNode,
    *,
    tool_call: tuple[ScriptToolGrant, dict[str, object]],
    same_as: str | None,
) -> NodeReceipt:
    """Save a tool node with the handle of its call, then run the call as the engine's own task.

    With *same_as*, the digest of its earlier result, the call's lane is dirty only if it answers something else;
    without, it ran because a rule said so, and its lane is dirty whatever it answers. The attempt's epoch is
    the run's here, and the call's task keeps it.
    """
    shell_plan: _ShellExecutionPlan | None = None
    run_resources: ExecutionResources | None = None
    call_id = _broker_call_id(node)
    if tool_call[0] == _SHELL_COMMAND and _has_shell_worker_options(tool_call[1]):
        bare = "toolkit" not in node.request
        access = engine.authorize(run, tool_call[0])
        if access is None:
            raise ScriptRuntimeUnavailableError(OWNER_NOT_READY)
        if bare and not isinstance(access, str):
            # Metadata pinned the owner at admission; only the broker can prove that grant is live here.
            access = (
                await asyncio.to_thread(engine.broker.workflow_shell_context, attempt.run_id, call_id)
                or _TOOL_UNAVAILABLE
            )
        if isinstance(access, str):
            refusal_message = _TOOL_UNAVAILABLE if bare else access
        else:
            refusal_message = None
            try:
                shell_plan = await asyncio.to_thread(
                    _prepare_shell_worker,
                    engine,
                    run,
                    node,
                    access,
                    tool_call[1],
                    commit=True,
                )
            except (NamedWorkerError, ValueError) as exc:
                refusal_message = str(exc)
        if refusal_message is not None:
            error: dict[str, object] = {"kind": "failed", "message": refusal_message}
            return await engine.refuse_dispatch(node, run.epoch, error, dirty_after=same_as is not None)
        if shell_plan is not None and shell_plan.prelocked is not None:
            run_resources = engine.worker_resources(node.run_id)
    # Saved before the dispatch, so a crash after the tool ran reads the broker's receipt for this call.
    handle = DispatchHandle("broker", f"{attempt.run_id}:{call_id}", dispatched=False, same_as=same_as)
    links = {**node.links, "sandbox": "true"} if shell_plan is not None and shell_plan.sandbox else node.links
    node = replace(node, state=WorkflowNodeState.RUNNING, handle=handle, links=links)
    saved = await asyncio.to_thread(engine.store.save_dispatched, node, run.epoch, dirty_after=same_as is None)
    if saved is None:
        # The node that waited for its place has an end by now: its run ended.
        raise SupersededAttemptError(RUN_ENDED)
    node = saved
    call = partial(
        _broker_outcome,
        engine,
        attempt,
        node,
        run.epoch,
        tool_call,
        shell_plan=shell_plan,
        run_resources=run_resources,
    )
    # The call has its task before anything else may fail: a saved call nobody runs would never end.
    engine.spawn(run.run_id, _run_tool_node(engine, node, run.epoch, call))
    # A run that waited for a person works again from here.
    await engine.restate(run.run_id)
    return receipt(node)


type _BrokerOutcome = tuple[Outcome, dict[str, str] | None, ScriptToolGrant | None, bool]


def _broker_result(node: WorkflowNode, call: ScriptCallRecord) -> _BrokerOutcome:
    metadata = call.metadata or {}
    links: dict[str, str] = {}
    if metadata.get("sandbox") is True:
        links["sandbox"] = "true"
    wait = metadata.get("worker_wait_ms")
    if isinstance(wait, int) and not isinstance(wait, bool) and wait >= 1000:
        links["worker_wait_ms"] = str(wait)
    outcome, abandoned = call_outcome(node, call)
    return outcome, links or None, call.grant, abandoned


async def _broker_outcome(
    engine: WorkflowEngine,
    attempt: ScriptRunRecord,
    node: WorkflowNode,
    epoch: int,
    tool_call: tuple[ScriptToolGrant, dict[str, object]],
    *,
    gate_only: bool = False,
    bare: bool = False,
    shell_plan: _ShellExecutionPlan | None = None,
    run_resources: ExecutionResources | None = None,
) -> _BrokerOutcome:
    """Run one broker call for *node* within the rate limit and return its node outcome."""
    call = partial(
        engine.broker.execute_for_workflow,
        attempt,
        call_id=_broker_call_id(node),
        grant=tool_call[0],
        arguments=shell_plan.arguments if shell_plan else tool_call[1],
        waits=partial(node_waits, engine, node, epoch, gate_only=gate_only),
        gate_only=gate_only,
        bare=bare or (node.kind == "tool" and "toolkit" not in node.request),
        placed_shell=shell_plan is not None and shell_plan.owner_id is not None,
    )

    async def _run() -> _BrokerOutcome:
        while True:
            try:
                return _broker_result(node, await call())
            except ScriptCallRateLimitError:
                await asyncio.sleep(_RATE_WAIT_SECONDS)
            except (ScriptRunStoreError, ScriptRuntimeUnavailableError) as exc:
                return (WorkflowNodeState.FAILED, None, {"kind": "failed", "message": str(exc)}), None, None, False

    if shell_plan is None or shell_plan.owner_id is None:
        return await _run()
    if shell_plan.prelocked is not None:
        assert run_resources is not None
        with (
            bind_execution_resources(run_resources, response=True, jobs_enabled=False),
            named_worker_owner(shell_plan.owner_id, prelocked=shell_plan.prelocked),
        ):
            return await _run()
    async with execution_resources(response=True, jobs_enabled=False):
        with named_worker_owner(shell_plan.owner_id):
            return await _run()


async def _run_tool_node(
    engine: WorkflowEngine,
    node: WorkflowNode,
    epoch: int,
    call: Callable[[], Awaitable[_BrokerOutcome]],
) -> None:
    """Run one tool call and settle its node."""
    # A `workflow_write(action="start", ...)` this call makes starts a run inside this one, under this node.
    CALLING_NODE.set((node.run_id, node.key, node.generation))
    try:
        resolution = await call()
        await hold("before_settle")
        # A run that moved on meanwhile reads the call's receipt itself.
        with suppress(SupersededAttemptError):
            await asyncio.to_thread(_settle_broker, engine, node, epoch, resolution)
            engine.wake_node(node.run_id, node.public_id)
        await engine.release_slot(node.run_id, node.key, epoch)
    except BaseException:
        engine.drop_slot(node.run_id, node.key, epoch=epoch)
        raise


def _binds_worker_before_broker(node: WorkflowNode) -> bool:
    """A named shell worker may bind a durable run resource before the broker sees its call."""
    arguments = node.request.get("arguments")
    return (
        node.request.get("function") == _SHELL_COMMAND.function_name
        and isinstance(arguments, dict)
        and arguments.get("worker") is not None
    )


def settle_from_handle(engine: WorkflowEngine, node: WorkflowNode, epoch: int) -> WorkflowNodeState:
    """Settle a node an ended attempt left unsettled from the broker receipt its handle names; return its state.

    The work is never done again here: a finished receipt is copied, and a call that never reached its tool fails
    as safe to run again. *epoch* is the run's as whoever settles the node found it: the attempt that reached
    the node again, or the look that ends the attempt.
    """
    assert node.handle is not None
    script_run_id, _, call_id = node.handle.ref.partition(":")
    try:
        resolution = _broker_result(node, engine.scripts.store.get_call(script_run_id, call_id))
    except ScriptCallNotFoundError:
        # No claim proves the call never started only while the attempt's records are still there to hold one.
        try:
            engine.scripts.store.get_run(script_run_id)
            started: bool | None = False
        except ScriptRunNotFoundError:
            started = None
        outcome = unless_proven(node, started, (WorkflowNodeState.FAILED, None, INTERRUPTED))
        resolution = outcome, None, None, started is False
    return _settle_broker(engine, node, epoch, resolution, recovering=True)


def _settle_broker(
    engine: WorkflowEngine,
    node: WorkflowNode,
    epoch: int,
    resolution: _BrokerOutcome,
    *,
    recovering: bool = False,
) -> WorkflowNodeState:
    outcome, links, grant, abandoned = resolution
    if outcome[0] is WorkflowNodeState.COMPLETED and grant is not None and grant.toolkit_name == "workflow":
        outcome = _nested_interrupted(engine, node) or outcome
    state, result, error = outcome
    engine.store.settle_node(
        node.run_id,
        node.key,
        node.generation,
        epoch,
        state=state,
        result=result,
        error=error,
        links=links,
        dirty_after=changed(node, outcome),
        abandoned=recovering and abandoned and not _binds_worker_before_broker(node),
    )
    return state


def _is_nested_workflow_start(request: dict[str, object]) -> bool:
    function = request.get("function")
    if function in {"workflow_write", "workflow"}:
        arguments = request.get("arguments")
        return isinstance(arguments, dict) and arguments.get("action") == "start"
    return function == "start_workflow"


def _nested_interrupted(engine: WorkflowEngine, node: WorkflowNode) -> Outcome | None:
    """Return a non-completed outcome when this generation's nested run ended interrupted."""
    if not _is_nested_workflow_start(node.request):
        return None
    for child in engine.store.child_runs(node.run_id):
        if child.parent_node_key != node.key or child.state is not WorkflowRunState.INTERRUPTED:
            continue
        expected = nested_key((node.run_id, node.key, node.generation), child.source.encode(), child.args)
        if child.owner == expected:
            reason = child.error or f"Nested run {child.run_id} ended interrupted."
            return WorkflowNodeState.CANCELLED, None, {"kind": "interrupted", "message": reason}
    return None


async def _cancel_wait(engine: WorkflowEngine, run: WorkflowRun, node: WorkflowNode, epoch: int) -> None:
    message = _NOT_ANSWERED if node.kind == "ask" else "The run ended before the sleep finished."
    error = {"kind": "cancelled", "message": message}
    await engine.settle_node(node, epoch, state=WorkflowNodeState.CANCELLED, error=error)
    if node.kind == "ask":
        await close_card(engine, run, node, "cancelled")


async def reconcile(  # noqa: C901, PLR0911, PLR0912 - settle or reattach by the saved handle
    engine: WorkflowEngine,
    run: WorkflowRun,
    node: WorkflowNode,
    epoch: int,
    *,
    stop: bool = False,
) -> bool:
    """Settle a node that an ended attempt left live from what its handle names; return whether its job still runs.

    A job that still runs is left as it is, for the attempt that reaches its node to wait for. With *stop* the
    run has ended and `_stop_agents` waited for the job: it is read as it stands, and so is one that did not
    end in time. The caller holds the run's lock.
    """
    if node.kind in ATTEMPT_DURABLE_WAITS:
        if stop:
            await _cancel_wait(engine, run, node, epoch)
        return not stop
    if node.kind == "inbox" and node.state is WorkflowNodeState.WAITING:
        if await asyncio.to_thread(finish_inbox, engine.store, node, epoch, recover=True):
            engine.wake_node(run.run_id, node.public_id)
            return False
        if not stop:
            return True  # Only the reattached caller may start reading fresh mail again.
    if node.handle is None or node.handle.kind == "run":
        # A queued call started nothing. A group only displays a child; `_stop_agents` stops runs by current owner.
        end = WorkflowNodeState.CANCELLED if stop else WorkflowNodeState.FAILED
        error = {"kind": "cancelled", "message": RUN_ENDED} if stop else INTERRUPTED
        await engine.settle_node(
            node,
            epoch,
            state=end,
            error=error,
            # A direct slot claim has not handed work over; settlement checks any committed peer effects.
            # An agent made through tool() can return to queued after broker approval; its digest is for a tool.
            abandoned=not stop
            and node.state is WorkflowNodeState.QUEUED
            and node.handle is None
            and (
                node.kind == "turn"
                or is_direct_agent(node)
                or (node.kind == "tool" and not _binds_worker_before_broker(node))
            ),
        )
        return False
    if node.handle.kind != "job":
        await asyncio.to_thread(settle_from_handle, engine, node, epoch)
        return False
    runtime, job_id = engine.agents(), node.handle.ref
    if runtime is None and not stop:
        # Nobody can say how the job stands: the script's SDK asks again.
        raise ScriptRuntimeUnavailableError(NO_AGENTS)
    if runtime is not None and not stop and any(job.job_id == job_id for job in runtime.jobs.awaiting_continuation()):
        # A restart stopped the job, and whether it goes on is not decided: until then it is neither live nor
        # ended, and the call must not attach to a job that may yet end without having done anything.
        raise ScriptRuntimeUnavailableError(_NOT_CONTINUED_YET)
    if runtime is not None and works(runtime, job_id):
        if not stop:
            return True
        await runtime.jobs.request_cancel(job_id)
    try:
        await settle_agent(engine, run, node, epoch, block=False)
        if not stop:
            current = await run_blocking_until_complete(engine.store.get_run, run.run_id)
            await engine.check_budget(current, settled_key=node.key)
    except ScriptRuntimeUnavailableError:
        if not stop:
            # The lock is not held while access resolves: the script's SDK asks again, and a Stop gets in.
            raise
        # A Stop waits for nobody's access and for no job runtime: the turn it may not read may have done
        # anything. A handle without the mark that its job was handed over proves nothing either, since the job
        # starts before that mark is saved.
        state, _, error = indeterminate(node)
        with suppress(SupersededAttemptError):
            await write_turn_usage(engine.store, node, epoch, unreadable_turn_usage(node))
            await engine.settle_node(node, epoch, run=run, state=state, error=error)
    return False


async def node_receipt(
    engine: WorkflowEngine,
    attempt: ScriptRunRecord,
    node_id: str,
    *,
    wait: float,
    known_state: str | None = None,
    continuation: str | None = None,
) -> NodeReceipt:
    """Return a node's receipt, held up to *wait* seconds until it settles or enters/leaves `waiting`."""
    run_id = _attempt_run_id(attempt)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + wait
    while True:
        async with _request_route(engine, attempt, continuation) as (run, candidate):
            # Subscribe before the read: some writers settle in a thread without the run's lock.
            event = engine.node_event(run_id, node_id)
            saved = await _proved_node(engine, run, candidate, node_id)
            if candidate is not None:
                return receipt(saved)
            if saved.state not in LIVE_NODE_STATES:
                # An off-lock settlement can be visible before its task frees the slot and restates the run.
                if run.state is WorkflowRunState.WAITING:
                    await engine.restate(run_id)
                return receipt(saved)
            if wait > 0 and engine.shutting_down:
                msg = "The MindRoom process is shutting down. Try again after it restarts."
                raise ScriptRuntimeUnavailableError(msg)
            remaining = deadline - loop.time()
            if (
                saved.kind == "sleep"
                and saved.state is WorkflowNodeState.WAITING
                and not engine.shutting_down
                and not engine.is_stopping(run_id, epoch=run.epoch)
            ):
                timer = sleep_remaining(saved)
                if timer <= 0:
                    return receipt(await _wake_sleep(engine, saved, run.epoch))
                timeout = min(remaining, timer)
            else:
                timeout = min(remaining, RECHECK_SECONDS)
            waiting_changed = known_state is not None and (
                (saved.state is WorkflowNodeState.WAITING) != (known_state == WorkflowNodeState.WAITING)
            )
            if waiting_changed or remaining <= 0:
                return receipt(saved)
        with suppress(TimeoutError):
            async with asyncio.timeout(timeout):
                await event.wait()


async def node_record(
    engine: WorkflowEngine,
    attempt: ScriptRunRecord,
    node_id: str,
    *,
    continuation: str | None = None,
) -> WorkflowNode:
    """Return one node of the attempt's run, for its whole result."""
    async with _request_route(engine, attempt, continuation) as (run, candidate):
        return await _proved_node(engine, run, candidate, node_id)


async def result_delivery(
    engine: WorkflowEngine,
    attempt: ScriptRunRecord,
    node: WorkflowNode,
    continuation: str,
    *,
    complete: bool,
) -> None:
    """Close the spill's coverage under the same attempt, revision and generation as its admission."""
    async with _request_route(engine, attempt, continuation) as (run, candidate):
        assert candidate is not None
        assert candidate.prefix.seen(node)
        if not complete:
            await amendments.reject_candidate(
                engine,
                run,
                candidate,
                f"Original result of {node.public_id} is unavailable.",
            )
        candidate.prefix.deliver(node)


async def _proved_node(
    engine: WorkflowEngine,
    run: WorkflowRun,
    candidate: amendments.Validation | None,
    node_id: str,
) -> WorkflowNode:
    saved = await run_blocking_until_complete(engine.store.node_by_id, run.run_id, node_id)
    if candidate is not None and (saved is None or not candidate.prefix.seen(saved)):
        await amendments.reject_candidate(engine, run, candidate, "Candidate requested an unverified result.")
    if saved is None:
        msg = f"Run {run.run_id} has no call {node_id}."
        raise LookupError(msg)
    return saved


async def invalid_request(engine: WorkflowEngine, attempt: ScriptRunRecord, continuation: str) -> None:
    """A malformed validation request cannot be caught and turned into a successful validation."""
    async with _request_route(engine, attempt, continuation) as (run, candidate):
        if candidate is not None:
            await amendments.reject_candidate(engine, run, candidate, _BAD_VALIDATION_REQUEST)


async def write_progress(
    engine: WorkflowEngine,
    attempt: ScriptRunRecord,
    text: str | None,
    *,
    status: bool,
    continuation: str | None = None,
) -> None:
    """Mute candidate progress and fence both writes against a continuation change."""
    async with _request_route(engine, attempt, continuation) as (run, candidate):
        run_id = run.run_id
        if candidate is not None or run_id in engine.validations:
            return
        await _recovery_prefix(engine, run)
        amendments.write_fence(engine, run, drain_safe=True)
        if status:
            await run_blocking_until_complete(
                engine.store.set_status,
                run_id,
                run.epoch,
                text.strip() or None if text else None,
            )
        else:
            assert text is not None
            await run_blocking_until_complete(engine.store.append_log, run_id, run.epoch, text)


async def _observe_exit(engine: WorkflowEngine, run_id: str, script_run_id: str) -> None:
    """End the run soon after its script reported: look for the exit instead of waiting for the next pass."""
    for delay in _EXIT_POLL_SECONDS:
        await asyncio.sleep(delay)
        if (await engine.scripts.reconcile_durable(run_id=script_run_id)).state in TERMINAL_SCRIPT_RUN_STATES:
            # Only the run that reported: another run's ended attempt is the next pass's to judge.
            with suppress(WorkflowRunNotFoundError):
                run = await asyncio.to_thread(engine.store.get_run, run_id)
                if run.script_run_id == script_run_id:
                    await engine.settle(run)
            break


async def finish(
    engine: WorkflowEngine,
    attempt: ScriptRunRecord,
    *,
    result: object,
    error: str | None,
    continuation: str | None = None,
    skipped_group: str | None = None,
) -> None:
    """Report under the admission lock, keeping budget cancellation outside that lock."""
    if engine.closed:
        msg = "The workflow gateway is shutting down."
        raise ScriptRuntimeUnavailableError(msg)
    report = engine.spawn(None, _finish(engine, attempt, result, error, continuation, skipped_group), finishing=True)
    await wait_for_future_until_complete(report)


async def _can_offer_skip_cut(engine: WorkflowEngine, run: WorkflowRun) -> bool:
    try:
        return (await _recovery_prefix(engine, run)).omitted() is None
    except WorkflowRunStoreError:
        # A mismatched recovery can't offer an edit, but the original failure still needs to be recorded.
        return False


async def _finish(
    engine: WorkflowEngine,
    attempt: ScriptRunRecord,
    result: object,
    error: str | None,
    continuation: str | None,
    skipped_group: str | None,
) -> None:
    run_id = _attempt_run_id(attempt)
    async with _request_route(engine, attempt, continuation) as (run, candidate):
        if candidate is not None:
            if error is not None:
                await amendments.reject_candidate(
                    engine,
                    run,
                    candidate,
                    "Candidate raised an error before validation finished.",
                )
            await amendments.transfer_candidate(engine, run, candidate)
        if run.finished_at is not None:
            return  # An acknowledgement can be lost even though the report committed.
        reason = await engine.budget_stop_for_report(run)
        if reason is None:
            if error is None:
                _check_recovery_boundary(await _recovery_prefix(engine, run), None)
                await amendments.offer_at_cut(
                    engine,
                    run,
                    "finish",
                    drain_safe=True,
                    compatible=continuation is not None,
                )
            elif (
                skipped_group is not None
                and continuation is not None
                and (launch := engine.launch_for(run)) is not None
                and launch.supports_skip_cut
                and await _can_offer_skip_cut(engine, run)
            ):
                await amendments.offer_at_cut(
                    engine,
                    run,
                    f"skip:{skipped_group}",
                    skipped_group=skipped_group,
                    compatible=True,
                )
            amendments.write_fence(engine, run, drain_safe=True)
            report = partial(engine.store.update_run, run_id, run.epoch, when=SERVED_RUN_STATES)
            await run_blocking_until_complete(partial(report, result=result, error=error, finished_at=utc_timestamp()))
            if not engine.closed:
                engine.spawn(run_id, _observe_exit(engine, run_id, attempt.run_id))
            return
        if await engine.defer_budget_stop(run):
            raise ScriptRuntimeUnavailableError(_STOPPING)
    # Revoke durably before telling the script to exit, even if a budget stop is already scheduled.
    await engine.cancel(run_id, reason=reason, state=WorkflowRunState.INTERRUPTED, epoch=run.epoch, budget_stop=True)
    raise SupersededAttemptError(reason)
