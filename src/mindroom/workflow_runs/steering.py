"""Authorize and queue steering for one live workflow child turn."""

from __future__ import annotations

import asyncio
import json
from contextlib import suppress
from dataclasses import replace
from typing import TYPE_CHECKING

from mindroom.delegation.background import delegation_child
from mindroom.delegation.lifecycle import DelegationPendingError, authorize_delegation, running_child_run
from mindroom.delegation.steering import (
    MAX_PENDING_STEERS,
    MAX_STEERING_CHARS,
    MAX_TOTAL_STEERS_PER_TURN,
    WORKFLOW_STEERING_SEQ_KEY,
    find_workflow_steering_channel,
)
from mindroom.delegation.storage import freeze_delegation_storage
from mindroom.logging_config import get_logger
from mindroom.redaction import redact_sensitive_text
from mindroom.tool_jobs.instances import get_background_runtime
from mindroom.tool_jobs.runtime import is_workflow_node_job
from mindroom.tool_system.worker_routing import parse_tool_execution_identity_payload
from mindroom.workflow_runs.models import LIVE_RUN_STATES, WorkflowNodeState
from mindroom.workflow_runs.store import (
    SupersededAttemptError,
    WorkflowRunNotFoundError,
    WorkflowRunStoreError,
    in_owner_chain,
    owned_run,
    workflow_store_read_errors,
)

if TYPE_CHECKING:
    from mindroom.constants import RuntimePaths
    from mindroom.delegation.steering import SteeringChannel, SteeringReceipt
    from mindroom.tool_jobs.runtime import BackgroundJob, ToolJobRuntime
    from mindroom.tool_system.runtime_context import ToolExecutionContext, ToolRuntimeContext
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity
    from mindroom.workflow_runs.engine import WorkflowEngine
    from mindroom.workflow_runs.models import WorkflowNode, WorkflowRun
    from mindroom.workflow_runs.store import WorkflowRunStore

__all__ = ["steer_workflow"]

logger = get_logger(__name__)

_TURN_NOT_LIVE = "The workflow child turn is not live; nothing was queued."


async def steer_workflow(
    engine: WorkflowEngine,
    context: ToolRuntimeContext,
    run_id: str,
    node_id: str,
    message: str,
    *,
    inside: str | None,
) -> str:
    """Queue an update only for the caller's exact live workflow turn."""
    if len(message) > MAX_STEERING_CHARS:
        msg = f"Cannot steer: message exceeds {MAX_STEERING_CHARS} characters."
        raise WorkflowRunStoreError(msg)
    jobs = get_background_runtime(context.runtime_paths)
    if jobs is None:
        msg = "Workflow steering needs an active background job runtime; nothing was queued."
        raise WorkflowRunStoreError(msg)
    identity = context.execution_identity
    owner = replace(identity, thread_id=identity.resolved_thread_id)
    child = running_child_run()
    run = await asyncio.to_thread(
        _owned_steering_run,
        engine.store,
        context,
        run_id,
        owner,
        inside=inside,
        child_depth=child.child.depth if child else None,
    )
    node = await asyncio.to_thread(engine.store.node_by_id, run.run_id, node_id)
    if run.state not in LIVE_RUN_STATES or engine.closed or engine.is_stopping(run.run_id):
        raise WorkflowRunStoreError(_TURN_NOT_LIVE)
    authorized = engine.authorize(run)
    if authorized is None or isinstance(authorized, str):
        raise WorkflowRunStoreError(authorized or "The workflow grant is not available; nothing was queued.")
    job, channel = _live_steering_channel(jobs, run, node, owner, context.runtime_paths)
    assert node is not None
    receipt = _queue_workflow_steer(channel, run, message, owner, authorized)
    # Persist only the ordinal. An approval-paused turn can resume after a crash, but its notes never replay.
    try:
        await jobs.save_adapter(job.job_id, **{WORKFLOW_STEERING_SEQ_KEY: receipt.seq})
    except Exception:
        logger.exception("Could not save workflow steering sequence", job_id=job.job_id)
    # A queued update is not undone if the attempt ends or the log is unavailable.
    preview = " ".join(redact_sensitive_text(message).splitlines())
    if len(preview) > 160:
        preview = preview[:157] + "..."
    with suppress(SupersededAttemptError, *workflow_store_read_errors()):
        await asyncio.to_thread(
            engine.store.append_log,
            run.run_id,
            run.epoch,
            f"Steering queued for {node_id}: {preview}",
        )
    note = (
        "Delivery is at the next model request. Updates are queued in memory and do not survive a restart. "
        "This cannot retract an in-flight tool call or answer an open ask_user prompt. "
        "Undelivered updates are audited on orderly settlement or shutdown."
    )
    if receipt.child_status == "awaiting_approval":
        note += (
            ' The child is waiting for a human decision. Use workflow_write(action="cancel") to stop the run instead.'
        )
    return json.dumps(
        {
            "status": "queued",
            "run_id": run.run_id,
            "node_id": node_id,
            "generation": node.generation,
            "seq": receipt.seq,
            "pending_count": receipt.pending_count,
            "child_status": receipt.child_status,
            "note": note,
        },
    )


def _owned_steering_run(
    store: WorkflowRunStore,
    context: ToolRuntimeContext,
    run_id: str,
    owner: ToolExecutionIdentity,
    *,
    inside: str | None,
    child_depth: int | None,
) -> WorkflowRun:
    run = owned_run(store, run_id, agent_name=context.agent_name, requester_id=context.requester_id)
    saved = parse_tool_execution_identity_payload(run.execution_identity)
    if owner != replace(saved, thread_id=saved.resolved_thread_id) or in_owner_chain(store, inside, run.run_id):
        raise WorkflowRunNotFoundError(run_id)
    depth = child_depth if child_depth is not None else store.get_run(inside).depth if inside is not None else 0
    if depth != run.depth:
        raise WorkflowRunNotFoundError(run_id)
    return run


def _live_steering_channel(
    jobs: ToolJobRuntime,
    run: WorkflowRun,
    node: WorkflowNode | None,
    owner: ToolExecutionIdentity,
    paths: RuntimePaths,
) -> tuple[BackgroundJob, SteeringChannel]:
    if node is not None and not node.stale and node.kind == "session":
        msg = "Steer the session's active turn node, not the spawn session node."
        raise WorkflowRunStoreError(msg)
    if (
        node is None
        or node.stale
        or node.kind not in ("agent", "turn")
        or node.state not in (WorkflowNodeState.RUNNING, WorkflowNodeState.WAITING)
        or (handle := node.handle) is None
        or handle.kind != "job"
        or not (delegation_id := node.links.get("delegation_id"))
    ):
        raise WorkflowRunStoreError(_TURN_NOT_LIVE)
    job = jobs.retained_job(handle.ref)
    if (
        job is None
        or not is_workflow_node_job(job)
        or job.status not in ("running", "awaiting_approval")
        or (job.owner, job.depth) != (owner, run.depth)
    ):
        raise WorkflowRunStoreError(_TURN_NOT_LIVE)
    child = delegation_child(job)
    branch = (run.run_id, node.key, node.generation)
    if (child.workflow_branch, child.delegation_id) != (branch, delegation_id):
        raise WorkflowRunStoreError(_TURN_NOT_LIVE)
    channel = find_workflow_steering_channel(paths.storage_root, job.job_id, branch=branch, delegation_id=delegation_id)
    if channel is None or channel.child_agent_name != child.child_agent_name:
        raise WorkflowRunStoreError(_TURN_NOT_LIVE)
    return job, channel


def _queue_workflow_steer(
    channel: SteeringChannel,
    run: WorkflowRun,
    message: str,
    owner: ToolExecutionIdentity,
    context: ToolExecutionContext,
) -> SteeringReceipt:
    try:
        config = authorize_delegation(
            run.agent_name,
            channel.child_agent_name,
            message,
            config=context.current_config,
            runtime_paths=context.runtime_paths,
            execution_identity=owner,
            depth=run.depth,
            grant="workflow",
        )
    except DelegationPendingError as exc:
        raise WorkflowRunStoreError(str(exc)) from exc
    if isinstance(config, str):
        raise WorkflowRunStoreError(config)
    bindings = channel.storage_bindings
    if any(name not in config.agents for name in bindings) or bindings != freeze_delegation_storage(config, bindings):
        msg = "Subagent storage scope changed; nothing was queued."
        raise WorkflowRunStoreError(msg)
    result = channel.enqueue(message)
    if result == "closed":
        raise WorkflowRunStoreError(_TURN_NOT_LIVE)
    if result == "full":
        msg = f"Cannot steer: this turn already has {MAX_PENDING_STEERS} pending steering messages."
        raise WorkflowRunStoreError(msg)
    if result == "limit":
        msg = f"Cannot steer: this turn reached the limit of {MAX_TOTAL_STEERS_PER_TURN} steering messages."
        raise WorkflowRunStoreError(msg)
    return result
