"""One agent turn of a workflow run as a delegation job: launch, wait, settlement, schema retries, and prompts."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import time
from contextlib import nullcontext, suppress
from dataclasses import dataclass, field, replace
from functools import partial
from math import inf
from typing import TYPE_CHECKING, Literal, cast

from mindroom.ai import run_delegated_child_response
from mindroom.ai_policy import entity_ai_policy_scope
from mindroom.background_tasks import run_blocking_until_complete
from mindroom.budgets.limits import validate_max_cost_usd
from mindroom.budgets.pricing import model_prices
from mindroom.budgets.run_budget import BudgetLimit, lookup_workflow_budget_binding, run_cost_budget_scope
from mindroom.config.model_policy import ModelPolicyError
from mindroom.delegation.background import delegation_child
from mindroom.delegation.cost import SubagentCost, received_delegation_ids, stored_direct_runs, stored_receipts
from mindroom.delegation.execution import delegation_call_job
from mindroom.delegation.fork_policy import SessionForkError, fork_policy, validate_fork_policy
from mindroom.delegation.forking import save_fork_seed
from mindroom.delegation.lifecycle import (
    DelegationPendingError,
    NodeAdmissionRefusal,
    authorize_delegation,
    child_own_usage,
    child_terminal_answer,
    delegation_cost_limit,
    prepare_child_turn,
    reload_stopped_child_result,
    reported_context_peak,
)
from mindroom.delegation.policy import check_child_dispatch_policy
from mindroom.delegation.recovery import read_child_checkpoint, read_child_evidence
from mindroom.delegation.state import (
    CONTINUE_SUBAGENT,
    DELEGATION_VETOED_KEY,
    RESTART_INTERRUPTION_REASON,
    RUN_SUBAGENT,
    SPENT_RUNS_KEY,
    DelegationChild,
    SubagentPersona,
)
from mindroom.delegation.targets import DelegationTarget, lookup_follow_up_target, resolve_fresh_target
from mindroom.delegation.workers import (
    schedule_subagent_worker_retirement,
    subagent_sandbox_worker_key,
    validate_sandbox_target,
)
from mindroom.event_journal.tool_jobs import TERMINAL_STATUSES
from mindroom.llm.messages import is_own_model_message
from mindroom.llm.runs import RunStatus, labeled_partial, relabel_partial
from mindroom.llm.usage import Decoded, TokenCounts
from mindroom.logging_config import get_logger
from mindroom.redaction import redact_sensitive_text
from mindroom.run_metadata_keys import LEGACY_COST_ID
from mindroom.runtime_resolution import resolve_agent_runtime
from mindroom.script_runs.broker import ScriptRuntimeUnavailableError
from mindroom.session_storage.checkpoint import checkpoint_read_errors
from mindroom.tool_jobs.results import read_result_payload
from mindroom.tool_jobs.runtime import JobAccessError, JobUnavailableError, waited_for_approval
from mindroom.tool_system.runtime_context import DetachedToolRuntime, ToolRuntimeContext, tool_execution_scope
from mindroom.tool_system.tool_function import OUTPUT_PATH_ARGUMENT
from mindroom.tool_system.worker_routing import parse_tool_execution_identity_payload
from mindroom.usage.settlement import price_provider_calls
from mindroom.usage.turn import (
    TurnUsage,
    carry_provider_calls,
    merge_usage,
    predecessor_run_ids,
    project_turn_usage,
    turn_metrics_by_run,
)
from mindroom.workflow_constants import WORKFLOW_PEER_ACK_SEQS
from mindroom.workflow_runs.graph import redacted_title
from mindroom.workflow_runs.limits import budget_exceeded, run_usage
from mindroom.workflow_runs.models import (
    LIVE_NODE_STATES,
    RECHECK_SECONDS,
    DispatchHandle,
    WorkflowNode,
    WorkflowNodeState,
)
from mindroom.workflow_runs.replay import (
    NO_AGENTS,
    OWNER_NOT_READY,
    RUN_ENDED,
    TIMED_PREFIX,
    Outcome,
    fanout_branch,
    indeterminate,
    is_direct_agent,
    may_have_written,
    receipt,
    unless_proven,
)
from mindroom.workflow_runs.session_forks import (
    FORK_HISTORY,
    FORK_SEED,
    extend_fork_history,
    fork_cut,
    fork_seed_owner_links,
    pin_turn_history,
    prepare_session_turn,
    verify_fork_history,
)
from mindroom.workflow_runs.store import SupersededAttemptError, WorkflowRunStoreError
from mindroom.workflow_runs.structured import (
    SCHEMA_TURNS,
    SchemaError,
    check_schema,
    extract_json,
    schema_prompt,
    validation_error,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence
    from contextlib import AbstractContextManager

    from mindroom.budgets.run_budget import BudgetStatus, RunCostBudget
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.delegation.cost import DirectChildRun
    from mindroom.delegation.recovery import ChildToolEvidence
    from mindroom.llm.runs import RunRecord, ToolExecution
    from mindroom.tool_jobs.runtime import BackgroundJob, JobClaim, JobSpec, ToolJobRuntime
    from mindroom.tool_system.runtime_context import ToolExecutionContext
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity
    from mindroom.workflow_runs.engine import WorkflowEngine
    from mindroom.workflow_runs.models import NodeReceipt, WorkflowRun
    from mindroom.workflow_runs.store import UsageSummary, WorkflowRunStore

__all__ = [
    "AgentNodeError",
    "AgentRuntime",
    "BudgetCheckpoint",
    "accepted_skip",
    "await_child",
    "delegated_request",
    "dispatch_agent",
    "first_prompt",
    "launch_child",
    "load_follow_up_child",
    "node_prompt",
    "node_waits",
    "node_work_left",
    "register_fork",
    "schema_failure",
    "settle_agent",
    "skip_agent",
    "unreadable_turn_usage",
    "wait_for_agent",
    "works",
    "write_turn_usage",
]

logger = get_logger(__name__)

# The options of the SDK's `agent()` as the arguments of `run_subagent`, whose rules resolve them.
_RENAMED = {"prompt": "task", "agent": "agent_name", "system": "system_prompt", "output_path": OUTPUT_PATH_ARGUMENT}
_OPTIONS = frozenset(_RENAMED) | {
    "model",
    "tools",
    "skills",
    "knowledge",
    "profile",
    "minimal",
    "dedicated_worker",
    "resource_profile",
    "sandbox",
    "mount_dir",
    "mount_read_only",
    "max_cost_usd",
}
_NARROWING = frozenset({"tools", "skills", "knowledge"})
_STOPPED_JOB_STATUSES = frozenset({"cancel_requested", "cancelled", "denied"})
_NOT_READABLE_YET = "The agent of this call cannot be read yet. Try again in a moment."
_NARROWS_WITH_SYSTEM = "tools, skills and knowledge narrow a copy only together with system_prompt=."
_SCHEMA_WITH_OUTPUT_PATH = (
    "schema and output_path cannot be used together: return the value, then save it with "
    'tool("filesystem.write_file", path=..., content=json.dumps(value, indent=2)).'
)
_INTERRUPTED = "The agent was stopped before it started a tool call. A resume runs it again."
_NO_ANSWER = "The agent's turn left no record of how it ended."
_NODE_ENDED = "The call ended before its agent started."
_NAME_LABELS = (
    'name="{name}" only labels or addresses the node; it does not select an agent. '
    'Use agent_name="{name}" to run that agent.'
)
_CORRECTION = "Your answer did not match the schema: {error}. Reply with only the corrected fenced json block."
_SCHEMA_CUT_OFF = "the model's output limit cut off the answer"
_NO_MATCH = "Agent '{name}' did not return JSON matching the schema after {turns} attempts. Last error: {error}."
_BUDGET_SCHEMA_FAILURE = "The cost-limited agent's final answer did not match the requested schema."
_CORRECTING = "The agent of this call is correcting its answer. Try again in a moment."
_EARLIER_TURN = "cut:"
_TIMED_OUT = "The agent did not finish in time and was stopped."
_WORKFLOW_TIMED_OUT_KEY = "workflow_timed_out"
_WORKFLOW_SKIP_KEY = "workflow_skip"
_SKIP_LINKS = ("workflow_skip_id", "workflow_skip_attempt")
_SKIP_TARGET = "Skip needs a running standalone agent call inside parallel() or foreach()."
_SKIPPED = "The owner skipped this review."
_UNCERTAIN_SKIP = "The owner requested a skip, but the review may have run tools or its effects could not be verified."

# Ledger entries one agent turn adds: (ledger_key, attempt, usage_payload).
type _TurnUsage = list[tuple[int | str, int, dict[str, object]]]
type _PostedUsage = dict[int | str, dict[str, object]]


@dataclass(frozen=True, slots=True)
class _ChildOutcome:
    """A completed turn's answer, or the kind and diagnostic of a turn that ended without one."""

    kind: str
    text: str
    cause: str | None = None
    budget_stopped: bool = False
    stop_reason: str | None = None
    budget_status: BudgetStatus | None = None
    workflow_budget_stop: bool = False
    unstarted: bool = False
    history_pin: str = "null"


@dataclass(frozen=True, slots=True)
class _SettledUsage:
    """Durable usage entries and the receipt identities used only for live reconciliation."""

    entries: _TurnUsage
    receipts: dict[str, SubagentCost] = field(default_factory=dict)


def _keyed_receipts(receipts: SubagentCost, key: str) -> SubagentCost:
    """Give an anonymous legacy receipt a unique key for its turn."""
    if LEGACY_COST_ID not in receipts.receipts:
        return receipts
    known = receipts.receipts.copy()
    known[f"{key}:{LEGACY_COST_ID}"] = known.pop(LEGACY_COST_ID)
    return replace(receipts, receipts=known)


class AgentNodeError(Exception):
    """An agent turn that did not start: the refusal the script reads."""

    def __init__(self, message: str, *, stop_reason: str | None = None) -> None:
        super().__init__(message)
        self.stop_reason = stop_reason


@dataclass(frozen=True, slots=True)
class BudgetCheckpoint:
    """An unposted turn's own and received spend; its keys match the durable usage rows."""

    key: str
    child: DelegationChild
    own_usd: float | None
    unknown: bool
    receipts: SubagentCost
    own_posted: bool
    receipts_posted: bool
    retained_receipts_usd: float | None = None
    unreadable: bool | None = False

    def restore(self, budget: RunCostBudget, parent: str | None, scope: str | None) -> None:
        """Restore only charges absent from the durable spend floor."""
        budget.register_child(
            self.key,
            parent,
            self.child.max_cost_usd,
            workflow_branch=self.child.workflow_branch,
            cap_parent=scope,
        )
        if not self.own_posted:
            budget.record_spend(self.key, self.own_usd, is_child=True, unknown=self.unknown)
        if not self.receipts_posted:
            restore = partial(budget.restore_child_receipts, self.key, unknown=self.receipts.unknown)
            restore(self.receipts.receipts)
            if self.retained_receipts_usd is not None:
                restore({}, retained_fallback_usd=self.retained_receipts_usd)
        if self.unreadable is not None:
            budget.set_unreadable(self.key, self.unreadable)
        budget.unregister_child(self.key)  # A retained checkpoint is not an active fair-share branch.


@dataclass(frozen=True, slots=True)
class AgentRuntime:
    """What the engine runs agent turns on: the job runtime, and the live configuration to read their runs with."""

    jobs: ToolJobRuntime
    config: Config
    paths: RuntimePaths
    node_scope: Callable[[WorkflowRun, WorkflowNode], AbstractContextManager[None]] = lambda _run, _node: nullcontext()

    def owner_stopped(self, run: WorkflowRun) -> bool:
        """Fence work when the owning job was stopped before the engine processed its stop."""
        job = self.jobs.retained_job(run.job_id) if run.job_id is not None else None
        return job is not None and job.status in _STOPPED_JOB_STATUSES

    async def budget_checkpoints(self, node: WorkflowNode, summary: UsageSummary) -> list[BudgetCheckpoint] | None:
        """Read unposted spend from a retained job; None means unposted spend whose job is gone."""
        handle = node.handle
        if handle is None or handle.kind != "job":
            return []
        posted = summary.turn_keys.get((node.key, node.generation), set())
        job = self.jobs.retained_job(handle.ref)
        if job is None:
            if handle.dispatched and str(int(node.links.get("turn", 1))) not in posted:
                return None  # Like await_child, treat a lost dispatched turn as unknown.
            return []
        turns = _job_turns(job)
        checkpoints = []
        for saved in turns:
            final = saved is turns[-1]
            if final and job.adapter.get(DELEGATION_VETOED_KEY) is True:
                continue
            own_key, sub_key = _usage_turn_keys(node, saved, final=final)
            own_posted = str(own_key) in posted
            if own_posted and (
                sub_key in posted or (node.key, node.generation, str(own_key)) in summary.inclusive_turn_keys
            ):
                continue
            turn, evidence = await read_child_checkpoint(saved, self.config, self.paths, latest=final)
            record, unreadable = evidence.value, not evidence.complete
            # Only an approval pause can keep spending under its delegation ID after restart.
            key = turn.delegation_id if final and (turn.status == "paused" or waited_for_approval(job)) else turn.run_id
            retained_receipts_usd = None
            if record is None:
                unreadable = unreadable or not _never_started_without_record(turns, turn, job, final=final)
                own, unknown = turn.retained_own_cost(), True
                receipts = SubagentCost({}, unknown=True)
                retained_receipts_usd = turn.subagents_cost_usd
            else:
                _, own, unknown = child_own_usage(record, self.config)
                receipts = _keyed_receipts(SubagentCost.from_metadata(record.metadata), key)
                if unreadable:
                    own, unknown = turn.retained_own_cost(own), True
                    retained_receipts_usd = turn.subagents_cost_usd
            checkpoints.append(
                BudgetCheckpoint(
                    key,
                    turn,
                    own,
                    unknown,
                    receipts,
                    own_posted,
                    sub_key in posted,
                    retained_receipts_usd=retained_receipts_usd,
                    unreadable=unreadable,
                ),
            )
        return checkpoints


def delegated_request(arguments: dict[str, object]) -> dict[str, object]:
    """Return the arguments of a `run_subagent` call as the request of the `agent()` call they stand for."""
    names = {theirs: ours for ours, theirs in _RENAMED.items()}
    return {names.get(name, name): value for name, value in arguments.items()}


def schema_failure(request: dict[str, object]) -> str | None:
    """Return why *request*'s schema cannot be used, or None when it is valid or absent."""
    schema = request.get("schema")
    if schema is None:
        return None
    if request.get("output_path") is not None:
        # The file would hold each turn's answer before it is checked, and a call that wrote one is not run again.
        return _SCHEMA_WITH_OUTPUT_PATH
    try:
        check_schema(schema)
    except SchemaError as exc:
        return redact_sensitive_text(str(exc))
    return None


def first_prompt(node: WorkflowNode) -> str:
    """Return what the agent of *node* is sent first: its prompt, and with a schema the instruction to match it."""
    raw = node.request["prompt"] if "prompt" in node.request else node.request.get("message")
    prompt, schema = str(raw), node.request.get("schema")
    return prompt if schema is None else schema_prompt(prompt, schema)


def _turn_job_id(run: WorkflowRun, key: str, generation: int, turn: int) -> str:
    """Return the ID of the job one turn of one generation of a node runs as: the same for the same turn, always."""
    identity = [run.execution_identity, run.run_id, key, generation, turn]
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def works(runtime: AgentRuntime | None, job_id: str) -> bool:
    """Return whether the job still works in *runtime*."""
    job = None if runtime is None else runtime.jobs.retained_job(job_id)
    return job is not None and job.status not in TERMINAL_STATUSES


async def load_follow_up_child(
    context: ToolExecutionContext,
    run: WorkflowRun,
    subagent_id: str,
) -> DelegationChild | None:
    """Load the settled child for *subagent_id*; return None if its session is gone, raise AgentNodeError if refused."""
    owner = parse_tool_execution_identity_payload(run.execution_identity)
    lookup = await lookup_follow_up_target(
        {"subagent_id": subagent_id, "message": ""},
        owner=owner,
        config=context.current_config,
        runtime_paths=context.runtime_paths,
        depth=run.depth,
        workflow_run_id=run.run_id,
    )
    if lookup.target is not None:
        return lookup.target.previous_child
    if lookup.unavailable:
        return None
    raise AgentNodeError(lookup.refusal or "Follow-up subagent cannot be continued.")


def _validate_workflow_sandbox_turn(
    *,
    caller: str,
    target: DelegationTarget,
    previous: DelegationChild | None,
    correction: str | None,
    owner: ToolExecutionIdentity,
    config: Config,
    runtime_paths: RuntimePaths,
    depth: int,
) -> None:
    if owner.channel == "headless" and (target.dedicated_worker or target.resource_profile or target.sandbox):
        msg = "Headless workflow agents cannot use workers or sandboxes."
        raise AgentNodeError(msg)
    if (
        previous is not None
        and correction is not None
        and (previous.dedicated_worker, previous.worker_resource_profile, previous.worker_sandbox)
        != (target.dedicated_worker, target.resource_profile, target.sandbox)
    ):
        msg = "Workflow agent worker placement no longer matches its previous turn."
        raise AgentNodeError(msg)
    refusal = validate_sandbox_target(
        caller_name=caller,
        target=target,
        previous_child=previous,
        owner=owner,
        config=config,
        runtime_paths=runtime_paths,
        delegation_depth=depth,
    )
    if refusal is not None:
        raise AgentNodeError(refusal)


async def _retain_spawn_sandbox_cleanup(
    engine: WorkflowEngine,
    run_id: str,
    node: WorkflowNode,
    child: DelegationChild,
    context: ToolExecutionContext,
) -> None:
    if node.kind != "turn" or child.worker_sandbox is None:
        return
    worker_key = subagent_sandbox_worker_key(child, context.current_config, context.runtime_paths)
    if worker_key is None:
        return
    retire_paths = context.runtime_paths

    async def _retire_spawn_worker(
        paths: RuntimePaths = retire_paths,
        key: str = worker_key,
    ) -> None:
        schedule_subagent_worker_retirement(paths, key)

    await engine.retain_worker_cleanup(run_id, worker_key, _retire_spawn_worker)


def _node_persona_cap(run: WorkflowRun, owner: ToolExecutionIdentity) -> SubagentPersona | None:
    if not run.persona:
        return None
    cap = SubagentPersona.from_dict(run.persona)
    if owner.channel == "headless" and cap.tools is not None:
        # Headless nodes cannot call workflow, but an empty tool subset must remain a restriction.
        return replace(cap, tools=tuple(entry for entry in cap.tools if entry.partition(".")[0] != "workflow"))
    return cap


def _node_delegation_arguments(
    source: dict[str, object],
    correction_cap_usd: float | None,
    *,
    remaining_usd: float,
) -> tuple[dict[str, object], float | None]:
    arguments = {_RENAMED.get(name, name): value for name, value in source.items() if name in _OPTIONS}
    try:
        raw_cap = arguments.get("max_cost_usd") if correction_cap_usd is None else correction_cap_usd
        cap = delegation_cost_limit(raw_cap, remaining_usd=remaining_usd)
    except ValueError as exc:
        raise AgentNodeError(str(exc)) from exc
    return arguments, cap


async def _prepare_turn_child(
    context: ToolExecutionContext,
    run: WorkflowRun,
    node: WorkflowNode,
    owner: ToolExecutionIdentity,
    *,
    prompt: str,
    session: WorkflowNode | None,
    follow_up: DelegationChild | None,
    correction: str | None,
    correction_cap_usd: float | None,
    previous: DelegationChild | None,
    remaining_usd: float,
) -> tuple[DelegationChild, Config, str, dict[str, object]]:
    """Resolve and authorize a child under the workflow owner without starting a job."""
    config, paths, caller = context.current_config, context.runtime_paths, run.agent_name
    source = session.request if session is not None else node.request
    arguments, max_cost_usd = _node_delegation_arguments(source, correction_cap_usd, remaining_usd=remaining_usd)
    if session is not None:
        arguments["task"] = prompt
    if correction is None and follow_up is not None:
        call_args: dict[str, object] = {"subagent_id": follow_up.subagent_id, "message": prompt}
        if OUTPUT_PATH_ARGUMENT in arguments:
            call_args[OUTPUT_PATH_ARGUMENT] = arguments[OUTPUT_PATH_ARGUMENT]
        target = DelegationTarget(follow_up.child_agent_name, prompt, previous_child=follow_up)
        previous, tool_name = follow_up, CONTINUE_SUBAGENT
    else:
        cap = _node_persona_cap(run, owner)
        if cap is not None and arguments.get("agent_name") in (None, caller) and not arguments.get("profile"):
            # A copy of a narrowed agent is that agent again: its prompt, and at most what it was left with.
            arguments["system_prompt"] = arguments.get("system_prompt") or cap.system_prompt
        if not arguments.get("system_prompt") and _NARROWING & arguments.keys():
            # `run_subagent` reads a list without a prompt as nothing, which would hand the copy every tool.
            raise AgentNodeError(_NARROWS_WITH_SYSTEM)
        resolved = resolve_fresh_target(
            arguments,
            caller_name=caller,
            config=config,
            runtime_paths=paths,
            depth=run.depth,
            workspace_root=lambda: (
                resolve_agent_runtime(caller, config, paths, execution_identity=owner).workspace.root
            ),
            cap=cap,
        )
        if isinstance(resolved, str):
            raise AgentNodeError(resolved)
        target, tool_name, call_args = resolved, RUN_SUBAGENT, arguments
    try:
        authorized = authorize_delegation(
            caller,
            target.agent_name,
            node.label,
            config=config,
            runtime_paths=paths,
            execution_identity=owner,
            depth=run.depth,
            model=target.model,
            saved_model=previous.requested_model_name if previous is not None else None,
            grant="workflow",
        )
        if isinstance(authorized, str):
            raise AgentNodeError(authorized)
        _validate_workflow_sandbox_turn(
            caller=caller,
            target=target,
            previous=previous,
            correction=correction,
            owner=owner,
            config=authorized,
            runtime_paths=paths,
            depth=run.depth,
        )
        child = prepare_child_turn(
            caller,
            target.agent_name,
            node.label,
            owner=owner,
            config=authorized,
            runtime_paths=paths,
            depth=run.depth,
            budget_monitor=(
                context.budget_monitor if isinstance(context, ToolRuntimeContext) else context.authority.budget_monitor
            ),
            model=target.model if previous is None else None,
            agent_mode=target.agent_mode,
            previous=previous,
            persona=target.persona,
            dedicated_worker=target.dedicated_worker,
            worker_resource_profile=target.resource_profile,
            worker_sandbox=target.sandbox,
            max_cost_usd=max_cost_usd,
        )
    except DelegationPendingError as exc:
        raise ScriptRuntimeUnavailableError(str(exc)) from exc
    except ModelPolicyError as exc:
        raise AgentNodeError(str(exc)) from exc
    return child, authorized, tool_name, call_args


async def register_fork(
    engine: WorkflowEngine,
    run: WorkflowRun,
    node: WorkflowNode,
    parent: WorkflowNode,
    turns: list[WorkflowNode],
) -> WorkflowNode:
    """Resolve an authorized fresh target and pin the source's history without running a child."""
    context = engine.authorize(run)
    if context is None:
        raise ScriptRuntimeUnavailableError(OWNER_NOT_READY)
    if isinstance(context, str):
        raise AgentNodeError(context)
    options = {key: value for key, value in parent.request.items() if key in _OPTIONS and key != "output_path"}
    fork = replace(node, request=options | {"name": node.name})
    owner = parse_tool_execution_identity_payload(run.execution_identity)
    with entity_ai_policy_scope(context.current_config, run.agent_name), tool_execution_scope(context):
        child, config, _, _ = await _prepare_turn_child(
            context,
            run,
            fork,
            owner,
            prompt="Register a workflow session fork",
            session=fork,
            follow_up=None,
            correction=None,
            correction_cap_usd=None,
            previous=None,
            remaining_usd=inf,
        )
    cut = extend_fork_history(parent, turns, fork_policy(child, config))
    await verify_fork_history(child, config, context.runtime_paths, cut)
    return replace(fork, request=fork.request | {"model": child.requested_model_name, "fork": cut})


def _turn_job_spec(
    context: ToolExecutionContext,
    child: DelegationChild,
    config: Config,
    jobs: ToolJobRuntime,
    owner: ToolExecutionIdentity,
    job_id: str,
    prompt: str,
    tool_name: str,
    call_args: dict[str, object],
) -> JobSpec:
    orchestrator = context.orchestrator if isinstance(context, ToolRuntimeContext) else None
    run_child = (
        partial(
            run_delegated_child_response,
            correlation_id=context.correlation_id,
            tool_function_filter=context.tool_function_filter,
        )
        if isinstance(context, DetachedToolRuntime)
        else run_delegated_child_response
    )
    spec = delegation_call_job(
        child,
        job_id=job_id,
        runtime=jobs,
        owner=owner,
        parent_run_id=None,
        tool_name=tool_name,
        arguments=call_args,
        run_child=run_child,
        prompt=prompt,
        config=config,
        runtime_paths=context.runtime_paths,
        refresh_scheduler=None if orchestrator is None else orchestrator.knowledge_refresh_scheduler,
    )
    if isinstance(spec, str):
        raise AgentNodeError(spec)
    return spec


async def _owning_job(run: WorkflowRun, *, store: WorkflowRunStore, jobs: ToolJobRuntime) -> BackgroundJob | None:
    """Find the owning job, walking nested runs when needed."""
    current: WorkflowRun | None = run
    seen: set[str] = set()
    while current is not None and current.run_id not in seen:
        seen.add(current.run_id)
        for job_id in (current.job_id, current.origin_job_id):
            if job_id is not None and (job := jobs.retained_job(job_id)) is not None:
                return job
        if current.parent_run_id is None:
            break
        try:
            current = await asyncio.to_thread(store.get_run, current.parent_run_id)
        except ValueError:
            break
    return None


async def _admit_node_budget(
    engine: WorkflowEngine,
    run: WorkflowRun,
    node: WorkflowNode,
    *,
    is_correction: bool,
) -> tuple[RunCostBudget | None, str | None]:
    try:
        admission = await engine.admit_node_turn(
            run.run_id,
            node.key,
            node.generation,
            expected=run,
            new_node=node,
            is_correction=is_correction,
        )
    except DelegationPendingError as exc:
        raise ScriptRuntimeUnavailableError(str(exc)) from exc
    if isinstance(admission, NodeAdmissionRefusal):
        raise AgentNodeError(admission.reason, stop_reason="cost_limit" if admission.limit is not None else None)
    return admission.budget, admission.parent


async def _admit_workflow_child(
    child: DelegationChild,
    *,
    task: str,
    operation: Literal["start", "continue"],
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity,
) -> None:
    denial = await check_child_dispatch_policy(
        child,
        task=task,
        operation=operation,
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=execution_identity,
    )
    if denial is not None:
        raise AgentNodeError(denial)


async def launch_child(  # noqa: C901, PLR0915 - one ordered dispatch and authorization path
    engine: WorkflowEngine,
    run: WorkflowRun,
    node: WorkflowNode,
    epoch: int,
    *,
    timeout: float | None = None,  # noqa: ASYNC109 - seconds of work the turn gets, not a call deadline.
    turn: int = 1,
    correction: str | None = None,
    correction_cap_usd: float | None = None,
    made: bool = False,
    follow_up: DelegationChild | None = None,
    session: WorkflowNode | None = None,
    jobs: ToolJobRuntime | None = None,
) -> WorkflowNode:
    """Start the job of one agent turn of *run* in its owner's live context, and return the node with its handle.

    The one launch path: the target is resolved and authorized as a subagent's is, under the `workflow` grant, at
    the depth of the run's owner. Turn 1 logs the label-vs-agent notice when applicable. The node is saved with the
    handle of its job before the job is started, once, and the handle says so afterwards. The child's task is the
    node's label; the job is sent the whole prompt. A turn that may not start raises `AgentNodeError`; a refusal
    after the dispatch write can leave a saved, unstarted handle.

    A call with a `schema` is refused before anything starts when that is no JSON Schema, and its agent is told to
    answer with a value that matches. A further *turn* of the node continues the child of the turn before it with
    *correction*: it is authorized as the first was, and is a job and a ledger entry of its own. *made* says
    whether an earlier turn started a tool call, which the node keeps.
    """
    budget, cap_parent = await _admit_node_budget(engine, run, node, is_correction=correction is not None)
    context, runtime = engine.authorize(run), engine.agents()
    if context is None:
        raise ScriptRuntimeUnavailableError(OWNER_NOT_READY)
    if isinstance(context, str) or runtime is None:
        raise AgentNodeError(context if isinstance(context, str) else NO_AGENTS)
    store, job_runtime = engine.store, jobs or runtime.jobs
    session = session or (
        await asyncio.to_thread(store.get_node, run.run_id, node.session_key) if node.session_key else None
    )
    cut = None if session is None else fork_cut(session)
    source = session.request if session is not None else node.request
    raw_turn = node.request.get("turn", 1)
    first_turn = node.kind != "turn" or (isinstance(raw_turn, int) and not isinstance(raw_turn, bool) and raw_turn == 1)

    owner = parse_tool_execution_identity_payload(run.execution_identity)
    earlier = node.handle.ref if turn > 1 and node.handle is not None else None
    known = job_runtime.retained_job(earlier) if earlier is not None else None
    previous = None if known is None else delegation_child(known)
    # A further turn whose first child is no longer kept starts an agent that never saw the task.
    prompt = first_prompt(node) if correction is None else correction
    if correction is not None and previous is None:
        prompt = f"{first_prompt(node)}\n\n{correction}"
    source_kind, silent = None, False
    if isinstance(context, ToolRuntimeContext):
        owning = await _owning_job(run, store=store, jobs=job_runtime)
        if owning is not None and ((owning.source_kind, owning.silent) != (context.source_kind, context.silent)):
            context = replace(context, source_kind=owning.source_kind, silent=owning.silent)
        source_kind, silent = context.source_kind, context.silent

    job_id = _turn_job_id(run, node.key, node.generation, turn)
    with (
        run_cost_budget_scope(budget),
        entity_ai_policy_scope(context.current_config, run.agent_name),
        runtime.node_scope(run, node),
        tool_execution_scope(context),
    ):
        child, authorized, tool_name, call_args = await _prepare_turn_child(
            context,
            run,
            node,
            owner,
            prompt=prompt,
            session=session,
            follow_up=follow_up,
            correction=correction,
            correction_cap_usd=correction_cap_usd,
            previous=previous,
            remaining_usd=inf if budget is None else budget.remaining_for_child(cap_parent),
        )
        try:
            fork_links, seed = (
                await prepare_session_turn(
                    store,
                    node,
                    session,
                    child,
                    authorized,
                    context.runtime_paths,
                    attempt=run.attempt,
                    correction=correction is not None,
                )
                if session is not None
                else ({}, [])
            )
            if cut is not None:
                child.workflow_fork_policy = cut["policy"]
                validate_fork_policy(child, context.current_config)
        except SessionForkError as exc:
            raise AgentNodeError(str(exc)) from exc
        child.workflow_run_id, child.workflow_node_key, child.workflow_generation = (
            run.run_id,
            node.key,
            node.generation,
        )
        await _admit_workflow_child(
            child,
            task=prompt,
            operation="continue" if child.previous_delegation_id is not None else "start",
            config=authorized,
            runtime_paths=context.runtime_paths,
            execution_identity=owner,
        )
        if turn == 1 and first_turn and not source.get("agent") and node.name in context.current_config.agents:
            await asyncio.to_thread(store.append_log, run.run_id, epoch, _NAME_LABELS.format(name=node.name))

        child.node_timeout_seconds = timeout
        spec = _turn_job_spec(context, child, authorized, job_runtime, owner, job_id, prompt, tool_name, call_args)
        handle = DispatchHandle(
            "job",
            job_id,
            dispatched=False,
            work_until=None if timeout is None else time.time() + timeout,
        )
        links = {
            "job_id": job_id,
            "delegation_id": child.delegation_id,
            "subagent_id": child.subagent_id,
            # And what the call resolved to, which its arguments need not name.
            "agent": child.child_agent_name,
            "model": child.model_name,
            **fork_links,
            **({"turn": turn, "made": made} if turn > 1 else {}),
            **{
                key: node.links[key]
                for key in (*_SKIP_LINKS, FORK_HISTORY, FORK_SEED)
                if correction is not None and key in node.links
            },
        }
        node = replace(node, state=WorkflowNodeState.RUNNING, handle=handle, links=links)
        if (saved := await asyncio.to_thread(store.save_dispatched, node, epoch)) is None or (
            correction is not None and engine.is_stopping(run.run_id, epoch=epoch)
        ):
            # The node that waited for its place has an end by now: its run ended.
            raise AgentNodeError(_NODE_ENDED)
        node = saved
        try:
            if seed:
                await save_fork_seed(child, authorized, context.runtime_paths, seed)
            # In the owner's context, which the job's task keeps: the child runs in the run's conversation.
            _, claim = await job_runtime.start_spec(
                job_id,
                spec,
                owner=owner,
                depth=run.depth,
                source_kind=source_kind,
                silent=silent,
            )
        except (JobAccessError, SessionForkError) as exc:
            raise AgentNodeError(str(exc)) from exc
    await job_runtime.release_wait(job_id, claim)
    await _retain_spawn_sandbox_cleanup(engine, run.run_id, node, child, context)
    node = replace(node, handle=replace(handle, dispatched=True))
    await asyncio.to_thread(store.update_node, run.run_id, node.key, node.generation, epoch, handle=node.handle)
    if session is not None:
        session_links = {"subagent_id": child.subagent_id, "agent": child.child_agent_name, "model": child.model_name}
        await asyncio.to_thread(
            store.update_session_links,
            run.run_id,
            session.key,
            session.generation,
            epoch,
            session_links,
        )
    return node


async def skip_agent(
    engine: WorkflowEngine,
    run: WorkflowRun,
    node_id: str,
    *,
    op_id: str,
    reason: str,
    epoch: int,
) -> None:
    """Target one exact job under the run condition, letting the job owner arbitrate competing outcomes."""
    node = await run_blocking_until_complete(engine.store.node_by_id, run.run_id, node_id)
    runtime = engine.agents()
    if (
        node is None
        or node.stale
        or node.attempt != run.attempt
        or node.handle is None
        or node.handle.kind != "job"
        or not node.handle.dispatched
        or not is_direct_agent(node)
        or node.handle.ref != _turn_job_id(run, node.key, node.generation, 1)
        or runtime is None
        or runtime.jobs.retained_job(node.handle.ref) is None
    ):
        raise WorkflowRunStoreError(_SKIP_TARGET)
    if await run_blocking_until_complete(fanout_branch, node, engine.store.get_node) is None:
        raise WorkflowRunStoreError(_SKIP_TARGET)
    refusal = engine.live_control_refusal(run)

    async def admit(job: BackgroundJob) -> None:
        saved = job.adapter.get(_WORKFLOW_SKIP_KEY)
        if isinstance(saved, dict) and saved.get("id") == op_id:
            return  # The same delivery never retargets a later job or changes the saved reason.
        if (
            not await run_blocking_until_complete(engine.attempt_is_live, run)
            or run.epoch != epoch
            or run.finished_at is not None
            or engine.is_stopping(run.run_id, epoch=run.epoch)
        ):
            msg = "This workflow is no longer accepting live controls."
            raise WorkflowRunStoreError(msg)
        if detail := refusal():
            raise WorkflowRunStoreError(detail)
        if node.state is not WorkflowNodeState.RUNNING or job.status != "running":
            raise WorkflowRunStoreError(_SKIP_TARGET)
        launch = engine.launch_for(run)
        if launch is None or not launch.supports_skip_cut:
            msg = "This workflow's worker SDK does not support skipping a running reviewer."
            raise WorkflowRunStoreError(msg)

    owner = parse_tool_execution_identity_payload(run.execution_identity)
    await runtime.jobs.cancel(
        node.handle.ref,
        owner=owner,
        depth=run.depth,
        before_cancel=admit,
        adapter_patch={_WORKFLOW_SKIP_KEY: {"id": op_id, "reason": reason, "attempt": run.attempt}},
    )


async def await_child(
    run: WorkflowRun,
    node: WorkflowNode,
    runtime: AgentRuntime,
    *,
    on_waiting: Callable[[str | None, float | None], Awaitable[object]] | None,
) -> tuple[_ChildOutcome, _SettledUsage, JobClaim | None]:
    """Wait for the job of *node* to end; return its outcome, usage, and claim.

    The wait is on the saved job ID and starts nothing. *on_waiting* is told when the job starts to wait for a
    person's decision or changes what it waits for, and with None when it works again; waiting time is not the turn's.
    After the handle's working time runs out the job is cancelled, and the wait goes on until it has ended.
    Without *on_waiting* nothing is waited for: a job whose outcome is not this reader's to take now raises
    `ScriptRuntimeUnavailableError`.
    """
    assert node.handle is not None
    jobs, job_id = runtime.jobs, node.handle.ref
    owner = parse_tool_execution_identity_payload(run.execution_identity)
    wait = partial(jobs.wait, job_id, owner=owner, depth=run.depth)
    if jobs.retained_job(job_id) is None:
        # The one place where a handle without the mark proves something, since here the runtime can be read: a
        # job it never admitted did nothing. One it has since deleted may have done anything.
        if may_have_written(None if node.handle.dispatched else False):
            return (
                _ChildOutcome("indeterminate", "The agent's job record is no longer retained."),
                _SettledUsage(unreadable_turn_usage(node)),
                None,
            )
        return _ChildOutcome("interrupted", _INTERRUPTED, unstarted=True), _SettledUsage([]), None
    # What the turn has left of its working time, as the node's handle says: an earlier wait may have used some.
    handle, loop = node.handle, asyncio.get_running_loop()
    # The reason an earlier waiter showed, which this one must see change or end.
    waiting_reason = (node.waiting_on or "approval") if node.state is WorkflowNodeState.WAITING else None
    left = handle.work_left if waiting_reason is not None else _work_left(handle)
    while True:
        since = loop.time()
        waiting = waiting_reason is not None
        try:
            waited = (
                await wait(
                    approval_timeout=None if waiting else 0,
                    work_timeout=0 if waiting else left,
                    while_waiting_on=waiting_reason,
                )
                if on_waiting is not None
                else await wait(timeout=0)
            )
        except JobAccessError as exc:
            # A read that is denied says nothing of what the turn did, so its call is not one to run again: the
            # runtime holds the job, which may have started before its handle got the mark that it was handed over.
            return _ChildOutcome("indeterminate", str(exc)), _SettledUsage(unreadable_turn_usage(node)), None
        job, claim = waited.job, waited.claim
        if left is not None and not waiting:
            left -= loop.time() - since
        if job.status in TERMINAL_STATUSES and claim is not None:
            # The outcome is this wait's to read, by the access of now: that it was read before grants nothing, and
            # a job that ended while its requester's access is unresolved is nobody's yet.
            break
        if on_waiting is None:
            raise ScriptRuntimeUnavailableError(_NOT_READABLE_YET)
        reason = (
            jobs.waiting_on(job_id) or ("user" if job.adapter.get("wait") == "user" else "approval")
            if job.status == "awaiting_approval"
            else None
        )
        if reason != waiting_reason:
            waiting_reason = reason
            await on_waiting(reason, left)
        elif not waiting and left is not None and left <= 0 and job.status not in TERMINAL_STATUSES:
            # Ask once, also retrying a stalled cancellation drain without relabeling an earlier Stop.
            left = None
            await jobs.request_cancel(job_id, adapter_patch={_WORKFLOW_TIMED_OUT_KEY: True})
        else:
            # The job cannot be read yet, or its live wait is not established at startup.
            await asyncio.sleep(RECHECK_SECONDS)
    return await _read_claimed_job(job, claim, runtime, run, node)


async def _read_claimed_job(
    job: BackgroundJob,
    claim: JobClaim,
    runtime: AgentRuntime,
    run: WorkflowRun,
    node: WorkflowNode,
) -> tuple[_ChildOutcome, _SettledUsage, JobClaim | None]:
    """Read the claimed outcome, keeping its subtotal but not its claim when storage is unreadable."""
    try:
        outcome, usage = await _job_outcome(job, runtime, run, node)
    except BaseException as exc:
        # A failed read does not acknowledge the outcome. The authorized job snapshot can still price a lower bound.
        await runtime.jobs.release_wait(job.job_id, claim)
        if isinstance(exc, checkpoint_read_errors()):
            logger.exception("workflow_agent_outcome_unreadable", run_id=node.run_id, key=node.key)
            usage = _SettledUsage(
                unreadable_turn_usage(node, child=delegation_child(job), attempt=_final_attempt(job, run, node)),
            )
            if job.status in ("cancelled", "failed") and job.adapter.get(_WORKFLOW_TIMED_OUT_KEY) is True:
                failure = job.result if job.status == "failed" else None
                diagnostic = "\n\n".join(part for part in (failure, str(exc)) if part)
                return _timed_out_indeterminate(diagnostic), usage, None
            return _ChildOutcome("indeterminate", str(exc)), usage, None
        raise
    return outcome, usage, claim


def unreadable_turn_usage(
    node: WorkflowNode,
    *,
    child: DelegationChild | None = None,
    attempt: int | None = None,
    unreadable: bool = True,
) -> _TurnUsage:
    """Keep what is known about dispatched work, using the same own and receipt keys as a readable turn."""
    attempt = node.attempt if attempt is None else attempt
    own = None if child is None else child.retained_own_cost()
    entry: dict[str, object] = {"cost_usd": own, "cost_unknown": True, "cost_unreadable": unreadable}
    if own is not None:
        entry["provider_calls"] = []  # Own spend only; the unavailable record supplies no call details.
    usage: _TurnUsage = [(int(node.links.get("turn", 1)), attempt, entry)]
    if child is not None and child.subagents_cost_usd is not None:
        _, sub_key = _usage_turn_keys(node, child, final=True)
        usage.append((sub_key, attempt, {"cost_usd": child.subagents_cost_usd}))
    return usage


async def write_turn_usage(store: WorkflowRunStore, node: WorkflowNode, epoch: int, usage: _TurnUsage) -> _PostedUsage:
    """Return newly posted usage; the recovery floor may already include earlier postings."""
    add = partial(store.add_usage, node.run_id, node.key, node.generation, epoch=epoch)
    posted = {}
    for turn, attempt, entry in usage:
        receipt_for = int(node.links.get("turn", 1)) if str(turn).startswith("sub:") else None
        if await asyncio.to_thread(add, turn, attempt, entry, receipt_for=receipt_for):
            posted[turn] = entry
    return posted


def _job_turns(job: BackgroundJob) -> list[DelegationChild]:
    child = delegation_child(job)
    return [
        *(
            replace(child, run_id=run_id, cost_usd=None, subagents_cost_usd=None)
            for run_id in job.adapter.get(SPENT_RUNS_KEY, ())
        ),
        child,
    ]


def _never_started_without_record(
    turns: Sequence[DelegationChild],
    turn: DelegationChild,
    job: BackgroundJob,
    *,
    final: bool,
) -> bool:
    # A fresh turn saves its locator before any model call can run.
    unspent = turn.cost_usd is None and turn.subagents_cost_usd is None
    can_be_unstarted = job.status in {"pending", "running", "failed", "cancelled"}
    return final and len(turns) == 1 and not turn.record_locator and unspent and can_be_unstarted


def _usage_turn_keys(node: WorkflowNode, child: DelegationChild, *, final: bool) -> tuple[int | str, str]:
    if final:
        return int(node.links.get("turn", 1)), f"sub:{child.delegation_id}"
    return f"{_EARLIER_TURN}{child.run_id}", f"{_EARLIER_TURN}sub:{child.run_id}"


def _final_attempt(job: BackgroundJob, reading: WorkflowRun, node: WorkflowNode) -> int:
    return reading.attempt if job.adapter.get(SPENT_RUNS_KEY) else node.attempt


def _timed_out_indeterminate(diagnostic: str) -> _ChildOutcome:
    text = f"{_TIMED_OUT}\n\n{diagnostic}" if diagnostic else _TIMED_OUT
    return _ChildOutcome("indeterminate", text, cause="timeout")


async def _job_result(job: BackgroundJob, jobs: ToolJobRuntime) -> str | None:
    """Read the complete failure or cancellation, deferring to the run if only a truncated summary remains."""
    if job.status not in ("failed", "cancelled") or not job.summary_truncated:
        return job.result
    if job.has_result_payload:
        with suppress(JobUnavailableError, OSError, ValueError, sqlite3.OperationalError):
            payload = await read_result_payload(jobs, job)
            if isinstance(payload.value, str):
                return payload.value
    return None


def _deadline_outcome(
    job: BackgroundJob,
    text: str,
    *,
    stopped: str | None,
    could_have_written: bool,
    record: RunRecord | None,
) -> _ChildOutcome | None:
    if stopped or job.adapter.get(_WORKFLOW_TIMED_OUT_KEY) is not True:
        return None
    if job.status == "cancelled":
        kind = "indeterminate" if could_have_written else "timeout"
        # The cancellation settlement can still see streamed text that was omitted from replay history.
        text = relabel_partial(text, _TIMED_OUT) or (
            record.unfinished_handoff(_TIMED_OUT) if record is not None else _TIMED_OUT
        )
        return _ChildOutcome(kind, text, cause="timeout")
    if job.status == "failed" and could_have_written:
        return _timed_out_indeterminate(text)
    return None


async def _job_outcome(  # noqa: C901 - one settlement across current and cut-short turns
    job: BackgroundJob,
    runtime: AgentRuntime,
    reading: WorkflowRun,
    node: WorkflowNode,
) -> tuple[_ChildOutcome, _SettledUsage]:
    """Read a job's answer and usage separately from received descendants' costs."""
    turns = _job_turns(job)
    child = turns[-1]
    final_attempt = _final_attempt(job, reading, node)
    tool_evidence: ChildToolEvidence = {}
    vetoed = job.adapter.get(DELEGATION_VETOED_KEY) is True
    records: list[Decoded[RunRecord | None]] = [
        Decoded(None)
        if turn is child and vetoed
        else await read_child_evidence(
            turn,
            runtime.config,
            runtime.paths,
            tool_evidence=tool_evidence,
        )
        for turn in turns
    ]
    record = records[-1].value
    usage: _TurnUsage = []
    receipts: dict[str, SubagentCost] = {}
    for turn, evidence in zip(turns, records, strict=True):
        rec = evidence.value
        is_final = turn is child
        # A continued job charges a cut-short turn to the preceding attempt.
        attempt = final_attempt if is_final else final_attempt - 1
        key, sub_key = _usage_turn_keys(node, turn, final=is_final)
        if rec is None:
            if not is_final:
                unavailable: dict[str, object] = {
                    "cost_usd": None,
                    "cost_unknown": True,
                    "cost_unreadable": True,
                    "mutation_unknown": True,
                }
                usage.append((key, attempt, unavailable))
            elif not vetoed:
                never_started = _never_started_without_record(turns, child, job, final=True)
                usage.extend(unreadable_turn_usage(node, child=child, attempt=attempt, unreadable=not never_started))
            continue
        own = project_turn_usage(rec, runtime.config, scope="turn")
        predecessors = predecessor_run_ids(rec.metadata)
        usage_unreadable = not evidence.complete
        tools = {run_id: tool_evidence.get(run_id, []) for run_id in (rec.run_id, *predecessors)}
        worked = any(tools.values()) or _did_model_work(rec, own)
        if usage_unreadable or worked or (is_final and job.status == "completed"):
            entry = await _spent(
                rec,
                own,
                runtime,
                reading.run_id,
                node_name=redacted_title(node.name or node.key),
                evidence=tools,
                cost_unknown=(is_final and child.subagents_cost_unknown) or usage_unreadable,
            )
            if usage_unreadable:
                entry["cost_unreadable"] = True
                if is_final:
                    entry["cost_usd"] = child.retained_own_cost(cast("float | None", entry["cost_usd"]))
            # Approval resumes share a record; restart continuations have their own step counts.
            if rec.model_calls is not None:
                entry["steps"] = rec.model_calls
            if (peak := reported_context_peak(rec)) is not None:
                entry["ctx_peak_tokens"] = peak
            usage.append((key, attempt, entry))
        receipts[sub_key] = SubagentCost.from_metadata(rec.metadata)
        theirs = child.subagents_cost_usd if is_final else receipts[sub_key].usd
        if theirs is not None:
            # An entry of its own: a turn without a price keeps what its subagents are known to have cost.
            usage.append((sub_key, attempt, {"cost_usd": theirs}))
        if is_final and child.subagents_cost_unknown:
            # A subagent turn it received whose cost nobody knows makes the sum a lower bound, as an unpriced turn
            # does. A delegation that was refused ran no turn, and changes nothing.
            usage.append((f"sub:{child.delegation_id}:unpriced", attempt, {"cost_usd": None, "cost_unknown": True}))
    unread = any(evidence.value is None for evidence in records[:-1]) or (
        record is None and job.status == "interrupted"
    )
    result = await _job_result(job, runtime.jobs)
    outcome = _read_child_end(job, node, child, record, tool_evidence, unread=unread, result=result)
    outcome = _skip_outcome(job, outcome, turns, records)
    if child.budget_stopped:
        outcome = replace(
            outcome,
            budget_stopped=True,
            budget_status=child.budget_status,
            workflow_budget_stop=record is not None and record.child_workflow_budget_stop,
        )
    return replace(
        outcome,
        history_pin=(
            await asyncio.to_thread(pin_turn_history, node, child, records, runtime.config, runtime.paths)
            if node.kind == "turn"
            else "null"
        ),
        unstarted=outcome.kind == "interrupted"
        and not any(tool_evidence.values())
        and _complete_without_peer_acks(records),
    ), _SettledUsage(usage, receipts)


def _complete_without_peer_acks(records: Sequence[Decoded[RunRecord | None]]) -> bool:
    return all(
        entry.complete and entry.value is not None and not (entry.value.metadata or {}).get(WORKFLOW_PEER_ACK_SEQS)
        for entry in records
    )


def _skip_outcome(
    job: BackgroundJob,
    outcome: _ChildOutcome,
    turns: Sequence[DelegationChild],
    records: Sequence[Decoded[RunRecord | None]],
) -> _ChildOutcome:
    """Classify only the outcome of the job whose cancellation won the owner's request."""
    if job.adapter.get(_WORKFLOW_SKIP_KEY) is None or outcome.kind not in {"cancelled", "failed"}:
        return outcome
    child, record = turns[-1], records[-1].value
    if (
        child.budget_stopped
        or job.adapter.get(DELEGATION_VETOED_KEY) is True
        or outcome.stop_reason not in (None, "cancelled")
        or (record is not None and reload_stopped_child_result(child, record))
    ):
        return outcome
    # _read_child_end already ruled out started writes, including tool evidence from predecessors.
    # The job retains all of its continued turns; a predecessor not covered by those checkpoints is unknown.
    observed = {entry.value.run_id for entry in records if entry.value is not None}
    clean = (
        _never_started_without_record(turns, child, job, final=True)
        if record is None
        else _complete_without_peer_acks(records)
        and all(predecessor_run_ids(entry.value.metadata) <= observed for entry in records if entry.value is not None)
    )
    if not clean:
        return _ChildOutcome("indeterminate", _with_partial(_UNCERTAIN_SKIP, outcome.text))
    if outcome.kind == "cancelled":
        return _ChildOutcome("skipped", _SKIPPED)
    return outcome


def _read_child_end(
    job: BackgroundJob,
    node: WorkflowNode,
    child: DelegationChild,
    record: RunRecord | None,
    tool_evidence: ChildToolEvidence,
    *,
    unread: bool,
    result: str | None,
) -> _ChildOutcome:
    stopped = reload_stopped_child_result(child, record) if record is not None else None
    if job.status == "completed" and not stopped:
        if record is None:
            return _ChildOutcome("indeterminate", _NO_ANSWER)
        if (answer := child_terminal_answer(record)) is not None:
            return _ChildOutcome("completed", answer)
    reason = child.runtime_facts.get("stop_reason")
    if not isinstance(reason, str):
        reason = record.loop_stop_reason if record is not None else None
    if job.status in ("failed", "cancelled") and result and not stopped:
        text = result
    else:
        text = (record.unfinished_handoff(stopped) if record is not None else job.result) or _NO_ANSWER
    # An unread run may have written; a call still waiting for approval has not started.
    made = any(_started_mutating_tool(tool) for tools in tool_evidence.values() for tool in tools)
    could_have_written = may_have_written(None if unread else made)
    deadline = _deadline_outcome(
        job,
        text,
        stopped=stopped,
        could_have_written=could_have_written or bool(node.links.get("made")),
        record=record,
    )
    if deadline is not None:
        return deadline
    kind = "failed" if job.status == "completed" and not stopped else job.status
    if (
        kind == "failed"
        and not stopped
        and not unread
        and "schema" in node.request
        and record is not None
        and (record.loop_stop_reason or reason) == "output_limit"
        and record.status is RunStatus.completed
        and record.error is None
    ):
        # The model cutoff still applies if the displayed runtime reason is the budget stop.
        # Corrections and terminal failures both retain evidence of any settled writes.
        kind = "output_limit"
    if could_have_written and kind != "output_limit":
        # The delegation's restart advice does not apply once the workflow node is settled.
        diagnostic = (
            "The agent's turn was interrupted by a runtime restart or shutdown."
            if job.status == "interrupted"
            else text
        )
        return _ChildOutcome("indeterminate", diagnostic, stop_reason=reason)
    if kind in ("cancelled", "failed", "output_limit"):
        return _ChildOutcome(kind, text, stop_reason=reason)
    return _ChildOutcome("interrupted", _INTERRUPTED)


def _did_model_work(run: RunRecord, own: TurnUsage) -> bool:
    """Return whether the run shows model work beyond its tool evidence."""
    if (own.metrics is not None and (own.metrics.reported or own.metrics.details)) or run.content or own.provider_calls:
        return True
    return any(is_own_model_message(message) or message.meta.cut_off_text is not None for message in run.messages)


async def _received_runs(
    run: RunRecord,
    runtime: AgentRuntime,
    seen: set[str],
    tool_evidence: ChildToolEvidence,
) -> list[RunRecord]:
    """Read descendants whose results a turn received, not jobs it merely started."""
    received = received_delegation_ids(run.metadata) | stored_receipts(run.metadata).keys()
    children: list[DelegationChild | DirectChildRun] = []
    for job in await runtime.jobs.delegation_jobs(tuple(received)):
        children.extend(_job_turns(job))
    children.extend(stored_direct_runs(run.metadata).values())
    records = []
    for child in children:
        try:
            run_id = child.run_id if isinstance(child, DelegationChild) else child["run_id"]
            if run_id not in seen:
                seen.add(run_id)
                evidence = await read_child_evidence(
                    child,
                    runtime.config,
                    runtime.paths,
                    tool_evidence=tool_evidence,
                )
                record = evidence.value
                if record is not None:
                    records.append(record)
                    records.extend(await _received_runs(record, runtime, seen, tool_evidence))
        except Exception:
            # Missing descendant telemetry must not prevent the node from settling.
            logger.exception("workflow_child_evidence_unavailable", parent_run_id=run.run_id)
    return records


async def _spent(
    run: RunRecord,
    own: TurnUsage,
    runtime: AgentRuntime,
    workflow: str,
    *,
    node_name: str | None,
    evidence: ChildToolEvidence,
    cost_unknown: bool = False,
) -> dict[str, object]:
    """Keep content-free evidence separately from the charges already attributed to the child turns."""
    own_tokens = tokens = own.metrics.tokens if own.metrics is not None else TokenCounts()
    tool_evidence = evidence.copy()
    # Evidence is keyed by run; each execution in a run counts even if its provider reused the call ID.
    own_tools = [tool for tools in tool_evidence.values() for tool in tools]
    children = []
    try:
        children = await _received_runs(run, runtime, {run.run_id}, tool_evidence)
    except Exception:
        logger.exception("workflow_child_evidence_unavailable", parent_run_id=run.run_id)
    prior_views = []
    for child in children:
        prior = turn_metrics_by_run(child)
        # Legacy sums have no attempt ID and cannot be matched to another child's usage.
        if legacy := prior.pop(LEGACY_COST_ID, None):
            tokens += legacy.tokens
        prior_views.append(prior)
    for metrics in merge_usage(*prior_views).values():
        tokens += metrics.tokens
    tools = [tool for tools in tool_evidence.values() for tool in tools]
    child_evidence = tuple(map(carry_provider_calls, children))
    child_calls, children_unknown = price_provider_calls(
        (call for decoded in child_evidence for call in decoded.value),
        model_prices(runtime.config),
    )
    children_unknown |= any(not decoded.complete for decoded in child_evidence)
    cost = own.ledger_cost_usd
    unknown = (cost is None, cost_unknown, own.cost_unknown, children_unknown)
    return {
        "input_tokens": own_tokens.input_tokens,
        "output_tokens": own_tokens.output_tokens,
        "tool_calls": len(own_tools),
        "mutating_tool_calls": sum(_started_mutating_tool(tool) for tool in own_tools),
        "cost_usd": cost,
        "cost_unknown": any(unknown) or bool(received_delegation_ids(run.metadata)),
        "tokens": tokens.to_dict(),
        "tools": len(tools),
        "tool_errors": sum(tool.is_error is True for tool in tools),
        "provider_calls": [
            replace(
                call,
                workflow_run_id=call.workflow_run_id or workflow,
                node_name=node_name if is_own else call.node_name,
            ).to_dict()
            for is_own, calls in ((True, own.provider_calls), (False, child_calls))
            for call in calls
        ],
    }


def _started_mutating_tool(tool: ToolExecution) -> bool:
    """Return whether a write had started, rather than still waiting for a decision when the turn paused or ended."""
    awaiting_approval = not tool.confirmed and (tool.is_paused or tool.result == RESTART_INTERRUPTION_REASON)
    return not tool.read_only and not (tool.never_started or awaiting_approval)


def _with_partial(message: str, partial_diagnostic: str | None) -> str:
    return f"{message}\n\n{partial_diagnostic}" if partial_diagnostic else message


def _schema_failure(node: WorkflowNode, made: bool, said: str, partial_diagnostic: str | None) -> Outcome:
    said = _with_partial(said, partial_diagnostic)
    return unless_proven(node, made, (WorkflowNodeState.FAILED, None, {"kind": "schema", "message": said}), said)


def _answer_outcome(
    node: WorkflowNode,
    text: str | None,
    *,
    last: bool,
    made: bool,
    stopping: bool,
    budget_stopped: bool,
    partial_diagnostic: str | None = None,
) -> Outcome | str:
    """Return how an agent's call ends on its answer, or what a further turn tells an agent that missed its schema.

    The answer is the call's result, or with a schema the value in it when that matches. A cut-off structured
    answer has no text to validate. A run that is ending starts no further turn, and after the *last* turn or
    a budget stop the call fails with kind `schema`. A failed call is not replayed when a turn *made* a tool call.
    """
    if "schema" not in node.request:
        assert text is not None
        return WorkflowNodeState.COMPLETED, text, None
    value = None
    try:
        value = extract_json(text) if text is not None else None
    except SchemaError as exc:
        wrong: str | None = str(exc)
    else:
        try:
            wrong = _SCHEMA_CUT_OFF if text is None else validation_error(value, node.request["schema"])
        except SchemaError as exc:
            # The schema itself cannot be applied, which no further turn changes.
            message = redact_sensitive_text(str(exc))
            broken: Outcome = WorkflowNodeState.FAILED, None, {"kind": "schema", "message": message}
            return unless_proven(node, made, broken, message)
    if wrong is None:
        return WorkflowNodeState.COMPLETED, value, None
    if stopping:
        ended: Outcome = WorkflowNodeState.CANCELLED, None, {"kind": "cancelled", "message": RUN_ENDED}
        return unless_proven(node, made, ended)
    wrong = redact_sensitive_text(wrong)
    if last:
        said = _NO_MATCH.format(name=node.name or node.label, turns=SCHEMA_TURNS, error=wrong)
    elif budget_stopped:
        said = _BUDGET_SCHEMA_FAILURE
    else:
        return _CORRECTION.format(error=wrong)
    return _schema_failure(node, made, labeled_partial(said, text or ""), partial_diagnostic)


def _turn_outcome(
    node: WorkflowNode,
    outcome: _ChildOutcome,
    *,
    last: bool,
    made: bool,
    stopping: bool,
) -> Outcome | str:
    """Return how an agent's call ends on the end of one of its turns, or what a further turn tells the agent.

    A turn that did not complete ends the call unless it can correct a cut-off structured answer. Whatever
    ended it proves nothing of a tool call that an earlier turn made, so such a call is not run again unasked.
    """
    kind, text = outcome.kind, outcome.text
    if kind in ("completed", "output_limit"):
        return _answer_outcome(
            node,
            text if kind == "completed" else None,
            last=last,
            made=made,
            stopping=stopping,
            budget_stopped=outcome.budget_stopped,
            partial_diagnostic=text if kind == "output_limit" else None,
        )
    if kind == "indeterminate" or node.links.get("made") or (kind == "skipped" and made):
        if kind == "interrupted":
            # Only the correction turn didn't start a tool call; the earlier turn may already have written.
            return indeterminate(node)
        cause = "timeout" if kind == "timeout" else outcome.cause
        return indeterminate(node, text or None, cause=cause)
    state = WorkflowNodeState.CANCELLED if kind == "cancelled" else WorkflowNodeState.FAILED
    return state, None, {"kind": kind, "message": text}


async def dispatch_agent(
    engine: WorkflowEngine,
    run: WorkflowRun,
    node: WorkflowNode,
    *,
    timeout: float | None,  # noqa: ASYNC109 - seconds of work the turn gets, not a call deadline.
    follow_up: DelegationChild | None = None,
    session: WorkflowNode | None = None,
) -> NodeReceipt:
    """Start the job of an agent node and wait for it as the engine's own task; a refusal is the node's end.

    The turn starts in the live context of the run's owner, as an attempt does. While that cannot be answered
    the request fails as a transport error does, which the script's SDK repeats, and an already-saved queued
    node is tried again.
    """
    try:
        node = await launch_child(
            engine,
            run,
            node,
            run.epoch,
            timeout=timeout,
            follow_up=follow_up,
            session=session,
        )
    except AgentNodeError as exc:
        # Nothing ran. The node is saved already when the job runtime refused the job it names.
        links = {"stop_reason": exc.stop_reason} if exc.stop_reason else None
        return await engine.refuse_dispatch(node, run.epoch, {"kind": "refused", "message": str(exc)}, links=links)
    except BaseException:
        # The start failed in some other way, or the request was cancelled. A node that names its job already
        # is settled from that job, which ran nothing if it never started; the request itself fails, and the
        # script's SDK sends it again.
        saved = await run_blocking_until_complete(engine.store.get_node, run.run_id, node.key)
        if saved is not None and saved.generation == node.generation and saved.handle is not None:
            wait_for_agent(engine, run, saved, run.epoch)
        raise
    wait_for_agent(engine, run, node, run.epoch)
    await engine.restate(run.run_id)
    return receipt(node)


def wait_for_agent(engine: WorkflowEngine, run: WorkflowRun, node: WorkflowNode, epoch: int) -> None:
    """Start the engine's wait for the job of an agent node, in place of an earlier attempt's wait for it.

    The wait for a turn with a timeout is not stopped with its attempt (`end_run`), so somebody stops the turn
    on time between two attempts as well. What it reads then it cannot save, and leaves to the next wait.
    """
    assert node.handle is not None
    if engine.closed:
        # A closed engine starts nothing: the job stays as it is, for the next start to continue or to read.
        return
    name = f"{TIMED_PREFIX}{node.handle.ref}"
    tasks = engine._runs[run.run_id].tasks if run.run_id in engine._runs else ()
    for stale in [task for task in tasks if task.get_name() == name]:
        stale.cancel()
    # An agent that an earlier attempt started holds a place (including while waiting on approval), over the limit if it must.
    engine.places_for(run).working.add(node.key)
    task = engine.spawn(run.run_id, _run_agent_node(engine, run, node, epoch))
    if node.handle.work_until is not None or node.handle.work_left is not None:
        task.set_name(name)


async def _run_agent_node(engine: WorkflowEngine, run: WorkflowRun, node: WorkflowNode, epoch: int) -> None:
    """Wait for the job of an agent node and settle the node as its turn ended, then wake the run's waiters."""
    try:
        await settle_agent(engine, run, node, epoch)
        await engine.release_slot(node.run_id, node.key, epoch)
    except BaseException:
        engine.drop_slot(node.run_id, node.key, epoch=epoch)
        raise


async def settle_agent(
    engine: WorkflowEngine,
    run: WorkflowRun,
    node: WorkflowNode,
    epoch: int,
    *,
    block: bool = True,
) -> None:
    """Settle an agent node from its job, once that has ended, for the attempt that began with *epoch*.

    The turn's usage and its answer are saved before the job's outcome is acknowledged, so a primary that dies
    in between reads the same job again. A run that moved on meanwhile reads the job itself. Without *block*,
    for a caller that holds the run's lock, a job that cannot be read now raises `ScriptRuntimeUnavailableError`.

    An answer that does not match the call's schema starts a further turn of the same agent, which is waited
    for here, unless the run is ending or the turn was the last the agent gets.
    """
    while (further := await _settle_turn(engine, run, node, epoch, block=block)) is not None:
        node = further
        if not block:
            # The further turn runs now: its end is the next reader's.
            raise ScriptRuntimeUnavailableError(_CORRECTING)
        task, timed = asyncio.current_task(), f"{TIMED_PREFIX}{cast('DispatchHandle', node.handle).ref}"
        if task is not None and task.get_name().startswith(TIMED_PREFIX):
            # The wait is found by the job it waits for, by the attempt that takes it over.
            task.set_name(timed)


async def _post_settled_usage(
    store: WorkflowRunStore,
    jobs: ToolJobRuntime,
    run: WorkflowRun,
    node: WorkflowNode,
    usage: _SettledUsage,
    *,
    epoch: int,
) -> None:
    binding = lookup_workflow_budget_binding(node.run_id)
    posted = await write_turn_usage(store, node, epoch, usage.entries)
    # A binding rebuilt during posting reads the durable floor itself.
    if binding is None or binding is not lookup_workflow_budget_binding(node.run_id):
        return
    has_unreadable = any(entry.get("cost_unreadable") is True for _, _, entry in usage.entries)
    if has_unreadable:
        binding.budget.set_unreadable(run.budget_scope_key, True)
    assert node.handle is not None
    if (job := jobs.retained_job(node.handle.ref)) is not None:
        turns = _job_turns(job)
        for child in turns:
            final = child is turns[-1]
            own_key, sub_key = _usage_turn_keys(node, child, final=final)
            own, sub = posted.get(own_key, {}), posted.get(sub_key, {})
            key = child.delegation_id if final and binding.budget.tracks_child(child.delegation_id) else child.run_id
            receipts = _keyed_receipts(usage.receipts.get(sub_key, SubagentCost()), key)
            retained_usd = cast("float | None", sub.get("cost_usd"))
            if receipts.receipts and (receipts.usd or 0.0) >= (retained_usd or 0.0) - 1e-12:
                retained_usd = None  # Keyed receipts let the ledger skip live descendants individually.
            checkpoint = BudgetCheckpoint(
                key,
                child,
                cast("float | None", own.get("cost_usd")),
                bool(own.get("cost_unknown")),
                replace(receipts, unknown=receipts.unknown or (final and f"{sub_key}:unpriced" in posted)),
                own_posted=not own,
                receipts_posted=not sub,
                retained_receipts_usd=retained_usd,
                unreadable=None if has_unreadable else False,
            )
            checkpoint.restore(binding.budget, binding.parent_child_id, binding.scope_key)


async def accepted_skip(
    engine: WorkflowEngine,
    node: WorkflowNode,
    *,
    run: WorkflowRun | None = None,
) -> tuple[str, int] | None:
    """Find accepted skip metadata without reading or claiming the job's outcome."""
    if node.kind != "agent" or node.handle is None or node.handle.kind != "job":
        return None
    op_key, attempt_key = _SKIP_LINKS
    if (op_id := node.links.get(op_key)) is not None:
        return op_id, int(node.links[attempt_key])
    if int(node.links.get("turn", 1)) != 1:
        return None
    runtime, job_id = engine.agents(), node.handle.ref
    job = runtime.jobs.retained_job(job_id) if runtime is not None else None
    if job is not None:
        saved = job.adapter.get(_WORKFLOW_SKIP_KEY)
    elif (
        run is not None
        and run.run_id == node.run_id
        and node.handle.dispatched
        and (load_field := engine.load_job_adapter_field) is not None
        and job_id == _turn_job_id(run, node.key, node.generation, 1)
    ):
        saved = await load_field(job_id, _WORKFLOW_SKIP_KEY)
    else:
        return None
    if isinstance(saved, dict) and isinstance(op_id := saved.get("id"), str):
        attempt = saved.get("attempt", node.attempt if job is not None else None)
        if type(attempt) is int:
            return op_id, attempt
    return None


def _carry_skip(node: WorkflowNode, skip: tuple[str, int] | None) -> WorkflowNode:
    if skip is None:
        return node
    op_id, attempt = skip
    marker = dict(zip(_SKIP_LINKS, (op_id, str(attempt)), strict=True))
    return replace(node, links=node.links | marker)


async def _settle_turn(
    engine: WorkflowEngine,
    run: WorkflowRun,
    node: WorkflowNode,
    epoch: int,
    *,
    block: bool,
) -> WorkflowNode | None:
    """Read the job of one turn of an agent node and settle the node, or return it with its further turn started."""
    assert node.handle is not None
    if (runtime := engine.agents()) is None:
        # Without a job runtime nobody can read the job, now.
        raise ScriptRuntimeUnavailableError(NO_AGENTS)
    try:
        waits = partial(node_waits, engine, node, epoch) if block else None
        with entity_ai_policy_scope(runtime.config, run.agent_name):
            child_outcome, usage, claim = await await_child(run, node, runtime, on_waiting=waits)
    except ScriptRuntimeUnavailableError:
        raise
    except Exception as exc:
        logger.exception("workflow_agent_outcome_unreadable", run_id=node.run_id, key=node.key)
        # What the turn did is unknown, so its call is not one to run again without being asked to.
        child_outcome = _ChildOutcome("indeterminate", str(exc))
        usage, claim = _SettledUsage(unreadable_turn_usage(node)), None
    # A further turn keeps whether an earlier one made or may have made a mutating call.
    turn = int(node.links.get("turn", 1))
    made = bool(node.links.get("made")) or any(
        used.get("mutating_tool_calls") or used.get("mutation_unknown") for _, _, used in usage.entries
    )
    further, settled = None, False
    try:
        with suppress(SupersededAttemptError):
            await _post_settled_usage(engine.store, runtime.jobs, run, node, usage, epoch=epoch)
            outcome: Outcome | str | WorkflowNode = _turn_outcome(
                node,
                child_outcome,
                last=turn >= SCHEMA_TURNS,
                made=made,
                stopping=engine.is_stopping(node.run_id, epoch=epoch),
            )
            history_links = {FORK_HISTORY: child_outcome.history_pin} if node.kind == "turn" else {}
            stop_override = None
            if isinstance(outcome, str):
                # Only schema mismatches reach correction. Cutoffs already carry a labeled draft.
                draft = child_outcome.text
                diagnostic = draft if child_outcome.kind == "output_limit" else labeled_partial("", draft).lstrip()
                corrected = await _correct(
                    engine,
                    run,
                    _carry_skip(replace(node, links=node.links | history_links), await accepted_skip(engine, node)),
                    epoch,
                    outcome,
                    turn=turn + 1,
                    made=made,
                    block=block,
                    partial_diagnostic=diagnostic or None,
                )
                outcome, stop_override = (corrected, None) if isinstance(corrected, WorkflowNode) else corrected
            if isinstance(outcome, WorkflowNode):
                further = outcome
            else:
                state, result, error = outcome
                if (budget_stop := child_outcome.budget_status) is not None:
                    await engine.note_node_budget_stop(run, budget_stop, terminal=child_outcome.workflow_budget_stop)
                stop = (
                    stop_override
                    or child_outcome.cause
                    or ("cost_limit" if child_outcome.budget_stopped else child_outcome.stop_reason)
                )
                links = history_links | ({"stop_reason": stop} if stop is not None else {})
                abandoned = (
                    not block
                    and node.attempt != run.attempt
                    and is_direct_agent(node)
                    and turn == 1
                    and not made
                    and child_outcome.unstarted
                    and state is WorkflowNodeState.FAILED
                )
                settled = await engine.settle_node(
                    node,
                    epoch,
                    run=run,
                    state=state,
                    result=result,
                    error=error,
                    links=links,
                    session_links=fork_seed_owner_links(node) if state is WorkflowNodeState.COMPLETED else None,
                    abandoned=abandoned,
                )
            if claim is not None:
                await runtime.jobs.acknowledge_wait(node.handle.ref, claim)
    finally:
        # An outcome this wait did not save, because the run moved on or the wait was cancelled, is the next
        # reader's. After the acknowledgement there is no claim left to give back.
        await runtime.jobs.release_wait(node.handle.ref, claim)
    if settled and further is None and node.kind == "agent":
        job = runtime.jobs.retained_job(node.handle.ref)
        child = None if job is None else delegation_child(job)
        worker_key = None if child is None else subagent_sandbox_worker_key(child, runtime.config, runtime.paths)
        if worker_key is not None:
            schedule_subagent_worker_retirement(runtime.paths, worker_key)
    return further


def _node_generation_spend_usd(store: WorkflowRunStore, run_id: str, node: WorkflowNode) -> float:
    """Include nested workflows started by this node generation, which have their own usage rows."""
    summary = store.usage_summary(run_id)
    spent = summary.by_generation.get((node.key, node.generation), {}).get("cost_usd", 0.0)
    for child in store.child_runs(run_id):
        if child.parent_node_key != node.key or (group := store.get_node(run_id, f"{node.key}/{child.run_id}")) is None:
            continue
        if group.links.get("parent_generation", "1") == str(node.generation):
            spent += run_usage(store, child.run_id)["cost_usd"]
    return spent


async def _correct(
    engine: WorkflowEngine,
    run: WorkflowRun,
    node: WorkflowNode,
    epoch: int,
    correction: str,
    *,
    turn: int,
    made: bool,
    block: bool,
    partial_diagnostic: str | None,
) -> WorkflowNode | tuple[Outcome, str | None]:
    """Start the further *turn* of an agent node whose answer did not match its schema; return the node with it.

    The turn is authorized as every call of the run is, and gets what the call has left of its working time.
    One that may not start is the node's end, which is returned. While that cannot be decided the turn waits,
    or raises `ScriptRuntimeUnavailableError` without *block*.
    """
    saved = await asyncio.to_thread(engine.store.get_node, node.run_id, node.key)
    current = saved.handle if saved is not None and saved.generation == node.generation else None
    handle = current or cast("DispatchHandle", node.handle)
    session = await asyncio.to_thread(engine.store.get_node, run.run_id, node.session_key) if node.session_key else None
    source = session.request if session is not None else node.request
    cap = validate_max_cost_usd(source.get("max_cost_usd"))
    if cap is not None:
        spent = await asyncio.to_thread(_node_generation_spend_usd, engine.store, run.run_id, node)
        limit = BudgetLimit("explicit_cap", spent, cap)
        cap = limit.remaining_usd
        if cap <= 0:
            await engine.note_node_budget_stop(run, limit)
            return _schema_failure(node, made, _BUDGET_SCHEMA_FAILURE, partial_diagnostic), "cost_limit"
    while True:
        left = _work_left(handle)
        try:
            current_run = await asyncio.to_thread(engine.store.get_run, node.run_id)
            cutoff = await asyncio.to_thread(budget_exceeded, engine.store, current_run)
            if cutoff is not None:
                await engine.note_node_budget_stop(run, cutoff.limit)
                said = _with_partial(cutoff.reason, partial_diagnostic)
                stopped: Outcome = WorkflowNodeState.CANCELLED, None, {"kind": "cancelled", "message": said}
                return unless_proven(node, made, stopped, said if partial_diagnostic else None), "cost_limit"
            return await launch_child(
                engine,
                run,
                node,
                epoch,
                timeout=left,
                turn=turn,
                correction=correction,
                correction_cap_usd=cap,
                made=made,
                session=session,
            )
        except ScriptRuntimeUnavailableError:
            if not block:
                raise
            await asyncio.sleep(RECHECK_SECONDS)
        except AgentNodeError as exc:
            said = _with_partial(str(exc), partial_diagnostic)
            refused: Outcome = WorkflowNodeState.FAILED, None, {"kind": "refused", "message": said}
            return unless_proven(
                node,
                made,
                refused,
                said if partial_diagnostic else None,
            ), exc.stop_reason


async def node_waits(
    engine: WorkflowEngine,
    node: WorkflowNode,
    epoch: int,
    on: str | None,
    left: float | None = None,
    *,
    gate_only: bool = False,
) -> None:
    """Show a node as waiting for a person, for what *on* says, or as running again with None; its run follows.

    A call waiting on a human approval keeps its concurrency place until it finishes; a *gate_only* call holds no
    place yet and returns to `queued` for admission. *left* is the working time an agent's turn has left, which its
    handle keeps for whoever waits for it next.
    """
    state = WorkflowNodeState.WAITING if on else (WorkflowNodeState.QUEUED if gate_only else WorkflowNodeState.RUNNING)
    changes: dict[str, object] = {"state": state, "waiting_on": on}
    if left is not None and node.handle is not None:
        changes["handle"] = replace(
            node.handle,
            work_left=left if on else None,
            work_until=None if on else time.time() + left,
        )
    await engine.stamp(node, epoch, ignore=True, **changes)
    await engine.notify(node.run_id)


def _work_left(handle: DispatchHandle) -> float | None:
    left = handle.work_left if handle.work_until is None else handle.work_until - time.time()
    return max(0.0, left) if left is not None else None


async def node_work_left(engine: WorkflowEngine, run_id: str, key: str, generation: int, job_id: str) -> float | None:
    """Read the working time remaining for exactly this job, frozen if the node is waiting for a person."""
    node = await asyncio.to_thread(engine.store.get_node, run_id, key)
    if node is None or node.generation != generation or node.state not in LIVE_NODE_STATES:
        return None
    handle = node.handle
    return _work_left(handle) if handle is not None and handle.kind == "job" and handle.ref == job_id else None


async def node_prompt(engine: WorkflowEngine, run_id: str, key: str | None, generation: int | None) -> str | None:
    """Return the prompt of the agent call that is *generation* of the node at *key*, while it waits for its agent.

    None once the call has an outcome, was replaced, or went with its run: nothing waits for its job any more.
    """
    node = await asyncio.to_thread(engine.store.get_node, run_id, key) if key else None
    live = node is not None and node.generation == generation and node.state in LIVE_NODE_STATES
    if live and (runtime := engine.agents()) is not None:
        # A Stop of the run's own job ends the run at its next pass: until then nothing of the run goes on.
        live = not runtime.owner_stopped(await asyncio.to_thread(engine.store.get_run, run_id))
    if node is None or not live or not isinstance(node.request.get("prompt"), str):
        return None
    return first_prompt(node)
