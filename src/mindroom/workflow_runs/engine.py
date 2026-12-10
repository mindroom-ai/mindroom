"""Workflow engine: run lifecycle, per-run coordination state, slot pool, and attempt endings."""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections import Counter, deque
from contextlib import asynccontextmanager, suppress
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import Enum
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, cast
from weakref import WeakValueDictionary

from mindroom.ai_policy import entity_ai_policy_scope
from mindroom.background_tasks import (
    create_background_task,
    run_blocking_until_complete,
    run_coroutine_until_complete,
    wait_for_future_until_complete,
)
from mindroom.budgets.limits import limit_reached, remaining_cost_usd
from mindroom.budgets.run_budget import (
    BudgetLimit,
    RunCostBudget,
    binding_budget_facts,
    current_run_cost_budget,
    lookup_workflow_budget_binding,
    register_workflow_budget,
    unregister_workflow_budget,
)
from mindroom.cancellation import current_task_is_process_shutdown, task_is_process_shutdown
from mindroom.constants import WORKFLOW_RECEIPT_PREFIX
from mindroom.delegation.lifecycle import (
    DelegationPendingError,
    NodeAdmissionRefusal,
    running_child_id,
    running_child_run,
    saved_child_budget_limit,
)
from mindroom.delegation.personas import persona_allows
from mindroom.logging_config import get_logger
from mindroom.script_runs.broker import ScriptRuntimeUnavailableError
from mindroom.script_runs.launch_contract import WORKFLOW_FINISH_ACK_LOST_EXIT_CODE
from mindroom.script_runs.manager import ScriptRunLimits, ScriptRuntimeNotReadyError
from mindroom.script_runs.models import TERMINAL_SCRIPT_RUN_STATES, ScriptRunState, utc_timestamp
from mindroom.script_runs.reasons import WORKFLOW_AUTO_RESUME_REASONS
from mindroom.script_runs.store import ScriptRunNotFoundError
from mindroom.tool_jobs.resources import ExecutionResources
from mindroom.tool_system.runtime_context import with_derived_turn_restrictions
from mindroom.tool_system.worker_routing import durable_conversation_scope
from mindroom.workflow_runs import interactions, nodes
from mindroom.workflow_runs.agent_nodes import AgentRuntime, node_prompt, node_work_left, works
from mindroom.workflow_runs.limits import (
    WorkflowLimits,
    budget_exceeded,
    ceiling,
    run_usage,
    usd,
    workflow_delivery_envelope,
)
from mindroom.workflow_runs.models import (
    ATTEMPT_DURABLE_WAITS,
    LIVE_NODE_STATES,
    RECHECK_SECONDS,
    SERVED_RUN_STATES,
    TERMINAL_RUN_STATES,
    UNSETTLED_NODE_STATES,
    DispatchHandle,
    NodeReceipt,
    WorkflowNode,
    WorkflowNodeState,
    WorkflowRun,
    WorkflowRunState,
    nested_owner_parent,
)
from mindroom.workflow_runs.recovery import NO_ACCESS
from mindroom.workflow_runs.replay import CALLING_NODE, OUT_OF_TIME, OWNER_NOT_READY, RUN_ENDED, TIMED_PREFIX, receipt
from mindroom.workflow_runs.store import SupersededAttemptError, WorkflowRunNotFoundError, WorkflowRunStoreError

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterator, Mapping, Sequence

    import nio

    from mindroom.budgets.run_budget import BudgetStatus
    from mindroom.delegation.state import DelegationChild
    from mindroom.llm.runs import RunRecord
    from mindroom.script_runs.broker import ScriptToolBroker
    from mindroom.script_runs.manager import ScriptRunManager
    from mindroom.script_runs.models import ScriptRunRecord, ScriptToolGrant
    from mindroom.tool_system.runtime_context import ToolExecutionContext, ToolRuntimeContext
    from mindroom.workers.models import ScriptResourceProfileName
    from mindroom.workflow_runs.store import UsageSummary, UsageTotals, WorkflowRunStore

__all__ = ["ResumeAccess", "WorkflowEngine"]

logger = get_logger(__name__)

# How many failed calls the first line of a report names; `workflow_read(action="get", ...)` lists them all.
_MAX_FAILED_NAMED = 10
_ABANDONED = "The call that waited was cancelled."
_TAKEN = "Run {run_id} was resumed by another call."
_IDLE = 'Stopped resuming after {attempts} attempts that finished nothing. Fix the script and call workflow_write(action="resume", run_id=...).'
# How many attempts in a row an interrupted run is given on its own while none of them finishes a call.
_MAX_IDLE_RESUMES = 5
# How long the end of a run waits for its agents' cancelled jobs, all together, before each node is settled as it
# stands: one whose job has not ended is one nobody could read.
_STOP_SECONDS, _STOP_POLL_SECONDS = 30.0, 0.05
_STOPPING_RUNS: ContextVar[frozenset[str]] = ContextVar("workflow_stopping_runs", default=frozenset())
_ERROR_TAIL_BYTES = 4096
_NO_RETURN = "The script ended without returning from main(args)."
_ATTEMPT_GONE = "The record of the run's attempt is gone."
# How often a running run's working time is saved, so a primary that dies loses at most this much of the count.
_CHARGE_SECONDS = 60.0

# What the saved owner of a run has now in the run's conversation: its live context once access is confirmed,
# "pending" while it cannot be checked yet, "revoked" when it is gone.
type ResumeAccess = ToolExecutionContext | Literal["pending", "revoked"]


class _Unset(Enum):
    VALUE = 0


_UNSET = _Unset.VALUE


@dataclass(slots=True)
class _Places:
    """An attempt's slots: at most `limit` agent and tool calls work at one time.

    A call holds its place from its start to its end (except while waiting on peer messages or a child ask_user).
    Waking waiters take freed places before `queued` calls.
    """

    limit: int
    epoch: int = 0
    working: set[str] = field(default_factory=set)
    queued: deque[tuple[str, Callable[[], Awaitable[object]]]] = field(default_factory=deque)
    waking: int = 0
    budget_recheck: bool = False
    budget_recheck_running: bool = False
    budget_recheck_again: bool = False


@dataclass(slots=True)
class _RunState:
    """All live in-process coordination state for one active workflow run."""

    # Which calls of the run work now and which wait for a place, counted here and not from the saved nodes: a
    # node that an ended attempt left running holds no place until the attempt that reaches it waits for it.
    places: _Places | None = None
    tasks: set[asyncio.Task[Any]] = field(default_factory=set)
    # True while the run is ending and waits, without its lock, for its agents to stop: it takes no call.
    stopping: bool = False
    # The first stop of an epoch classifies the revoked attempt, even if maintenance settles it first.
    stop_intent: tuple[int, WorkflowRunState, str, bool] | None = None
    # When this running run's working time was last charged, by the engine's clock.
    charged_at: float | None = None
    # Whether this run's wait for an attempt was logged as refused, so the tries that follow say nothing.
    refused: bool = False
    # Run-scoped worker resources (e.g. sandboxed workflow.spawn/shell pods) released on terminal end_run or close().
    worker_resources: ExecutionResources | None = None
    worker_cleanup_tokens: dict[str, object] = field(default_factory=dict)

    def is_idle(self) -> bool:
        return (
            self.places is None
            and self.stop_intent is None
            and self.charged_at is None
            and self.worker_resources is None
            and not (self.tasks or self.stopping or self.refused)
        )


def _run_outcome(
    run: WorkflowRun,
    attempt: ScriptRunRecord | None,
    stopped: WorkflowRunState = WorkflowRunState.CANCELLED,
) -> tuple[WorkflowRunState, str | None]:
    """Return how a run whose attempt ended ends: an accepted stop first, then a failed exit, then the report.

    A stop is a cancel unless the engine stopped the run as *stopped*. An attempt whose record is gone ended with the
    primary, for all that is known.
    """
    state = ScriptRunState.INTERRUPTED if attempt is None else attempt.state
    reason = _ATTEMPT_GONE if attempt is None else attempt.cancellation_reason
    if state is ScriptRunState.CANCELLED:
        return stopped, reason
    if (
        attempt is not None
        and state is ScriptRunState.FAILED
        and not (attempt.exit_code == WORKFLOW_FINISH_ACK_LOST_EXIT_CODE and run.finished_at is not None)
    ):
        tail = (attempt.error or attempt.output).encode()[-_ERROR_TAIL_BYTES:]
        return WorkflowRunState.FAILED, run.error or tail.decode(errors="ignore")
    if run.finished_at is not None:
        # The report also decides when the script lost the acknowledgement to its saved finish request.
        return (WorkflowRunState.COMPLETED if run.error is None else WorkflowRunState.FAILED), run.error
    if state is ScriptRunState.EXITED:
        return WorkflowRunState.FAILED, _NO_RETURN
    return WorkflowRunState.INTERRUPTED, reason


class WorkflowEngine:
    """Own live workflow runs, attempt lifecycles, concurrency slots, and per-run coordination."""

    def __init__(
        self,
        store: WorkflowRunStore,
        scripts: ScriptRunManager,
        broker: ScriptToolBroker,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.store = store
        self.scripts = scripts
        self.broker = broker
        self.clock = clock
        # What agent turns run on, None while there is no job runtime; set by the runtime that knows it.
        self.agents: Callable[[], AgentRuntime | None] = lambda: None
        # What the saved owner of a run may start an attempt with now; set by the runtime that knows the live bots.
        self.owner_access: Callable[[WorkflowRun], ResumeAccess] = lambda _run: "pending"
        # Live workflow limits for an authorized owner context; read only where limits are used.
        self.owner_limits: Callable[[ToolExecutionContext, str], WorkflowLimits] = lambda _ctx, _agent: WorkflowLimits()
        # The bot that serves a run, which posts its cards and acts on the events people send to them: its agent's,
        # or the bot its agent answers through. None while that bot is not running; set by the same runtime.
        self.served_by: Callable[[WorkflowRun], str | None] = lambda run: run.agent_name
        # The attempts this engine started, each with the epoch its run got when it began: all it may ever write
        # with. No other attempt is served: one an earlier primary left is a leftover process.
        self.launched: dict[str, int] = {}
        self.closed = False
        self._runs: dict[str, _RunState] = {}
        # Tasks that admit calls: they outlive their requests, and a run's end waits for them, not stops them.
        self._admissions: set[asyncio.Task[Any]] = set()
        # One per run with a waiter or a launch in progress: `wait` sleeps on it, and a launch holds its lock.
        self._conditions: WeakValueDictionary[str, asyncio.Condition] = WeakValueDictionary()
        self._node_events: WeakValueDictionary[tuple[str, str], asyncio.Event] = WeakValueDictionary()
        self._attending: Counter[str | None] = Counter()
        self._inline_runs: dict[str, str] = {}
        self._budget_bindings: dict[str, object] = {}
        self._budget_lock = asyncio.Lock()

    def bind_run_budget(
        self,
        run: WorkflowRun,
        budget: RunCostBudget | None,
        *,
        prior_spend_usd: float,
        standalone: bool = False,
        outer_run_id: str | None = None,
        outer_child_id: str | None = None,
    ) -> None:
        """Make the owning call's ledger and the workflow's live cap available across RPC."""
        if run.state in TERMINAL_RUN_STATES:
            return
        scope_key = run.budget_scope_key
        if (previous := lookup_workflow_budget_binding(run.run_id)) is not None:
            if previous.scope_key is None or previous.scope_key == scope_key:
                return
            # Epochs also change when replay starts, without starting a new invocation or ledger.
            previous.budget.move_workflow_scope(previous.scope_key, scope_key)
            self._budget_bindings[run.run_id] = register_workflow_budget(
                run.run_id,
                previous.budget,
                parent_child_id=previous.parent_child_id,
                scope_key=scope_key,
                has_outer_cap=previous.has_outer_cap,
            )
            return
        parent_child_id = scope_parent = running_child_id() if budget is not None else None
        has_outer_cap = budget is not None
        if (
            parent_child_id is None
            and (outer_id := outer_run_id or run.parent_run_id) is not None
            and (outer := lookup_workflow_budget_binding(outer_id)) is not None
        ):
            budget = outer.budget
            has_outer_cap = outer.has_outer_cap
            parent_child_id = outer_child_id or outer.parent_child_id
            scope_parent = outer_child_id or outer.scope_key or parent_child_id
        cap = run.max_cost_usd
        if budget is not None and cap is not None:
            cap = remaining_cost_usd(prior_spend_usd, cap) or None
        standalone = standalone and parent_child_id is None and run.parent_run_id is None
        if standalone or budget is None:
            # There is no enclosing caller to divide the reserve among: the workflow owns one branch.
            parent_child_id = scope_key
        if budget is None:
            if cap is None:
                return
            budget = RunCostBudget(cap, child_budget_fraction=1)
        budget.register_workflow_scope(
            scope_key,
            parent=scope_parent,
            explicit_cap_usd=cap,
            standalone=standalone and has_outer_cap,
        )
        if run.job_id is not None and has_outer_cap:
            # Collecting in this same ledger must not charge the inclusive receipt on top of live node spend.
            budget.register_workflow_scope(f"{WORKFLOW_RECEIPT_PREFIX}{run.job_id}", parent=None, explicit_cap_usd=None)
        self._budget_bindings[run.run_id] = register_workflow_budget(
            run.run_id,
            budget,
            parent_child_id=parent_child_id,
            scope_key=scope_key,
            has_outer_cap=has_outer_cap,
        )

    async def note_node_budget_stop(
        self,
        run: WorkflowRun,
        stop: BudgetLimit | BudgetStatus,
        *,
        terminal: bool = False,
    ) -> None:
        """Retain an admission or settled turn's budget stop for this invocation."""
        facts = stop.facts() if isinstance(stop, BudgetLimit) else binding_budget_facts(stop)
        await run_blocking_until_complete(
            partial(self.store.note_budget_stop, run.run_id, run.epoch, run.owner, facts, terminal=terminal),
        )

    def _budget_lineage(self, run_id: str) -> list[WorkflowRun]:
        lineage = [self.store.get_run(run_id)]
        while (parent := lineage[-1].parent_run_id) is not None:
            lineage.append(self.store.get_run(parent))
        return lineage[::-1]

    def _budget_tree(self, run: WorkflowRun, outer_run_id: str | None) -> list[tuple[WorkflowRun, str | None]]:
        """Visit scopes outer first, carrying the closest live ancestor through terminal runs."""
        tree = [(run, outer_run_id)]
        for ancestor, scope in tree:
            outer = scope if ancestor.state in TERMINAL_RUN_STATES else ancestor.run_id
            tree.extend((child, outer) for child in self.store.child_runs(ancestor.run_id))
        return tree

    def _nested_invoked_by(self, target: WorkflowRun, node: WorkflowNode, delegation_id: str) -> bool:
        """Match a nested group's saved invoking turn, not a rerun or schema correction of its node."""
        group = self.store.get_node(node.run_id, f"{node.key}/{target.run_id}")
        if group is None or group.links.get("parent_generation", "1") != str(node.generation):
            return False
        if (invoker := group.links.get("parent_delegation_id")) is not None:
            return invoker == delegation_id
        # Older groups did not save the delegation. Only the original turn of the generation is unambiguous.
        return node.links.get("turn", "1") == "1" and node.links.get("delegation_id") == delegation_id

    def _nested_budget_parents(
        self,
        tree: Sequence[tuple[WorkflowRun, str | None]],
        invokers: Mapping[tuple[str, str], tuple[WorkflowNode, str]],
    ) -> dict[str, str]:
        """Put nested charges below the held agent that invoked them, still inside the outer workflow cap."""
        parents: dict[str, str] = {}
        for target, outer_id in tree:
            if target.parent_run_id is None or target.parent_node_key is None:
                continue
            if target.parent_run_id != outer_id:
                # A terminal parent has no live scope; its descendants carry the same attribution.
                if (parent := parents.get(target.parent_run_id)) is not None:
                    parents[target.run_id] = parent
            elif (invocation := invokers.get((target.parent_run_id, target.parent_node_key))) is not None:
                node, delegation_id = invocation
                if self._nested_invoked_by(target, node, delegation_id):
                    parents[target.run_id] = delegation_id
        return parents

    async def ensure_run_budget(
        self,
        run: WorkflowRun,
        *,
        budget: RunCostBudget | None = None,
        standalone: bool = False,
    ) -> None:
        """Rebuild and seed a missing budget tree before any of its nodes can be admitted."""
        async with self._budget_lock:
            lineage = await asyncio.to_thread(self._budget_lineage, run.run_id)
            if self.closed or lineage[-1].state in TERMINAL_RUN_STATES:
                return
            caller = budget if budget is not None else current_run_cost_budget()
            outer_run_id = None
            for ancestor in lineage:
                if ancestor.state in TERMINAL_RUN_STATES:
                    continue
                if lookup_workflow_budget_binding(ancestor.run_id) is not None:
                    self.bind_run_budget(ancestor, caller, prior_spend_usd=0)
                    outer_run_id = ancestor.run_id
                elif (
                    outer_run_id is not None
                    or ancestor.max_cost_usd is not None
                    or (caller is not None and ancestor.run_id == run.run_id)
                ):
                    await self._rebuild_budget_tree(
                        ancestor,
                        caller if ancestor.run_id == run.run_id else None,
                        outer_run_id,
                        standalone=standalone and ancestor.run_id == run.run_id,
                    )
                    return

    async def _rebuild_budget_tree(  # noqa: C901, PLR0912 - scan the whole tree before publishing any charges
        self,
        root: WorkflowRun,
        caller: RunCostBudget | None,
        outer_run_id: str | None,
        *,
        standalone: bool,
    ) -> None:
        tree = await asyncio.to_thread(self._budget_tree, root, outer_run_id)
        new_scopes = {
            target.run_id
            for target, _ in tree
            if target.state not in TERMINAL_RUN_STATES and lookup_workflow_budget_binding(target.run_id) is None
        }
        settled, checkpoints, prior = {}, [], {}
        invokers: dict[tuple[str, str], tuple[WorkflowNode, str]] = {}
        cold = caller is None and outer_run_id is None
        runtime = self.agents()
        for target, outer_id in tree:
            live = target.state not in TERMINAL_RUN_STATES
            scope = target.run_id if live else outer_id
            if scope not in new_scopes:
                continue
            if live:
                if not cold and target.max_cost_usd is not None:
                    prior[target.run_id] = (await asyncio.to_thread(run_usage, self.store, target.run_id))["cost_usd"]
                for node in await asyncio.to_thread(self.store.nodes, target.run_id, light=True):
                    if node.state not in LIVE_NODE_STATES or node.handle is None or node.handle.kind != "job":
                        continue
                    if runtime is None:
                        msg = "The recovered agent jobs are not ready to rebuild workflow spend."
                        raise DelegationPendingError(msg)
                    for charge in await runtime.budget_checkpoints(node):
                        checkpoints.append((node, charge))
                        if charge.key == charge.child.delegation_id and charge.child.workflow_branch == (
                            node.run_id,
                            node.key,
                            node.generation,
                        ):
                            invokers[(node.run_id, node.key)] = (node, charge.key)
            # Direct totals and posting keys must come from the same read, even if a job just settled its usage.
            settled[target.run_id] = (scope, await asyncio.to_thread(self.store.usage_summary, target.run_id))
        nested_parents = (
            await asyncio.to_thread(self._nested_budget_parents, tree, invokers) if cold and invokers else {}
        )
        if self.closed:
            return
        # Publish and seed without yielding. A retry must not find a binding from an incomplete scan.
        for target, outer_id in tree:
            self.bind_run_budget(
                target,
                # Only the root is invoked by this caller. Descendants inherit the enclosing workflow scope.
                caller if target.run_id == root.run_id else None,
                prior_spend_usd=prior.get(target.run_id, 0),
                standalone=standalone and target.run_id == root.run_id,
                outer_run_id=outer_id,
                outer_child_id=nested_parents.get(target.run_id),
            )
        for node, charge in checkpoints:
            if (binding := lookup_workflow_budget_binding(node.run_id)) is not None:
                posted = settled[node.run_id][1].turn_keys.get((node.key, node.generation), set())
                charge.restore(binding.budget, binding.parent_child_id, binding.scope_key, posted)
        # On a live ledger, prior spend either belongs to existing scopes or predates the caller.
        # It reduces the new scope's cap but must not be posted as another charge.
        if cold:
            self._seed_settled_budget(settled, nested_parents, {delegate for _, delegate in invokers.values()})

    @staticmethod
    def _settled_budget_charges(
        run_id: str,
        scope: str,
        summary: UsageSummary,
        original_caller: str | None,
    ) -> Iterator[tuple[str, str | None, UsageTotals]]:
        """Partition a run's settled charges without billing a resume's spend to the original caller."""
        for callers, used in summary.by_budget_callers.items():
            key = ":".join(("settled", run_id, *(delegate or f"scope:{parent}" for parent, delegate in callers)))
            # An explicit None means the script resumed the run; only an absent edge falls back to the starter.
            yield key, dict(callers).get(scope, original_caller), used

    def _seed_settled_budget(
        self,
        settled: Mapping[str, tuple[str, UsageSummary]],
        nested_parents: Mapping[str, str],
        invokers: set[str],
    ) -> None:
        for run_id, (scope, summary) in settled.items():
            if (binding := lookup_workflow_budget_binding(scope)) is None:
                continue
            original = nested_parents.get(run_id) if run_id != scope else None
            for key, delegate, used in self._settled_budget_charges(run_id, scope, summary, original):
                binding.budget.record_spend(
                    key,
                    used["cost_usd"],
                    is_child=True,
                    unknown=bool(used["cost_unknown"]),
                    parent=delegate if delegate in invokers else binding.scope_key,
                )

    async def admit_node_turn(  # noqa: C901, PLR0912 - one admission fence around recovery and the budget decision
        self,
        run_id: str,
        key: str,
        generation: int,
        *,
        expected: WorkflowRun | None = None,
        job_id: str | None = None,
        new_node: WorkflowNode | None = None,
        paused: tuple[DelegationChild, RunRecord] | None = None,
        is_correction: bool = False,
    ) -> tuple[RunCostBudget | None, str | None] | NodeAdmissionRefusal:
        """Fence and meter both fresh turns and the exact jobs that survive a restart."""
        if job_id is not None and (
            self.closed
            or current_task_is_process_shutdown()
            or (runtime := self.agents()) is None
            or runtime.jobs.retained_job(job_id) is None
        ):
            msg = "The workflow or its agent runtime is not ready to continue its job."
            raise DelegationPendingError(msg)
        try:
            run, node = await asyncio.to_thread(
                self._node_admission_target,
                run_id,
                key,
                generation,
                expected,
                job_id,
                new_node=new_node,
            )
        except WorkflowRunNotFoundError:
            return NodeAdmissionRefusal(RUN_ENDED)
        if node is None:
            return NodeAdmissionRefusal(RUN_ENDED)
        await self.ensure_run_budget(run)
        runtime = self.agents()
        # A scope added to a live ledger may have omitted its cap because durable spend already exhausted it.
        cutoff = None
        if (
            is_correction
            or run.parent_run_id is not None
            or (binding := lookup_workflow_budget_binding(run_id)) is None
            or binding.has_outer_cap
        ):
            cutoff = await asyncio.to_thread(budget_exceeded, self.store, run)
        checkpoints = await runtime.budget_checkpoints(node, paused=paused) if paused and runtime else ()
        nested_spend = {}
        if (
            paused is not None
            and paused[0].max_cost_usd is not None
            and lookup_workflow_budget_binding(run_id) is None
            and current_run_cost_budget() is None
        ):
            nested_spend = await asyncio.to_thread(self._private_nested_spend, node, paused[0].delegation_id)
        latest, current = await asyncio.to_thread(
            self._node_admission_target,
            run_id,
            key,
            generation,
            run,
            job_id,
            new_node=new_node,
        )
        if job_id is not None and (
            self.closed
            or runtime is None
            or current_task_is_process_shutdown()
            or (latest.owner == run.owner and latest.epoch != run.epoch and latest.state not in TERMINAL_RUN_STATES)
        ):
            msg = "The workflow moved or its agent runtime is not ready to continue its job."
            raise DelegationPendingError(msg)
        if current is None:
            return NodeAdmissionRefusal(RUN_ENDED)
        if cutoff is not None:
            await self.note_node_budget_stop(run, cutoff.limit, terminal=True)
            return NodeAdmissionRefusal(cutoff.reason, cutoff.limit, durable_cutoff=True)
        binding = lookup_workflow_budget_binding(run_id)
        budget = binding.budget if binding else current_run_cost_budget()
        parent = binding.parent_child_id if binding else running_child_id()
        scope = binding.scope_key if binding else None
        cap_parent = scope or parent
        private_cap = paused[0].max_cost_usd if paused and budget is None else None
        if private_cap is not None:
            budget = RunCostBudget(private_cap, child_budget_fraction=1)
        if budget is not None:
            for checkpoint in checkpoints:
                # Earlier attempts already reduced a standalone node's saved remaining cap.
                if private_cap is None or (paused is not None and checkpoint.key == paused[0].delegation_id):
                    checkpoint.restore(budget, parent, scope, set())
            if private_cap is not None and paused is not None:
                for spend_key, used in nested_spend.items():
                    budget.record_spend(
                        spend_key,
                        used["cost_usd"],
                        is_child=True,
                        parent=paused[0].delegation_id,
                        unknown=bool(used["cost_unknown"]),
                    )
        stop = await self._node_budget_stop(
            run,
            (run_id, key, generation),
            budget,
            parent,
            scope,
            paused,
            is_correction,
            private=private_cap is not None,
        )
        return stop or (budget, cap_parent)

    def _private_nested_spend(self, node: WorkflowNode, delegation_id: str) -> dict[str, UsageTotals]:
        """Rebuild nested charges on a paused node's private ledger when the workflow has none."""
        root = self.store.get_run(node.run_id)
        # All descendant spend is read directly, so a later resume by a different node isn't billed here.
        tree = [(child, root.run_id) for child, _ in self._budget_tree(root, None)[1:]]
        parents = self._nested_budget_parents(tree, {(node.run_id, node.key): (node, delegation_id)})
        return {
            key: used
            for child, scope in tree
            for key, delegate, used in self._settled_budget_charges(
                child.run_id,
                scope,
                self.store.usage_summary(child.run_id),
                parents.get(child.run_id),
            )
            if delegate == delegation_id
        }

    def _node_admission_target(
        self,
        run_id: str,
        key: str,
        generation: int,
        expected: WorkflowRun | None,
        job_id: str | None,
        *,
        new_node: WorkflowNode | None,
    ) -> tuple[WorkflowRun, WorkflowNode | None]:
        run = self.store.get_run(run_id)
        node = self.store.get_node(run_id, key)
        runtime = self.agents() if job_id is not None else None
        chain = self.store.owner_chain(run)
        owners = [run, *(chain or ())]
        if (
            self.closed
            or chain is None
            or any(r.state in TERMINAL_RUN_STATES or self.is_stopping(r.run_id) for r in owners)
            or (runtime is not None and any(runtime.owner_stopped(r) for r in owners))
            or (expected is not None and (run.epoch, run.owner) != (expected.epoch, expected.owner))
        ):
            return run, None
        if new_node is not None and generation == (0 if node is None else node.generation) + 1:
            # An immediate first dispatch has reserved a place but does not write its node until it has a handle.
            return run, new_node
        if node is None or node.stale or node.generation != generation or node.state not in LIVE_NODE_STATES:
            return run, None
        if job_id is not None and (node.handle is None or (node.handle.kind, node.handle.ref) != ("job", job_id)):
            return run, None
        return run, node

    async def _node_budget_stop(
        self,
        run: WorkflowRun,
        branch: tuple[str, str, int],
        budget: RunCostBudget | None,
        parent: str | None,
        scope: str | None,
        paused: tuple[DelegationChild, RunRecord] | None,
        is_correction: bool,
        *,
        private: bool,
    ) -> NodeAdmissionRefusal | None:
        cap_parent = scope or parent
        if (
            budget is not None
            and not private
            and (limit := budget.child_admission_limit(cap_parent)).remaining_usd <= 0
        ):
            await self.note_node_budget_stop(run, limit, terminal=True)
            return NodeAdmissionRefusal(budget.child_refusal(cap_parent, stop=limit), limit)
        if paused is not None:
            child, record = paused
            if record.child_budget_stop is not None:
                limit = saved_child_budget_limit(record)
                if limit is not None:
                    await self.note_node_budget_stop(run, limit)
                return NodeAdmissionRefusal(record.unfinished_handoff("Child stopped at its cost limit."), limit)
            if budget is not None and (limit := budget.child_admission_limit(child.delegation_id)).remaining_usd <= 0:
                await self.note_node_budget_stop(run, limit)
                return NodeAdmissionRefusal(budget.child_refusal(child.delegation_id, stop=limit), limit)
        if (
            budget is not None
            and is_correction
            and (limit := budget.workflow_correction_stop(branch, parent=parent, scope_key=scope)) is not None
        ):
            await self.note_node_budget_stop(run, limit)
            return NodeAdmissionRefusal(budget.child_refusal(cap_parent, stop=limit), limit)
        return None

    def unbind_run_budget(self, run_id: str, *, settled_scope_key: str | None = None) -> None:
        """Release this engine's binding, leaving any successor's binding alone."""
        if (token := self._budget_bindings.pop(run_id, None)) is not None:
            if settled_scope_key is not None:
                entry = lookup_workflow_budget_binding(run_id)
                if entry is not None and entry is token:
                    # Ending the run advances its epoch. Its receipt uses that durable epoch, not the live scope's.
                    entry.budget.register_workflow_scope(settled_scope_key, parent=None, explicit_cap_usd=None)
            unregister_workflow_budget(run_id, token)

    def condition(self, run_id: str) -> asyncio.Condition:
        """Return the per-run condition variable, creating one if absent."""
        if (cond := self._conditions.get(run_id)) is None:
            cond = self._conditions[run_id] = asyncio.Condition()
        return cond

    def node_event(self, run_id: str, node_id: str) -> asyncio.Event:
        """Subscribe to the next change of this node; only active waiters keep the event alive."""
        key = (run_id, node_id)
        if (event := self._node_events.get(key)) is None:
            event = self._node_events[key] = asyncio.Event()
        return event

    def wake_node(self, run_id: str, node_id: str) -> None:
        """Wake this node's waiters. Later reads use a new event instead of clearing a pending wake."""
        if (event := self._node_events.pop((run_id, node_id), None)) is not None:
            event.set()

    def _wake_run_nodes(self, run_id: str) -> None:
        for owner, node_id in list(self._node_events):
            if owner == run_id:
                self.wake_node(run_id, node_id)

    async def wait_for_change(self, condition: asyncio.Condition, remaining: float | None = None) -> None:
        """Sleep on *condition* until notified or up to `RECHECK_SECONDS` (or *remaining* if shorter)."""
        timeout = RECHECK_SECONDS if remaining is None else min(remaining, RECHECK_SECONDS)
        with suppress(TimeoutError):
            await asyncio.wait_for(condition.wait(), timeout)

    def _state(self, run_id: str) -> _RunState:
        return self._runs.setdefault(run_id, _RunState())

    def _gc(self, run_id: str) -> None:
        if (state := self._runs.get(run_id)) is not None and state.is_idle():
            self._runs.pop(run_id, None)

    def _record_charge(self, run_id: str, at: float) -> None:
        self._state(run_id).charged_at = at

    def is_stopping(self, run_id: str) -> bool:
        """Return whether *run_id* is currently shutting down its live nodes."""
        return (state := self._runs.get(run_id)) is not None and state.stopping

    async def run_ended(self, run_id: str) -> bool:
        """Return whether *run_id* is stopping or already terminal."""
        if self.is_stopping(run_id):
            return True
        run = await run_blocking_until_complete(self.store.get_run, run_id)
        return self.is_stopping(run_id) or run.state in TERMINAL_RUN_STATES

    def worker_resources(self, run_id: str) -> ExecutionResources:
        """Return the per-run worker resource holder for *run_id*, creating it lazily."""
        state = self._state(run_id)
        if state.worker_resources is None:
            state.worker_resources = ExecutionResources()
        return state.worker_resources

    async def retain_worker_cleanup(
        self,
        run_id: str,
        key: str,
        callback: Callable[[], Coroutine[Any, Any, None]],
    ) -> None:
        """Retain one idempotent per-run worker cleanup callback, or run it now if the run already ended."""
        if self.closed or self.is_stopping(run_id):
            create_background_task(callback(), name="workflow_worker_cleanup")
            return
        run_state = self._runs.get(run_id)
        if run_state is None:
            try:
                run = await asyncio.to_thread(self.store.get_run, run_id)
            except WorkflowRunNotFoundError:
                create_background_task(callback(), name="workflow_worker_cleanup")
                return
            if self.closed or self.is_stopping(run_id) or run.state in TERMINAL_RUN_STATES:
                create_background_task(callback(), name="workflow_worker_cleanup")
                return
            run_state = self._state(run_id)
        token = run_state.worker_cleanup_tokens.setdefault(key, object())
        if self.worker_resources(run_id).retain(token, callback) is None:
            create_background_task(callback(), name="workflow_worker_cleanup")

    def _pop_worker_resources(self, run_id: str) -> ExecutionResources | None:
        state = self._runs.get(run_id)
        if state is None:
            return None
        holder = state.worker_resources
        state.worker_resources = None
        state.worker_cleanup_tokens.clear()
        return holder

    def places_for(self, run: WorkflowRun) -> _Places:
        """Return the slot pool for *run*'s attempt, initializing it if absent."""
        state = self._state(run.run_id)
        if state.places is None or state.places.epoch != run.epoch:
            state.places = _Places(max(1, run.max_concurrent), epoch=run.epoch)
        return state.places

    def spawn[T](self, owner: str | None, work: Coroutine[None, None, T]) -> asyncio.Task[T]:
        """Start *work* as the engine's own task, stopped when *owner* ends or the engine closes (`None` for admissions)."""
        bucket = self._admissions if owner is None else self._state(owner).tasks
        # In no script's tool call, whatever starts it: a task started as a tool call ends is not inside that call.
        context = copy_context()
        context.run(CALLING_NODE.set, None)
        task = asyncio.create_task(work, name=f"workflow:{owner or 'admissions'}", context=context)
        bucket.add(task)

        def done(finished: asyncio.Task[T]) -> None:
            bucket.discard(finished)
            if owner is not None:
                self._gc(owner)

        task.add_done_callback(done)
        return task

    async def notify(self, run_id: str) -> None:
        """Wake the run's waiters after a call of it changed, and show whether the run waits for a person now."""
        async with (cond := self.condition(run_id)):
            await self.restate(run_id)
            cond.notify_all()

    async def enter(
        self,
        run: WorkflowRun,
        node: WorkflowNode,
        dispatch: Callable[..., Awaitable[NodeReceipt]],
        *,
        dirty_after: bool = True,
    ) -> NodeReceipt:
        """Start a call that works, an agent's or a tool's, if its run has a place for it, or save it as queued.

        A queued call has started nothing and names nothing that could have: it starts when a place is free, in the
        order the calls came. The caller holds the run's lock.
        """
        over, places = await self.check_budget(run), self.places_for(run)
        if not over and not places.waking and len(places.working) < places.limit:
            places.working.add(node.key)
            try:
                return await dispatch(node)
            except BaseException:
                # A call whose node names its work by now keeps its place, for the wait that settles it.
                await run_coroutine_until_complete(
                    self._drop_unclaimed_slot(run.run_id, node.key, run.epoch, generation=node.generation),
                )
                raise
        put = partial(self.store.put_node, replace(node, state=WorkflowNodeState.QUEUED), run.epoch)
        queued = await asyncio.to_thread(put, dirty_after=dirty_after)
        if not over:
            self.enqueue(run, queued.key, partial(dispatch, queued))
        return receipt(queued)

    def enqueue(self, run: WorkflowRun, key: str, start: Callable[[], Awaitable[object]]) -> None:
        """Append *key* to *run*'s slot queue and pump if capacity is available."""
        self.places_for(run).queued.append((key, start))
        self.drop_slot(run.run_id, None)

    def drop_slot(self, run_id: str, key: str | None, *, epoch: int | None = None) -> _Places | None:
        """Pump queued work and return the attempt's pool only if *key* released a slot there."""
        state = self._runs.get(run_id)
        if state is None or (places := state.places) is None or (epoch is not None and places.epoch != epoch):
            return None
        held = key is not None and key in places.working
        places.working.discard(key or "")
        while not places.waking and places.queued and len(places.working) < places.limit and not self.closed:
            queued, start = places.queued.popleft()
            places.working.add(queued)
            self.spawn(run_id, self.start_queued(run_id, queued, start, places.epoch))
        return places if held else None

    async def _drop_unclaimed_slot(self, run_id: str, key: str, epoch: int, *, generation: int | None = None) -> None:
        """Release the reservation after a failed dispatch unless its node now owns live work."""
        node = await asyncio.to_thread(self.store.get_node, run_id, key)
        if node is None or node.handle is None or generation not in (None, node.generation):
            self.drop_slot(run_id, key, epoch=epoch)

    async def release_slot(self, run_id: str, key: str, epoch: int) -> None:
        """Release *key* in its own attempt, check budget before pumping queued work, and notify waiters."""
        async with (cond := self.condition(run_id)):
            try:
                run = await run_blocking_until_complete(self.store.get_run, run_id)
            except WorkflowRunNotFoundError:
                return
            state = self._runs.get(run_id)
            places = state.places if state is not None else None
            if run.epoch != epoch:
                # A timed waiter can outlive its attempt and be the last inherited job holding up a stop.
                if (
                    places is not None
                    and places.epoch == run.epoch
                    and places.budget_recheck
                    and not (places.working or places.waking or self.is_stopping(run_id))
                ):
                    with suppress(WorkflowRunNotFoundError):
                        await self.check_budget(run)
                return
            if places is not None and places.epoch == epoch:
                places.working.discard(key)
            with suppress(WorkflowRunNotFoundError):
                await self.check_budget(run, settled_key=key)
            self.drop_slot(run_id, None, epoch=epoch)
            await self.restate(run_id)
            cond.notify_all()

    async def reacquire_place(self, run_id: str, key: str, places: _Places | None) -> None:
        """Reclaim a slot only in the pool it was yielded from, with priority over queued calls."""
        if places is None:
            return

        def owns_pool() -> bool:
            state = self._runs.get(run_id)
            return not self.closed and state is not None and state.places is places

        async def active() -> bool:
            return owns_pool() and not await self.run_ended(run_id) and owns_pool()

        async with (cond := self.condition(run_id)):
            if not await active():
                return
            if key in places.working or len(places.working) < places.limit:
                places.working.add(key)
                return
            places.waking += 1
            try:
                while len(places.working) >= places.limit and await active():
                    await self.wait_for_change(cond)
                if await active():
                    places.working.add(key)
            finally:
                places.waking -= 1
                self.drop_slot(run_id, None, epoch=places.epoch)

    @asynccontextmanager
    async def yield_slot(
        self,
        run_id: str,
        key: str,
        *,
        places: _Places | None,
        before_reacquire: Callable[[], Awaitable[object]] | None = None,
        after_reacquire: Callable[[], Awaitable[object]] | None = None,
    ) -> AsyncIterator[None]:
        """Run a slot-yielding wait, preserving paused state on `CancelledError` and reacquiring on normal exit."""
        cancelled = False
        try:
            yield
        except asyncio.CancelledError:
            cancelled = True
            raise
        finally:
            if not cancelled:
                if before_reacquire is not None:
                    await before_reacquire()
                await self.reacquire_place(run_id, key, places)
                if after_reacquire is not None:
                    await after_reacquire()

    async def start_queued(self, run_id: str, key: str, start: Callable[[], Awaitable[object]], epoch: int) -> None:
        """Start a call that waited for a place, under the run's lock, again while its agent cannot be decided yet."""
        try:
            while True:
                try:
                    async with self.condition(run_id):
                        state = self._runs.get(run_id)
                        if state is None or state.stopping or (places := state.places) is None or places.epoch != epoch:
                            return
                        run = await run_blocking_until_complete(self.store.get_run, run_id)
                        if self.closed or state.places is not places:
                            return
                        places.working.discard(key)
                        if await self.check_budget(run):
                            return
                        places.working.add(key)
                        if isinstance(result := await start(), NodeReceipt):
                            self.wake_node(run_id, result.id)
                    break
                except ScriptRuntimeUnavailableError:
                    # The bot of the call's agent is still starting, or its owner's access is not known yet.
                    await asyncio.sleep(RECHECK_SECONDS)
        except SupersededAttemptError:
            # The run moved on: what it left queued is the next attempt's to run.
            self.drop_slot(run_id, key, epoch=epoch)
        except BaseException:
            await run_coroutine_until_complete(self._drop_unclaimed_slot(run_id, key, epoch))
            raise
        await self.notify(run_id)

    async def check_budget(self, run: WorkflowRun, *, settled_key: str | None = None) -> bool:
        """Refuse new work at the run's or an ancestor's cap; let in-flight work and clean reports finish."""
        if not self._has_live_budget(run):
            return False
        run_id, epoch = run.run_id, run.epoch
        state = self._runs.get(run_id)
        places = state.places if state is not None else None
        places = places if places is not None and places.epoch == epoch else None
        if (cutoff := await asyncio.to_thread(budget_exceeded, self.store, run)) is None:
            if places is not None:
                places.budget_recheck = False
            return False
        if places is not None:
            places.queued.clear()
        if self.is_stopping(run_id) or (places is not None and (places.working or places.waking)):
            return True
        if settled_key is not None:
            can_report = await asyncio.to_thread(self._can_report_over_budget, run_id, run.attempt, settled_key)
            if can_report:
                if places is not None:
                    places.budget_recheck = False
                return True
        if await self.defer_budget_stop(run):
            return True
        self.cancel_as_task(
            run_id,
            reason=cutoff.reason,
            state=WorkflowRunState.INTERRUPTED,
            epoch=epoch,
            budget_stop=True,
        )
        return True

    def _can_report_over_budget(self, run_id: str, attempt: int, settled_key: str) -> bool:
        """Check for a clean settlement without blocking replay of inherited agent jobs."""
        snapshot = self.store.nodes(run_id, light=True)
        if not self._attempt_completed_cleanly(snapshot, attempt):
            return False
        # Inherited jobs and expired timers may just be waiting for replay to reconcile them.
        return any(n.key == settled_key and n.state is WorkflowNodeState.COMPLETED for n in snapshot) and all(
            (n.handle is not None and n.handle.kind == "job")
            or (n.kind == "sleep" and n.state is WorkflowNodeState.WAITING and nodes.sleep_remaining(n) <= 0)
            for n in snapshot
            if n.attempt != attempt and n.state in LIVE_NODE_STATES
        )

    async def budget_stop_for_report(self, run: WorkflowRun) -> str | None:
        """Return the cost-limit stop reason if *run* is over budget without a clean current-attempt drain."""
        if not self._has_live_budget(run):
            return None
        if (cutoff := await asyncio.to_thread(budget_exceeded, self.store, run)) is None:
            return None
        snapshot = await asyncio.to_thread(self.store.nodes, run.run_id, light=True)
        return None if self._attempt_completed_cleanly(snapshot, run.attempt) else cutoff.reason

    def _has_live_budget(self, run: WorkflowRun) -> bool:
        return run.state in SERVED_RUN_STATES and (
            run.max_cost_usd is not None or run.parent_run_id is not None or run.run_id in self._budget_bindings
        )

    @staticmethod
    def _attempt_completed_cleanly(snapshot: Sequence[WorkflowNode], attempt: int) -> bool:
        return all(n.state is WorkflowNodeState.COMPLETED for n in snapshot if n.attempt == attempt)

    async def defer_budget_stop(self, run: WorkflowRun) -> bool:
        """Under the run lock, remember to recheck the cap if work still needs to drain."""
        places = self.places_for(run)
        places.budget_recheck = bool(places.working or places.waking or await self._has_in_flight_work(run.run_id))
        return places.budget_recheck

    def _live_work(self, run_id: str) -> tuple[list[str], list[tuple[str, str]]]:
        jobs = [
            node.handle.ref
            for node in self.store.nodes(run_id, include_stale=True, light=True)
            if node.state in LIVE_NODE_STATES and node.handle is not None and node.handle.kind == "job"
        ]
        return jobs, self.store.live_owned_runs(run_id)

    def _is_current_epoch(self, run_id: str, epoch: int) -> bool:
        """Check whether a slot pool still belongs to the current attempt."""
        with suppress(WorkflowRunNotFoundError):
            return self.store.get_run(run_id).epoch == epoch
        return False

    async def _has_in_flight_work(self, run_id: str) -> bool:
        """Check for live jobs and nested calls a stop would reach, even without a slot in this run."""
        runtime = self.agents()
        seen = {run_id}
        pending = [run_id]
        while pending:
            jobs, children = await asyncio.to_thread(self._live_work, pending.pop())
            if any(works(runtime, job) for job in jobs):
                return True
            for child_id, _ in children:
                if child_id in seen:
                    continue
                seen.add(child_id)
                if (
                    (child_state := self._runs.get(child_id)) is not None
                    and (child_places := child_state.places) is not None
                    and (child_places.working or child_places.waking)
                    and await asyncio.to_thread(self._is_current_epoch, child_id, child_places.epoch)
                ):
                    return True
                pending.append(child_id)
        return False

    async def _recheck_budget(self, run: WorkflowRun) -> None:
        """Revisit a budget stop deferred by work that might finish without releasing a slot here."""
        run_id = run.run_id
        state = self._runs.get(run_id)
        if state is None or (places := state.places) is None or places.epoch != run.epoch or not places.budget_recheck:
            return
        condition = self.condition(run_id)
        # Posting a question can hold the lock; maintenance must move on without dropping the check.
        try:
            async with asyncio.timeout(0):
                await condition.acquire()
        except TimeoutError:
            if self.closed:
                return
            if places.budget_recheck_running:
                places.budget_recheck_again = True
            else:
                places.budget_recheck_running = True
                self.spawn(run_id, self._deferred_budget_recheck(run_id, places))
            return
        try:
            await self._recheck_budget_locked(run_id, places)
        finally:
            condition.release()

    async def _deferred_budget_recheck(self, run_id: str, places: _Places) -> None:
        try:
            while True:
                async with self.condition(run_id):
                    await self._recheck_budget_locked(run_id, places)
                if not places.budget_recheck_again:
                    return
                places.budget_recheck_again = False
        except Exception:
            logger.exception("workflow_budget_recheck_failed", run_id=run_id)
        finally:
            places.budget_recheck_running = places.budget_recheck_again = False

    async def _recheck_budget_locked(self, run_id: str, places: _Places) -> None:
        with suppress(WorkflowRunNotFoundError):
            current = await run_blocking_until_complete(self.store.get_run, run_id)
            if (
                (state := self._runs.get(run_id)) is not None
                and current.epoch == places.epoch
                and state.places is places
                and places.budget_recheck
                and not (places.working or places.waking or self.is_stopping(run_id))
            ):
                await self.check_budget(current)

    async def restate(self, run_id: str) -> None:
        """Show the run as waiting while a call waits for a person or timer and none runs, and as running otherwise.

        Time spent waiting is no working time, so the change charges what the run used up to it. The caller holds
        the run's lock. The clock and the time of the last charge are read and written here, on the loop: the
        thread that looks at the run is handed both.
        """
        now = self.clock()
        state = self._runs.get(run_id)
        since = now if state is None or state.charged_at is None else state.charged_at
        if await asyncio.to_thread(self._restated, run_id, (since, now)):
            self._record_charge(run_id, now)

    def _restated(self, run_id: str, span: tuple[float, float]) -> bool:
        """Save the state the run has now and what it used in *span*; return whether its state changed."""
        with suppress(SupersededAttemptError, WorkflowRunStoreError):
            run = self.store.get_run(run_id)
            if run.state in SERVED_RUN_STATES:
                states = self.store.node_states(run_id)
                st = self._runs.get(run_id)
                places = None if st is None else st.places
                blocked = places is not None and len(places.working) >= places.limit
                # A queued call behind full approval-held slots cannot start until a person acts.
                working = states & UNSETTLED_NODE_STATES - ({WorkflowNodeState.QUEUED} if blocked else set())
                waits = WorkflowNodeState.WAITING in states and not working
                next_state = WorkflowRunState.WAITING if waits else WorkflowRunState.RUNNING
                if next_state is not run.state:
                    left = self._time_left(run, span)
                    self.store.update_run(
                        run_id,
                        run.epoch,
                        when=SERVED_RUN_STATES,
                        state=next_state,
                        runtime_seconds_left=run.runtime_seconds_left if left is None else left,
                    )
                    return True
        return False

    def _time_left(self, run: WorkflowRun, span: tuple[float, float] | None = None) -> float | None:
        """Return the working time *run* has left after what it used since the last charge, or None when unchanged.

        Only a running run uses any, up to where its script ended: time spent waiting, starting or
        ended is not charged, and neither is the time until somebody looked at a script that had ended. Off the
        loop, *span* is the time of the last charge and now, which the caller read there and records itself.
        """
        if span is None:
            now = self.clock()
            state = self._state(run.run_id)
            since = now if state.charged_at is None else state.charged_at
            self._record_charge(run.run_id, now)
        else:
            since, now = span
        if run.state is not WorkflowRunState.RUNNING or run.runtime_seconds_left is None:
            return None
        with suppress(ScriptRunNotFoundError):
            if ended := self.scripts.store.get_run(run.script_run_id or "").finished_at:
                now -= (datetime.now(UTC) - datetime.fromisoformat(ended)).total_seconds()
        return max(0.0, run.runtime_seconds_left - max(0.0, now - since))

    async def stamp(self, node: WorkflowNode, epoch: int, *, ignore: bool = False, **changes: object) -> bool:
        """Apply a fenced `update_node` off the event loop."""
        return await self._fenced(self.store.update_node, node, epoch, ignore, **changes)

    async def settle_node(self, node: WorkflowNode, epoch: int, *, ignore: bool = False, **changes: object) -> bool:
        """Apply a fenced `settle_node` off the event loop."""
        return await self._fenced(self.store.settle_node, node, epoch, ignore, **changes)

    async def refuse_dispatch(
        self,
        node: WorkflowNode,
        epoch: int,
        error: dict[str, object],
        *,
        dirty_after: bool = False,
        links: dict[str, str] | None = None,
    ) -> NodeReceipt:
        """Record a refusal before dropping the slot and reading the persisted receipt."""
        state = WorkflowNodeState.FAILED
        settled = await self.settle_node(node, epoch, state=state, error=error, dirty_after=dirty_after, links=links)
        if not settled and not node.seq:
            refused = replace(
                node,
                state=state,
                error=error,
                ended_at=utc_timestamp(),
                links=node.links | (links or {}),
            )
            await asyncio.to_thread(self.store.put_node, refused, epoch, dirty_after=True)
        self.drop_slot(node.run_id, node.key, epoch=epoch)
        saved = await run_blocking_until_complete(self.store.get_node, node.run_id, node.key)
        return receipt(cast("WorkflowNode", saved))

    async def _fenced(self, op: Callable[..., bool], n: WorkflowNode, epoch: int, ignore: bool, **kw: object) -> bool:
        try:
            changed = await asyncio.to_thread(op, n.run_id, n.key, n.generation, epoch, **kw)
        except SupersededAttemptError:
            if not ignore:
                raise
            return False
        if changed:
            self.wake_node(n.run_id, f"n{n.seq}")
        return changed

    def authorize(self, run: WorkflowRun, grant: ScriptToolGrant | None = None) -> ToolExecutionContext | str | None:
        """Say whether *run* may act now: its owner's live context, why not, or None while that cannot be said yet.

        The one check before an attempt starts and before any call of the run is made, a tool's, an agent's or
        one that starts or resumes a run inside. The run's saved ceiling must keep the tool *grant* names, so a run
        never has more than the turn that started or resumed it. Its owner must have its access as the live runtime
        answers it now (`owner_access`): the agent the run is named for still has the toolkit and may still answer
        the requester, and the bot that serves the run is still in the run's room.
        """
        kept = cast("list[str] | None", (run.persona or {}).get("tools"))
        tool = (grant.toolkit_name, grant.function_name) if grant is not None and kept is not None else None
        if tool is not None and not persona_allows(tuple(kept or ()), *tool):
            return f"{tool[0]}.{tool[1]} is not a tool of the agent that started this run."
        access = self.owner_access(run)
        if access is None or access == "pending":
            return None
        return NO_ACCESS if access == "revoked" else with_derived_turn_restrictions(access, run.turn_restrictions)

    def admit(
        self,
        run: WorkflowRun,
        caller: ToolExecutionContext | None = None,
        limits: WorkflowLimits | None = None,
    ) -> tuple[ToolExecutionContext, WorkflowLimits] | str | None:
        """Say what the next attempt of *run* starts with now, why it gets none, or None while that cannot be said yet.

        The one check of a start, a person's resume and a replay after an interruption: asked before a resume
        changes anything, and again under the run's lock right before any attempt starts. Every attempt runs in the
        conversation the run was started in, and needs the saved owner's access there as the live runtime answers it
        now: the serving bot synced and in the room, the requester allowed, the agent with its `workflow` toolkit. A
        first attempt and a resume that *caller* makes from there then start with the caller's own context and
        *limits*. A run that waits has working time left, and has not replayed too often without finishing a call.
        """
        replay = run.state is WorkflowRunState.STARTING and run.script_run_id is not None
        context = self.authorize(run)
        if context is None or isinstance(context, str):
            return context
        if (
            caller is not None
            and not replay
            and (run.room_id, run.thread_root_event_id)
            == (
                durable_conversation_scope(caller.execution_identity),
                caller.execution_identity.resolved_thread_id,
            )
        ):
            context = with_derived_turn_restrictions(caller, context.turn_restrictions)
            resolved_limits = limits or self.owner_limits(caller, run.agent_name)
        else:
            if caller is not None:
                context = with_derived_turn_restrictions(context, caller.turn_restrictions)
            resolved_limits = self.owner_limits(context, run.agent_name)
        if run.state is WorkflowRunState.STARTING and run.runtime_seconds_left == 0:
            return OUT_OF_TIME.format(hours=resolved_limits.max_runtime_hours)
        if replay and run.idle_resumes >= _MAX_IDLE_RESUMES:
            return _IDLE.format(attempts=_MAX_IDLE_RESUMES)
        return context, resolved_limits

    async def launch(
        self,
        run_id: str,
        caller: ToolExecutionContext | None = None,
        limits: WorkflowLimits | None = None,
        *,
        owner: str | None = None,
        epoch: int | None = None,
        recovering: bool = False,
    ) -> WorkflowRun:
        """Start the attempt a run waits for, if `admit` allows one now; a refusal ends the run with the reason.

        Whoever launches names the *owner* it launches for, and the pass the *epoch* it judged the run at: a run
        that another invocation took since is left to that one.

        The engine owns a launch once it began: a caller that goes away leaves no process its run does not name, and
        only the engine's stop ends a launch, which leaves the run starting for the next primary. The run also stays
        as it is, for whoever launches it to try again, while `admit` cannot answer or the script runtime refuses
        a replay. A `ScriptRuntimeNotReadyError` also leaves the run in `STARTING` when a job, a `turn:` direct-reply
        waiter, a nested caller, or recovery can retry it.
        """
        if self.closed:
            return await run_blocking_until_complete(self.store.get_run, run_id)
        launcher = asyncio.current_task()

        def retry_not_ready() -> bool:
            return recovering or task_is_process_shutdown(launcher)

        task = self.spawn(None, self._launch(run_id, caller, limits, owner, epoch, retry_not_ready))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            # The shielded launch can outlive the caller and its shutdown tag.
            recovering = retry_not_ready()
            if not task.cancelled() or (launcher is not None and launcher.cancelling()):
                raise
            # The stopping engine ended the launch; the run stays as it is, for the next primary to start.
            return await run_blocking_until_complete(self.store.get_run, run_id)

    async def _launch(
        self,
        run_id: str,
        caller: ToolExecutionContext | None,
        limits: WorkflowLimits | None,
        owner: str | None,
        epoch: int | None,
        retry_not_ready: Callable[[], bool],
    ) -> WorkflowRun:
        # Held until the run names the attempt: the new process's first request waits instead of being refused, and
        # a stop finds either no attempt or the one it has to end.
        async with self.condition(run_id):
            run = await run_blocking_until_complete(self.store.get_run, run_id)
            # A reserved run gets one attempt from one launch; a run that was launched or has ended gets none, a
            # stopping engine starts none, and neither does a launcher whose run moved on to another owner.
            moved = owner not in (None, run.owner) or epoch not in (None, run.epoch)
            waits = run.state is WorkflowRunState.STARTING and not self.closed and not moved
            admitted = self.admit(run, caller, limits) if waits else None
            if admitted is None:
                return run
            # An attempt that follows one an interruption ended counts toward the idle limit; a first attempt, or
            # one a person's resume asked for, follows none.
            state, refusal, replay = WorkflowRunState.INTERRUPTED, admitted, run.script_run_id is not None
            needs_binding = run_id not in self._budget_bindings
            budget_cutoff = None
            if isinstance(admitted, tuple):
                await self.ensure_run_budget(run)
                # Recovery can replay cached nodes and return a clean report even at the cap.
                budget_cutoff = None if replay else await asyncio.to_thread(budget_exceeded, self.store, run)
            if isinstance(admitted, tuple) and budget_cutoff is None:
                context, limits = admitted
                try:
                    with entity_ai_policy_scope(context.current_config, run.agent_name):
                        attempt = await self.scripts.run(
                            context,
                            source=run.source,
                            workflow_run_id=run_id,
                            # Resuming a refused first launch advances the epoch, not the attempt.
                            fresh_attempt=run.attempt == 0 and run.epoch == 0,
                            resource_profile=cast("ScriptResourceProfileName | None", run.resource_profile),
                            limits=ScriptRunLimits(max_tool_calls_per_minute=limits.max_tool_calls_per_minute),
                        )
                except Exception as exc:
                    run_state = self._state(run_id)
                    if not run_state.refused:
                        logger.warning("workflow_launch_refused", run_id=run_id, error=str(exc))
                    run_state.refused = True
                    # Reload fences launches before revoking the parent, so a nested run need not be handed off yet.
                    if replay or (
                        isinstance(exc, ScriptRuntimeNotReadyError)
                        and (
                            run.job_id is not None
                            or (run.owner or "").startswith("turn:")
                            or nested_owner_parent(run.owner, run.parent_run_id) is not None
                            or retry_not_ready()
                        )
                    ):
                        if needs_binding:
                            self.unbind_run_budget(run_id)
                        return run
                    state, refusal = WorkflowRunState.FAILED, str(exc)
                else:
                    return await self._begin(run, attempt, limits.max_runtime_hours)
        # The gate is free again, which ending a run takes.
        if budget_cutoff is not None:
            return await self.end_run(run, WorkflowRunState.INTERRUPTED, budget_cutoff.reason, budget_stop=True)
        return await self.end_run(run, state, cast("str", refusal))

    async def _begin(self, run: WorkflowRun, attempt: ScriptRunRecord, hours: float) -> WorkflowRun:
        """Name the started *attempt* as the next one of *run*; the caller holds the run's lock."""
        # Before the run reads `running`, so whoever sees that state sees its time counted from here.
        self._record_charge(run.run_id, self.clock())
        begin = partial(
            self.store.update_run,
            run.run_id,
            run.epoch,
            when={WorkflowRunState.STARTING},
            state=WorkflowRunState.RUNNING,
            attempt=run.attempt + 1,
            script_run_id=attempt.run_id,
            idle_resumes=run.idle_resumes + (run.script_run_id is not None),
            turn_restrictions=attempt.turn_restrictions,
        )
        try:
            launched = await asyncio.to_thread(begin)
        except SupersededAttemptError:
            # The run moved on while its process started, so nothing names this attempt: stop it.

            async def stop_superseded() -> WorkflowRun:
                latest = await asyncio.to_thread(self.store.get_run, run.run_id)
                await self.scripts.revoke(attempt.run_id, reason=latest.error or latest.state.value)
                await self.scripts.reconcile_durable(run_id=attempt.run_id)
                return latest

            # A shutdown during the read must not leave the just-started attempt unrevoked.
            launched = await run_coroutine_until_complete(stop_superseded())
            if (state := self._runs.get(run.run_id)) is not None:
                state.charged_at = None
                self._gc(run.run_id)
        else:
            self.launched[attempt.run_id] = launched.epoch
            self.spawn(run.run_id, self.watch_time(run.run_id, launched.epoch, hours))
        return launched

    async def cancel(
        self,
        run_id: str,
        *,
        reason: str,
        state: WorkflowRunState = WorkflowRunState.CANCELLED,
        owner: str | None = None,
        epoch: int | None = None,
        budget_stop: bool = False,
    ) -> WorkflowRun:
        """Revoke the run's attempt, end its process and end the run in *state*; completed nodes stay saved.

        An attempt that ended before the stop ends the run as it did. With *owner*, only a run that is still that
        invocation's is stopped, and with *epoch* only that attempt: a run that a resume took since is left. A stop
        wins against a launch: when the run got an attempt before the stop's write, that attempt is stopped too.
        A *budget_stop* reports the spend after the jobs' usage has been reconciled.
        """
        async with self.condition(run_id):
            run = await run_blocking_until_complete(self.store.get_run, run_id)
        while run.state not in TERMINAL_RUN_STATES and owner in (None, run.owner) and epoch in (None, run.epoch):
            # Before anything of the run is stopped: the place a stopped call gives up starts no queued one.
            run_state = self._state(run_id)
            run_state.places = None
            if run_state.stop_intent is None or run_state.stop_intent[0] != run.epoch:
                run_state.stop_intent = (run.epoch, state, reason, budget_stop)
            _, stopped, why, for_budget = run_state.stop_intent
            outcome: tuple[WorkflowRunState, str | None] = (stopped, why)
            # A run that waits for its next attempt has no process: how its last one ended says nothing about this stop.
            if run.script_run_id is not None and run.state is not WorkflowRunState.STARTING:
                try:
                    await self.scripts.revoke(run.script_run_id, reason=why)
                    attempt = await self.scripts.reconcile_durable(run_id=run.script_run_id)
                except ScriptRunNotFoundError:
                    attempt = None
                if attempt is None or attempt.state in TERMINAL_SCRIPT_RUN_STATES:
                    # The same rule as the maintenance pass: an attempt that ended before the stop ends as it did.
                    current = await run_blocking_until_complete(self.store.get_run, run_id)
                    outcome = _run_outcome(current, attempt, stopped=stopped)
            run = await self.end_run(run, *outcome, budget_stop=for_budget and outcome == (stopped, why))
        return run

    def cancel_as_task(self, run_id: str, **how: Any) -> asyncio.Task[WorkflowRun]:  # noqa: ANN401 - forwards to cancel
        """Stop a run as the engine's own task, for a caller with less time than the end of a run may take."""

        def failed(ended: asyncio.Task[WorkflowRun]) -> None:
            error = None if ended.cancelled() else ended.exception()
            if error is not None and not isinstance(error, WorkflowRunNotFoundError):
                logger.error("workflow_run_stop_failed", run_id=run_id, exc_info=error)

        task = self.spawn(run_id, self.cancel(run_id, **how))
        task.add_done_callback(failed)
        return task

    def job_stop(self, run: WorkflowRun, reason: str) -> dict[str, Any]:
        """Return how the run of a stopped job ends: with *reason*, or interrupted for the access its owner lost."""
        if self.owner_access(run) == "revoked":
            return {"state": WorkflowRunState.INTERRUPTED, "reason": NO_ACCESS}
        return {"reason": reason}

    async def _stop_agents(self, run: WorkflowRun) -> None:
        """Ask every agent of the ending *run*, and every run inside it, to stop, and wait for all of them together.

        The run is marked under its lock, so it takes no call from then on, and the lock is not held for the wait.
        The end of a job says what its turn did, which `end_run` reads then; one deadline is for all the jobs.
        """
        async with (cond := self.condition(run.run_id)):
            current = await run_blocking_until_complete(self.store.get_run, run.run_id)
            if current.epoch != run.epoch or current.state in TERMINAL_RUN_STATES:
                return
            state = self._state(run.run_id)
            # Before any call of the run is stopped: the place it gives up starts no call that waited for one.
            state.stopping, state.places = True, None
            cond.notify_all()
            jobs, children = await asyncio.to_thread(self._live_work, run.run_id)
        deadline = asyncio.get_running_loop().time() + _STOP_SECONDS
        runtime = self.agents()
        # Ignore back-edges on this stop chain, without skipping an independent caller's stop.
        visiting = _STOPPING_RUNS.get() | {run.run_id}
        token = _STOPPING_RUNS.set(visiting)
        try:
            await asyncio.gather(
                *(
                    self.cancel(child_id, owner=owner, reason=RUN_ENDED)
                    for child_id, owner in children
                    if child_id not in visiting
                ),
                *(runtime.jobs.request_cancel(job) for job in jobs if runtime is not None),
            )
        finally:
            _STOPPING_RUNS.reset(token)
        with suppress(TimeoutError):
            async with asyncio.timeout_at(deadline):
                while any(works(runtime, job) for job in jobs):  # noqa: ASYNC110 - no event for job end
                    await asyncio.sleep(_STOP_POLL_SECONDS)

    async def _stop_and_reconcile(self, run: WorkflowRun, *, ended: bool) -> WorkflowRun:
        """Cancel per-run tasks and reconcile live nodes whose handles do not outlive this boundary."""
        if (run_state := self._runs.get(run.run_id)) is not None:
            # Before any call of the run is stopped: the place it gives up starts no call that waited for one.
            run_state.places = None
            mine = set(run_state.tasks)
            if ended:
                run_state.tasks.clear()
            # The wait for a timed agent outlives the attempt: it stops the turn on time while no attempt waits.
            kept = () if ended else [task for task in mine if task.get_name().startswith(TIMED_PREFIX)]
            tasks = mine - {asyncio.current_task(), *kept}
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        current = await run_blocking_until_complete(self.store.get_run, run.run_id)
        for node in await asyncio.to_thread(self.store.nodes, run.run_id, include_stale=True, light=True):
            if node.state not in LIVE_NODE_STATES:
                continue
            # Agent jobs, nested runs, questions and timers survive an attempt, not the run.
            outlives = node.kind in ATTEMPT_DURABLE_WAITS or (
                node.handle is not None and node.handle.kind in ("job", "run")
            )
            if not ended and outlives:
                continue
            if (full := await asyncio.to_thread(self.store.get_node, run.run_id, node.key)) is not None:
                await nodes.reconcile(self, current, full, run.epoch, stop=ended)
        return current

    def _clear_stop_intent(self, run: WorkflowRun) -> None:
        if (
            (run_state := self._runs.get(run.run_id)) is not None
            and (intent := run_state.stop_intent) is not None
            and (intent[0] < run.epoch or (intent[0] == run.epoch and run.state in TERMINAL_RUN_STATES))
        ):
            run_state.stop_intent = None
            self._gc(run.run_id)

    async def end_run(  # noqa: C901
        self,
        run: WorkflowRun,
        state: WorkflowRunState,
        error: str | None,
        *,
        finished_at: str | _Unset | None = _UNSET,
        previous_source_digest: str | _Unset | None = _UNSET,
        budget_stop: bool = False,
    ) -> WorkflowRun:
        """End *run*: stop its node tasks, read each unsettled node from its handle, store the state, wake waiters.

        A run that ends for good first stops its agents (`_stop_agents`), so each node is read from a job that has
        ended. With the state `starting` only the run's attempt is over. A run that has ended, or that moved on
        from the epoch *run* has, is returned as it is: what was decided about *run* says nothing about it.
        """
        cond = self.condition(run.run_id)
        release_resources = False
        try:
            if state in TERMINAL_RUN_STATES:
                # Without the lock, which the wait for the run's agents must not hold.
                await self._stop_agents(run)
            # Held to the run's last write, so no call is admitted between the look at its nodes and its end.
            async with cond:
                current = await run_blocking_until_complete(self.store.get_run, run.run_id)
                if current.epoch != run.epoch or current.state in TERMINAL_RUN_STATES:
                    self._clear_stop_intent(current)
                    release_resources = current.state in TERMINAL_RUN_STATES
                    return current
                ended = state in TERMINAL_RUN_STATES
                current = await self._stop_and_reconcile(run, ended=ended)
                # Reconciliation may have recorded spend from jobs that finished without a watcher.
                budget_cutoff = await asyncio.to_thread(budget_exceeded, self.store, current) if budget_stop else None
                if state is WorkflowRunState.COMPLETED:
                    # What the completed script no longer reaches leaves the run's current view.
                    await asyncio.to_thread(self.store.mark_stale, run.run_id, run.epoch)
                at = current.finished_at or utc_timestamp() if finished_at is _UNSET else finished_at
                left = self._time_left(current)
                attempt = current.script_run_id or ""

                binding = self._budget_bindings.get(run.run_id)

                def forget(written: asyncio.Future[WorkflowRun]) -> None:
                    if not written.cancelled() and written.exception() is None:
                        self._clear_stop_intent(written.result())
                        self.launched.pop(attempt, None)
                        self._wake_run_nodes(run.run_id)
                        if (
                            written.result().state in TERMINAL_RUN_STATES
                            and self._budget_bindings.get(run.run_id) is binding
                        ):
                            self.unbind_run_budget(run.run_id, settled_scope_key=written.result().budget_scope_key)

                # A terminal cutoff supersedes the first node stop atomically with the run ending.
                commit_end = partial(
                    self.store.update_run,
                    run.run_id,
                    run.epoch,
                    state=state,
                    error=error if budget_cutoff is None else budget_cutoff.reason,
                    finished_at=at,
                    runtime_seconds_left=current.runtime_seconds_left if left is None else left,
                    previous_source_digest=(
                        current.previous_source_digest if previous_source_digest is _UNSET else previous_source_digest
                    ),
                    **({"budget_stop": budget_cutoff.limit.facts()} if budget_cutoff is not None else {}),
                )
                commit_end = partial(commit_end, status_text=None) if state is WorkflowRunState.STARTING else commit_end
                end = asyncio.ensure_future(asyncio.to_thread(commit_end))
                # What is kept per attempt goes with the write: a task cancelled at the commit leaves none of it behind.
                end.add_done_callback(forget)
                ended_run = await asyncio.shield(end)
                release_resources = ended_run.state in TERMINAL_RUN_STATES
                if (run_state := self._runs.get(run.run_id)) is not None:
                    run_state.charged_at, run_state.refused = None, False
                cond.notify_all()
                if ended_run.state in TERMINAL_RUN_STATES and ended_run.parent_run_id is not None:
                    await self._settle_group(ended_run)
        finally:
            holder = self._pop_worker_resources(run.run_id) if release_resources else None
            if (run_state := self._runs.get(run.run_id)) is not None:
                run_state.stopping = False
                self._gc(run.run_id)
            if holder is not None:
                await run_coroutine_until_complete(holder.release_parent())
        return ended_run

    async def _settle_group(self, child: WorkflowRun) -> None:
        """Show how the nested run *child* ended on its group in the run it is in.

        Only the group's row is written, under the outer run's epoch and without its lock, which the end of the
        outer run holds while it ends this one.
        """
        ends = {
            WorkflowRunState.COMPLETED: WorkflowNodeState.COMPLETED,
            WorkflowRunState.CANCELLED: WorkflowNodeState.CANCELLED,
        }
        end = ends.get(child.state, WorkflowNodeState.FAILED)
        error: dict[str, object] | None = (
            None if end is WorkflowNodeState.COMPLETED else {"kind": child.state.value, "message": child.error}
        )
        with suppress(SupersededAttemptError, WorkflowRunStoreError):
            outer = await run_blocking_until_complete(self.store.get_run, str(child.parent_run_id))
            key = f"{child.parent_node_key}/{child.run_id}"
            if (group := await run_blocking_until_complete(self.store.get_node, outer.run_id, key)) is not None:
                await self.settle_node(group, outer.epoch, state=end, error=error)

    async def watch_time(self, run_id: str, epoch: int, hours: float) -> None:
        """Save the working time the attempt that began with *epoch* uses, and stop it when none is left."""
        left = (await run_blocking_until_complete(self.store.get_run, run_id)).runtime_seconds_left
        with suppress(SupersededAttemptError):
            while left is not None and left > 0:
                await asyncio.sleep(min(_CHARGE_SECONDS, left))
                # Under the run's lock, as a change of the run's state charges it: the time left is read and written
                # by one of them at a time, so neither takes the same time off twice or writes back an older time.
                async with self.condition(run_id):
                    run = await run_blocking_until_complete(self.store.get_run, run_id)
                    if (left := self._time_left(run)) is not None:
                        run = await asyncio.to_thread(self.store.update_run, run_id, epoch, runtime_seconds_left=left)
                left = run.runtime_seconds_left
            if left is not None:
                # An attempt that had ended already is judged as the pass judges it, before the run is stopped.
                await self.settle(await run_blocking_until_complete(self.store.get_run, run_id), replay=True)
                msg = OUT_OF_TIME.format(hours=hours)
                await self.cancel(run_id, reason=msg, state=WorkflowRunState.INTERRUPTED, epoch=epoch)

    async def resumable(
        self,
        run_id: str,
        caller: ToolExecutionContext,
        rerun: Sequence[str] = (),
        limits: WorkflowLimits | None = None,
        *,
        max_cost_usd: float | None = None,
        epoch: int | None = None,
    ) -> tuple[frozenset[str], float]:
        """Check a resume, returning the rerun keys and the spend already counted against its cost limit.

        A run that moved on from *epoch* or is still live is refused. An ID that names no call is refused by name,
        a run that reached its cost limit requires a higher `max_cost_usd`, and `admit` must allow a new attempt.
        """
        run = await run_blocking_until_complete(self.store.get_run, run_id)
        if epoch is not None and run.epoch != epoch:
            raise WorkflowRunStoreError(_TAKEN.format(run_id=run_id))
        if run.state not in TERMINAL_RUN_STATES:
            msg = f"Run {run_id} is still running. Cancel it first."
            raise WorkflowRunStoreError(msg)
        effective_limit = run.max_cost_usd if max_cost_usd is None else max_cost_usd
        spent = 0.0
        if effective_limit is not None:
            spent = (await run_blocking_until_complete(run_usage, self.store, run_id))["cost_usd"]
            if limit_reached(spent, effective_limit):
                msg = (
                    f"Run {run_id} has already spent ${usd(spent)} (limit ${usd(effective_limit)}). "
                    f"Pass max_cost_usd above ${usd(spent)} to resume it."
                )
                raise WorkflowRunStoreError(msg)
        keys = set()
        try:
            for node_id in rerun:
                node = await run_blocking_until_complete(nodes.node_by_id, self, run_id, str(node_id))
                keys.add(node.key)
        except LookupError as exc:
            raise WorkflowRunStoreError(str(exc)) from exc
        if not isinstance(admitted := self.admit(run, caller, limits), tuple):
            raise WorkflowRunStoreError(admitted or OWNER_NOT_READY)
        return frozenset(keys), spent

    async def reopen(
        self,
        run_id: str,
        context: ToolExecutionContext,
        *,
        source: str | None = None,
        rerun: Sequence[str] = (),
        max_cost_usd: float | None = None,
        limits: WorkflowLimits | None = None,
        owner: str | None = None,
        job_id: str | None = None,
        epoch: int | None = None,
        persona: Mapping[str, object] | None = None,
    ) -> WorkflowRun:
        """Make an ended run ready for its next attempt, with the full working time; `launch` then starts it.

        The saved calls stay: the next attempt replays the script, with *source* when given, and reuses them, except
        the calls *rerun* names.

        Nothing changes before the resume takes the run (`resumable`), and it takes it in one write: the run becomes
        *owner*'s, the invocation that resumes it, with *job_id* when that is a job, names no attempt, and the calls
        of *rerun* are marked. A run that is *owner*'s already was taken by this same invocation, delivered again,
        and is returned as it is. *epoch* is the one the run had when the resume was accepted: a run that another
        resume took since, also one whose attempt never started, is refused, as is one over its owner's limit of
        live runs. A job was accepted with its request, so it waits here while `admit` cannot answer yet. *persona*
        is that of the turn the resume was accepted from: the run keeps what it, *context* and the run all keep.
        """
        run = await run_blocking_until_complete(self.store.get_run, run_id)
        if owner is not None and run.owner == owner:
            return run
        if epoch is not None and run.epoch != epoch:
            raise WorkflowRunStoreError(_TAKEN.format(run_id=run_id))
        expected_epoch = run.epoch if epoch is None else epoch
        limits = limits or self.owner_limits(context, run.agent_name)
        while job_id is not None and self.admit(run, context, limits) is None:  # noqa: ASYNC110 - access has no event
            await asyncio.sleep(RECHECK_SECONDS)
        text = run.source if source is None else source
        rerun_keys, _ = await self.resumable(
            run_id,
            context,
            rerun,
            limits,
            max_cost_usd=max_cost_usd,
            epoch=expected_epoch,
        )
        take = partial(
            self.store.update_run,
            run_id,
            expected_epoch,
            when=TERMINAL_RUN_STATES,
            rerun=rerun_keys,
            max_active=limits.max_concurrent_runs,
            state=WorkflowRunState.STARTING,
            source=text,
            source_digest=hashlib.sha256(text.encode()).hexdigest(),
            persona=ceiling(context, persona, run.persona),
            turn_restrictions=context.turn_restrictions.derived(),
            previous_source_digest=run.source_digest,
            max_cost_usd=run.max_cost_usd if max_cost_usd is None else max_cost_usd,
            runtime_seconds_left=limits.max_runtime_hours * 3600 if limits.max_runtime_hours else None,
            idle_resumes=0,
            owner=owner,
            job_id=job_id,
            script_run_id=None,
            status_text=None,
            result=None,
            error=None,
            budget_stop=None,
            finished_at=None,
        )
        try:
            async with self.condition(run_id):
                # Waited for also by a caller that is cancelled here, so the run it finds says whether it took it.
                if owner is not None and run.owner is not None and run.job_id is None:
                    report = await self.delivery(run)
                    kept = await run_blocking_until_complete(
                        partial(workflow_delivery_envelope, self.store, run, report=report, stop=run.budget_stop),
                    )
                    take = partial(take, kept_delivery=kept)
                reopened = await run_blocking_until_complete(take)
                await self.ensure_run_budget(reopened)
                return reopened
        except SupersededAttemptError:
            raise WorkflowRunStoreError(_TAKEN.format(run_id=run_id)) from None

    async def wait(
        self,
        run_id: str,
        launch: Callable[[], Awaitable[WorkflowRun]] | None = None,
        owner: str | None = None,
    ) -> WorkflowRun:
        """Return the run once it has ended.

        With *launch*, the waiter is the invocation that owns the run, *owner*: a job's operation, or a call that
        waits itself. It alone starts the run's attempts while it waits: whenever the run waits for one it calls
        *launch*, again after a moment when that started none. A run that another invocation took is not waited
        for: its report is that one's.
        """
        cond = self.condition(run_id)
        while True:
            async with cond:
                while True:
                    run = await run_blocking_until_complete(self.store.get_run, run_id)
                    if owner not in (None, run.owner):
                        raise WorkflowRunStoreError(_TAKEN.format(run_id=run_id))
                    if run.state in TERMINAL_RUN_STATES or (launch and run.state is WorkflowRunState.STARTING):
                        break
                    # The saved run decides: a wake only shortens the wait, since a writer cancelled at its commit
                    # sends none.
                    await self.wait_for_change(cond)
            if launch is None or run.state in TERMINAL_RUN_STATES:
                return run
            if (await launch()).state is WorkflowRunState.STARTING:
                await asyncio.sleep(RECHECK_SECONDS)

    async def attend(
        self,
        origin: str,
        reserve: Callable[[], Awaitable[WorkflowRun]],
        context: ToolRuntimeContext,
        limits: WorkflowLimits | None = None,
    ) -> WorkflowRun:
        """Reserve, launch and wait for a run that is no job, as one of the calls of *origin* that wait for it.

        When the last waiter leaves, the engine cancels its run unless shutdown, bot replacement or an
        auto-resumable workflow attempt handoff leaves it for recovery. *origin* is the owner recorded at
        reservation: a run taken by another invocation is neither waited for nor cancelled.
        """
        self._attending[origin] += 1
        reserving = asyncio.ensure_future(reserve())
        try:
            run = await wait_for_future_until_complete(reserving)
            # The call starts the run's attempt as a job's operation does, again while `admit` cannot answer yet.
            return await self.wait(run.run_id, partial(self.launch, run.run_id, context, limits, owner=origin), origin)
        finally:
            if not reserving.cancelled() and not reserving.exception():
                self._inline_runs[origin] = reserving.result().run_id
            self._attending -= Counter({origin: 1})
            stopping = (
                self.closed
                or context.orchestrator is None
                or not context.orchestrator.running
                or current_task_is_process_shutdown()
            )
            if not self._attending[origin] and (run_id := self._inline_runs.pop(origin, None)) and not stopping:
                # A run that ended is left as it ended.
                await run_coroutine_until_complete(self.cancel(run_id, reason=_ABANDONED, owner=origin))

    def attended(self, owner: str | None) -> bool:
        """Return whether a call of this primary waits for the run it owns as *owner*, and so starts its attempts."""
        return self._attending[owner] > 0

    async def settle(self, run: WorkflowRun, *, replay: bool = False) -> WorkflowRun:
        """End the attempt of *run* if its process has ended, and return the run as that leaves it.

        The run ends as the attempt and the script's report say. With *replay*, a run that an infrastructure
        interruption stopped waits for its next attempt instead, its working time charged up to here and no longer.
        A live attempt with a deferred budget stop gets another check once idle.
        """
        if run.state is WorkflowRunState.STARTING:
            return run
        try:
            attempt = await asyncio.to_thread(self.scripts.store.get_run, run.script_run_id or "")
        except ScriptRunNotFoundError:
            attempt = None
        if attempt is not None and attempt.state not in TERMINAL_SCRIPT_RUN_STATES:
            await self._recheck_budget(run)
            return run
        current = await run_blocking_until_complete(self.store.get_run, run.run_id)
        stopped, reason, for_budget = WorkflowRunState.CANCELLED, None, False
        if (
            (run_state := self._runs.get(run.run_id)) is not None
            and (intent := run_state.stop_intent) is not None
            and intent[0] == current.epoch
        ):
            _, stopped, reason, for_budget = intent
        state, error = _run_outcome(current, attempt, stopped=stopped)
        cancelled = attempt is not None and attempt.state is ScriptRunState.CANCELLED
        if replay and not cancelled and state is WorkflowRunState.INTERRUPTED and error in WORKFLOW_AUTO_RESUME_REASONS:
            # The attempt is over and the run is not: its nodes are settled, and the next attempt runs the same script.
            return await self.end_run(
                run,
                WorkflowRunState.STARTING,
                None,
                finished_at=None,
                previous_source_digest=run.source_digest,
            )
        budget_stop = for_budget and cancelled and (state, error) == (stopped, reason)
        return await self.end_run(run, state, error, budget_stop=budget_stop)

    async def close(self) -> None:
        """Stop the engine's own tasks and start no more; what was starting or unsettled stays for the next start."""
        self.closed = True
        tasks = [*self._admissions, *(task for st in self._runs.values() for task in st.tasks)]
        holders = [st.worker_resources for st in self._runs.values() if st.worker_resources is not None]
        self._admissions.clear()
        self._runs.clear()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for run_id in tuple(self._budget_bindings):
            self.unbind_run_budget(run_id)
        for holder in holders:
            with suppress(Exception):
                await run_coroutine_until_complete(holder.release_parent())

    async def nest(self, child: WorkflowRun) -> None:
        """Show the nested run *child* in the run it is in, as a group under the call that started it.

        The group belongs to the attempt that started it. The run itself is stopped by its current owner's end.
        """
        outer = await asyncio.to_thread(self.store.get_run, str(child.parent_run_id))
        key = f"{child.parent_node_key}/{child.run_id}"
        existing = await asyncio.to_thread(self.store.get_node, outer.run_id, key)
        links = {"child_run_id": child.run_id}
        parent = (
            await asyncio.to_thread(self.store.get_node, outer.run_id, child.parent_node_key)
            if child.parent_node_key is not None
            else None
        )
        if parent is not None:
            links["parent_generation"] = str(parent.generation)
            if (invoker := running_child_run()) is not None and invoker.child.workflow_branch == (
                parent.run_id,
                parent.key,
                parent.generation,
            ):
                links["parent_delegation_id"] = invoker.child.delegation_id
        group = WorkflowNode(
            run_id=outer.run_id,
            key=key,
            kind="group",
            lane=str(child.parent_node_key),
            idx=0,
            digest=child.source_digest,
            request={"op": "workflow"},
            generation=1 if existing is None else existing.generation + 1,
            state=WorkflowNodeState.RUNNING,
            handle=DispatchHandle("run", child.run_id, dispatched=True),
            attempt=outer.attempt,
            label=child.title or "workflow",
            started_at=utc_timestamp(),
            links=links,
        )
        with suppress(SupersededAttemptError):
            await asyncio.to_thread(self.store.put_node, group, outer.epoch)

    async def delivery(self, run: WorkflowRun) -> str:
        """Return what an ended run delivers to whoever started it: its report, or why it did not finish.

        A run that completed although calls of it failed, which its script caught, says so in a first line.
        """
        text = run.outcome_text()
        if run.state is not WorkflowRunState.COMPLETED:
            return text
        all_nodes = await asyncio.to_thread(self.store.nodes, run.run_id, light=True)
        bad = (WorkflowNodeState.FAILED, WorkflowNodeState.INDETERMINATE)
        failed = [f"n{node.seq}" for node in all_nodes if node.kind != "group" and node.state in bad]
        if not failed:
            return text
        named = ", ".join(failed[:_MAX_FAILED_NAMED]) + (", ..." if len(failed) > _MAX_FAILED_NAMED else "")
        calls = "call" if len(failed) == 1 else "calls"
        return (
            f"{len(failed)} {calls} failed, handled by script ({named}); "
            f'workflow_read(action="get", run_id=..., nodes="failed") shows them.\n\n{text}'
        )

    async def node_prompt(self, run_id: str, key: str | None, generation: int | None) -> str | None:
        """Return the initial prompt for a live agent node generation, or None once ended/stopped."""
        return await node_prompt(self, run_id, key, generation)

    async def node_work_left(self, run_id: str, key: str, generation: int, job_id: str) -> float | None:
        """Return the remaining working time of a live agent node job, or None if unbounded or gone."""
        return await node_work_left(self, run_id, key, generation, job_id)

    def poster(self, run: WorkflowRun) -> nio.AsyncClient | None:
        """Return the Matrix client that posts for *run*, or None while the run may not act."""
        return interactions.poster(self, run)

    async def answer(self, run_id: str, key: str, generation: int, answer_text: str) -> bool:
        """Complete an open question with *answer_text*."""
        return await interactions.answer(self, run_id, key, generation, answer_text)
