"""Workflow cost-ledger recovery and the engine's node admission fence."""

from __future__ import annotations

import asyncio
import math
from collections import defaultdict
from functools import partial
from typing import TYPE_CHECKING

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.budgets.limits import remaining_cost_usd
from mindroom.budgets.run_budget import (
    BudgetLimit,
    RunCostBudget,
    binding_budget_facts,
    current_run_cost_budget,
    lookup_workflow_budget_binding,
    register_workflow_budget,
    unregister_workflow_budget,
)
from mindroom.cancellation import current_task_is_process_shutdown
from mindroom.constants import WORKFLOW_RECEIPT_PREFIX
from mindroom.delegation.lifecycle import (
    DelegationPendingError,
    NodeAdmission,
    NodeAdmissionRefusal,
    running_child_id,
    saved_child_budget_limit,
)
from mindroom.workflow_runs.limits import budget_exceeded
from mindroom.workflow_runs.models import LIVE_NODE_STATES, TERMINAL_RUN_STATES, nested_owner_parent
from mindroom.workflow_runs.replay import RUN_ENDED
from mindroom.workflow_runs.store import WorkflowRunNotFoundError

if TYPE_CHECKING:
    from mindroom.budgets.run_budget import BudgetStatus
    from mindroom.delegation.state import DelegationChild
    from mindroom.llm.runs import RunRecord
    from mindroom.workflow_runs.agent_nodes import _BudgetCheckpoint
    from mindroom.workflow_runs.engine import WorkflowEngine
    from mindroom.workflow_runs.models import WorkflowNode, WorkflowRun
    from mindroom.workflow_runs.store import BudgetCallers, BudgetCharge, UsageSummary, UsageTotals, WorkflowRunStore

__all__ = ["BudgetRecovery"]

type _LiveTree = dict[str, tuple[WorkflowRun, BudgetCallers]]


def _live_tree(store: WorkflowRunStore, root: WorkflowRun) -> _LiveTree:
    """Read only current live owners, parent first. Saved usage is discovered separately."""
    live: _LiveTree = {root.run_id: (root, ())}
    pending = [root]
    for parent in pending:
        for run_id, owner in store.live_owned_runs(parent.run_id):
            if run_id in live:
                continue
            run = store.get_run(run_id)
            if run.owner != owner or run.state in TERMINAL_RUN_STATES:
                continue
            if (caller := store.budget_caller(run)) is not None and caller[0] == parent.run_id:
                live[run_id] = run, (caller, *live[parent.run_id][1])
                pending.append(run)
    return live


def _charge_scope(charge: BudgetCharge, path: BudgetCallers, tree: _LiveTree) -> tuple[str, str | None]:
    # A reopened run can have charges from a different invocation. Use the nearest live scope
    # whose path still matches that invocation, not the run's current caller for an old charge.
    scope, delegate = charge.run_id, None
    for index, (caller, invoker) in enumerate(path):
        if scope in tree and tree[scope][1] == path[index:]:
            break
        scope, delegate = caller, invoker
    return scope, delegate


class BudgetRecovery:
    """The engine's process-local budget registrations, shared across script RPC and recovered jobs."""

    def __init__(self, engine: WorkflowEngine) -> None:
        self.engine = engine
        self.store = engine.store
        self.bindings: dict[str, object] = {}
        self._lock = asyncio.Lock()

    def bind(
        self,
        run: WorkflowRun,
        budget: RunCostBudget | None,
        *,
        prior_spend_usd: float,
        standalone: bool = False,
    ) -> None:
        """Bind a fresh scope in the reserving caller's context."""
        parent = nested_owner_parent(run.owner, run.parent_run_id)
        edge = (parent, running_child_id()) if parent is not None else None
        self._bind(run, budget, edge, prior_spend_usd, standalone=standalone)

    def _bind(
        self,
        run: WorkflowRun,
        budget: RunCostBudget | None,
        caller: tuple[str, str | None] | None,
        prior_spend_usd: float,
        *,
        standalone: bool = False,
    ) -> object | None:
        if run.state in TERMINAL_RUN_STATES:
            return None
        scope = run.budget_scope_key
        outer = lookup_workflow_budget_binding(caller[0]) if caller is not None else None
        previous = lookup_workflow_budget_binding(run.run_id)
        if previous is not None and (outer is None or previous.budget is outer.budget):
            if previous.scope_key in (None, scope):
                return None
            previous.budget.move_workflow_scope(previous.scope_key, scope)
            token = register_workflow_budget(
                run.run_id,
                previous.budget,
                parent_child_id=previous.parent_child_id,
                scope_key=scope,
                has_outer_cap=previous.has_outer_cap,
            )
            self.bindings[run.run_id] = token
            return None  # An epoch move is not a new binding to roll back.
        if outer is None:
            parent = scope_parent = (caller[1] if caller is not None else running_child_id()) if budget else None
            has_outer_cap = budget is not None
        else:
            budget, has_outer_cap = outer.budget, outer.has_outer_cap
            delegate = caller[1] if caller is not None else None
            parent = delegate or outer.parent_child_id
            scope_parent = delegate or outer.scope_key or parent
        standalone = standalone and parent is None and caller is None
        if standalone or budget is None:
            parent = scope
        cap = run.max_cost_usd
        if budget is None:
            if cap is None:
                return None
            budget = RunCostBudget(cap, child_budget_fraction=1)
        elif cap is not None:
            cap = remaining_cost_usd(prior_spend_usd, cap)
        budget.register_workflow_scope(
            scope,
            parent=scope_parent,
            explicit_cap_usd=cap,
            standalone=standalone and has_outer_cap,
        )
        if run.job_id is not None and has_outer_cap:
            # Collecting in this same ledger must not charge its receipt on top of live node spend.
            budget.register_workflow_scope(f"{WORKFLOW_RECEIPT_PREFIX}{run.job_id}", parent=None, explicit_cap_usd=None)
        token = register_workflow_budget(
            run.run_id,
            budget,
            parent_child_id=parent,
            scope_key=scope,
            has_outer_cap=has_outer_cap,
        )
        self.bindings[run.run_id] = token
        return token

    async def ensure(
        self,
        run: WorkflowRun,
        *,
        budget: RunCostBudget | None = None,
        standalone: bool = False,
    ) -> dict[str, object]:
        """Read the live lineage root-first, then rebuild or attach its first missing budget subtree."""
        async with self._lock:
            current = await asyncio.to_thread(self.store.get_run, run.run_id)
            chain = await asyncio.to_thread(self.store.owner_chain, current)
            if (
                self.engine.closed
                or chain is None
                or any(target.state in TERMINAL_RUN_STATES for target in (current, *chain))
            ):
                return {}
            caller = budget if budget is not None else current_run_cost_budget()
            outer = None
            for target in reversed([current, *chain]):
                edge = await asyncio.to_thread(self.store.budget_caller, target)
                inherited = caller if target.run_id == current.run_id else None
                existing = lookup_workflow_budget_binding(target.run_id)
                if existing is not None and (outer is None or existing.budget is outer.budget):
                    self._bind(target, inherited, edge, 0)
                    outer = lookup_workflow_budget_binding(target.run_id)
                    if (
                        target.run_id == current.run_id
                        and edge is None
                        and budget is not None
                        and budget is not existing.budget
                        and not existing.has_outer_cap
                    ):
                        tree = await asyncio.to_thread(_live_tree, self.store, target)
                        self._attach_rebuilt(tree, existing.budget, budget, standalone=standalone)
                elif outer is not None or inherited is not None:
                    tree = await asyncio.to_thread(_live_tree, self.store, target)
                    return await self._rebuild(
                        tree,
                        caller=inherited,
                        edge=edge,
                        standalone=standalone and target == current,
                    )
                else:
                    if (
                        edge is not None
                        and (delegate := edge[1]) is not None
                        and (bound := await self._rebuild_private(target, edge[0], delegate))
                    ):
                        return bound
                    if target.max_cost_usd is not None:
                        tree = await asyncio.to_thread(_live_tree, self.store, target)
                        return await self._rebuild(tree)
            return {}

    def _attach_rebuilt(
        self,
        tree: _LiveTree,
        recovered: RunCostBudget,
        caller: RunCostBudget,
        *,
        standalone: bool,
    ) -> None:
        """Attach a dedicated recovery ledger in place so already resumed jobs follow the caller too."""
        root_id = next(iter(tree))
        root = lookup_workflow_budget_binding(root_id)
        if self.engine.closed or root is None or root.scope_key is None:
            return
        recovered.attach_workflow_caller(root.scope_key, caller, parent=running_child_id(), standalone=standalone)
        for run_id, (run, _) in tree.items():
            binding = lookup_workflow_budget_binding(run_id)
            if binding is None or binding.budget is not recovered:
                continue
            if run.job_id is not None:
                recovered.register_workflow_scope(
                    f"{WORKFLOW_RECEIPT_PREFIX}{run.job_id}",
                    parent=None,
                    explicit_cap_usd=None,
                )
            self.bindings[run_id] = register_workflow_budget(
                run_id,
                recovered,
                parent_child_id=binding.parent_child_id,
                scope_key=binding.scope_key,
                has_outer_cap=True,
            )

    async def _rebuild_private(self, target: WorkflowRun, run_id: str, delegate: str) -> dict[str, object]:
        """An uncapped workflow can own a nested tree under one capped agent turn, but not share that turn's ledger."""
        parent = await asyncio.to_thread(self.store.get_run, run_id)
        checkpoints = await self._checkpoints({run_id: (parent, ())})
        invoker = next((turn for _, turn in checkpoints if turn.key == delegate and turn.cap is not None), None)
        if invoker is None:
            return {}
        owned = await asyncio.to_thread(_live_tree, self.store, parent)
        tree = {run_id: entry for run_id, entry in owned.items() if entry[1][-1:] == ((parent.run_id, delegate),)}
        if target.run_id not in tree:
            return {}
        return await self._rebuild(tree, root_id=parent.run_id, invoker=invoker)

    async def _rebuild(
        self,
        tree: _LiveTree,
        *,
        root_id: str | None = None,
        invoker: _BudgetCheckpoint | None = None,
        caller: RunCostBudget | None = None,
        edge: tuple[str, str | None] | None = None,
        standalone: bool = False,
    ) -> dict[str, object]:
        """Reconstruct charges at their saved scopes, without rebilling a live receiving ledger."""
        checkpoints = await self._checkpoints(tree)
        # Direct totals and posting keys must come from the same read, even if a job just settled.
        root_id = root_id or next(iter(tree))
        history = await asyncio.to_thread(self.store.budget_history, root_id)
        charges = await asyncio.to_thread(lambda: list(self.store.budget_charges(history)))
        postings = []
        prior: defaultdict[str, list[float]] = defaultdict(list)
        for charge in charges:
            charged = set()
            path = charge.within(root_id)
            if path is not None and (invoker is None or path[-1:] == ((root_id, invoker.key),)):
                scope, delegate = _charge_scope(charge, path, tree)
                postings.append((scope, delegate, charge))
                if scope in tree:
                    charged = {scope, *(parent for parent, _ in tree[scope][1])}
            # Spend under an earlier invocation consumes a nested workflow's durable cap, without
            # debiting its live caller. Count only usage not already posted beneath that scope.
            for owner in (charge.run_id, *(parent for parent, _ in charge.callers)):
                if owner in tree and owner not in charged:
                    prior[owner].append(float(charge.totals["cost_usd"]))
        # Publish and seed without yielding. No admission can observe half a rebuild.
        private = None
        if invoker is not None and invoker.cap is not None:
            private = RunCostBudget(invoker.cap, child_budget_fraction=1)
            invoker.restore(private, None, None, set())
        bound = self._bind_tree(
            tree,
            {run_id: math.fsum(costs) for run_id, costs in prior.items()},
            private or caller,
            edge,
            standalone=standalone,
        )
        attached = invoker is None and (caller is not None or edge is not None)
        carried_scope = tree[root_id][0].budget_scope_key if attached else None
        invokers = self._restore_checkpoints(checkpoints, history, bound, recovered_under=carried_scope)
        for index, (scope, delegate, charge) in enumerate(postings):
            binding = lookup_workflow_budget_binding(scope) if scope in bound else None
            budget = binding.budget if binding is not None else private
            if budget is not None:
                parent = delegate if binding is None or (scope, delegate) in invokers else binding.scope_key
                # A reopened scope needs its own historical baseline; the caller may still hold the old one.
                posting_scope = binding.scope_key if binding is not None else root_id
                budget.record_spend(
                    f"settled:{posting_scope}:{charge.run_id}:{index}",
                    charge.totals["cost_usd"],
                    is_child=True,
                    unknown=bool(charge.totals["cost_unknown"]),
                    parent=parent,
                    recovered_under=carried_scope,
                )
        return bound

    def _restore_checkpoints(
        self,
        checkpoints: list[tuple[WorkflowNode, _BudgetCheckpoint]],
        history: dict[str, tuple[WorkflowRun, UsageSummary]],
        bound: dict[str, object],
        *,
        recovered_under: str | None = None,
    ) -> set[tuple[str, str]]:
        invokers = set()
        for node, checkpoint in checkpoints:
            if node.run_id in bound and (binding := lookup_workflow_budget_binding(node.run_id)) is not None:
                posted = history[node.run_id][1].turn_keys.get((node.key, node.generation), set())
                checkpoint.restore(
                    binding.budget,
                    binding.parent_child_id,
                    binding.scope_key,
                    posted,
                    recovered_under=recovered_under,
                )
                invokers.add((node.run_id, checkpoint.key))
        return invokers

    async def _checkpoints(self, tree: _LiveTree) -> list[tuple[WorkflowNode, _BudgetCheckpoint]]:
        checkpoints = []
        runtime = self.engine.agents()
        for run_id in tree:
            for node in await asyncio.to_thread(self.store.nodes, run_id, light=True):
                if node.state not in LIVE_NODE_STATES or node.handle is None or node.handle.kind != "job":
                    continue
                if runtime is None:
                    msg = "The recovered agent jobs are not ready to rebuild workflow spend."
                    raise DelegationPendingError(msg)
                checkpoints.extend((node, charge) for charge in await runtime.budget_checkpoints(node))
        return checkpoints

    def _bind_tree(
        self,
        tree: _LiveTree,
        prior: dict[str, float],
        caller: RunCostBudget | None = None,
        edge: tuple[str, str | None] | None = None,
        *,
        standalone: bool = False,
    ) -> dict[str, object]:
        if self.engine.closed:
            return {}
        bound = {}
        for run_id, (run, path) in tree.items():
            token = self._bind(
                run,
                caller if not path or path[0][0] not in tree else None,
                path[0] if path else edge,
                prior.get(run_id, 0),
                standalone=standalone and not path,
            )
            if token is not None:
                bound[run_id] = token
        return bound

    def _private_nested_spend(self, run_id: str, delegation_id: str) -> dict[str, UsageTotals]:
        """Recover only the nested usage incurred by this paused invocation."""
        history = self.store.budget_history(run_id)
        return {
            f"settled:{charge.run_id}:{index}": charge.totals
            for index, charge in enumerate(self.store.budget_charges(history))
            if (path := charge.within(run_id)) and path[-1][1] == delegation_id
        }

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

    async def admit_node_turn(  # noqa: C901, PLR0912 - one admission fence around recovery and the budget decision
        self,
        run_id: str,
        key: str,
        generation: int,
        *,
        expected: WorkflowRun | None = None,
        job_id: str | None = None,
        new_node: WorkflowNode | None = None,
        retained: tuple[DelegationChild, RunRecord | None] | None = None,
        is_correction: bool = False,
    ) -> NodeAdmission | NodeAdmissionRefusal:
        """Fence and meter both fresh turns and the exact jobs that survive a restart."""
        if job_id is not None and (
            self.engine.closed
            or current_task_is_process_shutdown()
            or (runtime := self.engine.agents()) is None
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
        await self.ensure(run)
        runtime = self.engine.agents()
        # A scope added to a live ledger may have omitted its cap because durable spend already exhausted it.
        cutoff = None
        if (
            is_correction
            or nested_owner_parent(run.owner, run.parent_run_id) is not None
            or (binding := lookup_workflow_budget_binding(run_id)) is None
            or binding.has_outer_cap
        ):
            cutoff = await asyncio.to_thread(budget_exceeded, self.store, run)
        child = retained[0] if retained else None
        checkpoints = await runtime.budget_checkpoints(node, retained=retained) if retained and runtime else ()
        nested_spend = {}
        if (
            child is not None
            and child.max_cost_usd is not None
            and lookup_workflow_budget_binding(run_id) is None
            and current_run_cost_budget() is None
        ):
            nested_spend = await asyncio.to_thread(self._private_nested_spend, run_id, child.delegation_id)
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
            self.engine.closed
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
        private_cap = child.max_cost_usd if child is not None and budget is None else None
        if private_cap is not None:
            budget = RunCostBudget(private_cap, child_budget_fraction=1)
        if budget is not None:
            for checkpoint in checkpoints:
                # Earlier attempts already reduced a standalone node's saved remaining cap.
                if private_cap is None or (child is not None and checkpoint.key == child.delegation_id):
                    checkpoint.restore(budget, parent, scope, set())
            if private_cap is not None and child is not None:
                for spend_key, used in nested_spend.items():
                    budget.record_spend(
                        spend_key,
                        used["cost_usd"],
                        is_child=True,
                        parent=child.delegation_id,
                        unknown=bool(used["cost_unknown"]),
                    )
        stop = await self._node_budget_stop(
            run,
            (run_id, key, generation),
            budget,
            parent,
            scope,
            retained,
            is_correction,
            private=private_cap is not None,
        )
        if stop is not None:
            return stop
        continuation_cap = None
        if child is not None and child.status != "paused" and child.max_cost_usd is not None:
            continuation_cap = child.max_cost_usd
            if budget is not None:
                continuation_cap = min(continuation_cap, budget.remaining_for_child(child.delegation_id))
        return NodeAdmission(budget, cap_parent, continuation_cap)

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
        runtime = self.engine.agents() if job_id is not None else None
        chain = self.store.owner_chain(run)
        owners = [run, *(chain or ())]
        if (
            self.engine.closed
            or chain is None
            or any(r.state in TERMINAL_RUN_STATES or self.engine.is_stopping(r.run_id) for r in owners)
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
        retained: tuple[DelegationChild, RunRecord | None] | None,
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
        if retained is not None:
            child, record = retained
            if child.status == "paused" and record is not None and record.child_budget_stop is not None:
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

    def rollback(self, bindings: dict[str, object]) -> None:
        """Release exactly the bindings installed for a failed launch."""
        for run_id, token in bindings.items():
            if self.bindings.get(run_id) is token:
                self.unbind(run_id)

    def unbind(self, run_id: str, *, settled_scope_key: str | None = None) -> None:
        """Release this engine's binding, leaving any successor's binding alone."""
        if (token := self.bindings.pop(run_id, None)) is not None:
            if settled_scope_key is not None:
                entry = lookup_workflow_budget_binding(run_id)
                if entry is not None and entry is token:
                    # Ending the run advances its epoch. Its receipt uses that durable epoch, not the live scope's.
                    entry.budget.register_workflow_scope(settled_scope_key, parent=None, explicit_cap_usd=None)
            unregister_workflow_budget(run_id, token)
