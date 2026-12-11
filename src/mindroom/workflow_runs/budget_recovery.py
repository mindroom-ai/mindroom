"""Workflow cost-ledger recovery and the engine's node admission fence."""

from __future__ import annotations

import asyncio
import math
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
from mindroom.delegation.lifecycle import (
    DelegationPendingError,
    NodeAdmission,
    NodeAdmissionRefusal,
    running_child_id,
    saved_child_budget_limit,
)
from mindroom.workflow_constants import WORKFLOW_RECEIPT_PREFIX
from mindroom.workflow_runs.limits import budget_exceeded, route_recovered_charges
from mindroom.workflow_runs.models import LIVE_NODE_STATES, TERMINAL_RUN_STATES, nested_owner_parent
from mindroom.workflow_runs.replay import RUN_ENDED
from mindroom.workflow_runs.store import WorkflowRunNotFoundError

if TYPE_CHECKING:
    from collections.abc import Iterable

    from mindroom.budgets.run_budget import BudgetStatus
    from mindroom.delegation.state import DelegationChild
    from mindroom.llm.runs import RunRecord
    from mindroom.workflow_runs.agent_nodes import BudgetCheckpoint
    from mindroom.workflow_runs.engine import WorkflowEngine
    from mindroom.workflow_runs.models import WorkflowNode, WorkflowRun
    from mindroom.workflow_runs.store import BudgetCallers, BudgetCharge, UsageSummary, WorkflowRunStore

__all__ = ["BudgetRecovery"]

type _LiveTree = dict[str, tuple[WorkflowRun, BudgetCallers]]
type _History = dict[str, tuple[WorkflowRun, UsageSummary]]


def _live_tree(store: WorkflowRunStore, root: WorkflowRun) -> _LiveTree:
    """Read only current live owners, parent first. Saved usage is discovered separately."""
    live: _LiveTree = {root.run_id: (root, ())}
    pending = [root.run_id]
    for parent_id in pending:
        for run_id, owner in store.live_owned_runs(parent_id):
            if run_id in live:
                continue
            run = store.get_run(run_id)
            if run.owner != owner or run.state in TERMINAL_RUN_STATES:
                continue
            if (caller := store.budget_caller(run)) is not None and caller[0] == parent_id:
                live[run_id] = run, (caller, *live[parent_id][1])
                pending.append(run_id)
    return live


def _register_receipt_scope(run: WorkflowRun, budget: RunCostBudget) -> None:
    # Collecting in this ledger must not charge its receipt on top of live node spend.
    if run.job_id is not None:
        budget.register_workflow_scope(f"{WORKFLOW_RECEIPT_PREFIX}{run.job_id}", parent=None, explicit_cap_usd=None)


class BudgetRecovery:
    """The engine's process-local budget registrations, shared across script RPC and recovered jobs."""

    def __init__(self, engine: WorkflowEngine) -> None:
        self.engine = engine
        self.store = engine.store
        self.bindings: dict[str, object] = {}
        self._lock = asyncio.Lock()

    def bind(self, run: WorkflowRun, budget: RunCostBudget | None, *, standalone: bool) -> None:
        """Bind a fresh scope in the reserving caller's context."""
        parent = nested_owner_parent(run.owner, run.parent_run_id)
        edge = (parent, running_child_id()) if parent is not None else None
        self._bind(run, budget, edge, 0.0, standalone=standalone)

    def _bind(
        self,
        run: WorkflowRun,
        budget: RunCostBudget | None,
        caller: tuple[str, str | None] | None,
        prior_spend_usd: float,
        standalone: bool,
    ) -> object | None:
        if self.engine.is_stopping(run.run_id) or run.state in TERMINAL_RUN_STATES:
            return None
        scope = run.budget_scope_key
        outer = lookup_workflow_budget_binding(caller[0]) if caller is not None else None
        delegate = caller[1] if caller is not None else running_child_id()
        if outer is not None:
            budget, has_outer_cap = outer.budget, outer.has_outer_cap
            parent = delegate or outer.parent_child_id
            scope_parent = delegate or outer.scope_key or parent
        else:
            parent = scope_parent = delegate if budget else None
            has_outer_cap = budget is not None
        previous = lookup_workflow_budget_binding(run.run_id)
        if previous is not None and (outer is None or previous.budget is outer.budget):
            if previous.scope_key in (None, scope):
                return None
            if outer is None:
                parent, has_outer_cap = previous.parent_child_id, previous.has_outer_cap
            previous.budget.move_workflow_scope(previous.scope_key, scope)
            self._register(run, previous.budget, parent, has_outer_cap)
            return None  # An epoch move is not a new binding to roll back.
        standalone = standalone and parent is None and caller is None
        cap = run.max_cost_usd
        if budget is None:
            if cap is None:
                return None
            budget = RunCostBudget(cap, child_budget_fraction=1)
            # Keep branch identity separate from the cap, as when attached to a top-level caller.
            standalone = True
        elif cap is not None:
            cap = remaining_cost_usd(prior_spend_usd, cap)
        budget.register_workflow_scope(scope, parent=scope_parent, explicit_cap_usd=cap, standalone=standalone)
        return self._register(run, budget, scope if standalone and has_outer_cap else parent, has_outer_cap)

    def _register(self, run: WorkflowRun, budget: RunCostBudget, parent: str | None, outer: bool) -> object:
        if outer:
            _register_receipt_scope(run, budget)
        token = register_workflow_budget(
            run.run_id,
            budget,
            parent_child_id=parent,
            scope_key=run.budget_scope_key,
            has_outer_cap=outer,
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
            if self.engine.closed or chain is None:
                return {}
            lineage = (current, *chain)
            if any(r.state in TERMINAL_RUN_STATES or self.engine.is_stopping(r.run_id) for r in lineage):
                return {}
            caller = budget if budget is not None else current_run_cost_budget()
            outer = None
            for target in reversed(lineage):
                is_current = target is current
                edge = await asyncio.to_thread(self.store.budget_caller, target)
                inherited = caller if is_current else None
                existing = lookup_workflow_budget_binding(target.run_id)
                if existing is not None and (outer is None or existing.budget is outer.budget):
                    self._bind(target, inherited, edge, 0, False)
                    outer = lookup_workflow_budget_binding(target.run_id)
                    if is_current and edge is None and budget is not None and not existing.has_outer_cap:
                        tree = await asyncio.to_thread(_live_tree, self.store, target)
                        self._attach_rebuilt(tree, budget, standalone=standalone)
                    continue
                if outer is None and inherited is None and edge is not None and edge[1] is not None:
                    parent = next(r for r in lineage if r.run_id == edge[0])
                    _, bound = await self._private_budget(parent, edge[1])
                    if target.run_id in bound:
                        return bound
                attached = outer is not None or inherited is not None
                if attached or target.max_cost_usd is not None:
                    tree = await asyncio.to_thread(_live_tree, self.store, target)
                    return await self._rebuild(
                        target,
                        tree,
                        inherited,
                        edge if attached else None,
                        standalone and is_current,
                    )
            return {}

    def _attach_rebuilt(self, tree: _LiveTree, caller: RunCostBudget, *, standalone: bool) -> None:
        """Attach a dedicated recovery ledger in place so already resumed jobs follow the caller too."""
        root_id = next(iter(tree))
        root = lookup_workflow_budget_binding(root_id)
        if root is None or root.has_outer_cap or root.budget is caller or self.engine.closed:
            return
        if root.scope_key != tree[root_id][0].budget_scope_key or self.engine.is_stopping(root_id):
            return
        recovered, caller_parent = root.budget, running_child_id()
        standalone = standalone and caller_parent is None
        recovered.attach_workflow_caller(root.scope_key, caller, parent=caller_parent, standalone=standalone)
        parent = root.scope_key if standalone else caller_parent
        for run_id, (run, _) in tree.items():
            binding = lookup_workflow_budget_binding(run_id)
            if binding is None or binding.scope_key != run.budget_scope_key or binding.budget is not recovered:
                continue
            # An epoch move changes the cap scope but can leave the old scope as branch parent.
            inherits_root = run_id == root_id or binding.parent_child_id in (root.scope_key, root.parent_child_id)
            self._register(run, recovered, parent if inherits_root else binding.parent_child_id, True)

    async def _private_budget(
        self,
        root: WorkflowRun,
        delegate: str,
        *,
        retained: tuple[WorkflowNode, DelegationChild, RunRecord | None] | None = None,
    ) -> tuple[RunCostBudget | None, dict[str, object]]:
        if retained is None:
            turns = [turn for _, turn in await self._checkpoints((root.run_id,))]
        else:
            node, child, record = retained
            runtime = self.engine.agents()
            turns = await runtime.budget_checkpoints(node, retained=(child, record)) if runtime else []
        invoker = next((turn for turn in turns if turn.key == delegate), None)
        if invoker is None or invoker.job_id is None:
            return None, {}
        turns = [turn for turn in turns if turn.job_id == invoker.job_id]
        cap = next((turn.cap for turn in turns if turn.cap is not None), None)
        if cap is None:
            return None, {}
        delegates = {turn.key for turn in turns}
        owned = await asyncio.to_thread(_live_tree, self.store, root)
        tree = {run_id: entry for run_id, entry in owned.items() if entry[1] and entry[1][-1][1] in delegates}
        # Launch can advance a nested run's epoch before the next admission moves its binding.
        for run_id, (_, path) in tree.items():
            binding = lookup_workflow_budget_binding(run_id)
            if len(path) == 1 and binding and binding.has_outer_cap and binding.parent_child_id == path[0][1]:
                return binding.budget, {}
        budget = RunCostBudget(cap, child_budget_fraction=1)
        return budget, await self._rebuild(root, tree, budget, None, False, private=turns)

    async def _rebuild(
        self,
        root: WorkflowRun,
        tree: _LiveTree,
        caller: RunCostBudget | None,
        edge: tuple[str, str | None] | None,
        standalone: bool,
        *,
        private: list[BudgetCheckpoint] | None = None,
    ) -> dict[str, object]:
        """Reconstruct saved scopes from settled usage and unfinished job checkpoints."""
        checkpoints = await self._checkpoints(tree)
        history, charges = await asyncio.to_thread(self._history, root.run_id, {root.run_id, *tree})
        if self.engine.closed or not self._is_current(root, history):
            return {}
        stale = {run_id for run_id, (run, _) in tree.items() if not self._is_current(run, history)}
        tree = {
            run_id: entry
            for run_id, entry in tree.items()
            if run_id not in stale and not stale.intersection(p for p, _ in entry[1])
        }
        delegates = {turn.key for turn in private} if private is not None else None
        prior, postings = route_recovered_charges(root.run_id, charges, tree, delegates)
        if private is not None and caller is not None:
            for turn in private:
                turn.restore(caller, None, None, set())
        bound = {}
        for run_id, (run, path) in tree.items():
            outer = None if path and path[0][0] in tree else caller
            token = self._bind(
                run,
                outer,
                path[0] if path else edge,
                math.fsum(prior.get(run_id, ())),
                standalone and not path,
            )
            if token is not None:
                bound[run_id] = token
        carried_scope = root.budget_scope_key if private is None and (caller is not None or edge is not None) else None
        invokers = set()
        for node, checkpoint in checkpoints:
            if node.run_id in bound and (binding := lookup_workflow_budget_binding(node.run_id)) is not None:
                posted = history[node.run_id][1].turn_keys.get((node.key, node.generation), set())
                checkpoint.restore(
                    binding.budget,
                    binding.parent_child_id,
                    binding.scope_key,
                    posted,
                    recovered_under=carried_scope,
                )
                invokers.add((node.run_id, checkpoint.key))
        for index, (scope, delegate, charge) in enumerate(postings):
            binding = lookup_workflow_budget_binding(scope) if scope in bound else None
            budget = binding.budget if binding is not None else caller if private is not None else None
            if budget is not None:
                parent = delegate if binding is None or (scope, delegate) in invokers else binding.scope_key
                posting_scope = binding.scope_key if binding is not None else root.run_id
                budget.record_spend(
                    f"settled:{posting_scope}:{charge.run_id}:{index}",
                    charge.totals["cost_usd"],
                    is_child=True,
                    unknown=bool(charge.totals["cost_unknown"]),
                    parent=parent,
                    recovered_under=carried_scope,
                )
        return bound

    def _history(self, root: str, live: set[str]) -> tuple[_History, list[BudgetCharge]]:
        history = self.store.budget_history(root)
        charges = list(self.store.budget_charges(history))
        # Legacy charge routing may query storage; fence binding with records read after that work.
        for current_id in live & history.keys():
            history[current_id] = self.store.get_run(current_id), history[current_id][1]
        return history, charges

    def _is_current(self, run: WorkflowRun, history: _History) -> bool:
        if run.run_id not in history or self.engine.is_stopping(run.run_id):
            return False
        current, _ = history[run.run_id]
        return current.state not in TERMINAL_RUN_STATES and (current.epoch, current.owner) == (run.epoch, run.owner)

    async def _checkpoints(self, run_ids: Iterable[str]) -> list[tuple[WorkflowNode, BudgetCheckpoint]]:
        checkpoints = []
        runtime = self.engine.agents()
        for run_id in run_ids:
            for node in await asyncio.to_thread(self.store.nodes, run_id, light=True):
                if node.state not in LIVE_NODE_STATES or node.handle is None or node.handle.kind != "job":
                    continue
                if runtime is None:
                    msg = "The recovered agent jobs are not ready to rebuild workflow spend."
                    raise DelegationPendingError(msg)
                checkpoints.extend((node, charge) for charge in await runtime.budget_checkpoints(node))
        return checkpoints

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

    async def admit_node_turn(  # noqa: C901, PLR0911, PLR0912 - keep the admission fence and decisions together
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
        branch = (run_id, key, generation)
        target = partial(self._node_admission_target, branch, job_id, new_node)
        try:
            run, node, lineage = await asyncio.to_thread(target, expected)
        except WorkflowRunNotFoundError:
            return NodeAdmissionRefusal(RUN_ENDED)
        if node is None:
            return NodeAdmissionRefusal(RUN_ENDED)
        self._require_attended_reply(job_id, lineage[-1][1])
        await self.ensure(run)
        binding = lookup_workflow_budget_binding(run_id)
        cutoff = None
        nested = nested_owner_parent(run.owner, run.parent_run_id) is not None
        if is_correction or nested or not binding or binding.has_outer_cap:
            cutoff = await asyncio.to_thread(budget_exceeded, self.store, run)
        child, record = retained or (None, None)
        private = None
        if cutoff is None and child is not None and child.max_cost_usd is not None:
            async with self._lock:
                if lookup_workflow_budget_binding(run_id) is None and current_run_cost_budget() is None:
                    private, _ = await self._private_budget(run, child.delegation_id, retained=(node, child, record))
        latest, current, current_lineage = await asyncio.to_thread(target, run)
        if job_id is not None and (
            self.engine.closed
            or self.engine.agents() is None
            or current_task_is_process_shutdown()
            or (latest.owner == run.owner and latest.epoch != run.epoch and latest.state not in TERMINAL_RUN_STATES)
        ):
            msg = "The workflow moved or its agent runtime is not ready to continue its job."
            raise DelegationPendingError(msg)
        if current is None:
            return NodeAdmissionRefusal(RUN_ENDED)
        self._require_attended_reply(job_id, current_lineage[-1][1])
        if lineage != current_lineage:  # The node can survive an ancestor invalidating its ledger rebuild.
            msg = "An enclosing workflow moved during budget recovery."
            raise DelegationPendingError(msg)
        if cutoff is not None:
            await self.note_node_budget_stop(run, cutoff.limit, terminal=True)
            return NodeAdmissionRefusal(cutoff.reason, cutoff.limit, durable_cutoff=True)
        binding = lookup_workflow_budget_binding(run_id)
        budget = binding.budget if binding else current_run_cost_budget() or private
        parent = binding.parent_child_id if binding else running_child_id()
        scope = binding.scope_key if binding else None
        cap_parent = scope or parent
        if (
            budget is not None
            and budget is not private
            and (limit := budget.child_admission_limit(cap_parent)).remaining_usd <= 0
        ):
            return await self._refuse(run, budget, cap_parent, limit, terminal=True)
        if child is not None:
            if child.status == "paused" and record is not None and record.child_budget_stop is not None:
                limit = saved_child_budget_limit(record)
                if limit is not None:
                    await self.note_node_budget_stop(run, limit)
                return NodeAdmissionRefusal(record.unfinished_handoff("Child stopped at its cost limit."), limit)
            if budget is not None and (limit := budget.child_admission_limit(child.delegation_id)).remaining_usd <= 0:
                return await self._refuse(run, budget, child.delegation_id, limit)
        if (
            budget is not None
            and is_correction
            and (limit := budget.workflow_correction_stop(branch, parent=parent, scope_key=scope)) is not None
        ):
            return await self._refuse(run, budget, cap_parent, limit)
        return NodeAdmission(budget, cap_parent)

    def _require_attended_reply(self, job_id: str | None, root: str | None) -> None:
        if job_id is not None and root and root.startswith("turn:") and not self.engine.attended(root):
            msg = "Waiting for reply ownership recovery before continuing workflow job."
            raise DelegationPendingError(msg)

    def _node_admission_target(
        self,
        branch: tuple[str, str, int],
        job_id: str | None,
        new_node: WorkflowNode | None,
        expected: WorkflowRun | None,
    ) -> tuple[WorkflowRun, WorkflowNode | None, tuple[tuple[str, str | None], ...]]:
        run_id, key, generation = branch
        run = self.store.get_run(run_id)
        node = self.store.get_node(run_id, key)
        runtime = self.engine.agents() if job_id is not None else None
        chain = self.store.owner_chain(run)
        owners = [run, *(chain or ())]
        lineage = tuple((r.budget_scope_key, r.owner) for r in owners)
        if (
            self.engine.closed
            or chain is None
            or any(r.state in TERMINAL_RUN_STATES or self.engine.is_stopping(r.run_id) for r in owners)
            or (runtime is not None and any(runtime.owner_stopped(r) for r in owners))
            or (expected is not None and (run.epoch, run.owner) != (expected.epoch, expected.owner))
        ):
            return run, None, lineage
        if new_node is not None and generation == (0 if node is None else node.generation) + 1:
            # An immediate first dispatch has reserved a place but does not write its node until it has a handle.
            return run, new_node, lineage
        if node is None or node.stale or node.generation != generation or node.state not in LIVE_NODE_STATES:
            return run, None, lineage
        if job_id is not None and (node.handle is None or (node.handle.kind, node.handle.ref) != ("job", job_id)):
            return run, None, lineage
        return run, node, lineage

    async def _refuse(
        self,
        run: WorkflowRun,
        budget: RunCostBudget,
        parent: str | None,
        limit: BudgetLimit,
        *,
        terminal: bool = False,
    ) -> NodeAdmissionRefusal:
        await self.note_node_budget_stop(run, limit, terminal=terminal)
        return NodeAdmissionRefusal(budget.child_refusal(parent, stop=limit), limit)

    def rollback(self, bindings: dict[str, object]) -> None:
        """Release exactly the bindings installed for a failed launch."""
        for run_id, token in bindings.items():
            if self.bindings.get(run_id) is token:
                self.unbind(run_id)

    def unbind(self, run_id: str, *, settled_scope_key: str | None = None) -> None:
        """Release this engine's binding, leaving any successor's binding alone."""
        if (token := self.bindings.pop(run_id, None)) is None:
            return
        if settled_scope_key is not None and (entry := lookup_workflow_budget_binding(run_id)) is token:
            # The final receipt uses the durable ending epoch, not the live scope's.
            entry.budget.register_workflow_scope(settled_scope_key, parent=None, explicit_cap_usd=None)
        unregister_workflow_budget(run_id, token)
