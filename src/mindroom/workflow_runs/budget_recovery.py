"""Rebuild workflow spend at admission, independently of startup ordering."""

from __future__ import annotations

import asyncio
from functools import partial
from typing import TYPE_CHECKING

from mindroom.background_tasks import run_blocking_until_complete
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
from mindroom.delegation.lifecycle import DelegationPendingError, NodeAdmission, NodeAdmissionRefusal, running_child_id
from mindroom.workflow_constants import WORKFLOW_RECEIPT_PREFIX
from mindroom.workflow_runs.limits import budget_exceeded, run_usage
from mindroom.workflow_runs.models import LIVE_NODE_STATES, TERMINAL_RUN_STATES, nested_owner_parent
from mindroom.workflow_runs.replay import RUN_ENDED
from mindroom.workflow_runs.store import WorkflowRunNotFoundError

if TYPE_CHECKING:
    from mindroom.budgets.run_budget import BudgetStatus
    from mindroom.delegation.state import DelegationChild
    from mindroom.workflow_runs.agent_nodes import BudgetCheckpoint
    from mindroom.workflow_runs.engine import WorkflowEngine
    from mindroom.workflow_runs.models import WorkflowNode, WorkflowRun
    from mindroom.workflow_runs.store import UsageSummary

__all__ = ["BudgetRecovery"]

type _BudgetFloor = tuple[dict[tuple[str, int], set[str]], float, bool, bool]

_UNVERIFIED_APPROVAL = NodeAdmissionRefusal(
    "Could not verify child spend before reopening its approval card.",
    status="failed",
)


class BudgetRecovery:
    """The engine's live budget registrations and the admission fence for its agent jobs."""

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
        prior_spend_usd: float = 0.0,
        prior_cost_unknown: bool = False,
        prior_unreadable: bool = False,
        standalone: bool = False,
    ) -> None:
        """Bind one scope, without charging its durable floor to an enclosing caller."""
        if self._stopped(run) or run.run_id in self.bindings:
            return
        parent = scope_parent = running_child_id()
        outer_id = nested_owner_parent(run.owner, run.parent_run_id)
        outer = lookup_workflow_budget_binding(outer_id) if outer_id else None
        has_outer_cap = budget is not None
        if outer is not None:
            budget, has_outer_cap = outer.budget, outer.has_outer_cap
            parent = parent or outer.parent_child_id
            scope_parent = scope_parent or outer.scope_key or parent
        scope = run.budget_scope_key
        standalone = standalone and parent is None and outer_id is None
        dedicated = budget is None
        if budget is None:
            if run.max_cost_usd is None:
                return
            budget = RunCostBudget(run.max_cost_usd, child_budget_fraction=1)
        budget.register_workflow_scope(
            scope,
            parent=scope_parent,
            explicit_cap_usd=run.max_cost_usd,
            # A dedicated ledger has no enclosing caller to share a fair-share branch reserve with.
            standalone=standalone or dedicated,
            prior_spend_usd=prior_spend_usd,
            prior_cost_unknown=prior_cost_unknown,
            prior_unreadable=prior_unreadable,
            dedicated=dedicated,
        )
        if run.job_id is not None and has_outer_cap:
            # A receipt collected in this same ledger must not charge live node spend again.
            budget.register_workflow_scope(f"{WORKFLOW_RECEIPT_PREFIX}{run.job_id}", parent=None, explicit_cap_usd=None)
        self.bindings[run.run_id] = register_workflow_budget(
            run.run_id,
            budget,
            parent_child_id=scope if standalone or dedicated else parent,
            scope_key=scope,
            has_outer_cap=has_outer_cap,
        )

    def _stopped(self, run: WorkflowRun) -> bool:
        return (
            self.engine.closed
            or self.engine.is_stopping(run.run_id, epoch=run.epoch)
            or run.state in TERMINAL_RUN_STATES
        )

    async def ensure(self, run: WorkflowRun, *, defer_busy: bool = False) -> None:
        """On the first admission, restore the outermost missing scope and its live descendants."""
        if run.run_id in self.bindings or (
            run.max_cost_usd is None
            and run.parent_run_id is None
            and nested_owner_parent(run.owner, None) is None
            and current_run_cost_budget() is None
        ):
            return
        if defer_busy and self._lock.locked():
            msg = "Another workflow budget is being restored."
            raise DelegationPendingError(msg)
        async with self._lock:
            if run.run_id in self.bindings:
                return
            current = await asyncio.to_thread(self.store.get_run, run.run_id)
            chain = await asyncio.to_thread(self.store.owner_chain, current)
            if chain is None or any(self._stopped(r) for r in (current, *chain)):
                return
            caller = current_run_cost_budget()
            for target in (*reversed(chain), current):
                if target.run_id in self.bindings:
                    continue
                outer = nested_owner_parent(target.owner, target.parent_run_id)
                if (
                    target.max_cost_usd is not None
                    or (outer and outer in self.bindings)
                    or (target is current and caller)
                ):
                    await self._rebuild(target, caller if target is current else None)
                    return

    def _tree(self, root: WorkflowRun) -> list[WorkflowRun]:
        """Read live runs in owner order, ignoring former children now running independently."""
        runs, seen = [root], {root.run_id}
        for parent in runs:
            for run_id, owner in self.store.live_owned_runs(parent.run_id):
                if run_id in seen:
                    continue
                run = self.store.get_run(run_id)
                if run.owner == owner and not self._stopped(run):
                    runs.append(run)
                    seen.add(run_id)
        return runs

    def _child_tree_unreadable(self, run_id: str) -> bool:
        return any(
            self.store.usage_summary(child.run_id).has_unreadable_usage or self._child_tree_unreadable(child.run_id)
            for child in self.store.child_runs(run_id)
        )

    def _floor(self, run: WorkflowRun) -> tuple[UsageSummary, float, bool, bool]:
        summary = self.store.usage_summary(run.run_id, attempt=run.attempt)
        usage = run_usage(self.store, run.run_id, root_summary=summary)
        unreadable = summary.has_unreadable_usage or self._child_tree_unreadable(run.run_id)
        return summary, usage["cost_usd"], bool(usage["cost_unknown"]), unreadable

    async def _rebuild(  # noqa: C901 - collect and validate the complete tree before publishing
        self,
        root: WorkflowRun,
        caller: RunCostBudget | None,
    ) -> None:
        """Read all checkpoints before exposing any recovered binding to another agent."""
        # The managed agent runtime is published only after it loads its retained jobs.
        runtime = self.engine.agents()
        recovered: list[tuple[WorkflowRun, _BudgetFloor, bool, bool, list[BudgetCheckpoint]]] = []
        for run in await asyncio.to_thread(self._tree, root):
            if run.run_id in self.bindings:
                continue
            # A node that settles after this scan can already be covered by the durable floor.
            nodes = await asyncio.to_thread(self.store.nodes, run.run_id, light=True)
            summary, spend, floor_unknown, floor_unreadable = await asyncio.to_thread(self._floor, run)
            unknown = floor_unknown
            unreadable = floor_unreadable
            checkpoints = []
            for node in nodes:
                if node.stale or node.state not in LIVE_NODE_STATES or node.handle is None or node.handle.kind != "job":
                    continue
                if runtime is None:
                    msg = "The agent runtime is not ready to recover workflow spend."
                    raise DelegationPendingError(msg)
                retained = await runtime.budget_checkpoints(node, summary)
                if retained is None:
                    unknown = unreadable = True
                else:
                    checkpoints.extend(retained)
            # A posted turn can supersede a checkpoint even without changing the total spend.
            floor = (summary.turn_keys, spend, floor_unknown, floor_unreadable)
            recovered.append((run, floor, unknown, unreadable, checkpoints))

        def latest_floors() -> list[tuple[WorkflowRun, _BudgetFloor]]:
            latest = []
            for old, *_ in recovered:
                run = self.store.get_run(old.run_id)
                summary, spend, unknown, unreadable = self._floor(run)
                latest.append((run, (summary.turn_keys, spend, unknown, unreadable)))
            return latest

        # Don't publish an incomplete tree after a busy read, an owner change, or new durable usage.
        latest = await asyncio.to_thread(latest_floors)
        if any(
            self._stopped(run) or (run.epoch, run.owner) != (old.epoch, old.owner) or floor != old_floor
            for (run, floor), (old, old_floor, *_) in zip(latest, recovered, strict=True)
        ):
            msg = "A workflow moved while recovering its budget."
            raise DelegationPendingError(msg)
        for run, (_, spend, _, _), unknown, unreadable, _ in recovered:
            self.bind(run, caller, prior_spend_usd=spend, prior_cost_unknown=unknown, prior_unreadable=unreadable)
        for run, *_, checkpoints in recovered:
            if (binding := lookup_workflow_budget_binding(run.run_id)) is not None:
                for checkpoint in checkpoints:
                    checkpoint.restore(binding.budget, binding.parent_child_id, binding.scope_key)

    async def note_node_budget_stop(
        self,
        run: WorkflowRun,
        stop: BudgetLimit | BudgetStatus,
        *,
        terminal: bool = False,
    ) -> None:
        """Retain a decision for this invocation only."""
        facts = stop.facts() if isinstance(stop, BudgetLimit) else binding_budget_facts(stop)
        await run_blocking_until_complete(
            partial(self.store.note_budget_stop, run.run_id, run.epoch, run.owner, facts, terminal=terminal),
        )

    async def admit_node_turn(  # noqa: C901, PLR0911 - one fence for both fresh and recovered turns
        self,
        run_id: str,
        key: str,
        generation: int,
        *,
        expected: WorkflowRun | None = None,
        job_id: str | None = None,
        new_node: WorkflowNode | None = None,
        child: DelegationChild | None = None,
        is_correction: bool = False,
    ) -> NodeAdmission | NodeAdmissionRefusal:
        """Fence a node and restore applicable spend before allowing its next leg."""
        branch = (run_id, key, generation)
        target = partial(self._node_admission_target, branch, job_id, new_node)
        self._require_runtime(job_id)
        try:
            admission = await asyncio.to_thread(target, expected)
            if isinstance(admission, NodeAdmissionRefusal):
                return admission
            run, node, lineage = admission
            self._require_runtime(job_id)
            if node is None:
                return NodeAdmissionRefusal(RUN_ENDED)
            self._require_attended_reply(job_id, lineage[-1][1])
            await self.ensure(run)
            admission = await asyncio.to_thread(target, run)
            if isinstance(admission, NodeAdmissionRefusal):
                return admission
            latest, node, current_lineage = admission
        except WorkflowRunNotFoundError:
            return NodeAdmissionRefusal(RUN_ENDED)
        self._require_runtime(job_id)
        if self._stopped(latest) or latest.owner != run.owner:
            return NodeAdmissionRefusal(RUN_ENDED)
        if lineage != current_lineage:
            msg = "The workflow moved during node admission."
            raise DelegationPendingError(msg)
        if node is None:
            return NodeAdmissionRefusal(RUN_ENDED)
        self._require_attended_reply(job_id, current_lineage[-1][1])
        binding = lookup_workflow_budget_binding(run_id)
        budget = binding.budget if binding else current_run_cost_budget()
        parent = binding.parent_child_id if binding else running_child_id()
        scope = binding.scope_key if binding else None
        cap_parent = scope or parent
        if budget is None and (cutoff := await asyncio.to_thread(budget_exceeded, self.store, run)) is not None:
            await self.note_node_budget_stop(run, cutoff.limit, terminal=True)
            return NodeAdmissionRefusal(cutoff.reason, cutoff.limit, workflow_scope=True)
        if budget is not None:
            if (limit := budget.child_admission_limit(cap_parent)).remaining_usd <= 0:
                return await self._refuse(run, budget, cap_parent, limit, shared=True)
            if (
                is_correction
                and (limit := budget.workflow_correction_stop(branch, parent=parent, scope_key=scope)) is not None
            ):
                return await self._refuse(run, budget, cap_parent, limit)
        # As on main, allow fallbacks after indeterminate failures; only paused approvals reject unreadable spend.
        if child is not None and child.status == "paused":
            return await self._admit_paused(run, node, child, budget, parent, scope)
        return NodeAdmission(budget, cap_parent)

    async def _admit_paused(
        self,
        run: WorkflowRun,
        node: WorkflowNode,
        child: DelegationChild,
        budget: RunCostBudget | None,
        parent: str | None,
        scope: str | None,
    ) -> NodeAdmission | NodeAdmissionRefusal:
        cap_parent = scope or parent
        key = child.delegation_id
        # An uncapped workflow can still have a capped paused turn. This ledger is only for the check.
        check_budget = budget
        if check_budget is None:
            if child.max_cost_usd is None:
                return NodeAdmission(None, cap_parent)
            check_budget = RunCostBudget(child.max_cost_usd, child_budget_fraction=1)
            parent = scope = None
        elif (limit := check_budget.child_admission_limit(key)).remaining_usd <= 0:
            return await self._refuse(run, check_budget, key, limit)
        if (runtime := self.engine.agents()) is None:
            msg = "The workflow or agent runtime is not ready to continue its job."
            raise DelegationPendingError(msg)
        summary = await asyncio.to_thread(self.store.usage_summary, run.run_id)
        if (checkpoints := await runtime.budget_checkpoints(node, summary)) is None:
            return _UNVERIFIED_APPROVAL
        relevant = checkpoints if budget is not None else [cp for cp in checkpoints if cp.key == key]
        for checkpoint in relevant:
            checkpoint.restore(check_budget, parent, scope)
        if budget is not None and (limit := budget.child_admission_limit(cap_parent)).remaining_usd <= 0:
            return await self._refuse(run, budget, cap_parent, limit, shared=True)
        if (limit := check_budget.child_admission_limit(key)).remaining_usd <= 0:
            return await self._refuse(run, check_budget, key, limit)
        unreadable = any(cp.unreadable for cp in relevant) or (budget is not None and budget.has_unreadable_spend())
        return _UNVERIFIED_APPROVAL if unreadable else NodeAdmission(budget, cap_parent)

    def _require_runtime(self, job_id: str | None) -> None:
        if job_id is not None and (
            self.engine.closed
            or current_task_is_process_shutdown()
            or (runtime := self.engine.agents()) is None
            or runtime.jobs.retained_job(job_id) is None
        ):
            msg = "The workflow or agent runtime is not ready to continue its job."
            raise DelegationPendingError(msg)

    def _require_attended_reply(self, job_id: str | None, owner: str | None) -> None:
        if job_id is not None and owner and owner.startswith("turn:") and not self.engine.attended(owner):
            msg = "Waiting for reply ownership recovery before continuing its workflow agent."
            raise DelegationPendingError(msg)

    def _node_admission_target(
        self,
        branch: tuple[str, str, int],
        job_id: str | None,
        new_node: WorkflowNode | None,
        expected: WorkflowRun | None,
    ) -> tuple[WorkflowRun, WorkflowNode | None, tuple[tuple[str, str | None], ...]] | NodeAdmissionRefusal:
        run_id, key, generation = branch
        run = self.store.get_run(run_id)
        node = self.store.get_node(run_id, key)
        chain = self.store.owner_chain(run)
        owners = (run, *(chain or ()))
        for owner in owners:
            if refusal := self.engine.scratch_mode_refusal(owner):
                return NodeAdmissionRefusal(refusal)
        lineage = tuple((r.budget_scope_key, r.owner) for r in owners)
        runtime = self.engine.agents()
        if (
            chain is None
            or any(self._stopped(r) for r in owners)
            or (runtime is not None and any(runtime.owner_stopped(r) for r in owners))
            or (expected is not None and (run.epoch, run.owner) != (expected.epoch, expected.owner))
        ):
            return run, None, lineage
        if new_node is not None and generation == (0 if node is None else node.generation) + 1:
            # Immediate dispatch has reserved a slot but hasn't saved a node with its handle yet.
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
        shared: bool = False,
    ) -> NodeAdmissionRefusal:
        await self.note_node_budget_stop(run, limit, terminal=shared)
        return NodeAdmissionRefusal(budget.child_refusal(parent, stop=limit), limit, workflow_scope=shared)

    def unbind(self, run_id: str, *, settled_scope_key: str | None = None) -> None:
        """Release this engine's registration without disturbing a successor."""
        if (token := self.bindings.pop(run_id, None)) is None:
            return
        if settled_scope_key is not None and (entry := lookup_workflow_budget_binding(run_id)) is token:
            entry.budget.register_workflow_scope(settled_scope_key, parent=None, explicit_cap_usd=None)
        unregister_workflow_budget(run_id, token)
