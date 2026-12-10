"""Live, request-boundary spend limits for one root and its descendants."""

from __future__ import annotations

import json
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from math import inf
from sys import float_info
from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING, Literal, cast, get_args

from mindroom.budgets.limits import limit_reached, remaining_cost_usd, validate_max_cost_usd

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

__all__ = [
    "DEFAULT_CHILD_BUDGET_FRACTION",
    "BudgetLimit",
    "BudgetStatus",
    "PendingReceipts",
    "RunCostBudget",
    "RunCostMeterSnapshot",
    "WallTimeBudget",
    "binding_budget_facts",
    "caller_budget_headroom",
    "current_run_cost_budget",
    "current_wall_time_budget",
    "format_duration",
    "format_usd",
    "format_wall_time",
    "lookup_workflow_budget_binding",
    "register_workflow_budget",
    "run_cost_budget_scope",
    "unregister_workflow_budget",
    "validate_child_budget_fraction",
    "wall_time_budget_scope",
]

DEFAULT_CHILD_BUDGET_FRACTION = 0.75

type _WorkflowBranch = tuple[str, str, int]
type _BranchKey = str | _WorkflowBranch
type _RunScope = Literal["run_cap", "session_cap"]
_LimitingScope = Literal["child_pool", "run_cap", "explicit_cap", "branch_share", "session_cap"]
type _ChildDecision = Literal["allow", "wrap_up", "stop"]
type _SpendSource = tuple[Literal["own", "receipts"], str]
type BudgetStatus = dict[str, float | bool | str | None]
type PendingReceipts = Mapping[str, tuple[float | None, bool]]


@dataclass(frozen=True, slots=True)
class BudgetLimit:
    """The spend and matching cap observed at a decision, before the ledger or active cohort can change."""

    scope: _LimitingScope
    spent_usd: float
    cap_usd: float

    @classmethod
    def from_facts(cls, facts: Mapping[str, object]) -> BudgetLimit | None:
        """Recover the binding figures of a persisted decision, if present."""
        scope, spend, cap = (facts.get(key) for key in ("limiting_scope", "binding_spend_usd", "binding_cap_usd"))
        if scope in get_args(_LimitingScope) and isinstance(spend, (int, float)) and isinstance(cap, (int, float)):
            return cls(cast("_LimitingScope", scope), spend, cap)
        return None

    @property
    def remaining_usd(self) -> float:
        """Known headroom under this bound, rather than headroom for the receiving caller."""
        return remaining_cost_usd(self.spent_usd, self.cap_usd)

    def facts(self) -> BudgetStatus:
        """Expose the binding figures, retaining the existing explicit-cap field names as aliases."""
        facts: BudgetStatus = {
            "limiting_scope": self.scope,
            "binding_spend_usd": self.spent_usd,
            "binding_cap_usd": self.cap_usd,
            "binding_remaining_usd": self.remaining_usd,
        }
        if self.scope == "explicit_cap":
            facts.update(
                explicit_cap_usd=self.cap_usd,
                explicit_spend_usd=self.spent_usd,
                explicit_remaining_usd=self.remaining_usd,
            )
        return facts


def _update_spend_completeness(
    sources: set[_SpendSource],
    key: str,
    cost_usd: float | None,
    *,
    unknown: bool,
) -> None:
    if unknown:
        sources.add(("own", key))
    elif cost_usd is not None:
        sources.discard(("own", key))


def _tighter(left: BudgetLimit, right: BudgetLimit) -> BudgetLimit:
    return right if right.remaining_usd < left.remaining_usd else left


def binding_budget_facts(status: BudgetStatus) -> BudgetStatus:
    """Keep the binding decision without accounting fields from the ledger that made it."""
    return {
        key: value
        for key, value in status.items()
        if key == "limiting_scope" or key.startswith(("binding_", "explicit_"))
    }


def caller_budget_headroom(remaining_usd: float | None) -> BudgetStatus:
    """An uncapped receiving caller has no dollar bound, not an exhausted child pool."""
    return {"child_remaining_usd": remaining_usd, "can_admit_children": remaining_usd is None or remaining_usd > 0}


def validate_child_budget_fraction(value: float) -> None:
    """Require a positive fraction of the run's budget, at most one."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1:
        msg = "child_budget_fraction must be greater than 0 and at most 1."
        raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class RunCostMeterSnapshot:
    """Matching spend and cap for the tightest run and child pool, which may be on different ledgers.

    The displayed run spend is a lower bound if partial, and all remaining amounts are upper bounds if headroom_partial.
    """

    spent_usd: float | None
    limit_usd: float
    remaining_usd: float
    self_usd: float
    subagents_usd: float
    partial: bool
    child_pool_usd: float | None
    child_pool_spent_usd: float
    headroom_partial: bool

    @property
    def unattributed_usd(self) -> float:
        """The part of the observed floor not attributed to the lead or children."""
        return (self.spent_usd or 0.0) - (self.self_usd + self.subagents_usd)

    @property
    def child_remaining_usd(self) -> float:
        """Known-spend headroom for new children, subject to both the run cap and the child pool."""
        return min(self.remaining_usd, self._child_pool_remaining_usd)

    @property
    def _child_pool_remaining_usd(self) -> float:
        return (
            inf if self.child_pool_usd is None else remaining_cost_usd(self.child_pool_spent_usd, self.child_pool_usd)
        )


class RunCostBudget:
    """Account for known own costs and an optional observed floor, without interrupting requests.

    A send with its own cap also charges the session's ledger. Each ledger's limits still apply independently.
    The fair-share cohort consists of currently active depth-1 branches, including their descendants' charges.
    """

    def __init__(
        self,
        max_cost_usd: float,
        child_budget_fraction: float = DEFAULT_CHILD_BUDGET_FRACTION,
        *,
        _session: RunCostBudget | None = None,
    ) -> None:
        limit = validate_max_cost_usd(max_cost_usd)
        if limit is None:
            msg = "RunCostBudget requires max_cost_usd."
            raise ValueError(msg)
        validate_child_budget_fraction(child_budget_fraction)
        self.max_cost_usd: float = limit if _session is None else min(limit, _session.max_cost_usd)
        self.child_budget_fraction = child_budget_fraction
        self.child_pool_usd = self.max_cost_usd * child_budget_fraction
        self._session = _session
        self._lock = Lock()
        self._spend: dict[str, float] = {}
        self._child_spend: dict[str, float] = {}
        # Recovered charges count towards caps inside their workflow, not towards its live caller.
        self._carried_child_spend: dict[str, tuple[float, str]] = {}
        self._branch: dict[str, _BranchKey] = {}
        self._parents: dict[str, str] = {}
        self._explicit_caps: dict[str, float] = {}
        self._workflow_scopes: dict[str, bool] = {}
        self._active: set[str] = set()
        self._wrapped: dict[str, BudgetLimit] = {}
        self._unknown_sources: set[_SpendSource] = set()
        self._observed_total_usd: float | None = None

    def for_send(self, max_cost_usd: float | None, child_budget_fraction: float) -> RunCostBudget:
        """Apply additional limits to a send without losing session-level charges or headroom."""
        return RunCostBudget(
            self.max_cost_usd if max_cost_usd is None else max_cost_usd,
            child_budget_fraction,
            _session=self,
        )

    def record_spend(
        self,
        key: str,
        cost_usd: float | None,
        *,
        is_child: bool,
        unknown: bool = False,
        parent: str | None = None,
        recovered_under: str | None = None,
    ) -> None:
        """Record a cumulative cost, optionally retaining pre-attachment spend only inside a workflow."""
        for budget, _ in self._ledgers():
            with budget._lock:
                if is_child and key in budget._workflow_scopes:
                    continue  # A live workflow ledger already accounts for this inclusive receipt.
                ledger = budget._child_spend if is_child else budget._spend
                _update_spend_completeness(budget._unknown_sources, key, cost_usd, unknown=unknown)
                if cost_usd is not None and cost_usd >= ledger.get(key, 0.0):
                    if parent is not None and key not in budget._branch:
                        budget._parents[key] = parent
                        budget._branch[key] = budget._branch_owner(key, parent)
                    if is_child and recovered_under is not None and key not in ledger:
                        budget._carried_child_spend[key] = (cost_usd, recovered_under)
                    ledger[key] = cost_usd

    def record_observed_total_usd(self, total_usd: float) -> None:
        """Raise the root ledger's aggregate spend floor without attributing it to individual runs."""
        if not _finite_number(total_usd) or total_usd < 0:
            msg = "Observed total USD must be finite and nonnegative."
            raise ValueError(msg)
        root, _ = tuple(self._ledgers())[-1]
        with root._lock:
            root._observed_total_usd = max(root._observed_total_usd or 0.0, float(total_usd))

    def register_child(
        self,
        key: str,
        parent: str | None,
        explicit_cap_usd: float | None,
        *,
        workflow_branch: _WorkflowBranch | None = None,
        cap_parent: str | None = None,
        workflow_job_id: str | None = None,
        active: bool = True,
    ) -> None:
        """Keep each turn's charges separate, sharing a cap across continuations of the same workflow job."""
        for budget, _ in self._ledgers():
            with budget._lock:
                budget._branch[key] = budget._branch_owner(workflow_branch or key, parent)
                if active and parent is None:
                    budget._active.add(key)
                scope = key if workflow_job_id is None else f"workflow-job:{workflow_job_id}"
                if scope != key:
                    budget._parents[key] = scope
                if (ancestor := cap_parent if cap_parent is not None else parent) is not None:
                    budget._parents[scope] = ancestor
                if explicit_cap_usd is not None:
                    if scope == key:
                        budget._explicit_caps[key] = explicit_cap_usd
                    else:
                        budget._explicit_caps.setdefault(scope, explicit_cap_usd)

    def register_workflow_scope(
        self,
        scope_key: str,
        *,
        parent: str | None,
        explicit_cap_usd: float | None,
        standalone: bool = False,
    ) -> None:
        """Track workflow charges and any shared cap without claiming a fair-share branch."""
        for budget, _ in self._ledgers():
            with budget._lock:
                budget._workflow_scopes[scope_key] = standalone
                if parent is not None:
                    budget._parents[scope_key] = parent
                if explicit_cap_usd is not None:
                    budget._explicit_caps[scope_key] = explicit_cap_usd

    def attach_workflow_caller(
        self,
        scope: str,
        caller: RunCostBudget,
        *,
        parent: str | None,
        standalone: bool,
    ) -> None:
        """Join a recovered workflow to a live caller without billing work already in the recovery ledger."""
        ledgers = list(caller._ledgers())
        with ExitStack() as locks:
            for ledger in sorted({self, *(ledger for ledger, _ in ledgers)}, key=id):
                locks.enter_context(ledger._lock)
            if self._session is not None or any(ledger is self for ledger, _ in ledgers):
                return
            for ledger, _ in ledgers:
                ledger._parents.update(self._parents)
                ledger._explicit_caps.update(self._explicit_caps)
                ledger._workflow_scopes.update(self._workflow_scopes)
                ledger._workflow_scopes[scope] = standalone
                branch_parent = scope if standalone else parent
                ledger._branch.update(
                    (key, ledger._branch_owner(branch, branch_parent)) for key, branch in self._branch.items()
                )
                if branch_parent is None:
                    ledger._active.update(self._active)
                elif parent is not None:
                    ledger._parents[scope] = parent
                    ledger._branch[scope] = ledger._branch_owner(scope, parent)
                ledger._unknown_sources.update(self._unknown_sources)
                for key, spent in self._child_spend.items():
                    if key not in ledger._child_spend:
                        ledger._child_spend[key] = spent
                        ledger._carried_child_spend[key] = (spent, scope)
            self._session = caller

    def move_workflow_scope(self, old: str, new: str) -> None:
        """Advance a workflow's epoch without losing its cap, charges, or receipt deduplication."""
        for budget, _ in self._ledgers():
            with budget._lock:
                budget._workflow_scopes[new] = budget._workflow_scopes[old]
                if (cap := budget._explicit_caps.pop(old, None)) is not None:
                    budget._explicit_caps[new] = cap
                for key, parent in tuple(budget._parents.items()):
                    if parent == old:
                        budget._parents[key] = new
                for key, (spent, scope) in budget._carried_child_spend.items():
                    if scope == old:
                        budget._carried_child_spend[key] = (spent, new)
                if (parent := budget._parents.pop(old, None)) is not None:
                    budget._parents[new] = parent

    def restore_child_receipts(
        self,
        parent: str,
        receipts: Mapping[str, float],
        *,
        unknown: bool,
        recovered_under: str | None = None,
    ) -> None:
        """Restore inclusive receipts only for settled subtrees not already represented in the ledger."""
        for budget, _ in self._ledgers():
            with budget._lock:
                source = ("receipts", parent)
                if unknown:
                    budget._unknown_sources.add(source)
                else:
                    budget._unknown_sources.discard(source)
                for key, usd in receipts.items():
                    if key in budget._branch or key in budget._workflow_scopes:
                        continue
                    budget._parents[key] = parent
                    budget._branch[key] = budget._branch[parent]
                    budget._child_spend[key] = usd
                    if recovered_under is not None:
                        budget._carried_child_spend[key] = (usd, recovered_under)

    def unregister_child(self, key: str) -> None:
        """Release an attempt's slot while retaining charges already attributed to its branch."""
        for budget, _ in self._ledgers():
            with budget._lock:
                budget._active.discard(key)

    def _child_charge(self, key: str, spent: float, ancestor: str | None = None) -> float:
        if (carried := self._carried_child_spend.get(key)) is not None:
            prior, scope = carried
            if scope not in self._ancestors(ancestor):
                return spent - prior
        return spent

    def _totals(self, pending_children: float = 0.0) -> tuple[float, float, float]:
        children = sum((self._child_charge(key, usd) for key, usd in self._child_spend.items()), pending_children)
        own = sum(self._spend.values(), 0.0)
        return max(own + children, self._observed_total_usd or 0.0), children, own

    @property
    def total_spend_usd(self) -> float:
        """Aggregate spend of the root and all descendants, including the observed floor."""
        with self._lock:
            return self._totals()[0]

    @property
    def child_spend_usd(self) -> float:
        """Known spend of all descendants, excluding the root."""
        with self._lock:
            return self._totals()[1]

    @property
    def remaining_run_usd(self) -> float:
        """Known headroom under all applicable run caps."""
        return min(ledger._run_limit(scope).remaining_usd for ledger, scope in self._ledgers())

    @property
    def remaining_child_usd(self) -> float:
        """Known headroom for all further child work, also bounded by the run caps."""
        return self.remaining_for_child(None)

    @property
    def children_exhausted(self) -> bool:
        """Whether no more child work should be admitted."""
        return self.remaining_child_usd <= 0

    def _pending_spend(
        self,
        receipts: PendingReceipts | None,
        *,
        unknown_sources: set[_SpendSource] | None = None,
    ) -> dict[str, float]:
        """Project the known deltas and optionally update a copy of the ledger's completeness markers."""
        pending = {}
        for key, (usd, unknown) in (receipts or {}).items():
            if key in self._workflow_scopes:
                continue  # As on commit, a live workflow is already accounted for on this ledger.
            if unknown_sources is not None:
                _update_spend_completeness(unknown_sources, key, usd, unknown=unknown)
            if usd is not None:
                pending[key] = max(0.0, usd - self._child_spend.get(key, 0.0))
        return pending

    def _meter_snapshot(
        self,
        scope_key: str | None,
        pending_receipts: PendingReceipts | None,
    ) -> RunCostMeterSnapshot:
        with self._lock:
            unknown_sources = self._unknown_sources.copy() if pending_receipts else None
            pending = self._pending_spend(pending_receipts, unknown_sources=unknown_sources)
            spent, children, own = self._totals(sum(pending.values()))
            partial = bool(self._unknown_sources if unknown_sources is None else unknown_sources)
            unpriced = (
                partial and not (self._spend or self._child_spend or pending) and self._observed_total_usd is None
            )
            return RunCostMeterSnapshot(
                spent_usd=None if unpriced else spent,
                limit_usd=self.max_cost_usd,
                remaining_usd=remaining_cost_usd(spent, self.max_cost_usd),
                self_usd=own,
                subagents_usd=children,
                partial=partial,
                child_pool_usd=None if self._is_standalone_scope(scope_key) else self.child_pool_usd,
                child_pool_spent_usd=children,
                headroom_partial=partial,
            )

    def meter_snapshot(
        self,
        *,
        scope_key: str | None = None,
        pending_receipts: PendingReceipts | None = None,
    ) -> RunCostMeterSnapshot:
        """Select the tightest run and applicable child-pool bounds for the current scope."""
        meters = [ledger._meter_snapshot(scope_key, pending_receipts) for ledger, _ in self._ledgers()]
        run = min(meters, key=lambda meter: meter.remaining_usd)
        pool = min(meters, key=lambda meter: meter._child_pool_remaining_usd)
        return replace(
            run,
            child_pool_usd=pool.child_pool_usd,
            child_pool_spent_usd=pool.child_pool_spent_usd,
            headroom_partial=any(meter.headroom_partial for meter in meters),
        )

    def child_cap_meter(self, key: str) -> tuple[BudgetLimit | None, bool]:
        """Read the tightest explicit cap covering this child and whether its subtree spend is partial."""
        cap: BudgetLimit | None = None
        partial = False
        best_rank: tuple[float, bool, int] | None = None
        for ledger, _ in self._ledgers():
            with ledger._lock:
                distances = {ancestor: distance for distance, ancestor in enumerate(ledger._ancestors(key))}
                for ancestor, limit in ledger._explicit_cap_entries(key):
                    unknown = any(ancestor in ledger._ancestors(source) for _, source in ledger._unknown_sources)
                    rank = (limit.remaining_usd, not unknown, distances[ancestor])
                    if best_rank is None or rank < best_rank:
                        cap, partial, best_rank = limit, unknown, rank
        return cap, partial

    def _ancestors(self, key: str | None) -> Iterator[str]:
        while key is not None:
            yield key
            key = self._parents.get(key)

    def _ledgers(self) -> Iterator[tuple[RunCostBudget, _RunScope]]:
        yield self, "run_cap"
        session = self._session
        while session is not None:
            yield session, "session_cap"
            session = session._session

    def _explicit_limits(
        self,
        key: str | None,
        pending: Mapping[str, float] | None = None,
    ) -> Iterator[BudgetLimit]:
        """Yield known spend and each cap in the child's ancestry, with the lock held."""
        for _, limit in self._explicit_cap_entries(key, pending):
            yield limit

    def _explicit_cap_entries(
        self,
        key: str | None,
        pending: Mapping[str, float] | None = None,
    ) -> Iterator[tuple[str, BudgetLimit]]:
        """Yield each capped ancestor and its subtree spend, with the lock held."""
        for ancestor in self._ancestors(key):
            cap = self._explicit_caps.get(ancestor)
            if cap is not None:
                spent = sum(
                    self._child_charge(child, usd, ancestor)
                    for child, usd in self._child_spend.items()
                    if ancestor in self._ancestors(child)
                )
                spent += sum(
                    usd
                    for child, usd in (pending or {}).items()
                    if ancestor in self._ancestors(child if child in self._branch else key)
                )
                yield ancestor, BudgetLimit("explicit_cap", spent, cap)

    def _run_limit(self, scope: _RunScope) -> BudgetLimit:
        with self._lock:
            return BudgetLimit(scope, self._totals()[0], self.max_cost_usd)

    def _run_pool_limits(self, scope: _RunScope, *, pending_children: float = 0.0) -> tuple[BudgetLimit, BudgetLimit]:
        """Read matching spend and cap pairs, with the lock held."""
        run, children, _ = self._totals(pending_children)
        return BudgetLimit(scope, run, self.max_cost_usd), BudgetLimit("child_pool", children, self.child_pool_usd)

    def exhausted_run_limit(self) -> BudgetLimit | None:
        """Return the reached run or session cap, excluding pool and subtree limits."""
        for ledger, scope in self._ledgers():
            if (run := ledger._run_limit(scope)).remaining_usd <= 0:
                return run
        return None

    def _admission_limit(self, key: str | None, scope: _RunScope, receipts: PendingReceipts | None) -> BudgetLimit:
        with self._lock:
            pending = self._pending_spend(receipts)
            run, pool = self._run_pool_limits(scope, pending_children=sum(pending.values()))
            general = run if self._is_standalone_scope(key) else _tighter(run, pool)
            return min((*self._explicit_limits(key, pending), general), key=lambda limit: limit.remaining_usd)

    def child_admission_limit(
        self,
        key: str | None,
        *,
        pending_receipts: PendingReceipts | None = None,
    ) -> BudgetLimit:
        """Read the tightest child admission bound, optionally projecting uncommitted delivery charges."""
        return min(
            (ledger._admission_limit(key, scope, pending_receipts) for ledger, scope in self._ledgers()),
            key=lambda limit: limit.remaining_usd,
        )

    def remaining_for_child(self, key: str | None) -> float:
        """Return headroom for child work under the given scope, or the general reserve without one."""
        return self.child_admission_limit(key).remaining_usd

    def _branch_owner(self, root: _BranchKey, parent: str | None) -> _BranchKey:
        return root if parent is None else self._branch.get(parent, parent)

    def workflow_correction_stop(
        self,
        branch: _WorkflowBranch,
        *,
        parent: str | None,
        scope_key: str | None = None,
    ) -> BudgetLimit | None:
        """Capture a node's exhausted share before starting another turn of the same generation."""
        for ledger, scope in self._ledgers():
            with ledger._lock:
                if ledger._is_standalone_scope(scope_key or parent):
                    continue
                run, pool = ledger._run_pool_limits(scope)
                share = ledger._share_limit(ledger._branch_owner(branch, parent), _tighter(run, pool).remaining_usd)
                if share.remaining_usd <= 0:
                    return share
        return None

    def _is_standalone_scope(self, key: str | None) -> bool:
        return any(self._workflow_scopes.get(ancestor, False) for ancestor in self._ancestors(key))

    def _share_limit(self, branch: _BranchKey, remaining: float) -> BudgetLimit:
        """Price the share with the branch in the active cohort, including before admission."""
        active = {self._branch[key] for key in self._active} | {branch}
        branch_spend, active_spend = 0.0, 0.0
        for child, gross in self._child_spend.items():
            spent = self._child_charge(child, gross)
            owner = self._branch.get(child, child)
            if owner == branch:
                branch_spend += spent
            if owner in active:
                active_spend += spent
        # Add back the active branches' charges before dividing: each branch can spend its own share once.
        return BudgetLimit("branch_share", branch_spend, (remaining + active_spend) / len(active))

    def _child_limits(
        self,
        key: str,
        scope: _RunScope,
    ) -> tuple[BudgetLimit | None, BudgetLimit | None, BudgetLimit | None, BudgetLimit | None, bool]:
        with self._lock:
            run, pool = self._run_pool_limits(scope)
            standalone = self._is_standalone_scope(key)
            explicit = min(
                (limit for limit in self._explicit_limits(key) if limit_reached(limit.spent_usd, 0.90 * limit.cap_usd)),
                key=lambda limit: limit.remaining_usd,
                default=None,
            )
            hard = explicit if explicit is not None and explicit.remaining_usd <= 0 else None
            if hard is None and run.remaining_usd <= 0:
                hard = run
            over = None
            if not standalone:
                if pool.remaining_usd <= 0:
                    over = pool
                else:
                    share = self._share_limit(self._branch.get(key, key), _tighter(run, pool).remaining_usd)
                    if share.remaining_usd <= 0:
                        over = share
            threshold = 0.90 * run.cap_usd
            at_wrap = run.spent_usd >= threshold
            run_wrap = run if at_wrap and (standalone or pool.cap_usd >= threshold) else None
            return hard, over, explicit, run_wrap, not at_wrap

    def child_limit_decision(self, child_key: str, *, request_index: int) -> tuple[_ChildDecision, BudgetLimit | None]:
        """Allow a request, one tool-free wrap-up if safe, or no further requests, with the binding limit."""
        hard = over = explicit = run_wrap = None
        can_wrap = True
        for ledger, scope in self._ledgers():
            local_hard, local_over, local_explicit, local_wrap, local_can_wrap = ledger._child_limits(child_key, scope)
            hard = hard or local_hard
            over = over or local_over
            if local_explicit is not None:
                explicit = local_explicit if explicit is None else _tighter(explicit, local_explicit)
            run_wrap = run_wrap or local_wrap
            can_wrap &= local_can_wrap
        with self._lock:
            if (stop := hard or self._wrapped.get(child_key)) is not None:
                return "stop", stop
            wrap = explicit or (run_wrap if over is None else over if request_index > 0 and can_wrap else None)
            if wrap is not None:
                self._wrapped[child_key] = wrap
                return "wrap_up", wrap
            return ("stop", over) if over is not None else ("allow", None)

    def format_budget_status(
        self,
        *,
        stop: BudgetLimit | None = None,
        scope_key: str | None = None,
        admission: BudgetLimit | None = None,
        pending_receipts: PendingReceipts | None = None,
    ) -> BudgetStatus:
        """Capture ledger facts and an optional binding decision, with scoped child admission headroom."""
        meter = self.meter_snapshot(scope_key=scope_key, pending_receipts=pending_receipts)
        admission = admission or self.child_admission_limit(scope_key, pending_receipts=pending_receipts)
        return {
            "limiting_scope": "none",
            "run_spend_usd": meter.spent_usd or 0.0,
            "run_cap_usd": meter.limit_usd,
            "run_remaining_usd": meter.remaining_usd,
            "child_spend_usd": meter.child_pool_spent_usd,
            "child_pool_cap_usd": meter.child_pool_usd,
            # A subtree cap doesn't reserve extra headroom for the lead.
            "lead_remaining_usd": meter.remaining_usd - meter.child_remaining_usd,
            "cost_unknown": meter.headroom_partial,
            **caller_budget_headroom(admission.remaining_usd),
            **(stop.facts() if stop is not None else {}),
        }

    def child_refusal(self, scope_key: str | None = None, *, stop: BudgetLimit | None = None) -> str:
        """Return a structured refusal for the scope trying to start more child work."""
        admission = self.child_admission_limit(scope_key)
        status = self.format_budget_status(stop=stop or admission, scope_key=scope_key, admission=admission)
        return json.dumps({"budget_stopped": status})


def _finite_number(value: float) -> bool:
    return (
        not isinstance(value, bool) and isinstance(value, (int, float)) and -float_info.max <= value <= float_info.max
    )


def format_duration(seconds: float) -> str:
    """Render a duration in seconds, tenths of a minute, or whole minutes."""
    if seconds < 60:
        return f"{int(seconds)}s"
    if seconds < 600:
        return f"{seconds / 60:.1f}m"
    return f"{int(seconds / 60)}m"


def format_usd(value: float, *, partial: bool = False, upper_bound: bool = False) -> str:
    """Render dollars, optionally marked as a spend floor or a headroom ceiling."""
    precision = 3 if value < 0.01 else 2 if value < 10 else 1
    if upper_bound and (rounded := round(value, precision)) < value:
        value = rounded + 10**-precision
    return f"{'≤' if upper_bound else ''}${value:.{precision}f}{'+' if partial else ''}"


def format_wall_time(elapsed: float, limit: float, *, show_percentage: bool = False) -> str:
    """Render a budget window including explicit remaining or overdue time."""
    difference = limit - elapsed
    progress = f" {round(elapsed / limit * 100)}%" if show_percentage else ""
    remaining = f"{format_duration(abs(difference))} {'overdue' if difference < 0 else 'left'}"
    return f"{format_duration(elapsed)}/{format_duration(limit)}{progress} ({remaining})"


@dataclass(frozen=True, slots=True)
class WallTimeBudget:
    """An advisory wall-time window; it does not set a deadline or stop any work."""

    started_monotonic: float
    seconds: float

    def __post_init__(self) -> None:
        """Require a finite start and a finite, positive window length."""
        if not _finite_number(self.started_monotonic) or not _finite_number(self.seconds) or self.seconds <= 0:
            msg = "WallTimeBudget requires a finite start and positive finite seconds."
            raise ValueError(msg)

    def elapsed_seconds(self, now: float | None = None) -> float:
        """Return elapsed time in the budget's own monotonic window."""
        return max(0.0, (monotonic() if now is None else now) - self.started_monotonic)


_WALL_TIME: ContextVar[WallTimeBudget | None] = ContextVar("wall_time_budget", default=None)


def current_wall_time_budget() -> WallTimeBudget | None:
    """Return the advisory window bound to this execution context."""
    return _WALL_TIME.get()


@contextmanager
def wall_time_budget_scope(budget: WallTimeBudget | None) -> Iterator[None]:
    """Bind an advisory window for this execution and tasks spawned by it."""
    token = _WALL_TIME.set(budget)
    try:
        yield
    finally:
        _WALL_TIME.reset(token)


@dataclass(frozen=True, slots=True, eq=False)
class _WorkflowBudgetRegistration:
    budget: RunCostBudget
    parent_child_id: str | None = None
    scope_key: str | None = None
    has_outer_cap: bool = True


_CURRENT: ContextVar[RunCostBudget | None] = ContextVar("run_cost_budget", default=None)
_WORKFLOWS: dict[str, _WorkflowBudgetRegistration] = {}
_WORKFLOW_LOCK = Lock()


def current_run_cost_budget() -> RunCostBudget | None:
    """Return the budget bound to the current execution context, if any."""
    return _CURRENT.get()


@contextmanager
def run_cost_budget_scope(budget: RunCostBudget | None) -> Iterator[None]:
    """Bind a budget for this execution and tasks spawned by it."""
    token = _CURRENT.set(budget)
    try:
        yield
    finally:
        _CURRENT.reset(token)


def register_workflow_budget(
    run_id: str,
    budget: RunCostBudget,
    *,
    parent_child_id: str | None = None,
    scope_key: str | None = None,
    has_outer_cap: bool = True,
) -> object:
    """Bridge a workflow RPC to its caller's budget and return this registration's cleanup token."""
    entry = _WorkflowBudgetRegistration(budget, parent_child_id, scope_key, has_outer_cap)
    with _WORKFLOW_LOCK:
        _WORKFLOWS[run_id] = entry
    return entry


def lookup_workflow_budget_binding(run_id: str) -> _WorkflowBudgetRegistration | None:
    """Look up the live workflow's ledger and ancestry across a loopback RPC boundary."""
    with _WORKFLOW_LOCK:
        return _WORKFLOWS.get(run_id)


def unregister_workflow_budget(run_id: str, token: object) -> None:
    """Remove this registration without disturbing a successor's binding."""
    with _WORKFLOW_LOCK:
        if (entry := _WORKFLOWS.get(run_id)) is not None and entry is token:
            del _WORKFLOWS[run_id]
