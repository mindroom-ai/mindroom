"""Live, request-boundary spend limits for one root and its descendants."""

from __future__ import annotations

import json
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from math import inf
from sys import float_info
from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING, Literal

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
type _SpendSource = tuple[Literal["own", "receipts", "workflow"], str]
type BudgetStatus = dict[str, float | bool | str | None]
type PendingReceipts = Mapping[str, tuple[float | None, bool]]


@dataclass(frozen=True, slots=True)
class BudgetLimit:
    """The spend and matching cap observed at a decision, before the ledger or active cohort can change."""

    scope: _LimitingScope
    spent_usd: float
    cap_usd: float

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
        self._branch: dict[str, _BranchKey] = {}
        self._parents: dict[str, str] = {}
        self._explicit_caps: dict[str, float] = {}
        self._workflow_scopes: dict[str, bool] = {}
        self._workflow_floors: dict[str, float] = {}
        self._dedicated_floor_usd = 0.0
        self._active: set[str] = set()
        self._wrapped: dict[str, BudgetLimit] = {}
        self._unknown_sources: set[_SpendSource] = set()
        self._unreadable_scopes: set[str] = set()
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
    ) -> None:
        """Record a cumulative cost, associating a new receipt with the child who received it if given."""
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
    ) -> None:
        """Track branch ownership through the parent, and cap ancestry through any intervening workflow scope."""
        for budget, _ in self._ledgers():
            with budget._lock:
                budget._branch[key] = budget._branch_owner(workflow_branch or key, parent)
                if parent is None:
                    budget._active.add(key)
                if (ancestor := cap_parent if cap_parent is not None else parent) is not None:
                    budget._parents[key] = ancestor
                if explicit_cap_usd is not None:
                    budget._explicit_caps[key] = explicit_cap_usd

    def register_workflow_scope(
        self,
        scope_key: str,
        *,
        parent: str | None,
        explicit_cap_usd: float | None,
        standalone: bool = False,
        prior_spend_usd: float = 0.0,
        prior_cost_unknown: bool = False,
        prior_unreadable: bool = False,
        dedicated: bool = False,
    ) -> None:
        """Track workflow charges and any shared cap without claiming a fair-share branch."""
        for budget, _ in self._ledgers():
            with budget._lock:
                budget._workflow_scopes[scope_key] = standalone
                if prior_spend_usd:
                    budget._workflow_floors[scope_key] = prior_spend_usd
                if prior_cost_unknown:
                    budget._unknown_sources.add(("workflow", scope_key))
                if prior_unreadable:
                    budget._unreadable_scopes.add(scope_key)
                if dedicated:
                    # The root floor already includes settled spend in its nested runs.
                    budget._dedicated_floor_usd = prior_spend_usd
                if parent is not None:
                    budget._parents[scope_key] = parent
                if explicit_cap_usd is not None:
                    budget._explicit_caps[scope_key] = explicit_cap_usd

    def set_unreadable(self, key: str, unreadable: bool) -> None:
        """Track a source's checkpoint readability in every ledger sharing its spend."""
        for budget, _ in self._ledgers():
            with budget._lock:
                if unreadable:
                    budget._unreadable_scopes.add(key)
                else:
                    budget._unreadable_scopes.discard(key)

    def has_unreadable_spend(self) -> bool:
        """Check for storage loss, not merely missing pricing."""
        for ledger, _ in self._ledgers():
            with ledger._lock:
                if ledger._unreadable_scopes:
                    return True
        return False

    def restore_child_receipts(
        self,
        parent: str,
        receipts: Mapping[str, float],
        *,
        unknown: bool,
        retained_fallback_usd: float | None = None,
    ) -> None:
        """Restore missing descendant receipts, treating any retained subtotal as a spend floor."""
        fallback_key = f"{parent}:retained"
        for budget, _ in self._ledgers():
            with budget._lock:
                source = ("receipts", parent)
                if unknown:
                    budget._unknown_sources.add(source)
                else:
                    budget._unknown_sources.discard(source)
                budget._child_spend.pop(fallback_key, None)
                budget._parents.pop(fallback_key, None)
                budget._branch.pop(fallback_key, None)
                if retained_fallback_usd is None:
                    restored = receipts
                else:
                    represented = sum(
                        usd
                        for key, usd in budget._child_spend.items()
                        if key != parent and parent in budget._ancestors(key)
                    )
                    shortfall = retained_fallback_usd - represented
                    restored = {fallback_key: shortfall} if shortfall > 0 else {}
                for key, usd in restored.items():
                    if key in budget._branch or key in budget._workflow_scopes:
                        continue
                    budget._parents[key] = parent
                    budget._branch[key] = budget._branch[parent]
                    budget._child_spend[key] = usd

    def tracks_child(self, key: str) -> bool:
        """Return whether any ledger in this budget already tracks ``key``."""
        for budget, _ in self._ledgers():
            with budget._lock:
                if key in budget._branch or key in budget._child_spend or key in budget._unreadable_scopes:
                    return True
        return False

    def unregister_child(self, key: str) -> None:
        """Release an attempt's slot while retaining charges already attributed to its branch."""
        for budget, _ in self._ledgers():
            with budget._lock:
                budget._active.discard(key)

    def _totals(self, pending_children: float = 0.0) -> tuple[float, float, float]:
        children = sum(self._child_spend.values(), pending_children + self._dedicated_floor_usd)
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
                partial
                and not (self._spend or self._child_spend or pending or self._dedicated_floor_usd)
                and self._observed_total_usd is None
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
                    (usd for child, usd in self._child_spend.items() if ancestor in self._ancestors(child)),
                    self._workflow_floors.get(ancestor, 0.0),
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
        for child, spent in self._child_spend.items():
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
