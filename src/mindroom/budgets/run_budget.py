"""Live, request-boundary spend limits for one root and its descendants."""

from __future__ import annotations

import json
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from sys import float_info
from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING, Literal

from mindroom.budgets.limits import limit_reached, remaining_cost_usd, validate_max_cost_usd

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator, Mapping

__all__ = [
    "DEFAULT_CHILD_BUDGET_FRACTION",
    "BudgetLimit",
    "BudgetStatus",
    "RunCostBudget",
    "RunCostMeterSnapshot",
    "WallTimeBudget",
    "caller_budget_headroom",
    "current_run_cost_budget",
    "current_wall_time_budget",
    "format_duration",
    "format_usd",
    "format_wall_time",
    "lookup_workflow_budget_binding",
    "mark_workflow_budget_stopped",
    "record_workflow_budget_stop",
    "register_workflow_budget",
    "run_cost_budget_scope",
    "unregister_workflow_budget",
    "validate_child_budget_fraction",
    "wall_time_budget_scope",
    "workflow_budget_reporting",
    "workflow_budget_status",
    "workflow_budget_stopped",
]

DEFAULT_CHILD_BUDGET_FRACTION = 0.75

type _WorkflowBranch = tuple[str, str, int]
type _BranchKey = str | _WorkflowBranch
type _RunScope = Literal["run_cap", "session_cap"]
type _LimitingScope = Literal["child_pool", "run_cap", "explicit_cap", "branch_share", "session_cap"]
type _ChildDecision = Literal["allow", "wrap_up", "stop"]
type BudgetStatus = dict[str, float | bool | str | None]
type _WorkflowBudgetReport = dict[str, BudgetStatus]
type _BudgetStopWriter = Callable[[BudgetLimit], Awaitable[None]]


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


def _tighter(left: BudgetLimit, right: BudgetLimit) -> BudgetLimit:
    return right if right.remaining_usd < left.remaining_usd else left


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
    unattributed_usd: float
    partial: bool
    child_pool_usd: float
    child_pool_spent_usd: float
    headroom_partial: bool

    @property
    def child_remaining_usd(self) -> float:
        """Known-spend headroom for new children, subject to both the run cap and the child pool."""
        return min(self.remaining_usd, self._child_pool_remaining_usd)

    @property
    def _child_pool_remaining_usd(self) -> float:
        return remaining_cost_usd(self.child_pool_spent_usd, self.child_pool_usd)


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
        self._active: set[str] = set()
        self._wrapped: dict[str, BudgetLimit] = {}
        self._unknown_sources: set[tuple[Literal["own", "receipts"], str]] = set()
        self._observed_total_usd: float | None = None

    def for_send(self, max_cost_usd: float | None, child_budget_fraction: float) -> RunCostBudget:
        """Apply additional limits to a send without losing session-level charges or headroom."""
        return RunCostBudget(
            self.max_cost_usd if max_cost_usd is None else max_cost_usd,
            child_budget_fraction,
            _session=self,
        )

    def record_spend(self, key: str, cost_usd: float | None, *, is_child: bool, unknown: bool = False) -> None:
        """Record a cumulative own-cost observation without charging it twice or going backwards."""
        if self._session is not None:
            self._session.record_spend(key, cost_usd, is_child=is_child, unknown=unknown)
        with self._lock:
            if is_child and key in self._workflow_scopes:
                return  # A live workflow ledger already accounts for this inclusive receipt.
            ledger = self._child_spend if is_child else self._spend
            if cost_usd is not None and cost_usd < ledger.get(key, 0.0):
                return
            source = ("own", key)
            if unknown:
                self._unknown_sources.add(source)
            elif cost_usd is not None:
                self._unknown_sources.discard(source)
            if cost_usd is not None:
                ledger[key] = cost_usd

    def record_observed_total_usd(self, total_usd: float) -> None:
        """Raise the aggregate spend floor without attributing any of it to individual runs."""
        if not _finite_number(total_usd) or total_usd < 0:
            msg = "Observed total USD must be finite and nonnegative."
            raise ValueError(msg)
        if self._session is not None:
            self._session.record_observed_total_usd(total_usd)
            return
        with self._lock:
            self._observed_total_usd = max(self._observed_total_usd or 0.0, float(total_usd))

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
        if self._session is not None:
            self._session.register_child(
                key,
                parent,
                explicit_cap_usd,
                workflow_branch=workflow_branch,
                cap_parent=cap_parent,
            )
        with self._lock:
            self._branch[key] = self._branch_owner(workflow_branch or key, parent)
            if parent is None:
                self._active.add(key)
            if (ancestor := cap_parent if cap_parent is not None else parent) is not None:
                self._parents[key] = ancestor
            if explicit_cap_usd is not None:
                self._explicit_caps[key] = explicit_cap_usd

    def register_workflow_scope(
        self,
        scope_key: str,
        *,
        parent: str | None,
        explicit_cap_usd: float | None,
        standalone: bool = False,
    ) -> None:
        """Track workflow charges and any shared cap without claiming a fair-share branch."""
        if self._session is not None:
            self._session.register_workflow_scope(
                scope_key,
                parent=parent,
                explicit_cap_usd=explicit_cap_usd,
                standalone=standalone,
            )
        with self._lock:
            self._workflow_scopes[scope_key] = standalone
            if parent is not None:
                self._parents[scope_key] = parent
            if explicit_cap_usd is not None:
                self._explicit_caps[scope_key] = explicit_cap_usd

    def restore_child_receipts(self, parent: str, receipts: Mapping[str, float], *, unknown: bool) -> None:
        """Restore inclusive receipts only for settled subtrees not already represented in the ledger."""
        if self._session is not None:
            self._session.restore_child_receipts(parent, receipts, unknown=unknown)
        with self._lock:
            source = ("receipts", parent)
            if unknown:
                self._unknown_sources.add(source)
            else:
                self._unknown_sources.discard(source)
            for key, usd in receipts.items():
                if key in self._branch or key in self._workflow_scopes:
                    continue
                self._parents[key] = parent
                self._branch[key] = self._branch[parent]
                self._child_spend[key] = usd

    def unregister_child(self, key: str) -> None:
        """Release an attempt's slot while retaining charges already attributed to its branch."""
        if self._session is not None:
            self._session.unregister_child(key)
        with self._lock:
            self._active.discard(key)

    def _totals(self, pending_children: float = 0.0) -> tuple[float, float, float]:
        children = sum(self._child_spend.values(), pending_children)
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
        with self._lock:
            remaining = remaining_cost_usd(self._totals()[0], self.max_cost_usd)
        return remaining if self._session is None else min(remaining, self._session.remaining_run_usd)

    @property
    def remaining_child_usd(self) -> float:
        """Known headroom for all further child work, also bounded by the run caps."""
        return self.remaining_for_child(None)

    def remaining_after_child_receipts(self, receipts: Mapping[str, float]) -> float:
        """Project top-level child admission after these receipts, without charging an uncommitted delivery."""
        with self._lock:
            pending = sum(
                max(0.0, usd - self._child_spend.get(key, 0.0))
                for key, usd in receipts.items()
                if key not in self._workflow_scopes
            )
            run, pool = self._run_pool_limits("run_cap", pending_children=pending)
            local = min(run.remaining_usd, pool.remaining_usd)
        return local if self._session is None else min(local, self._session.remaining_after_child_receipts(receipts))

    @property
    def children_exhausted(self) -> bool:
        """Whether no more child work should be admitted."""
        return self.remaining_child_usd <= 0

    def meter_snapshot(self) -> RunCostMeterSnapshot:
        """Select the run and child-pool bounds independently by known-spend headroom."""
        with self._lock:
            spent, children, own = self._totals()
            partial = bool(self._unknown_sources)
            unpriced = partial and not (self._spend or self._child_spend) and self._observed_total_usd is None
            local = RunCostMeterSnapshot(
                spent_usd=None if unpriced else spent,
                limit_usd=self.max_cost_usd,
                remaining_usd=remaining_cost_usd(spent, self.max_cost_usd),
                self_usd=own,
                subagents_usd=children,
                unattributed_usd=spent - (own + children),
                partial=partial,
                child_pool_usd=self.child_pool_usd,
                child_pool_spent_usd=children,
                headroom_partial=partial,
            )
        if self._session is None:
            return local
        outer = self._session.meter_snapshot()
        run = outer if outer.remaining_usd < local.remaining_usd else local
        pool = outer if outer._child_pool_remaining_usd < local._child_pool_remaining_usd else local
        return replace(
            run,
            child_pool_usd=pool.child_pool_usd,
            child_pool_spent_usd=pool.child_pool_spent_usd,
            headroom_partial=local.headroom_partial or outer.headroom_partial,
        )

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

    def _explicit_limits(self, key: str | None) -> Iterator[BudgetLimit]:
        """Yield known spend and each cap in the child's ancestry, with the lock held."""
        for ancestor in self._ancestors(key):
            cap = self._explicit_caps.get(ancestor)
            if cap is not None:
                spent = sum(usd for child, usd in self._child_spend.items() if ancestor in self._ancestors(child))
                yield BudgetLimit("explicit_cap", spent, cap)

    def _run_pool_limits(self, scope: _RunScope, *, pending_children: float = 0.0) -> tuple[BudgetLimit, BudgetLimit]:
        """Read matching spend and cap pairs, with the lock held."""
        run, children, _ = self._totals(pending_children)
        return BudgetLimit(scope, run, self.max_cost_usd), BudgetLimit("child_pool", children, self.child_pool_usd)

    def exhausted_run_limit(self) -> BudgetLimit | None:
        """Return the reached run or session cap, excluding pool and subtree limits."""
        for ledger, scope in self._ledgers():
            with ledger._lock:
                run, _ = ledger._run_pool_limits(scope)
                if run.remaining_usd <= 0:
                    return run
        return None

    def child_admission_limit(self, key: str | None) -> BudgetLimit:
        """Read the tightest child admission bound for this scope (without fair-share scheduling)."""
        with self._lock:
            run, pool = self._run_pool_limits("run_cap")
            general = run if self._is_standalone_scope(key) else _tighter(run, pool)
            local = min((*self._explicit_limits(key), general), key=lambda limit: limit.remaining_usd)
        if self._session is None:
            return local
        outer = self._session.child_admission_limit(key)
        if outer.scope == "run_cap":
            outer = replace(outer, scope="session_cap")
        return _tighter(local, outer)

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

    def format_budget_status(self, *, stop: BudgetLimit | None = None, scope_key: str | None = None) -> BudgetStatus:
        """Capture ledger facts and an optional binding decision, with scoped child admission headroom."""
        meter = self.meter_snapshot()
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
            **caller_budget_headroom(self.remaining_for_child(scope_key)),
            **(stop.facts() if stop is not None else {}),
        }

    def child_refusal(self, scope_key: str | None = None, *, stop: BudgetLimit | None = None) -> str:
        """Return a structured refusal for the scope trying to start more child work."""
        status = self.format_budget_status(stop=stop or self.child_admission_limit(scope_key), scope_key=scope_key)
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
    report: _WorkflowBudgetReport | None
    parent_child_id: str | None = None
    scope_key: str | None = None
    has_outer_cap: bool = True
    save_stop: _BudgetStopWriter | None = None


_CURRENT: ContextVar[RunCostBudget | None] = ContextVar("run_cost_budget", default=None)
_REPORT: ContextVar[_WorkflowBudgetReport | None] = ContextVar("workflow_budget_report", default=None)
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
    save_stop: _BudgetStopWriter | None = None,
) -> object:
    """Bridge a workflow RPC to its caller's budget and return this registration's cleanup token."""
    entry = _WorkflowBudgetRegistration(budget, _REPORT.get(), parent_child_id, scope_key, has_outer_cap, save_stop)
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


@contextmanager
def workflow_budget_reporting() -> Iterator[None]:
    """Retain budget-stop notices for just this start or resume and its final delivery."""
    token = _REPORT.set({})
    try:
        yield
    finally:
        _REPORT.reset(token)


def mark_workflow_budget_stopped(
    run_id: str,
    stop: BudgetLimit,
    *,
    budget: RunCostBudget | None = None,
    terminal: bool = False,
) -> BudgetStatus:
    """Capture facts across RPCs, preferring workflow cutoffs to individual node stops in the report."""
    with _WORKFLOW_LOCK:
        entry = _WORKFLOWS.get(run_id)
        report = _REPORT.get() if entry is None else entry.report
    if budget is None:
        budget = current_run_cost_budget() if entry is None else entry.budget
    facts = stop.facts() if budget is None else budget.format_budget_status(stop=stop)
    if report is not None:
        with _WORKFLOW_LOCK:
            if terminal or run_id not in report:
                report[run_id] = facts
    return facts


async def record_workflow_budget_stop(run_id: str, stop: BudgetLimit, *, budget: RunCostBudget) -> BudgetStatus:
    """Retain a model request decision on the ledger and, for a managed invocation, with its run."""
    entry = lookup_workflow_budget_binding(run_id)
    facts = mark_workflow_budget_stopped(run_id, stop, budget=budget)
    if entry is not None and entry.save_stop is not None and entry.budget is budget:
        await entry.save_stop(stop)
    return facts


def workflow_budget_status(run_id: str, *, caller_remaining_usd: float | None) -> BudgetStatus | None:
    """Deliver the captured stop with the receiving caller's current admission headroom."""
    with _WORKFLOW_LOCK:
        report = _REPORT.get()
        if report is None or (facts := report.get(run_id)) is None:
            return None
        return facts | caller_budget_headroom(caller_remaining_usd)


def workflow_budget_stopped(run_id: str) -> bool:
    """Return whether this invocation of the workflow stopped for cost."""
    with _WORKFLOW_LOCK:
        report = _REPORT.get()
        return report is not None and run_id in report
