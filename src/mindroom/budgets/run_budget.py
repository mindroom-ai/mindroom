"""Live, request-boundary spend limits for one root and its descendants."""

from __future__ import annotations

import json
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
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
    "RunCostBudget",
    "RunCostMeterSnapshot",
    "WallTimeBudget",
    "current_run_cost_budget",
    "current_wall_time_budget",
    "lookup_workflow_budget_binding",
    "mark_workflow_budget_stopped",
    "register_workflow_budget",
    "run_cost_budget_scope",
    "unregister_workflow_budget",
    "validate_child_budget_fraction",
    "wall_time_budget_scope",
    "workflow_budget_reporting",
    "workflow_budget_stopped",
]

DEFAULT_CHILD_BUDGET_FRACTION = 0.75
_SYNTHESIZE = "Do not launch or continue this child work; synthesize now from available findings."

type _WorkflowBranch = tuple[str, str, int]
type _BranchKey = str | _WorkflowBranch


def validate_child_budget_fraction(value: float) -> None:
    """Require a positive fraction of the run's budget, at most one."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1:
        msg = "child_budget_fraction must be greater than 0 and at most 1."
        raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class RunCostMeterSnapshot:
    """Aggregate spend and cap from the same ledger."""

    spent_usd: float | None
    limit_usd: float
    partial: bool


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
        self._wrapped: set[str] = set()
        self._unknown = False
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
            self._unknown |= unknown
            if cost_usd is not None:
                ledger = self._child_spend if is_child else self._spend
                ledger[key] = max(ledger.get(key, 0.0), cost_usd)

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
            self._unknown |= unknown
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

    def _totals(self) -> tuple[float, float]:
        children = sum(self._child_spend.values(), 0.0)
        known_local = sum(self._spend.values(), children)
        return max(known_local, self._observed_total_usd or 0.0), children

    def _remaining(self, run: float, children: float, *, standalone: bool = False) -> tuple[float, float]:
        remaining_run = remaining_cost_usd(run, self.max_cost_usd)
        remaining_pool = remaining_run if standalone else remaining_cost_usd(children, self.child_pool_usd)
        return remaining_run, min(remaining_run, remaining_pool)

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
            remaining = self._remaining(*self._totals())[0]
        return remaining if self._session is None else min(remaining, self._session.remaining_run_usd)

    @property
    def remaining_child_usd(self) -> float:
        """Known headroom for all further child work, also bounded by the run caps."""
        return self.remaining_for_child(None)

    @property
    def children_exhausted(self) -> bool:
        """Whether no more child work should be admitted."""
        return self.remaining_child_usd <= 0

    def meter_snapshot(self) -> RunCostMeterSnapshot:
        """Return the matching spend and cap of the ledger with the least run headroom."""
        with self._lock:
            spent, _ = self._totals()
            unknown = self._unknown and spent == 0.0 and self._observed_total_usd is None
            local = RunCostMeterSnapshot(None if unknown else spent, self.max_cost_usd, self._unknown)
        if self._session is not None:
            outer = self._session.meter_snapshot()
            if remaining_cost_usd(outer.spent_usd or 0.0, outer.limit_usd) < remaining_cost_usd(spent, local.limit_usd):
                return outer
        return local

    def _ancestors(self, key: str | None) -> Iterator[str]:
        while key is not None:
            yield key
            key = self._parents.get(key)

    def _explicit_usage(self, key: str) -> Iterator[tuple[float, float]]:
        """Yield known spend and each cap in the child's ancestry, with the lock held."""
        for ancestor in self._ancestors(key):
            cap = self._explicit_caps.get(ancestor)
            if cap is not None:
                spent = sum(usd for child, usd in self._child_spend.items() if ancestor in self._ancestors(child))
                yield spent, cap

    def _explicit_headroom(self, key: str) -> float:
        return min((remaining_cost_usd(spent, cap) for spent, cap in self._explicit_usage(key)), default=inf)

    def _scoped_remaining(self, run: float, children: float, key: str | None) -> tuple[float, float]:
        """Return run and scoped child headroom with the ledger lock held."""
        run_remaining, remaining = self._remaining(run, children, standalone=self._is_standalone_scope(key))
        return run_remaining, remaining if key is None else min(remaining, self._explicit_headroom(key))

    def remaining_for_child(self, key: str | None) -> float:
        """Return headroom for child work under the given scope, or the general reserve without one."""
        with self._lock:
            _, remaining = self._scoped_remaining(*self._totals(), key)
        return remaining if self._session is None else min(remaining, self._session.remaining_for_child(key))

    def _branch_owner(self, root: _BranchKey, parent: str | None) -> _BranchKey:
        return root if parent is None else self._branch.get(parent, parent)

    def workflow_correction_exhausted(
        self,
        branch: _WorkflowBranch,
        *,
        parent: str | None,
        scope_key: str | None = None,
    ) -> bool:
        """Check a node's cumulative share before starting another attempt of the same generation."""
        cap_parent = scope_key or parent
        with self._lock:
            owner = self._branch_owner(branch, parent)
            standalone = self._is_standalone_scope(cap_parent)
            _, remaining = self._remaining(*self._totals(), standalone=standalone)
            exhausted = (
                remaining <= 0
                or (cap_parent is not None and self._explicit_headroom(cap_parent) <= 0)
                or (not standalone and self._share_exhausted(owner, remaining))
            )
        return exhausted or (
            self._session is not None
            and self._session.workflow_correction_exhausted(branch, parent=parent, scope_key=scope_key)
        )

    def _is_standalone_scope(self, key: str | None) -> bool:
        return any(self._workflow_scopes.get(ancestor, False) for ancestor in self._ancestors(key))

    def _share_exhausted(self, branch: _BranchKey, remaining: float) -> bool:
        """Test the branch's share of the pool, including it in the cohort even before admission."""
        active = {self._branch[key] for key in self._active} | {branch}
        branch_spend, active_spend = 0.0, 0.0
        for child, spent in self._child_spend.items():
            owner = self._branch.get(child, child)
            if owner == branch:
                branch_spend += spent
            if owner in active:
                active_spend += spent
        # Add back the active branches' charges before dividing: each branch can spend its own share once.
        return limit_reached(branch_spend, (remaining + active_spend) / len(active))

    def _child_limits(self, key: str) -> tuple[bool, bool, bool, bool, bool]:
        with self._lock:
            run, children = self._totals()
            wrap_threshold = 0.90 * self.max_cost_usd
            branch = self._branch.get(key, key)
            standalone = self._is_standalone_scope(key)
            run_remaining, remaining = self._remaining(run, children, standalone=standalone)
            hard_stop = run_remaining <= 0
            explicit_wrap = False
            for spent, cap in self._explicit_usage(key):
                hard_stop |= limit_reached(spent, cap)
                explicit_wrap |= limit_reached(spent, 0.90 * cap)
            pool_over = remaining <= 0 or (not standalone and self._share_exhausted(branch, remaining))
            pool_wrap = (standalone or self.child_pool_usd >= wrap_threshold) and run >= wrap_threshold
            return hard_stop, pool_over, explicit_wrap, pool_wrap, run < wrap_threshold

    def child_limit_decision(
        self,
        child_key: str,
        *,
        request_index: int,
    ) -> Literal["allow", "wrap_up", "stop"]:
        """Allow a request, one tool-free wrap-up if safe, or no further requests for a registered child."""
        hard_stop, pool_over, explicit_wrap, pool_wrap, can_wrap = self._child_limits(child_key)
        outer = self._session
        while outer is not None:
            outer_stop, outer_over, outer_explicit, outer_pool, outer_can_wrap = outer._child_limits(child_key)
            hard_stop |= outer_stop
            pool_over |= outer_over
            explicit_wrap |= outer_explicit
            pool_wrap |= outer_pool
            can_wrap &= outer_can_wrap
            outer = outer._session
        with self._lock:
            if hard_stop or child_key in self._wrapped:
                return "stop"
            if explicit_wrap or (pool_wrap and not pool_over) or (pool_over and request_index > 0 and can_wrap):
                self._wrapped.add(child_key)
                return "wrap_up"
            return "stop" if pool_over else "allow"

    def format_budget_status(
        self,
        *,
        stopped: bool = False,
        scope_key: str | None = None,
    ) -> dict[str, float | bool | str]:
        """Return JSON-ready spend diagnostics with child headroom for the caller's scope."""
        with self._lock:
            run, children = self._totals()
            remaining, child_remaining = self._scoped_remaining(run, children, scope_key)
            unknown = self._unknown
        if self._session is not None:
            remaining = min(remaining, self._session.remaining_run_usd)
            child_remaining = min(child_remaining, self._session.remaining_for_child(scope_key))
        status: dict[str, float | bool | str] = {
            "child_spend_usd": children,
            "run_spend_usd": run,
            "run_remaining_usd": remaining,
            "child_remaining_usd": child_remaining,
            "cost_unknown": unknown,
        }
        if stopped:
            status["guidance"] = _SYNTHESIZE
        return status

    def child_refusal(self) -> str:
        """Return the structured refusal for a caller trying to start more child work."""
        return json.dumps({"budget_stopped": self.format_budget_status(stopped=True)})


def _finite_number(value: float) -> bool:
    return (
        not isinstance(value, bool) and isinstance(value, (int, float)) and -float_info.max <= value <= float_info.max
    )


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
    report: set[str] | None
    parent_child_id: str | None = None
    scope_key: str | None = None
    has_outer_cap: bool = True


_CURRENT: ContextVar[RunCostBudget | None] = ContextVar("run_cost_budget", default=None)
_REPORT: ContextVar[set[str] | None] = ContextVar("workflow_budget_report", default=None)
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
    entry = _WorkflowBudgetRegistration(budget, _REPORT.get(), parent_child_id, scope_key, has_outer_cap)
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
    token = _REPORT.set(set())
    try:
        yield
    finally:
        _REPORT.reset(token)


def mark_workflow_budget_stopped(run_id: str) -> None:
    """Report a stopped node to the awaiting workflow invocation, including across loopback RPCs."""
    with _WORKFLOW_LOCK:
        entry = _WORKFLOWS.get(run_id)
        if (report := _REPORT.get() if entry is None else entry.report) is not None:
            report.add(run_id)


def workflow_budget_stopped(run_id: str) -> bool:
    """Return whether this invocation of the workflow stopped for cost."""
    with _WORKFLOW_LOCK:
        report = _REPORT.get()
        return report is not None and run_id in report
