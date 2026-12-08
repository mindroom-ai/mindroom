"""Live, request-boundary spend limits for one root and its descendants."""

from __future__ import annotations

import json
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock
from typing import TYPE_CHECKING, Literal

from mindroom.workflow_runs.limits import limit_reached, validate_max_cost_usd

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = [
    "RunCostBudget",
    "current_run_cost_budget",
    "lookup_workflow_budget",
    "register_workflow_budget",
    "run_cost_budget_scope",
    "unregister_workflow_budget",
    "validate_child_budget_fraction",
]

_SYNTHESIZE = "Do not launch or continue this child work; synthesize now from available findings."


def validate_child_budget_fraction(value: float) -> None:
    """Require a positive fraction of the run's budget, at most one."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1:
        msg = "child_budget_fraction must be greater than 0 and at most 1."
        raise ValueError(msg)


class RunCostBudget:
    """Account for known own cost only, at safe boundaries rather than interrupting in-flight requests.

    A send with its own cap also charges the session's ledger. Each ledger's limits still apply independently.
    The fair-share cohort consists of currently active depth-1 branches, including their descendants' charges.
    """

    def __init__(
        self,
        max_cost_usd: float,
        child_budget_fraction: float = 0.75,
        *,
        _session: RunCostBudget | None = None,
    ) -> None:
        limit = validate_max_cost_usd(max_cost_usd)
        if limit is None:
            msg = "RunCostBudget requires max_cost_usd."
            raise ValueError(msg)
        validate_child_budget_fraction(child_budget_fraction)
        self.max_cost_usd = limit if _session is None else min(limit, _session.max_cost_usd)
        self.child_pool_usd = self.max_cost_usd * child_budget_fraction
        self._session = _session
        self._lock = Lock()
        self._spend: dict[str, float] = {}
        self._child_spend: dict[str, float] = {}
        self._branch: dict[str, str] = {}
        self._active: dict[str, float | None] = {}
        self._wrapped: set[str] = set()
        self._stopped_workflows: set[str] = set()
        self._unknown = False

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

    def register_child(self, key: str, branch: str, explicit_cap_usd: float | None) -> None:
        """Associate a child with a branch, and count only active branch roots as siblings."""
        if self._session is not None:
            self._session.register_child(key, branch, explicit_cap_usd)
        with self._lock:
            self._branch[key] = branch
            if key == branch:
                self._active[key] = explicit_cap_usd

    def unregister_child(self, key: str) -> None:
        """Release an attempt's slot while retaining charges already attributed to its branch."""
        if self._session is not None:
            self._session.unregister_child(key)
        with self._lock:
            self._active.pop(key, None)

    def _totals(self) -> tuple[float, float]:
        children = sum(self._child_spend.values(), 0.0)
        return sum(self._spend.values(), children), children

    def _remaining(self, run: float, children: float) -> tuple[float, float]:
        remaining_run = 0.0 if limit_reached(run, self.max_cost_usd) else self.max_cost_usd - run
        remaining_pool = 0.0 if limit_reached(children, self.child_pool_usd) else self.child_pool_usd - children
        return remaining_run, min(remaining_run, remaining_pool)

    @property
    def total_spend_usd(self) -> float:
        """Known spend of the root and all descendants."""
        with self._lock:
            return self._totals()[0]

    @property
    def child_spend_usd(self) -> float:
        """Known spend of all descendants, excluding the root."""
        with self._lock:
            return sum(self._child_spend.values(), 0.0)

    @property
    def remaining_run_usd(self) -> float:
        """Known headroom under both applicable run caps."""
        with self._lock:
            remaining = self._remaining(*self._totals())[0]
        return remaining if self._session is None else min(remaining, self._session.remaining_run_usd)

    @property
    def remaining_child_usd(self) -> float:
        """Known headroom for all further child work, also bounded by the run caps."""
        with self._lock:
            remaining = self._remaining(*self._totals())[1]
        return remaining if self._session is None else min(remaining, self._session.remaining_child_usd)

    @property
    def children_exhausted(self) -> bool:
        """Whether no more child work should be admitted."""
        return self.remaining_child_usd <= 0

    def _child_limits(self, key: str, explicit_cap_usd: float | None) -> tuple[bool, bool]:
        with self._lock:
            run, children = self._totals()
            wrap = run < 0.90 * self.max_cost_usd
            _, remaining = self._remaining(run, children)
            if remaining <= 0:
                return True, wrap
            branch = self._branch.get(key, key)
            active = self._active.keys()
            branch_spend, active_spend = 0.0, 0.0
            for child, spent in self._child_spend.items():
                owner = self._branch.get(child, child)
                if owner == branch:
                    branch_spend += spent
                if owner == branch or owner in active:
                    active_spend += spent
            # Add back the active branches' charges before dividing: each branch can spend its own share once.
            fair_share = (remaining + active_spend) / max(1, len(active))
            if (cap := self._active.get(branch)) is not None:
                fair_share = min(fair_share, cap)
            explicit_stop = explicit_cap_usd is not None and limit_reached(
                self._child_spend.get(key, 0.0),
                explicit_cap_usd,
            )
            return explicit_stop or limit_reached(branch_spend, fair_share), wrap

    def child_limit_decision(
        self,
        child_key: str,
        *,
        request_index: int,
        explicit_cap_usd: float | None,
    ) -> Literal["allow", "wrap_up", "stop"]:
        """Allow a request, one tool-free wrap-up if safe, or no further requests for this child."""
        over, wrap = self._child_limits(child_key, explicit_cap_usd)
        if self._session is not None:
            session_over, session_wrap = self._session._child_limits(child_key, explicit_cap_usd)
            over, wrap = over or session_over, wrap and session_wrap
        with self._lock:
            if child_key in self._wrapped:
                return "stop"
            if not over:
                return "allow"
            if request_index > 0 and wrap:
                self._wrapped.add(child_key)
                return "wrap_up"
            return "stop"

    def format_budget_status(self, *, stopped: bool = False) -> dict[str, float | bool | str]:
        """Return JSON-ready spend diagnostics and, when stopped, guidance for the caller."""
        with self._lock:
            run, children = self._totals()
            remaining, child_remaining = self._remaining(run, children)
            unknown = self._unknown
        if self._session is not None:
            remaining = min(remaining, self._session.remaining_run_usd)
            child_remaining = min(child_remaining, self._session.remaining_child_usd)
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

    def mark_workflow_stopped(self, run_id: str) -> None:
        """Remember a stopped node for its workflow's outer result, not its schema-checked answer."""
        with self._lock:
            self._stopped_workflows.add(run_id)

    def workflow_budget_stopped(self, run_id: str) -> bool:
        """Whether this budget stopped work in the named workflow."""
        with self._lock:
            return run_id in self._stopped_workflows


_CURRENT: ContextVar[RunCostBudget | None] = ContextVar("run_cost_budget", default=None)
_WORKFLOWS: dict[str, tuple[RunCostBudget, object]] = {}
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


def register_workflow_budget(run_id: str, budget: RunCostBudget) -> object:
    """Bridge a workflow RPC to its caller's budget and return this registration's cleanup token."""
    token = object()
    with _WORKFLOW_LOCK:
        _WORKFLOWS[run_id] = budget, token
    return token


def lookup_workflow_budget(run_id: str) -> RunCostBudget | None:
    """Look up the budget of a live workflow across a loopback RPC boundary."""
    with _WORKFLOW_LOCK:
        entry = _WORKFLOWS.get(run_id)
        return entry[0] if entry is not None else None


def unregister_workflow_budget(run_id: str, token: object) -> None:
    """Remove this registration without disturbing a successor's binding."""
    with _WORKFLOW_LOCK:
        if (entry := _WORKFLOWS.get(run_id)) is not None and entry[1] is token:
            del _WORKFLOWS[run_id]
