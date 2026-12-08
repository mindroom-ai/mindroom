"""What the subagents and workflows whose results one agent turn received cost.

A reply publishes it beside its own cost, and a child's settlement adds it to the child's own, so nested children
roll up into the reply that received the outermost one.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypedDict

from mindroom.constants import (
    DIRECT_CHILD_RUNS_KEY,
    LEGACY_COST_ID,
    RECEIVED_DELEGATIONS_KEY,
    SUBAGENT_COST_RUN_METADATA_KEY,
    SUBAGENT_RECEIPTS_RUN_METADATA_KEY,
    WORKFLOW_RECEIPT_PREFIX,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Iterator, Mapping

    from mindroom.delegation.state import DelegationChild

__all__ = [
    "DirectChildRun",
    "SubagentCost",
    "carried_subagent_cost",
    "merge_by_key",
    "receipts_metadata",
    "receive_subagent_cost",
    "received_cost_breakdown",
    "received_delegation_ids",
    "received_reply_cost_unknown",
    "received_subagent_cost_unknown",
    "received_subagent_cost_usd",
    "receiving_subagent_cost",
    "stored_by_id",
    "stored_direct_runs",
    "stored_receipts",
    "subagent_cost_metadata",
]


def merge_by_key[T](views: Iterable[Mapping[str, T]], size: Callable[[T], float]) -> dict[str, T]:
    """Return every key of ``views`` with its largest value by ``size``: an older view of a turn holds less, never more."""
    merged: dict[str, T] = {}
    for view in views:
        for key, value in view.items():
            if key not in merged or size(value) > size(merged[key]):
                merged[key] = value
    return merged


def stored_by_id(metadata: Mapping[str, Any] | None, key: str, sum_key: str) -> dict[str, Any]:
    """Return what a run's ``metadata`` stores under ``key`` by id; a run that stored only its sum holds one entry."""
    # LEGACY_COMPAT: Run metadata stored with what its turn spent or received before it only as a sum.
    # Legacy format: a run's metadata holds ``mindroom_subagent_cost_usd`` or ``mindroom_prior_usage`` without the map
    # by id beside it (``mindroom_subagent_receipts``, ``mindroom_prior_usage_by_run``), or, once such a release
    # resumed the run after a rollback, a ``mindroom_subagent_cost_usd`` larger than its map's total.
    # Last legacy release: v2026.11.512; the next, still unreleased, release writes each map beside its sum.
    # Handling: the sum, or what it exceeds its map by (``stored_receipts``), reads as one entry under
    # ``LEGACY_COST_ID``, so a resume of that run reports it as those releases did; restart recovery and a job's
    # continuation drop that entry, which may cover what they read by id.
    # Coverage: tests/test_restart_turn_cost.py::test_values_stored_as_sums_resume_as_one_entry_that_restart_recovery_drops,
    # tests/test_restart_turn_cost.py::test_a_continuation_leaves_out_what_its_cut_short_turn_stored_as_a_sum,
    # tests/test_restart_turn_cost.py::test_a_sum_an_earlier_release_advanced_past_its_map_resumes_with_the_difference.
    metadata = metadata or {}
    if isinstance(stored := metadata.get(key), dict):
        return dict(stored)
    return {} if metadata.get(sum_key) is None else {LEGACY_COST_ID: metadata[sum_key]}


class DirectChildRun(TypedDict):
    """A retained direct child's read-only storage address, not a delegation grant."""

    run_id: str
    execution_identity: dict[str, object]
    storage_bindings: dict[str, dict[str, object]]


@dataclass
class SubagentCost:
    """Cost one turn received, keyed by receipt ID so a repeated receipt counts once.

    `unknown` says that it received a turn whose cost nobody knows, so `usd` is a lower bound.
    """

    receipts: dict[str, float] = field(default_factory=dict)
    unknown: bool = False
    received: set[str] = field(default_factory=set)
    direct: dict[str, DirectChildRun] = field(default_factory=dict)
    # A wholly unpriced child can carry unknown spend beyond its own provider calls.
    nested_unknown: bool = False

    @property
    def usd(self) -> float | None:
        """Return what they cost together, None while the turn received none of known cost."""
        return sum(self.receipts.values()) if self.receipts else None

    @property
    def subagents_usd(self) -> float | None:
        """Return the priced receipts from subagents, if any."""
        costs = [usd for key, usd in self.receipts.items() if not key.startswith(WORKFLOW_RECEIPT_PREFIX)]
        return sum(costs) if costs else None

    @property
    def workflows_usd(self) -> float | None:
        """Return the priced receipts from workflows, if any."""
        costs = [usd for key, usd in self.receipts.items() if key.startswith(WORKFLOW_RECEIPT_PREFIX)]
        return sum(costs) if costs else None

    def reply_cost_unknown(self, *, has_cost: bool) -> bool:
        """Flag an incomplete subtotal or workflow, but not a bare unpriced model on its own."""
        return (
            (self.unknown and (has_cost or bool(self.receipts)))
            or self.nested_unknown
            or any(key.startswith(WORKFLOW_RECEIPT_PREFIX) for key in self.received)
        )

    @classmethod
    def from_metadata(cls, *stored: Mapping[str, Any] | None) -> SubagentCost:
        """Collect the cost and incomplete receipts already retained by this turn."""
        cost = cls()
        for metadata in stored:
            cost.add_stored(metadata)
        return cost

    def add_stored(self, metadata: Mapping[str, Any] | None) -> None:
        """Merge known amounts and incomplete receipt IDs from a saved turn."""
        self.add(stored_receipts(metadata))
        self.received.update(received_delegation_ids(metadata))
        self.unknown |= bool(self.received)

    def to_metadata(self) -> dict[str, Any]:
        """Store known amounts and incomplete receipt IDs in the run's metadata shape."""
        return receipts_metadata(self.receipts) | _received_metadata(self.received)

    def add(self, receipts: Mapping[str, float]) -> None:
        """Merge another view of what the turn received into this one."""
        self.receipts.update({key: max(usd, self.receipts.get(key, usd)) for key, usd in receipts.items()})

    def record_receipt(self, receipt_id: str, usd: float | None, *, unknown: bool = False) -> None:
        """Keep the largest known amount for this receipt and remember if it is incomplete."""
        if usd is not None:
            self.add({receipt_id: usd})
        if usd is None or unknown:
            self.unknown = True
            self.received.add(receipt_id)


_RECEIVING: ContextVar[SubagentCost | None] = ContextVar("received_subagent_cost", default=None)


@contextmanager
def receiving_subagent_cost(cost: SubagentCost) -> Iterator[None]:
    """Collect into ``cost`` what the subagent turns handed to the turn running in this context cost."""
    token = _RECEIVING.set(cost)
    try:
        yield
    finally:
        _RECEIVING.reset(token)


def receive_subagent_cost(
    delegation_id: str,
    usd: float | None,
    unknown: bool = False,
    nested_unknown: bool = False,
    *,
    direct: DelegationChild | None = None,
) -> None:
    """Record a received child's known cost and, for a direct child, where to read its evidence."""
    cost = _RECEIVING.get()
    if cost is not None:
        if direct is not None:
            cost.direct[direct.run_id] = DirectChildRun(
                run_id=direct.run_id,
                execution_identity=direct.execution_identity,
                storage_bindings=direct.storage_bindings,
            )
        cost.record_receipt(delegation_id, usd, unknown=unknown)
        cost.nested_unknown |= nested_unknown


def received_subagent_cost_usd() -> float | None:
    """Return what the subagent turns the turn running in this context received cost, None for none of known cost."""
    cost = _RECEIVING.get()
    return None if cost is None else cost.usd


def received_cost_breakdown() -> tuple[float | None, float | None]:
    """Return the active turn's receipt costs for final reply metadata."""
    cost = _RECEIVING.get()
    return (None, None) if cost is None else (cost.subagents_usd, cost.workflows_usd)


def received_reply_cost_unknown(*, has_cost: bool) -> bool:
    """Return whether final reply metadata should flag omitted spend."""
    cost = _RECEIVING.get()
    return cost is not None and cost.reply_cost_unknown(has_cost=has_cost)


def received_subagent_cost_unknown() -> bool:
    """Return whether a subagent turn received in this context lacks a price."""
    cost = _RECEIVING.get()
    return cost is not None and cost.unknown


def stored_receipts(metadata: Mapping[str, Any] | None) -> dict[str, float]:
    """Return the receipts a run's ``metadata`` stores, as ``receipts_metadata`` wrote them; only a number is a cost."""
    stored = stored_by_id(metadata, SUBAGENT_RECEIPTS_RUN_METADATA_KEY, SUBAGENT_COST_RUN_METADATA_KEY)
    # A bool is no cost, though it is an int.
    receipts = {key: float(usd) for key, usd in stored.items() if type(usd) in (int, float)}
    total = (metadata or {}).get(SUBAGENT_COST_RUN_METADATA_KEY)
    if (
        isinstance(total, int | float)
        and not isinstance(total, bool)
        and (unkeyed := total - sum(receipts.values())) > 1e-9
    ):
        receipts[LEGACY_COST_ID] = receipts.get(LEGACY_COST_ID, 0.0) + unkeyed
    return receipts


def received_delegation_ids(metadata: Mapping[str, Any] | None) -> set[str]:
    """Return the IDs recorded for received subagents with incomplete costs."""
    return set((metadata or {}).get(RECEIVED_DELEGATIONS_KEY, ()))


def stored_direct_runs(metadata: Mapping[str, Any] | None) -> dict[str, DirectChildRun]:
    """Return the storage references of direct child runs."""
    return (metadata or {}).get(DIRECT_CHILD_RUNS_KEY, {})


def carried_subagent_cost(
    ran: Mapping[str, Mapping[str, Any] | None],
    jobs: Mapping[str, str | None],
    received: SubagentCost,
) -> SubagentCost:
    """Keep the priced amounts and incomplete receipts that belong to the recovered runs."""
    # An unkeyed legacy sum may cover other runs. A job belongs to the run that acknowledged it.
    excluded = {LEGACY_COST_ID} | {key for key, owner in jobs.items() if owner not in ran}
    unknown = received.received - excluded
    return SubagentCost(
        {key: usd for key, usd in received.receipts.items() if key not in excluded},
        unknown=bool(unknown),
        received=unknown,
    )


def _received_metadata(ids: Collection[str]) -> dict[str, list[str]]:
    return {RECEIVED_DELEGATIONS_KEY: sorted(ids)} if ids else {}


def receipts_metadata(*views: Mapping[str, float]) -> dict[str, Any]:
    """Return the entries that store ``views`` of a turn's receipts merged, with the sum earlier releases read."""
    if not (receipts := merge_by_key(views, float)):
        return {}
    return {SUBAGENT_RECEIPTS_RUN_METADATA_KEY: receipts, SUBAGENT_COST_RUN_METADATA_KEY: sum(receipts.values())}


def subagent_cost_metadata(*stored: Mapping[str, Any] | None) -> dict[str, Any]:
    """Merge retained and newly received cost and evidence into the run's stored metadata."""
    cost = _RECEIVING.get() or SubagentCost()
    metadata = receipts_metadata(*map(stored_receipts, stored), cost.receipts)
    direct = {key: ref for record in stored for key, ref in stored_direct_runs(record).items()}
    if direct := direct | cost.direct:
        metadata[DIRECT_CHILD_RUNS_KEY] = direct
    return metadata | _received_metadata(cost.received.union(*map(received_delegation_ids, stored)))
