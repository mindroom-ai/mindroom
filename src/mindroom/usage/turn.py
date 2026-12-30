"""Compose the own usage of a run or turn, independently of descendant receipts."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import chain
from math import isfinite
from typing import TYPE_CHECKING, Any, Literal

from mindroom.budgets.pricing import model_prices
from mindroom.llm.runs import PROVIDER_CALLS_INCOMPLETE, TeamRunRecord
from mindroom.llm.usage import Decoded, RunMetrics, team_run_usage
from mindroom.providers.identity import model_identity
from mindroom.run_metadata_keys import (
    CONTINUED_RUNS_METADATA_KEY,
    LEGACY_COST_ID,
    PRIOR_USAGE_BY_RUN_METADATA_KEY,
    PRIOR_USAGE_RUN_METADATA_KEY,
)
from mindroom.usage.evidence import live_evidence, usage_model_key
from mindroom.usage.settlement import budget_evidence_quote, price_run_usage

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
    from datetime import date

    from mindroom.config.main import Config
    from mindroom.llm.runs import AnyRunRecord, ProviderCalls, RunRecord
    from mindroom.llm.usage import ProviderCall
    from mindroom.usage.evidence import BillableEvidence
    from mindroom.usage.settlement import BudgetQuote

__all__ = [
    "TurnUsage",
    "UsageScope",
    "attempt_metrics",
    "carry_provider_calls",
    "carry_usage",
    "dispatch_order",
    "merge_by_key",
    "merge_usage",
    "predecessor_run_ids",
    "prior_usage_by_run",
    "project_turn_usage",
    "retained_predecessor_calls",
    "stored_by_id",
    "turn_budget_quote",
    "turn_members",
    "turn_metrics",
    "turn_metrics_by_run",
    "with_prior_usage",
]


type UsageScope = Literal["own_run", "turn"]


@dataclass(frozen=True, slots=True)
class TurnUsage:
    """Own model usage and its quote, never including received subagent or workflow costs."""

    metrics: RunMetrics | None
    elapsed_seconds: float | None
    cost_usd: float | None
    cost_unknown: bool
    provider_calls: tuple[ProviderCall, ...]

    @property
    def ledger_cost_usd(self) -> float | None:
        """An observed, known-empty dispatch settles at zero without publishing a dollar amount."""
        if self.cost_usd is None and self.provider_calls and not self.cost_unknown:
            return 0.0
        return self.cost_usd


def turn_members(record: AnyRunRecord, live_members: Sequence[RunRecord] = ()) -> tuple[RunRecord, ...]:
    """One snapshot per member run, with live snapshots overriding ended ones until the member settles."""
    if not isinstance(record, TeamRunRecord):
        return ()
    members = {member.run_id: member for member in record.ended_member_runs}
    members.update(record.active_member_runs)
    members.update((member.run_id, member) for member in live_members)
    return tuple(members.values())


def attempt_metrics(record: AnyRunRecord, members: Sequence[RunRecord] = ()) -> RunMetrics | None:
    """One leg's usage, including a team's members but not its predecessors."""
    return team_run_usage(record.metrics, (member.metrics for member in turn_members(record, members)))


def turn_metrics_by_run(
    record: AnyRunRecord,
    *,
    member_overrides: Sequence[RunRecord] = (),
) -> dict[str, RunMetrics]:
    """Recover the turn's legs for a continuation, keyed by root run ID (not provider attempt ID)."""
    return _metrics_by_run(record, attempt_metrics(record, member_overrides))


def _metrics_by_run(record: AnyRunRecord, current: RunMetrics | None) -> dict[str, RunMetrics]:
    prior = prior_usage_by_run(record.metadata)
    prior.pop(record.run_id, None)
    if current is not None:
        prior[record.run_id] = current
    return prior


def turn_metrics(record: AnyRunRecord) -> RunMetrics | None:
    """Project logical counters without quoting spend."""
    return _sum_legs(tuple(turn_metrics_by_run(record).values()))


def carry_usage(record: AnyRunRecord) -> dict[str, RunMetrics]:
    """Retain predecessor IDs even when a dispatch never reported counters."""
    legs = turn_metrics_by_run(record)
    legs.setdefault(record.run_id, RunMetrics())
    return legs


def carry_provider_calls(record: AnyRunRecord) -> Decoded[ProviderCalls]:
    """Carry predecessor and current-leg snapshots into a replacement run, without changing their stored ownership."""
    return _turn_calls(record, (record, *turn_members(record)))


def _own_calls_complete(run: AnyRunRecord) -> bool:
    return (run.metadata or {}).get(PROVIDER_CALLS_INCOMPLETE) is not True


def _turn_calls(record: AnyRunRecord, runs: Sequence[AnyRunRecord]) -> Decoded[ProviderCalls]:
    prior = record.prior_provider_calls
    return Decoded(
        tuple(chain(prior.value, *(run.provider_calls for run in runs))),
        prior.complete and all(map(_own_calls_complete, runs)),
    )


def retained_predecessor_calls(
    records: Sequence[RunRecord],
    run_ids: Collection[str],
) -> Decoded[ProviderCalls]:
    """Recover named predecessors from exact replay evidence when the ledger cannot be read."""
    covered = {
        record.run_id: calls
        for record in records
        if record.run_id in run_ids and (calls := _covered_own_provider_calls(record))
    }
    ordered = sorted(chain.from_iterable(covered.values()), key=dispatch_order)
    return Decoded(tuple(ordered), all(run_id in covered for run_id in run_ids))


def _covered_own_provider_calls(record: RunRecord) -> ProviderCalls:
    """Use a replay row only when its own dispatch snapshots cover its recorded usage."""
    if not record.provider_calls or not carry_provider_calls(record).complete:
        return ()
    evidence = live_evidence(
        record.metrics,
        record.provider_calls,
        model_provider=record.model_provider,
        model_id=record.model,
    )
    if (
        evidence.residual
        or evidence.counters_incomplete
        or any(
            attempt.partial
            or attempt.call.cost_unknown
            or attempt.call.run_id != record.run_id
            or attempt.call.parent_run_id is not None
            or attempt.call.workflow_run_id is not None
            for attempt in evidence.attempts
        )
    ):
        return ()
    return tuple(record.provider_calls)


def project_turn_usage(
    record: AnyRunRecord,
    config: Config,
    *,
    scope: UsageScope,
    model_name: str | None = None,
    live_elapsed_seconds: float | None = None,
) -> TurnUsage:
    """Quote one run or its full turn. Live elapsed time already includes paused legs of the same run."""
    members = turn_members(record) if scope == "turn" else ()
    runs = (record, *members)
    metrics = team_run_usage(record.metrics, (member.metrics for member in members))
    if scope == "turn":
        legs = _metrics_by_run(record, metrics)
        if live_elapsed_seconds is not None:
            live_elapsed_seconds += sum(leg.duration or 0.0 for key, leg in legs.items() if key != record.run_id)
        metrics = _sum_legs(tuple(legs.values()))
    provider, model_id = _turn_model_identity(record, config, model_name)
    evidence = (
        _turn_calls(record, runs)
        if scope == "turn"
        else Decoded(tuple(record.provider_calls), _own_calls_complete(record))
    )
    cost, unknown, calls = price_run_usage(
        metrics,
        evidence.value,
        model_provider=provider,
        model_id=model_id,
        prices=model_prices(config),
        attempts_complete=evidence.complete,
    )
    elapsed = live_elapsed_seconds if live_elapsed_seconds is not None else (metrics.duration if metrics else None)
    return TurnUsage(metrics, elapsed, cost, unknown, tuple(sorted(calls, key=dispatch_order)))


def _turn_model_identity(
    record: AnyRunRecord,
    config: Config,
    model_name: str | None = None,
) -> tuple[str | None, str | None]:
    name = record.model_name or model_name
    configured = config.models.get(name) if name is not None else None
    identity = model_identity(configured) if configured is not None else None
    return record.model_provider or (identity.provider if identity else None), record.model or (
        identity.id if identity else None
    )


def turn_budget_quote(
    record: AnyRunRecord | None,
    generation: Config,
    *,
    completed: bool,
    require_dated: bool = False,
    zero_dispatch_roots: frozenset[str] = frozenset(),
) -> BudgetQuote | None:
    """Project only own usage, pinning its identity before the monitor quotes it with live rates."""
    if record is None:
        return None
    prior = prior_usage_by_run(record.metadata)
    if LEGACY_COST_ID in prior or record.parent_run_id is not None:
        # A legacy aggregate has no ledger identity, and a member alone does not own its team's spend.
        return None
    calls = carry_provider_calls(record)
    provider, model_id = _turn_model_identity(record, generation)
    evidence = live_evidence(
        turn_metrics(record),
        calls.value,
        model_provider=provider,
        model_id=model_id,
        attempts_complete=calls.complete,
    )
    # History links can name runs whose spend is not carried into this quote.
    run_ids = frozenset({record.run_id, *prior})
    month = _dated_dispatch_month(evidence, run_ids, zero_dispatch_roots) if require_dated else None
    if require_dated and month is None:
        return None
    return budget_evidence_quote(
        evidence,
        generation,
        completed=completed,
        session_id=record.session_id,
        run_ids=run_ids,
        usage_month=month,
    )


def _dated_dispatch_month(
    evidence: BillableEvidence,
    roots: frozenset[str],
    zero_dispatch_roots: frozenset[str],
) -> date | None:
    """Date every spending root, without dropping proven non-dispatch roots from replacement."""
    if not evidence.attempts_complete or evidence.counters_incomplete or evidence.residual:
        return None
    calls = tuple(item.call for item in evidence.attempts)
    covered = {call.run_id for call in calls}
    if not calls or not covered <= roots <= covered | zero_dispatch_roots:
        return None
    for call in calls:
        if (
            "unknown" in usage_model_key(call.provider, call.model_id)
            or call.parent_run_id is not None
            or call.workflow_run_id is not None
            or not (
                call.started_at > 0 and call.duration_ms >= 0 and isfinite(call.started_at + call.duration_ms / 1000)
            )
        ):
            return None
    # The scan dates dispatch usage by matching requests within the dispatch, or by its start when unmatched.
    try:
        start = datetime.fromtimestamp(min(call.started_at for call in calls), UTC).date().replace(day=1)
        end = datetime.fromtimestamp(max(call.started_at + call.duration_ms / 1000 for call in calls), UTC).date()
    except (OSError, OverflowError, ValueError):
        return None
    return start if start == end.replace(day=1) else None


def dispatch_order(call: ProviderCall) -> tuple[float, str]:
    """Order attempts by dispatch, including calls made by concurrent members."""
    return call.started_at, call.provider_attempt_id


def _sum_legs(attempts: Sequence[RunMetrics]) -> RunMetrics | None:
    """Add consecutive legs, retaining the first reported time to first token."""
    if len(attempts) < 2:
        return attempts[0] if attempts else None
    total = sum(attempts, RunMetrics())
    total.time_to_first_token = next(
        (usage.time_to_first_token for usage in attempts if usage.time_to_first_token is not None),
        None,
    )
    return total


def with_prior_usage(metadata: dict[str, Any] | None, prior_usage: Mapping[str, RunMetrics]) -> dict[str, Any] | None:
    """Return the metadata a run's record stores: ``metadata``, with ``prior_usage``, what its turn spent before it.

    The record keeps that usage summed (``_sum_legs``), so whichever resume continues the run after a pause, even
    after a restart, reports it with the run's own (``prior_usage_by_run``), and by the run id of each attempt, so a replay
    that reads several of the turn's runs counts each attempt once. A turn's first run keeps none. ``metadata`` is
    the turn's, which holds no other run's usage (``without_run_usage``).
    """
    usage = _sum_legs(tuple(prior_usage.values()))
    if usage is None:
        return metadata
    by_run = {run_id: attempt.to_dict() for run_id, attempt in prior_usage.items()}
    return {**(metadata or {}), PRIOR_USAGE_RUN_METADATA_KEY: usage.to_dict(), PRIOR_USAGE_BY_RUN_METADATA_KEY: by_run}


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


def prior_usage_by_run(metadata: Mapping[str, Any] | None) -> dict[str, RunMetrics]:
    """Return the usage the turn of a run with ``metadata`` spent before it, by the run id of each attempt, in order."""
    # LEGACY_COMPAT: a run stored without the usage its turn spent before it.
    # Legacy format: a run record whose metadata has no ``mindroom_prior_usage`` key though its turn spent attempts
    # before it, such as an empty answer the turn retried or a run a model switch continued; it matters for a run that
    # is still paused.
    # Last legacy release: v2026.10.733 stored every run without the key; the next release stores it on each run whose
    # turn spent earlier attempts.
    # Handling: such a run reads as its turn's first, so its resume reports the paused run and what follows, as those
    # releases did; the usage ledger counts the earlier attempts either way.
    # Coverage: tests/test_approval_turn_continuation.py::test_a_pause_stored_without_its_turn_s_earlier_usage_resumes_publishing_the_paused_run_s.
    stored = stored_by_id(metadata, PRIOR_USAGE_BY_RUN_METADATA_KEY, PRIOR_USAGE_RUN_METADATA_KEY)
    return {run_id: RunMetrics.from_dict(usage) for run_id, usage in stored.items() if isinstance(usage, dict)}


def predecessor_run_ids(metadata: Mapping[str, Any] | None) -> set[str]:
    """Identify spent attempts by id, including billed legs that returned no token metrics."""
    prior = prior_usage_by_run(metadata).keys() - {LEGACY_COST_ID}
    continued = (metadata or {}).get(CONTINUED_RUNS_METADATA_KEY)
    if isinstance(continued, list):
        prior.update(key for key in continued if isinstance(key, str) and key != LEGACY_COST_ID)
    return prior


def merge_by_key[T](views: Iterable[Mapping[str, T]], size: Callable[[T], float]) -> dict[str, T]:
    """Return every key of ``views`` with its largest value by ``size``: an older view of a turn holds less, never more."""
    merged: dict[str, T] = {}
    for view in views:
        for key, value in view.items():
            if key not in merged or size(value) > size(merged[key]):
                merged[key] = value
    return merged


def merge_usage(*views: Mapping[str, RunMetrics]) -> dict[str, RunMetrics]:
    """Merge views of one turn's attempts by run id, keeping the record of an attempt that counted more tokens."""
    return merge_by_key(views, lambda usage: sum(usage.tokens.to_dict().values()))
