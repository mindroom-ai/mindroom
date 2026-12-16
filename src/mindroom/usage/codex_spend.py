"""Reduce owner-proven Codex attempts to private, content-free accounting rows."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal
from math import isfinite
from typing import TYPE_CHECKING

from mindroom.llm.usage import TokenCounts
from mindroom.providers.names import ROUTE_PROVIDERS
from mindroom.usage.evidence import attempt_evidence
from mindroom.usage.limit_store import format_utc_iso
from mindroom.usage.settlement import revalue_piece
from mindroom.usage.stats_storage import UsageStorageDiagnostic, iter_usage_storage_rows

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from mindroom.budgets.pricing import PricedModel
    from mindroom.llm.usage import ProviderCall
    from mindroom.usage.evidence import AttemptEvidence, ModelKey
    from mindroom.usage.stats_storage import UsageSessionRow, UsageStorageSource

__all__ = ["CodexSlotSpend", "CodexSpend", "SpendBucket", "collect_codex_spend", "group_spend"]


@dataclass(frozen=True, slots=True)
class SpendBucket:
    """Known subtotals, with explicit missing values and independent coverage."""

    label: str | None = None
    tokens: int | None = None
    api_equivalent_usd: float | None = None
    incomplete: bool = False


@dataclass(frozen=True, slots=True)
class CodexSlotSpend:
    """Independent breakdowns of the same slot's reported usage."""

    total: SpendBucket = SpendBucket()
    by_day: tuple[SpendBucket, ...] = ()
    by_model: tuple[SpendBucket, ...] = ()
    by_agent: tuple[SpendBucket, ...] = ()


@dataclass(frozen=True, slots=True)
class CodexSpend:
    """One completed scan across all requested slots; agent labels are not yet safe to disclose."""

    as_of: str
    incomplete: bool
    rows: dict[str, CodexSlotSpend]


def _sum_bucket(label: str | None, entries: Iterable[SpendBucket]) -> SpendBucket:
    tokens, usd, incomplete = None, None, False
    for entry in entries:
        if entry.tokens is not None:
            tokens = (tokens or 0) + entry.tokens
        if entry.api_equivalent_usd is not None:
            usd = (usd or Decimal(0)) + Decimal(str(entry.api_equivalent_usd))
        incomplete |= entry.incomplete
    amount = float(usd) if usd is not None else None
    if amount is not None and not isfinite(amount):
        amount, incomplete = None, True
    return SpendBucket(label, tokens, amount, incomplete)


def group_spend(entries: Iterable[SpendBucket]) -> tuple[SpendBucket, ...]:
    """Combine equivalent labels, including the single anonymous bucket."""
    groups: defaultdict[str | None, list[SpendBucket]] = defaultdict(list)
    for entry in entries:
        groups[entry.label].append(entry)
    return tuple(
        _sum_bucket(label, groups[label]) for label in sorted(groups, key=lambda key: (key is None, key or ""))
    )


def _source_entity(row: UsageSessionRow) -> str | None:
    source = row.source
    if source.scope == "team" and row.entity_kind == "team":
        return f"team:{row.entity_id}"
    if (
        row.entity_kind == "agent"
        and source.source_agent_id == row.entity_id
        and row.entity_id in source.allowed_agent_ids
    ):
        return f"agent:{row.entity_id}"
    return None


def _value_attempt(attempt: AttemptEvidence, prices: Mapping[ModelKey, PricedModel]) -> SpendBucket:
    counts = attempt.call.tokens
    component_total = counts.input_tokens + counts.output_tokens if counts is not None else None
    reported_total = counts.total_tokens if counts is not None else 0
    incomplete = attempt.partial or reported_total not in (0, component_total)
    money = [
        SpendBucket(api_equivalent_usd=amount, incomplete=not exact)
        for amount, _, exact in (revalue_piece(piece, prices) for piece in attempt.pieces)
    ]
    if counts == TokenCounts():
        money.append(SpendBucket(api_equivalent_usd=0.0))
    elif counts is not None and not any(piece.api_equivalent_usd is not None for piece in money):
        money.append(SpendBucket(incomplete=True))
    return _sum_bucket(None, [*money, SpendBucket(tokens=reported_total or component_total, incomplete=incomplete)])


def collect_codex_spend(
    sources: Iterable[UsageStorageSource | UsageStorageDiagnostic],
    prices: Mapping[ModelKey, PricedModel],
    scopes: tuple[str, ...],
    since: float,
    until: float,
    *,
    check_cancelled: Callable[[], None] = lambda: None,
) -> CodexSpend:
    """Read each admitted store once and value disjoint pieces, never recorded settlements."""
    admitted = frozenset(scopes)
    calls: list[ProviderCall] = []
    origins: defaultdict[str, set[str | None]] = defaultdict(set)
    owners: defaultdict[str, set[str]] = defaultdict(set)
    incomplete = False
    for source in sources:
        check_cancelled()
        rows = (
            (source,)
            if isinstance(source, UsageStorageDiagnostic)
            else iter_usage_storage_rows(source, since=since, check_cancelled=check_cancelled)
        )
        for row in rows:
            if isinstance(row, UsageStorageDiagnostic):
                incomplete |= row.status != "absent"
                continue
            incomplete |= not row.runs_available
            entity = _source_entity(row)
            for run in row.runs:
                check_cancelled()
                incomplete |= not run.provider_calls_complete
                for call in run.provider_calls or ():
                    scope = call.codex_usage_scope
                    if (
                        scope in admitted
                        and call.provider == ROUTE_PROVIDERS["codex"]
                        and since <= call.started_at <= until
                    ):
                        calls.append(call)
                        origins[call.provider_attempt_id].add(entity)
                        owners[call.provider_attempt_id].add(scope)

    grouped: defaultdict[str, list[tuple[SpendBucket, str, str | None, str | None]]] = defaultdict(list)
    check_cancelled()
    for attempt in attempt_evidence(calls):
        check_cancelled()
        call = attempt.call
        assert call.codex_usage_scope is not None
        if len(owners[call.provider_attempt_id]) != 1:
            incomplete = True
            continue
        day = datetime.fromtimestamp(call.started_at, UTC).date().isoformat()
        entities = origins[call.provider_attempt_id]
        entity = next(iter(entities)) if len(entities) == 1 else None
        grouped[call.codex_usage_scope].append((_value_attempt(attempt, prices), day, call.model_id or None, entity))

    rows = {}
    for scope, entries in grouped.items():
        rows[scope] = CodexSlotSpend(
            _sum_bucket(None, (entry[0] for entry in entries)),
            group_spend(replace(bucket, label=day) for bucket, day, _, _ in entries),
            group_spend(replace(bucket, label=model) for bucket, _, model, _ in entries),
            group_spend(replace(bucket, label=agent) for bucket, _, _, agent in entries),
        )
    return CodexSpend(format_utc_iso(datetime.fromtimestamp(until, UTC)), incomplete, rows)
