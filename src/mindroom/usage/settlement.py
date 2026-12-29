"""Settle live attempts once, or revalue retained pieces at the supplied rates."""

from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal
from itertools import chain
from math import isfinite
from typing import TYPE_CHECKING

from mindroom.budgets.pricing import aggregate_cost_usd, cache_savings_usd, cost_usd, model_prices
from mindroom.usage.evidence import attempt_evidence, billable_components, live_evidence, model_totals, usage_model_key

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from mindroom.budgets.pricing import PricedModel
    from mindroom.config.main import Config
    from mindroom.llm.usage import ProviderCall, RequestUsage, RunMetrics
    from mindroom.usage.evidence import AttemptEvidence, BillableEvidence, BillablePiece, ModelKey

__all__ = [
    "BudgetQuote",
    "CountedUsage",
    "budget_evidence_quote",
    "price_provider_calls",
    "price_run_usage",
    "revalue_piece",
]

# (session ID, root run ID, provider attempt ID); None denotes a run's residual counters.
type CountedUsage = Mapping[tuple[str, str, str | None], tuple[BillablePiece, ...]]


type _Prices = Mapping[ModelKey, PricedModel]


def revalue_piece(piece: BillablePiece, prices: _Prices) -> tuple[float | None, float | None, bool]:
    """Value counters only, never a previously settled USD amount."""
    tokens = piece.tokens
    if not any(billable_components(tokens)):
        return None, None, True
    if (priced := prices.get(piece.model)) is None:
        return None, None, False
    exact_request = piece.boundary == "request"
    amount, exact = (cost_usd(tokens, priced), True) if exact_request else aggregate_cost_usd(tokens, priced)
    if not isfinite(amount):
        return None, None, False
    savings = cache_savings_usd(tokens, priced, per_request=exact_request)
    return amount, savings if savings is not None and isfinite(savings) else None, exact


def _unpriced_model(model: ModelKey, prices: _Prices) -> bool:
    return model not in prices and "unknown" not in model


def _quote(
    pieces: Iterable[BillablePiece],
    prices: _Prices,
    *,
    unpriced_as_zero: bool,
) -> tuple[list[Decimal], bool]:
    values = [
        revalue_piece(piece, prices)
        for piece in pieces
        if not unpriced_as_zero or not _unpriced_model(piece.model, prices)
    ]
    return [Decimal(str(amount)) for amount, _, _ in values if amount is not None], any(
        not exact for _, _, exact in values
    )


def _settle_attempts(
    attempts: Iterable[AttemptEvidence],
    prices: _Prices,
    *,
    unpriced_as_zero: bool = False,
    settled_prices: _Prices | None = None,
) -> tuple[tuple[ProviderCall, ...], bool]:
    calls = []
    for attempt in attempts:
        call = attempt.call
        amount = call.cost_usd
        key = usage_model_key(call.provider, call.model_id)
        unknown = call.cost_unknown or attempt.partial
        if amount is not None and settled_prices is not None and settled_prices.get(key) != prices.get(key):
            # A changed tariff invalidates settled USD, not missing usage or an incomplete dispatch.
            if call.tokens is None or unknown:
                calls.append(replace(call, cost_usd=None, cost_unknown=True))
                continue
            amount = None
        if unpriced_as_zero and amount is None and _unpriced_model(key, prices):
            calls.append(replace(call, cost_usd=None, cost_unknown=False))
            continue
        if amount is None:
            values, partial = _quote(attempt.pieces, prices, unpriced_as_zero=unpriced_as_zero)
            amount = float(sum(values, Decimal(0))) if values else None
            unknown |= partial
        if amount is not None and not isfinite(amount):
            amount, unknown = None, True
        calls.append(replace(call, cost_usd=amount, cost_unknown=unknown))
    return tuple(calls), any(call.cost_unknown for call in calls)


def price_provider_calls(calls: Iterable[ProviderCall], prices: _Prices) -> tuple[tuple[ProviderCall, ...], bool]:
    """Honor settled USD and fill absent attempt prices; flag incomplete spend."""
    return _settle_attempts(attempt_evidence(calls), prices)


def price_run_usage(
    metrics: RunMetrics | None,
    calls: Iterable[ProviderCall],
    *,
    model_provider: str | None,
    model_id: str | None,
    prices: _Prices,
    requests: Sequence[RequestUsage] = (),
    attempts_complete: bool = True,
    unpriced_as_zero: bool = False,
) -> tuple[float | None, bool, tuple[ProviderCall, ...]]:
    """Honor settled attempt USD, pricing the run's uncovered counters at current rates.

    With ``unpriced_as_zero``, a missing tariff for an identified model does not make the budget quote incomplete.
    """
    evidence = live_evidence(
        metrics,
        calls,
        model_provider=model_provider,
        model_id=model_id,
        requests=requests,
        attempts_complete=attempts_complete,
    )
    return _price_evidence(evidence, prices, unpriced_as_zero=unpriced_as_zero)


def _price_evidence(
    evidence: BillableEvidence,
    prices: _Prices,
    *,
    unpriced_as_zero: bool,
    settled_prices: _Prices | None = None,
) -> tuple[float | None, bool, tuple[ProviderCall, ...]]:
    priced, unknown = _settle_attempts(
        evidence.attempts,
        prices,
        unpriced_as_zero=unpriced_as_zero,
        settled_prices=settled_prices,
    )
    amounts, partial = _quote(evidence.residual, prices, unpriced_as_zero=unpriced_as_zero)
    amounts.extend(Decimal(str(call.cost_usd)) for call in priced if call.cost_usd is not None)
    unknown |= partial or evidence.counters_incomplete or not evidence.attempts_complete
    if not amounts:
        return None, unknown, priced
    total = float(sum(amounts, Decimal(0)))
    return (total, unknown, priced) if isfinite(total) else (None, True, priced)


@dataclass(frozen=True, slots=True)
class BudgetQuote:
    """Detached live evidence, with only the old tariffs of attempts that have settled USD."""

    evidence: BillableEvidence
    old_prices: _Prices
    completed: bool
    session_id: str | None
    run_ids: frozenset[str]

    def __call__(self, config: Config, counted: CountedUsage | None = None) -> float | None:
        """Quote at current rates, excluding evidence already counted by the latest published scan."""
        prices = model_prices(config)
        amount, unknown, priced = _price_evidence(
            self.evidence,
            prices,
            unpriced_as_zero=self.completed,
            settled_prices=self.old_prices,
        )
        if unknown or amount is None:
            return 0.0 if self.completed and not unknown else None
        if not counted or self.session_id is None:
            return amount

        counted_spend = self._counted_attempt_spend(counted, prices, priced)
        counted_residual = self._counted_residual_spend(counted, prices)
        if counted_spend is None or counted_residual is None:
            return None
        return max(0.0, float(Decimal(str(amount)) - counted_spend - counted_residual))

    def _counted_attempt_spend(
        self,
        counted: CountedUsage,
        prices: _Prices,
        priced: tuple[ProviderCall, ...],
    ) -> Decimal | None:
        assert self.session_id is not None
        total = Decimal(0)
        for attempt, call in zip(self.evidence.attempts, priced, strict=True):
            root_id = call.parent_run_id or call.run_id
            if root_id is None or root_id not in self.run_ids or call.cost_usd is None:
                continue
            if not (pieces := counted.get((self.session_id, root_id, call.provider_attempt_id))):
                continue
            settled = Decimal(str(call.cost_usd))
            if pieces == attempt.pieces:
                total += settled
                continue
            # Same dispatch, revised counters or boundaries. Never offset the cost of another dispatch.
            values, partial = _quote(pieces, prices, unpriced_as_zero=self.completed)
            if partial or any(piece.model != usage_model_key(call.provider, call.model_id) for piece in pieces):
                return None
            total += min(settled, sum(values, Decimal(0)))
        return total

    def _counted_residual_spend(self, counted: CountedUsage, prices: _Prices) -> Decimal | None:
        assert self.session_id is not None
        # Retries carry residual logical counters by root run, and members share their root's usage.
        covered = model_totals(
            (piece.model, piece.tokens)
            for piece in chain.from_iterable(
                counted.get((self.session_id, run_id, None), ()) for run_id in self.run_ids
            )
            if piece.model in prices
        )
        total = Decimal(0)
        for piece in self.evidence.residual:
            if (tokens := covered.pop(piece.model, None)) is None:
                continue
            remaining = piece.tokens - tokens
            if any(n < 0 for n in billable_components(remaining)):
                return None
            full, _, _ = revalue_piece(piece, prices)
            uncovered, _, exact = revalue_piece(replace(piece, tokens=remaining), prices)
            if not exact:
                return None
            total += Decimal(str(full or 0.0)) - Decimal(str(uncovered or 0.0))
        # If retained residuals cannot be reconciled with live usage, recount rather than invent a partial debit.
        return None if covered else total


def budget_evidence_quote(
    evidence: BillableEvidence,
    generation: Config,
    *,
    completed: bool,
    session_id: str | None,
    run_ids: frozenset[str],
) -> BudgetQuote:
    """Keep only interpreted usage and the old tariffs of attempts that already have a quote."""
    prices = model_prices(generation)
    settled = {
        usage_model_key(call.provider, call.model_id)
        for attempt in evidence.attempts
        if (call := attempt.call).cost_usd is not None
    }
    return BudgetQuote(evidence, {key: prices[key] for key in settled if key in prices}, completed, session_id, run_ids)
