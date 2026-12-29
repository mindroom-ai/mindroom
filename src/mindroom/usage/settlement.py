"""Settle live attempts once, or revalue retained pieces at the supplied rates."""

from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal
from math import isfinite
from typing import TYPE_CHECKING

from mindroom.budgets.pricing import aggregate_cost_usd, cache_savings_usd, cost_usd, model_prices
from mindroom.usage.evidence import attempt_evidence, billable_components, live_evidence, usage_model_key

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from datetime import date

    from mindroom.budgets.pricing import PricedModel
    from mindroom.config.main import Config
    from mindroom.llm.usage import ProviderCall, RequestUsage, RunMetrics
    from mindroom.usage.evidence import AttemptEvidence, BillableEvidence, BillablePiece, ModelKey

__all__ = [
    "BudgetQuote",
    "budget_evidence_quote",
    "price_provider_calls",
    "price_run_usage",
    "revalue_piece",
]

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
    reprice_settled: bool = False,
) -> tuple[tuple[ProviderCall, ...], bool]:
    calls = []
    for attempt in attempts:
        call = attempt.call
        amount = call.cost_usd
        key = usage_model_key(call.provider, call.model_id)
        unknown = call.cost_unknown or attempt.partial
        if amount is not None and (
            reprice_settled or (settled_prices is not None and settled_prices.get(key) != prices.get(key))
        ):
            # A different or unverified tariff invalidates settled USD, not missing usage or incomplete dispatches.
            if call.tokens is None or unknown:
                calls.append(replace(call, cost_usd=None, cost_unknown=True))
                continue
            amount = None
        if unpriced_as_zero and amount is None and _unpriced_model(key, prices):
            # Only a completed call's missing counters are immaterial at a known zero tariff.
            unknown &= not (call.outcome == "completed" and call.tokens is None)
            calls.append(replace(call, cost_usd=None, cost_unknown=unknown))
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
    reprice_settled: bool = False,
) -> tuple[float | None, bool, tuple[ProviderCall, ...]]:
    priced, unknown = _settle_attempts(
        evidence.attempts,
        prices,
        unpriced_as_zero=unpriced_as_zero,
        settled_prices=settled_prices,
        reprice_settled=reprice_settled,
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
    usage_month: date | None = None

    def __call__(self, config: Config) -> float | None:
        """Quote complete own-turn usage at the live rates."""
        amount, unknown, _ = _price_evidence(
            self.evidence,
            model_prices(config),
            unpriced_as_zero=self.completed,
            settled_prices=self.old_prices,
            # Dated ledger settlements cannot attribute each stored quote to an original tariff.
            reprice_settled=self.usage_month is not None,
        )
        return None if unknown else (0.0 if amount is None and self.completed else amount)


def budget_evidence_quote(
    evidence: BillableEvidence,
    generation: Config,
    *,
    completed: bool,
    session_id: str | None,
    run_ids: frozenset[str],
    usage_month: date | None = None,
) -> BudgetQuote:
    """Keep only interpreted usage and the old tariffs of attempts that already have a quote."""
    settled = {
        usage_model_key(call.provider, call.model_id)
        for attempt in evidence.attempts
        if (call := attempt.call).cost_usd is not None
    }
    prices = model_prices(generation) if settled and usage_month is None else {}
    old_prices = {key: prices[key] for key in settled if key in prices}
    return BudgetQuote(evidence, old_prices, completed, session_id, run_ids, usage_month)
