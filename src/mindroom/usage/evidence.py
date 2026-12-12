"""Interpret content-free usage before applying prices or grouping it into reports."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from itertools import chain
from typing import TYPE_CHECKING, Literal

from mindroom.llm.usage import TOKEN_FIELDS, TokenCounts
from mindroom.providers.names import ROUTE_PROVIDERS
from mindroom.usage.legacy_usage_storage import current_provider_name, legacy_request_model

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from mindroom.llm.usage import ProviderCall, RequestUsage, RunMetrics

__all__ = [
    "UNKNOWN_MODEL",
    "AttemptEvidence",
    "BillableEvidence",
    "BillablePiece",
    "ModelKey",
    "Timestamp",
    "attempt_evidence",
    "billable_components",
    "interpret_evidence",
    "live_evidence",
    "model_totals",
    "retained_requests",
    "stored_token_counts",
    "unsplit_boundary",
    "usage_model_key",
]

type ModelKey = tuple[str, str]
type Timestamp = int | float
type _Boundary = Literal["request", "aggregate"]
type _RequestCounters = tuple[str | None, str | None, TokenCounts | None, Timestamp]

UNKNOWN_MODEL = ("unknown", "unknown")
_ZERO = TokenCounts()

# LEGACY_COMPAT: Unsplit SDK and Messages dispatches do not prove request boundaries.
# Legacy format: Claude Code, Copilot and Claude Messages (including Vertex and Bedrock) stored dispatch totals
# without a split. One native compaction response can bill several iterations.
# Last legacy release: v2026.12.375 for SDK splits, v2026.12.384 for Messages singleton proof.
# Handling: Use aggregate bounds without explicit splits, except independently captured requests such as Mem0's.
# Coverage: tests/test_budget_spend.py::test_retained_dispatch_keeps_billable_request_boundaries.
_UNPROVEN_BOUNDARIES = frozenset(
    ROUTE_PROVIDERS[route]
    for route in ("claude_code", "github_copilot", "anthropic", "vertexai_claude", "bedrock_claude")
)


@dataclass(frozen=True, slots=True)
class BillablePiece:
    """Disjoint counters for one proven request or an aggregate of unknown boundaries."""

    model: ModelKey
    tokens: TokenCounts
    boundary: _Boundary
    created_at: Timestamp | None = None


@dataclass(frozen=True, slots=True)
class AttemptEvidence:
    """A deduplicated snapshot; tokens=None differs from a report of all zero counters."""

    call: ProviderCall
    pieces: tuple[BillablePiece, ...]

    @property
    def partial(self) -> bool:
        """Whether the dispatch may have incurred additional unreported spend."""
        call = self.call
        return call.outcome == "interrupted" or (
            call.tokens is None
            and (call.outcome == "completed" or call.time_to_first_token_ms is not None or call.cost_unknown)
        )


@dataclass(frozen=True, slots=True)
class BillableEvidence:
    """Logical usage and disjoint billing evidence; only dated reads resolve dates."""

    totals: TokenCounts | None
    models: tuple[tuple[ModelKey, TokenCounts], ...]
    owner_id: str | None = None
    run_id: str | None = None
    run_created_at: Timestamp | None = None
    attempts_complete: bool = True
    attempts: tuple[AttemptEvidence, ...] = ()
    residual: tuple[BillablePiece, ...] = ()
    counters_incomplete: bool = False
    dated_totals: tuple[BillablePiece, ...] = ()

    def pieces(self) -> Iterable[BillablePiece]:
        """Iterate known attempts and the logical counters they didn't already cover."""
        return chain(chain.from_iterable(a.pieces for a in self.attempts), self.residual)

    def exportable_requests(self) -> tuple[tuple[BillablePiece, ...], bool]:
        """Return proven, dated requests from a reconciled run and whether they cover all its usage."""
        if not self.attempts_complete:
            return (), False
        pieces = tuple(self.pieces())
        if not self._reconciles(pieces):
            # The dated view can still reconcile independently using the retained request snapshots.
            if self._reconciles(self.dated_totals):
                return tuple(filter(_exportable_request, self.dated_totals)), False
            return (), False
        requests = tuple(filter(_exportable_request, pieces))
        return requests, len(requests) == len(pieces) and all(not attempt.partial for attempt in self.attempts)

    def _reconciles(self, pieces: Sequence[BillablePiece]) -> bool:
        by_model = _totals_by_model(pieces)
        return bool(pieces) and by_model == dict(self.models) and sum(by_model.values(), _ZERO) == self.totals


def _exportable_request(piece: BillablePiece) -> bool:
    return piece.boundary == "request" and piece.created_at is not None and "unknown" not in piece.model


def usage_model_key(provider: str | None, model: str | None) -> ModelKey:
    """Normalize a recorded usage identity without rewriting its source."""
    return current_provider_name(provider or "unknown"), model or "unknown"


def unsplit_boundary(provider: str) -> _Boundary:
    """Classify an unsplit dispatch by whether it proves a single billable request."""
    return "aggregate" if current_provider_name(provider) in _UNPROVEN_BOUNDARIES else "request"


def billable_components(tokens: TokenCounts) -> tuple[int, int, int, int]:
    """Total, reasoning, and audio counters are not independently billed."""
    return tokens.input_tokens, tokens.output_tokens, tokens.cache_read_tokens, tokens.cache_write_tokens


def stored_token_counts(values: Mapping[str, object]) -> TokenCounts | None:
    """Read legacy whole floats/digit strings too; never count only part of a damaged dict."""
    if all(values.get(name) is None for name in TOKEN_FIELDS):
        return None
    return TokenCounts(**{name: _stored_count(values.get(name)) for name in TOKEN_FIELDS})


def _stored_count(value: object) -> int:
    if value is None:
        return 0
    if isinstance(value, int) and not isinstance(value, bool):
        count = value
    elif (isinstance(value, float) and value.is_integer()) or (isinstance(value, str) and len(value) <= 32):
        count = int(value)
    else:
        raise ValueError
    if count < 0:
        raise ValueError
    return count


def retained_requests(
    rows: Iterable[_RequestCounters],
    models: Mapping[ModelKey, TokenCounts],
    *,
    independent: bool = False,
) -> tuple[BillablePiece, ...]:
    """Read dated snapshots, which may be unsplit dispatches in older ledgers."""
    requests = []
    for provider, model, tokens, created_at in rows:
        key = legacy_request_model(models) if provider is model is None else usage_model_key(provider, model)
        if key is None or "unknown" in key or tokens is None or _valid_time(created_at) is None:
            return ()
        boundary = "request" if independent else unsplit_boundary(key[0])
        requests.append(BillablePiece(key, tokens, boundary, created_at))
    return tuple(requests)


def _valid_time(timestamp: Timestamp | None) -> Timestamp | None:
    if timestamp is not None:
        try:
            datetime.fromtimestamp(timestamp, tz=UTC)
        except (OverflowError, OSError, ValueError):
            return None
    return timestamp


def model_totals(entries: Iterable[tuple[ModelKey, TokenCounts | None]]) -> dict[ModelKey, TokenCounts]:
    """Sum attributed counters, ignoring models without usage reports."""
    totals: dict[ModelKey, TokenCounts] = {}
    for key, tokens in entries:
        if tokens is not None:
            totals[key] = totals.get(key, _ZERO) + tokens
    return totals


def _totals_by_model(pieces: Iterable[BillablePiece]) -> dict[ModelKey, TokenCounts]:
    return model_totals((piece.model, piece.tokens) for piece in pieces)


def _merge_attempts(calls: Iterable[ProviderCall]) -> Iterable[ProviderCall]:
    unique: dict[str, ProviderCall] = {}
    for snapshot in calls:
        call = snapshot
        previous = unique.get(call.provider_attempt_id)
        if previous is not None:
            tokens = previous.tokens if call.tokens is None else call.tokens
            requests = call.request_tokens
            if call.tokens is None or (tokens == previous.tokens and requests is None):
                requests = previous.request_tokens
            # A quote for different counters or boundaries no longer settles this attempt.
            key = usage_model_key(call.provider, call.model_id)
            same_model = key == usage_model_key(previous.provider, previous.model_id)
            reuse = (
                call.cost_usd is None
                and previous.cost_usd is not None
                and same_model
                and (
                    tokens,
                    requests,
                )
                == (previous.tokens, previous.request_tokens)
            )
            call = replace(
                call,
                tokens=tokens,
                request_tokens=requests,
                cost_usd=previous.cost_usd if reuse else call.cost_usd,
                cost_unknown=call.cost_unknown or (reuse and previous.cost_unknown),
            )
        unique[call.provider_attempt_id] = call
    return unique.values()


def _attempt(call: ProviderCall, timestamp: Timestamp | None = None) -> AttemptEvidence:
    tokens, requests = call.tokens, call.request_tokens
    if tokens is None or tokens == _ZERO:
        return AttemptEvidence(call, ())
    key = usage_model_key(call.provider, call.model_id)
    summary = BillablePiece(key, tokens, "aggregate", timestamp)
    if requests is None:
        return AttemptEvidence(call, (replace(summary, boundary=unsplit_boundary(key[0])),))
    remainder = tokens - sum(requests, _ZERO)
    if any(count < 0 for count in remainder.to_dict().values()):
        return AttemptEvidence(call, (summary,))
    known = tuple(BillablePiece(key, counts, "request", timestamp) for counts in requests if counts != _ZERO)
    return AttemptEvidence(call, known if remainder == _ZERO else (*known, replace(summary, tokens=remainder)))


def attempt_evidence(calls: Iterable[ProviderCall]) -> tuple[AttemptEvidence, ...]:
    """Keep known billable requests and any aggregate dispatch residual, once per attempt."""
    return tuple(map(_attempt, _merge_attempts(calls)))


def _match_retained(
    attempts: Sequence[ProviderCall],
    retained: Sequence[BillablePiece],
) -> dict[str, int]:
    """Map completions to retained row indices, preferring each attempt's time span to legacy ordering."""
    rows: defaultdict[tuple[ModelKey, TokenCounts], list[tuple[Timestamp, int]]] = defaultdict(list)
    for index, piece in enumerate(retained):
        assert piece.created_at is not None
        rows[piece.model, piece.tokens].append((piece.created_at, index))
    pending: defaultdict[tuple[ModelKey, TokenCounts], list[ProviderCall]] = defaultdict(list)
    for call in attempts:
        if call.outcome == "completed" and (tokens := call.tokens) is not None and tokens != _ZERO:
            pending[usage_model_key(call.provider, call.model_id), tokens].append(call)
    same = sum(call.tokens not in (None, _ZERO) for call in attempts) == len(retained) and all(
        len(calls) == len(rows[key]) for key, calls in pending.items()
    )
    matched: dict[str, int] = {}
    for key, calls in pending.items():
        matches, unmatched = sorted(rows[key]), []
        for call in sorted(calls, key=lambda c: c.started_at + c.duration_ms / 1000):
            if _valid_time(call.started_at) is not None:
                # Message timestamps round down to whole seconds.
                i = bisect_left(matches, int(call.started_at), key=lambda row: row[0])
                if i < len(matches) and matches[i][0] <= call.started_at + call.duration_ms / 1000:
                    matched[call.provider_attempt_id] = matches.pop(i)[1]
                    continue
            unmatched.append(call)
        # Legacy carried snapshots can have matching counters but imprecise attempt timing.
        if same:
            for call, (_, index) in zip(sorted(unmatched, key=lambda c: c.started_at), matches, strict=True):
                matched[call.provider_attempt_id] = index
    return matched


def interpret_evidence(
    logical: BillableEvidence,
    calls: Iterable[ProviderCall],
    retained: Sequence[BillablePiece] | None = None,
) -> BillableEvidence:
    """Keep attempt evidence, adding only the bounded remainder of logical usage by model."""
    models = dict(logical.models)
    attempts = tuple(_merge_attempts(calls))
    matched = _match_retained(attempts, retained) if retained is not None else {}
    normalized = []
    for call in attempts:
        timestamp = None
        if retained is not None:
            index = matched.get(call.provider_attempt_id)
            timestamp = retained[index].created_at if index is not None else _valid_time(call.started_at)
        normalized.append(_attempt(call, timestamp))
    pieces = tuple(chain.from_iterable(a.pieces for a in normalized))
    observed = _totals_by_model(pieces)
    missing = {key: models.get(key, _ZERO) - observed.get(key, _ZERO) for key in models.keys() | observed.keys()}
    run_created_at = _valid_time(logical.run_created_at) if retained is not None else None
    residual = tuple(
        BillablePiece(key, remaining, "aggregate")
        for key, difference in missing.items()
        if (remaining := TokenCounts(**{name: max(0, n) for name, n in difference.to_dict().items()})) != _ZERO
    )
    unattributed = (logical.totals or _ZERO) - sum(models.values(), _ZERO)
    counters_incomplete = any(n > 0 for n in billable_components(unattributed)) or any(
        n < 0 for counts in missing.values() for n in billable_components(counts)
    )
    dated_totals: tuple[BillablePiece, ...] = ()
    if retained is not None:
        retained_reconciles = bool(retained) and _totals_by_model(retained) == models
        if retained_reconciles:
            matched_rows = set(matched.values())
            unmatched = tuple(piece for index, piece in enumerate(retained) if index not in matched_rows)
            if _totals_by_model(unmatched) == _totals_by_model(residual):
                residual = unmatched
        if observed == models and pieces and all(p.created_at is not None for p in pieces):
            dated_totals = pieces
        elif retained_reconciles:
            # Use the retained totals, but don't lose exact request boundaries proved by their matched completions.
            proven = {
                index: attempt.pieces
                for attempt in normalized
                if (index := matched.get(attempt.call.provider_attempt_id)) is not None
                and attempt.call.request_tokens is not None
                and all(piece.boundary == "request" for piece in attempt.pieces)
            }
            groups = (proven.get(index, (piece,)) for index, piece in enumerate(retained))
            dated_totals = tuple(chain.from_iterable(groups))
        else:
            dated_totals = tuple(
                BillablePiece(key, tokens, "aggregate", run_created_at) for key, tokens in models.items()
            )
        dated_totals = tuple(sorted(dated_totals, key=lambda p: p.created_at or 0))
    return replace(
        logical,
        attempts=tuple(normalized),
        residual=residual,
        run_created_at=run_created_at,
        counters_incomplete=counters_incomplete,
        dated_totals=dated_totals,
    )


def live_evidence(
    metrics: RunMetrics | None,
    calls: Iterable[ProviderCall],
    *,
    model_provider: str | None,
    model_id: str | None,
    requests: Sequence[RequestUsage] = (),
    attempts_complete: bool = True,
) -> BillableEvidence:
    """Adapt typed live counters to the same interpreter used by retained rows."""
    totals = metrics.tokens if metrics is not None else None
    models = model_totals(
        (usage_model_key(entry.provider, entry.id), entry.tokens)
        for entries in ((metrics.details or {}) if metrics else {}).values()
        for entry in entries
    )
    if not models and totals is not None:
        models[usage_model_key(model_provider, model_id)] = totals
    retained = retained_requests(
        (
            (
                model.provider if (model := request.model) else None,
                model.model_id if model else None,
                request.metrics.tokens,
                request.created_at,
            )
            for request in requests
        ),
        models,
    )
    logical = BillableEvidence(totals, tuple(models.items()), attempts_complete=attempts_complete)
    return interpret_evidence(logical, calls, retained or None)
