"""Pure 7-day usage attribution, normalized token mix, net cache savings, and rollup helpers."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from mindroom.budgets.pricing import model_prices
from mindroom.model_usage import provider_reports_cache_tokens_outside_input
from mindroom.providers.identity import model_identity
from mindroom.providers.names import ROUTE_PROVIDERS, provider_route
from mindroom.providers.openai.codex_auth import is_user_scoped_codex_model

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mindroom.budgets.pricing import PricedModel
    from mindroom.config.main import Config
    from mindroom.llm.usage import TokenCounts
    from mindroom.usage.provider_accounts import AccountSpec
    from mindroom.usage.stats import DailyUsageScan, UsageDailyBreakdownRow, UsageModelBreakdownRow

__all__ = [
    "AgentUsage7d",
    "DailyAccountUsage",
    "ModelUsage7d",
    "TokenMix",
    "UsageAttribution",
    "attribute_7d_usage",
    "opt_mix_dict",
    "strip_rich_analytics",
]

type _DailyBreakdown = tuple[UsageDailyBreakdownRow, ...]

_MAX_TOP_ITEMS = 12
_RICH_TOP_LEVEL_KEYS = ("top_agents_7d", "top_models_7d", "token_mix_7d", "cache_savings_usd_7d")
# These IDs cannot be produced by account discovery. Chat's v1 decoder caps accounts and day maps at 64.
_USAGE_ONLY_IDS = {ROUTE_PROVIDERS[route]: f"{route}:provider" for route in ("codex", "claude_code")}
_V1_MAX_ACCOUNTS = 64


@dataclass(frozen=True, slots=True)
class TokenMix:
    """Mutually exclusive 4-part processed token breakdown (``input_tokens`` excludes cached tokens).

    Represents all processed tokens across the four buckets; on Anthropic-style providers where
    ``TokenCounts.total_tokens`` is ``input_tokens + output_tokens`` (excluding cache reads/writes),
    the sum of the four ``TokenMix`` buckets can exceed ``tokens_7d``.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def _is_zero(self) -> bool:
        """Return whether all four token counters are zero."""
        return not (self.input_tokens or self.output_tokens or self.cache_read_tokens or self.cache_write_tokens)

    def add(self, other: TokenMix) -> TokenMix:
        """Return the counter-wise sum of two token mixes."""
        return TokenMix(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cache_read_tokens + other.cache_read_tokens,
            self.cache_write_tokens + other.cache_write_tokens,
        )

    def to_dict(self) -> dict[str, int]:
        """Serialize to the wire contract token mix shape."""
        return asdict(self)


def opt_mix_dict(mix: TokenMix | None) -> dict[str, object]:
    """Return ``{"token_mix_7d": ...}`` when ``mix`` is non-None and non-zero, else ``{}``."""
    return {"token_mix_7d": mix.to_dict()} if mix is not None and not mix._is_zero() else {}


def _rollup_to_dict(item: ModelUsage7d | AgentUsage7d, head: dict[str, object]) -> dict[str, object]:
    out: dict[str, object] = {
        **head,
        "tokens_7d": item.tokens_7d,
        "cost_usd_7d": item.cost_usd_7d,
        "run_count": item.run_count,
        **opt_mix_dict(item.token_mix_7d),
    }
    if item.daily_tokens_7d:
        out["daily_tokens_7d"] = list(item.daily_tokens_7d)
    return out


@dataclass(frozen=True, slots=True)
class DailyAccountUsage:
    """Per-account token and cost totals for one active UTC calendar day in the 7-day window."""

    day: str
    by_account: dict[str, int]
    unattributed_tokens: int
    cost_by_account: dict[str, float] = field(default_factory=dict)
    unattributed_cost_usd: float | None = None

    def to_dict(self) -> dict[str, object]:
        """Serialize to the wire contract daily row shape."""
        out: dict[str, object] = {
            "day": self.day,
            "by_account": dict(self.by_account),
            "unattributed_tokens": self.unattributed_tokens,
        }
        if self.cost_by_account:
            out["cost_by_account"] = dict(self.cost_by_account)
        if self.unattributed_cost_usd is not None:
            out["unattributed_cost_usd"] = self.unattributed_cost_usd
        return out


@dataclass(frozen=True, slots=True)
class ModelUsage7d:
    """One model's 7-day token, cost, run count, processed token mix, and daily activity trend.

    ``daily_tokens_7d`` aligns 1:1 with ``ProviderUsageSnapshot.daily_7d`` in chronological day
    order (1..7 active UTC days, not always 7). ``token_mix_7d`` reports processed tokens across
    all four buckets, so its sum can exceed ``tokens_7d`` on Anthropic-style providers.
    """

    provider: str
    model: str
    account_id: str | None
    tokens_7d: int
    cost_usd_7d: float | None
    run_count: int
    token_mix_7d: TokenMix | None = None
    daily_tokens_7d: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, object]:
        """Serialize to the wire contract model rollup shape."""
        head: dict[str, object] = {"provider": self.provider, "model": self.model}
        if self.account_id is not None:
            head["account_id"] = self.account_id
        return _rollup_to_dict(self, head)


@dataclass(frozen=True, slots=True)
class AgentUsage7d:
    """One agent or team entity's 7-day token, cost, run count, processed token mix, and daily trend.

    ``daily_tokens_7d`` aligns 1:1 with ``ProviderUsageSnapshot.daily_7d`` in chronological day
    order (1..7 active UTC days, not always 7). ``token_mix_7d`` reports processed tokens across
    all four buckets, so its sum can exceed ``tokens_7d`` on Anthropic-style providers.
    """

    entity: str
    tokens_7d: int
    cost_usd_7d: float | None
    run_count: int
    token_mix_7d: TokenMix | None = None
    daily_tokens_7d: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, object]:
        """Serialize to the wire contract agent rollup shape."""
        return _rollup_to_dict(self, {"entity": self.entity})


@dataclass(slots=True)
class _RollupBucket:
    tokens: int = 0
    cost: float | None = None
    run_count: int = 0
    mix: TokenMix = field(default_factory=TokenMix)
    daily_tokens: dict[str, int] = field(default_factory=lambda: defaultdict(int))

    def record(self, day: str, tokens: int, cost: float | None, run_count: int, mix: TokenMix) -> None:
        self.tokens += tokens
        self.cost = _add_opt(self.cost, cost)
        self.run_count += run_count
        self.mix = self.mix.add(mix)
        self.daily_tokens[day] += tokens


@dataclass(slots=True)
class _DayAccumulator:
    by_account: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    cost_by_account: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    unattributed_tokens: int = 0
    unattributed_cost: float | None = None
    accounted_tokens: int = 0

    def to_daily_usage(self, day: str) -> DailyAccountUsage:
        return DailyAccountUsage(
            day=day,
            by_account=dict(sorted(self.by_account.items())),
            unattributed_tokens=self.unattributed_tokens,
            cost_by_account={k: round(v, 4) for k, v in sorted(self.cost_by_account.items())},
            unattributed_cost_usd=_round_opt(self.unattributed_cost),
        )


@dataclass(frozen=True, slots=True)
class UsageAttribution:
    """Attributed 7-day totals, daily rows, processed token mix, net cache savings, and top rollups."""

    tokens_by_account: dict[str, int] = field(default_factory=dict)
    cost_by_account: dict[str, float | None] = field(default_factory=dict)
    mix_by_account: dict[str, TokenMix] = field(default_factory=dict)
    # Reserved ID to canonical usage provider; not evidence of account ownership.
    usage_only_providers: dict[str, str] = field(default_factory=dict)
    daily_7d: tuple[DailyAccountUsage, ...] = ()
    unattributed_tokens_7d: int = 0
    unattributed_cost_usd_7d: float | None = None
    token_mix_7d: TokenMix | None = None
    cache_savings_usd_7d: float | None = None
    top_models_7d: tuple[ModelUsage7d, ...] = ()
    top_agents_7d: tuple[AgentUsage7d, ...] = ()


def _add_opt(base: float | None, delta: float | None) -> float | None:
    return base if delta is None else (base or 0.0) + delta


def _round_opt(value: float | None) -> float | None:
    return None if value is None else round(value, 4)


def _non_zero_mix(mix: TokenMix) -> TokenMix | None:
    return None if mix._is_zero() else mix


def _token_mix_for_row(
    totals: TokenCounts,
    ukey: tuple[str, str],
    priced: PricedModel | None,
    configured_provider: str | None,
) -> TokenMix:
    input_includes_cache = (
        priced.input_includes_cache
        if priced is not None
        else not provider_reports_cache_tokens_outside_input(
            provider=ukey[0],
            configured_provider=configured_provider,
            model_id=ukey[1],
        )
    )
    uncached = (
        max(0, totals.input_tokens - totals.cache_read_tokens - totals.cache_write_tokens)
        if input_includes_cache
        else totals.input_tokens
    )
    return TokenMix(uncached, totals.output_tokens, totals.cache_read_tokens, totals.cache_write_tokens)


def _single_owner(owners_by_key: Mapping[tuple[str, str], set[str]], ukey: tuple[str, str]) -> str | None:
    owners = owners_by_key.get(ukey)
    return next(iter(owners)) if owners and len(owners) == 1 else None


def _register_usage_only_provider(
    row: UsageModelBreakdownRow,
    mix: TokenMix,
    providers: dict[str, str],
    spare_accounts: int,
) -> str | None:
    group_id = _USAGE_ONLY_IDS.get(row.model_provider)
    if group_id is None or (group_id not in providers and len(providers) >= spare_accounts):
        return None
    if not (row.totals.total_tokens or row.cost_usd is not None or not mix._is_zero()):
        return None
    providers[group_id] = row.model_provider
    return group_id


def _account_lookups(
    accounts: list[AccountSpec],
    config: Config,
    daily_breakdown: _DailyBreakdown,
    valid_days: set[str],
) -> tuple[dict[tuple[str, str], set[str]], dict[tuple[str, str], str]]:
    owners_by_key: dict[tuple[str, str], set[str]] = defaultdict(set)
    configured_providers: dict[tuple[str, str], str] = {}
    # With explicit profiles configured, a sole current alias is not evidence of past ownership.
    has_explicit_claude = any(
        provider_route(model.provider) == "claude_code" and "config_dir" in (model.extra_kwargs or {})
        for model in config.models.values()
    )
    for account in accounts:
        for usage_key in account.usage_keys:
            configured_providers.setdefault(usage_key, account.provider)
            if not (has_explicit_claude and account.provider == "claude_code"):
                owners_by_key[usage_key].add(account.id)
    # An upstream model key can be shared by current aliases or retained personal attempts.
    for model in config.models.values():
        if is_user_scoped_codex_model(model):
            identity = model_identity(model)
            owners_by_key.pop((identity.provider, identity.id), None)
    for day in daily_breakdown:
        if day.date in valid_days:
            for key in day.ambiguous_account_keys:
                owners_by_key.pop(key, None)
    return owners_by_key, configured_providers


def _apply_daily_remainders(
    daily_breakdown: _DailyBreakdown,
    valid_days: set[str],
    days_by_date: dict[str, _DayAccumulator],
) -> int:
    extra_unattributed = 0
    for row in daily_breakdown:
        if row.date not in valid_days:
            continue
        day_acc = days_by_date.setdefault(row.date, _DayAccumulator())
        if remainder := max(0, row.totals.total_tokens - day_acc.accounted_tokens):
            day_acc.unattributed_tokens += remainder
            extra_unattributed += remainder
    return extra_unattributed


def _build_top_models(
    model_buckets: Mapping[tuple[str, str], _RollupBucket],
    owners_by_key: Mapping[tuple[str, str], set[str]],
    day_order: tuple[str, ...],
) -> tuple[ModelUsage7d, ...]:
    models = [
        ModelUsage7d(
            provider,
            model,
            _single_owner(owners_by_key, (provider, model)),
            b.tokens,
            _round_opt(b.cost),
            b.run_count,
            _non_zero_mix(b.mix),
            tuple(b.daily_tokens.get(day, 0) for day in day_order),
        )
        for (provider, model), b in model_buckets.items()
    ]
    models.sort(key=lambda m: (m.cost_usd_7d is None, -(m.cost_usd_7d or 0.0), -m.tokens_7d, m.provider, m.model))
    return tuple(models[:_MAX_TOP_ITEMS])


def _build_top_agents(
    agent_buckets: Mapping[str, _RollupBucket],
    day_order: tuple[str, ...],
) -> tuple[AgentUsage7d, ...]:
    agents = [
        AgentUsage7d(
            entity,
            b.tokens,
            _round_opt(b.cost),
            b.run_count,
            _non_zero_mix(b.mix),
            tuple(b.daily_tokens.get(day, 0) for day in day_order),
        )
        for entity, b in agent_buckets.items()
    ]
    agents.sort(key=lambda a: (a.cost_usd_7d is None, -(a.cost_usd_7d or 0.0), -a.tokens_7d, a.entity))
    return tuple(agents[:_MAX_TOP_ITEMS])


def attribute_7d_usage(
    accounts: list[AccountSpec],
    usage_scan: DailyUsageScan,
    config: Config,
    now: datetime,
) -> UsageAttribution:
    """Attribute 7-day UTC daily usage across accounts, daily costs, token mix, net cache savings, and top rollups."""
    daily_breakdown, daily_by_entity = usage_scan
    valid_days = {(now.astimezone(UTC).date() - timedelta(days=offset)).isoformat() for offset in range(7)}
    owners_by_key, configured_providers = _account_lookups(accounts, config, daily_breakdown, valid_days)
    prices = model_prices(config)
    tokens_by_account: dict[str, int] = defaultdict(int)
    cost_by_account: dict[str, float | None] = dict.fromkeys((a.id for a in accounts), None)
    mix_by_account: dict[str, TokenMix] = defaultdict(TokenMix)
    usage_only_providers: dict[str, str] = {}
    spare_accounts = _V1_MAX_ACCOUNTS - len(accounts)
    model_buckets: dict[tuple[str, str], _RollupBucket] = defaultdict(_RollupBucket)
    agent_buckets: dict[str, _RollupBucket] = defaultdict(_RollupBucket)
    days_by_date: dict[str, _DayAccumulator] = {}
    total_mix, cache_savings, unattributed_tokens, unattributed_cost = TokenMix(), 0.0, 0, None
    cache_savings_incomplete = False

    # Evaluate each (entity, date, provider, model) row once when entity rows are present so non-additive
    # clamps (such as max(0, input - cache_read - cache_write)) agree identically across accounts, models, and agents.
    row_stream = (
        ((entity, row) for entity, rows in daily_by_entity.items() for row in rows)
        if daily_by_entity
        else ((None, row) for row in daily_breakdown)
    )
    for entity, row in row_stream:
        if row.date not in valid_days:
            continue
        day_acc = days_by_date.setdefault(row.date, _DayAccumulator())
        row_entity_cost, row_entity_mix = None, TokenMix()
        for mrow in row.model_breakdown:
            ukey = (mrow.model_provider, mrow.model)
            row_cost = mrow.cost_usd
            row_mix = _token_mix_for_row(mrow.totals, ukey, prices.get(ukey), configured_providers.get(ukey))
            tokens = mrow.totals.total_tokens
            day_acc.accounted_tokens += tokens
            total_mix = total_mix.add(row_mix)
            cache_savings += mrow.cache_savings_usd or 0.0
            cache_savings_incomplete |= mrow.cache_savings_incomplete
            row_entity_cost = _add_opt(row_entity_cost, row_cost)
            row_entity_mix = row_entity_mix.add(row_mix)
            model_buckets[ukey].record(row.date, tokens, row_cost, mrow.run_count, row_mix)
            # Provider is presentation evidence, not ownership. Never feed these IDs back into the owner lookup.
            if (
                account_id := _single_owner(owners_by_key, ukey)
                or _register_usage_only_provider(mrow, row_mix, usage_only_providers, spare_accounts)
            ) is not None:
                tokens_by_account[account_id] += tokens
                if tokens > 0:
                    day_acc.by_account[account_id] += tokens
                cost_by_account[account_id] = _add_opt(cost_by_account.get(account_id), row_cost)
                if row_cost is not None:
                    day_acc.cost_by_account[account_id] += row_cost
                mix_by_account[account_id] = mix_by_account[account_id].add(row_mix)
            else:
                day_acc.unattributed_tokens += tokens
                unattributed_tokens += tokens
                unattributed_cost = _add_opt(unattributed_cost, row_cost)
                day_acc.unattributed_cost = _add_opt(day_acc.unattributed_cost, row_cost)
        if entity is not None:
            agent_buckets[entity].record(
                row.date,
                row.totals.total_tokens,
                row_entity_cost,
                row.run_count,
                row_entity_mix,
            )

    unattributed_tokens += _apply_daily_remainders(daily_breakdown, valid_days, days_by_date)
    day_order = tuple(sorted(days_by_date))
    rounded_savings = round(cache_savings, 4)
    return UsageAttribution(
        tokens_by_account=dict(tokens_by_account),
        cost_by_account={k: _round_opt(v) for k, v in cost_by_account.items()},
        mix_by_account={k: mix for k, v in mix_by_account.items() if (mix := _non_zero_mix(v)) is not None},
        usage_only_providers=usage_only_providers,
        daily_7d=tuple(days_by_date[day].to_daily_usage(day) for day in day_order),
        unattributed_tokens_7d=unattributed_tokens,
        unattributed_cost_usd_7d=_round_opt(unattributed_cost),
        token_mix_7d=_non_zero_mix(total_mix),
        cache_savings_usd_7d=rounded_savings if not cache_savings_incomplete and rounded_savings > 0.0 else None,
        top_models_7d=_build_top_models(model_buckets, owners_by_key, day_order),
        top_agents_7d=_build_top_agents(agent_buckets, day_order),
    )


def _pop_keys(mapping: object, keys: tuple[str, ...]) -> bool:
    return isinstance(mapping, dict) and bool([mapping.pop(key) for key in keys if key in mapping])


def strip_rich_analytics(payload: dict[str, object]) -> bool:
    """Strip optional additive rich-analytics keys from a serialized snapshot in place."""
    stripped = _pop_keys(payload, _RICH_TOP_LEVEL_KEYS)
    for field_name, keys in (
        ("accounts", ("token_mix_7d",)),
        ("daily_7d", ("cost_by_account", "unattributed_cost_usd")),
    ):
        if isinstance(rows := payload.get(field_name), list):
            for row in rows:
                stripped |= _pop_keys(row, keys)
    return stripped
