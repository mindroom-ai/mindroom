"""Conservative prompt-cache warmth and expiry, independent of reported token usage."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from typing import TYPE_CHECKING, Literal

from mindroom.llm.message_meta import ModelProvenance
from mindroom.llm.request_context import has_bound_request_headers

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.llm.messages import Message
    from mindroom.llm.provider import ModelIdentity, ModelProvider, ModelRequest


@dataclass(frozen=True, slots=True, kw_only=True)
class PromptCachePolicy:
    """Lower bound for betting on a cache hit, upper bound for treating the cache as gone."""

    warm_ttl_seconds: float
    cold_ttl_seconds: float
    fixed_ttl: bool = False

    def __post_init__(self) -> None:
        """Reject policies without usable, ordered bounds."""
        if not 0 < self.warm_ttl_seconds <= self.cold_ttl_seconds or not isfinite(self.cold_ttl_seconds):
            msg = "Prompt-cache TTLs must satisfy 0 < warm <= cold < infinity"
            raise ValueError(msg)

    @classmethod
    def fixed(cls, nominal_ttl_seconds: float) -> PromptCachePolicy:
        """Bracket a fixed TTL by 20% on either side, up to five minutes."""
        margin = min(nominal_ttl_seconds * 0.2, 300.0)
        return cls(
            warm_ttl_seconds=nominal_ttl_seconds - margin,
            cold_ttl_seconds=nominal_ttl_seconds + margin,
            fixed_ttl=True,
        )


FIXED_5M_PROMPT_CACHE = PromptCachePolicy.fixed(300.0)
EXTENDED_PROMPT_CACHE = PromptCachePolicy.fixed(3600.0)
FIXED_24H_PROMPT_CACHE = PromptCachePolicy.fixed(24 * 3600.0)
ELASTIC_PROMPT_CACHE = PromptCachePolicy(warm_ttl_seconds=240.0, cold_ttl_seconds=3600.0)


def effective_prompt_cache_policy(
    policy: PromptCachePolicy | None,
    cache_ttl: Literal["5m", "1h"] | None,
) -> PromptCachePolicy | None:
    """Apply an answer's write TTL to a fixed route policy, not the next reader's write TTL."""
    if policy is None or cache_ttl is None or not policy.fixed_ttl:
        return policy
    if cache_ttl == "5m" and FIXED_5M_PROMPT_CACHE.warm_ttl_seconds < policy.warm_ttl_seconds:
        return FIXED_5M_PROMPT_CACHE
    if cache_ttl == "1h" and policy.warm_ttl_seconds < EXTENDED_PROMPT_CACHE.warm_ttl_seconds:
        return EXTENDED_PROMPT_CACHE
    return policy


class PromptCacheStatus(StrEnum):
    """What a caller may safely assume about a route's cache."""

    WARM = "warm"
    EXPIRING = "expiring"
    COLD = "cold"
    DISABLED = "disabled"
    UNKNOWN = "unknown"


type PromptCacheReason = Literal[
    "warm",
    "expiring",
    "idle_expired",
    "route_mismatch",
    "routing_mismatch",
    "route_disabled",
    "override_disabled",
    "no_history",
    "clock_skew",
    "missing_timestamp",
    "prefix_mismatch",
    "prefix_unverified",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class PromptCacheState:
    """Cache assessment for a route's policy."""

    status: PromptCacheStatus
    reason: PromptCacheReason
    policy: PromptCachePolicy | None = None

    @property
    def is_warm(self) -> bool:
        """Whether a caller can bet on cache reuse."""
        return self.status is PromptCacheStatus.WARM

    @property
    def is_cold(self) -> bool:
        """Whether a cache is definitely past its usable lifetime or on another route."""
        return self.status is PromptCacheStatus.COLD

    @property
    def allows_prefix_mutation(self) -> bool:
        """Whether changing the prefix cannot throw away a potentially reusable cache."""
        return self.status in {PromptCacheStatus.COLD, PromptCacheStatus.DISABLED}

    @property
    def should_preserve_prefix(self) -> bool:
        """Whether the prefix could still be reusable."""
        return not self.allows_prefix_mutation


def prompt_activity_window(message: Message) -> tuple[float, float] | None:
    """Bound when a completed turn could have touched the cache by its finish time and duration."""
    created_at = message.created_at
    if created_at is None or not isfinite(created_at):
        return None
    latest = float(created_at)
    duration = message.metrics.duration
    return (
        (latest - float(duration), latest)
        if duration is not None and isfinite(duration) and duration > 0
        else (latest, latest)
    )


def assess_idle_prompt_cache(
    policy: PromptCachePolicy | None,
    *,
    last_touched_at: float | None,
    now: float,
    prompt_cache_override: bool = True,
    earliest_touched_at: float | None = None,
) -> PromptCacheState:
    """Assess warmth from the earliest plausible touch and coldness from the latest."""
    if policy is None:
        return PromptCacheState(status=PromptCacheStatus.DISABLED, reason="route_disabled")
    if not prompt_cache_override:
        return PromptCacheState(status=PromptCacheStatus.DISABLED, reason="override_disabled", policy=policy)
    if last_touched_at is None:
        return PromptCacheState(status=PromptCacheStatus.UNKNOWN, reason="missing_timestamp", policy=policy)
    earliest = last_touched_at if earliest_touched_at is None else earliest_touched_at
    warm_age = now - earliest
    cold_age = now - last_touched_at
    if not (earliest <= last_touched_at <= now and isfinite(warm_age) and isfinite(cold_age)):
        return PromptCacheState(status=PromptCacheStatus.UNKNOWN, reason="clock_skew", policy=policy)
    status: PromptCacheStatus
    reason: PromptCacheReason
    if warm_age < policy.warm_ttl_seconds:
        status, reason = PromptCacheStatus.WARM, "warm"
    elif cold_age >= policy.cold_ttl_seconds:
        status, reason = PromptCacheStatus.COLD, "idle_expired"
    else:
        status, reason = PromptCacheStatus.EXPIRING, "expiring"
    return PromptCacheState(status=status, reason=reason, policy=policy)


def carried_answered_audio(messages: Sequence[Message], answer_index: int) -> bool:
    """Return whether ``messages[:answer_index]`` sent inline audio that a request containing ``answer_index`` drops."""
    for message in reversed(messages[:answer_index]):
        if message.role == "assistant":
            return False
        if message.audio:
            return True
    return False


def _could_match_route(message: Message, identity: ModelIdentity) -> bool:
    stamp = message.meta.model
    return not isinstance(stamp, ModelProvenance) or (
        stamp.model_id == identity.id and stamp.provider == identity.provider
    )


def _assess_unanchored(
    model: ModelProvider,
    policy: PromptCachePolicy,
    messages: Sequence[Message],
    *,
    now: float,
    routing: str,
    reason: PromptCacheReason,
) -> PromptCacheState:
    """An unverified prefix can't prove warmth, but a recent touch on this route can rule out coldness."""
    from mindroom.llm.request_identity import is_v2_stamp  # noqa: PLC0415 - keep llm.provider slim

    same_route = [msg for msg in messages if msg.role == "assistant" and _could_match_route(msg, model.identity)]
    # LEGACY_COMPAT: Cache stamps from before wire-derived request identity.
    # Legacy format: unversioned digests (or no stamps) on stored assistant messages.
    # Last legacy release: v2026.12.13 on main at this change; the replacement writes v2-prefixed digests.
    # Handling: a legacy touch can establish idle expiry but cannot prove warmth or a routing mismatch.
    # Consumers: history/request_size.py (protect possible hits), history/summary_fork.py (require proven warmth).
    # Coverage: tests/test_prompt_cache.py::test_legacy_stamps_never_prove_warmth_or_early_expiry[policy0]
    #           tests/test_prompt_cache.py::test_legacy_stamps_never_prove_warmth_or_early_expiry[policy1]
    #           tests/test_compaction_fork.py::test_prepare_fork_request_gates
    # A bound callback may reach the same dynamic route again. Only dispatch can evaluate it.
    candidates = (
        same_route
        if has_bound_request_headers()
        else [msg for msg in same_route if not is_v2_stamp(msg.meta.cache_routing) or msg.meta.cache_routing == routing]
    )
    if not candidates:
        return PromptCacheState(
            status=PromptCacheStatus.COLD,
            reason="routing_mismatch" if same_route else "route_mismatch",
            policy=policy,
        )
    uncertain = None
    for msg in candidates:
        window = prompt_activity_window(msg)
        idle = assess_idle_prompt_cache(
            effective_prompt_cache_policy(policy, msg.meta.cache_ttl),
            last_touched_at=window[1] if window is not None else None,
            now=now,
        )
        if idle.status is PromptCacheStatus.UNKNOWN:
            if uncertain is None or idle.reason == "clock_skew":
                uncertain = idle
        elif not idle.is_cold:
            return PromptCacheState(status=PromptCacheStatus.UNKNOWN, reason=reason, policy=idle.policy)
    return uncertain or PromptCacheState(status=PromptCacheStatus.COLD, reason="idle_expired", policy=policy)


def assess_request_prompt_cache(
    model: ModelProvider,
    request: ModelRequest,
    *,
    now: float,
    prefixes: Sequence[str | None] | None = None,
    boundary: int = -1,
) -> PromptCacheState:
    """Use the newest replayed answer to prove warmth; don't mistake a rewritten prefix for idle expiry."""
    policy = model.capabilities.prompt_cache
    if policy is None or not request.overrides.prompt_cache:
        return assess_idle_prompt_cache(
            policy,
            last_touched_at=None,
            now=now,
            prompt_cache_override=request.overrides.prompt_cache,
        )
    messages = request.messages
    newest_index = next((i for i in range(len(messages) - 1, boundary, -1) if messages[i].role == "assistant"), None)
    if newest_index is None:
        return PromptCacheState(status=PromptCacheStatus.UNKNOWN, reason="no_history", policy=policy)
    # Importing the provider protocol must not load message serialization in slim entry points.
    from mindroom.llm.request_identity import is_v2_stamp, request_prefixes  # noqa: PLC0415

    routing = model.cache_route_key
    prefixes = request_prefixes(model, request) if prefixes is None else prefixes
    prefix = prefixes[newest_index]
    newest = messages[newest_index]
    meta = newest.meta
    answered_audio = "audio" not in model.capabilities.omitted_media and carried_answered_audio(messages, newest_index)
    if (
        is_v2_stamp(meta.request_identity)
        and prefix == meta.request_identity
        and is_v2_stamp(meta.cache_routing)
        and meta.cache_routing == routing
        and not meta.attempt_rewritten
        and not answered_audio
    ):
        earliest, latest = prompt_activity_window(newest) or (None, None)
        effective_policy = effective_prompt_cache_policy(policy, meta.cache_ttl)
        idle = assess_idle_prompt_cache(
            effective_policy,
            last_touched_at=latest,
            earliest_touched_at=earliest,
            now=now,
        )
        if idle.is_cold and meta.cache_ttl == "5m" and effective_policy != policy:
            # A shorter write can expire before an older, still reusable prefix on the same route.
            earlier = _assess_unanchored(
                model,
                policy,
                messages[boundary + 1 : newest_index],
                now=now,
                routing=routing,
                reason="prefix_unverified",
            )
            if earlier.should_preserve_prefix:
                return earlier
        return idle
    reason: PromptCacheReason = (
        "prefix_mismatch"
        if not answered_audio
        and is_v2_stamp(meta.request_identity)
        and prefix is not None
        and prefix != meta.request_identity
        and (not is_v2_stamp(meta.cache_routing) or meta.cache_routing == routing)
        else "prefix_unverified"
    )
    return _assess_unanchored(model, policy, messages[boundary + 1 :], now=now, routing=routing, reason=reason)
