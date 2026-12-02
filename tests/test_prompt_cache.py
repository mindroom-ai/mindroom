"""A verified prefix proves warmth; coldness must rule out a recent touch even when the prefix changes."""

from __future__ import annotations

from dataclasses import replace
from math import inf, nan
from typing import Literal, cast

import pytest
from pydantic import BaseModel

from mindroom.config.models import ModelConfig
from mindroom.history.request_size import RequestSizer
from mindroom.llm.messages import Message, MessageMeta, ModelProvenance
from mindroom.llm.prompt_cache import (
    ELASTIC_PROMPT_CACHE,
    EXTENDED_PROMPT_CACHE,
    FIXED_5M_PROMPT_CACHE,
    FIXED_24H_PROMPT_CACHE,
    PromptCachePolicy,
    PromptCacheStatus,
    assess_idle_prompt_cache,
    assess_request_prompt_cache,
    prompt_activity_window,
)
from mindroom.llm.provider import ModelRequest, RequestOverrides, ToolSpec
from mindroom.llm.request_identity import message_digest, plain_context_key, v2_digest
from mindroom.llm.usage import MessageMetrics
from mindroom.providers.prompt_cache_policy import configured_prompt_cache_policy
from tests.fakes.scripted_model import ScriptedModel
from tests.history_helpers import stamp_request_identity


class _AnswerSchema(BaseModel):
    answer: str


def test_plain_context_uses_typed_tools_and_schema_with_only_explicit_flags() -> None:
    """The shared plain renderer fingerprints schemas, not implicit route policy."""
    tool = ToolSpec(name="sample", description=None, parameters={"type": "object"}, strict=None)
    request = ModelRequest(messages=(), tools=(tool,))
    key = plain_context_key("route", request)
    assert plain_context_key("route", replace(request, tool_choice="none")) == key
    assert plain_context_key("route", request, flags=("none",)) != key
    assert plain_context_key("route", replace(request, tools=(replace(tool, strict=True),))) != key
    assert plain_context_key("route", replace(request, output_schema=_AnswerSchema)) != key


@pytest.mark.parametrize("nominal", [0.0, -1.0, nan, inf])
def test_fixed_policy_rejects_unusable_retention(nominal: float) -> None:
    """A fixed policy must have finite, positive bounds."""
    with pytest.raises(ValueError, match="Prompt-cache TTLs"):
        PromptCachePolicy.fixed(nominal)


def test_fixed_ttl_requires_an_explicit_policy_marker() -> None:
    """Warm and cold bounds do not on their own mean the route declares a fixed TTL."""
    for policy in (FIXED_5M_PROMPT_CACHE, EXTENDED_PROMPT_CACHE, FIXED_24H_PROMPT_CACHE, PromptCachePolicy.fixed(60)):
        assert policy.fixed_ttl
    assert not ELASTIC_PROMPT_CACHE.fixed_ttl
    assert not PromptCachePolicy(warm_ttl_seconds=240, cold_ttl_seconds=360).fixed_ttl


@pytest.mark.parametrize(
    ("now", "status", "reason"),
    [
        (1239.0, PromptCacheStatus.WARM, "warm"),
        (1240.0, PromptCacheStatus.EXPIRING, "expiring"),
        (1419.0, PromptCacheStatus.EXPIRING, "expiring"),
        (1420.0, PromptCacheStatus.COLD, "idle_expired"),
    ],
)
def test_warm_and_cold_use_opposite_ends_of_the_activity_window(
    now: float,
    status: PromptCacheStatus,
    reason: str,
) -> None:
    """The twilight zone lasts until expiry is certain even for a long-running request."""
    state = assess_idle_prompt_cache(FIXED_5M_PROMPT_CACHE, earliest_touched_at=1000, last_touched_at=1060, now=now)
    assert (state.status, state.reason, state.policy) == (status, reason, FIXED_5M_PROMPT_CACHE)
    assert state.is_warm is (status is PromptCacheStatus.WARM)
    assert state.is_cold is (status is PromptCacheStatus.COLD)
    assert state.should_preserve_prefix is not state.is_cold


@pytest.mark.parametrize(
    ("earliest", "latest", "now", "reason"),
    [
        (None, None, 1000.0, "missing_timestamp"),
        (1020.0, 1010.0, 1030.0, "clock_skew"),
        (None, 1010.0, 1000.0, "clock_skew"),
        (None, 1010.0, inf, "clock_skew"),
        (nan, 1010.0, 1020.0, "clock_skew"),
        (None, -inf, 1000.0, "clock_skew"),
    ],
)
def test_uncertain_time_neither_proves_warmth_nor_allows_mutation(
    earliest: float | None,
    latest: float | None,
    now: float,
    reason: str,
) -> None:
    """Treat missing or implausible clocks conservatively, not as a fresh touch."""
    state = assess_idle_prompt_cache(
        FIXED_5M_PROMPT_CACHE,
        earliest_touched_at=earliest,
        last_touched_at=latest,
        now=now,
    )
    assert (state.status, state.reason) == (PromptCacheStatus.UNKNOWN, reason)
    assert (state.is_warm, state.is_cold, state.allows_prefix_mutation) == (False, False, False)


@pytest.mark.parametrize("duration", [None, 0.0, -1.0, inf, nan])
def test_activity_ignores_unusable_durations_but_requires_a_timestamp(duration: float | None) -> None:
    """Timestamp gives the latest touch even if the duration is missing or invalid."""
    answer = Message(role="assistant", created_at=42, metrics=MessageMetrics(duration=duration))
    assert prompt_activity_window(answer) == (42.0, 42.0)
    for unusable in (None, inf, nan):
        assert prompt_activity_window(replace(answer, created_at=cast("int", unusable))) is None


def _cache_request() -> tuple[ScriptedModel, ModelRequest]:
    model = ScriptedModel([], model_params={"prompt_cache_key": "mine"})
    sent = ModelRequest(
        messages=(Message(role="system", content="Original memory"), Message(role="user", content="Ask")),
    )
    provenance = ModelProvenance(model.identity.id, model.identity.provider)
    answer = Message(role="assistant", created_at=1000, meta=MessageMeta(model=provenance, aggregate_usage=True))
    stamp_request_identity(answer, model, sent)
    return model, replace(sent, messages=(*sent.messages, answer))


def test_memory_reload_does_not_mask_expiry_and_token_estimates_do_not_mask_warmth() -> None:
    """A changed system prompt can neither prove a hit nor hide an already-expired cache."""
    model, request = _cache_request()
    sizer = RequestSizer(model, "openai")
    size = sizer.size(request, now=1100)
    assert not size.reported
    assert size.cache.status is PromptCacheStatus.WARM
    changed = replace(request, messages=(Message(role="system", content="Reloaded memory"), *request.messages[1:]))
    recent = sizer.size(changed, now=1359).cache
    assert (recent.status, recent.reason) == (PromptCacheStatus.UNKNOWN, "prefix_mismatch")
    assert recent.should_preserve_prefix
    idle = sizer.size(changed, now=1360).cache
    assert (idle.status, idle.reason) == (PromptCacheStatus.COLD, "idle_expired")


def test_a_newer_other_route_answer_does_not_erase_recent_activity() -> None:
    """Scan back to the native replay boundary before deciding it is safe to rewrite the prefix."""
    model, original = _cache_request()
    old = original.messages[-1]
    other = replace(old, created_at=1350, meta=MessageMeta(model=ModelProvenance(model.identity.id, "Elsewhere")))
    request = replace(original, messages=(*original.messages, other))
    assert assess_request_prompt_cache(model, request, now=1359).reason == "prefix_unverified"
    assert assess_request_prompt_cache(model, request, now=1360).reason == "idle_expired"
    assert assess_request_prompt_cache(model, request, now=1359, boundary=2).reason == "route_mismatch"
    assert assess_request_prompt_cache(model, request, now=1359, boundary=3).reason == "no_history"


def test_each_answer_controls_its_own_cache_expiry() -> None:
    """A long-TTL reader cannot rely on a short-TTL write, even if the prefix and routing key match."""
    model, request = _cache_request()
    model.capabilities = replace(model.capabilities, prompt_cache=EXTENDED_PROMPT_CACHE)
    answer = request.messages[-1]
    old_long = replace(answer, created_at=900)
    answer.meta = replace(answer.meta, cache_ttl="5m")
    assert assess_request_prompt_cache(model, request, now=1600).is_cold

    changed = replace(request, messages=(Message(role="system", content="Changed"), *request.messages[1:]))
    assert assess_request_prompt_cache(model, changed, now=1600).is_cold
    mixed = replace(changed, messages=(*changed.messages[:-1], old_long, answer))
    # The older long write can still be warm, even though the latest short write is cold.
    recent = assess_request_prompt_cache(model, mixed, now=1600)
    assert (recent.status, recent.reason) == (PromptCacheStatus.UNKNOWN, "prefix_mismatch")
    assert assess_request_prompt_cache(model, mixed, now=4800).is_cold

    model.capabilities = replace(model.capabilities, prompt_cache=FIXED_5M_PROMPT_CACHE)
    answer.meta = replace(answer.meta, cache_ttl="1h")
    assert assess_request_prompt_cache(model, request, now=3400).is_warm


def test_expiry_of_a_matching_short_anchor_does_not_rule_out_an_older_long_prefix() -> None:
    """Only a complete expiry permits pruning, and an older prefix never proves the newest one warm."""
    model, original = _cache_request()
    model.capabilities = replace(model.capabilities, prompt_cache=EXTENDED_PROMPT_CACHE)
    short_request = replace(original, messages=(*original.messages, Message(role="user", content="Follow up")))
    short_answer = Message(role="assistant", created_at=1200, meta=MessageMeta(cache_ttl="5m"))
    stamp_request_identity(short_answer, model, short_request)
    mixed = replace(short_request, messages=(*short_request.messages, short_answer))

    assert assess_request_prompt_cache(model, mixed, now=1300).is_warm
    recent = assess_request_prompt_cache(model, mixed, now=1800)
    assert (recent.status, recent.reason) == (PromptCacheStatus.UNKNOWN, "prefix_unverified")
    assert recent.should_preserve_prefix
    assert assess_request_prompt_cache(model, mixed, now=1800, boundary=2).is_cold
    assert assess_request_prompt_cache(model, mixed, now=4900).is_cold


def test_cache_ttl_stamp_round_trips_without_changing_the_replayed_prefix() -> None:
    """The TTL is local bookkeeping; invalid stored values don't become metadata or provider payload."""
    plain = Message(role="assistant", content="Done")
    for ttl in ("5m", "1h"):
        stamped = replace(plain, meta=MessageMeta(cache_ttl=ttl))
        stored = stamped.to_dict()
        assert stored["provider_data"] == {"mindroom_cache_ttl": ttl}
        restored = Message.from_dict(stored)
        assert restored.meta.cache_ttl == ttl
        assert restored.provider_data is None
        assert message_digest(restored) == message_digest(plain)
    for invalid in (None, "1H", 300, ["5m"]):
        raw, meta = MessageMeta.from_provider_data({"mindroom_cache_ttl": invalid})
        assert raw is None
        assert meta.cache_ttl is None
        assert not meta.to_provider_data()


def test_cold_safety_scan_uses_the_newest_timestamp_on_matching_routing() -> None:
    """Out-of-order answers and changed routing keys cannot hide recent activity on this route."""
    model, original = _cache_request()
    old = original.messages[-1]
    recent = replace(old, created_at=1300, meta=replace(old.meta, request_identity=None, attempt_rewritten=True))
    routing = v2_digest("other route")
    different_key = replace(recent, created_at=1400, meta=replace(recent.meta, cache_routing=routing))
    request = replace(original, messages=(*original.messages, recent, old, different_key))
    assert assess_request_prompt_cache(model, request, now=1450).reason == "prefix_unverified"
    assert assess_request_prompt_cache(model, request, now=1660).reason == "idle_expired"
    assert assess_request_prompt_cache(model, request, now=1450, boundary=4).reason == "routing_mismatch"
    assert assess_request_prompt_cache(model, request, now=1200).reason == "prefix_unverified"
    assert assess_request_prompt_cache(model, request, now=999).reason == "clock_skew"


@pytest.mark.parametrize("policy", [EXTENDED_PROMPT_CACHE, FIXED_24H_PROMPT_CACHE])
def test_legacy_stamps_never_prove_warmth_or_early_expiry(policy: PromptCachePolicy) -> None:
    """Unversioned stamps protect valuable prefixes until the cold TTL, without proving a hit."""
    model, request = _cache_request()
    model.capabilities = replace(model.capabilities, prompt_cache=policy)
    answer = request.messages[-1]
    answer.meta = replace(answer.meta, request_identity="a" * 64, cache_routing="b" * 64)

    expires = 1000 + policy.cold_ttl_seconds
    recent = assess_request_prompt_cache(model, request, now=expires - 1)
    assert (recent.status, recent.reason) == (PromptCacheStatus.UNKNOWN, "prefix_unverified")
    assert recent.should_preserve_prefix
    assert not recent.allows_prefix_mutation
    idle = assess_request_prompt_cache(model, request, now=expires)
    assert (idle.status, idle.reason) == (PromptCacheStatus.COLD, "idle_expired")


def test_an_override_disables_even_an_exact_anchor() -> None:
    """Disabling the cache allows mutation but isn't evidence of expiration."""
    model, request = _cache_request()
    disabled = replace(request, overrides=RequestOverrides(prompt_cache=False))
    state = assess_request_prompt_cache(model, disabled, now=1100)
    assert (state.status, state.reason) == (PromptCacheStatus.DISABLED, "override_disabled")
    assert state.allows_prefix_mutation
    assert not state.is_cold


@pytest.mark.parametrize(
    ("provider", "extra", "expected"),
    [
        ("ollama", {}, FIXED_5M_PROMPT_CACHE),
        ("ollama", {"keep_alive": 0}, None),
        ("ollama", {"keep_alive": False}, None),
        ("ollama", {"keep_alive": True}, None),
        ("ollama", {"keep_alive": 30, "request_params": {"keep_alive": True}}, None),
        ("ollama", {"keep_alive": "0"}, None),
        ("ollama", {"keep_alive": "0s"}, None),
        ("ollama", {"keep_alive": "-0s"}, None),
        ("ollama", {"keep_alive": -1}, ELASTIC_PROMPT_CACHE),
        ("ollama", {"keep_alive": "1h30m"}, PromptCachePolicy.fixed(5400)),
        ("ollama", {"keep_alive": 60}, PromptCachePolicy.fixed(60)),
        ("ollama", {"keep_alive": 30, "request_params": {"keep_alive": "0s"}}, None),
        ("gemini", {"cache_system_prompt": False}, None),
        ("codex", {"extra_body": {"prompt_cache_retention": "24h"}}, PromptCachePolicy.fixed(86400)),
        ("synthetic", {}, None),
    ],
)
def test_configured_cache_policy(provider: str, extra: dict[str, object], expected: PromptCachePolicy | None) -> None:
    """Model config alone is enough to resolve the route policy and explicit overrides."""
    assert (
        configured_prompt_cache_policy(ModelConfig(provider=provider, id="test-model", extra_kwargs=extra)) == expected
    )


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (ModelConfig(provider="gemini", id="gemini-4-neon"), ELASTIC_PROMPT_CACHE),
        (ModelConfig(provider="google", id="gemini-4-neon"), ELASTIC_PROMPT_CACHE),
        (ModelConfig(provider="openai", id="gpt-6.2-sol"), ELASTIC_PROMPT_CACHE),
        (ModelConfig(provider="openrouter", id="google/gemini-4-neon"), ELASTIC_PROMPT_CACHE),
        (ModelConfig(provider="openrouter", id="openai/gpt-6.2-sol"), ELASTIC_PROMPT_CACHE),
        (ModelConfig(provider="openrouter", id="anthropic/claude-sonnet-5.5"), EXTENDED_PROMPT_CACHE),
        (ModelConfig(provider="openrouter", id="anthropic/claude-sonnet-5.5", api="responses"), ELASTIC_PROMPT_CACHE),
    ],
)
def test_configured_model_family_cache_policy(config: ModelConfig, expected: PromptCachePolicy) -> None:
    """Implicit provider-managed caches use elastic bounds, even for Claude on OpenRouter Responses."""
    assert configured_prompt_cache_policy(config) is expected


@pytest.mark.parametrize(
    ("provider", "api", "extra", "expected"),
    [
        ("anthropic", None, {"request_params": {"cache_control": {"ttl": "5m"}}}, FIXED_5M_PROMPT_CACHE),
        (
            "bedrock_claude",
            None,
            {
                "extended_cache_time": False,
                "request_params": {
                    "cache_control": {"ttl": "5m"},
                    "extra_body": {"cache_control": {"ttl": "1h"}},
                },
            },
            EXTENDED_PROMPT_CACHE,
        ),
        ("openrouter", "chat_completions", {"extended_cache_time": False}, FIXED_5M_PROMPT_CACHE),
        (
            "openai",
            "chat_completions",
            {
                "extra_body": {"prompt_cache_retention": "24h"},
                "request_params": {"extra_body": {}, "prompt_cache_retention": "in_memory"},
            },
            ELASTIC_PROMPT_CACHE,
        ),
        (
            "openai",
            "responses",
            {
                "request_params": {
                    "prompt_cache_retention": "in_memory",
                    "extra_body": {"prompt_cache_retention": "24h"},
                },
            },
            FIXED_24H_PROMPT_CACHE,
        ),
        (
            "codex",
            None,
            {
                "extra_body": {
                    "prompt_cache_options": {"ttl": "30m"},
                    "prompt_cache_retention": "in_memory",
                },
            },
            ELASTIC_PROMPT_CACHE,
        ),
        ("openai", "responses", {"request_params": {"prompt_cache_options": {"ttl": "5m"}}}, ELASTIC_PROMPT_CACHE),
        (
            "openai",
            "responses",
            {"request_params": {"extra_body": {"prompt_cache_options": {"ttl": "30m"}}}},
            PromptCachePolicy(warm_ttl_seconds=1800, cold_ttl_seconds=FIXED_24H_PROMPT_CACHE.cold_ttl_seconds),
        ),
        (
            "openai",
            "responses",
            {"prompt_cache_options": {"ttl": "12h"}},
            PromptCachePolicy(warm_ttl_seconds=12 * 3600, cold_ttl_seconds=FIXED_24H_PROMPT_CACHE.cold_ttl_seconds),
        ),
        (
            "openai",
            "responses",
            {"prompt_cache_options": {"ttl": "12h", "mode": "explicit"}},
            None,
        ),
        (
            "openai",
            None,
            {"prompt_cache_options": {"ttl": "12h"}},
            PromptCachePolicy(warm_ttl_seconds=240, cold_ttl_seconds=FIXED_24H_PROMPT_CACHE.cold_ttl_seconds),
        ),
        ("openai", None, {"prompt_cache_options": {"mode": "explicit"}}, None),
        ("openai", "chat_completions", {"prompt_cache_options": {"ttl": "12h"}}, ELASTIC_PROMPT_CACHE),
        (
            "openai",
            "chat_completions",
            {"prompt_cache_retention": "24h", "prompt_cache_options": {"ttl": "12h"}},
            PromptCachePolicy(warm_ttl_seconds=240, cold_ttl_seconds=FIXED_24H_PROMPT_CACHE.cold_ttl_seconds),
        ),
        (
            "openai",
            "responses",
            {"prompt_cache_retention": "24h", "prompt_cache_options": {"ttl": "5m"}},
            PromptCachePolicy(warm_ttl_seconds=240, cold_ttl_seconds=FIXED_24H_PROMPT_CACHE.cold_ttl_seconds),
        ),
        (
            "openai",
            "chat_completions",
            {"prompt_cache_options": {"ttl": "30m", "mode": "explicit"}},
            None,
        ),
    ],
)
def test_cache_policy_uses_effective_wire_overrides(
    provider: str,
    api: Literal["responses", "chat_completions"] | None,
    extra: dict[str, object],
    expected: PromptCachePolicy | None,
) -> None:
    """Only fields that reach the SDK govern policy; a minimum lifetime is not a fixed TTL."""
    model = "anthropic/claude-sonnet-5.5" if provider == "openrouter" else "test-model"
    config = ModelConfig(provider=provider, id=model, api=api, extra_kwargs=extra)
    assert configured_prompt_cache_policy(config) == expected


def test_responses_implicit_cache_defaults_to_a_thirty_minute_minimum() -> None:
    """A 24h retention ceiling does not turn the default cache lifetime into a fixed 24h TTL."""
    config = ModelConfig(
        provider="openai",
        id="test-model",
        api="responses",
        extra_kwargs={"prompt_cache_retention": "24h", "prompt_cache_options": {"mode": "implicit"}},
    )
    explicit_ttl = config.model_copy(
        update={"extra_kwargs": {"prompt_cache_retention": "24h", "prompt_cache_options": {"ttl": "30m"}}},
    )
    implicit = configured_prompt_cache_policy(config)
    assert implicit == configured_prompt_cache_policy(explicit_ttl)
    assert implicit == PromptCachePolicy(warm_ttl_seconds=1800, cold_ttl_seconds=86_700, fixed_ttl=False)
