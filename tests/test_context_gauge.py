"""Stateless meter formatting, cadence, and append-only guards at the request seam."""
# ruff: noqa: D103

from __future__ import annotations

from dataclasses import replace
from time import time
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

from mindroom.budgets.run_budget import BudgetLimit, RunCostBudget
from mindroom.config.models import ModelPricing, ModelPricingTier
from mindroom.history.context_gauge import (
    ChildMeterLimits,
    ContextMeterTelemetry,
    context_gauge,
    should_size_meter,
)
from mindroom.history.request_size import RequestSize
from mindroom.history.summary_message import compaction_summary_message
from mindroom.hooks.enrichment import runtime_enrichment_message
from mindroom.llm.message_meta import MessageMeta
from mindroom.llm.messages import CONTEXT_GAUGE_KEY, MEDIA_FOLLOW_UP_TEXT, Message, is_context_gauge_message
from mindroom.llm.prompt_cache import ELASTIC_PROMPT_CACHE, PromptCachePolicy, PromptCacheState, PromptCacheStatus
from mindroom.llm.provider import Capabilities, ModelRequest, NativeCompactionReplay, TokenCounter
from mindroom.model_usage import ContextTokens
from tests.fakes.scripted_model import ScriptedModel
from tests.history_helpers import record_native_checkpoint

if TYPE_CHECKING:
    from collections.abc import Callable

_MODEL = ScriptedModel([])
_SIZE = RequestSize(100, reported=True)
_TELEMETRY = ContextMeterTelemetry(step=4)
_USER = Message(role="user", content="Continue the work.")
_ANSWER = Message(role="assistant", content="Still working.")
_PERIODIC = (_ANSWER, _ANSWER, _ANSWER, _USER)


def _old(text: str) -> Message:
    return runtime_enrichment_message(key=CONTEXT_GAUGE_KEY, text=text, event="notice")


def _meter(
    *messages: Message,
    size: RequestSize = _SIZE,
    warn: int | None = None,
    limit: int | None = 48_000,
    fold: int | None = None,
    snapshot: ContextMeterTelemetry = _TELEMETRY,
    telemetry: Callable[[], ContextMeterTelemetry] | None = None,
    staged_input: bool = False,
    model: ScriptedModel = _MODEL,
    native: NativeCompactionReplay | None = None,
    pricing: ModelPricing | None = None,
) -> Message | None:
    return context_gauge(
        ModelRequest(messages=messages, native_compaction=native),
        size,
        model,
        warn_trigger=warn,
        fold_trigger=fold,
        limit=limit,
        session=None,
        pricing=pricing,
        telemetry=telemetry or (lambda: snapshot),
        staged_input=staged_input,
    )


def _assert_meter_line(notice: Message | None, expected: str) -> None:
    assert notice is not None
    assert notice.is_turn_context
    assert notice.meta.runtime_event == "notice"
    assert notice.get_content_string() == _old(expected).get_content_string()


def test_reported_context_cache_and_usage_share_one_compact_line() -> None:
    size = RequestSize(
        4200,
        reported=True,
        anchor_index=0,
        anchor_context=ContextTokens(4000, 3800),
        cache=PromptCacheState(status=PromptCacheStatus.WARM, reason="warm", policy=PromptCachePolicy.fixed(300)),
    )
    telemetry = ContextMeterTelemetry(
        step=4,
        max_steps=9,
        tool_calls=3,
        max_tool_calls=8,
        elapsed_seconds=75,
        cost_usd=0.031,
        cost_partial=True,
        subagents_usd=0.006,
        subagents_partial=True,
    )
    _assert_meter_line(
        _meter(_ANSWER, _USER, size=size, warn=8000, snapshot=telemetry),
        "[meter] ctx 4.2k/8k 52% (lim 48k) | cache warm 95% 5m | step 4/9, 3/8 tools | 1.2m | $0.03+ (+$0.006+ sub)",
    )


@pytest.mark.parametrize(
    ("elapsed", "expected"),
    [
        (5580, "93m/118m 79% (25m left)"),
        (7070, "117m/118m 100% (10s left)"),
        (7125, "118m/118m 101% (45s overdue)"),
    ],
)
def test_wall_and_cost_budgets_report_remaining_and_known_breakdown(elapsed: float, expected: str) -> None:
    budget = RunCostBudget(45)
    budget.record_spend("root", 4.98, is_child=False)
    budget.record_spend("child", 4.4, is_child=True)
    budget.record_observed_total_usd(12.1)
    telemetry = ContextMeterTelemetry(
        step=4,
        cost_usd=4.98,
        wall_elapsed_seconds=elapsed,
        wall_limit_seconds=7080,
        budget=budget.meter_snapshot(),
    )
    _assert_meter_line(
        _meter(*_PERIODIC, limit=None, snapshot=telemetry),
        f"[meter] ctx 100 | step 4 | time {expected} | cost $12.1/$45.0 27% "
        "($32.9 left; self $4.98, subagents $4.40, unattributed $2.72); child pool $4.40/$33.8 ($29.4 left)",
    )


def test_cost_meter_shows_exhausted_outer_child_pool_with_inner_run_headroom() -> None:
    session = RunCostBudget(4, child_budget_fraction=0.25)
    session.record_spend("earlier", 1, is_child=True)
    budget = session.for_send(2, 0.75)
    budget.record_spend("root", 0.25, is_child=False)

    telemetry = ContextMeterTelemetry(step=4, budget=budget.meter_snapshot())
    _assert_meter_line(
        _meter(*_PERIODIC, limit=None, snapshot=telemetry),
        "[meter] ctx 100 | step 4 | cost $0.25/$2.00 12% ($1.75 left; self $0.25, subagents $0.000); "
        "child pool $1.00/$1.00 ($0.000 left)",
    )


def test_cost_meter_marks_partial_headroom_as_an_upper_bound() -> None:
    budget = RunCostBudget(1, child_budget_fraction=0.5)
    budget.record_spend("root", 0.126, is_child=False)
    budget.record_spend("child", 0.226, is_child=True, unknown=True)

    telemetry = ContextMeterTelemetry(step=4, budget=budget.meter_snapshot())
    _assert_meter_line(
        _meter(*_PERIODIC, limit=None, snapshot=telemetry),
        "[meter] ctx 100 | step 4 | cost $0.35+/$1.00 (≤$0.65 left; known self $0.13, subagents $0.23); "
        "child pool known $0.23/$0.50 (≤$0.28 left)",
    )


def test_cost_meter_does_not_show_exact_headroom_for_fully_unknown_spend() -> None:
    budget = RunCostBudget(1)
    budget.record_spend("root", None, is_child=False, unknown=True)

    telemetry = ContextMeterTelemetry(step=4, budget=budget.meter_snapshot())
    _assert_meter_line(
        _meter(*_PERIODIC, limit=None, snapshot=telemetry),
        "[meter] ctx 100 | step 4 | cost ?/$1.00 (? left); child pool known $0.000/$0.75 (? left)",
    )


@pytest.mark.parametrize(
    ("workflow_node", "time_bound", "cap", "suffix"),
    [
        (True, None, None, ""),
        (True, (3, 45), None, " | node 3s/45s"),
        (True, None, 0.10, " | node $0.05/$0.10"),
        (True, (3, 45), 0.10, " | node 3s/45s $0.05/$0.10"),
        (True, (600, 4800), 2.0, " | node 10m/80m $0.05/$2.00"),
        (True, (45, 45), None, " | node 45s/45s"),
        (True, (48, 45), None, " | node 48s/45s (3s overdue)"),
        (True, (720, 600), 0.10, " | node 12m/10m (2.0m overdue) $0.05/$0.10"),
        (False, None, 0.10, " | cap $0.05/$0.10"),
    ],
    ids=[
        "unbounded-node",
        "node-time",
        "node-cap",
        "node-time-and-cap",
        "node-minutes",
        "at-deadline",
        "overdue-seconds",
        "overdue-minutes",
        "ordinary-delegate-cap",
    ],
)
def test_child_meter_names_only_explicit_bounds(
    time_bound: tuple[float, float] | None,
    cap: float | None,
    suffix: str,
    *,
    workflow_node: bool,
) -> None:
    telemetry = ContextMeterTelemetry(
        step=4,
        elapsed_seconds=600,
        cost_usd=0.02,
        subagents_usd=0.03,
        child_limits=ChildMeterLimits(
            workflow_node=workflow_node,
            work_time=time_bound,
            cap=BudgetLimit("explicit_cap", 0.05, cap) if cap is not None else None,
        ),
    )
    _assert_meter_line(
        _meter(*_PERIODIC, limit=None, snapshot=telemetry),
        f"[meter] ctx 100 | step 4 | 10m | $0.02 (+$0.03 sub){suffix}",
    )


@pytest.mark.parametrize(("spent", "label"), [(0.0, "?"), (0.02, "$0.02+")])
def test_child_cap_meter_marks_unknown_and_partial_current_spend(spent: float, label: str) -> None:
    cap = BudgetLimit("explicit_cap", spent, 0.20)
    telemetry = ContextMeterTelemetry(
        step=4,
        subagents_usd=0.80,
        child_limits=ChildMeterLimits(workflow_node=False, cap=cap, cap_partial=True),
    )
    _assert_meter_line(
        _meter(*_PERIODIC, limit=None, snapshot=telemetry),
        f"[meter] ctx 100 | step 4 | $0.80 sub | cap {label}/$0.20",
    )


@pytest.mark.parametrize(
    ("tokens", "target", "elapsed", "cost", "sub", "expected"),
    [
        (840, None, 0.9, None, None, "ctx ~840 | step 4, 1 tool"),
        (4000, 200_000, 59.8, 0.003, None, "ctx ~4k/200k 2% | step 4, 1 tool | 59s | $0.003"),
        (9950, 10_000, 601, None, 0.12, "ctx ~10k/10k 100% | step 4, 1 tool | 10m | $0.12+ sub"),
        (48_000, None, 5400, 10.5, 0, "ctx ~48k | step 4, 1 tool | 90m | $10.5"),
    ],
)
def test_periodic_context_time_and_spend_omit_absent_segments(
    tokens: int,
    target: int | None,
    elapsed: float,
    cost: float | None,
    sub: float | None,
    expected: str,
) -> None:
    telemetry = ContextMeterTelemetry(
        step=4,
        tool_calls=1,
        elapsed_seconds=elapsed,
        cost_usd=cost,
        subagents_usd=sub,
        subagents_partial=cost is None,
    )
    size = RequestSize(tokens, reported=False)
    notice = _meter(*_PERIODIC, size=size, warn=0, limit=target, fold=200_000, snapshot=telemetry)
    _assert_meter_line(notice, f"[meter] {expected}")


@pytest.mark.parametrize(
    ("state", "anchor", "expected"),
    [
        (PromptCacheState(status=PromptCacheStatus.UNKNOWN, reason="no_history"), None, ""),
        (
            PromptCacheState(status=PromptCacheStatus.WARM, reason="warm", policy=ELASTIC_PROMPT_CACHE),
            ContextTokens(1000, 0),
            "cache warm 0% elastic",
        ),
        (
            PromptCacheState(
                status=PromptCacheStatus.WARM,
                reason="warm",
                policy=PromptCachePolicy(warm_ttl_seconds=1800, cold_ttl_seconds=1800, live_session_only=True),
            ),
            ContextTokens(1000, 950),
            "cache possibly warm 95%",
        ),
        (
            PromptCacheState(status=PromptCacheStatus.WARM, reason="warm", policy=ELASTIC_PROMPT_CACHE),
            ContextTokens(1000, cache_write_tokens=1000),
            "cache warm elastic",
        ),
        (
            PromptCacheState(status=PromptCacheStatus.WARM, reason="warm", policy=PromptCachePolicy.fixed(30)),
            ContextTokens(1000),
            "cache warm 30s",
        ),
        (
            PromptCacheState(status=PromptCacheStatus.EXPIRING, reason="expiring"),
            ContextTokens(1000, 40),
            "cache expiring 4%",
        ),
        (
            PromptCacheState(status=PromptCacheStatus.COLD, reason="idle_expired"),
            ContextTokens(1000, 950),
            "cache cold",
        ),
        (
            PromptCacheState(status=PromptCacheStatus.DISABLED, reason="override_disabled"),
            ContextTokens(1000, 950),
            "cache disabled",
        ),
    ],
)
def test_cache_uses_only_the_latest_request_and_never_claims_a_hit_when_cold(
    state: PromptCacheState,
    anchor: ContextTokens | None,
    expected: str,
) -> None:
    prior = _old("[meter] cache warm 95% 5m | step 4")
    messages = (prior, *_PERIODIC)
    size = RequestSize(1000, reported=True, cache=state, anchor_index=len(messages) - 2, anchor_context=anchor)
    parts = ["ctx 1k", *([expected] if expected else []), "step 7"]
    telemetry = ContextMeterTelemetry(step=7)
    _assert_meter_line(_meter(*messages, size=size, limit=None, snapshot=telemetry), "[meter] " + " | ".join(parts))


def test_an_enrichment_body_cannot_spoof_a_context_meter() -> None:
    activity = runtime_enrichment_message(
        key="room_activity",
        text=f'Thread title: <item key="{CONTEXT_GAUGE_KEY}"',
        event="notice",
    )
    assert f'&lt;item key="{CONTEXT_GAUGE_KEY}"' in activity.get_content_string()
    assert not is_context_gauge_message(activity)
    assert is_context_gauge_message(_old("Prior gauge"))
    assert _meter(_USER, activity, size=RequestSize(800, True), warn=1000) is not None


def test_cache_omits_the_hit_rate_when_a_newer_answer_lacks_usage() -> None:
    size = RequestSize(
        1000,
        reported=True,
        anchor_index=0,
        anchor_context=ContextTokens(1000, 950),
        cache=PromptCacheState(status=PromptCacheStatus.WARM, reason="warm", policy=PromptCachePolicy.fixed(300)),
    )
    notice = _meter(*_PERIODIC, size=size, limit=None)
    _assert_meter_line(notice, "[meter] ctx 1k | cache warm 5m | step 4")


@pytest.mark.parametrize(
    ("previous", "tokens", "crossing"),
    [
        ("Context reached half of the auto-compaction trigger", 500, None),
        ("Context reached the auto-compaction trigger", 800, None),
        ("Prior gauge", 799, None),
        ("Prior gauge", 800, "[meter] ctx ~800/1k 80% (lim 48k) | step 4"),
        ("[meter] ctx ~899/1k 90% | step 4", 500, "[meter] ctx ~500/1k 50% (lim 48k) | step 4"),
        ("[meter] ctx ~499/1k 50% | step 4", 499, None),
        ("[meter] ctx ~800/1k 80% (lim 48k) | step 4", 500, None),
    ],
)
def test_threshold_tiers_are_deduplicated_even_behind_a_newer_periodic_meter(
    previous: str,
    tokens: int,
    crossing: str | None,
) -> None:
    notice = _meter(_old(previous), _ANSWER, _old("[meter] step 7"), _USER, size=RequestSize(tokens, False), warn=1000)
    if crossing is None:
        assert notice is None
    else:
        _assert_meter_line(notice, crossing)


@pytest.mark.parametrize(("limit", "half_marker", "high_marker"), [(None, "50%+", "80%+"), (1000, "lim 1k", "lim 1k")])
def test_half_at_79_point_9_does_not_suppress_high_at_80(
    limit: int | None,
    half_marker: str,
    high_marker: str,
) -> None:
    first_step = ContextMeterTelemetry()
    half = _meter(_USER, size=RequestSize(799, True), warn=1000, limit=limit, snapshot=first_step)
    assert half is not None
    _assert_meter_line(half, f"[meter] ctx 799/1k 79% ({half_marker}) | step 1")
    assert _meter(half, _ANSWER, _USER, size=RequestSize(799, True), warn=1000, limit=limit) is None

    high = _meter(half, _ANSWER, _USER, size=RequestSize(800, True), warn=1000, limit=limit)
    assert high is not None
    _assert_meter_line(high, f"[meter] ctx 800/1k 80% ({high_marker}) | step 4")
    assert _meter(high, _ANSWER, _USER, size=RequestSize(800, True), warn=1000, limit=limit) is None
    periodic = _meter(high, *_PERIODIC, size=RequestSize(800, True), warn=1000, limit=limit)
    _assert_meter_line(periodic, "[meter] ctx 800/1k 80% | step 4")


@pytest.mark.parametrize("threshold_at_two", [False, True])
def test_periodic_cadence_counts_live_answers_and_restarts_after_any_meter(*, threshold_at_two: bool) -> None:
    messages = [replace(_ANSWER, from_history=True)] * 4
    emitted = []
    for step in range(1, 11):
        messages.append(_USER)
        notice = _meter(
            *messages,
            size=RequestSize(500 if step == 2 and threshold_at_two else 499, False),
            warn=1000,
            snapshot=ContextMeterTelemetry(step=step),
        )
        if notice is not None:
            emitted.append(step)
            messages.append(notice)
        messages.append(_ANSWER)
    assert emitted == ([2, 5, 8] if threshold_at_two else [4, 7, 10])
    assert _meter(*_PERIODIC, snapshot=ContextMeterTelemetry()) is None


def test_time_cadence_at_the_next_provider_safe_request_after_a_long_tool() -> None:
    old_meter = _old("[meter] step 2")
    assert _meter(old_meter, _ANSWER, _USER) is None
    old_meter.created_at = int(time()) - 44 * 60
    result = Message(role="tool", content="Result after 44 minutes")
    model = ScriptedModel([], capabilities=Capabilities(strict_tool_continuation=True))
    assert _meter(old_meter, _ANSWER, result, model=model) is None
    assert _meter(old_meter, _ANSWER, result, _USER, model=model, snapshot=ContextMeterTelemetry()) is None
    notice = _meter(old_meter, _ANSWER, result, _USER, model=model, limit=None)
    _assert_meter_line(notice, "[meter] ctx 100 | step 4")
    assert notice is not None
    assert _meter(old_meter, _ANSWER, result, _USER, notice, _ANSWER, _USER, model=model) is None


@pytest.mark.parametrize("boundary", ["summary", "checkpoint"])
def test_compaction_rearms_threshold_and_cadence(boundary: str) -> None:
    native = NativeCompactionReplay(route="responses", threshold=1000) if boundary == "checkpoint" else None
    if native is None:
        cut = compaction_summary_message("Checkpoint", run_local=True)
    else:
        cut = replace(_ANSWER, from_history=True)
        record_native_checkpoint(cut, [{"type": "compaction", "encrypted_content": "state"}], native)
    messages = (_old("[meter] ctx 800/1k 80% (lim 48k) | step 4"), _ANSWER, _ANSWER, _ANSWER, cut, _USER)
    assert _meter(*messages, native=native) is None
    crossing = _meter(*messages, native=native, size=RequestSize(500, True), warn=1000)
    _assert_meter_line(crossing, "[meter] ctx 500/1k 50% (lim 48k) | step 4")
    _assert_meter_line(_meter(*messages, *_PERIODIC, native=native, limit=None), "[meter] ctx 100 | step 4")


@pytest.mark.parametrize("tail", ["empty", "assistant", "gauge", "tool", "media", "tool then notice", "staged"])
def test_append_guards_block_threshold_and_periodic_meters(tail: str) -> None:
    suffixes = {
        "assistant": [_ANSWER],
        "gauge": [_old("Prior gauge")],
        "tool": [Message(role="tool", content="Result")],
        "media": [Message(role="user", content=MEDIA_FOLLOW_UP_TEXT)],
        "tool then notice": [
            Message(role="tool", content="Result"),
            runtime_enrichment_message(key="room_activity", text="Recent activity", event="notice"),
        ],
        "staged": [_USER],
    }
    messages = [] if tail == "empty" else [_ANSWER, _ANSWER, _ANSWER, *suffixes[tail]]
    model = ScriptedModel([], capabilities=Capabilities(strict_tool_continuation=True))
    staged = tail == "staged"
    assert not should_size_meter(ModelRequest(messages=messages), model, pricing=_CLIFFS, staged_input=staged)
    assert (
        _meter(
            *messages,
            model=model,
            size=RequestSize(800, True),
            warn=1000,
            staged_input=staged,
        )
        is None
    )


def test_queued_message_notice_does_not_end_strict_tool_continuation() -> None:
    model = ScriptedModel([], capabilities=Capabilities(strict_tool_continuation=True))
    notice = replace(_USER, meta=MessageMeta(queued_message_notice=True))
    result = Message(role="tool", content="Result")
    assert _meter(_ANSWER, result, notice, model=model, size=RequestSize(800, True), warn=1000) is None


def test_fresh_user_prompt_ends_strict_tool_continuation_after_recovery() -> None:
    messages = (
        replace(_ANSWER, from_history=True),
        Message(role="tool", content="Recovered result", from_history=True),
        Message(role="user", content=MEDIA_FOLLOW_UP_TEXT, from_history=True),
        _USER,
        runtime_enrichment_message(key="room_activity", text="Recent activity", event="notice"),
    )
    model = ScriptedModel([], capabilities=Capabilities(strict_tool_continuation=True))
    notice = _meter(*messages, model=model, size=RequestSize(800, True), warn=1000)
    _assert_meter_line(notice, "[meter] ctx 800/1k 80% (lim 48k) | step 4")


@pytest.mark.parametrize("fold", [None, 1001])
def test_notice_must_fit_under_fold_trigger_or_limit(fold: int | None) -> None:
    assert (
        _meter(_USER, size=RequestSize(1000, False), warn=2000, fold=fold, limit=1001 if fold is None else 4000) is None
    )


@pytest.mark.parametrize("route", ["server", "client", "portable"])
def test_append_cannot_trip_server_side_native_compaction(route: str) -> None:
    native = None if route == "portable" else NativeCompactionReplay(route="test", threshold=100_000)
    model = ScriptedModel([], capabilities=Capabilities(native_compaction_client_triggered=route == "client"))
    for warn in (None, 100_000):  # Anchor-only and threshold-aware paths share the headroom check.
        notice = _meter(
            _old("[meter] ctx 80k/100k 80% (lim 120k) | step 4"),
            *_PERIODIC,
            size=RequestSize(99_999, True),
            native=native,
            model=model,
            warn=warn,
            limit=120_000,
            fold=120_000 if warn is not None else None,
        )
        assert (notice is None) == (route == "server")


def test_usage_projection_is_lazy_until_a_meter_is_due() -> None:
    telemetry = Mock(return_value=_TELEMETRY)

    assert _meter(_USER, telemetry=telemetry) is None
    assert _meter(*_PERIODIC, telemetry=telemetry, staged_input=True) is None
    assert _meter(*_PERIODIC, _ANSWER, telemetry=telemetry) is None
    assert (
        _meter(
            _old("[meter] ctx 500/1k 50% (lim 48k) | step 4"),
            _USER,
            size=RequestSize(500, True),
            warn=1000,
            telemetry=telemetry,
        )
        is None
    )
    telemetry.assert_not_called()
    assert _meter(*_PERIODIC, telemetry=telemetry) is not None
    telemetry.assert_called_once_with()


_CLIFFS = ModelPricing(
    input=1,
    output=2,
    tiers=[
        ModelPricingTier(above_input_tokens=100_000, input=5, output=10),
        ModelPricingTier(above_input_tokens=200_000, input=2, output=3),
    ],
)


def test_pricing_cliffs_make_an_appendable_request_worth_sizing_before_periodic_cadence() -> None:
    request = ModelRequest(messages=(_USER,))
    assert not should_size_meter(request, _MODEL)
    assert should_size_meter(request, _MODEL, pricing=_CLIFFS)
    assert should_size_meter(ModelRequest(messages=_PERIODIC), _MODEL)


def test_pricing_cliffs_report_each_approach_and_crossing_once_without_consuming_context_crossings() -> None:
    def at(tokens: int, *history: Message, warn: int | None = None) -> Message | None:
        return _meter(*history, _USER, size=RequestSize(tokens, False), pricing=_CLIFFS, warn=warn, limit=400_000)

    assert at(79_999) is None
    near = at(80_000)
    _assert_meter_line(near, "[meter] ctx ~80k/400k 20% | near >100k (5x) | step 4")
    assert near is not None
    assert at(90_000, near) is None
    crossed = at(100_001, near)
    _assert_meter_line(crossed, "[meter] ctx ~100k/400k 25% | tier >100k (5x) | step 4")
    assert crossed is not None
    assert at(110_000, crossed) is None
    _assert_meter_line(
        at(161_000, near, crossed, warn=200_000),
        "[meter] ctx ~161k/200k 80% (lim 400k) | near >200k (2x/1.5x) | step 4",
    )


def test_cache_only_pricing_tier_shows_the_changed_rates() -> None:
    pricing = ModelPricing(
        input=1,
        output=2,
        cache_read=0,
        tiers=[ModelPricingTier(above_input_tokens=100_000, input=1, output=2, cache_read=0.5, cache_write=3)],
    )
    notice = _meter(_USER, size=RequestSize(100_001, True), pricing=pricing, limit=400_000)
    _assert_meter_line(notice, "[meter] ctx 100k/400k 25% | tier >100k (cache read $0.5/M, cache write $3/M) | step 4")


@pytest.mark.parametrize("size", [99_999, 100_000, 199_999, 200_000])
def test_even_a_periodic_meter_cannot_push_the_request_across_a_pricing_cliff(size: int) -> None:
    assert _meter(*_PERIODIC, size=RequestSize(size, True), pricing=_CLIFFS, limit=400_000) is None


def test_pricing_ceiling_uses_the_notice_byte_bound_without_a_tokenizer() -> None:
    model = ScriptedModel([], token_counter=TokenCounter(estimate=lambda _: None))
    text = "[meter] ctx 100k | near >100k (5x) | step 4"
    fits_at = 100_000 - len(_old(text).get_content_string().encode("utf-8"))
    _assert_meter_line(_meter(_USER, size=RequestSize(fits_at, True), pricing=_CLIFFS, model=model, limit=None), text)
    assert _meter(_USER, size=RequestSize(fits_at + 1, True), pricing=_CLIFFS, model=model, limit=None) is None
