"""Append a point-in-time context and usage meter without rewriting a request's prefix."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from mindroom.history.replay import scope_visible_runs
from mindroom.history.summary_message import is_compaction_summary, is_scope_summary
from mindroom.hooks.enrichment import runtime_enrichment_message
from mindroom.llm.messages import is_media_follow_up
from mindroom.llm.prompt_cache import PromptCacheStatus
from mindroom.native_compaction import checkpoint_items, native_replay
from mindroom.token_counting.counts import count

if TYPE_CHECKING:
    from mindroom.history.request_size import RequestSize
    from mindroom.llm.messages import Message
    from mindroom.llm.prompt_cache import PromptCacheState
    from mindroom.llm.provider import ModelProvider, ModelRequest
    from mindroom.session_storage.types import ConversationSession

__all__ = [
    "PERIODIC_ANSWER_INTERVAL",
    "CompactContextHint",
    "ContextMeterTelemetry",
    "context_gauge",
    "should_emit_periodic_meter",
]

_GAUGE_KEY = "context_budget"
PERIODIC_ANSWER_INTERVAL = 3
CompactContextHint = Literal["none", "tool", "cli"]
_Tier = Literal["half", "high"]


@dataclass(frozen=True, slots=True)
class ContextMeterTelemetry:
    """Live turn counters and hints for the next request, separate from context sizing."""

    step: int = 1
    max_steps: int | None = None
    tool_calls: int = 0
    max_tool_calls: int | None = None
    elapsed_seconds: float | None = None
    cost_usd: float | None = None
    cost_partial: bool = False
    subagents_usd: float | None = None
    compact_context_hint: CompactContextHint = "none"
    staged_input: bool = False


def context_gauge(
    request: ModelRequest,
    request_size: RequestSize | None,
    model: ModelProvider,
    *,
    warn_trigger: int | None,
    fold_trigger: int | None,
    limit: int | None,
    session: ConversationSession | None,
    cache_state: PromptCacheState | None = None,
    telemetry: ContextMeterTelemetry | None = None,
) -> Message | None:
    """Return an append-only notice on a new threshold or after three more answers, if it fits."""
    telemetry = telemetry or ContextMeterTelemetry()
    if not _can_append(request, model, staged_input=telemetry.staged_input):
        return None
    answers, seen, boundary = _meter_history(request, model)
    tier = _threshold(request_size, warn_trigger)
    if tier is not None and tier not in seen:
        seen.update(_stored_tiers(session, boundary))
    new_tier = tier if tier not in seen else None
    if new_tier is None and (telemetry.step == 1 or answers < PERIODIC_ANSWER_INTERVAL):
        return None

    cache = request_size.cache if request_size is not None else cache_state
    parts = (
        _context_part(request_size, warn_trigger, limit, new_tier),
        _cache_part(cache, request_size),
        _step_part(telemetry),
        _elapsed_part(telemetry.elapsed_seconds),
        _spend_part(telemetry),
    )
    text = "[meter] " + " | ".join(filter(None, parts))
    if new_tier is not None:
        text += "\n" + _threshold_hint(new_tier, telemetry.compact_context_hint)
    notice = runtime_enrichment_message(key=_GAUGE_KEY, text=text, event="notice")
    ceiling = fold_trigger if fold_trigger is not None else limit
    if (
        request_size is not None
        and ceiling is not None
        and request_size.tokens + count(model.token_counter, notice.get_content_string(), upper_bound=True) > ceiling
    ):
        return None
    return notice


def should_emit_periodic_meter(request: ModelRequest, model: ModelProvider, *, staged_input: bool = False) -> bool:
    """Check whether a request merits even anchor-only sizing when thresholds are disabled."""
    return (
        _can_append(request, model, staged_input=staged_input)
        and _meter_history(request, model)[0] >= PERIODIC_ANSWER_INTERVAL
    )


def _can_append(request: ModelRequest, model: ModelProvider, *, staged_input: bool) -> bool:
    messages = request.messages
    # Appending a user notice after an assistant would replace Claude's synthetic trailing "continue".
    if staged_input or not messages or messages[-1].role == "assistant" or _is_context_gauge(messages[-1]):
        return False
    if model.capabilities.strict_tool_continuation:
        # A runtime notice can already follow a tool result or its media; it does not open a new user turn.
        for message in reversed(messages):
            if message.role == "assistant":
                break
            if message.role == "tool" or is_media_follow_up(message):
                return False
    return True


def _meter_history(request: ModelRequest, model: ModelProvider) -> tuple[int, set[_Tier], Message | None]:
    messages = request.messages
    boundary = None
    if (native := request.native_compaction) is not None and not request.strip_encrypted_replay:
        replay = native_replay(messages, native.route, reset_scope=model.capabilities.replay_reset_scope)
        if replay.boundary >= 0 and checkpoint_items(candidate := messages[replay.boundary], replay.route):
            boundary = candidate
        messages = replay.messages
    answers, seen, metered = 0, set(), False
    for message in reversed(messages):
        if is_compaction_summary(message):
            # The scope summary is rebuilt for each request. The loaded runs already follow that fold.
            boundary = None if is_scope_summary(message) else message
            break
        if _is_context_gauge(message):
            metered = True
            seen.update(_notice_tiers(message.get_content_string()))
        elif not metered and message.role == "assistant" and not message.from_history:
            answers += 1
    return answers, seen, boundary


def _stored_tiers(session: ConversationSession | None, boundary: Message | None) -> set[_Tier]:
    seen: set[_Tier] = set()
    if session is None or (boundary is not None and not boundary.from_history):
        return seen
    # Replay limits can omit notices entirely. Inspect loaded history only for tier suppression, never cadence.
    for run in reversed(scope_visible_runs(session)):
        for message in reversed(run.messages):
            if is_compaction_summary(message) or (boundary is not None and message.id == boundary.id):
                return seen
            if _is_context_gauge(message):
                seen.update(_notice_tiers(message.get_content_string()))
    return seen


def _is_context_gauge(message: Message) -> bool:
    return message.meta.runtime_event == "notice" and f'key="{_GAUGE_KEY}"' in message.get_content_string()


def _notice_tiers(text: str) -> set[_Tier]:
    if "Threshold 80%:" in text or "Context reached the " in text:
        return {"half", "high"}
    if "Threshold 50%:" in text or "Context reached half " in text or "[meter] " not in text:
        return {"half"}
    return set()


def _threshold(size: RequestSize | None, trigger: int | None) -> _Tier | None:
    if size is not None and trigger is not None and trigger > 0:
        if size.tokens * 5 >= trigger * 4:
            return "high"
        if size.tokens * 2 >= trigger:
            return "half"
    return None


def _format_tokens(tokens: int) -> str:
    if tokens < 1000:
        return str(tokens)
    if tokens < 10_000:
        # Round in hundreds first so a float just below 9.95 still displays as 10k.
        return f"{round(tokens / 100) / 10:.1f}".removesuffix(".0") + "k"
    return f"{round(tokens / 1000)}k"


def _context_part(size: RequestSize | None, trigger: int | None, limit: int | None, new_tier: _Tier | None) -> str:
    if size is None:
        return ""
    target = trigger if trigger is not None and trigger > 0 else limit
    part = f"ctx {'' if size.reported else '~'}{_format_tokens(size.tokens)}"
    if target is not None and target > 0:
        part += f"/{_format_tokens(target)} {round(size.tokens * 100 / target)}%"
    if new_tier is not None and limit is not None and limit != trigger:
        part += f" (lim {_format_tokens(limit)})"
    return part


def _cache_part(cache: PromptCacheState | None, size: RequestSize | None) -> str:
    if cache is None or cache.reason == "no_history":
        return ""
    part = f"cache {cache.status.value}"
    anchor = size.anchor_context if size is not None else None
    if (
        cache.status in (PromptCacheStatus.WARM, PromptCacheStatus.EXPIRING)
        and anchor is not None
        and anchor.tokens > 0
        and (anchor.cache_read_tokens is not None or anchor.cache_write_tokens is not None)
    ):
        part += f" {round(anchor.cache_read_input_tokens * 100 / anchor.tokens)}%"
    if not cache.is_warm or (policy := cache.policy) is None:
        return part
    if not policy.fixed_ttl:
        return part + " elastic"
    # The warm and cold bounds bracket the fixed policy's nominal TTL.
    seconds = (policy.warm_ttl_seconds + policy.cold_ttl_seconds) / 2
    return part + (f" {seconds / 60:g}m" if seconds >= 60 else f" {seconds:g}s")


def _step_part(telemetry: ContextMeterTelemetry) -> str:
    part = f"step {telemetry.step}"
    if telemetry.max_steps is not None:
        part += f"/{telemetry.max_steps}"
    calls = telemetry.tool_calls
    if telemetry.max_tool_calls is not None:
        return f"{part}, {calls}/{telemetry.max_tool_calls} tools"
    return f"{part}, {calls} {'tool' if calls == 1 else 'tools'}" if calls > 0 else part


def _elapsed_part(seconds: float | None) -> str:
    if seconds is None or seconds < 1:
        return ""
    if seconds < 60:
        return f"{int(seconds)}s"
    if seconds < 600:
        return f"{seconds / 60:.1f}m"
    if seconds < 3600:
        return f"{round(seconds / 60)}m"
    return f"{seconds / 3600:.1f}h"


def _format_usd(value: float) -> str:
    precision = 3 if value < 0.01 else 2 if value < 10 else 1
    return f"${value:.{precision}f}"


def _spend_part(telemetry: ContextMeterTelemetry) -> str:
    sub = telemetry.subagents_usd or 0.0
    if telemetry.cost_usd is None:
        return f"{_format_usd(sub)} sub" if sub > 0 else ""
    own = _format_usd(telemetry.cost_usd) + ("+" if telemetry.cost_partial else "")
    return f"{own} (+{_format_usd(sub)} sub)" if sub > 0 else own


def _threshold_hint(tier: _Tier, hint: CompactContextHint) -> str:
    threshold = "Threshold 50%: " if tier == "half" else "Threshold 80%: "
    if hint == "none":
        return threshold + (
            "approaching auto-compaction."
            if tier == "half"
            else "wrap up or narrow remaining work before auto-compaction."
        )
    action = (
        "call compact_context(focus=...)"
        if hint == "tool"
        else 'run `mindroom-agent tools call compact_context.compact_context \'{"focus":"..."}\'`'
    )
    advice = (
        "at a natural boundary if older detail is unneeded."
        if tier == "half"
        else "soon or wrap up before auto-compaction."
    )
    return threshold + action + " " + advice
