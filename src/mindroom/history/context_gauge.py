"""Append a point-in-time context budget notice once per compaction cycle."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.history.summary_message import is_compaction_summary
from mindroom.hooks.enrichment import runtime_enrichment_message
from mindroom.llm.messages import is_media_follow_up
from mindroom.token_counting.counts import count

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.history.request_size import RequestSize
    from mindroom.llm.messages import Message
    from mindroom.llm.prompt_cache import PromptCacheState
    from mindroom.llm.provider import ModelProvider


_GAUGE_KEY = "context_budget"


def append_context_gauge(
    messages: list[Message],
    request_size: RequestSize,
    model: ModelProvider,
    *,
    trigger: int,
    limit: int | None,
) -> None:
    """Append without rewriting the sent prefix, if the request has crossed halfway and the notice fits."""
    if limit is None or trigger <= 0 or request_size.tokens * 2 < trigger:
        return
    # An image follow-up can be part of the result batch, not the start of a user turn.
    if (
        model.capabilities.strict_tool_continuation
        and messages
        and (messages[-1].role == "tool" or is_media_follow_up(messages[-1]))
    ):
        return
    if _has_context_gauge_since_summary(messages):
        return
    text = (
        f"Context passed half of the auto-compaction trigger (~{request_size.tokens:,} / {trigger:,} tokens, "
        f"{request_size.tokens / trigger:.0%}; limit {limit:,}; prompt cache was {_cache_label(request_size.cache)} here). "
        "Call compact_context(focus=...) at a natural subtask boundary or before a long wait "
        "if older detail is no longer needed."
    )
    notice = runtime_enrichment_message(key=_GAUGE_KEY, text=text, event="notice")
    if request_size.tokens + count(model.token_counter, notice.get_content_string(), upper_bound=True) <= trigger:
        messages.append(notice)


def _has_context_gauge_since_summary(messages: Sequence[Message]) -> bool:
    for message in reversed(messages):
        if is_compaction_summary(message):
            break
        if message.meta.runtime_event == "notice" and f'key="{_GAUGE_KEY}"' in message.get_content_string():
            return True
    return False


def _cache_label(cache: PromptCacheState) -> str:
    if not cache.is_warm or cache.policy is None:
        return cache.status.value
    policy = cache.policy
    if not policy.fixed_ttl:
        return "warm (elastic; may evict during waits)"
    # A fixed policy's warm and cold bounds bracket its nominal TTL symmetrically.
    seconds = (policy.warm_ttl_seconds + policy.cold_ttl_seconds) / 2
    ttl = f"{seconds / 60:g}m" if seconds >= 60 else f"{seconds:g}s"
    return f"warm ({ttl} TTL)"
