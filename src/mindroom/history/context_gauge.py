"""Append a point-in-time context budget notice once per compaction cycle."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.history.replay import scope_visible_runs
from mindroom.history.summary_message import is_compaction_summary, is_scope_summary
from mindroom.hooks.enrichment import runtime_enrichment_message
from mindroom.llm.messages import is_media_follow_up
from mindroom.native_compaction import checkpoint_items, native_replay
from mindroom.token_counting.counts import count

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.history.request_size import RequestSize
    from mindroom.llm.messages import Message
    from mindroom.llm.prompt_cache import PromptCacheState
    from mindroom.llm.provider import ModelProvider, ModelRequest
    from mindroom.session_storage.types import ConversationSession

__all__ = ["context_gauge"]

_GAUGE_KEY = "context_budget"


def context_gauge(
    request: ModelRequest,
    request_size: RequestSize,
    model: ModelProvider,
    *,
    warn_trigger: int,
    fold_trigger: int,
    limit: int | None,
    session: ConversationSession | None,
) -> Message | None:
    """Return an append-only notice once the effective replay crosses halfway, if the notice fits."""
    tokens = request_size.tokens
    if limit is None or warn_trigger <= 0 or tokens * 2 < warn_trigger:
        return None
    messages = request.messages
    # An image follow-up can be part of the result batch, not the start of a user turn.
    if (
        model.capabilities.strict_tool_continuation
        and messages
        and (messages[-1].role == "tool" or is_media_follow_up(messages[-1]))
    ):
        return None
    checkpoint = None
    if (native := request.native_compaction) is not None and not request.strip_encrypted_replay:
        replay = native_replay(messages, native.route, reset_scope=model.capabilities.replay_reset_scope)
        if replay.boundary >= 0 and checkpoint_items(candidate := messages[replay.boundary], replay.route):
            checkpoint = candidate
        messages = replay.messages
    if _has_context_gauge_since_summary(messages, session, checkpoint=checkpoint):
        return None
    level = "the" if tokens >= warn_trigger else "half of the"
    text = (
        f"Context reached {level} auto-compaction trigger (~{tokens:,} / {warn_trigger:,} tokens; "
        f"limit {limit:,}; prompt cache was {_cache_label(request_size.cache)} here). "
        "Call compact_context(focus=...) at a natural subtask boundary or before a long wait "
        "if older detail is no longer needed."
    )
    notice = runtime_enrichment_message(key=_GAUGE_KEY, text=text, event="notice")
    if tokens + count(model.token_counter, notice.get_content_string(), upper_bound=True) > fold_trigger:
        return None
    return notice


def _has_context_gauge_since_summary(
    messages: Sequence[Message],
    session: ConversationSession | None,
    *,
    checkpoint: Message | None,
) -> bool:
    boundary = checkpoint
    for message in reversed(messages):
        if is_compaction_summary(message):
            # The scope summary is rebuilt for each request. The loaded runs already follow that fold.
            boundary = None if is_scope_summary(message) else message
            break
        if _is_context_gauge(message):
            return True
    if session is None or (boundary is not None and not boundary.from_history):
        return False
    # Replay limits can omit the notice entirely. Inspect the loaded scope only for suppression, never for replay.
    for run in reversed(scope_visible_runs(session)):
        for message in reversed(run.messages):
            if is_compaction_summary(message) or (boundary is not None and message.id == boundary.id):
                return False
            if _is_context_gauge(message):
                return True
    return False


def _is_context_gauge(message: Message) -> bool:
    return message.meta.runtime_event == "notice" and f'key="{_GAUGE_KEY}"' in message.get_content_string()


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
