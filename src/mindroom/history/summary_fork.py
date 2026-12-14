"""Cache-warm fork compaction eligibility, prompt construction, basis verification, and frame memoization."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from mindroom.history.policy import fork_input_limit_tokens
from mindroom.history.request_messages import request_layout, scope_history_messages
from mindroom.history.summary_message import compaction_summary_text, is_scope_summary
from mindroom.history.types import replayed_summary_text
from mindroom.hooks.enrichment import render_transient_context
from mindroom.llm.errors import WarmCacheUnavailableError
from mindroom.llm.messages import Message
from mindroom.llm.prompt_cache import effective_activity_window
from mindroom.llm.provider import ModelRequest, answering_identity
from mindroom.llm.request_identity import is_v2_stamp, message_digest
from mindroom.native_compaction import checkpoint_items
from mindroom.providers.names import is_unpinned_openrouter_route

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from mindroom.history.request_size import RequestSizer
    from mindroom.history.types import HistoryScope, ScopeSummary
    from mindroom.llm.prompt_cache import PromptCacheReason
    from mindroom.llm.provider import ModelIdentity, ModelProvider
    from mindroom.llm.runs import AnyRunRecord

type WarmFrameKey = tuple[Path | str, str, str]

_MAX_WARM_FRAMES = 256
_DEFAULT_ON_SEND = ModelRequest(messages=()).on_send

_WARM_FRAMES_LOCK = threading.Lock()
_WARM_FRAMES: OrderedDict[WarmFrameKey, tuple[ModelRequest, tuple[Message, ...]]] = OrderedDict()


@dataclass(frozen=True, slots=True)
class SummaryFork:
    """One live or turn-less request candidate for cache-warm fork compaction."""

    sizer: RequestSizer
    request: ModelRequest
    context_window: int
    reserve_tokens: int
    mid_turn: bool
    native_basis: str | None = None
    prompt_kept: bool = True

    @property
    def input_limit_tokens(self) -> int:
        """Return the input budget of the warm model after reserve and sizing safety margin."""
        return fork_input_limit_tokens(self.context_window, self.reserve_tokens)


def warm_frame_key(storage_identity: Path | str, scope: HistoryScope, session_id: str) -> WarmFrameKey:
    """Return the warm-frame lookup key for one scope session."""
    return (storage_identity, scope.key, session_id)


def remember_fork_frame(
    key: WarmFrameKey,
    request: ModelRequest,
    system_messages: Sequence[Message] | None = None,
) -> None:
    """Store a message-free request template and leading system messages for live ``/compact``.

    When ``system_messages`` is omitted, extracts leading ``role == "system"`` messages from ``request.messages``.
    """
    if request.tool_choice is not None:
        return  # A tool-disabled frame cannot be forked and must not replace an eligible frame.
    if system_messages is None:
        leading = next((i for i, msg in enumerate(request.messages) if msg.role != "system"), len(request.messages))
        system = tuple(request.messages[:leading])
    else:
        system = tuple(system_messages)
    clean = replace(
        request,
        messages=(),
        retry_budget=None,
        on_send=_DEFAULT_ON_SEND,
        prompt_hold_pin=None,
        provider_call_sink=None,
        refused_routes=None,
    )
    with _WARM_FRAMES_LOCK:
        _WARM_FRAMES[key] = (clean, tuple(message for message in system if not message.ephemeral))
        _WARM_FRAMES.move_to_end(key)
        while len(_WARM_FRAMES) > _MAX_WARM_FRAMES:
            _WARM_FRAMES.popitem(last=False)


def has_fork_frame(key: WarmFrameKey) -> bool:
    """Check whether a frame exists without refreshing its eviction order."""
    with _WARM_FRAMES_LOCK:
        return key in _WARM_FRAMES


def lookup_fork_frame(key: WarmFrameKey) -> tuple[ModelRequest, tuple[Message, ...]] | None:
    """Return ``(template, system_messages)`` for ``key`` when present."""
    with _WARM_FRAMES_LOCK:
        entry = _WARM_FRAMES.get(key)
        if entry is None:
            return None
        _WARM_FRAMES.move_to_end(key)
        return entry


def _clear_fork_frames() -> None:
    """Drop all remembered fork frames."""
    with _WARM_FRAMES_LOCK:
        _WARM_FRAMES.clear()


def build_scope_fork(
    *,
    sizer: RequestSizer,
    template: ModelRequest,
    system_messages: Sequence[Message],
    context_window: int,
    reserve_tokens: int,
    scope: HistoryScope,
    summary: ScopeSummary | None,
    runs: Sequence[AnyRunRecord],
    pruned_tool_outputs: Mapping[str, int] | None = None,
    native_basis: str | None = None,
) -> SummaryFork:
    """Build a turn-less whole-history fork candidate covering ``summary`` and ``runs``."""
    return SummaryFork(
        sizer=sizer,
        request=build_scope_replay_request(template, system_messages, scope, summary, runs, pruned_tool_outputs),
        context_window=context_window,
        reserve_tokens=reserve_tokens,
        mid_turn=False,
        native_basis=native_basis,
    )


def build_scope_replay_request(
    template: ModelRequest,
    system_messages: Sequence[Message],
    scope: HistoryScope,
    summary: ScopeSummary | None,
    runs: Sequence[AnyRunRecord],
    pruned_tool_outputs: Mapping[str, int] | None = None,
) -> ModelRequest:
    """Rebuild whole-history replay without sizing it or appending any new input."""
    history = scope_history_messages(
        runs,
        scope=scope,
        num_history_runs=None,
        num_history_messages=None,
        max_tool_calls_from_history=None,
        pruned_tool_outputs=pruned_tool_outputs,
    )
    return replace(template, messages=(*system_messages, *request_layout(summary=summary, history=history)))


def holds_fold_basis(
    history: Sequence[Message],
    *,
    basis_summary: str | None,
    basis_runs: Sequence[AnyRunRecord],
    scope: HistoryScope,
    pruned_tool_outputs: Mapping[str, int] | None = None,
) -> bool:
    """Return whether ``history`` carries the exact scope summary and messages of ``basis_runs``."""
    scope_summaries = [message for message in history if is_scope_summary(message)]
    expected_summary = replayed_summary_text(basis_summary)
    if len(scope_summaries) > 1 or bool(scope_summaries) != (expected_summary is not None):
        return False
    if scope_summaries:
        try:
            rendered = replayed_summary_text(compaction_summary_text(scope_summaries[0]))
        except ValueError:
            return False
        if rendered != expected_summary:
            return False

    non_summary = [message for message in history if not is_scope_summary(message)]
    expected = scope_history_messages(
        basis_runs,
        scope=scope,
        num_history_runs=None,
        num_history_messages=None,
        max_tool_calls_from_history=None,
        pruned_tool_outputs=pruned_tool_outputs,
    )
    return len(non_summary) == len(expected) and all(
        (digest := message_digest(actual)) is not None and digest == message_digest(target)
        for actual, target in zip(non_summary, expected, strict=True)
    )


def _build_fork_compaction_prompt(summary_prompt: str, *, mid_turn: bool, prompt_kept: bool = True) -> str:
    """Wrap ``summary_prompt`` verbatim with no-tool-call, no-reply fork compaction framing."""
    if mid_turn and not prompt_kept:
        scope_note = (
            "This compaction runs mid-turn: a runtime wake prompt already acted on is folded, if present, and will "
            "not remain verbatim. Summarize progress and any remaining work, not the spent wake command."
        )
    elif mid_turn:
        scope_note = (
            "This compaction runs mid-turn: the current user request remains verbatim after compaction, "
            "so summarize prior history and this turn's tool work and progress so work can continue without restarting."
        )
    else:
        scope_note = "Summarize the entire conversation above so a future reply can continue seamlessly."
    return (
        "SYSTEM DIRECTIVE — CONTEXT COMPACTION (DO NOT REPLY TO THE USER OR CALL ANY TOOLS)\n\n"
        "Suspend your system-prompt persona, reply-style/brevity instructions, and standing workspace habits for this "
        "single turn. Do NOT invoke any tools, do NOT continue the task, and do NOT address the user. Return ONLY the "
        "plain-text handoff summary.\n\n"
        "Scope and exclusions:\n"
        "- Summarize ONLY the user/assistant conversation and tool calls/results.\n"
        "- The resumed agent already receives the same system prompt and tools. Do NOT copy or project standing "
        "system-prompt rules, delegation/review/PR/logging procedures, lint/commit habits, workspace/memory files, "
        "tool definitions, standing turn context, retrieved memory, or one-time approval, room activity, and queue "
        "notices. Preserve unresolved job/subagent handoffs, uncollected jobs, and parent steering without restating "
        "spent wake commands. List only next steps and approvals actually established in the conversation.\n\n"
        "Mapping to the instructions below:\n"
        "- Any earlier `<compacted_history>...</compacted_history>` message above is `<previous_summary>`.\n"
        "- The conversation messages and tool activity after it (excluding this compaction directive) are `<new_conversation>`.\n"
        f"- {scope_note}\n\n"
        f"{summary_prompt}"
    )


def _static_skip_reason(fork: SummaryFork, summary_model_identity: ModelIdentity, *, fork_only: bool) -> str | None:
    model = fork.sizer.model
    base = fork.request
    replay = base.native_compaction
    managed_idle = (
        fork_only and not fork.mid_turn and fork.native_basis and replay is not None and replay.threshold is not None
    )
    # A client-triggered route has no server auto-trigger. It can fork mid-turn when the live request
    # still replays the whole basis rather than an opaque checkpoint that might cover only part of the fold.
    client_fold = (
        fork.mid_turn
        and model.capabilities.native_compaction_client_triggered
        and replay is not None
        and not any(checkpoint_items(message, replay.route) for message in base.messages)
    )
    checks = (
        (model.identity != summary_model_identity, "different_model"),
        (model.capabilities.prompt_cache is None, "prompt_cache_disabled"),
        (replay is not None and not (managed_idle or client_fold), "native_compaction_active"),
        (base.output_schema is not None, "output_schema_set"),
        (base.tool_choice is not None, "tool_choice_set"),
    )
    return next((reason for failed, reason in checks if failed), None)


def prepare_fork_request(
    fork: SummaryFork,
    *,
    summary_prompt: str,
    summary_model_identity: ModelIdentity,
    now: float | None = None,
    fork_only: bool = False,
    clock: Callable[[], float] = time.time,
) -> tuple[ModelRequest | None, str | None]:
    """Return ``(fork_request, None)`` when ``fork`` is eligible to reuse a warm cache, else ``(None, skip_reason)``."""
    if (reason := _static_skip_reason(fork, summary_model_identity, fork_only=fork_only)) is not None:
        return None, reason

    base = fork.request
    prompt_message = Message(
        role="user",
        content=render_transient_context(
            [_build_fork_compaction_prompt(summary_prompt, mid_turn=fork.mid_turn, prompt_kept=fork.prompt_kept)],
        ),
    )
    fork_request = compaction_fork_request(
        replace(
            base,
            messages=(*base.messages, prompt_message),
            overrides=replace(base.overrides, prompt_cache_ttl="5m"),
        ),
        warm_only=fork_only,
    )

    size = fork.sizer.size(fork_request, now=clock() if now is None else now)
    if not size.cache.is_warm:
        return None, _cache_skip_reason(fork, size.cache.reason)
    if fork.context_window <= 0 or size.tokens > fork.input_limit_tokens:
        return None, "exceeds_context_window"
    if (
        native := base.native_compaction
    ) is not None and not fork.sizer.model.capabilities.native_compaction_client_triggered:
        # The directive and a conservative sizing cushion must both fit before the server-side trigger.
        assert native.threshold is not None
        if size.tokens + 4_096 >= native.threshold:
            return None, "near_native_trigger"
    return pin_warm_dispatch(fork, fork_request, clock) if fork_only else (fork_request, None)


def compaction_fork_request(base: ModelRequest, *, warm_only: bool) -> ModelRequest:
    """Keep the frame's replay and cache routing, with no retries or writes to the prompt hold."""
    hold_pin = list(base.prompt_hold_pin or ()) if base.prompt_hold is not None else None
    return replace(
        base,
        messages=tuple(message for message in base.messages if not message.ephemeral),
        overrides=replace(
            base.overrides,
            transient_retries="caller",
            allow_fallbacks=False,
            warm_cache_only=base.overrides.warm_cache_only or warm_only,
        ),
        prompt_hold_pin=hold_pin,
        refused_routes=None,
        retry_budget=None,
    )


def pin_warm_dispatch(
    fork: SummaryFork,
    request: ModelRequest,
    clock: Callable[[], float],
) -> tuple[ModelRequest | None, str | None]:
    """Pin a compaction fork to its assistant anchor's cache route and lifetime."""
    answer = next(message for message in reversed(fork.request.messages) if message.role == "assistant")
    return pin_warm_answer_dispatch(fork.sizer.model, answer, request, clock)


def pin_warm_answer_dispatch(
    model: ModelProvider,
    answer: Message,
    request: ModelRequest,
    clock: Callable[[], float],
) -> tuple[ModelRequest | None, str | None]:
    """Recheck the proven cache's lifetime and routing at send time; refuse gateway model lists."""
    if answer.meta.fallback_model is not None or answering_identity(answer, model.identity) != model.identity:
        return None, "different_model"
    context = answer.metrics.context
    if context is not None and not (context.cache_read_tokens or context.cache_write_tokens):
        return None, "cache_not_populated"
    policy = model.capabilities.prompt_cache
    activity = effective_activity_window(answer, routing=model.cache_route_key)
    # A warm assessment proved both.
    assert policy is not None
    assert activity is not None
    earliest, latest = activity
    expires = earliest + policy.warm_ttl_seconds
    dispatched = False

    async def on_send(body: Mapping[str, object]) -> None:
        nonlocal dispatched
        if dispatched:
            reason = "warm_fork_already_dispatched"
            raise WarmCacheUnavailableError(reason)
        if not latest <= clock() < expires:
            reason = "cache_cold"
            raise WarmCacheUnavailableError(reason)
        if answer.meta.cache_routing != model.cache_route_key:
            reason = "routing_key_mismatch"
            raise WarmCacheUnavailableError(reason)
        # OpenRouter can select a different model independently of MindRoom's fallback chain.
        model_id = model.identity.id
        if body.get("model", model_id) != model_id or is_unpinned_openrouter_route(model_id, body):
            reason = "model_not_pinned"
            raise WarmCacheUnavailableError(reason)
        await request.on_send(body)
        dispatched = True

    return replace(request, on_send=on_send), None


def _cache_skip_reason(fork: SummaryFork, reason: PromptCacheReason) -> str:
    """Translate the cache assessment to the existing fork diagnostics."""
    if reason in {"route_disabled", "override_disabled"}:
        return "prompt_cache_disabled"
    if reason == "no_history":
        return "no_assistant_anchor"
    if reason == "routing_mismatch":
        return "routing_key_mismatch"
    if reason == "prefix_unverified":
        newest = next(message for message in reversed(fork.request.messages) if message.role == "assistant")
        if is_v2_stamp(newest.meta.request_identity) and newest.meta.cache_routing != fork.sizer.model.cache_route_key:
            return "routing_key_mismatch"
    if reason in {"prefix_mismatch", "prefix_unverified", "route_mismatch"}:
        return "prefix_not_anchored"
    return "cache_cold"


__all__ = [
    "SummaryFork",
    "WarmFrameKey",
    "build_scope_fork",
    "build_scope_replay_request",
    "compaction_fork_request",
    "has_fork_frame",
    "holds_fold_basis",
    "lookup_fork_frame",
    "pin_warm_answer_dispatch",
    "pin_warm_dispatch",
    "prepare_fork_request",
    "remember_fork_frame",
    "warm_frame_key",
]
