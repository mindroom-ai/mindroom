"""Cache-warm fork compaction eligibility and prompt construction."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from mindroom.history.policy import fork_input_limit_tokens
from mindroom.history.request_messages import request_layout, scope_history_messages
from mindroom.llm.errors import WarmCacheUnavailableError
from mindroom.llm.messages import Message, render_transient_context
from mindroom.llm.prompt_cache import prompt_activity_window
from mindroom.llm.provider import ModelRequest, answering_identity
from mindroom.llm.request_identity import is_v2_stamp
from mindroom.providers.names import is_unpinned_openrouter_route
from mindroom.tool_system.context_scope import turn_disallows_tools

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from mindroom.history.request_size import RequestSizer
    from mindroom.history.types import HistoryScope, ScopeSummary
    from mindroom.llm.prompt_cache import PromptCacheReason
    from mindroom.llm.provider import ModelIdentity
    from mindroom.llm.runs import AnyRunRecord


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
    history = scope_history_messages(runs, scope=scope, pruned_tool_outputs=pruned_tool_outputs)
    messages = (*system_messages, *request_layout(summary=summary, history=history))
    return SummaryFork(
        sizer=sizer,
        request=replace(template, messages=messages),
        context_window=context_window,
        reserve_tokens=reserve_tokens,
        mid_turn=False,
        native_basis=native_basis,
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
        "This is context compaction, not a request to stop or hand over your work: the work continues from this "
        "summary.\n\n"
        "For this single message, suspend your system-prompt persona, reply-style/brevity instructions, and standing "
        "workspace habits. Do NOT invoke any tools, do NOT continue the work in this message, and do NOT address the "
        "user. Return ONLY the plain-text summary.\n\n"
        "Scope and exclusions:\n"
        "- Summarize ONLY the user/assistant conversation and tool calls/results.\n"
        "- The resumed agent receives its system prompt and tools separately. Do NOT copy or project standing "
        "system-prompt rules, delegation/review/PR/logging procedures, lint/commit habits, workspace/memory files, "
        "tool definitions, standing turn context, retrieved memory, or one-time approval, room activity, and queue "
        "notices. Goal instructions, goal authority, and continuation reminders are temporary: do not copy them. "
        "Preserve unresolved job/subagent handoffs, uncollected jobs, and parent steering without restating "
        "spent wake commands. List only next steps and approvals actually established in the conversation.\n\n"
        "Mapping to the instructions below:\n"
        "- Any earlier `<compacted_history>...</compacted_history>` message above is `<previous_summary>`.\n"
        "- The conversation messages and tool activity after it (excluding this compaction directive) are `<new_conversation>`.\n"
        f"- {scope_note}\n\n"
        f"{summary_prompt}"
    )


def _static_skip_reason(fork: SummaryFork, summary_model_identity: ModelIdentity) -> str | None:
    model = fork.sizer.model
    base = fork.request
    caps = model.capabilities
    checks = (
        (model.identity != summary_model_identity, "different_model"),
        (caps.prompt_cache is None, "prompt_cache_disabled"),
        (turn_disallows_tools(), "tools_disallowed"),  # Dispatch would strip tools after the prefix check.
        (caps.authored_native_compaction, "authored_native_trigger"),
        (base.native_compaction is not None and not fork.native_basis, "native_basis_unproven"),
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
    if (reason := _static_skip_reason(fork, summary_model_identity)) is not None:
        return None, reason

    base = fork.request
    caps = fork.sizer.model.capabilities
    assert caps.prompt_cache is not None  # _static_skip_reason checks this.
    warm_only = fork_only or caps.prompt_cache.live_session_only or base.fallback_model is not None
    native = base.native_compaction
    if native is not None and caps.native_compaction_trigger_optional:
        native = replace(native, threshold=None)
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
            native_compaction=native,
            overrides=replace(base.overrides, prompt_cache_ttl="5m"),
        ),
        warm_only=warm_only,
    )

    size = fork.sizer.size(fork_request, now=clock() if now is None else now)
    if not size.cache.is_warm:
        return None, _cache_skip_reason(fork, size.cache.reason)
    if fork.context_window <= 0 or size.tokens > fork.input_limit_tokens:
        return None, "exceeds_context_window"
    # The directive and a conservative sizing cushion must both fit before a retained server-side trigger.
    if (
        native is not None
        and native.threshold is not None
        and not caps.native_compaction_client_triggered
        and size.tokens + 4_096 >= native.threshold
    ):
        return None, "near_native_trigger"
    return pin_warm_dispatch(fork, fork_request, clock) if warm_only else (fork_request, None)


def compaction_fork_request(base: ModelRequest, *, warm_only: bool, on_demand: bool = False) -> ModelRequest:
    """Keep the frame's replay and cache routing, with no retries or writes to the prompt hold."""
    on_demand = on_demand or base.compact_on_demand
    hold_pin = list(base.prompt_hold_pin or ()) if base.prompt_hold is not None else None
    # Temporary input already seen by the model belongs to the cached prefix, not to the summary.
    newest_answer = (
        -1
        if on_demand
        else next((i for i in range(len(base.messages) - 1, -1, -1) if base.messages[i].role == "assistant"), -1)
    )
    return replace(
        base,
        messages=tuple(msg for i, msg in enumerate(base.messages) if not msg.ephemeral or i < newest_answer),
        compact_on_demand=on_demand,
        overrides=replace(
            base.overrides,
            transient_retries="caller",
            allow_fallbacks=False,
            warm_cache_only=base.overrides.warm_cache_only or warm_only,
        ),
        prompt_hold_pin=hold_pin,
        refused_routes=None,
        _request_digest_memo=None,
        rejected_inline_files=None,
        _reject_client_video_calls=True,
        retry_budget=None,
    )


def pin_warm_dispatch(
    fork: SummaryFork,
    request: ModelRequest,
    clock: Callable[[], float],
) -> tuple[ModelRequest | None, str | None]:
    """Recheck the proven cache's lifetime and routing at send time; refuse gateway model lists."""
    model = fork.sizer.model
    answer = next(message for message in reversed(fork.request.messages) if message.role == "assistant")
    if (
        answer.meta.fallback_model != request.fallback_model
        or answering_identity(answer, model.identity) != model.identity
    ):
        return None, "different_model"
    # Aggregate counts cannot size the context, but zero cache activity still rules out a warm fork.
    usage = answer.metrics
    cache = usage.tokens if usage.context_unavailable else usage.context
    if cache is not None and not (cache.cache_read_tokens or cache.cache_write_tokens):
        return None, "cache_not_populated"
    policy = model.capabilities.prompt_cache
    activity = prompt_activity_window(answer)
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
    if reason in {"prefix_mismatch", "prefix_unverified", "route_mismatch"}:
        newest = next(message for message in reversed(fork.request.messages) if message.role == "assistant")
        model = fork.sizer.model
        if (
            newest.meta.fallback_model != fork.request.fallback_model
            or answering_identity(newest, model.identity) != model.identity
        ):
            return "route_mismatch"
        if (
            reason == "prefix_unverified"
            and is_v2_stamp(newest.meta.request_identity)
            and newest.meta.cache_routing != model.cache_route_key
        ):
            reason = "routing_mismatch"
    if reason == "routing_mismatch":
        return "routing_key_mismatch"
    return reason if reason in {"prefix_mismatch", "prefix_unverified", "route_mismatch"} else "cache_cold"


__all__ = [
    "SummaryFork",
    "build_scope_fork",
    "compaction_fork_request",
    "pin_warm_dispatch",
    "prepare_fork_request",
]
