"""Fall back across a configured chain of model providers when a provider cannot serve a request right now.

The chain wraps the full request pipeline of each model, so every model keeps its own retries, media fallback,
idle limit, and request log. A failure after the caller received output or a hosted tool committed is final, as is
any failure another model would repeat (invalid request, context-window overflow, enterprise DLP, cancellation).
A failure that names when its limit resets moves that route to the end of the chain until then; an uncommitted
``ProviderUnavailable`` failure without a reset hint cools that route down for a short default window unless the
model's output was caught repeating; that failure need not affect the next request.
A safeguard refusal never starts a cooldown. Within the same model loop, later requests prefer routes that have
not refused, while keeping routes that have refused available as a last resort within their cooldown tier.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, Protocol

from mindroom.ai_policy import AIPolicyError
from mindroom.llm.errors import (
    PROVIDER_LOGIN_REQUIRED,
    QUOTA_EXHAUSTED,
    SAFEGUARD_REFUSAL,
    STREAM_DEGENERATE,
    AuthenticationFailed,
    CodexIncludedUsageExhausted,
    ContextWindowExceeded,
    ModelSafeguardRefusal,
    ProviderError,
    ProviderUnavailable,
    RateLimited,
    RequiredInputUnavailableError,
    fails_over,
)
from mindroom.llm.messages import Message
from mindroom.llm.provider import (
    DeferredTools,
    ModelSelected,
    PaidOverflowHistory,
    ReasoningDelta,
    ReasoningReset,
    ReportedUsage,
    StreamProgress,
    StructuredOutput,
    TextDelta,
    ToolCallReady,
    TurnCompleted,
    UsageReported,
    json_output_prompt,
)
from mindroom.logging_config import get_logger
from mindroom.redaction import redact_sensitive_text
from mindroom.tool_system.context_bound_streams import closing_async_stream

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Sequence
    from collections.abc import Set as AbstractSet
    from typing import Any

    from mindroom.llm.provider import ModelProvider, ModelRequest, StreamEvent

__all__ = ["ChainModel", "FallbackEligibility", "clear_cooldowns_for_scope", "fallback_stream"]

logger = get_logger(__name__)

# When each route/account fingerprint may be tried again, on the ``time.monotonic`` clock.
_COOLDOWN_UNTIL: dict[str, float] = {}
_UNAVAILABLE_COOLDOWN_SECONDS = 120.0


@dataclass(frozen=True, slots=True)
class ChainModel:
    """A model eligible on the selected route, built lazily with a per-account cooldown key."""

    name: str
    context_window: int | None
    build: Callable[[], ModelProvider]
    cooldown_key: str


class _PaidDispatchDeniedError(RuntimeError):
    """A previously eligible paid fallback can no longer dispatch."""


class FallbackEligibility(Protocol):
    """Check a route at chain entry or with its final usage request at dispatch."""

    def __call__(self, model_name: str, /, *, usage_requested: bool = True) -> bool:
        """Return whether the fallback route is currently eligible."""
        ...


def _guard_paid_dispatch(
    request: ModelRequest,
    model_name: str,
    allowed: FallbackEligibility,
) -> ModelRequest:
    async def on_send(body: Mapping[str, Any]) -> None:
        # Both APIs need to stream; Chat Completions (`messages`) must also ask for the usage chunk.
        options = body.get("stream_options")
        usage_requested = body.get("stream") is True and (
            "messages" not in body or (isinstance(options, Mapping) and options.get("include_usage") is True)
        )
        if not allowed(model_name, usage_requested=usage_requested):
            raise _PaidDispatchDeniedError
        await request.on_send(body)

    return replace(request, on_send=on_send)


def _follows_fallback(messages: Sequence[Message]) -> bool:
    """Return whether the latest assistant message in ``messages`` was answered by a fallback model."""
    for message in reversed(messages):
        if message.role == "assistant":
            return message.meta.fallback_model is not None
    return False


def _primary_request(request: ModelRequest) -> ModelRequest:
    """Return ``request`` for the primary model, making continuation portable when following a fallback turn.

    Keeps the primary's own ``native_compaction`` checkpoint intact: foreign Responses IDs and encrypted items are
    already rejected per message via ``meta.fallback_model``.
    """
    if _follows_fallback(request.messages):
        return replace(request, portable_replay=True, refused_routes=None)
    return replace(request, refused_routes=None) if request.refused_routes is not None else request


def _fallback_request(request: ModelRequest, *, model_name: str) -> ModelRequest:
    """Return ``request`` without the state only the first model's route can replay."""
    # A lazy fallback may require strict continuation. Durable peer input still follows the normal fit rules.
    if (
        request.optional_tail_id is not None
        and not request.requires_optional_tail
        and any(message.id == request.optional_tail_id and message.ephemeral for message in reversed(request.messages))
    ):
        request = request.without_optional_tail()
    return replace(
        request,
        native_compaction=None,
        portable_replay=True,
        strip_encrypted_replay=True,
        fallback_model=model_name,
        refused_routes=None,
        retry_budget=None,
        paid_overflow_history=None,
        prompt_hold=None,
        prompt_hold_pin=None,
    )


def _with_structured_output_prompt(
    request: ModelRequest,
    *,
    from_mode: StructuredOutput,
    to_mode: StructuredOutput,
) -> ModelRequest:
    """Adjust the JSON-mode schema instruction when switching between JSON-mode and schema-enforcing routes."""
    if request.output_schema is None or (from_mode == "json_mode") == (to_mode == "json_mode"):
        return request
    prompt = json_output_prompt(request.output_schema)
    messages = list(request.messages)
    if to_mode == "json_mode":
        if messages and messages[0].role == "system" and isinstance(messages[0].content, str):
            existing = messages[0].content
            messages[0] = replace(messages[0], content=f"{existing}\n\n{prompt}" if existing else prompt)
        else:
            messages.insert(0, Message(role="system", content=prompt))
    elif messages and messages[0].role == "system" and isinstance(messages[0].content, str):
        existing = messages[0].content
        if existing == prompt:
            messages.pop(0)
        elif existing.endswith(f"\n\n{prompt}"):
            messages[0] = replace(messages[0], content=existing.removesuffix(f"\n\n{prompt}"))
    return replace(request, messages=tuple(messages))


def _remember_reset(key: str, error: ProviderError, *, committed: bool = False) -> None:
    if _is_refusal(error):
        return
    if (hint := error.retry_after_seconds) is not None and hint > 0:
        cooldown_seconds = hint
    elif not committed and isinstance(error, ProviderUnavailable) and error.code != STREAM_DEGENERATE:
        cooldown_seconds = _UNAVAILABLE_COOLDOWN_SECONDS
    else:
        return
    until = time.monotonic() + cooldown_seconds
    _COOLDOWN_UNTIL[key] = max(_COOLDOWN_UNTIL.get(key, 0.0), until)


def clear_cooldowns_for_scope(scope_suffix: str) -> None:
    """Forget cooldowns for the account whose credentials changed."""
    for key in tuple(_COOLDOWN_UNTIL):
        if key.endswith(scope_suffix):
            _COOLDOWN_UNTIL.pop(key, None)


def _clear_cooldown(key: str, seen_until: float | None) -> None:
    if _COOLDOWN_UNTIL.get(key) == seen_until:
        _COOLDOWN_UNTIL.pop(key, None)


def _log_fallback(failure: tuple[str, ProviderError] | None, *, to_model: str) -> None:
    if failure is None:
        return
    from_model, error = failure
    logger.warning(
        "model_fallback_used",
        from_model=from_model,
        to_model=to_model,
        error_type=type(error).__name__,
        error_code=error.code,
        provider_code=redact_sensitive_text(error.provider_code, max_length=120) if error.provider_code else None,
        status_code=error.status_code,
        provider=error.provider,
        error=redact_sensitive_text(str(error), max_length=500),
    )


def _fits(provider: ModelProvider, request: ModelRequest, context_window: int | None) -> bool:
    return context_window is None or provider.request_tokens(request) <= context_window


async def _sendable(
    member: ChainModel,
    request: ModelRequest,
    *,
    primary_structured_output: StructuredOutput,
) -> tuple[ModelProvider, ModelRequest] | Literal["context_window"] | None:
    """Return a fallback's provider and compatible request, or None when it cannot take the request.

    A fallback that cannot be built or sized, such as one whose SDK is missing, is skipped like one the request does
    not fit, so the chain goes on and the last provider failure stays the one reported.
    """
    try:
        provider = await asyncio.to_thread(member.build)
        sent = _fallback_request(request, model_name=member.name)
        if (
            sent.deferred_tools.names
            and not sent.deferred_tools.portable
            and not provider.capabilities.native_tool_search
        ):
            sent = replace(sent, deferred_tools=DeferredTools())
        sent = _with_structured_output_prompt(
            sent,
            from_mode=primary_structured_output,
            to_mode=provider.capabilities.structured_output,
        )
        fits = await asyncio.to_thread(_fits, provider, sent, member.context_window)
        if not fits and sent.optional_tail_id is not None and not sent.requires_optional_tail:
            sent = sent.without_optional_tail()
            fits = await asyncio.to_thread(_fits, provider, sent, member.context_window)
    except Exception as error:
        logger.warning(
            "model_fallback_skipped",
            model=member.name,
            reason="unavailable",
            error_type=type(error).__name__,
            error=redact_sensitive_text(str(error), max_length=500),
        )
        return None
    if not fits:
        logger.warning("model_fallback_skipped", model=member.name, reason="context_window")
        return "context_window"
    return provider, sent


def _check_terminal_context_rejection(event: TurnCompleted, provider: ModelProvider, usage: ReportedUsage) -> None:
    """Handle an empty provider context stop like a raised context error, retaining the attempt's usage."""
    message = event.message
    if not event.context_window_exceeded or message.get_content_string().strip() or message.tool_calls:
        return
    if message.metrics.reported and (usage.pending is not None or usage.settled is None):
        usage.observe(UsageReported(message.metrics, final=False))
    msg = "Model stopped with model_context_window_exceeded before completing the response"
    raise ContextWindowExceeded(msg, provider=provider.identity.provider, provider_code=event.raw_stop_reason)


def _fallback_turn(event: TurnCompleted, model_name: str, *, omitted_optional_tail: bool) -> TurnCompleted:
    event.message.meta = replace(event.message.meta, attempt_rewritten=True, fallback_model=model_name)
    return replace(event, omitted_optional_tail=True) if omitted_optional_tail else event


def _in_turn(
    primary: ChainModel,
    chain: Sequence[ChainModel],
    refused_routes: AbstractSet[str] | None = None,
) -> list[ChainModel]:
    """Keep configured order within each cooldown tier, with loop-local refusals last in that tier."""
    members = [primary, *chain]
    now = time.monotonic()
    cooling_keys = {member.cooldown_key for member in members if _COOLDOWN_UNTIL.get(member.cooldown_key, 0.0) > now}
    demoted_keys = set(refused_routes) if refused_routes else set()
    if cooling_keys:
        cooling = [member.name for member in members if member.cooldown_key in cooling_keys]
        logger.debug("model_fallback_cooldown", model=primary.name, cooling=cooling)
    non_cooling_refusals = demoted_keys - cooling_keys
    refused = [member.name for member in members if member.cooldown_key in non_cooling_refusals]
    if refused:
        logger.debug("model_fallback_sticky_refusal", model=primary.name, refused=refused)
    return sorted(members, key=lambda m: (m.cooldown_key in cooling_keys, m.cooldown_key in demoted_keys))


def _is_refusal(error: ProviderError) -> bool:
    return isinstance(error, ModelSafeguardRefusal) or error.code == SAFEGUARD_REFUSAL


def _may_overflow(history: PaidOverflowHistory, error: ProviderError, *, primary: bool) -> bool:
    if primary:
        return not history.primary_dispatched and isinstance(error, CodexIncludedUsageExhausted)
    # The direct SDK send boundary records all opened streams and uncertain outcomes, including retried attempts.
    return (
        not history.openrouter_blocked
        and error.explicit_rejection
        and (
            (error.status_code in {402, 429} and error.code == QUOTA_EXHAUSTED)
            or (error.status_code == 429 and isinstance(error, RateLimited))
            or (error.status_code == 503 and isinstance(error, ProviderUnavailable))
        )
    )


def _track_codex_send(request: ModelRequest, history: PaidOverflowHistory) -> ModelRequest:
    async def on_send(body: Mapping[str, Any]) -> None:
        history.primary_dispatched = True
        await request.on_send(body)

    return replace(request, on_send=on_send, force_fresh_allowance=True)


async def fallback_stream(  # noqa: C901, PLR0912, PLR0915 - one linear loop over attempts and their stream events
    inner: ModelProvider,
    request: ModelRequest,
    *,
    model_name: str,
    chain: Sequence[ChainModel],
    cooldown_key: str,
    connection: str | None = None,
    allow_fallback: FallbackEligibility | None = None,
    paid_overflow: bool = False,
) -> AsyncIterator[StreamEvent]:
    """Stream ``request`` on ``inner`` (``model_name``), then on eligible ``chain`` members while models fail over.

    With ``transient_retries="caller"`` (such as compaction summaries), retryable errors defer to the caller's retry
    loop. Warm-cache-only and native compaction requests use only the primary, regardless of cooldown or earlier
    refusals. Other requests can carry loop-local refusal memory, demoting routes until they succeed again without
    starting a global cooldown. Fallback turns are marked so later requests never reuse foreign continuation or
    encrypted replay state. A context rejection before output excludes the route for a continuation whose new input
    cannot be omitted. Paid overflow is ordered and never skips a candidate or uses cooldowns or refusal memory.
    """
    if not request.overrides.allow_fallbacks:
        events = inner.stream(_primary_request(request))
        async with closing_async_stream(events):
            async for event in events:
                yield event
        return

    primary = ChainModel(model_name, None, lambda: inner, cooldown_key)
    pinned = request.overrides.warm_cache_only or request.compact_on_demand
    members = (
        [primary]
        if pinned
        else [primary, *chain]
        if paid_overflow
        else _in_turn(primary, chain, request.refused_routes)
    )
    history = request.paid_overflow_history if paid_overflow and not pinned else None
    # A success clears only the cooldown this request saw, not one a concurrent request set since.
    seen = {member.cooldown_key: _COOLDOWN_UNTIL.get(member.cooldown_key) for member in members}
    failure: tuple[str, ProviderError] | None = None
    login_required_provider = None
    excluded_by_size = False
    saw_reasoning = False
    for member in members:
        is_fallback = member is not primary
        if is_fallback and allow_fallback is not None and not allow_fallback(member.name):
            if paid_overflow:
                break
            continue
        target = (
            await _sendable(member, request, primary_structured_output=inner.capabilities.structured_output)
            if is_fallback
            else (inner, _primary_request(request))
        )
        if target is None or target == "context_window":
            excluded_by_size |= target == "context_window"
            if paid_overflow:
                break
            continue
        provider, sent = target
        # Only the first hop of an OpenAI → OpenRouter chain must qualify a second paid send.
        direct_with_broker = paid_overflow and is_fallback and len(chain) > 1 and member is chain[0]
        if paid_overflow and is_fallback and allow_fallback is not None:
            # The route's retries and reissues must not reuse stale eligibility from chain entry.
            sent = _guard_paid_dispatch(sent, member.name, allow_fallback)
        if history is not None:
            if not is_fallback:
                sent = _track_codex_send(sent, history)
            elif direct_with_broker:
                sent = replace(sent, paid_overflow_history=history)
        selected = ModelSelected(
            identity=provider.identity,
            model_name=member.name,
            capabilities=provider.capabilities,
            login_required_provider=login_required_provider if is_fallback else None,
            login_required_connection=connection if is_fallback and login_required_provider is not None else None,
        )
        selection: tuple[StreamEvent, ...] = (ReasoningReset(), selected) if saw_reasoning else (selected,)
        committed_output = committed_tool = False
        usage = ReportedUsage()
        try:
            events = provider.stream(sent)
            async with closing_async_stream(events):
                async for event in events:
                    if selection:
                        _log_fallback(failure, to_model=member.name)
                        for transition in selection:
                            yield transition
                        selection = ()
                        saw_reasoning = False
                    usage.observe(event)
                    if isinstance(event, TextDelta):
                        committed_output |= bool(event.text)
                    elif isinstance(event, StreamProgress):
                        committed_output |= event.commits
                    elif isinstance(event, ToolCallReady):
                        committed_tool = True
                    elif isinstance(event, ReasoningDelta):
                        saw_reasoning |= bool(event.text)
                    if (
                        not pinned
                        and sent.requires_optional_tail
                        and not (committed_output or committed_tool)
                        and isinstance(event, TurnCompleted)
                    ):
                        _check_terminal_context_rejection(event, provider, usage)
                    if not is_fallback or not isinstance(event, TurnCompleted):
                        yield event
                        continue
                    yield _fallback_turn(
                        event,
                        member.name,
                        omitted_optional_tail=request.optional_tail_id is not None and sent.optional_tail_id is None,
                    )
        except _PaidDispatchDeniedError:
            break
        except (AIPolicyError, ProviderError) as error:
            # A fallback denied before its first event never took over from the preceding route.
            if isinstance(error, AIPolicyError) and is_fallback and selection:
                if paid_overflow:
                    break
                continue
            if selection:
                _log_fallback(failure, to_model=member.name)
                for transition in selection:
                    yield transition
                saw_reasoning = False
            if isinstance(error, AIPolicyError):
                raise
            # Local tool calls are only executed once a completed turn accepts them.
            refusal = _is_refusal(error)
            committed = committed_output or (committed_tool and not refusal)
            if isinstance(error, ModelSafeguardRefusal) and error.usage.reported and usage.received is None:
                yield UsageReported(error.usage)
            defer_transient = request.overrides.transient_retries == "caller" and error.retryable
            rejects_required_input = request.requires_optional_tail and isinstance(error, ContextWindowExceeded)
            if paid_overflow:
                can_fail_over = (
                    history is not None
                    and (not is_fallback or direct_with_broker)
                    and request.overrides.transient_retries != "caller"
                    and _may_overflow(history, error, primary=not is_fallback)
                )
            else:
                can_fail_over = not pinned and not defer_transient and (rejects_required_input or fails_over(error))
                if can_fail_over:
                    _remember_reset(member.cooldown_key, error, committed=committed)
            if committed or not can_fail_over:
                raise
            if not paid_overflow and refusal and request.refused_routes is not None:
                request.refused_routes.add(member.cooldown_key)
            excluded_by_size |= rejects_required_input
            failure = (member.name, error)
            if (
                login_required_provider is None
                and isinstance(error, AuthenticationFailed)
                and error.code == PROVIDER_LOGIN_REQUIRED
            ):
                login_required_provider = error.provider
        else:
            if not paid_overflow:
                _clear_cooldown(member.cooldown_key, seen[member.cooldown_key])
                if not pinned and request.refused_routes is not None:
                    request.refused_routes.discard(member.cooldown_key)
            return
        if (report := usage.settle()) is not None:
            yield report
    # The request's own model is never skipped, so a failure ends the chain.
    assert failure is not None
    if request.requires_optional_tail and excluded_by_size:
        msg = "No model route could serve the continuation with its required input."
        raise RequiredInputUnavailableError(msg) from failure[1]
    raise failure[1]
