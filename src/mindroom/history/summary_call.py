"""One portable summary call and its bounded retry policy.

The summary request goes through the provider pipeline as one call, with every retry below this module and the prompt
cache turned off, and on the Claude routes without the model's authored thinking setting unless the model runs at its
``off`` reasoning level, bounded by the compaction
deadline. This module owns the call's lifecycle, cancellation, complete-output validation,
and the retry decision chunk execution uses.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, Protocol

from mindroom.cancellation import request_task_cancel
from mindroom.history.types import COMPACTION_SUMMARY_RETRY_FLOOR_TOKENS
from mindroom.llm.errors import (
    TRANSPORT_TIMEOUT,
    ContextWindowExceeded,
    ModelSafeguardRefusal,
    ProviderError,
    incomplete_stream_error,
)
from mindroom.llm.messages import Message
from mindroom.llm.provider import (
    ModelIdentity,
    ModelRequest,
    ModelSelected,
    ModelTurn,
    ProviderCallSink,
    RequestOverrides,
    StreamTracker,
    TurnCompleted,
    answering_identity,
)
from mindroom.llm.usage import MessageMetrics
from mindroom.logging_config import get_logger
from mindroom.native_compaction import checkpoint_items, native_checkpoint_id, on_demand_checkpoint_item
from mindroom.providers.names import serving_model_key
from mindroom.timing import timed
from mindroom.tool_system.context_bound_streams import closing_async_stream
from mindroom.tool_system.context_scope import turn_disallows_tools

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mindroom.llm.provider import ModelProvider
    from mindroom.llm.usage import ProviderCall

__all__ = [
    "DEFAULT_SUMMARY_RETRY_POLICY",
    "CompactionForkToolCallError",
    "CompactionSummaryIncompleteError",
    "CompactionSummaryOutputLimitError",
    "SummaryBudgetExceededError",
    "SummaryRetryPolicy",
    "SummaryUsageRecorder",
    "build_summary_request_messages",
    "generate_compaction_summary",
    "is_summary_timeout",
    "request_compaction_summary",
    "request_native_compaction",
]

logger = get_logger(__name__)

_COMPACTION_CANCEL_DRAIN_TIMEOUT_SECONDS = 1.0
# ``SummaryRetryPolicy`` alone retries a failed summary, and a one-off summary never reuses its prefix. Leaving out the
# authored thinking setting keeps a model that thinks only when asked, such as Claude 4.x, from spending the
# output budget the summary needs; a model that thinks by default still thinks. The transport timeout stays the route's
# own, so a shorter authored provider timeout still applies; the summary call's wall deadline bounds every request.
_SUMMARY_OVERRIDES = RequestOverrides(transient_retries="caller", prompt_cache=False, omit_thinking_setting=True)


class SummaryUsageRecorder(Protocol):
    """Record one billed summary entry; the request's attempts accompany only one entry."""

    def __call__(
        self,
        identity: ModelIdentity,
        usage: MessageMetrics,
        /,
        *,
        provider_calls: tuple[ProviderCall, ...] = (),
    ) -> Awaitable[None]:
        """Persist summary usage and its optional attempt detail."""
        ...


class _CompactionSummaryTimeoutError(TimeoutError):
    """The compaction-owned wall deadline expired; independent of provider wording."""


class SummaryBudgetExceededError(RuntimeError):
    """A compaction summary cannot fit its input, output, or replay budget."""


class CompactionSummaryOutputLimitError(SummaryBudgetExceededError):
    """Raised when the summary response reaches the configured output-token cap."""


class CompactionSummaryIncompleteError(RuntimeError):
    """Raised when a provider returns partial text without completing the summary."""


class CompactionForkToolCallError(CompactionSummaryIncompleteError):
    """Raised when a forked compaction call emits tool calls instead of summary text."""


class _CompactionSummaryEmptyResultError(RuntimeError):
    """Raised when the summary model returns a success response with no text."""


_TYPED_SHRINKABLE_ERRORS = (
    _CompactionSummaryEmptyResultError,
    TimeoutError,
    ContextWindowExceeded,
    CompactionSummaryOutputLimitError,
)


def _is_transient(error: Exception) -> bool:
    """Return whether the provider says the same request may succeed later, such as a rate limit or an outage."""
    return isinstance(error, ProviderError) and error.retryable


def is_summary_timeout(error: BaseException) -> bool:
    """Return whether a compaction failure was a timeout: the deadline, or a transport timeout the adapter typed."""
    return isinstance(error, TimeoutError) or (isinstance(error, ProviderError) and error.code == TRANSPORT_TIMEOUT)


@dataclass(frozen=True)
class _SummaryRetryDecision:
    """One policy-owned retry action for the compaction summary caller."""

    budget: int
    kind: Literal["shrink", "same-budget-transient"]


@dataclass(frozen=True)
class SummaryRetryPolicy:
    """Explicit retry policy for failed compaction summary calls.

    Each shrinkable failure divides the actual serialized input size by
    ``shrink_divisor``, clamped to the shared compaction-summary retry floor
    and to the caller's smallest progress-preserving rebuild, while transient
    provider failures wait ``same_input_retry_delay_seconds`` and retry the
    same configured budget.
    Once ``max_attempts`` is reached or no retry applies, the error propagates.
    """

    max_attempts: int = 2
    shrink_divisor: int = 2
    same_input_retry_delay_seconds: float = 1.0

    def should_shrink(self, error: Exception) -> bool:
        """Return whether rebuilding a smaller summary input may resolve the failure."""
        return isinstance(error, _TYPED_SHRINKABLE_ERRORS)

    def retry_budget(
        self,
        *,
        attempt: int,
        budget: int,
        input_tokens: int,
        minimum_progress_input_tokens: int,
        error: Exception,
    ) -> _SummaryRetryDecision | None:
        """Return the next retry action, or None when retries end.

        The decision kind is authoritative so callers cannot independently
        reclassify the error and apply shrink-only safeguards to a same-budget
        transient retry. ``minimum_progress_input_tokens`` is the smallest budget
        at which the caller can rebuild without dropping the prior summary or
        every run; shrink targets clamp there so a granted shrink is issued only
        when it rebuilds to a strictly smaller request with summarizable content.
        """
        if attempt >= self.max_attempts:
            return None
        if self.should_shrink(error):
            smaller_budget = min(
                budget,
                max(
                    COMPACTION_SUMMARY_RETRY_FLOOR_TOKENS,
                    minimum_progress_input_tokens,
                    input_tokens // self.shrink_divisor,
                ),
            )
            if smaller_budget < input_tokens:
                return _SummaryRetryDecision(budget=smaller_budget, kind="shrink")
        if _is_transient(error):
            return _SummaryRetryDecision(budget=budget, kind="same-budget-transient")
        return None


DEFAULT_SUMMARY_RETRY_POLICY = SummaryRetryPolicy()


def build_summary_request_messages(*, summary_prompt: str, summary_input: str) -> list[Message]:
    """Keep summary instructions separate from the serialized conversation."""
    return [
        Message(role="system", content=summary_prompt),
        Message(role="user", content=summary_input),
    ]


def _consume_detached_compaction_request_result(response_task: asyncio.Task[ModelTurn]) -> None:
    """Consume a detached request result so late failures do not surface unhandled."""
    try:
        response_task.result()
    except asyncio.CancelledError:
        pass
    except Exception:
        logger.warning("Detached compaction request raised after caller moved on", exc_info=True)


def _cancel_and_detach(response_task: asyncio.Task[ModelTurn], *, reason: str) -> None:
    """Cancel one provider request without waiting for it, logging a late failure or a request that ignores the cancel."""
    request_task_cancel(response_task)
    response_task.add_done_callback(_consume_detached_compaction_request_result)

    def warn_if_still_running() -> None:
        if not response_task.done():
            logger.warning(
                "Compaction request still running after cancellation grace period",
                reason=reason,
                timeout_seconds=_COMPACTION_CANCEL_DRAIN_TIMEOUT_SECONDS,
            )

    asyncio.get_running_loop().call_later(_COMPACTION_CANCEL_DRAIN_TIMEOUT_SECONDS, warn_if_still_running)


def _summary_usage_entries(
    tracker: StreamTracker,
    *,
    completed: TurnCompleted | None,
    failure: BaseException | None,
) -> list[tuple[ModelIdentity, MessageMetrics]]:
    """Return every billed ``(identity, metrics)`` entry for a summary request."""
    entries = list(tracker.prior_usage)
    if completed is not None:
        entries.append((answering_identity(completed.message, tracker.identity), completed.message.metrics))
    elif tracker.reported.received is not None and tracker.reported.received.reported:
        entries.append((tracker.identity, tracker.reported.received))
    elif isinstance(failure, ModelSafeguardRefusal):
        entries.append(
            (ModelIdentity(id=failure.model_id or tracker.identity.id, provider=failure.provider), failure.usage),
        )
    return [(identity, usage) for identity, usage in entries if usage.reported]


async def _persist_summary_usage(
    active_model: ModelIdentity,
    entries: list[tuple[ModelIdentity, MessageMetrics]],
    calls: tuple[ProviderCall, ...],
    on_usage: SummaryUsageRecorder,
) -> None:
    """Keep all attempts together, without duplicating them across the billed entries."""
    if not entries and calls:
        entries.append((active_model, MessageMetrics()))
    for index, (identity, usage) in enumerate(entries):
        try:
            if index == 0 and calls:
                await on_usage(identity, usage, provider_calls=calls)
            else:
                await on_usage(identity, usage)
        except Exception as error:
            logger.warning("compaction_summary_usage_save_failed", error_type=type(error).__name__, exc_info=True)


async def _request_summary(
    model: ModelProvider,
    request: ModelRequest,
    provider_done: asyncio.Future[None],
    on_usage: SummaryUsageRecorder | None,
    on_model_selected: Callable[[ModelSelected], None] | None,
) -> ModelTurn:
    """Send a summary in its own attempt scope, then persist its attempts and billed usage."""
    tracker = StreamTracker(model.identity)
    completed: TurnCompleted | None = None
    failure: BaseException | None = None
    calls: list[ProviderCall] = []
    request = replace(request, provider_call_sink=ProviderCallSink(record=calls.append))
    try:
        events = model.stream(request)
        async with closing_async_stream(events):
            async for event in events:
                tracker.observe(event)
                if isinstance(event, ModelSelected) and on_model_selected is not None:
                    on_model_selected(event)
                if isinstance(event, TurnCompleted):
                    completed = event
    except (Exception, asyncio.CancelledError) as error:
        failure = error
    finally:
        provider_done.set_result(None)
    if failure is None and completed is None:
        failure = incomplete_stream_error(provider=tracker.identity.provider)
    if on_usage is not None:
        # Cancellation used to bypass billed entries altogether; still keep the attempt detail.
        entries = (
            []
            if isinstance(failure, asyncio.CancelledError)
            else _summary_usage_entries(tracker, completed=completed, failure=failure)
        )
        await _persist_summary_usage(tracker.identity, entries, tuple(calls), on_usage)
    if failure is not None:
        raise failure
    assert completed is not None
    return ModelTurn(message=completed.message, stop_reason=completed.stop_reason, identity=tracker.identity)


@timed("system_prompt_assembly.history_prepare.compaction.summary_model_request")
async def _request_compaction_turn(
    *,
    model: ModelProvider,
    request: ModelRequest,
    timeout_seconds: float,
    on_usage: SummaryUsageRecorder | None,
    on_model_selected: Callable[[ModelSelected], None] | None = None,
) -> ModelTurn:
    """Bound one compaction request and persist usage before the caller validates the result."""
    # Portable summaries build a fresh request, and any fallback may have its own hosted tools.
    if turn_disallows_tools():
        request = request.without_tools()
    provider_done: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    response_task = asyncio.create_task(
        _request_summary(model, request, provider_done, on_usage, on_model_selected),
        name="compaction_summary_request",
    )
    try:
        done, _pending = await asyncio.wait({provider_done}, timeout=timeout_seconds)
        if provider_done not in done:
            _cancel_and_detach(response_task, reason="timeout")
            msg = f"compaction summary timed out after {timeout_seconds}s"
            raise _CompactionSummaryTimeoutError(msg)
        turn = await asyncio.shield(response_task)
    except asyncio.CancelledError:
        _cancel_and_detach(response_task, reason="outer_cancellation")
        raise

    return turn


async def request_native_compaction(
    *,
    model: ModelProvider,
    request: ModelRequest,
    timeout_seconds: float,
    on_usage: SummaryUsageRecorder,
) -> tuple[dict[str, Any], MessageMetrics]:
    """Request one replayable checkpoint and reject incomplete, rewritten, or non-compaction replies."""
    assert request.native_compaction is not None
    turn = await _request_compaction_turn(
        model=model,
        request=request,
        timeout_seconds=timeout_seconds,
        on_usage=on_usage,
    )
    item = on_demand_checkpoint_item(checkpoint_items(turn.message, request.native_compaction.route))
    if (
        item is None
        or turn.stop_reason not in {None, "end", "compaction"}
        or turn.tool_calls
        or turn.message.meta.attempt_rewritten
        or turn.message.meta.fallback_model is not None
    ):
        msg = "The provider did not return a valid native compaction checkpoint."
        raise CompactionSummaryIncompleteError(msg)
    return item, turn.usage


async def request_compaction_summary(
    *,
    model: ModelProvider,
    request: ModelRequest,
    timeout_seconds: float,
    on_usage: SummaryUsageRecorder | None,
    reject_tool_calls: bool = False,
    on_model_selected: Callable[[ModelSelected], None] | None = None,
) -> str:
    """Return a completed text summary, never a provider-native checkpoint."""
    turn = await _request_compaction_turn(
        model=model,
        request=request,
        timeout_seconds=timeout_seconds,
        on_usage=on_usage,
        on_model_selected=on_model_selected,
    )
    if native_checkpoint_id(turn.message) is not None:
        msg = "provider compacted during a text summary request; refusing to persist its output"
        raise CompactionSummaryIncompleteError(msg)
    if turn.stop_reason == "output_limit":
        msg = "compaction summary hit configured output token limit; refusing to persist incomplete summary"
        raise CompactionSummaryOutputLimitError(msg)
    if reject_tool_calls and (turn.tool_calls or turn.stop_reason == "tool_use"):
        msg = "compaction fork attempted a tool call; refusing to persist summary"
        raise CompactionForkToolCallError(msg)
    content = turn.content
    normalized_text = _normalize_compaction_summary_text(content)
    if not normalized_text:
        message = turn.message
        # An empty string can be a signed Claude thinking block with its text omitted.
        has_reasoning = message.reasoning_content is not None or message.redacted_reasoning_content is not None
        if turn.stop_reason == "end" and has_reasoning and not content.strip() and not turn.tool_calls:
            identity = answering_identity(message, turn.identity or model.identity)
            route, _ = serving_model_key(identity.provider, identity.id)
            if route in {"anthropic", "vertexai_claude", "bedrock_claude"}:
                # Claude can withhold the entire answer despite reporting a normal stop. Shrinking won't fix it.
                raise ModelSafeguardRefusal(provider=identity.provider, model_id=identity.id, usage=turn.usage)
        msg = (
            "summary generation returned no result "
            f"(output_tokens={turn.usage.tokens.output_tokens}, "
            f"has_reasoning={has_reasoning})"
        )
        raise _CompactionSummaryEmptyResultError(msg)
    # A route that reports no stop reason counts as complete.
    if turn.stop_reason not in {None, "end"}:
        msg = "provider returned an incomplete compaction summary; refusing to persist partial text"
        raise CompactionSummaryIncompleteError(msg)
    return normalized_text


async def generate_compaction_summary(
    *,
    model: ModelProvider,
    summary_input: str,
    summary_prompt: str,
    timeout_seconds: float,
    on_usage: SummaryUsageRecorder | None,
    keep_thinking_setting: bool = False,
    allow_transient_fallback: bool = False,
    excluded_fallbacks: frozenset[tuple[str, str]] = frozenset(),
    on_model_selected: Callable[[ModelSelected], None] | None = None,
) -> str:
    """Bound the provider request, then persist returned usage before validating the summary text it returns.

    ``keep_thinking_setting`` sends the model's thinking setting, which the request omits otherwise.
    ``allow_transient_fallback`` lets a configured fallback chain take over on transient errors on the final retry.
    ``excluded_fallbacks`` keeps the provider chain off models the caller already exhausted.
    ``on_model_selected`` observes provider-chain dispatches for deduplication and reporting.
    """
    request = ModelRequest(
        messages=build_summary_request_messages(summary_prompt=summary_prompt, summary_input=summary_input),
        overrides=replace(
            _SUMMARY_OVERRIDES,
            omit_thinking_setting=not keep_thinking_setting,
            transient_retries="fallback" if allow_transient_fallback else "caller",
            excluded_fallbacks=excluded_fallbacks,
        ),
    )
    return await request_compaction_summary(
        model=model,
        request=request,
        timeout_seconds=timeout_seconds,
        on_usage=on_usage,
        on_model_selected=on_model_selected,
    )


def _normalize_compaction_summary_text(raw_text: str) -> str:
    normalized = raw_text.strip()
    if normalized.startswith("```") and normalized.endswith("```"):
        first_newline = normalized.find("\n")
        if first_newline != -1:
            normalized = normalized[first_newline + 1 : -3].strip()
    return normalized
