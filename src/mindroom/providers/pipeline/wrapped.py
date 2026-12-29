"""The provider wrapper every pipeline stage uses, and the attempt runner retrying stages share.

A stage is a function ``stage(inner, request)`` that returns the request's event stream; ``WrappedProvider``
presents it as a ``ModelProvider`` so stages compose by nesting and callers never see the difference.

Usage invariant across retries: every attempt's ``UsageReported`` is forwarded, and the final
``TurnCompleted`` message's metrics add the usage of the attempts that failed before it. A partial report stands
in for its attempt until a final one replaces it, so before a retry a failed attempt's partial report that no final
one followed is forwarded again as final. The final reports of one request therefore always sum to its finished
turn's metrics, and a consumer settling a stream that never completed sums them and adds any partial report no
final one replaced.

Once failed attempts reported usage, one rule marks the usage of each later attempt as summing attempts: its reports
get ``sums_attempts`` and its finished turn ``meta.aggregate_usage``, so a request that completes
and one cut off before it finished both store the sum as describing no single request. A finished turn whose attempt
was reissued as another request, such as one without the media a provider rejected, gets
``meta.attempt_rewritten``: its usage describes that other request, not the one the caller sent.

A stage that rewrites every request it streams the same way, with no state of its own, names that rewrite as its
``projection``, so the wrapper sizes and identifies the request its inner provider is sent.
"""

from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from mindroom.llm.errors import ProviderError, incomplete_stream_error
from mindroom.llm.provider import (
    ReportedUsage,
    TurnCompleted,
    UsageReported,
    commits_attempt,
)
from mindroom.llm.request_identity import v2_digest
from mindroom.llm.usage import add_usage
from mindroom.redaction import redact_sensitive_text
from mindroom.tool_system.context_bound_streams import closing_async_stream

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from mindroom.llm.provider import (
        Capabilities,
        ModelIdentity,
        ModelProvider,
        ModelRequest,
        NativeHistoryRoute,
        StreamEvent,
        TokenCounter,
    )
    from mindroom.llm.usage import MessageMetrics

__all__ = [
    "ModelStage",
    "RequestProjection",
    "Retry",
    "WrappedProvider",
    "attempts",
    "no_payload_veto",
    "provider_error_log_text",
    "with_carried_usage",
]

type _Stage = Callable[[ModelProvider, ModelRequest], AsyncIterator[StreamEvent]]
type ModelStage = tuple[_Stage, RequestProjection]


@dataclass(frozen=True, slots=True)
class RequestProjection:
    """How a stage rewrites every request before its inner provider is sent it, which its ``stream`` applies too.

    ``rewrite`` keeps the request's messages one for one, or keeps each message after the system prompt as the object
    it is and adds messages between them; the messages it adds, and those it replaces then, are part of the request's
    identity. ``inputs`` returns what the rewrite reads besides the request, such as the media kinds a route learned
    its model rejects, so a request's identity changes when they do.
    """

    rewrite: Callable[[ModelProvider, ModelRequest], ModelRequest]
    inputs: Callable[[ModelProvider, ModelRequest], object] | None = None


@dataclass(frozen=True, slots=True)
class WrappedProvider:
    """A provider whose ``stream`` runs ``stage`` around ``inner``, which is sent ``projection``'s rewrite."""

    inner: ModelProvider
    stage: _Stage
    projection: RequestProjection | None = None
    portable_history: bool = False

    @property
    def identity(self) -> ModelIdentity:
        """The wrapped provider's identity."""
        return self.inner.identity

    @property
    def capabilities(self) -> Capabilities:
        """The wrapped provider's capabilities."""
        return self.inner.capabilities

    @property
    def native_history_route(self) -> NativeHistoryRoute | None:
        """The wrapped provider's native-history route, unless this stage requires portable history."""
        return None if self.portable_history else self.inner.native_history_route

    @property
    def token_counter(self) -> TokenCounter:
        """The wrapped provider's token counter."""
        return self.inner.token_counter

    @property
    def model_params(self) -> dict[str, Any]:
        """The wrapped provider's recorded settings."""
        return self.inner.model_params

    @property
    def cache_route_key(self) -> str:
        """The wrapped provider's configured cache route."""
        return self.inner.cache_route_key

    def request_tokens(self, request: ModelRequest, *, start: int = 0) -> int:
        """Size the request the wrapped provider is sent, from the message that ``start`` names in ``request``."""
        projected = self._projected(request)
        if start and len(projected.messages) != len(request.messages):
            answer = request.messages[start]
            start = next(index for index, message in enumerate(projected.messages) if message is answer)
        return self.inner.request_tokens(projected, start=start)

    def context_key(self, request: ModelRequest) -> str | None:
        """Identify the request the wrapped provider is sent, with what the projection reads besides it or adds to it.

        So usage a provider reported for a request sent with added messages never sizes one sent without them.
        """
        projected = self._projected(request)
        inner_key = self.inner.context_key(projected)
        if inner_key is None:
            return None
        pieces: list[object] = [inner_key]
        if self.projection is not None and self.projection.inputs is not None:
            pieces.append(self.projection.inputs(self.inner, request))
        if len(projected.messages) != len(request.messages):
            own = {id(message) for message in request.messages}
            added = [[at, message.content] for at, message in enumerate(projected.messages) if id(message) not in own]
            if added:
                pieces.append(added)
        return inner_key if len(pieces) == 1 else v2_digest(pieces)

    def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        """Run the stage around the wrapped provider's stream."""
        return self.stage(self.inner, request)

    def _projected(self, request: ModelRequest) -> ModelRequest:
        return request if self.projection is None else self.projection.rewrite(self.inner, request)


def no_payload_veto() -> bool:
    """Default for standalone stages with no owning runtime; the provider registry always supplies its own callback."""
    return False


def provider_error_log_text(error: Exception, *, omit: bool) -> str | None:
    """Return bounded, credential-redacted provider diagnostics unless the caller vetoed payloads."""
    return None if omit else redact_sensitive_text(str(error), max_length=500)


@dataclass(frozen=True, slots=True)
class Retry:
    """How a retrying stage reissues a failed attempt: the request to send, after ``delay_seconds``."""

    request: ModelRequest
    delay_seconds: float = 0.0


async def _resolve_retry(
    retry: Callable[[ProviderError], Retry | None | Awaitable[Retry | None]],
    error: ProviderError,
) -> Retry | None:
    result = retry(error)
    return await result if inspect.isawaitable(result) else result


async def attempts(
    inner: ModelProvider,
    request: ModelRequest,
    retry: Callable[[ProviderError], Retry | None | Awaitable[Retry | None]],
) -> AsyncIterator[StreamEvent]:
    """Stream ``request``, reissuing it as ``retry`` decides after a failure that came before the attempt committed.

    ``retry`` sees only the failures of attempts that committed nothing, and returns how to reissue the request, or
    None to let the failure propagate. A failed
    attempt's partial usage is settled before the retry, and the finished turn carries the failed attempts' usage.
    Once an attempt went without provider-encrypted replay state, every reissue goes without it too.
    An attempt whose stream ends without ``TurnCompleted`` ended before the provider finished the turn, on every
    route, and fails with the retryable ``incomplete_stream_error``.
    """
    carried: MessageMetrics | None = None
    sent = request
    rewritten = False
    while True:
        committed = False
        finished = False
        usage = ReportedUsage()
        try:
            events = inner.stream(request)
            async with closing_async_stream(events):
                async for event in events:
                    usage.observe(event)
                    committed = committed or commits_attempt(event)
                    finished = finished or isinstance(event, TurnCompleted)
                    if isinstance(event, TurnCompleted) and rewritten:
                        # The attempt was another request than the caller's, so its usage sizes none of the caller's.
                        event.message.meta = replace(event.message.meta, attempt_rewritten=True)
                    yield with_carried_usage(event, carried)
            if finished:
                return
            raise incomplete_stream_error(provider=inner.identity.provider)
        except ProviderError as error:
            # The failure of an attempt that went without provider-encrypted replay state says so, here and to the
            # stages around this one, and every reissue after it goes without that state too, with the retries the
            # retry stage has left for it.
            error.replay_stripped = stripped = error.replay_stripped or request.strip_encrypted_replay
            if committed or (reissue := await _resolve_retry(retry, error)) is None:
                raise
            # A failure raised above the retry stage, such as a download, carries no budget; the request's stays.
            budget = error.retry_budget or request.retry_budget
        if (report := usage.settle()) is not None:
            yield with_carried_usage(report, carried)
        if reissue.delay_seconds:
            await asyncio.sleep(reissue.delay_seconds)
        carried = add_usage(carried, usage.settled)
        rewritten = stripped or reissue.request is not sent
        request = replace(reissue.request, force_fresh_allowance=True)
        if stripped:
            request = replace(request, strip_encrypted_replay=True, retry_budget=budget)


def with_carried_usage(event: StreamEvent, carried: MessageMetrics | None) -> StreamEvent:
    """Add the failed attempts' usage to a reissued attempt's finished turn, marking its usage as summing attempts.

    The mark goes on the attempt's reports and its finished turn alike, once the failed attempts reported tokens.
    Counters sum, and the reported ``context`` stays the answering attempt's.
    """
    if carried is None:
        return event
    sums_attempts = carried.reported
    if isinstance(event, UsageReported):
        return replace(event, sums_attempts=True) if sums_attempts else event
    if not isinstance(event, TurnCompleted):
        return event
    message = event.message
    if sums_attempts:
        message.meta = replace(message.meta, aggregate_usage=True)
    message.metrics = carried + message.metrics
    return event
