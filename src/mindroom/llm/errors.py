"""Errors the provider adapters raise, normalized across SDKs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Self

from mindroom.llm.usage import MessageMetrics

if TYPE_CHECKING:
    from asyncio import Future
    from collections.abc import Callable, Iterable

    from mindroom.llm.provider import MediaKind, ModelIdentity
    from mindroom.llm.usage import ProviderCall

# MindRoom's own ``ProviderError.code`` markers, which a code the provider sent never matches.
# The marker for a tool call the provider could not parse from the model's output, such as Gemini's
# MALFORMED_FUNCTION_CALL; the request pipeline answers it with one guidance retry, and the media fallback never strips
# media for it.
MALFORMED_TOOL_CALL = "malformed_tool_call"
# The marker of a transport failure that timed out, such as an HTTP connect or read timeout, so callers that report
# timeouts need not read the error's text.
TRANSPORT_TIMEOUT = "timeout"
# The marker of a non-timeout transport failure, such as DNS failure, a refused connect, or a dropped connection.
CONNECTION_ERROR = "connection_error"
# The marker of a response the model's safeguards refused: neither a retry nor a resend without the request's media can
# change the answer.
SAFEGUARD_REFUSAL = "refusal"
# An enterprise data loss prevention block must not be sent to another route.
DLP_BLOCKED = "dlp_blocked"
# A Codex send was not permitted and the guard did not verify ordinary included-usage exhaustion.
CODEX_INCLUDED_USAGE_BLOCKED = "codex_included_usage_blocked"
# A local rejection of the completed client-video tool turn, not a reason to change input or route.
CLIENT_VIDEO_PROTOCOL_ERROR = "client_video_protocol_error"
NOT_REROUTABLE_CODES = frozenset({DLP_BLOCKED, CODEX_INCLUDED_USAGE_BLOCKED, CLIENT_VIDEO_PROTOCOL_ERROR})
# The guard verified ordinary included-usage exhaustion before sending to Codex.
CODEX_INCLUDED_USAGE_EXHAUSTED = "codex_included_usage_exhausted"
# The marker of a request whose route has no credential at all, so the reply can say how to add one.
MISSING_API_KEY = "missing_api_key"
# This requester must connect their own account in Connections.
PROVIDER_LOGIN_REQUIRED = "provider_login_required"
# The marker of a request that alone exceeds the account's tokens-per-minute limit: it fails as a context-window error,
# since only a smaller request passes, but its reply must not say the conversation outgrew the context window.
TOKENS_PER_MINUTE = "tokens_per_minute"
# The marker of a request the provider refused because the account has no credit left or reached its monthly spend or
# usage limit: no retry passes until the account's billing or limits change, and the request's media did not cause it.
QUOTA_EXHAUSTED = "quota_exhausted"
# The marker of a request rejected because it replayed provider-encrypted state another upstream created: the request
# pipeline resends it once without that state, and the request's media did not cause it.
ENCRYPTED_REPLAY_REJECTED = "encrypted_replay_rejected"
# An exact capability rejection of the client video declaration, never set for local decoding failures.
CLIENT_VIDEO_UNSUPPORTED = "client_video_unsupported"
# The marker of a stream that went silent past the idle timeout and was retried once.
STREAM_STALLED = "stream_stalled"
# The marker of a stream stopped because the model kept repeating the same output.
STREAM_DEGENERATE = "stream_degenerate"
# The marker of a TLS certificate verification error: never retried on the same route, not a host outage, but
# another route in a fallback chain can still answer.
TLS_CERTIFICATE_ERROR = "tls_certificate_error"
# The text of a safeguard refusal, which error runs store.
_MODEL_SAFEGUARD_REFUSAL_MESSAGE = "The model's safeguards refused the response"


class ModelStageError(RuntimeError):
    """A selected model stage rejected a request or could not run; never retry or fail over."""


@dataclass(frozen=True, slots=True)
class MediaRejection:
    """Media retry facts that can survive removal of a provider's private diagnostics."""

    named_kinds: frozenset[MediaKind]
    learnable_kinds: frozenset[MediaKind]
    transcode_webp: bool
    learn_webp: bool


class ProviderError(Exception):
    """A model provider rejected or failed a request.

    ``retryable`` tells the loop whether the same request may succeed later, and each error class fixes it;
    ``provider`` is the provider name of the adapter that raised. ``code`` is a marker MindRoom sets for a failure
    its type alone does not tell apart, one of those above, and ``provider_code`` is the code the provider sent, such
    as ``context_length_exceeded``, kept apart so it never reads as a marker.
    ``retry_after_seconds`` is how long the provider indicates to wait before trying the route again.
    ``rejected_media`` holds the ids of the request's media items the failure points to: an attachment MindRoom could
    not read or download, or the attachments a provider's rejection names. For an ``InvalidRequest`` the media fallback
    leaves out only those, when the rest of the request's media can still go. ``replay_stripped`` marks the failure
    of an attempt sent without provider-encrypted replay state, which every later reissue of the request keeps out
    (``providers/pipeline/wrapped.py`` ``attempts``), with the ``retry_budget`` the retry stage has left for it.
    """

    retryable: ClassVar[bool] = False
    media_rejection: MediaRejection | None = None

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int | None = None,
        code: str | None = None,
        provider_code: str | None = None,
        retry_after_seconds: float | None = None,
        rejected_media: frozenset[str] = frozenset(),
        already_retried: bool = False,
        explicit_rejection: bool = False,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.code = code
        self.provider_code = provider_code
        self.retry_after_seconds = retry_after_seconds
        self.rejected_media = rejected_media
        self.already_retried = already_retried
        # An HTTP or stream rejection is an explicit answer, unlike a lost connection.
        self.explicit_rejection = explicit_rejection
        self.replay_stripped = False
        # The retry stage's internal budget, typed ``object`` to keep ``providers.pipeline`` out of this module.
        self.retry_budget: object | None = None
        self.session_retirement: Future[None] | None = None  # The failed CLI attempt's shielded slot release.


class CodexIncludedUsageExhausted(ProviderError):  # noqa: N818
    """A fresh pre-send guard check verified exhaustion of the selected Codex subscription."""

    allowance_recovered: Callable[[], bool] | None = None
    allowance_order: object | None = None

    def __init__(self, message: str, *, provider: str, retry_after_seconds: float | None = None) -> None:
        super().__init__(
            message,
            provider=provider,
            code=CODEX_INCLUDED_USAGE_EXHAUSTED,
            retry_after_seconds=retry_after_seconds,
        )


class AuthenticationFailed(ProviderError):  # noqa: N818
    """The provider rejected the request's credentials, or the route has none; a retry cannot succeed."""


class ContextWindowExceeded(ProviderError):  # noqa: N818
    """The request does not fit the model's context window, or alone exceeds the account's tokens-per-minute limit.

    A smaller request, not a retry, resolves it.
    """


@dataclass(frozen=True, slots=True)
class InlineFileRejection:
    """A recognized file-only rejection: nonempty IDs are exact, empty IDs have no learnable route."""

    ids: frozenset[str]
    route: str | None


class InvalidRequest(ProviderError):  # noqa: N818
    """The provider rejected the request body; retrying the same body cannot succeed."""

    inline_file_rejection: InlineFileRejection | None = None  # None means no recognized inline file rejection.
    client_video_rejection_route: str | None = None

    def rejecting_files(self, ids: Iterable[str], route: str | None = None) -> Self:
        """Return this error naming ``ids`` as the only inline files it rejects, which the media retry then omits."""
        self.rejected_media = frozenset(ids)
        self.inline_file_rejection = InlineFileRejection(self.rejected_media, route)
        return self


class ToolFreeRequestUnsupported(ProviderError):  # noqa: N818
    """A route cannot safely disable tools; a different route may still answer."""


class RateLimited(ProviderError):  # noqa: N818
    """The provider throttled the request; retryable."""

    retryable = True


class ProviderUnavailable(ProviderError):  # noqa: N818
    """A retryable provider rejection or loss of transport before the response completed."""

    retryable = True


def incomplete_stream_error(*, provider: str) -> ProviderUnavailable:
    """Return the error of a stream that ended before the provider finished its turn; ``provider`` names the route.

    It is retryable like a dropped connection, since the next attempt may finish the turn.
    """
    msg = "The provider stream ended without completing the turn"
    return ProviderUnavailable(msg, provider=provider)


def incomplete_turn_error(
    *,
    provider: str,
    raw_stop_reason: str | None = None,
    phase: str = "producing output",
) -> ProviderUnavailable:
    """Return the error of a turn that ended ``incomplete`` before finishing ``phase``; ``provider`` names the route.

    It is retryable like a dropped connection, since the next attempt may complete normally.
    """
    detail = f" ({raw_stop_reason})" if raw_stop_reason else ""
    msg = f"Model stopped with incomplete response{detail} before {phase}"
    return ProviderUnavailable(msg, provider=provider, provider_code=raw_stop_reason)


class WarmCacheUnavailableError(RuntimeError):
    """A warm-cache-only request was not dispatched because its route or cache could not be guaranteed."""


class RequiredInputUnavailableError(RuntimeError):
    """An uncommitted continuation could not be served by any route with its required input."""


class ModelOutputLimitError(RuntimeError):
    """A run stopped at the output limit before the model could return text or complete its tool calls."""


class ModelSafeguardRefusal(ProviderError):  # noqa: N818
    """The model's safeguards stopped the response; another model may answer, but the same route is not retried.

    ``usage`` is the refused response's usage, for a caller that reads only the finished turn, such as ``complete``.
    ``provider_calls`` holds any dispatches the caller captured before the refusal.
    """

    def __init__(
        self,
        *,
        provider: str,
        usage: MessageMetrics | None = None,
        message: str | None = None,
        status_code: int | None = None,
        provider_code: str | None = None,
        model_id: str | None = None,
        provider_calls: tuple[ProviderCall, ...] = (),
        explicit_rejection: bool = False,
        prior_usage: tuple[tuple[ModelIdentity, MessageMetrics], ...] = (),
    ) -> None:
        if message is None:
            message = (
                f"The model's safeguards blocked the response ({provider_code}). "
                "Choose a different model or revise the prompt, then try again."
                if provider_code
                else _MODEL_SAFEGUARD_REFUSAL_MESSAGE
            )
        super().__init__(
            message,
            provider=provider,
            status_code=status_code,
            code=SAFEGUARD_REFUSAL,
            provider_code=provider_code,
            explicit_rejection=explicit_rejection,
        )
        self.usage = usage if usage is not None else MessageMetrics()
        self.prior_usage = prior_usage
        self.model_id = model_id
        self.provider_calls = provider_calls


# Statuses after which an unchanged request can succeed: request timeout, OpenAI's transient conflict (409),
# and every 5xx server error (including Anthropic 529 overloaded and CDN 520-524 origin failures).
_TRANSIENT_CLIENT_STATUSES = frozenset({408, 409})
_SERVER_ERROR_RANGE = range(500, 600)


def is_transient_status(status: int | None) -> bool:
    """Return whether HTTP ``status`` indicates a transient provider error (408, 409, or 5xx)."""
    return status in _TRANSIENT_CLIENT_STATUSES or status in _SERVER_ERROR_RANGE


def fails_over(error: BaseException) -> bool:
    """Return whether another route may answer a request this provider could not serve."""
    if not isinstance(error, ProviderError):
        return False
    if isinstance(error, ModelSafeguardRefusal) or error.code in {
        SAFEGUARD_REFUSAL,
        CODEX_INCLUDED_USAGE_EXHAUSTED,
        QUOTA_EXHAUSTED,
        TOKENS_PER_MINUTE,
        TLS_CERTIFICATE_ERROR,
    }:
        return True
    if error.code in NOT_REROUTABLE_CODES or isinstance(error, InvalidRequest | ContextWindowExceeded):
        return False
    if isinstance(error, RateLimited | ProviderUnavailable | AuthenticationFailed | ToolFreeRequestUnsupported):
        return True
    if error.already_retried:
        return True
    return (
        type(error) is ProviderError
        and error.code is None
        and (error.status_code == 429 or is_transient_status(error.status_code))
    )


__all__ = [
    "CLIENT_VIDEO_PROTOCOL_ERROR",
    "CLIENT_VIDEO_UNSUPPORTED",
    "CODEX_INCLUDED_USAGE_BLOCKED",
    "CODEX_INCLUDED_USAGE_EXHAUSTED",
    "CONNECTION_ERROR",
    "DLP_BLOCKED",
    "ENCRYPTED_REPLAY_REJECTED",
    "MALFORMED_TOOL_CALL",
    "MISSING_API_KEY",
    "NOT_REROUTABLE_CODES",
    "PROVIDER_LOGIN_REQUIRED",
    "QUOTA_EXHAUSTED",
    "SAFEGUARD_REFUSAL",
    "STREAM_DEGENERATE",
    "STREAM_STALLED",
    "TLS_CERTIFICATE_ERROR",
    "TOKENS_PER_MINUTE",
    "TRANSPORT_TIMEOUT",
    "AuthenticationFailed",
    "CodexIncludedUsageExhausted",
    "ContextWindowExceeded",
    "InlineFileRejection",
    "InvalidRequest",
    "MediaRejection",
    "ModelOutputLimitError",
    "ModelSafeguardRefusal",
    "ModelStageError",
    "ProviderError",
    "ProviderUnavailable",
    "RateLimited",
    "RequiredInputUnavailableError",
    "ToolFreeRequestUnsupported",
    "WarmCacheUnavailableError",
    "fails_over",
    "incomplete_stream_error",
    "incomplete_turn_error",
    "is_transient_status",
]
