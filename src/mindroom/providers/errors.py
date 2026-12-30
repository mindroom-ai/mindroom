# Adapted from Agno (https://github.com/agno-agi/agno), Copyright 2025-2026 Agno Inc., Apache License 2.0; modified by MindRoom.
"""Map provider failures to the normalized provider errors, which alone decide retries and the user's reply.

Every adapter hands a transport or sign-in failure to ``provider_failure`` and a failed response, an HTTP status
or an error event inside a stream, to ``classify_provider_error``, so the retry stages, the media fallback, and the
error reply see one rule with one precedence.
"""

from __future__ import annotations

import json
import re
import ssl
from contextlib import suppress
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import TYPE_CHECKING, Any, Literal, cast

import httpx

from mindroom.failure_text import failure_text
from mindroom.llm.errors import (
    CONNECTION_ERROR,
    MISSING_API_KEY,
    QUOTA_EXHAUSTED,
    TLS_CERTIFICATE_ERROR,
    TOKENS_PER_MINUTE,
    TRANSPORT_TIMEOUT,
    AuthenticationFailed,
    ContextWindowExceeded,
    InvalidRequest,
    ModelSafeguardRefusal,
    ModelStageError,
    ProviderError,
    ProviderUnavailable,
    RateLimited,
    is_transient_status,
)
from mindroom.llm.messages import media_items

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from mindroom.llm.messages import Message
    from mindroom.llm.provider import MediaKind

__all__ = [
    "GEMINI_FILTERED_FINISH_REASONS",
    "IMAGE_DOWNLOAD_ERROR_CODES",
    "MALFORMED_FUNCTION_CALL_FINISH_REASON",
    "SAFEGUARD_CODES",
    "CliLoginError",
    "classify_provider_error",
    "media_ids",
    "missing_api_key_error",
    "part_at",
    "path_tokens",
    "provider_failure",
    "quota_display_error",
    "retry_after_seconds",
]

# Gemini candidate finish reasons shared by the native Gemini adapter and OpenRouter's ``native_finish_reason``.
MALFORMED_FUNCTION_CALL_FINISH_REASON = "MALFORMED_FUNCTION_CALL"
GEMINI_FILTERED_FINISH_REASONS = frozenset(
    {
        "SAFETY",
        "RECITATION",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
        "MODEL_ARMOR",
        "ESCALATION",
        "IMAGE_SAFETY",
        "IMAGE_PROHIBITED_CONTENT",
        "IMAGE_RECITATION",
    },
)

_RATE_LIMIT_STATUS = 429
_UNAUTHORIZED_STATUS = 401
_BAD_REQUEST_STATUS = 400
# Payment Required, which OpenRouter and DeepSeek send for an account or key without credit, Gemini for used-up prepaid
# credit, and Anthropic for a billing or payment problem: no retry passes until the account's billing changes. OpenRouter
# also sends one with a ``Retry-After`` header when the requests it is still settling fill a low balance's in-flight
# spending budget, which a wait can let through; that one is final too.
_PAYMENT_REQUIRED_STATUS = 402
_INVALID_REQUEST_STATUSES = frozenset({_BAD_REQUEST_STATUS, 404, 413, 415, 422})
_HTTP_CLIENT_ERROR_RANGE = range(400, 500)
# llama-server throws these request rejections as HTTP 500 on both native Ollama and compatible OpenAI endpoints.
_LLAMA_MEDIA_REJECTIONS = frozenset(
    {
        "multimodal data provided, but model does not support multimodal requests.",
        *(
            f"{kind} input is not supported - hint: if this is unexpected, you may need to provide the mmproj"
            for kind in ("audio", "image", "video")
        ),
    },
)
# Native Ollama also reports an attachment its runner cannot decode as an HTTP 500.
_OLLAMA_MEDIA_REJECTIONS = _LLAMA_MEDIA_REJECTIONS | {"failed to load image or audio file"}
# The names providers give a throttled request: Anthropic's error type and the Responses code.
_RATE_LIMIT_NAMES = frozenset({"rate_limit_error", "rate_limit_exceeded"})
# The names of a refusal that only a change to the account's billing or limits lets through, whatever its status.
# OpenAI's codes: prepaid credit used up, a reached organization or project spend limit, and a reached OpenAI-assigned
# usage limit, besides ``insufficient_quota``, the older code of an account without credit and still the error type of
# the others.
# Moonshot's error type, which it sends without a code, for an account whose balance or token quota ran out or that was
# disabled. Anthropic's error type for a problem with the organization's billing or payment details, which it sends
# with a 402, and the ``details.error_code`` of its 429 ``rate_limit_error`` once the organization reached its usage
# tier's monthly spend cap, which carries no ``retry-after``.
# Z.ai's business codes, which it sends with a 429 like a rate limit, for an account without balance or resource
# package (1113), an expired GLM Coding Plan (1309), and an expired enterprise package (1314); its codes for a usage
# limit, extra usage included, name the time the limit resets, so they stay rate limits.
# The Codex backend's error types, sent with a 429, for a ChatGPT plan whose Codex usage limit is reached until the
# ``resets_at`` the body names, often hours away, and for a plan that does not include Codex.
_QUOTA_EXHAUSTED_NAMES = frozenset(
    {
        "insufficient_quota",
        "credit_balance_exhausted",
        "organization_spend_limit_exceeded",
        "project_spend_limit_exceeded",
        "organization_usage_limit_exceeded",
        "exceeded_current_quota_error",
        "billing_error",
        "enforced_spend_limit_reached",
        "1113",
        "1309",
        "1314",
        "usage_limit_reached",
        "usage_not_included",
    },
)
# How providers word a refusal their account's billing causes when they send no billing name, which no retry passes
# until the credit or the limit changes. Anthropic's 400 ``invalid_request_error``: "Your credit balance is too low to
# access the Anthropic API. Please go to Plans & Billing to upgrade or purchase credits." for an organization without
# prepaid credit, and a message that begins "You have reached your specified API usage limits" or "You have reached
# your specified workspace API usage limits" for a spend limit the organization or a workspace set. Gemini's 429
# ``RESOURCE_EXHAUSTED``, which it also sends for a rate limit: "Your prepayment credits are depleted. Please go to AI
# Studio at https://ai.studio/projects to manage your project and billing." and "Your project has exceeded its monthly
# spending cap.", or "Your billing account has ..." for the billing account's cap. OpenRouter's 403 for a key that
# reached the credit limit set on it: "Key limit exceeded (monthly limit). Manage it using ...".
# The Codex backend's "The usage limit has been reached", for a reply that lost its error type.
_QUOTA_EXHAUSTED_WORDING = (
    "credit balance is too low",
    "you have reached your specified",
    "prepayment credits are depleted",
    "exceeded its monthly spending cap",
    "key limit exceeded",
    "the usage limit has been reached",
)
_GENERATION_BUDGET_SUFFIXES = (
    "token_budget_exceeded",
    "thinking_budget_exceeded",
    "output_budget_exceeded",
    "reasoning_budget_exceeded",
)
# Proxy budget denials, not per-request generation budgets.
_BUDGET_SCOPE = "(?:monthly|daily|agent|trial|account|org(?:anization)?|project|spending|proxy)(?:['\u2019]s)?"
_BUDGET_DENIAL = re.compile(
    r"\bexceed(?:s|ed)? (?:the |its |your )?"
    rf"(?:(?:{_BUDGET_SCOPE} )+budget\b"
    r"|budget\b(?! of [\d,.]+ (?:input |output |thinking |reasoning |completion )?tokens?\b))"
    rf"|\b{_BUDGET_SCOPE} (?:token |thinking |reasoning |output )?budget (?:has been )?exceeded\b"
    r"|(?<!\btoken[ -])(?<!\bthinking[ -])(?<!\breasoning[ -])(?<!\boutput[ -])\bbudget (?:has been )?exceeded\b",
)
# Z.ai's extra usage is a resetting allowance, not depleted credit.
_CREDIT_DENIAL = re.compile(r"\binsufficient (?:credits|balance)\b(?! for extra usage\b)")
# The name Anthropic gives rejected credentials, with or without its 401 status.
_AUTHENTICATION_ERROR_TYPE = "authentication_error"
# Anthropic reports an overloaded model with this error type, with or without a 529 status.
_OVERLOADED_ERROR_TYPE = "overloaded_error"
# Wording providers use when overloaded or when an upstream times out without a transient status or error type.
_TRANSIENT_WORDING = (
    _OVERLOADED_ERROR_TYPE,
    "currently overloaded",
    "upstream idle timeout",
    "upstream request timeout",
)
# The names providers give a transient failure: Anthropic's error types, where ``timeout_error`` is a gateway
# timeout, the types OpenAI-compatible servers send, and the Responses codes.
_TRANSIENT_NAMES = frozenset(
    {
        "overloaded",
        _OVERLOADED_ERROR_TYPE,
        "server_error",
        "internal_server_error",
        "api_error",
        "timeout_error",
        "upstream_timeout",
        "vector_store_timeout",
    },
)


# Wording of a rejection that names the credentials without a 401 status, such as Gemini's 400 "API key not valid",
# Anthropic's 403 permission error that names the API key, and a 403 "not authorized": an API key, ``auth``,
# ``unauth*``, ``authenticat*``, ``authori[sz]e``/``authori[sz]ing``/``authori[sz]ation``, or negated ``authori[sz]ed``.
# Positive ``authorized``/``authorised`` alone is excluded so policy refusals such as "authorized security work" stay
# non-auth errors. Whole-word boundaries keep ``invalid_auth`` matching while excluding ``author``, ``authority``, and
# ``oauth``.
_CREDENTIAL_WORDING = re.compile(
    r"(?<![a-z0-9])(?:"
    r"api[ _-]?keys?"
    r"|unauth(?:enticat[a-z]*|ori[sz][a-z]*)?"
    r"|auth(?:enticat[a-z]*|ori[sz](?:ations?|es?|ing))?"
    r"|(?:not|cannot|no[\s_-]+longer|"
    "(?:is|are|was|were|ca|could|wo|would|should|has|have|had)n['\u2019]t)"
    r"[\s_-]+(?:(?:be|been)[\s_-]+)?authori[sz]ed"
    r")(?![a-z0-9])",
)
# A URL quoted in an error can contain auth terms without saying anything about provider credentials.
_ERROR_HTTP_URL = re.compile(r"""https?://[^\s<>"'`]+""")
# Codes for a rejected image fetch, including when the host of the URL needs credentials.
IMAGE_DOWNLOAD_ERROR_CODES = frozenset({"invalid_image_url", "failed_to_download_image"})
# An HTTP 400 or streamed error can report that failure in its message rather than its code.
_ATTACHMENT_DOWNLOAD_WORDING = re.compile(r"\bfailed to download (?:an? |the )?(?:image|file|audio|video|attachment)\b")

# How OpenAI words the 429 of a request larger than the account's tokens-per-minute limit, which it sends with the
# ``rate_limit_exceeded`` code: "Request too large for gpt-4o in organization org-... on tokens per min (TPM): Limit
# 30000, Requested 50000." Waiting never lets such a request through; only a smaller one passes.
_REQUEST_TOO_LARGE = "request too large"

# Wording providers use when a request does not fit the model's context window, such as the payload-size wording of
# OpenAI-compatible servers and Anthropic, older Claude models' "input length and `max_tokens` exceed context limit",
# llama.cpp's "the request exceeds the available context size", Vertex AI's "Unable to submit request because the
# input token count is 106244 but model only supports up to 65536.", whose "only supports up to" alone also names
# other limits, such as a number of images, and Bedrock's ValidationException "Input is too long for requested model."
# for input and requested output tokens above the model's quota. A bare ``max_tokens`` is too broad to count.
_CONTEXT_WINDOW_MARKERS = (
    "context_length_exceeded",
    "context window",
    "context length",
    "context limit",
    "maximum context length",
    "maximum number of tokens",
    "token limit",
    "too many tokens",
    "payload too large",
    "content_too_large",
    _REQUEST_TOO_LARGE,
    "input too long",
    "prompt is too long",
    "prompt too long",
    "exceeds the model",
    "available context size",
    "because the input token count is",
    "input is too long for requested model",
)
# How a llama.cpp server words the 500 of an input it must take in one physical batch, such as an embedding, that is
# larger than that batch: "input (9000 tokens) is too large to process. increase the physical batch size (current batch
# size: 512)". Only a smaller input passes, though the status is a server error's.
_PHYSICAL_BATCH_TOO_SMALL = "too large to process. increase the physical batch size"


class CliLoginError(ValueError):
    """A CLI's saved OAuth login, such as Codex's or Kimi Code's, could not lend a usable token.

    ``status_code`` is the HTTP status of a token refresh the login server answered with an error.
    """

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _is_context_window_error(lowered: str, *, code: str | None) -> bool:
    """Return whether an error's code or lowercased wording says the request does not fit the context window."""
    return code == "context_length_exceeded" or any(marker in lowered for marker in _CONTEXT_WINDOW_MARKERS)


def _is_quota_exhausted(names: set[str], lowered: str) -> bool:
    """Match billing denials, letting structured generation-budget names outrank generic budget wording."""
    return (
        bool(names & _QUOTA_EXHAUSTED_NAMES)
        or any(
            name.endswith(("budget_exceeded", "quota_exceeded", "spend_limit_exceeded"))
            and not name.endswith(_GENERATION_BUDGET_SUFFIXES)
            for name in names
        )
        or any(wording in lowered for wording in _QUOTA_EXHAUSTED_WORDING)
        or _CREDIT_DENIAL.search(lowered) is not None
        or (
            _BUDGET_DENIAL.search(lowered) is not None
            and not any(name.endswith(_GENERATION_BUDGET_SUFFIXES) for name in names)
        )
    )


SAFEGUARD_CODES = frozenset(
    {
        "cyber_policy",
        "content_policy_violation",
        "content_filter",
        "policy_violation",
        "safety",
        "safeguard_refusal",
        "moderation_blocked",
        "prohibited_content",
        "responsible_ai_policy_violation",
    },
)
_SAFEGUARD_WORDING = (
    "blocked by content filtering policy",
    "flagged for possible cybersecurity risk",
    "violates our usage policy",
    "content management policy",
)


def classify_provider_error(  # noqa: C901, PLR0911 - one rule per provider failure
    message: str,
    *,
    provider: str,
    status_code: int | None = None,
    code: str | None = None,
    error_type: str | None = None,
    stream_code: str | None = None,
    retry_after_seconds: float | None = None,
    media_http: Literal["ollama", "llama_cpp"] | None = None,
) -> ProviderError:
    """Return the normalized error of one failed provider response; the first rule that matches decides.

    ``status_code`` is the HTTP status. An error event inside a stream that already succeeded has none, and a
    numeric ``code``, as OpenAI-compatible servers send in one, counts as its status. ``stream_code`` is that numeric
    code when a proxy wraps separate upstream ``code`` and ``error_type`` names. The error keeps ``stream_code`` or
    ``code`` as its ``provider_code``. ``retry_after_seconds`` is the response's ``Retry-After`` hint.

    1. A 429 status, or a rate-limit name on an event without a status, is ``RateLimited``, unless its wording says the
       request alone is larger than the account's tokens-per-minute limit, which makes it ``ContextWindowExceeded``
       marked ``TOKENS_PER_MINUTE``: only a smaller request passes. A rate-limit name with that wording decides on any
       status, as Groq sends it with a 413; otherwise a status other than 429 outranks a rate-limit name.
    2. A transient status, 408, 409, or any 5xx, is ``ProviderUnavailable``, except for llama-server's exact media
       rejections on HTTP 500 (``InvalidRequest``) on native Ollama or compatible Chat routes, and physical batch size
       errors (``ContextWindowExceeded``).
    3. A 401 status or Anthropic's ``authentication_error`` is ``AuthenticationFailed``.
    4. Wording or a code that names the context window, on a client error or an event without a status, is
       ``ContextWindowExceeded``: a retry cannot make the request fit. A 5xx that mentions it stays transient.
    5. A transient name, or wording that reports overload or an upstream timeout, is ``ProviderUnavailable``, unless
       the status is a client error, which outranks the name a server gives it: Ollama's OpenAI-compatible endpoint
       names every status but 400 and 404 ``api_error``.
    6. A failed attachment download on a 400 or an event without a status is ``InvalidRequest``.
       Other credential wording outside URLs on a client error or an event without a status is ``AuthenticationFailed``.
    7. A structured safeguard code or explicit safety-filter wording on a client error or streamed error is a refusal.
    8. An invalid-request status is ``InvalidRequest``.
    9. A generic ``upstream_error`` is ``ProviderUnavailable`` unless the status is a client error.
    10. Anything else, such as a 403 or an unknown status, is a final ``ProviderError``.

    A 402 status, or a name or wording that says the account has no credit left or reached its monthly spend or usage
    limit, outranks every rule: it is a final ``ProviderError`` marked ``QUOTA_EXHAUSTED``, since only a change to the
    account's billing lets it through, except OpenRouter's in-flight-budget 402, which stays final too.
    """
    provider_code = stream_code or code
    status = (
        status_code
        if status_code is not None
        else (int(provider_code) if provider_code is not None and provider_code.isdecimal() else None)
    )
    names = {value.casefold() for value in (code, error_type) if value}
    lowered = message.casefold()
    client_side = status is None or status in _HTTP_CLIENT_ERROR_RANGE

    def typed(kind: type[ProviderError], *, marker: str | None = None) -> ProviderError:
        return kind(
            message,
            provider=provider,
            status_code=status_code,
            code=marker,
            provider_code=provider_code,
            retry_after_seconds=retry_after_seconds,
            explicit_rejection=True,
        )

    if status == _PAYMENT_REQUIRED_STATUS or _is_quota_exhausted(names, lowered):
        return typed(ProviderError, marker=QUOTA_EXHAUSTED)
    over_tokens_per_minute = _REQUEST_TOO_LARGE in lowered
    if status == _RATE_LIMIT_STATUS or (names & _RATE_LIMIT_NAMES and (status is None or over_tokens_per_minute)):
        return typed(ContextWindowExceeded, marker=TOKENS_PER_MINUTE) if over_tokens_per_minute else typed(RateLimited)
    if (
        status_code == 500
        and media_http is not None
        and lowered in (_OLLAMA_MEDIA_REJECTIONS if media_http == "ollama" else _LLAMA_MEDIA_REJECTIONS)
    ):
        return typed(InvalidRequest)
    if is_transient_status(status):
        too_large = _PHYSICAL_BATCH_TOO_SMALL in lowered
        return typed(ContextWindowExceeded) if too_large else typed(ProviderUnavailable)
    if status == _UNAUTHORIZED_STATUS or _AUTHENTICATION_ERROR_TYPE in names:
        return typed(AuthenticationFailed)
    if client_side and _is_context_window_error(lowered, code=code):
        return typed(ContextWindowExceeded)
    if (
        names & _TRANSIENT_NAMES or any(wording in lowered for wording in _TRANSIENT_WORDING)
    ) and status not in _HTTP_CLIENT_ERROR_RANGE:
        return typed(ProviderUnavailable)
    rejected_download = status in {None, _BAD_REQUEST_STATUS} and bool(
        names & IMAGE_DOWNLOAD_ERROR_CODES or _ATTACHMENT_DOWNLOAD_WORDING.search(lowered),
    )
    if client_side and not rejected_download and _CREDENTIAL_WORDING.search(_ERROR_HTTP_URL.sub(" ", lowered)):
        return typed(AuthenticationFailed)
    if client_side and (names & SAFEGUARD_CODES or any(phrase in lowered for phrase in _SAFEGUARD_WORDING)):
        # Keep the actual refusal code rather than a proxy's numeric wrapper status.
        safeguard_code = next(
            (value for value in (code, error_type) if value and value.casefold() in SAFEGUARD_CODES),
            provider_code,
        )
        return ModelSafeguardRefusal(
            message=message,
            provider=provider,
            status_code=status_code,
            provider_code=safeguard_code,
            explicit_rejection=True,
        )
    if rejected_download or status in _INVALID_REQUEST_STATUSES:
        return typed(InvalidRequest)
    return typed(
        ProviderUnavailable if "upstream_error" in names and status not in _HTTP_CLIENT_ERROR_RANGE else ProviderError,
    )


def quota_display_error(failure: ProviderError, *, message: str | None = None, body: object = None) -> ProviderError:
    """Keep quota classification, but use the native message or body instead of the SDK wrapper for display."""
    if failure.code != QUOTA_EXHAUSTED:
        return failure
    if not isinstance(message, str) or not message.strip():
        message = body if isinstance(body, str) else ""
        if isinstance(body, dict | list):
            with suppress(TypeError, ValueError):
                message = json.dumps(body)
    if message == str(failure):
        return failure
    return ProviderError(
        message,
        provider=failure.provider,
        status_code=failure.status_code,
        code=QUOTA_EXHAUSTED,
        provider_code=failure.provider_code,
        retry_after_seconds=failure.retry_after_seconds,
        explicit_rejection=failure.explicit_rejection,
    )


def retry_after_seconds(headers: Mapping[str, str], *, now: datetime | None = None) -> float | None:
    """Return a response's ``Retry-After`` hint in seconds, read as the SDKs read it.

    Azure's ``retry-after-ms`` wins, then a number of seconds in ``Retry-After``, then an HTTP date there, counted from
    ``now``. A negative number is no hint, and a date already past is no wait. Header names match in any case.
    """
    by_name = {name.casefold(): value for name, value in headers.items()}
    for name, divisor in (("retry-after-ms", 1000.0), ("retry-after", 1.0)):
        raw_value = by_name.get(name)
        if raw_value is None:
            continue
        try:
            seconds = float(raw_value.strip()) / divisor
        except ValueError:
            continue
        return seconds if seconds >= 0 else None
    return _seconds_until(by_name.get("retry-after"), now=now)


def _seconds_until(http_date: str | None, *, now: datetime | None) -> float | None:
    """Return the seconds from ``now`` until an HTTP date, zero for one already past, or None for no date."""
    if http_date is None:
        return None
    try:
        when = parsedate_to_datetime(http_date)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max((when - (now or datetime.now(UTC))).total_seconds(), 0.0)


def missing_api_key_error(env_var: str, *, provider: str) -> AuthenticationFailed:
    """Return the error for a route that has no API key, which the reply turns into how to connect one."""
    message = f"{env_var} not set. Please set the {env_var} environment variable."
    return AuthenticationFailed(message, provider=provider, status_code=401, code=MISSING_API_KEY)


def provider_failure(error: BaseException, *, provider: str) -> ProviderError | None:
    """Return the normalized error a transport or sign-in failure is, or None for the adapter's own mapping.

    The error and every cause it shows count, so a network failure that an SDK, the Google auth library, or a CLI
    login refresh wrapped in an error of its own is still the retryable failure it is: a refused or reset
    connection, a timeout, an HTTP client or aiohttp transport error, or a Google token endpoint that could not be
    reached or answered with a retryable error. A CLI login server that answered its token refresh with a status
    ``classify_provider_error`` calls retryable, such as a 503 or a 429, is that failure. Google credentials the
    token endpoint rejected, such as a deleted service-account key, are an authentication failure; credentials that
    cannot be found or loaded stay a configuration error, and any other CLI login failure is the adapter's to map.
    """
    if isinstance(error, ModelStageError):
        raise error
    import aiohttp  # noqa: PLC0415 - google-genai's transport, loaded only once a request fails
    import httpx2  # noqa: PLC0415 - the OpenAI and Claude SDKs' transport, loaded only once a request fails
    from google.auth import exceptions as google_auth  # noqa: PLC0415 - loaded only once a request fails

    if _has_ssl_cert_verification_error(error, aiohttp.ClientConnectorCertificateError):
        return ProviderError(failure_text(error), provider=provider, code=TLS_CERTIFICATE_ERROR)
    chain = list(_visible_chain(error))
    transport = (
        httpx.TransportError,
        httpx2.TransportError,
        ConnectionError,
        TimeoutError,
        aiohttp.ClientError,
    )
    if any(isinstance(cause, transport) for cause in chain):
        # A timeout as either HTTP client raises it, or as aiohttp and the socket layer raise it: the OpenAI and
        # Claude SDKs send through httpx2, the Gemini and Ollama SDKs and the CLI login refreshes through httpx.
        timeouts = (httpx.TimeoutException, httpx2.TimeoutException, TimeoutError)
        timed_out = any(isinstance(cause, timeouts) for cause in chain)
        code = TRANSPORT_TIMEOUT if timed_out else CONNECTION_ERROR
        return ProviderUnavailable(failure_text(error), provider=provider, code=code)
    if any(
        isinstance(cause, google_auth.TransportError)
        or (isinstance(cause, google_auth.RefreshError) and cause.retryable)
        for cause in chain
    ):
        return ProviderUnavailable(failure_text(error), provider=provider)
    if any(isinstance(cause, google_auth.RefreshError) for cause in chain):
        return AuthenticationFailed(f"Google credentials were rejected: {error}", provider=provider, status_code=401)
    for cause in chain:
        if isinstance(cause, CliLoginError) and cause.status_code is not None:
            failure = classify_provider_error(str(cause), provider=provider, status_code=cause.status_code)
            return failure if failure.retryable else None
    return None


# --- The attachments a rejection names ---------------------------------------------------------------------------
# An adapter reads its rejection's body for the media items it points to (``ProviderError.rejected_media``). The body
# is the provider's, so these helpers accept any value and fail to nothing: a rejection they cannot read names no
# attachment, and the media fallback then leaves out all of the request's media, as it does for any other rejection.

# One step of a request-body path, a field name or an index short enough to read as a number.
_PATH_STEP = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]{1,9}")


def path_tokens(path: str) -> list[str | int]:
    """Return the steps of a request-body path, field names as text and indexes as numbers.

    Providers write a path as ``messages[3].content[2].file`` or as ``messages.3.content.2.image``; both read alike.
    """
    return [int(step) if step.isdigit() else step for step in _PATH_STEP.findall(path)]


def part_at(body: object, tokens: Sequence[str | int]) -> Mapping[str, Any] | None:
    """Return the deepest object with a text ``type`` that ``tokens`` lead through in ``body``, the part a path names.

    The walk stops at the first step ``body`` does not have, and None means the path reaches no typed part.
    """
    part: Mapping[str, Any] | None = None
    current = body
    for token in tokens:
        if isinstance(token, int) and isinstance(current, list) and token < len(current):
            current = cast("list[object]", current)[token]
        elif isinstance(token, str) and isinstance(current, dict) and token in current:
            current = cast("dict[str, object]", current)[token]
        else:
            break
        if isinstance(current, dict) and isinstance((fields := cast("dict[str, Any]", current)).get("type"), str):
            part = fields
    return part


def media_ids(messages: Sequence[Message], kind: MediaKind) -> frozenset[str]:
    """Return the ids of every ``kind`` media item in ``messages``, for a rejection that names the kind alone."""
    return frozenset(item.id for message in messages for item_kind, item in media_items(message) if item_kind == kind)


def _has_ssl_cert_verification_error(error: BaseException, *extra_types: type[BaseException]) -> bool:
    """Return whether ``error`` or any chained cause (including suppressed context) is a TLS cert error."""
    cert_types = (ssl.SSLCertVerificationError, *extra_types)
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        if isinstance(current, cert_types):
            return True
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return False


def _visible_chain(error: BaseException) -> Iterator[BaseException]:
    """Yield the error and each cause it shows, explicit or implicit, once; a suppressed context ends the chain."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or (None if current.__suppress_context__ else current.__context__)
