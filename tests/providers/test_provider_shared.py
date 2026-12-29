"""The error classification, ``extra_kwargs`` parsing, and turn timing every provider family shares."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import UTC, datetime
from types import MappingProxyType, SimpleNamespace
from typing import Any

import httpx
import pytest

from mindroom.llm.errors import (
    QUOTA_EXHAUSTED,
    TOKENS_PER_MINUTE,
    TRANSPORT_TIMEOUT,
    AuthenticationFailed,
    ContextWindowExceeded,
    InvalidRequest,
    ModelSafeguardRefusal,
    ProviderError,
    ProviderUnavailable,
    RateLimited,
)
from mindroom.llm.message_meta import ModelProvenance
from mindroom.llm.messages import Message
from mindroom.llm.provider import (
    ModelIdentity,
    ReasoningDelta,
    StreamProgress,
    TextDelta,
    ToolCallReady,
    TurnCompleted,
    UsageReported,
)
from mindroom.llm.usage import MessageMetrics, TokenCounts
from mindroom.providers.anthropic.settings import ClaudeSettings
from mindroom.providers.assistant_turn import TurnTimer, finished_turn, stamp_finished_turn
from mindroom.providers.errors import classify_provider_error, provider_failure, retry_after_seconds
from mindroom.providers.extra_kwargs import settings_from_extra_kwargs, settings_params
from mindroom.providers.gemini.settings import GeminiSettings
from mindroom.providers.ollama.settings import OllamaSettings
from mindroom.providers.openai.settings import ChatSettings, ResponsesSettings
from mindroom.providers.wire_options import (
    merge_body_layers,
    merge_headers,
    non_secret_routing_headers,
    non_secret_routing_query,
)
from tests.providers.bare_adapter import patch_turn_clock

# OpenAI's 429 for a request larger than the account's tokens-per-minute limit.
_REQUEST_TOO_LARGE = (
    "Request too large for gpt-6-astra in organization org-test on tokens per min (TPM): Limit 30000, "
    "Requested 50000. The input or output tokens must be reduced in order to run successfully."
)


@pytest.mark.parametrize(
    ("status", "message", "code", "expected", "retryable"),
    [
        (429, "slow down", None, RateLimited, True),
        # Context-window wording on a 429 other than "Request too large" is still a rate limit, such as Bedrock's.
        (429, "Too many tokens, please wait before trying again.", None, RateLimited, True),
        (429, "Rate limit reached for gpt-6-astra on tokens per min (TPM).", "rate_limit_exceeded", RateLimited, True),
        (529, "Overloaded", None, ProviderUnavailable, True),
        (503, "overloaded_error: the model is busy", None, ProviderUnavailable, True),
        (400, "The input token count exceeds the maximum number of tokens allowed", None, ContextWindowExceeded, False),
        (400, "too long", "context_length_exceeded", ContextWindowExceeded, False),
        (None, "prompt is too long", None, ContextWindowExceeded, False),
        (500, "context window service unavailable", None, ProviderUnavailable, True),
        # llama.cpp sends an input larger than its physical batch, such as an embedding, with a 500.
        (
            500,
            "input (9000 tokens) is too large to process. increase the physical batch size (current batch size: 512)",
            None,
            ContextWindowExceeded,
            False,
        ),
        (503, "The model is overloaded", None, ProviderUnavailable, True),
        (409, "conflict", None, ProviderUnavailable, True),
        (400, "Invalid JSON payload received.", None, InvalidRequest, False),
        (404, "model not found", None, InvalidRequest, False),
        (413, "payload", None, InvalidRequest, False),
        # A client-error status outranks a transient name, which Ollama's OpenAI-compatible endpoint gives every status
        # but 400 and 404.
        (413, "request body must not exceed 32 MiB", "api_error", InvalidRequest, False),
        (403, "Forbidden", "api_error", ProviderError, False),
        (401, "invalid api key", None, AuthenticationFailed, False),
        (403, "Permission denied", None, ProviderError, False),
        (
            403,
            "Your API key does not have permission to use the specified resource.",
            None,
            AuthenticationFailed,
            False,
        ),
        (400, "API key not valid. Please pass a valid API key.", None, AuthenticationFailed, False),
        (400, "401 Unauthorized: invalid API key", "400", AuthenticationFailed, False),
        (400, "Unauthorized", "failed_to_download_image", InvalidRequest, False),
        (400, "Timeout downloading 'https://media.test/auth/map.webp'", "400", InvalidRequest, False),
        (503, "authentication service overloaded", None, ProviderUnavailable, True),
        (520, "origin error", None, ProviderUnavailable, True),
        (524, "A timeout occurred", None, ProviderUnavailable, True),
        (501, "not implemented", None, ProviderUnavailable, True),
        (418, "teapot", None, ProviderError, False),
        (None, "Upstream idle timeout exceeded", None, ProviderUnavailable, True),
        (None, "Upstream request timeout exceeded", None, ProviderUnavailable, True),
        (None, "The stream failed", "Upstream_Error", ProviderUnavailable, True),
        (None, "The stream failed", "UPSTREAM_TIMEOUT", ProviderUnavailable, True),
        (400, "Upstream idle timeout exceeded", "upstream_error", InvalidRequest, False),
        (400, "thinking.budget_tokens must be less than max_tokens", None, InvalidRequest, False),
        (400, "The token budget has been exceeded", "token_budget_exceeded", InvalidRequest, False),
        (400, "Thinking budget exceeded", "custom_thinking_budget_exceeded", InvalidRequest, False),
        (400, "The request exceeds the budget of 8192 output tokens", None, InvalidRequest, False),
        (400, "The request exceeds the budget of 8,192 tokens", None, InvalidRequest, False),
        (400, "Reasoning budget has been exceeded", None, InvalidRequest, False),
        (400, "Output budget exceeded", None, InvalidRequest, False),
        (429, "Resource has been exhausted (e.g. check quota).", "RESOURCE_EXHAUSTED", RateLimited, True),
    ],
)
def test_statuses_and_wording_classify_the_same_for_every_family(
    status: int | None,
    message: str,
    code: str | None,
    expected: type[ProviderError],
    retryable: bool,
) -> None:
    """One rule decides retryability, context-window failures, and invalid requests for every adapter."""
    error = classify_provider_error(message, provider="Test", status_code=status, code=code)

    assert type(error) is expected
    assert (error.retryable, error.status_code, error.provider_code, error.provider) == (
        retryable,
        status,
        code,
        "Test",
    )
    assert error.code is None
    assert str(error) == message


@pytest.mark.parametrize(
    ("headers", "seconds"),
    [
        ({"retry-after": "2.5"}, 2.5),
        ({"Retry-After": " 7 "}, 7.0),
        ({"retry-after-ms": "30000", "retry-after": "1"}, 30.0),
        ({"Retry-After-Ms": "250"}, 0.25),
        ({"retry-after-ms": "soon", "retry-after": "4"}, 4.0),
        ({"retry-after": "0"}, 0.0),
        ({"retry-after": "-1"}, None),
        ({"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}, 30.0),
        ({"Retry-After": "Wed, 21 Oct 2026 07:27:00 GMT"}, 0.0),
        ({"retry-after": "next Tuesday"}, None),
        ({}, None),
    ],
)
def test_a_retry_after_header_is_read_as_the_sdks_read_it(headers: dict[str, str], seconds: float | None) -> None:
    """Azure's ``retry-after-ms`` wins, an HTTP date counts the seconds until it, and an unreadable value is no hint."""
    now = datetime(2026, 10, 21, 7, 27, 30, tzinfo=UTC)
    assert retry_after_seconds(headers, now=now) == seconds


@pytest.mark.parametrize("status", [429, 413, None])
def test_a_request_above_the_tokens_per_minute_limit_is_too_large_not_rate_limited(status: int | None) -> None:
    """Only a smaller request passes, and the marker keeps its reply from blaming the context window.

    Groq sends it with a 413 and the same ``rate_limit_exceeded`` code.
    """
    error = classify_provider_error(_REQUEST_TOO_LARGE, provider="Test", status_code=status, code="rate_limit_exceeded")

    assert (type(error), error.retryable, error.code, error.provider_code, error.status_code) == (
        ContextWindowExceeded,
        False,
        TOKENS_PER_MINUTE,
        "rate_limit_exceeded",
        status,
    )


def test_a_code_the_provider_sent_never_reads_as_a_mindroom_marker() -> None:
    """A server that names its failure ``timeout`` sent no transport timeout, which only MindRoom's marker reports."""
    error = classify_provider_error("upstream busy", provider="Test", status_code=500, code=TRANSPORT_TIMEOUT)

    assert (type(error), error.code, error.provider_code) == (ProviderUnavailable, None, TRANSPORT_TIMEOUT)


@pytest.mark.parametrize(
    ("status", "code", "error_type"),
    [
        (429, "insufficient_quota", "insufficient_quota"),
        (429, "credit_balance_exhausted", None),
        (429, "organization_spend_limit_exceeded", None),
        (429, "project_spend_limit_exceeded", None),
        (429, "organization_usage_limit_exceeded", None),
        (None, "insufficient_quota", None),
        (None, None, "insufficient_quota"),
    ],
)
def test_an_account_out_of_credit_or_past_its_limits_fails_at_once(
    status: int | None,
    code: str | None,
    error_type: str | None,
) -> None:
    """No wait lets the request through until the account's billing or limits change, so the error is final."""
    message = "You exceeded your current quota, please check your plan and billing details."
    error = classify_provider_error(message, provider="Test", status_code=status, code=code, error_type=error_type)

    assert (type(error), error.retryable, error.code, error.provider_code) == (
        ProviderError,
        False,
        QUOTA_EXHAUSTED,
        code,
    )
    assert (str(error), error.status_code) == (message, status)


@pytest.mark.parametrize(
    ("message", "code", "error_type"),
    [
        ("The request exceeds the trial's agent budget", "forall_budget_exceeded", None),
        ("The request exceeds the trial's agent budget", None, None),
        ("The request exceeds the organization's daily budget of 8192 tokens", None, None),
        ("The request exceeds its monthly spending budget", None, None),
        ("Monthly output budget exceeded", None, None),
        ("Budget has been exceeded", "budget_exceeded", None),
        ("Budget has been exceeded", None, None),
        ("Not allowed", "Spend_Limit_Exceeded", None),
        ("Not allowed", None, "PROJECT_QUOTA_EXCEEDED"),
        ("Insufficient credits", None, None),
        ("Insufficient balance", None, None),
    ],
)
def test_a_proxy_budget_denial_is_quota_exhaustion(
    message: str,
    code: str | None,
    error_type: str | None,
) -> None:
    """A budget denial using HTTP 400 is final, just like a billing stop at other statuses."""
    error = classify_provider_error(message, provider="Test", status_code=400, code=code, error_type=error_type)

    assert (type(error), error.retryable, error.code, error.provider_code) == (
        ProviderError,
        False,
        QUOTA_EXHAUSTED,
        code,
    )


@pytest.mark.parametrize(
    ("code", "error_type"),
    [
        ("TOKEN_BUDGET_EXCEEDED", None),
        (None, "proxy_thinking_budget_exceeded"),
        ("output_budget_exceeded", "proxy_reasoning_budget_exceeded"),
    ],
)
def test_a_generation_budget_name_outranks_generic_budget_wording(code: str | None, error_type: str | None) -> None:
    """A per-request generation budget does not mean the account is out of credit."""
    error = classify_provider_error(
        "Budget has been exceeded",
        provider="Test",
        status_code=400,
        code=code,
        error_type=error_type,
    )

    assert (type(error), error.retryable, error.code, error.provider_code) == (InvalidRequest, False, None, code)


@pytest.mark.parametrize(
    ("message", "status", "code", "error_type"),
    [
        # OpenRouter's account or API key without credit, whose code is the status, on an HTTP error and on an error
        # event inside a stream.
        ("Insufficient credits. Add more using https://openrouter.ai/credits", 402, "402", None),
        ("Insufficient credits. Add more using https://openrouter.ai/credits", None, "402", None),
        # The status outranks wording that names the credentials, as OpenRouter's error docs word its 402.
        ("Your account or API key has insufficient credits. Add more credits and retry the request.", 402, "402", None),
        # DeepSeek's account without balance, whose type and code name no billing failure.
        ("Insufficient Balance", 402, "invalid_request_error", "unknown_error"),
    ],
)
def test_a_payment_required_status_fails_at_once_as_a_billing_stop(
    message: str,
    status: int | None,
    code: str | None,
    error_type: str | None,
) -> None:
    """Every provider that sends a 402 means the account cannot pay for the request, which no retry changes."""
    error = classify_provider_error(message, provider="Test", status_code=status, code=code, error_type=error_type)

    assert (type(error), error.retryable, error.code, error.provider_code, str(error)) == (
        ProviderError,
        False,
        QUOTA_EXHAUSTED,
        code,
        message,
    )


@pytest.mark.parametrize(
    ("code", "message", "expected", "marker"),
    [
        ("1113", "Insufficient balance or no resource package. Please recharge.", ProviderError, QUOTA_EXHAUSTED),
        (
            "1309",
            "Your GLM Coding Plan package has expired and is temporarily unavailable. You can resume using it after "
            "renewing the subscription on the official website. https://z.ai/subscribe",
            ProviderError,
            QUOTA_EXHAUSTED,
        ),
        (
            "1314",
            "Your enterprise package has expired. Please contact your enterprise administrator.",
            ProviderError,
            QUOTA_EXHAUSTED,
        ),
        # A limit that resets stays a rate limit, even once no balance or spend limit is left for extra usage.
        (
            "1316",
            "Usage limit reached for the past 5 hours. Insufficient balance for extra usage. Resets at 2026-10-29 18:00:00.",
            RateLimited,
            None,
        ),
        (
            "1321",
            "Usage limit reached for the past 7 days. Extra usage is not available due to monthly spend limit. Resets at "
            "2026-11-02 09:00:00.",
            RateLimited,
            None,
        ),
        ("1302", "Rate limit reached for requests", RateLimited, None),
    ],
)
def test_a_z_ai_429_fails_at_once_only_when_its_code_says_the_account_cannot_pay(
    code: str,
    message: str,
    expected: type[ProviderError],
    marker: str | None,
) -> None:
    """Z.ai sends every refusal of its account with a 429, and only its business code tells which a wait lets through."""
    error = classify_provider_error(message, provider="ZAI", status_code=429, code=code)

    assert (type(error), error.code, error.provider_code) == (expected, marker, code)


@pytest.mark.parametrize(
    ("message", "code", "error_type", "expected"),
    [
        ("Slow down", None, "rate_limit_error", RateLimited),
        ("Slow down", "rate_limit_exceeded", None, RateLimited),
        ("Rate limit exceeded: free-models-per-min", "429", None, RateLimited),
        ("Slow down", "529", None, ProviderUnavailable),
        ("An error occurred.", "server_error", None, ProviderUnavailable),
        ("Unexpected upstream failure", None, "api_error", ProviderUnavailable),
        ("Overloaded", None, "overloaded_error", ProviderUnavailable),
        ("Our servers are currently overloaded. Please try again later.", None, None, ProviderUnavailable),
        # A retry cannot make the request fit, so the context window outranks a transient name, not a status.
        ("This model's maximum context length is 128000 tokens.", None, "api_error", ContextWindowExceeded),
        ("This model's maximum context length is 128000 tokens.", "503", None, ProviderUnavailable),
        (
            "{'type': 'error', 'error': {'type': 'authentication_error', 'message': 'invalid x-api-key'}}",
            None,
            "authentication_error",
            AuthenticationFailed,
        ),
        ("invalid x-api-key", None, "authentication_error", AuthenticationFailed),
        ("Bad block", None, "invalid_request_error", ProviderError),
        ("An error occurred.", "invalid_prompt", None, ProviderError),
        ("Failed to download image: 401 Unauthorized", None, None, InvalidRequest),
        ("Failed to download image: 401 Unauthorized", "upstream_error", None, InvalidRequest),
        ("Invalid API key", "upstream_error", None, AuthenticationFailed),
        # Only whole words of the auth family name the credentials.
        ("Not authorized to invoke this model", None, "invalid_request_error", AuthenticationFailed),
        ("'author' is not of type 'string'", None, "invalid_request_error", ProviderError),
        ("The oauth2 scope list is empty", None, "invalid_request_error", ProviderError),
        ("The token authority is unknown", None, "invalid_request_error", ProviderError),
        ("invalid_auth: the access token was revoked", None, "invalid_request_error", AuthenticationFailed),
        ("Unauthorised to invoke this model", None, "invalid_request_error", AuthenticationFailed),
    ],
)
def test_an_error_event_without_a_status_is_classified_by_its_name_and_wording(
    message: str,
    code: str | None,
    error_type: str | None,
    expected: type[ProviderError],
) -> None:
    """An event inside a stream that already succeeded follows the same precedence as an HTTP error."""
    error = classify_provider_error(message, provider="Test", code=code, error_type=error_type)

    assert type(error) is expected
    assert (error.status_code, error.code, error.provider_code) == (None, None, code)


_CYBERSECURITY_REFUSAL = (
    "This content was flagged for possible cybersecurity risk. If this seems wrong, try rephrasing your request. "
    "If you\u2019re doing authorized security work that requires more cyber permissive safeguards, "
    "apply for Daybreak access."
)


@pytest.mark.parametrize(
    ("status", "message", "expected"),
    [
        (400, _CYBERSECURITY_REFUSAL, ModelSafeguardRefusal),
        (403, _CYBERSECURITY_REFUSAL, ModelSafeguardRefusal),
        (None, _CYBERSECURITY_REFUSAL, ModelSafeguardRefusal),
        (400, "Flagged content. Apply for access if you are doing authorised security work.", InvalidRequest),
        (403, "Not authorized to invoke this model", AuthenticationFailed),
        (403, "Not authorised to invoke this model", AuthenticationFailed),
        (403, "error: not_authorized", AuthenticationFailed),
        (403, "error: not-authorized", AuthenticationFailed),
        (403, "This key isn't authorized for this model", AuthenticationFailed),
        (403, "Your credentials aren't authorized for this endpoint", AuthenticationFailed),
        (403, "This request cannot be authorized", AuthenticationFailed),
        (403, "The request could not be authorized", AuthenticationFailed),
        (403, "Unauthorized request", AuthenticationFailed),
        (403, "Unauthorised request", AuthenticationFailed),
        (403, "Authentication failed", AuthenticationFailed),
        (403, "Authorization failed", AuthenticationFailed),
        (403, "invalid_auth: token expired", AuthenticationFailed),
        (400, "invalid api key", AuthenticationFailed),
        (400, "invalid x-api-key header", AuthenticationFailed),
    ],
)
def test_positive_authorized_wording_is_not_classified_as_authentication_failure(
    status: int | None,
    message: str,
    expected: type[ProviderError],
) -> None:
    """Policy refusals mentioning authorized work stay non-auth errors, while real auth wording still fails auth."""
    error = classify_provider_error(message, provider="Test", status_code=status)

    assert type(error) is expected


@pytest.mark.parametrize(
    ("message", "code", "expected"),
    [
        ("x", "context_length_exceeded", ContextWindowExceeded),
        ("Request too large for gpt-6-astra", None, ContextWindowExceeded),
        ("This request would exceed the context window", None, ContextWindowExceeded),
        ("input length and `max_tokens` exceed context limit: 197000 + 8192 > 200000", None, ContextWindowExceeded),
        ("the request exceeds the available context size, try increasing it", None, ContextWindowExceeded),
        (
            "Unable to submit request because the input token count is 106244 but model only supports up to 65536.",
            None,
            ContextWindowExceeded,
        ),
        # Bedrock's ValidationException for input and requested output tokens above the model's quota.
        ("Input is too long for requested model.", None, ContextWindowExceeded),
        # Neither Vertex AI's empty-text rejection, which opens the same way, nor an invented limit that closes the same
        # way is about the window.
        ("Unable to submit request because it has an empty text parameter.", None, InvalidRequest),
        ("This model only supports up to 3 images per request.", None, InvalidRequest),
        ("max_tokens must be positive", None, InvalidRequest),
        ("The context size of a slot must be a positive number", None, InvalidRequest),
    ],
)
def test_context_window_detection_reads_the_code_and_the_wording(
    message: str,
    code: str | None,
    expected: type[ProviderError],
) -> None:
    """The shared markers cover the wording every provider uses for an input that does not fit."""
    assert type(classify_provider_error(message, provider="Test", status_code=400, code=code)) is expected


def test_transport_failures_are_retryable_connection_errors() -> None:
    """A failure before any response is retryable and names its cause."""
    error = provider_failure(httpx.ConnectError("connection refused"), provider="Test")

    assert type(error) is ProviderUnavailable
    assert (error.retryable, error.status_code, error.code, str(error)) == (
        True,
        None,
        "connection_error",
        "connection refused",
    )
    read_error = provider_failure(httpx.ReadError(""), provider="Test")
    assert read_error is not None
    assert str(read_error) == "ReadError"


class _LoginRefreshError(Exception):
    """A login helper's own error, as a CLI login refresh raises it."""


def _wrapped(cause: Exception, *, suppress: bool = False) -> _LoginRefreshError:
    """Return a login helper's error raised ``from cause``, or ``from None`` with ``cause`` as its context."""
    wrapped = _LoginRefreshError(f"refresh failed: {cause}")
    if suppress:
        wrapped.__context__ = cause
        wrapped.__suppress_context__ = True
    else:
        wrapped.__cause__ = cause
    return wrapped


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (_wrapped(httpx.ConnectError("connection refused")), "connection_error"),
        (_wrapped(httpx.ReadTimeout("timed out")), TRANSPORT_TIMEOUT),
        (_wrapped(ConnectionResetError(104, "reset")), "connection_error"),
        (_wrapped(_wrapped(TimeoutError())), TRANSPORT_TIMEOUT),
    ],
    ids=["refused", "read-timeout", "reset", "nested-timeout"],
)
def test_a_transport_failure_wrapped_in_another_error_is_still_retryable(error: Exception, code: str) -> None:
    """The cause chain decides, so an SDK or login helper that wraps a network failure keeps it transient."""
    failure = provider_failure(error, provider="Test")

    assert type(failure) is ProviderUnavailable
    assert (failure.code, str(failure)) == (code, str(error))


@pytest.mark.parametrize(
    "error",
    [
        _wrapped(httpx.ConnectError("connection refused"), suppress=True),
        ValueError("invalid literal"),
        OSError("disk full"),
    ],
    ids=["suppressed-cause", "unrelated", "bare-os-error"],
)
def test_only_a_transport_failure_is_normalized_as_one(error: Exception) -> None:
    """A suppressed cause, or an error with no network failure behind it, is left to the adapter's own mapping."""
    assert provider_failure(error, provider="Test") is None


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(httpx.ReadTimeout(""), id="http-read"),
        pytest.param(httpx.PoolTimeout(""), id="http-pool"),
        pytest.param(TimeoutError(), id="socket"),
    ],
)
def test_transport_timeouts_carry_the_timeout_code(failure: Exception) -> None:
    """A timeout before any response is retryable and says it timed out by its code, whatever its text."""
    error = provider_failure(failure, provider="Test")

    assert type(error) is ProviderUnavailable
    assert (error.retryable, error.code) == (True, TRANSPORT_TIMEOUT)


def test_google_auth_transport_and_retryable_refresh_errors_have_no_network_code() -> None:
    """Google auth transport/refresh failures stay retryable with code None; unwrapped requests SSLError falls through."""
    import requests.exceptions  # noqa: PLC0415
    from google.auth import exceptions as google_auth  # noqa: PLC0415

    refresh_503 = provider_failure(
        google_auth.RefreshError("HTTP 503 Service Unavailable", retryable=True),
        provider="VertexAI",
    )
    assert type(refresh_503) is ProviderUnavailable
    assert (refresh_503.retryable, refresh_503.code) == (True, None)

    metadata_503 = google_auth.RefreshError("Failed to retrieve metadata token")
    metadata_503.__cause__ = google_auth.TransportError("503 Service Unavailable")
    metadata_err = provider_failure(metadata_503, provider="VertexAI")
    assert type(metadata_err) is ProviderUnavailable
    assert (metadata_err.retryable, metadata_err.code) == (True, None)

    dns_cause = requests.exceptions.ConnectionError("Failed to resolve 'oauth2.googleapis.com'")
    dns_wrapped = google_auth.TransportError(dns_cause)
    dns_wrapped.__cause__ = dns_cause
    dns_err = provider_failure(dns_wrapped, provider="VertexAI")
    assert type(dns_err) is ProviderUnavailable
    assert (dns_err.retryable, dns_err.code) == (True, None)

    assert provider_failure(requests.exceptions.SSLError("certificate verify failed"), provider="VertexAI") is None


@dataclass(frozen=True, slots=True, kw_only=True)
class _Settings:
    api_key: str | None = None
    timeout: float | None = None
    client_params: dict[str, Any] | None = None
    stop: list[str] | None = None


def test_unknown_extra_kwargs_fail_with_the_accepted_keys() -> None:
    """Unknown keys fail at construction and the message lists what the settings type takes."""
    with pytest.raises(
        ValueError,
        match=r"Unsupported extra_kwargs for provider 'test': retries, zzz; remove or correct them\. Accepted keys: ",
    ) as info:
        settings_from_extra_kwargs(_Settings, {"zzz": 1, "retries": 2, "timeout": 3}, provider="test")

    assert str(info.value).endswith("Accepted keys: api_key, client_params, stop, timeout")


def test_accepted_keys_narrow_the_declared_fields_per_route() -> None:
    """A route may accept a subset of a shared settings type; keys outside it fail like undeclared ones."""
    with pytest.raises(ValueError, match="timeout") as info:
        settings_from_extra_kwargs(_Settings, {"timeout": 3}, provider="test", accepted={"api_key", "unknown"})

    assert str(info.value).endswith("Accepted keys: api_key")
    assert settings_from_extra_kwargs(_Settings, {"api_key": "k"}, provider="test", accepted={"api_key"}).api_key == "k"


def test_authored_containers_are_copied_and_opaque_values_kept() -> None:
    """Request building may mutate the parsed settings without touching the config; credentials pass through."""
    transport = httpx.MockTransport(lambda _request: httpx.Response(200))
    authored = {"client_params": {"transport": transport, "headers": {"a": "b"}}, "stop": ["x"]}

    settings = settings_from_extra_kwargs(_Settings, authored, provider="test")

    assert settings.client_params is not None
    assert settings.client_params["transport"] is transport
    assert settings.client_params["headers"] == {"a": "b"}
    assert settings.client_params["headers"] is not authored["client_params"]["headers"]
    assert settings.stop == ["x"]
    assert settings.stop is not authored["stop"]
    assert settings_from_extra_kwargs(_Settings, None, provider="test") == _Settings()


@pytest.mark.parametrize("now", [126.600000001, 126.750000001, 65_533.875000001])
def test_patch_turn_clock_keeps_exact_offsets(monkeypatch: pytest.MonkeyPatch, now: float) -> None:
    """Synthetic ticks are still exact when the spacing between floats doubles."""
    monkeypatch.setattr("tests.providers.bare_adapter.monotonic", lambda: now)
    offsets = (0.0, 0.25, 0.5, 0.875, 1.0)
    patch_turn_clock(monkeypatch, *offsets)

    timer = TurnTimer(started=now)
    timer.output(TextDelta("tick"))
    first = timer.first_output_at
    assert first is not None
    assert first > now
    for offset in offsets[1:]:
        timer.output(TextDelta("tick"))
        assert timer.last_decode_at is not None
        assert timer.last_decode_at - first == offset


_CALL = {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}


@pytest.mark.parametrize(
    "output",
    [TextDelta("Hi"), ReasoningDelta("Hmm"), ToolCallReady(_CALL)],
    ids=["text", "reasoning", "tool_call"],
)
def test_a_turn_is_timed_from_its_first_output(output: TextDelta | ReasoningDelta | ToolCallReady) -> None:
    """Text, reasoning, and a complete tool call are output; usage, progress, and later output leave the time alone.

    A provider chunk without events passes on as progress.
    """
    timer = TurnTimer()
    usage = UsageReported(MessageMetrics(), final=False)

    assert [*timer.chunk([usage]), *timer.chunk([])] == [usage, StreamProgress()]
    assert timer.first_output_at is None
    assert list(timer.chunk([output])) == [output]
    first_output_at = timer.first_output_at
    assert first_output_at is not None
    if isinstance(output, ToolCallReady):
        assert (timer.first_decode_at, timer.last_decode_at, timer.decode_chunks) == (None, None, 0)
    assert timer.output(TextDelta("more")) == TextDelta("more")
    message = Message(role="assistant", content="Hi")
    stamp_finished_turn(message, ModelIdentity(id="m", provider="P"), timer)

    assert timer.first_output_at == first_output_at
    assert message.metrics.time_to_first_token == first_output_at - timer.started
    assert 0 <= message.metrics.time_to_first_token <= message.metrics.duration <= time.monotonic() - timer.started
    assert message.provider_data is None
    assert message.meta.model == ModelProvenance("m", "P")


@pytest.mark.parametrize("empty", [TextDelta(""), ReasoningDelta("")], ids=["text", "reasoning"])
def test_empty_deltas_are_not_timed_output(empty: TextDelta | ReasoningDelta) -> None:
    """An empty delta is passed through but cannot start TTFT or contribute a decode chunk."""
    timer = TurnTimer()

    assert list(timer.chunk([empty])) == [empty]
    assert (timer.first_output_at, timer.first_decode_at, timer.last_decode_at) == (None, None, None)
    assert timer.decode_chunks == 0
    assert not timer.saw_reasoning


@pytest.mark.parametrize(
    ("first", "span", "reasoning_tokens", "decode_tokens"),
    [
        (TextDelta("Hi"), 0.125, 0, 10),
        (TextDelta("Hi"), None, 0, 0),
        (TextDelta("Hi"), 0.01, 0, 0),
        (ToolCallReady(_CALL), None, 0, 0),
        (TextDelta("Hi"), 0.125, 6, 4),
        (ReasoningDelta("Plan"), 0.125, 6, 10),
        (TextDelta("Hi"), 0.125, 9, 0),
    ],
    ids=["text", "single", "burst", "tool-call-only", "hidden-reasoning", "streamed-reasoning", "one-visible-token"],
)
def test_decode_only_times_measurable_output(
    first: TextDelta | ReasoningDelta | ToolCallReady,
    span: float | None,
    reasoning_tokens: int,
    decode_tokens: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Timing covers only the output window, and the numerator excludes reasoning not in that window."""
    clock = iter((0.5, 2.0) if span is None else (0.5, 0.5 + span, 2.0))
    monkeypatch.setattr("mindroom.providers.assistant_turn.time", SimpleNamespace(monotonic=clock.__next__))
    timer = TurnTimer(started=0.0)
    metrics = MessageMetrics(tokens=TokenCounts(output_tokens=10, reasoning_tokens=reasoning_tokens))

    timer.output(first)
    if span is not None:
        timer.output(TextDelta(" there"))
    timer.output(UsageReported(metrics))
    stamp_finished_turn(Message(role="assistant", metrics=metrics), ModelIdentity(id="m", provider="P"), timer)

    assert (metrics.time_to_first_token, metrics.duration) == (0.5, 2.0)
    assert metrics.decode_duration == (span if decode_tokens else None)
    assert metrics.decode_output_tokens == decode_tokens


@pytest.mark.parametrize("native", [None, 0.125], ids=["fallback", "native"])
def test_audio_tokens_need_native_decode_timing(monkeypatch: pytest.MonkeyPatch, native: float | None) -> None:
    """A text stream's measured span does not account for billed audio output tokens."""
    clock = iter((0.5, 0.75, 2.0))
    monkeypatch.setattr("mindroom.providers.assistant_turn.time", SimpleNamespace(monotonic=clock.__next__))
    timer = TurnTimer(started=0.0, native_decode_duration=native)
    timer.output(TextDelta("Hi"))
    timer.output(TextDelta(" there"))
    metrics = MessageMetrics(tokens=TokenCounts(output_tokens=10, audio_output_tokens=6))

    stamp_finished_turn(Message(role="assistant", metrics=metrics), ModelIdentity(id="m", provider="P"), timer)

    assert (metrics.decode_duration, metrics.decode_output_tokens) == (native, 10 if native is not None else 0)


@pytest.mark.parametrize("split", [False, True], ids=["one-chunk", "two-chunks"])
def test_decode_counts_chunks_not_output_events(monkeypatch: pytest.MonkeyPatch, *, split: bool) -> None:
    """Reasoning and text from the same chunk count as one sample."""
    clock = iter((0.5, 0.75, 2.0) if split else (0.5, 2.0))
    monkeypatch.setattr("mindroom.providers.assistant_turn.time", SimpleNamespace(monotonic=clock.__next__))
    timer = TurnTimer(started=0.0)
    events = [ReasoningDelta("Plan."), TextDelta("Hi.")]
    chunks = [[event] for event in events] if split else [events]

    assert [event for chunk in chunks for event in timer.chunk(chunk)] == events
    assert timer.decode_chunks == len(chunks)
    message = Message(role="assistant", metrics=MessageMetrics(tokens=TokenCounts(output_tokens=5)))
    stamp_finished_turn(message, ModelIdentity(id="m", provider="P"), timer)

    assert (timer.first_decode_at, timer.last_decode_at, timer.saw_reasoning) == (0.5, 0.75 if split else 0.5, True)
    metrics = message.metrics
    assert metrics.time_to_first_token == 0.5
    assert (metrics.decode_duration, metrics.decode_output_tokens) == ((0.25, 5) if split else (None, 0))


def test_chunk_events_share_an_arrival_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """Consumer latency between deltas from the same chunk does not extend the decode window."""
    now = 0.5
    monkeypatch.setattr("mindroom.providers.assistant_turn.time", SimpleNamespace(monotonic=lambda: now))
    timer = TurnTimer(started=0.0)
    reasoning, text = ReasoningDelta("Plan."), TextDelta("Hi.")
    events = timer.chunk([reasoning, text])

    assert next(events) == reasoning
    now = 2.0
    assert list(events) == [text]

    assert (timer.first_output_at, timer.first_decode_at, timer.last_decode_at) == (0.5, 0.5, 0.5)


@pytest.mark.parametrize(
    ("usage", "reported"),
    [(None, False), (MessageMetrics(), False), (MessageMetrics(tokens=TokenCounts(output_tokens=3)), True)],
    ids=["no-usage", "zero-counters", "counters"],
)
def test_a_finished_turn_reports_usage_only_when_a_counter_is_not_zero(
    usage: MessageMetrics | None,
    reported: bool,
) -> None:
    """A usage report whose counters are all zero is one the provider did not make, so the turn ends without one."""
    events = finished_turn(
        ModelIdentity(id="m", provider="P"),
        TurnTimer(),
        content="Hi",
        tool_calls=(),
        usage=usage,
        stop_reason="end",
    )

    completed = events[-1]
    assert isinstance(completed, TurnCompleted)
    assert completed.message.metrics.duration is not None
    assert events[:-1] == ([UsageReported(completed.message.metrics)] if reported else [])


def test_header_layers_are_last_wins_without_rewriting_header_values() -> None:
    """Known names get SDK casing; empty strings and whitespace still reach the SDK unchanged."""
    defaults = {"openai-organization": "first", "X-Route": "default", "X-Absent": None}
    assert merge_headers(defaults) == {"OpenAI-Organization": "first", "X-Route": "default"}
    headers = merge_headers(defaults, {"OPENAI-ORGANIZATION": "", "x-route": " alt "})
    assert headers == {"OpenAI-Organization": "", "x-route": " alt "}


def test_routing_filters_discard_transport_secrets_and_dynamic_nonrouting_headers() -> None:
    """Static custom routing survives, but an arbitrary per-turn header cannot become a cache dimension."""
    headers = {
        "X-Route": "route",
        "OPENAI-PROJECT": "old",
        "openai-project": "project",
        "Anthropic-Workspace-ID": "workspace",
        "Session_ID": "thread",
        "AUTHORIZATION": "placeholder",
        "X-Goog-API-Key": "placeholder",
        "Proxy-Authorization": "placeholder",
        "COOKIE": "placeholder",
        "X-Request-ID": "volatile",
        "X-Run": "volatile",
        "X-Run-ID": "volatile",
        "X-Trace": "volatile",
        "X-Portkey-Trace-ID": "volatile",
        "X-Title": "client label",
        "X-OpenRouter-Title": "client label",
        "HTTP-Referer": "https://client.test/",
        "TraceParent": "volatile",
        "X-Stainless-Test": "volatile",
    }
    known = {
        "openai-project": "project",
        "anthropic-workspace-id": "workspace",
        "session_id": "thread",
    }
    assert non_secret_routing_headers(headers) == known | {"x-route": "route"}
    assert non_secret_routing_headers(headers, dynamic=True, tracked={"x-run", "x-title"}) == known
    assert non_secret_routing_query({"KEY": "placeholder", "Access_Token": "placeholder", "version": [1, 2]}) == {
        "version": [1, 2],
    }


def test_body_layers_replace_a_nested_value_wholesale() -> None:
    """Extra body is a flat override, not a deep update."""
    assert merge_body_layers(
        {"reasoning": {"effort": "high"}, "model": "m"},
        None,
        {"reasoning": {"summary": "auto"}},
    ) == {
        "model": "m",
        "reasoning": {"summary": "auto"},
    }


@pytest.mark.parametrize("settings_type", [ChatSettings, ResponsesSettings, ClaudeSettings, OllamaSettings])
def test_settings_params_strip_unrecognized_transport_credentials(settings_type: type) -> None:
    """Unrecognized credential names in header/query maps never reach model parameters."""
    raw: dict[str, Any] = {
        "extra_headers": {"X-Tenant-Ticket": "placeholder"},
        "extra_query": {"vendor_pass": "placeholder"},
        "extra_body": {"cache": {"ttl": "1h"}},
    }
    args = {"max_tokens": None} if settings_type is ClaudeSettings else {}
    settings = settings_type(request_params=MappingProxyType(raw), **args)
    recorded = settings_params(settings)["request_params"]
    assert recorded == {"extra_body": {"cache": {"ttl": "1h"}}}
    recorded["extra_body"]["cache"]["ttl"] = "5m"
    assert raw["extra_body"]["cache"]["ttl"] == "1h"
    assert raw["extra_headers"] == {"X-Tenant-Ticket": "placeholder"}
    assert raw["extra_query"] == {"vendor_pass": "placeholder"}


def test_gemini_settings_params_strip_http_headers_in_both_spellings() -> None:
    """Gemini request options can carry header credentials independently of the SDK client."""
    headers = {"X-Tenant-Ticket": "placeholder"}
    options = MappingProxyType({"headers": headers, "timeout": 1000, "asyncClientArgs": {"headers": headers}})
    settings = GeminiSettings(
        generation_config=MappingProxyType({"http_options": options, "temperature": 0.5}),
        generative_model_kwargs={"httpOptions": options},
    )
    summarized = settings_params(settings)
    assert summarized["generation_config"] == {"http_options": {"timeout": 1000}, "temperature": 0.5}
    assert summarized["generative_model_kwargs"] == {"httpOptions": {"timeout": 1000}}
    assert options["headers"] == {"X-Tenant-Ticket": "placeholder"}

    opaque = GeminiSettings(generation_config={"httpOptions": [["headers", headers]], "temperature": 0.5})
    assert settings_params(opaque)["generation_config"] == {"temperature": 0.5}
