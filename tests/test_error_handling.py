"""Tests for error handling module."""

import json
from pathlib import Path

import anthropic
import httpx
import httpx2
import openai
import pytest
from google.genai import errors as genai_errors
from ollama import ResponseError
from structlog.testing import capture_logs

from mindroom import constants
from mindroom.ai_runtime import EMPTY_RESPONSE_NOTICE
from mindroom.error_handling import (
    _MAX_ERROR_DETAIL_CHARS,
    _MAX_ERROR_SUMMARY_CHARS,
    _ReplyErrorInfo,
    describe_reply_error,
    empty_response_error_info,
    log_reply_error,
    minimal_mode_failure_message,
    model_error_labels,
    with_error_fallback,
)
from mindroom.llm.errors import (
    _MODEL_SAFEGUARD_REFUSAL_MESSAGE,
    CONNECTION_ERROR,
    MISSING_API_KEY,
    QUOTA_EXHAUSTED,
    SAFEGUARD_REFUSAL,
    STREAM_STALLED,
    TOKENS_PER_MINUTE,
    TRANSPORT_TIMEOUT,
    AuthenticationFailed,
    ContextWindowExceeded,
    InvalidRequest,
    ModelOutputLimitError,
    ModelSafeguardRefusal,
    ProviderError,
    ProviderUnavailable,
    RateLimited,
)
from mindroom.llm.usage import MessageMetrics
from mindroom.providers.anthropic import messages as anthropic_messages
from mindroom.providers.errors import classify_provider_error, missing_api_key_error
from mindroom.providers.gemini import adapter as gemini_adapter
from mindroom.providers.ollama import errors as ollama_errors
from mindroom.providers.openai.errors import provider_error
from mindroom.tool_system.runtime_context import detached_tool_scope
from mindroom.tool_system.worker_routing import build_tool_execution_identity


@pytest.mark.parametrize(
    "text",
    [
        "Invalid API key",
        "Error code: 401 - Unauthorized",
        "Rate limit exceeded",
        "Quota exceeded for this project",
        "Request timeout while reading the workspace",
        "{'type': 'error', 'error': {'type': 'overloaded_error', 'message': 'Overloaded'}}",
        "the api_key client option must be set",
    ],
)
def test_an_error_that_is_not_a_provider_error_shows_its_own_text(text: str) -> None:
    """Only a provider error's type reads as a provider failure; any other error's wording is shown, not classified."""
    assert describe_reply_error(RuntimeError(text)).plain_text == f"⚠️ {text}"


def test_output_limit_has_a_machine_readable_code() -> None:
    """Keep the runtime error kind while giving clients a specific, non-retryable code."""
    info = describe_reply_error(ModelOutputLimitError("The model hit its output token limit while reasoning."))
    assert info.to_wire() == {
        "kind": "runtime_error",
        "title": "Output token limit reached",
        "summary": "The model hit its output token limit while reasoning.",
        "code": "output_limit",
        "retryable": False,
        "fallback": "⚠️ The model hit its output token limit while reasoning.",
    }


def test_an_error_reply_redacts_secrets() -> None:
    """Error text is redacted before it becomes Matrix-visible reply text or structured error metadata."""
    error = AuthenticationFailed("Incorrect API key provided: sk-test-secret", provider="OpenAI Chat", status_code=401)

    info = describe_reply_error(error)
    message = info.plain_text

    assert message.startswith("❌ Authentication failed (OpenAI Chat): ")
    assert "[redacted]" in message
    assert "***redacted***" not in message
    assert "[redacted]" in info.summary
    assert "***redacted***" not in str(info.to_wire())
    assert "sk-test-secret" not in message
    assert "sk-test-secret" not in str(info.to_wire())
    assert info.detail is None


def test_model_safeguard_refusal_gives_actionable_guidance() -> None:
    """An explicit safeguard stop should not look like an empty model response."""
    error = ModelSafeguardRefusal(provider="Anthropic", usage=MessageMetrics())

    message = describe_reply_error(error).plain_text

    assert message == (
        "⚠️ Blocked by model safeguards — The model's safeguards blocked this request. "
        "Choose another model (/model list) or revise the prompt."
    )
    assert "stop_reason" not in message


def test_model_safeguard_refusal_includes_provider_code_when_present() -> None:
    """A safeguard refusal carrying a native provider code names that code in the user-facing message."""
    error = ModelSafeguardRefusal(provider="openrouter", usage=MessageMetrics(), provider_code="RECITATION")

    info = describe_reply_error(error, model_label="Neon")

    assert info.plain_text == (
        "⚠️ Blocked by model safeguards — Neon's safeguards blocked this request (RECITATION). "
        "Choose another model (/model list) or revise the prompt."
    )
    assert info.kind == "safeguard_refusal"
    assert info.code == "RECITATION"
    assert info.provider == "OpenRouter"
    assert info.retryable is False
    assert info.action is None


def test_only_the_typed_refusal_gets_the_refusal_reply() -> None:
    """An error that merely carries the refusal's text is no refusal, since every refusal reaches the reply typed."""
    error = RuntimeError(_MODEL_SAFEGUARD_REFUSAL_MESSAGE)

    assert describe_reply_error(error).plain_text == f"⚠️ {_MODEL_SAFEGUARD_REFUSAL_MESSAGE}"


_NETWORK_ERROR_MESSAGE = (
    "⏰ Network error or timeout — The model request failed with a network error or timeout. "
    "If this keeps happening, check the MindRoom host's internet connection."
)
# How the requests transport starts its report when the Google sign-in host cannot be reached.
_OAUTH_HOST_UNREACHABLE = (
    "HTTPSConnectionPool(host='oauth2.googleapis.com', port=443): Max retries exceeded with url: /token"
)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        pytest.param(
            ProviderUnavailable(_OAUTH_HOST_UNREACHABLE, provider="VertexAI", code=CONNECTION_ERROR),
            _NETWORK_ERROR_MESSAGE,
            id="unavailable-host-name-holds-auth",
        ),
        pytest.param(
            ProviderUnavailable("upstream replied 401 from the gateway", provider="OpenAI", status_code=503),
            "⚠️ OpenAI unavailable (503) — The model could not complete the reply. Try again shortly.",
            id="unavailable-wording-holds-401",
        ),
        pytest.param(
            ProviderUnavailable("failed to generate a response", provider="OpenAI", status_code=500),
            "⚠️ OpenAI unavailable (500) — The model could not complete the reply. Try again shortly.",
            id="unavailable-wording-holds-rate",
        ),
        pytest.param(
            RateLimited("oauth2 gateway throttled the request", provider="OpenAI", status_code=429),
            "⏱️ Rate limit reached — The model hit OpenAI's rate limit. Try again shortly.",
            id="rate-limited-wording-holds-auth",
        ),
        pytest.param(
            RateLimited("upstream unavailable", provider="OpenAI", status_code=429),
            "⏱️ Rate limit reached — The model hit OpenAI's rate limit. Try again shortly.",
            id="rate-limited-generic-wording",
        ),
        pytest.param(
            ProviderError(
                "Project proj_1 does not have access to model gpt-6-astra",
                provider="OpenAI",
                status_code=403,
            ),
            "⚠️ Project proj_1 does not have access to model gpt-6-astra",
            id="final",
        ),
        pytest.param(
            ProviderError("upstream unavailable", provider="OpenAI", status_code=503),
            "⚠️ upstream unavailable",
            id="final-status-is-not-read-again",
        ),
        pytest.param(
            AuthenticationFailed("Credentials were rejected", provider="VertexAI", status_code=401),
            "❌ Authentication failed (VertexAI): Credentials were rejected",
            id="authentication-failed",
        ),
        pytest.param(
            InvalidRequest(
                "models/gemini-x is not supported for generateContent. Call ListModels to see the api_key methods.",
                provider="Google",
                status_code=404,
            ),
            "⚠️ models/gemini-x is not supported for generateContent. Call ListModels to see the api_key methods.",
            id="invalid-request-wording-is-not-read-again",
        ),
        pytest.param(
            ProviderError("Request timeout while the provider read the body", provider="Ollama"),
            "⚠️ Request timeout while the provider read the body",
            id="final-timeout-wording",
        ),
        pytest.param(
            ContextWindowExceeded("prompt is too long", provider="Anthropic", status_code=400),
            "⚠️ Context window full — This conversation exceeded the model's context window. "
            "Compact the thread or start a new one.",
            id="context-window",
        ),
        pytest.param(
            ContextWindowExceeded(
                "Request too large for gpt-6-astra on tokens per min (TPM)",
                provider="OpenAI",
                status_code=429,
                code=TOKENS_PER_MINUTE,
            ),
            "⚠️ Request too large for rate limit — This request exceeded the account's tokens-per-minute limit. "
            "Compact the thread or start a new one.",
            id="over-tokens-per-minute",
        ),
    ],
)
def test_a_provider_error_is_reported_by_its_type_alone(error: Exception, expected: str) -> None:
    """A provider error's message follows its type, which its classification already took from status and wording."""
    assert describe_reply_error(error).plain_text == expected


def test_generic_error() -> None:
    """Test generic error shows actual error message."""
    error = ValueError("Something went wrong")
    message = describe_reply_error(error).plain_text
    assert message == "⚠️ Something went wrong"


def test_an_error_without_text_is_reported_by_its_type_name() -> None:
    """An exception without text, such as one an operation raises bare, names its type instead of nothing."""
    assert describe_reply_error(ConnectionResetError()).plain_text == "⚠️ ConnectionResetError"


@pytest.mark.parametrize("error", [TimeoutError(), TimeoutError("lock wait expired")])
def test_a_timeout_reads_as_a_timeout_by_its_type(error: TimeoutError) -> None:
    """A timeout is recognized by its type, with or without text."""
    assert (
        describe_reply_error(error).plain_text
        == "⏰ Request timed out — The model timed out waiting for a response. Try again shortly."
    )


def test_missing_provider_key_points_to_dashboard_setup(tmp_path: Path) -> None:
    """A missing provider key tells the user where to connect one instead of showing the raw exception."""
    runtime_paths = constants.resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "mindroom_data",
        process_env={"MINDROOM_PUBLIC_URL": "https://42.mindroom.chat/"},
    )

    error = missing_api_key_error("OPENROUTER_API_KEY", provider="OpenRouter")

    info = describe_reply_error(error, runtime_paths=runtime_paths)

    assert info.plain_text == (
        "🔑 No AI provider key is set up yet, so I can't reply. "
        "Open the MindRoom dashboard (https://42.mindroom.chat), choose Connect your AI provider, "
        "paste your key, then send your message again."
    )
    assert info.kind == "missing_api_key"
    assert info.title == "No AI provider key configured"
    assert not info.summary.startswith("🔑")
    assert "**" not in info.summary
    assert info.code == MISSING_API_KEY


def test_missing_provider_key_without_public_url_names_dashboard() -> None:
    """Without a known dashboard URL the message still points at the dashboard setup step."""
    error = missing_api_key_error("OPENROUTER_API_KEY", provider="OpenRouter")

    message = describe_reply_error(error).plain_text

    assert "Open the MindRoom dashboard, choose Connect your AI provider" in message
    assert "OPENROUTER_API_KEY" not in message


def test_headless_missing_key_reply_keeps_the_error_its_own_sentence(tmp_path: Path) -> None:
    """A headless run's reply ends the provider's own text before naming the `.env` file, whatever it ended with."""
    runtime_paths = constants.resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    identity = build_tool_execution_identity(
        channel="headless",
        agent_name="coder",
        runtime_paths=runtime_paths,
        requester_id="@alice:localhost",
        room_id=None,
        thread_id=None,
        resolved_thread_id=None,
        session_id="headless:1",
    )
    error = AuthenticationFailed(
        "Azure OpenAI authentication not configured. Please provide one of: azure_ad_token_provider",
        provider="Azure",
        status_code=401,
        code=MISSING_API_KEY,
    )
    with detached_tool_scope(identity):
        message = describe_reply_error(error, runtime_paths=runtime_paths).plain_text

    assert f"azure_ad_token_provider. A `.env` file at {tmp_path / '.env'} works too." in message


def test_rejected_provider_key_is_still_an_authentication_failure() -> None:
    """A configured but invalid key is not reported as a missing key."""
    error = AuthenticationFailed("Incorrect API key provided", provider="OpenAI Chat", status_code=401)

    message = describe_reply_error(error).plain_text

    assert "Authentication failed" in message
    assert "Connect your AI provider" not in message


def test_minimal_subagent_failure_suggests_a_standard_subagent() -> None:
    """A minimal child's runtime failure points the caller at a new standard subagent, not the mode command."""
    reason = "Minimal Bash requires an active managed response owner"

    assert minimal_mode_failure_message(reason, "helper", subagent=True) == (
        "Minimal Bash requires an active managed response owner. Start a new subagent without minimal."
    )
    assert minimal_mode_failure_message(reason, "helper", subagent=False) == (
        "Minimal Bash requires an active managed response owner. Return to standard mode with `/mode helper standard`."
    )


@pytest.mark.parametrize(
    ("status_code", "code", "message", "reason"),
    [
        pytest.param(
            402,
            None,
            "Insufficient credits. Add more using https://openrouter.ai/settings/credits",
            "Insufficient credits. Add more using",
            id="openrouter-402",
        ),
        pytest.param(
            403,
            None,
            "Key limit exceeded (monthly limit). Manage it using https://openrouter.ai/settings/keys",
            "Key limit exceeded (monthly limit). Manage it using",
            id="openrouter-key-limit",
        ),
        pytest.param(
            403,
            None,
            "Key limit exceeded (monthly limit). Manage API key: https://openrouter.ai/settings/keys",
            "Key limit exceeded (monthly limit). Manage API key:",
            id="openrouter-key-limit-redacted-url",
        ),
        pytest.param(
            402,
            None,
            "Refill your credits: HTTPS://openrouter.ai/settings/credits",
            "Refill your credits:",
            id="one-sentence-with-link",
        ),
        pytest.param(
            402,
            None,
            "[Manage billing](https://openrouter.ai/settings/credits) and retry",
            "Manage billing and retry",
            id="markdown-billing-link",
        ),
        pytest.param(402, None, "https://openrouter.ai/settings/credits", "", id="link-only"),
        pytest.param(402, None, "", "", id="no-message"),
        pytest.param(402, None, "Insufficient Balance", "Insufficient Balance", id="deepseek"),
        pytest.param(
            429,
            "1113",
            "Insufficient balance or no resource package. Please recharge.",
            "Insufficient balance or no resource package. Please recharge.",
            id="zai",
        ),
        pytest.param(
            429,
            "1309",
            "Your GLM Coding Plan package has expired.",
            "Your GLM Coding Plan package has expired.",
            id="zai-plan-expired",
        ),
        pytest.param(
            429,
            "1314",
            "Your enterprise package has expired.",
            "Your enterprise package has expired.",
            id="zai-package-expired",
        ),
    ],
)
def test_a_used_up_ai_budget_says_so_without_the_providers_billing_links(
    status_code: int,
    code: str | None,
    message: str,
    reason: str,
) -> None:
    """Quota guidance preserves the provider's reason without including its billing links."""
    error = classify_provider_error(message, provider="openrouter", status_code=status_code, code=code)
    info = describe_reply_error(error)
    reply = info.plain_text
    wire = info.to_wire()
    assert "openrouter.ai" not in reply
    assert "openrouter.ai" not in str(wire)
    assert reply == (
        "💳 Account quota reached — "
        "OpenRouter rejected this request because the account's quota or credits are exhausted. "
        "Add credit, renew the plan, or raise the spending limit, then try again."
    ) + (f" Details: {reason}" if reason else "")
    assert info.detail == (reason or None)
    if reason:
        assert wire["detail"] == reason
    else:
        assert "detail" not in wire
    assert info.kind == "quota_exhausted"
    assert info.code == QUOTA_EXHAUSTED
    assert info.provider == "OpenRouter"
    assert info.retryable is False
    assert info.action is None


@pytest.mark.parametrize("quote", ['"', "`"])
def test_quota_replies_do_not_leak_billing_links_quoted_as_api_keys(quote: str) -> None:
    """Strip billing links even when they are quoted after API-key wording."""
    reason = "Key limit exceeded (monthly limit)."
    error = classify_provider_error(
        f"{reason} Manage API key: {quote}https://openrouter.ai/settings/keys{quote}",
        provider="openrouter",
        status_code=403,
    )

    info = describe_reply_error(error)
    for text in (info.plain_text, json.dumps(info.to_wire())):
        assert reason in text
        assert "openrouter.ai" not in text


@pytest.mark.parametrize(
    ("status_code", "error_type", "message", "code"),
    [
        pytest.param(
            400,
            "invalid_request_error",
            "Your credit balance is too low to access the Anthropic API. Please add credits.",
            None,
            id="credit-balance",
        ),
        pytest.param(
            429,
            "rate_limit_error",
            "You have reached your API usage limits: your organization has crossed its monthly API usage threshold.",
            "enforced_spend_limit_reached",
            id="spend-cap",
        ),
    ],
)
def test_anthropic_quota_replies_use_the_message_not_the_sdk_envelope(
    status_code: int,
    error_type: str,
    message: str,
    code: str | None,
) -> None:
    """Show Anthropic's quota message and symbolic code without its SDK wrapper or request ID."""
    fields: dict[str, object] = {"type": error_type, "message": message}
    if code is not None:
        fields["details"] = {"error_code": code}
    response = httpx.Response(
        status_code,
        request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"),
        json={"type": "error", "error": fields, "request_id": "req_test"},
    )
    with anthropic.Anthropic(api_key="x") as client:
        sdk_error = client._make_status_error_from_response(response)
    error = anthropic_messages._provider_error(sdk_error, provider="Anthropic")

    assert error.code == QUOTA_EXHAUSTED
    assert error.retryable is False
    assert error.status_code == status_code
    assert error.provider_code == code
    assert error.explicit_rejection is True

    info = describe_reply_error(error)
    for text in (info.summary, info.plain_text):
        assert message in text
        if code is not None:
            assert code in text
    for text in (info.plain_text, json.dumps(info.to_wire())):
        assert "Error code:" not in text
        assert "{'type'" not in text
        assert "req_test" not in text


@pytest.mark.parametrize(
    ("body", "expected_detail"),
    [
        pytest.param(
            {"detail": {"message": "Budget exceeded", "code": "proxy_budget_exceeded"}},
            "proxy_budget_exceeded: Budget exceeded",
            id="supported-detail",
        ),
        pytest.param(
            {
                "message": "Agent budget has been exceeded: nightly agent cap is $3.",
                "code": "proxy_budget_exceeded",
            },
            "proxy_budget_exceeded: Agent budget has been exceeded: nightly agent cap is $3.",
            id="top-level-message-and-code",
        ),
        pytest.param({"custom": "Budget exceeded"}, None, id="unrecognized-envelope"),
    ],
)
def test_anthropic_compatible_proxy_quota_replies_only_show_supported_detail(
    body: dict[str, object],
    expected_detail: str | None,
) -> None:
    """Keep the proxy's display detail when recognized, without exposing the SDK wrapper or diagnostics."""
    response = httpx.Response(
        400,
        request=httpx.Request("POST", "https://proxy.test/v1/messages"),
        json={**body, "diagnostics": {"note": "internal-value"}},
    )
    with anthropic.Anthropic(api_key="x") as client:
        sdk_error = client._make_status_error_from_response(response)
    error = anthropic_messages._provider_error(sdk_error, provider="Anthropic")

    assert error.code == QUOTA_EXHAUSTED
    assert error.retryable is False

    info = describe_reply_error(error)
    wire = info.to_wire()
    assert info.detail == expected_detail
    if expected_detail is None:
        assert "detail" not in wire
    else:
        assert info.summary.endswith(f" Details: {expected_detail}")
    for text in (info.plain_text, json.dumps(wire)):
        for fragment in ("Error code:", "custom", "diagnostics", "internal-value"):
            assert fragment not in text


@pytest.mark.parametrize("provider", ["gemini", "ollama", "openai"])
def test_proxy_quota_replies_keep_detail_without_sdk_wrappers(provider: str) -> None:
    """Keep only the public message and code from a budget refusal after SDK normalization."""
    body = {
        "detail": {"message": "Agent budget has been exceeded.", "code": "proxy_budget_exceeded"},
        "diagnostics": {"upstream": "internal-host"},
    }
    if provider == "gemini":
        with pytest.raises(genai_errors.APIError) as raised:
            genai_errors.APIError.raise_for_response(httpx.Response(400, json=body))
        error = gemini_adapter._provider_error(raised.value, provider=provider)
    elif provider == "ollama":
        error = ollama_errors.provider_error(ResponseError(json.dumps(body), status_code=400), provider=provider)
    else:
        request = httpx2.Request("POST", "https://proxy.test/v1/chat/completions")
        response = httpx2.Response(400, request=request, headers={"Retry-After": "7"})
        sdk_error = openai.APIStatusError(f"Error code: 400 - {body}", response=response, body=body)
        error = provider_error(sdk_error, provider=provider)
        assert error.retry_after_seconds == 7

    assert error is not None
    assert error.code == QUOTA_EXHAUSTED
    assert error.status_code == 400
    assert error.explicit_rejection is True
    assert error.retryable is False

    info = describe_reply_error(error)
    wire = info.to_wire()
    expected_detail = "proxy_budget_exceeded: Agent budget has been exceeded."
    assert info.detail == wire["detail"] == expected_detail
    assert info.summary.endswith(f" Details: {expected_detail}")
    assert info.plain_text == wire["fallback"] == f"💳 Account quota reached — {info.summary}"
    for text in (info.plain_text, info.summary, wire["detail"]):
        for fragment in ("diagnostics", "internal-host", "400 None.", "(status code: 400)", "Error code: 400"):
            assert fragment not in text


@pytest.mark.parametrize("from_response", [False, True], ids=["raw-details", "http-response"])
def test_gemini_proxy_quota_replies_keep_plain_text(from_response: bool) -> None:
    """Gemini carries plain text in its message or in its details, not just in its exception text."""
    message = "Agent budget has been exceeded."
    if from_response:
        with pytest.raises(genai_errors.APIError) as raised:
            genai_errors.APIError.raise_for_response(httpx.Response(400, text=message))
        sdk_error = raised.value
    else:
        sdk_error = genai_errors.APIError(400, message)

    error = gemini_adapter._provider_error(sdk_error, provider="gemini")
    assert error.code == QUOTA_EXHAUSTED
    assert error.explicit_rejection is True
    info = describe_reply_error(error)
    assert info.detail == info.to_wire()["detail"] == message
    assert info.summary.endswith(f" Details: {message}")
    assert "400" not in info.plain_text


@pytest.mark.parametrize(
    ("message", "expected_detail"),
    [
        pytest.param(
            "PROXY_BUDGET_EXCEEDED: agent budget ($3.5) is spent",
            "PROXY_BUDGET_EXCEEDED: agent budget ($3.5) is spent",
            id="code-in-message",
        ),
        pytest.param(
            "No remaining spend for this agent",
            "proxy_budget_exceeded: No remaining spend for this agent",
            id="code-only-in-field",
        ),
    ],
)
def test_proxy_http_400_budget_replies_preserve_the_reason(message: str, expected_detail: str) -> None:
    """A proxy's structured refusal remains non-retryable and tells the user why the request was denied."""
    error = classify_provider_error(message, provider="Proxy", status_code=400, code="proxy_budget_exceeded")
    assert error.code == QUOTA_EXHAUSTED
    assert error.provider_code == "proxy_budget_exceeded"
    assert str(error) == message
    assert error.retryable is False

    info = describe_reply_error(error)
    wire = info.to_wire()
    assert info.summary.endswith(f" Details: {expected_detail}")
    assert info.plain_text == wire["fallback"] == f"💳 Account quota reached — {info.summary}"
    assert info.detail == expected_detail
    assert wire["detail"] == expected_detail
    assert wire["code"] == QUOTA_EXHAUSTED
    assert wire["status_code"] == 400


def test_a_budget_reply_keeps_diagnostics_from_a_sentence_with_a_billing_link() -> None:
    """A billing URL must not hide the budget scope or limit stated in the same sentence."""
    error = classify_provider_error(
        "Budget exceeded. Agent X hit its $3 daily limit; see https://billing.example/manage.",
        provider="Proxy",
        status_code=400,
        code="budget_exceeded",
    )

    info = describe_reply_error(error)
    for text in (info.plain_text, json.dumps(info.to_wire())):
        assert "budget_exceeded" in text
        assert "Agent X hit its $3 daily limit" in text
        assert "billing.example" not in text


def test_proxy_http_400_quota_classification_uses_the_full_response_body() -> None:
    """Classify by the sibling reason, but show only the display message."""
    body = {"detail": {"message": "Request blocked by the proxy", "reason": "Agent budget has been exceeded"}}
    request = httpx.Request("POST", "https://proxy.test/v1/chat/completions")
    response = httpx.Response(400, request=request, json=body)
    error = provider_error(openai.BadRequestError("Bad Request", response=response, body=body), provider="Proxy")
    assert error.code == QUOTA_EXHAUSTED
    assert error.retryable is False

    info = describe_reply_error(error)
    assert info.kind == "quota_exhausted"
    assert info.summary.endswith(" Details: Request blocked by the proxy")
    for text in (info.plain_text, str(info.to_wire())):
        assert response.text not in text
        assert "Agent budget has been exceeded" not in text


@pytest.mark.parametrize(
    "code",
    [
        pytest.param({"reason": "internal-value"}, id="object"),
        pytest.param(["internal-value"], id="array"),
        pytest.param(True, id="boolean"),
    ],
)
def test_openai_quota_replies_ignore_invalid_codes(code: object) -> None:
    """A quota refusal's message is displayable, but a structured or boolean code is not."""
    request = httpx.Request("POST", "https://proxy.test/v1/chat/completions")
    response = httpx.Response(400, request=request, json={"error": {"message": "Budget exceeded", "code": code}})
    with openai.OpenAI(api_key="x") as client:
        sdk_error = client._make_status_error_from_response(response)
    assert isinstance(sdk_error, openai.BadRequestError)

    error = provider_error(sdk_error, provider="Proxy")
    assert error.code == QUOTA_EXHAUSTED
    assert error.provider_code is None
    info = describe_reply_error(error)
    assert info.detail == "Budget exceeded"
    for text in (info.plain_text, info.summary, json.dumps(info.to_wire())):
        assert "internal-value" not in text


@pytest.mark.parametrize(
    ("code", "omitted_text"),
    [
        pytest.param(json.dumps({"API key": "sk-testsecret12345678901234567890"}), "API key", id="json-with-key"),
        pytest.param(json.dumps({"reason": "internal"}), "internal", id="json-with-reason"),
        pytest.param(json.dumps(["internal-value"]), "internal-value", id="json-array"),
        pytest.param("internal billing refusal", "internal billing refusal", id="prose"),
    ],
)
def test_openai_quota_replies_ignore_non_symbolic_string_codes(code: str, omitted_text: str) -> None:
    """Classification can keep the provider's code without publishing it as a display prefix."""
    request = httpx.Request("POST", "https://proxy.test/v1/chat/completions")
    body = {"message": "Budget exceeded", "code": code}
    response = httpx.Response(400, request=request, json=body)
    error = provider_error(openai.BadRequestError("Bad Request", response=response, body=body), provider="Proxy")

    assert error.code == QUOTA_EXHAUSTED
    assert error.provider_code == code
    info = describe_reply_error(error)
    wire = info.to_wire()
    assert info.detail == wire["detail"] == "Budget exceeded"
    assert info.summary.endswith(" Details: Budget exceeded")
    for text in (info.plain_text, info.summary, json.dumps(wire)):
        assert omitted_text not in text


@pytest.mark.parametrize("status_code", [400, 402])
@pytest.mark.parametrize(
    ("upstream_message", "expected_detail"),
    [
        pytest.param({"reason": "Budget exceeded", "secret": "internal-value"}, None, id="unrecognized"),
        pytest.param(
            {"detail": {"message": "Budget exceeded", "code": "proxy_budget_exceeded"}},
            "proxy_budget_exceeded: Budget exceeded",
            id="recognized",
        ),
    ],
)
def test_openrouter_quota_replies_extract_only_supported_fields_from_wrapped_json(
    status_code: int,
    upstream_message: dict[str, object],
    expected_detail: str | None,
) -> None:
    """Classify the OpenRouter wrapper as usual, but do not publish the upstream JSON envelope."""
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    body = {
        "message": "Provider returned error",
        "code": status_code,
        "metadata": {"raw": json.dumps({"message": json.dumps(upstream_message)})},
    }
    response = httpx.Response(status_code, request=request, json={"error": body})
    with openai.OpenAI(api_key="x") as client:
        sdk_error = client._make_status_error_from_response(response)
    error = provider_error(sdk_error, provider="OpenRouter")

    assert error.code == QUOTA_EXHAUSTED
    assert error.provider_code == str(status_code)
    assert error.retryable is False
    info = describe_reply_error(error)
    wire = info.to_wire()
    assert info.detail == expected_detail
    if expected_detail is None:
        assert "detail" not in wire
        assert " Details:" not in info.plain_text
    else:
        assert wire["detail"] == expected_detail
        assert info.summary.endswith(f" Details: {expected_detail}")
    for text in (info.plain_text, info.summary, json.dumps(wire)):
        for fragment in ("Provider returned error", "reason", "secret", "internal-value"):
            assert fragment not in text


@pytest.mark.parametrize(
    ("body", "expected_detail"),
    [
        pytest.param(
            {"detail": 'Budget exceeded for API key "sk-testsecret12345678901234567890".'},
            'Budget exceeded for API key "[redacted]".',
            id="string-detail",
        ),
        pytest.param(
            {"detail": {"message": "Budget exceeded", "note": "internal-value"}},
            "Budget exceeded",
            id="structured-detail",
        ),
        pytest.param(
            {
                "detail": {
                    "message": "Budget exceeded",
                    "code": "proxy_budget_exceeded",
                    "note": "internal-value",
                },
            },
            "proxy_budget_exceeded: Budget exceeded",
            id="structured-code",
        ),
        pytest.param(
            {"detail": {"message": "Budget exceeded", "code": {"note": "internal-value"}}},
            "Budget exceeded",
            id="structured-invalid-code",
        ),
        pytest.param(
            {"reason": "Budget exceeded", "note": "internal-value"},
            "",
            id="raw-json",
        ),
        pytest.param(
            {"detail": {"reason": "Budget exceeded", "note": "internal-value"}},
            "",
            id="raw-nested-json",
        ),
        pytest.param(
            {"detail": json.dumps({"reason": "Budget exceeded", "note": "internal-value"})},
            "",
            id="serialized-json-detail",
        ),
        pytest.param(
            {"detail": {"message": json.dumps({"reason": "Budget exceeded", "note": "internal-value"})}},
            "",
            id="serialized-json-message",
        ),
        pytest.param(
            {"detail": {"message": json.dumps(["Budget exceeded", "internal-value"]), "code": "budget_exceeded"}},
            "budget_exceeded",
            id="serialized-array-message-with-code",
        ),
        pytest.param([{"reason": "Budget exceeded"}], "", id="raw-json-array"),
        pytest.param(
            {"reason": "Spending has stopped", "code": "proxy_budget_exceeded", "note": "internal-value"},
            "proxy_budget_exceeded",
            id="raw-json-with-code",
        ),
        pytest.param("[proxy] budget exceeded", "[proxy] budget exceeded", id="bracketed-prefix"),
        pytest.param("[proxy budget exceeded]", "[proxy budget exceeded]", id="bracketed-prose"),
    ],
)
def test_proxy_http_400_sdk_quota_replies_only_show_safe_diagnostics(
    body: dict[str, object] | list[dict[str, str]] | str,
    expected_detail: str,
) -> None:
    """Classify raw envelopes but only publish a parsed quota message, safe code, or plain prose."""
    request = httpx.Request("POST", "https://proxy.test/v1/chat/completions")
    response = (
        httpx.Response(400, request=request, text=body)
        if isinstance(body, str)
        else httpx.Response(400, request=request, json=body)
    )
    error = provider_error(openai.BadRequestError("Bad Request", response=response, body=body), provider="Proxy")
    assert error.code == QUOTA_EXHAUSTED
    assert error.retryable is False

    info = describe_reply_error(error)
    wire = info.to_wire()
    assert info.kind == "quota_exhausted"
    assert info.retryable is False
    assert info.detail == (expected_detail or None)
    if expected_detail:
        assert wire["detail"] == expected_detail
    else:
        assert "detail" not in wire
    guidance = (
        "Proxy rejected this request because the account's quota or credits are exhausted. "
        "Add credit, renew the plan, or raise the spending limit, then try again."
    )
    assert info.summary == guidance + (f" Details: {expected_detail}" if expected_detail else "")
    assert info.plain_text == wire["fallback"] == f"💳 Account quota reached — {info.summary}"
    for text in (info.plain_text, info.summary, info.detail or "", json.dumps(wire)):
        assert "internal-value" not in text


@pytest.mark.parametrize(
    ("message", "credential", "expected_detail"),
    [
        pytest.param(
            "Budget exhausted for sk-test-message0123456789",
            "sk-test-message0123456789",
            "Budget exhausted for [redacted]",
            id="token",
        ),
        pytest.param(
            "Budget exhausted. Incorrect API key provided: sk-testsecret12345678901234567890",
            "sk-testsecret12345678901234567890",
            "Budget exhausted. Incorrect API key provided: [redacted]",
            id="labeled-key",
        ),
        pytest.param(
            "Budget exhausted for api_key=proxy-token0123456789",
            "proxy-token0123456789",
            "Budget exhausted for api_key=[redacted]",
            id="key-assignment",
        ),
        pytest.param(
            "Budget exhausted for Bearer tok_example0123456789",
            "tok_example0123456789",
            "Budget exhausted for Bearer [redacted]",
            id="bearer-token",
        ),
        pytest.param(
            "Budget exhausted. Manage at https://user:secret@billing.example/manage",
            "secret",
            "Budget exhausted. Manage at",
            id="url-userinfo",
        ),
    ],
)
def test_proxy_http_400_budget_replies_redact_message_and_code(
    message: str,
    credential: str,
    expected_detail: str,
) -> None:
    """Neither field can leak a credential into the quota summary or wire payload."""
    code_credential = "tok_test_code0123456789_budget_exceeded"
    error = classify_provider_error(
        message,
        provider="Proxy",
        status_code=400,
        code=f"Bearer {code_credential}",
    )
    assert error.code == QUOTA_EXHAUSTED
    info = describe_reply_error(error)
    wire = info.to_wire()
    assert info.detail == wire["detail"] == expected_detail
    for text in (info.summary, info.plain_text, json.dumps(wire)):
        assert credential not in text
        assert code_credential not in text
        assert "***redacted***" not in text
        assert f"Details: {expected_detail}" in text


def test_oversized_quota_replies_keep_bounded_summary_and_detail() -> None:
    """When reason text outgrows the summary, preserve more in detail without billing links."""
    credential = "sk-test-detail0123456789"
    message = (
        "Agent budget is spent. Manage billing at https://openrouter.ai/settings/credits. "
        + "x" * _MAX_ERROR_SUMMARY_CHARS
        + f" {credential} "
        + "quota diagnostics " * _MAX_ERROR_DETAIL_CHARS
    )
    error = classify_provider_error(message, provider="Proxy", status_code=400, code="proxy_budget_exceeded")
    info = describe_reply_error(error)
    wire = info.to_wire()
    assert "openrouter.ai" not in str(wire)
    assert credential not in str(wire)
    assert len(info.summary) <= _MAX_ERROR_SUMMARY_CHARS
    assert info.summary.endswith("…")
    assert info.plain_text == wire["fallback"]
    assert info.detail == wire["detail"]
    assert len(info.summary) < len(wire["detail"]) <= _MAX_ERROR_DETAIL_CHARS
    assert wire["detail"].startswith("proxy_budget_exceeded: Agent budget is spent. ")
    assert "[redacted] quota diagnostics" in wire["detail"]


@pytest.mark.parametrize(
    ("error_text", "expected_summary"),
    [
        pytest.param(
            "Model stream stalled: no provider event for 300s",
            "OpenRouter sent no data for 5 min.",
            id="exact-minutes",
        ),
        pytest.param(
            "Model stream stalled: no provider event for 90s",
            "OpenRouter sent no data for 1 min 30s.",
            id="minutes-and-seconds",
        ),
        pytest.param(
            "Model stream stalled: no provider event for 45s",
            "OpenRouter sent no data for 45s.",
            id="sub-minute",
        ),
        pytest.param(
            "stream stalled",
            "OpenRouter stopped sending data.",
            id="without-duration",
        ),
    ],
)
def test_stream_stalled_formats_duration_and_model_label(error_text: str, expected_summary: str) -> None:
    """A stalled stream reports the model name, provider, human duration, and continue action."""
    error = ProviderUnavailable(error_text, provider="OpenRouter", status_code=504, code=STREAM_STALLED)
    info = describe_reply_error(error, model_label="Neon")

    assert info.to_wire() == {
        "kind": "stream_stalled",
        "title": "Neon stopped responding",
        "summary": expected_summary,
        "detail": error_text,
        "code": STREAM_STALLED,
        "status_code": 504,
        "provider": "OpenRouter",
        "retryable": True,
        "action": "continue",
        "fallback": f"⚠️ Neon stopped responding — {expected_summary}",
    }
    assert info.plain_text == f"⚠️ Neon stopped responding — {expected_summary}"


def test_describe_reply_error_covers_every_kind_and_omits_empty_wire_fields() -> None:
    """Every _ReplyErrorInfo kind carries its exact retryable/action contract and omits None/empty keys."""
    cases: list[tuple[Exception, str, bool, str | None]] = [
        (ModelSafeguardRefusal(provider="Anthropic", usage=MessageMetrics()), "safeguard_refusal", False, None),
        (missing_api_key_error("OPENAI_API_KEY", provider="OpenAI"), "missing_api_key", False, None),
        (
            ProviderError("out of credit", provider="OpenRouter", status_code=402, code=QUOTA_EXHAUSTED),
            "quota_exhausted",
            False,
            None,
        ),
        (AuthenticationFailed("bad key", provider="OpenAI", status_code=401), "authentication_failed", False, None),
        (
            ContextWindowExceeded("too big for tpm", provider="OpenAI", status_code=429, code=TOKENS_PER_MINUTE),
            "tokens_per_minute",
            False,
            "compact",
        ),
        (
            ContextWindowExceeded("prompt too long", provider="Anthropic", status_code=400),
            "context_window",
            False,
            "compact",
        ),
        (RateLimited("429", provider="OpenRouter", status_code=429), "rate_limited", True, "retry"),
        (
            ProviderUnavailable(
                "no provider event for 300s",
                provider="OpenRouter",
                status_code=504,
                code=STREAM_STALLED,
            ),
            "stream_stalled",
            True,
            "continue",
        ),
        (ProviderUnavailable("503", provider="OpenRouter", status_code=503), "provider_unavailable", True, "continue"),
        (TimeoutError("timed out waiting"), "timeout", True, "retry"),
        (RuntimeError("unexpected failure"), "runtime_error", False, None),
    ]
    for error, kind, retryable, action in cases:
        info = describe_reply_error(error, model_label="Neon", provider="openrouter")
        wire = info.to_wire()
        assert isinstance(info, _ReplyErrorInfo)
        assert wire["kind"] == kind
        assert wire["retryable"] is retryable
        assert wire.get("action") == action
        assert wire["fallback"] == info.plain_text
        for optional_key in ("detail", "code", "status_code", "provider", "action", "fallback"):
            if optional_key in wire:
                assert wire[optional_key] not in (None, "")

    # Non-ProviderError failures never blame the configured model provider.
    assert (
        "provider"
        not in describe_reply_error(RuntimeError("boom"), model_label="Neon", provider="openrouter").to_wire()
    )
    assert (
        "provider"
        not in describe_reply_error(TimeoutError("lock timeout"), model_label="Neon", provider="openrouter").to_wire()
    )
    # Redaction applies to detail too, not just summary.
    secret_unavailable = ProviderUnavailable("gateway rejected sk-live-secret", provider="OpenRouter", status_code=503)
    wire = describe_reply_error(secret_unavailable, model_label="Neon").to_wire()
    assert "sk-live-secret" not in str(wire)
    assert "[redacted]" in wire["detail"]
    assert "***redacted***" not in wire["detail"]


def test_log_reply_error_returns_unprefixed_plain_text_and_logs_structured_fields() -> None:
    """log_reply_error emits structured agent_error fields and unprefixed plain_text."""
    error = ProviderUnavailable(
        "Model stream stalled: no provider event for 300s",
        provider="OpenRouter",
        status_code=504,
        code=STREAM_STALLED,
    )
    with capture_logs() as logs:
        info = log_reply_error(
            error,
            "mindroom_dev",
            model_label="Neon",
        )

    assert info.plain_text == "⚠️ Neon stopped responding — OpenRouter sent no data for 5 min."
    assert not info.plain_text.startswith("[mindroom_dev]")
    [entry] = [log for log in logs if log["event"] == "agent_error"]
    assert entry["agent"] == "mindroom_dev"
    assert entry["error_code"] == STREAM_STALLED
    assert entry["status_code"] == 504


def test_log_reply_error_logs_safeguard_refusal_at_warning_and_other_errors_at_error() -> None:
    """log_reply_error logs ModelSafeguardRefusal at warning with all structured fields and other errors at error."""
    refusal = ModelSafeguardRefusal(provider="OpenRouter", usage=MessageMetrics(), provider_code="content_filter")
    unavailable = ProviderUnavailable("gateway error", provider="OpenRouter", status_code=503)

    with capture_logs() as logs:
        log_reply_error(refusal, "mindroom_dev", model_label="Neon")
        log_reply_error(unavailable, "mindroom_dev", model_label="Neon")

    refusal_entry, unavailable_entry = [log for log in logs if log["event"] == "agent_error"]
    assert refusal_entry == {
        "event": "agent_error",
        "log_level": "warning",
        "agent": "mindroom_dev",
        "error_type": "ModelSafeguardRefusal",
        "error": repr(refusal),
        "error_code": SAFEGUARD_REFUSAL,
        "status_code": None,
        "provider": "OpenRouter",
    }
    assert unavailable_entry == {
        "event": "agent_error",
        "log_level": "error",
        "agent": "mindroom_dev",
        "error_type": "ProviderUnavailable",
        "error": repr(unavailable),
        "error_code": None,
        "status_code": 503,
        "provider": "OpenRouter",
    }


def test_model_error_labels_prefers_display_name_over_id() -> None:
    """Published model payloads resolve display_name first, falling back to model id."""
    assert model_error_labels(
        {"config": "neon", "display_name": "Neon", "id": "google/gemini-4-neon", "provider": "openrouter"},
    ) == (
        "Neon",
        "openrouter",
    )
    assert model_error_labels({"config": "default", "id": "gpt-6", "provider": "openai"}) == ("gpt-6", "openai")
    assert model_error_labels(None) == (None, None)


def test_provider_unavailable_without_provider_uses_clean_title() -> None:
    """Unknown provider omits the awkward leading article from provider_unavailable titles."""
    without_status = describe_reply_error(ProviderUnavailable("gateway error", provider=""), model_label="Neon")
    with_status = describe_reply_error(
        ProviderUnavailable("gateway error", provider="", status_code=503),
        model_label="Neon",
    )

    assert without_status.title == "Model provider unavailable"
    assert without_status.summary == "Neon could not complete the reply. Try again shortly."
    assert with_status.title == "Model provider unavailable (503)"


@pytest.mark.parametrize(
    ("secret_code", "leaked_secret"),
    [
        pytest.param("sk-live-secret1234567890", "sk-live-secret1234567890", id="api-key"),
        pytest.param("Bearer tok_supersecret123456", "tok_supersecret123456", id="bearer-token"),
    ],
)
def test_model_safeguard_refusal_redacts_provider_code(secret_code: str, leaked_secret: str) -> None:
    """A secret-bearing provider_code is redacted before entering summary, code, detail, or plain text."""
    error = ModelSafeguardRefusal(provider="OpenRouter", usage=MessageMetrics(), provider_code=secret_code)

    info = describe_reply_error(error, model_label="Neon")
    wire = info.to_wire()

    assert leaked_secret not in info.summary
    assert leaked_secret not in (info.code or "")
    assert leaked_secret not in (info.detail or "")
    assert leaked_secret not in info.plain_text
    assert leaked_secret not in str(wire)
    assert "[redacted]" in info.summary
    assert "[redacted]" in wire["code"]
    assert "***redacted***" not in info.summary
    assert "***redacted***" not in wire["code"]
    assert "***redacted***" not in info.plain_text


def test_huge_provider_error_is_bounded_for_matrix_edit_delivery(tmp_path: Path) -> None:
    """A 50 KiB+ provider error stays bounded in summary and detail well under Matrix's 64 KiB event limit."""
    huge_html = "<html><body>503 Service Unavailable " + ("<div>gateway timeout</div> " * 2500) + "</body></html>"
    assert len(huge_html.encode("utf-8")) > 50_000

    unavailable_wire = describe_reply_error(
        ProviderUnavailable(huge_html, provider="OpenRouter", status_code=503),
        model_label="Neon",
    ).to_wire()
    assert unavailable_wire["summary"] == "Neon could not complete the reply. Try again shortly."
    assert len(unavailable_wire["detail"]) <= 2_000
    # Even when duplicated into top-level and m.new_content on a Matrix edit, wire metadata stays tiny.
    edit_payload = {
        "io.mindroom.ai_run": {"version": 1, "status": "error", "error": unavailable_wire},
        "m.new_content": {"io.mindroom.ai_run": {"version": 1, "status": "error", "error": unavailable_wire}},
    }
    assert len(json.dumps(edit_payload).encode("utf-8")) < 10_000

    runtime_wire = describe_reply_error(RuntimeError(huge_html), model_label="Neon").to_wire()
    assert len(runtime_wire["summary"]) <= 1_000
    assert runtime_wire["summary"].endswith("…")
    assert len(runtime_wire["detail"]) <= 2_000

    # Trusted static missing-key guidance is never truncated or stripped.
    runtime_paths = constants.resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "mindroom_data",
        process_env={"MINDROOM_PUBLIC_URL": "https://42.mindroom.chat/"},
    )
    missing_wire = describe_reply_error(
        missing_api_key_error("OPENROUTER_API_KEY", provider="OpenRouter"),
        runtime_paths=runtime_paths,
    ).to_wire()
    assert missing_wire["summary"] == (
        "No AI provider key is set up yet, so I can't reply. "
        "Open the MindRoom dashboard (https://42.mindroom.chat), choose Connect your AI provider, "
        "paste your key, then send your message again."
    )


def test_empty_response_error_info_matches_notice_and_handles_missing_labels() -> None:
    """Exhausted empty responses build retryable structured metadata matching EMPTY_RESPONSE_NOTICE."""
    with_labels = empty_response_error_info(
        summary=EMPTY_RESPONSE_NOTICE,
        model_label="Neon",
        provider="openrouter",
    )
    assert with_labels == {
        "kind": "provider_unavailable",
        "title": "Neon returned an empty response",
        "summary": EMPTY_RESPONSE_NOTICE,
        "provider": "OpenRouter",
        "retryable": True,
        "action": "retry",
        "fallback": EMPTY_RESPONSE_NOTICE,
    }
    assert not with_labels["summary"].startswith("⚠️")

    without_labels = empty_response_error_info(summary=f"⚠️ {EMPTY_RESPONSE_NOTICE}")
    assert without_labels == {
        "kind": "provider_unavailable",
        "title": "Empty response",
        "summary": EMPTY_RESPONSE_NOTICE,
        "retryable": True,
        "action": "retry",
        "fallback": f"⚠️ {EMPTY_RESPONSE_NOTICE}",
    }


@pytest.mark.parametrize("code", [TRANSPORT_TIMEOUT, CONNECTION_ERROR])
def test_transport_provider_unavailable_says_provider_could_not_be_reached(code: str) -> None:
    """Transport failures before any HTTP response point to network reachability rather than a provider outage."""
    error = ProviderUnavailable("Request timed out.", provider="OpenAI", code=code)
    info = describe_reply_error(error, model_label="GPT-6")

    assert info.plain_text == _NETWORK_ERROR_MESSAGE
    assert info.to_wire() == {
        "kind": "timeout",
        "title": "Network error or timeout",
        "summary": (
            "The model request failed with a network error or timeout. "
            "If this keeps happening, check the MindRoom host's internet connection."
        ),
        "detail": "Request timed out.",
        "code": code,
        "provider": "OpenAI",
        "retryable": True,
        "action": "retry",
        "fallback": _NETWORK_ERROR_MESSAGE,
    }
    assert "OpenAI" not in info.title
    assert "OpenAI" not in info.summary


def test_non_transport_provider_unavailable_keeps_provider_unavailable_message() -> None:
    """Server 5xx failures, bare google-auth transport errors, and stalled streams keep non-network copy."""
    server_503_info = describe_reply_error(
        classify_provider_error("Service Unavailable", provider="OpenAI", status_code=503),
    )
    assert (
        server_503_info.plain_text
        == "⚠️ OpenAI unavailable (503) — The model could not complete the reply. Try again shortly."
    )
    assert server_503_info.kind == "provider_unavailable"

    bare_google_info = describe_reply_error(ProviderUnavailable("503 Service Unavailable", provider="VertexAI"))
    assert (
        bare_google_info.plain_text
        == "⚠️ VertexAI unavailable — The model could not complete the reply. Try again shortly."
    )
    assert bare_google_info.kind == "provider_unavailable"

    stalled_info = describe_reply_error(
        ProviderUnavailable("Model stream stalled", provider="OpenAI", status_code=504, code=STREAM_STALLED),
    )
    assert stalled_info.plain_text == "⚠️ The model stopped responding — OpenAI stopped sending data."
    assert stalled_info.kind == "stream_stalled"


def test_error_fallback_bounding_and_with_error_fallback() -> None:
    """to_wire and with_error_fallback include bounded fallbacks and omit empty or oversized ones."""
    info = describe_reply_error(RuntimeError("boom"))
    exact_limit = "x" * _MAX_ERROR_DETAIL_CHARS
    oversized = "x" * (_MAX_ERROR_DETAIL_CHARS + 1)

    assert info.to_wire(fallback=f"  {exact_limit}  ")["fallback"] == exact_limit
    assert "fallback" not in info.to_wire(fallback="")
    assert "fallback" not in info.to_wire(fallback="   ")
    assert "fallback" not in info.to_wire(fallback=oversized)
    oversized_info = _ReplyErrorInfo(kind="runtime_error", title="Reply failed", summary=oversized)
    assert "fallback" not in oversized_info.to_wire()

    base = info.to_wire()
    assert with_error_fallback(None, "ignored") is None
    overridden = with_error_fallback(base, "  **[Response interrupted by an error: boom]**  ")
    assert overridden is not None
    assert overridden["fallback"] == "**[Response interrupted by an error: boom]**"
    assert base["fallback"] == "⚠️ boom"
    for dropped in (None, "", "   ", oversized):
        stripped = with_error_fallback(base, dropped)
        assert stripped is not None
        assert "fallback" not in stripped
