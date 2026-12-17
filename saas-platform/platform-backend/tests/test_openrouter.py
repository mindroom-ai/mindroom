"""Tests for OpenRouter provisioning support."""

import json
from typing import Any, Literal

import pytest

from backend.openrouter import (
    CreatedOpenRouterKey,
    OpenRouterConfigurationError,
    OpenRouterError,
    OpenRouterKeyNotFoundError,
    OpenRouterKeyPlan,
    OpenRouterKeyUsage,
    create_openrouter_key,
    delete_openrouter_key,
    get_openrouter_key,
    set_openrouter_key_disabled,
    set_openrouter_key_limit,
)


@pytest.mark.parametrize("limit_reset", ["monthly", None])
def test_create_openrouter_key_posts_spend_limit(limit_reset: Literal["monthly"] | None) -> None:
    """OpenRouter provisioning should preserve the reset schedule when creating a key."""
    captured: dict[str, Any] = {}

    def http_post(url: str, headers: dict[str, str], body: bytes) -> tuple[int, bytes]:
        captured["url"] = url
        captured["headers"] = headers
        captured["body"] = json.loads(body.decode("utf-8"))
        return (
            201,
            json.dumps(
                {
                    "key": "sk-or-v1-customer-secret",
                    "data": {
                        "hash": "hash_123",
                        "label": "MindRoom instance 42",
                        "limit": 15,
                        "limit_remaining": 15,
                        "limit_reset": limit_reset,
                    },
                }
            ).encode("utf-8"),
        )

    result = create_openrouter_key(
        management_api_key="sk-or-v1-management",
        plan=OpenRouterKeyPlan(name="MindRoom instance 42", limit_usd=15, limit_reset=limit_reset),
        http_post=http_post,
    )

    assert result == CreatedOpenRouterKey(
        key="sk-or-v1-customer-secret",
        hash="hash_123",
        label="MindRoom instance 42",
        limit_usd=15,
        limit_reset=limit_reset,
    )
    assert captured["url"] == "https://openrouter.ai/api/v1/keys"
    assert captured["headers"]["Authorization"] == "Bearer sk-or-v1-management"
    assert captured["body"] == {
        "name": "MindRoom instance 42",
        "limit": 15,
        "limit_reset": limit_reset,
        "include_byok_in_limit": True,
    }


def test_create_openrouter_key_rejects_missing_management_key() -> None:
    """Provisioning should fail before making a request when management auth is absent."""
    calls = 0

    def http_post(url: str, headers: dict[str, str], body: bytes) -> tuple[int, bytes]:  # noqa: ARG001
        nonlocal calls
        calls += 1
        return 201, b"{}"

    with pytest.raises(OpenRouterConfigurationError, match="OPENROUTER_PROVISIONING_API_KEY"):
        create_openrouter_key(
            management_api_key="",
            plan=OpenRouterKeyPlan(name="MindRoom instance 42", limit_usd=15),
            http_post=http_post,
        )

    assert calls == 0


@pytest.mark.parametrize("limit_usd", [0, -1])
def test_create_openrouter_key_rejects_non_positive_budget(limit_usd: int) -> None:
    """Invalid provisioning budgets should fail before making an OpenRouter request."""
    calls = 0

    def http_post(url: str, headers: dict[str, str], body: bytes) -> tuple[int, bytes]:  # noqa: ARG001
        nonlocal calls
        calls += 1
        return 201, b"{}"

    with pytest.raises(OpenRouterError, match="limit_usd must be greater than 0"):
        create_openrouter_key(
            management_api_key="sk-or-v1-management",
            plan=OpenRouterKeyPlan(name="MindRoom instance 42", limit_usd=limit_usd),
            http_post=http_post,
        )

    assert calls == 0


def test_create_openrouter_key_rejects_error_response() -> None:
    """OpenRouter error responses should not leak secret values."""

    def http_post(url: str, headers: dict[str, str], body: bytes) -> tuple[int, bytes]:  # noqa: ARG001
        return 403, b'{"error":{"message":"Only management keys can perform this operation"}}'

    with pytest.raises(
        OpenRouterError,
        match='OpenRouter key creation failed with status 403: {"error":{"message":"Only management keys',
    ):
        create_openrouter_key(
            management_api_key="sk-or-v1-management",
            plan=OpenRouterKeyPlan(name="MindRoom instance 42", limit_usd=15),
            http_post=http_post,
        )


def test_create_openrouter_key_rejects_malformed_success_response() -> None:
    """Malformed OpenRouter success responses should fail with an operator-readable error."""

    def http_post(url: str, headers: dict[str, str], body: bytes) -> tuple[int, bytes]:  # noqa: ARG001
        return 201, b'{"data":{"hash":"hash_123"}}'

    with pytest.raises(OpenRouterError, match="missing field: key"):
        create_openrouter_key(
            management_api_key="sk-or-v1-management",
            plan=OpenRouterKeyPlan(name="MindRoom instance 42", limit_usd=15),
            http_post=http_post,
        )


def test_create_openrouter_key_rejects_invalid_limit_value() -> None:
    """Invalid typed fields in OpenRouter responses should not crash with raw exceptions."""

    def http_post(url: str, headers: dict[str, str], body: bytes) -> tuple[int, bytes]:  # noqa: ARG001
        return (
            201,
            json.dumps(
                {
                    "key": "sk-or-v1-customer-secret",
                    "data": {
                        "hash": "hash_123",
                        "label": "MindRoom instance 42",
                        "limit": "not-a-number",
                        "limit_reset": "monthly",
                    },
                }
            ).encode("utf-8"),
        )

    with pytest.raises(OpenRouterError, match="invalid field values"):
        create_openrouter_key(
            management_api_key="sk-or-v1-management",
            plan=OpenRouterKeyPlan(name="MindRoom instance 42", limit_usd=15),
            http_post=http_post,
        )


def test_delete_openrouter_key_sends_management_delete_request() -> None:
    """OpenRouter provisioning should revoke superseded customer keys by hash."""
    captured: dict[str, Any] = {}

    def http_delete(url: str, headers: dict[str, str]) -> tuple[int, bytes]:
        captured["url"] = url
        captured["headers"] = headers
        return 200, b'{"deleted":true}'

    delete_openrouter_key(management_api_key="sk-or-v1-management", key_hash="hash_123", http_delete=http_delete)

    assert captured["url"] == "https://openrouter.ai/api/v1/keys/hash_123"
    assert captured["headers"]["Authorization"] == "Bearer sk-or-v1-management"


def test_delete_openrouter_key_default_transport_sends_empty_json_body(monkeypatch: pytest.MonkeyPatch) -> None:
    """OpenRouter's delete endpoint expects an explicit empty JSON request body."""
    captured: dict[str, Any] = {}

    class FakeResponse:
        status = 200

        def __enter__(self) -> "FakeResponse":
            return self

        def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
            return None

        def read(self) -> bytes:
            return b'{"deleted":true}'

    def urlopen(request: Any, timeout: int) -> FakeResponse:
        captured["url"] = request.full_url
        captured["data"] = request.data
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr("backend.openrouter.urllib.request.urlopen", urlopen)

    delete_openrouter_key(management_api_key="sk-or-v1-management", key_hash="hash_123")

    assert captured == {"url": "https://openrouter.ai/api/v1/keys/hash_123", "data": b"{}", "timeout": 20}


def test_delete_openrouter_key_reports_openrouter_failures() -> None:
    """Failed OpenRouter key revocation should surface an operator-readable error."""

    def http_delete(url: str, headers: dict[str, str]) -> tuple[int, bytes]:  # noqa: ARG001
        return 404, b'{"error":{"message":"Key not found"}}'

    with pytest.raises(OpenRouterError, match='OpenRouter key deletion failed with status 404: {"error"'):
        delete_openrouter_key(management_api_key="sk-or-v1-management", key_hash="hash_123", http_delete=http_delete)


@pytest.mark.parametrize(
    ("management_api_key", "expected_error"),
    [(None, "OPENROUTER_PROVISIONING_API_KEY must be a string"), ("", "OPENROUTER_PROVISIONING_API_KEY is required")],
)
def test_delete_openrouter_key_rejects_invalid_management_key(management_api_key: object, expected_error: str) -> None:
    """Local delete configuration errors should fail before making an OpenRouter request."""

    def http_delete(url: str, headers: dict[str, str]) -> tuple[int, bytes]:  # noqa: ARG001
        raise AssertionError("delete request should not be sent")

    with pytest.raises(OpenRouterConfigurationError, match=expected_error):
        delete_openrouter_key(
            management_api_key=management_api_key,  # type: ignore[arg-type]
            key_hash="hash_123",
            http_delete=http_delete,
        )


@pytest.mark.parametrize(
    ("key_hash", "expected_error"),
    [(None, "OpenRouter key_hash must be a string"), ("", "OpenRouter key_hash is required")],
)
def test_delete_openrouter_key_rejects_invalid_key_hash(key_hash: object, expected_error: str) -> None:
    """Delete input errors should be reported separately from management-key configuration errors."""

    def http_delete(url: str, headers: dict[str, str]) -> tuple[int, bytes]:  # noqa: ARG001
        raise AssertionError("delete request should not be sent")

    with pytest.raises(OpenRouterError, match=expected_error):
        delete_openrouter_key(
            management_api_key="sk-or-v1-management",
            key_hash=key_hash,  # type: ignore[arg-type]
            http_delete=http_delete,
        )


def test_delete_openrouter_key_rejects_malformed_success_response() -> None:
    """Malformed delete responses should include enough context for operator debugging."""

    def http_delete(url: str, headers: dict[str, str]) -> tuple[int, bytes]:  # noqa: ARG001
        return 200, b"[]"

    with pytest.raises(OpenRouterError, match=r"invalid response.*\[\]"):
        delete_openrouter_key(management_api_key="sk-or-v1-management", key_hash="hash_123", http_delete=http_delete)


@pytest.mark.parametrize("disabled", [True, False])
def test_set_openrouter_key_disabled_patches_key(disabled: bool) -> None:
    """Lifecycle holds disable a key without deleting it, and resubscribing re-enables it."""
    captured: dict[str, Any] = {}

    def http_patch(url: str, headers: dict[str, str], body: bytes) -> tuple[int, bytes]:
        captured.update(url=url, headers=headers, body=json.loads(body))
        return 200, b'{"data":{"hash":"hash_123"}}'

    set_openrouter_key_disabled(
        management_api_key="sk-or-v1-management", key_hash="hash_123", disabled=disabled, http_patch=http_patch
    )

    assert captured["url"] == "https://openrouter.ai/api/v1/keys/hash_123"
    assert captured["headers"]["Authorization"] == "Bearer sk-or-v1-management"
    assert captured["body"] == {"disabled": disabled}


def test_missing_openrouter_key_raises_not_found() -> None:
    """A 404 is distinguishable so teardown can treat an already-deleted key as done."""

    def http_patch(url: str, headers: dict[str, str], body: bytes) -> tuple[int, bytes]:  # noqa: ARG001
        return 404, b'{"error":{"message":"Key not found"}}'

    with pytest.raises(OpenRouterKeyNotFoundError, match="status 404"):
        set_openrouter_key_disabled(
            management_api_key="sk-or-v1-management", key_hash="hash_123", disabled=True, http_patch=http_patch
        )


@pytest.mark.parametrize("limit_reset", ["monthly", None])
def test_set_openrouter_key_limit_patches_spend_limit(limit_reset: Literal["monthly"] | None) -> None:
    def http_patch(url: str, headers: dict[str, str], body: bytes) -> tuple[int, bytes]:
        assert url == "https://openrouter.ai/api/v1/keys/hash_123"
        assert headers["Authorization"] == "Bearer test-management"
        assert json.loads(body) == {"limit": 5, "limit_reset": limit_reset}
        return 200, b"{}"

    set_openrouter_key_limit(
        management_api_key="test-management",
        key_hash="hash_123",
        limit_usd=5,
        limit_reset=limit_reset,
        http_patch=http_patch,
    )


def test_get_openrouter_key_parses_provider_usage() -> None:
    def http_get(url: str, headers: dict[str, str]) -> tuple[int, bytes]:
        assert url == "https://openrouter.ai/api/v1/keys/hash_123"
        assert headers["Authorization"] == "Bearer test-management"
        return 200, b'{"data":{"usage":8.25,"usage_monthly":2.05}}'

    assert get_openrouter_key(management_api_key="test-management", key_hash="hash_123", http_get=http_get) == (
        OpenRouterKeyUsage(usage=8.25, usage_monthly=2.05)
    )
