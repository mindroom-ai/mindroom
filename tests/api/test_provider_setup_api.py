"""Tests for the first-run AI provider setup API."""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from structlog.testing import capture_logs

from mindroom import constants
from mindroom.api import main
from mindroom.api.main import app, initialize_api_app
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.main import Config
from mindroom.credentials.manager import CredentialsManager, get_runtime_credentials_manager
from tests.api.conftest import api_snapshot, publish_api_config

_OPENROUTER_KEY = "sk-or-v1-secret-test-key"


def _hosted_config() -> Config:
    """Mirror the hosted seed: one agent and the router on an OpenRouter default model."""
    return Config.model_validate(
        {
            "models": {
                "default": {"provider": "openrouter", "id": "google/gemini-3.8-flash"},
                "sonnet": {"provider": "anthropic", "id": "claude-sonnet-5"},
                "local": {"provider": "ollama", "id": "qwen3.8:27b"},
            },
            "agents": {"mind": {"display_name": "Mind", "role": "assistant", "model": "default"}},
        },
    )


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    """Create an API client with the hosted seed config committed."""
    initialize_api_app(
        app,
        constants.resolve_primary_runtime_paths(
            config_path=tmp_path / "config.yaml",
            storage_path=tmp_path / "mindroom_data",
            process_env={constants.OWNER_MATRIX_USER_ID_ENV: "@alice:example.org"},
        ),
    )
    publish_api_config(app, _hosted_config())
    return TestClient(app, base_url="http://localhost")


def _credentials(client: TestClient) -> CredentialsManager:
    return get_runtime_credentials_manager(main._app_runtime_paths(client.app))


def _mock_provider(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[httpx.Request], httpx.Response],
) -> None:
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs),
    )


def test_status_reports_provider_used_by_agents_without_key(client: TestClient) -> None:
    """The router and the Mind agent share the OpenRouter default model, which has no key yet."""
    response = client.get("/api/provider-setup/status")

    assert response.status_code == 200
    assert response.json() == {"missing": [{"provider": "openrouter", "models": ["default"]}]}


@pytest.mark.parametrize("agent_model", ["default", "sonnet"])
def test_status_filters_models_by_their_entity_purposes(client: TestClient, agent_model: str) -> None:
    """A model permitted for routing counts only if the router actually uses it."""
    config = _hosted_config()
    config.agents["mind"].model = agent_model
    config.models["default"].tags = config.models["sonnet"].tags = ["route"]
    config.ai_policy = AIPolicyConfig(default=[], purposes={"routing": ["route"]})
    publish_api_config(app, config)

    response = client.get("/api/provider-setup/status")

    assert response.status_code == 200
    assert response.json() == {"missing": [{"provider": "openrouter", "models": ["default"]}]}


def test_status_accepts_key_saved_under_env_var_name(client: TestClient) -> None:
    """A key saved as ``OPENROUTER_API_KEY`` counts, exactly like runtime model loading."""
    _credentials(client).save_credentials("OPENROUTER_API_KEY", {"api_key": _OPENROUTER_KEY, "_source": "ui"})

    response = client.get("/api/provider-setup/status")

    assert response.json() == {"missing": []}


def test_status_accepts_per_model_key(client: TestClient) -> None:
    """A dashboard key saved for one model config satisfies that model."""
    _credentials(client).save_credentials("model:default", {"api_key": _OPENROUTER_KEY, "_source": "ui"})

    assert client.get("/api/provider-setup/status").json() == {"missing": []}


def test_status_accepts_key_in_model_config(client: TestClient) -> None:
    """An explicit ``extra_kwargs.api_key`` satisfies the model, like at runtime."""
    config = _hosted_config()
    config.models["default"].extra_kwargs = {"api_key": _OPENROUTER_KEY}
    publish_api_config(app, config)

    assert client.get("/api/provider-setup/status").json() == {"missing": []}


@pytest.mark.parametrize(
    "model",
    [
        {"provider": "anthropic", "id": "claude-sonnet-5", "extra_kwargs": {"auth_token": "anthropic-oauth-token"}},
        {"provider": "azure", "id": "gpt-6-astra", "extra_kwargs": {"azure_ad_token": "azure-ad-token"}},
        {"provider": "azure", "id": "gpt-6-astra", "extra_kwargs": {"azure_ad_token_provider": "token-provider"}},
        {"provider": "gemini", "id": "gemini-3.8-flash", "extra_kwargs": {"vertexai": True}},
        {"provider": "google", "id": "gemini-3.8-flash", "extra_kwargs": {"vertexai": True}},
        {"provider": "bedrock_claude", "id": "anthropic.claude-sonnet-5"},
        {"provider": "vertexai_claude", "id": "claude-sonnet-5"},
        {"provider": "codex", "id": "gpt-6-astra"},
        {"provider": "ollama", "id": "qwen3.8:27b"},
    ],
)
def test_status_accepts_non_api_key_authentication(client: TestClient, model: dict[str, object]) -> None:
    """Models authenticated by a token or a non-API-key runtime never ask for a provider key."""
    publish_api_config(
        app,
        Config.model_validate(
            {
                "models": {"default": model},
                "agents": {"mind": {"display_name": "Mind", "role": "assistant", "model": "default"}},
            },
        ),
    )

    assert client.get("/api/provider-setup/status").json() == {"missing": []}


def _config_with_unknown_model_reference() -> Config:
    """Config validation allows the router and agents to name a model missing from ``models``."""
    return Config.model_validate(
        {
            "models": {"sonnet": {"provider": "openrouter", "id": "anthropic/claude-sonnet-5"}},
            "agents": {"mind": {"display_name": "Mind", "role": "assistant", "model": "ghost"}},
        },
    )


def test_status_skips_model_references_missing_from_models(client: TestClient) -> None:
    """An unknown model reference (here the implicit router ``default``) never breaks the status check."""
    publish_api_config(app, _config_with_unknown_model_reference())

    response = client.get("/api/provider-setup/status")

    assert response.status_code == 200
    assert response.json() == {"missing": []}


def test_connect_succeeds_with_model_references_missing_from_models(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Saving a verified key still reports success when config names an unknown model."""
    publish_api_config(app, _config_with_unknown_model_reference())
    _mock_provider(monkeypatch, lambda _request: httpx.Response(200, json={"data": {}}))

    response = client.post("/api/provider-setup/connect", json={"provider": "openrouter", "api_key": _OPENROUTER_KEY})

    assert response.status_code == 200
    assert response.json() == {"service": "openrouter", "missing": []}
    assert _credentials(client).load_credentials("openrouter") == {"api_key": _OPENROUTER_KEY, "_source": "ui"}


def test_status_ignores_unused_and_keyless_models(client: TestClient) -> None:
    """Unused models and providers without API keys never ask for setup."""
    config = _hosted_config()
    config.agents["mind"].model = "local"
    config.router.model = "local"
    publish_api_config(app, config)

    assert client.get("/api/provider-setup/status").json() == {"missing": []}


@pytest.mark.parametrize("policy_enabled", [False, True])
def test_connect_verifies_key_and_saves_canonical_service(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    policy_enabled: bool,
) -> None:
    """A key the provider accepts is saved under ``openrouter`` as a UI credential."""
    if policy_enabled:
        config = _hosted_config()
        config.models["default"].tags = ["route"]
        config.ai_policy = AIPolicyConfig(default=[], purposes={"routing": ["route"]})
        publish_api_config(app, config)
    requests: list[httpx.Request] = []

    def openrouter(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"data": {"label": "sk-or-v1-sec...key"}})

    _mock_provider(monkeypatch, openrouter)

    response = client.post(
        "/api/provider-setup/connect",
        json={"provider": "openrouter", "api_key": f"  {_OPENROUTER_KEY}\n"},
    )

    assert response.status_code == 200
    assert response.json() == {"service": "openrouter", "missing": []}
    assert _OPENROUTER_KEY not in response.text
    assert [(request.method, str(request.url)) for request in requests] == [
        ("GET", "https://openrouter.ai/api/v1/key"),
    ]
    assert requests[0].headers["Authorization"] == f"Bearer {_OPENROUTER_KEY}"
    assert _credentials(client).load_credentials("openrouter") == {"api_key": _OPENROUTER_KEY, "_source": "ui"}


def test_connect_checks_a_trustedrouter_key_with_trustedrouter(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A TrustedRouter key goes to TrustedRouter's key endpoint and is saved under ``trustedrouter``."""
    config = _hosted_config()
    config.models["default"].provider = "trustedrouter"
    publish_api_config(app, config)
    requests: list[httpx.Request] = []

    def trustedrouter(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"data": {}})

    _mock_provider(monkeypatch, trustedrouter)

    response = client.post(
        "/api/provider-setup/connect",
        json={"provider": "trustedrouter", "api_key": "sk-tr-v1-test"},
    )

    assert response.json() == {"service": "trustedrouter", "missing": []}
    assert [(str(request.url), request.headers["Authorization"]) for request in requests] == [
        ("https://api.trustedrouter.com/v1/key", "Bearer sk-tr-v1-test"),
    ]
    assert _credentials(client).load_credentials("trustedrouter") == {"api_key": "sk-tr-v1-test", "_source": "ui"}
    assert _credentials(client).load_credentials("openrouter") is None


@pytest.mark.parametrize("blocked_by", ["policy", "host", "base_url", "client_params", "runtime_endpoint"])
def test_connect_refuses_without_an_allowed_default_endpoint(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    blocked_by: str,
) -> None:
    """The public key verifier is never contacted for blocked models or redirected allowed models."""
    config = _hosted_config()
    provider = "openai" if blocked_by == "runtime_endpoint" else "openrouter"
    model = config.models["default"]
    model.provider = provider
    model.tags = ["cloud"]
    config.ai_policy = AIPolicyConfig(default=[], purposes={"chat": ["cloud"]} if blocked_by != "policy" else {})
    endpoint = "https://private.example/v1"
    if blocked_by == "host":
        model.host = endpoint
    elif blocked_by == "base_url":
        model.extra_kwargs = {"base_url": endpoint}
    elif blocked_by == "client_params":
        model.extra_kwargs = {"client_params": {"base_url": endpoint}}
    elif blocked_by == "runtime_endpoint":
        snapshot = api_snapshot(app)
        paths = snapshot.runtime_paths
        snapshot.runtime_paths = replace(paths, env_file_values={**paths.env_file_values, "OPENAI_BASE_URL": endpoint})
    publish_api_config(app, config)
    requests: list[httpx.Request] = []

    def verify(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200)

    _mock_provider(monkeypatch, verify)

    response = client.post("/api/provider-setup/connect", json={"provider": provider, "api_key": _OPENROUTER_KEY})

    assert response.status_code == 403
    assert "default endpoint" in response.json()["detail"]
    assert requests == []
    assert _credentials(client).load_credentials(provider) is None


@pytest.mark.parametrize("own_key", ["inline", "client_params", "dashboard", "authorization", "x-api-key"])
def test_connect_does_not_use_a_public_model_with_its_own_key_to_probe_a_shared_proxy_key(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    own_key: str,
) -> None:
    """The private proxy is the only consumer of the pasted shared key, not the public model."""
    config = _hosted_config()
    proxy = config.models["default"]
    proxy.provider = "openai"
    proxy.tags = ["trusted"]
    proxy.extra_kwargs = {"base_url": "https://proxy.example/v1"}
    public = proxy.model_copy(update={"extra_kwargs": None})
    if own_key == "inline":
        public.api_key = "public-key"
    elif own_key == "client_params":
        public.extra_kwargs = {"client_params": {"api_key": "public-key"}}
    elif own_key == "authorization":
        public.extra_kwargs = {"default_headers": {"Authorization": "Bearer public-key"}}
    elif own_key == "x-api-key":
        public.extra_kwargs = {"client_params": {"default_headers": {"X-API-Key": "public-key"}}}
    else:
        _credentials(client).save_credentials("model:public", {"api_key": "public-key", "_source": "ui"})
    config.models["public"] = public
    config.ai_policy = AIPolicyConfig(default=["trusted"])
    publish_api_config(app, config)
    checks: list[str] = []

    def verify(request: httpx.Request) -> httpx.Response:
        checks.append(str(request.url))
        return httpx.Response(200)

    _mock_provider(monkeypatch, verify)
    response = client.post("/api/provider-setup/connect", json={"provider": "openai", "api_key": "proxy-key"})

    assert response.status_code == 403
    assert checks == []
    assert _credentials(client).load_credentials("openai") is None


@pytest.mark.parametrize("endpoint_source", ["base_url", "client_params", "runtime_env"])
def test_connect_allows_explicit_official_endpoint_under_policy(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    endpoint_source: str,
) -> None:
    """An explicitly selected official endpoint is still the shared key's permitted destination."""
    config = _hosted_config()
    model = config.models["default"]
    model.provider = "openai"
    model.tags = ["trusted"]
    config.ai_policy = AIPolicyConfig(default=["trusted"])
    endpoint = "https://api.openai.com/v1"
    if endpoint_source == "base_url":
        model.extra_kwargs = {"base_url": endpoint}
    elif endpoint_source == "client_params":
        model.extra_kwargs = {"client_params": {"base_url": f"{endpoint}/"}, "base_url": "https://unused.example/v1"}
    else:
        snapshot = api_snapshot(app)
        paths = snapshot.runtime_paths
        snapshot.runtime_paths = replace(paths, env_file_values={**paths.env_file_values, "OPENAI_BASE_URL": endpoint})
    publish_api_config(app, config)
    checks: list[str] = []

    def verify(request: httpx.Request) -> httpx.Response:
        checks.append(str(request.url))
        return httpx.Response(200)

    _mock_provider(monkeypatch, verify)
    response = client.post("/api/provider-setup/connect", json={"provider": "openai", "api_key": "public-key"})

    assert response.status_code == 200
    assert checks == [f"{endpoint}/models"]
    assert _credentials(client).load_credentials("openai") == {"api_key": "public-key", "_source": "ui"}


def test_connect_anthropic_uses_models_endpoint_and_reports_remaining_openrouter_models(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An Anthropic key is saved, but the OpenRouter default model still needs its own key."""
    requests: list[httpx.Request] = []

    def anthropic(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"data": []})

    _mock_provider(monkeypatch, anthropic)

    response = client.post("/api/provider-setup/connect", json={"provider": "anthropic", "api_key": "sk-ant-test"})

    assert response.status_code == 200
    assert response.json() == {
        "service": "anthropic",
        "missing": [{"provider": "openrouter", "models": ["default"]}],
    }
    assert str(requests[0].url) == "https://api.anthropic.com/v1/models"
    assert requests[0].headers["x-api-key"] == "sk-ant-test"
    assert requests[0].headers["anthropic-version"] == "2023-06-01"


@pytest.mark.parametrize(
    ("params", "headers", "model_headers", "status"),
    [
        ({"profile": "company"}, "", {}, 403),
        ({"config": {"profile": "company"}}, "", {}, 403),
        ({}, "X-Trace: hello\nAUTHORIZATION: Bearer private", {}, 200),
        ({}, "x-API-KEY: private", {}, 403),
        ({}, "X-Trace: hello", {}, 200),
        ({}, "", {"Authorization": "Bearer private"}, 200),
        ({}, "", {"X-Api-Key": "private"}, 403),
    ],
)
def test_anthropic_connect_requires_a_proven_default_endpoint_and_shared_key_consumer(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, object],
    headers: str,
    model_headers: dict[str, str],
    status: int,
) -> None:
    """SDK profiles can redirect the endpoint, and only X-Api-Key in either header source replaces the shared key."""
    config = _hosted_config()
    model = config.models["sonnet"]
    model.extra_kwargs = {"client_params": params, "default_headers": model_headers}
    model.tags = ["trusted"]
    config.ai_policy = AIPolicyConfig(default=["trusted"])
    snapshot = api_snapshot(app)
    paths = snapshot.runtime_paths
    snapshot.runtime_paths = replace(paths, process_env={**paths.process_env, "ANTHROPIC_CUSTOM_HEADERS": headers})
    publish_api_config(app, config)
    requests: list[httpx.Request] = []

    def verify(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200)

    _mock_provider(monkeypatch, verify)

    response = client.post("/api/provider-setup/connect", json={"provider": "anthropic", "api_key": "shared-key"})

    assert response.status_code == status
    assert len(requests) == int(status == 200)


@pytest.mark.parametrize("status_code", [401, 403])
def test_connect_rejected_key_is_not_saved_or_echoed(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    status_code: int,
) -> None:
    """A key the provider rejects returns a clear error and is never stored, logged, or echoed."""
    _mock_provider(monkeypatch, lambda _request: httpx.Response(status_code, json={"error": "invalid key"}))

    response = client.post("/api/provider-setup/connect", json={"provider": "openai", "api_key": _OPENROUTER_KEY})

    assert response.status_code == 400
    assert response.json() == {
        "detail": "OpenAI rejected this API key. Check that you copied the whole key and that it is active.",
    }
    assert _credentials(client).load_credentials("openai") is None
    captured = capsys.readouterr()
    assert _OPENROUTER_KEY not in caplog.text + captured.out + captured.err


def test_connect_reports_unreachable_provider_without_saving(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Network failures ask the user to retry and never store an unverified key."""

    def unreachable(request: httpx.Request) -> httpx.Response:
        message = "connection refused"
        raise httpx.ConnectError(message, request=request)

    _mock_provider(monkeypatch, unreachable)

    response = client.post("/api/provider-setup/connect", json={"provider": "openrouter", "api_key": _OPENROUTER_KEY})

    assert response.status_code == 502
    assert response.json() == {"detail": "Could not reach OpenRouter to verify the key. Try again in a moment."}
    assert _credentials(client).load_credentials("openrouter") is None


def test_connect_reports_provider_outage_without_saving(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Provider-side failures other than auth rejections are reported as temporary."""
    _mock_provider(monkeypatch, lambda _request: httpx.Response(503))

    response = client.post("/api/provider-setup/connect", json={"provider": "openrouter", "api_key": _OPENROUTER_KEY})

    assert response.status_code == 502
    assert "HTTP 503" in response.json()["detail"]
    assert _credentials(client).load_credentials("openrouter") is None


def test_connect_rejects_provider_redirect_without_saving(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A provider redirect is never followed or treated as verification."""
    requests: list[str] = []

    def redirect(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        return httpx.Response(307, headers={"Location": "https://example.org/verify"})

    _mock_provider(monkeypatch, redirect)

    with capture_logs() as logs:
        response = client.post(
            "/api/provider-setup/connect",
            json={"provider": "openrouter", "api_key": _OPENROUTER_KEY},
        )

    assert response.status_code == 502
    assert requests == ["https://openrouter.ai/api/v1/key"]
    assert "HTTP 307" in response.json()["detail"]
    assert _credentials(client).load_credentials("openrouter") is None
    assert any(log["event"] == "provider_key_check_failed" for log in logs)
    assert _OPENROUTER_KEY not in response.text + caplog.text + repr(logs)


def test_connect_rejects_blank_key_and_unknown_provider(client: TestClient) -> None:
    """Blank keys and providers outside the setup list never reach a provider."""
    blank = client.post("/api/provider-setup/connect", json={"provider": "openrouter", "api_key": "   "})
    unknown = client.post("/api/provider-setup/connect", json={"provider": "groq", "api_key": "gsk-test"})

    assert blank.status_code == 400
    assert blank.json() == {"detail": "Paste an API key first."}
    assert unknown.status_code == 422
