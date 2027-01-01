"""Tests for doctor's Vertex AI Claude failure classification and embedder check."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import google.auth
import httpx
import ollama
import pytest
import typer
from google.auth.exceptions import DefaultCredentialsError, RefreshError
from google.oauth2.credentials import Credentials

from mindroom.cli.doctor import (
    _check_config_valid,
    _check_matrix_homeserver,
    _check_memory_config,
    _check_memory_embedder,
    _check_memory_llm,
    _check_pairing,
    _check_providers,
    _classify_vertexai_claude_error,
    _endpoint_settings,
    _validate_provider_key,
    _validate_vertexai_claude_connection,
    doctor,
)
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.main import Config
from mindroom.config.matrix import MatrixSyncConfig
from mindroom.config.models import ModelConfig, RouterConfig
from mindroom.constants import env_key_for_provider, resolve_primary_runtime_paths
from mindroom.credentials.manager import CredentialsManager, get_runtime_shared_credentials_manager
from mindroom.credentials.sync import get_api_key_for_provider, get_embedder_api_key
from mindroom.llm.errors import ProviderError, ProviderUnavailable
from mindroom.providers import credentials as provider_credentials
from mindroom.providers.anthropic import messages as claude_messages
from mindroom.providers.key_checks import _RUNTIME_ENDPOINT_VARIABLES, PROVIDER_KEY_CHECKS, model_uses_probe_endpoint
from mindroom.providers.key_checks import provider_endpoint_variables as _endpoint_variables
from mindroom.providers.openai.build import ENDPOINT_VARIABLES
from tests.memory_plugin_support import write_memory_plugin
from tests.providers.anthropic_family_support import ROUTE_CONFIGS, provider_for
from tests.providers.golden_support import Wire

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths


def _api_status_error(status_code: int, message: str) -> ProviderError:
    return ProviderError(message, provider="VertexAI", status_code=status_code)


def test_the_vertex_claude_probe_asks_for_one_output_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The probe caps its reply through the model's own ``max_tokens``, over any value the model authored."""
    built: list[ModelConfig] = []

    def build_provider(model_config: ModelConfig, _runtime_paths: RuntimePaths) -> None:
        built.append(model_config)
        msg = "probe stopped here"
        raise ValueError(msg)

    monkeypatch.setattr(claude_messages, "build_provider", build_provider)
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "mindroom_data",
        process_env={},
    )
    authored = {"project_id": "test-project", "region": "us-east5", "max_tokens": 4096}
    model = ModelConfig(provider="vertexai_claude", id="claude-sonnet-5-6", extra_kwargs=authored)

    assert _validate_vertexai_claude_connection(model, runtime_paths) == (None, "probe stopped here")
    assert [config.extra_kwargs for config in built] == [{"timeout": 10, **authored, "max_tokens": 1}]


def test_publisher_model_not_found_explains_model_garden() -> None:
    """A 404 should point at per-project/region model availability, not just the code."""
    original_message = "Publisher model `claude-x` was not found or your project does not have access to it."
    valid, detail = _classify_vertexai_claude_error(_api_status_error(404, original_message))

    assert valid is False
    assert detail.startswith("HTTP 404: model not available in this project/region")
    assert "Model Garden" in detail
    assert original_message in detail


def test_service_disabled_explains_api_enablement() -> None:
    """A SERVICE_DISABLED 403 should name the API that needs enabling."""
    valid, detail = _classify_vertexai_claude_error(
        _api_status_error(403, "Agent Platform API has not been used... reason: SERVICE_DISABLED"),
    )

    assert valid is False
    assert detail == "HTTP 403: the Vertex AI API (aiplatform.googleapis.com) is not enabled in this project"


# Google's answer to a Vertex AI request whose project has the Vertex AI API disabled, in Google's AIP-193 error shape
# rather than Anthropic's; Google may also send it as a one-element list.
_VERTEX_API_DISABLED = {
    "error": {
        "code": 403,
        "message": "Vertex AI API has not been used in project 123 before or it is disabled. Enable it by visiting "
        "https://console.developers.google.com/apis/api/aiplatform.googleapis.com/overview?project=123 then retry.",
        "status": "PERMISSION_DENIED",
        "details": [
            {
                "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                "reason": "SERVICE_DISABLED",
                "domain": "googleapis.com",
            },
        ],
    },
}


@pytest.mark.parametrize("body", [_VERTEX_API_DISABLED, [_VERTEX_API_DISABLED]], ids=["object", "list"])
def test_a_disabled_vertex_ai_api_is_named_from_google_s_answer(
    body: object,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Google's 403 reaches the check through the Claude adapter with the reason that says the API is disabled."""
    wire = Wire(httpx.Response(403, json=body))
    monkeypatch.setattr(
        claude_messages,
        "build_provider",
        lambda _config, _paths: provider_for(ROUTE_CONFIGS["vertexai_claude"], tmp_path / "probe", wire.client),
    )
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "mindroom_data",
        process_env={},
    )
    model = ModelConfig(**ROUTE_CONFIGS["vertexai_claude"])

    assert _validate_vertexai_claude_connection(model, runtime_paths) == (
        False,
        "HTTP 403: the Vertex AI API (aiplatform.googleapis.com) is not enabled in this project",
    )
    assert len(wire.requests) == 1


def test_plain_permission_denied_points_at_iam() -> None:
    """A non-SERVICE_DISABLED 403 should point at IAM access."""
    valid, detail = _classify_vertexai_claude_error(_api_status_error(403, "Permission denied on resource."))

    assert valid is False
    assert detail == "HTTP 403: permission denied — check the credentials' IAM access to Vertex AI in this project"


def test_other_status_codes_stay_compact() -> None:
    """Unclassified statuses keep the previous compact HTTP detail."""
    valid, detail = _classify_vertexai_claude_error(_api_status_error(500, "boom"))

    assert valid is False
    assert detail == "HTTP 500"


@pytest.mark.parametrize(
    "error",
    [
        DefaultCredentialsError("no ADC"),
        ProviderUnavailable("token service unreachable", provider="VertexAI", code="connection_error"),
        ProviderError("connection refused", provider="VertexAI"),
    ],
    ids=["missing-credentials", "token-service-unreachable", "endpoint-unreachable"],
)
def test_unverifiable_checks_stay_inconclusive(error: Exception) -> None:
    """Missing credentials and unreachable services remain a warning, not a failure."""
    valid, detail = _classify_vertexai_claude_error(error)

    assert valid is None
    assert detail == str(error)


class _RejectedCredentials(Credentials):
    """Google credentials whose token endpoint rejects every refresh, as for a deleted service-account key."""

    def __init__(self) -> None:
        super().__init__(token=None)

    def refresh(self, request: object) -> None:  # noqa: ARG002 - google-auth passes its transport
        msg = "invalid_grant: Invalid JWT Signature."
        raise RefreshError(msg)


def test_rejected_vertex_credentials_fail_with_the_reason(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Credentials the token endpoint rejects fail the check with the token endpoint's reason, not a bare status."""
    monkeypatch.setattr(google.auth, "default", lambda scopes: (_RejectedCredentials(), "adc-project"))  # noqa: ARG005
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "mindroom_data",
        process_env={},
    )
    model = ModelConfig(
        provider="vertexai_claude",
        id="claude-sonnet-5-6",
        extra_kwargs={"project_id": "test-project", "region": "us-east5"},
    )

    valid, detail = _validate_vertexai_claude_connection(model, runtime_paths)

    assert valid is False
    assert detail == "Google credentials were rejected: invalid_grant: Invalid JWT Signature."


def _openai_embedder_config(host: str | None = None) -> Config:
    embedder: dict[str, object] = {"provider": "openai"}
    if host is not None:
        embedder["config"] = {"host": host}
    return Config(memory={"backend": "mem0", "embedder": embedder}, router=RouterConfig(model="default"))


def _doctor_runtime_paths(tmp_path: Path) -> RuntimePaths:
    return resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "storage")


def test_provider_key_placeholder_warns_not_set_and_is_never_validated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A skipped first-run key leaves the starter placeholder, which doctor reports as not set instead of invalid."""
    (tmp_path / ".env").write_text("OPENAI_API_KEY=your-openai-key-here\n", encoding="utf-8")
    runtime_paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})
    validated: list[object] = []
    monkeypatch.setattr(
        "mindroom.cli.doctor._validate_provider_key",
        lambda *args: validated.append(args) or (False, "HTTP 401"),
    )

    config = Config(
        models={"default": ModelConfig(provider="openai", id="gpt-6-astra")},
        router=RouterConfig(model="default"),
    )

    result = _check_providers(config, runtime_paths)

    assert result == (0, 0, 1)
    assert validated == []
    assert "openai: Set OPENAI_API_KEY (models: default)" in capsys.readouterr().out


def test_doctor_warns_about_the_environment_a_model_reads_but_nothing_sets(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A missing Bedrock region and Azure endpoint are warnings, as `config validate` reports them."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        process_env={"AZURE_OPENAI_API_KEY": "azure-key"},
    )
    config = Config(
        models={
            "default": ModelConfig(provider="bedrock_claude", id="anthropic.claude-opus-5"),
            "azure": ModelConfig(provider="azure", id="gpt-6-astra"),
        },
        router=RouterConfig(model="default"),
    )

    # The third warning is the Azure key's: Azure has no key check, so its key is never probed.
    assert _check_providers(config, runtime_paths) == (0, 0, 3)
    output = " ".join(capsys.readouterr().out.split())
    assert "bedrock_claude: Set AWS_REGION (models: default)" in output
    assert "azure: Set AZURE_OPENAI_ENDPOINT (models: azure)" in output


@pytest.mark.parametrize(
    ("provider", "url", "headers"),
    [
        # The request the dashboard's provider setup sends for the same key.
        ("openrouter", "https://openrouter.ai/api/v1/key", {"Authorization": "Bearer k"}),
        ("anthropic", "https://api.anthropic.com/v1/models", {"x-api-key": "k", "anthropic-version": "2023-06-01"}),
        ("openai", "https://api.openai.com/v1/models", {"Authorization": "Bearer k"}),
        ("gemini", "https://generativelanguage.googleapis.com/v1beta/models", {"x-goog-api-key": "k"}),
        ("groq", "https://api.groq.com/openai/v1/models", {"Authorization": "Bearer k"}),
    ],
)
def test_a_provider_key_is_checked_with_the_request_that_proves_it_valid(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    url: str,
    headers: dict[str, str],
) -> None:
    """Doctor sends the dashboard's key check, so an OpenRouter key is read back from its key endpoint."""
    sent: list[tuple[str, dict[str, str]]] = []

    def get(url: str, *, headers: dict[str, str], **_kwargs: object) -> httpx.Response:
        sent.append((url, headers))
        return httpx.Response(200, request=httpx.Request("GET", url))

    monkeypatch.setattr("mindroom.cli.doctor.httpx.get", get)

    assert _validate_provider_key(provider, "k") == (True, "")
    assert sent == [(url, headers)]


@pytest.mark.parametrize("provider", ["zai", "huggingface"])
def test_a_provider_without_a_key_check_is_not_probed(monkeypatch: pytest.MonkeyPatch, provider: str) -> None:
    """Only a route with a known key check is probed, so an unknown key style cannot misreport a valid key."""

    def get(url: str, **_kwargs: object) -> httpx.Response:
        raise AssertionError(url)

    monkeypatch.setattr("mindroom.cli.doctor.httpx.get", get)

    assert _validate_provider_key(provider, "k") == (None, "no key check for this provider")


def _ollama_servers(monkeypatch: pytest.MonkeyPatch, status: int = 200) -> list[httpx.Request]:
    """Answer the Ollama SDK clients doctor builds with ``status`` and return the requests they sent.

    ``httpx.get`` records nothing, so a check that bypasses the SDK client shows up as a missing request.
    """
    sent: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(status, json={"models": []})

    transport = httpx.MockTransport(respond)

    class _Client(ollama.Client):
        def __init__(self, host: str | None = None, **kwargs: Any) -> None:  # noqa: ANN401
            super().__init__(host, transport=transport, **kwargs)

    monkeypatch.setattr(ollama, "Client", _Client)
    monkeypatch.setattr(
        "mindroom.cli.doctor.httpx.get",
        lambda url, **_kwargs: httpx.Response(200, request=httpx.Request("GET", url)),
    )
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    return sent


def _servers_and_keys(sent: list[httpx.Request]) -> list[tuple[str, str | None]]:
    return [(str(request.url), request.headers.get("authorization")) for request in sent]


def test_doctor_checks_each_accepted_provider_spelling_as_the_route_the_runtime_uses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Spellings config load accepts group under the runtime's route and get that route's checks."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        process_env={"ANTHROPIC_VERTEX_PROJECT_ID": "project", "CLOUD_ML_REGION": "global"},
    )
    probed = _ollama_servers(monkeypatch)
    vertex_models: list[str] = []

    def validate_vertex(model_config: ModelConfig, _runtime_paths: RuntimePaths) -> tuple[bool, str]:
        vertex_models.append(model_config.id)
        return True, ""

    monkeypatch.setattr("mindroom.cli.doctor._validate_vertexai_claude_connection", validate_vertex)
    config = Config(
        models={
            "default": ModelConfig(provider="Ollama", id="qwen3.8:27b", host="http://gpu.example:11434"),
            "small": ModelConfig(provider=" ollama ", id="qwen3.8:27b"),
            "claude": ModelConfig(provider="VertexAI-Claude", id="claude-sonnet-5-6"),
        },
        router=RouterConfig(model="default"),
    )

    assert _check_providers(config, runtime_paths) == (3, 0, 0)
    assert "Providers: ollama (2 models), vertexai_claude (1 model)" in capsys.readouterr().out
    assert _servers_and_keys(probed) == [
        ("http://gpu.example:11434/api/tags", None),
        ("http://localhost:11434/api/tags", None),
    ]
    assert vertex_models == ["claude-sonnet-5-6"]


def test_doctor_skips_bare_vertex_probe_when_a_model_stage_is_selected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A diagnostic must not call the bare adapter when a model stage was selected."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        process_env={"ANTHROPIC_VERTEX_PROJECT_ID": "project", "CLOUD_ML_REGION": "global"},
    )
    config = Config(
        model_stage="plugin:example-stage",
        models={
            "default": ModelConfig(provider="vertexai_claude", id="claude-sonnet-5-6"),
        },
    )
    monkeypatch.setattr("mindroom.cli.doctor._validate_vertexai_claude_connection", lambda *_: (True, ""))
    assert _check_providers(config, runtime_paths) == (0, 0, 1)
    assert "model stage" in capsys.readouterr().out


def test_doctor_checks_the_env_files_ollama_server_for_a_model_without_a_host(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An Ollama model that sets no host, as config init writes them, is checked at the `.env` OLLAMA_HOST."""
    runtime_paths = _runtime_with_env(tmp_path, {"OLLAMA_HOST": "http://gpu.example:11434"})
    probed = _ollama_servers(monkeypatch)
    model = ModelConfig(
        provider="ollama",
        id="gemma4",
        context_window=32768,
        extra_kwargs={"options": {"num_ctx": 32768}},
    )
    config = Config(models={"default": model}, router=RouterConfig(model="default"))

    assert _check_providers(config, runtime_paths) == (1, 0, 0)
    assert _servers_and_keys(probed) == [("http://gpu.example:11434/api/tags", None)]


def test_doctor_checks_each_ollama_server_through_the_client_its_models_send_with(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each server is checked once with its first model's key, ``client_params.host`` wins, and a bare host works."""
    runtime_paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})
    probed = _ollama_servers(monkeypatch)
    proxied = {"client_params": {"host": "https://ollama.example"}}
    config = Config(
        models={
            "gpu": ModelConfig(provider="ollama", id="qwen3.8:27b", host="gpu.example:11434", api_key="gpu-key"),
            "proxied": ModelConfig(
                provider="ollama",
                id="qwen3.8:27b",
                host="http://ignored.example:11434",
                extra_kwargs=proxied,
            ),
            "also_gpu": ModelConfig(provider="ollama", id="gemma4", host="gpu.example:11434", api_key="gpu-key"),
        },
        router=RouterConfig(model="gpu"),
    )

    assert _check_providers(config, runtime_paths) == (2, 0, 0)
    assert _servers_and_keys(probed) == [
        ("http://gpu.example:11434/api/tags", "Bearer gpu-key"),
        ("https://ollama.example/api/tags", None),
    ]


def test_doctor_checks_each_key_the_models_on_one_ollama_server_send(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Models on one server with different keys are each checked and named; ones differing only in timeout once."""
    runtime_paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})
    probed = _ollama_servers(monkeypatch)
    host = "https://ollama.example"
    config = Config(
        models={
            "first": ModelConfig(provider="ollama", id="qwen3.8:27b", host=host, api_key="first-key"),
            "second": ModelConfig(provider="ollama", id="gemma4", host=host, api_key="second-key"),
            "again": ModelConfig(
                provider="ollama",
                id="m",
                host=host,
                api_key="first-key",
                extra_kwargs={"timeout": 30},
            ),
        },
        router=RouterConfig(model="first"),
    )

    assert _check_providers(config, runtime_paths) == (2, 0, 0)
    assert _servers_and_keys(probed) == [
        ("https://ollama.example/api/tags", "Bearer first-key"),
        ("https://ollama.example/api/tags", "Bearer second-key"),
    ]
    output = capsys.readouterr().out
    assert "models.first, models.again: ollama reachable (https://ollama.example)" in output
    assert "models.second: ollama reachable (https://ollama.example)" in output


def test_doctor_checks_an_ollama_server_with_the_key_the_dashboard_saved_for_its_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A key saved in the dashboard for the model replaces the configured one, as it does for the model's replies."""
    runtime_paths = _runtime_with_env(tmp_path, {}, dashboard={"model:gpu": "saved-key"})
    probed = _ollama_servers(monkeypatch)
    model = ModelConfig(provider="ollama", id="qwen3.8:27b", host="http://gpu.example:11434", api_key="stale-key")
    config = Config(models={"gpu": model}, router=RouterConfig(model="gpu"))

    assert _check_providers(config, runtime_paths) == (1, 0, 0)
    assert _servers_and_keys(probed) == [("http://gpu.example:11434/api/tags", "Bearer saved-key")]


def test_doctor_skips_the_ollama_server_of_a_model_whose_key_variable_is_unset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A key written as ``${NAME}`` with no value is never sent to the server as the key."""
    runtime_paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})
    probed = _ollama_servers(monkeypatch)
    model = ModelConfig(provider="ollama", id="m", host="https://ollama.example", api_key="${OLLAMA_TEAM_API_KEY}")
    config = Config(models={"default": model}, router=RouterConfig(model="default"))

    assert _check_providers(config, runtime_paths) == (0, 0, 2)
    assert probed == []
    output = capsys.readouterr().out
    assert "ollama: Set OLLAMA_TEAM_API_KEY (models: default)" in output
    assert "models.default: could not read its Ollama settings (OLLAMA_TEAM_API_KEY not set)" in output


def test_doctor_fails_an_ollama_server_that_rejects_the_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A server that answers with an error, such as a rejected key, fails the check with its status.

    The check waits at most 5 seconds whatever ``timeout`` the model's replies wait.
    """
    runtime_paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})
    sent = _ollama_servers(monkeypatch, status=401)
    model = ModelConfig(provider="ollama", id="m", host="https://ollama.example", extra_kwargs={"timeout": 600})
    config = Config(models={"default": model}, router=RouterConfig(model="default"))

    assert _check_providers(config, runtime_paths) == (0, 1, 0)
    assert "models.default: ollama unreachable: https://ollama.example (HTTP 401)" in capsys.readouterr().out
    assert [request.extensions["timeout"]["read"] for request in sent] == [5]


@pytest.mark.parametrize("exported", [False, True])
def test_doctor_checks_the_ollama_servers_memory_reaches_as_the_runtime_resolves_them(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exported: bool,
) -> None:
    """Vector probes use the runtime's distinct hosts and only the SDK's process export for auth."""
    probed = _ollama_servers(monkeypatch)
    if exported:
        monkeypatch.setenv("OLLAMA_API_KEY", "exported-key")
    else:
        monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    runtime_paths = _runtime_with_env(
        tmp_path,
        {"OLLAMA_HOST": "http://saved.example:11434", "OLLAMA_API_KEY": "embed-key"},
    )
    config = Config(
        memory={
            "backend": "mem0",
            "llm": {
                "provider": "ollama",
                "config": {
                    "model": "qwen3.8:27b",
                    "ollama_base_url": "http://llm.example:11434",
                    "api_key": "${IGNORED}",
                },
            },
            "embedder": {"provider": "ollama", "config": {"model": "nomic-embed-text", "host": "http://embed.example"}},
        },
        router=RouterConfig(model="default"),
    )

    assert _check_memory_llm(config, runtime_paths) == (1, 0, 0)
    assert _check_memory_embedder(config, runtime_paths, vector_memory=True) == (1, 0, 0)
    assert _check_memory_embedder(config, runtime_paths) == (1, 0, 0)
    key = "Bearer exported-key" if exported else None
    assert _servers_and_keys(probed) == [
        ("http://llm.example:11434/api/tags", key),
        ("http://saved.example:11434/api/tags", key),
        ("http://saved.example:11434/api/tags", "Bearer embed-key"),
    ]


def test_doctor_checks_the_saved_ollama_host_for_a_memory_llm_without_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An Ollama memory LLM whose ``config`` sets no host reaches the saved Ollama host, as a model does."""
    runtime_paths = _runtime_with_env(tmp_path, {"OLLAMA_HOST": "http://saved.example:11434"})
    probed = _ollama_servers(monkeypatch)
    config = Config(
        memory={"backend": "mem0", "llm": {"provider": "ollama", "config": {"model": "qwen3.8:27b"}}},
        router=RouterConfig(model="default"),
    )

    assert _check_memory_llm(config, runtime_paths) == (1, 0, 0)
    assert _servers_and_keys(probed) == [("http://saved.example:11434/api/tags", None)]
    assert "Memory LLM: ollama reachable (http://saved.example:11434)" in capsys.readouterr().out


def test_doctor_reports_ollama_settings_it_cannot_read_and_goes_on(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An unreadable credential store leaves each Ollama check a warning instead of ending doctor."""
    runtime_paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})
    probed = _ollama_servers(monkeypatch)

    def unreadable(**_kwargs: object) -> str:
        msg = "credentials store is not readable"
        raise PermissionError(msg)

    monkeypatch.setattr("mindroom.providers.ollama.adapter.get_ollama_host", unreadable)
    monkeypatch.setattr("mindroom.memory.config.get_ollama_host", unreadable)
    config = Config(
        models={"default": ModelConfig(provider="ollama", id="qwen3.8:27b")},
        memory={"backend": "mem0"},
        router=RouterConfig(model="default"),
    )

    assert _check_providers(config, runtime_paths) == (0, 0, 1)
    assert _check_memory_llm(config, runtime_paths) == (0, 0, 1)
    output = " ".join(capsys.readouterr().out.split())
    assert "models.default: could not read its Ollama settings (credentials store is not readable)" in output
    assert "Memory LLM: could not read its Ollama settings (credentials store is not readable)" in output
    assert probed == []


_LONG_MODEL_NAME = "m:fire:-a-model-name-long-enough-to-push-each-doctor-line-past-eighty-columns"
_LONG_HOST = f"http://ollama.example:11434/{'a-long-path-segment-' * 4}"


def test_doctor_prints_ollama_model_names_hosts_and_errors_whole_on_one_line(
    narrow_markup_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Each Ollama result keeps a model name with an emoji code, a long host, and its error as written, on one line."""
    runtime_paths = _runtime_with_env(narrow_markup_dir, {})
    results = iter([(True, ""), (False, "HTTP 401"), (None, f"Cannot reach {_LONG_HOST}")])
    monkeypatch.setattr("mindroom.cli.doctor._ollama_reachable", lambda _options: next(results))
    hosted = Config(
        models={_LONG_MODEL_NAME: ModelConfig(provider="ollama", id="gemma4", host=_LONG_HOST)},
        router=RouterConfig(model=_LONG_MODEL_NAME),
    )
    without_host = Config(
        models={_LONG_MODEL_NAME: ModelConfig(provider="ollama", id="gemma4")},
        router=RouterConfig(model=_LONG_MODEL_NAME),
    )

    for _ in range(3):
        _check_providers(hosted, runtime_paths)

    def unreadable(**_kwargs: object) -> str:
        msg = f"Cannot read {_LONG_HOST}"
        raise PermissionError(msg)

    monkeypatch.setattr("mindroom.providers.ollama.adapter.get_ollama_host", unreadable)
    _check_providers(without_host, runtime_paths)

    lines = capsys.readouterr().out.splitlines()
    subject = f"models.{_LONG_MODEL_NAME}"
    assert f"✓ {subject}: ollama reachable ({_LONG_HOST})" in lines
    assert f"✗ {subject}: ollama unreachable: {_LONG_HOST} (HTTP 401)" in lines
    assert f"! {subject}: ollama: could not reach {_LONG_HOST} (Cannot reach {_LONG_HOST})" in lines
    assert f"! {subject}: could not read its Ollama settings (Cannot read {_LONG_HOST})" in lines


def test_doctor_prints_unchecked_and_missing_keys_whole_on_one_line(
    narrow_markup_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An unchecked key, a missing key, and the memory LLM keep a model name with an emoji code whole on one line."""
    with_key = _runtime_with_env(narrow_markup_dir, {"OPENAI_API_KEY": "shared"})
    endpoint = Config(
        models={_LONG_MODEL_NAME: ModelConfig(provider="openai", id="m", host=_LONG_HOST)},
        router=RouterConfig(model=_LONG_MODEL_NAME),
    )
    _check_providers(endpoint, with_key)
    without_key = _runtime_with_env(narrow_markup_dir, {})
    keyless = Config(
        models={_LONG_MODEL_NAME: ModelConfig(provider="openai", id="m")},
        memory={"backend": "mem0", "llm": {"provider": "openai", "config": {"model": _LONG_MODEL_NAME}}},
        router=RouterConfig(model=_LONG_MODEL_NAME),
    )
    _check_providers(keyless, without_key)
    _check_memory_llm(keyless, without_key)

    lines = capsys.readouterr().out.splitlines()
    assert (
        f"! openai: OPENAI_API_KEY not checked: models.{_LONG_MODEL_NAME}.host "
        "may send it elsewhere or send another key in its place"
    ) in lines
    assert f"! openai: Set OPENAI_API_KEY (models: {_LONG_MODEL_NAME})" in lines
    assert f"! Memory LLM (openai/{_LONG_MODEL_NAME}): OPENAI_API_KEY not set" in lines


def test_doctor_prints_the_default_memory_ollama_whole_on_one_line(
    narrow_markup_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The memory LLM's fallback Ollama server and its error print whole on one line."""
    runtime_paths = _runtime_with_env(narrow_markup_dir, {"OLLAMA_HOST": _LONG_HOST})
    monkeypatch.setattr("mindroom.cli.doctor._ollama_reachable", lambda _options: (None, f"Cannot reach {_LONG_HOST}"))
    config = Config(memory={"backend": "mem0"}, router=RouterConfig(model="default"))

    assert _check_memory_llm(config, runtime_paths) == (0, 1, 0)

    lines = capsys.readouterr().out.splitlines()
    assert f"! Memory LLM not configured (defaults to ollama at {_LONG_HOST}; see memory/config.py fallback)" in lines
    assert f"✗ Default Ollama for memory LLM unreachable ({_LONG_HOST}: Cannot reach {_LONG_HOST})" in lines


def _record_key_checks(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, str]]]:
    """Answer every doctor HTTP request with 200 and return the requests it sent."""
    sent: list[tuple[str, dict[str, str]]] = []

    def get(url: str, *, headers: dict[str, str], **_kwargs: object) -> httpx.Response:
        sent.append((url, headers))
        return httpx.Response(200, request=httpx.Request("GET", url))

    monkeypatch.setattr("mindroom.cli.doctor.httpx.get", get)
    return sent


def _runtime_with_env(
    tmp_path: Path,
    env_file: dict[str, str],
    exported: dict[str, str] | None = None,
    *,
    dashboard: dict[str, str] | None = None,
) -> RuntimePaths:
    """Return runtime paths whose ``.env`` holds ``env_file`` and whose process exports ``exported``.

    The store holds each ``dashboard`` service's key as the dashboard saves it.
    """
    (tmp_path / ".env").write_text("".join(f"{name}={value}\n" for name, value in env_file.items()), encoding="utf-8")
    runtime_paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", process_env=exported or {})
    credentials = get_runtime_shared_credentials_manager(runtime_paths)
    for service, api_key in (dashboard or {}).items():
        credentials.save_credentials(service, {"api_key": api_key, "_source": "ui"})
    return runtime_paths


@pytest.mark.parametrize(
    ("value", "found"),
    [
        (
            {"base_url": "https://a", "client_params": {"api_base": "https://b"}},
            ["m.base_url", "m.client_params.api_base"],
        ),
        ({"client_params": {"http_options": {"baseUrl": "https://a"}}}, ["m.client_params.http_options.baseUrl"]),
        (
            {"client_params": {"apiBase": "https://a", "defaultHeaders": {"X": "y"}}},
            ["m.client_params.apiBase", "m.client_params.defaultHeaders"],
        ),
        ({"host": "https://a", "azure_endpoint": "https://b"}, ["m.host", "m.azure_endpoint"]),
        ({"client_params": {"default_headers": {"Authorization": "Bearer g"}}}, ["m.client_params.default_headers"]),
        ({"base_url": "", "host": None, "default_headers": {}, "temperature": 0.2, "api_key": "k"}, []),
        (None, []),
    ],
)
def test_every_set_base_host_endpoint_or_header_key_counts_as_an_endpoint_setting(
    value: object,
    found: list[str],
) -> None:
    """Doctor never learns which keys a client reads: any set key with an endpoint-like name counts, at any depth."""
    assert _endpoint_settings(value, "m") == found


def test_a_provider_family_s_set_endpoint_variables_count(tmp_path: Path) -> None:
    """Only a set variable of the key's own family whose name ends like an endpoint's counts."""
    runtime_paths = _runtime_with_env(
        tmp_path,
        {"OPENAI_BASE_URL": "https://a", "OPENAI_PROXY_HOST": "h", "GROQ_BASE_URL": " "},
        {
            "OPENAI_API_BASE": "https://b",
            "OPENAI_API_ENDPOINT": "https://c",
            "OPENAI_ORGANIZATION": "org",
            "GOOGLE_GMAIL_ALLOWED_HOSTED_DOMAINS": "example.com",
        },
    )

    assert _endpoint_variables("OPENAI_API_KEY", runtime_paths) == [
        "OPENAI_API_BASE",
        "OPENAI_API_ENDPOINT",
        "OPENAI_BASE_URL",
        "OPENAI_PROXY_HOST",
    ]
    assert _endpoint_variables("GROQ_API_KEY", runtime_paths) == []
    assert _endpoint_variables("GOOGLE_API_KEY", runtime_paths) == []


def test_endpoint_variables_are_read_as_the_providers_read_them(tmp_path: Path) -> None:
    """A blank export does not hide the ``.env`` endpoint, and a ``<NAME>_FILE`` variable sets one, as for providers."""
    endpoint_file = tmp_path / "openai-endpoint"
    endpoint_file.write_text("https://file-gateway.example/v1\n", encoding="utf-8")
    runtime_paths = _runtime_with_env(
        tmp_path,
        {"ANTHROPIC_BASE_URL": "https://gateway.example"},
        {"ANTHROPIC_BASE_URL": "", "OPENAI_BASE_URL_FILE": str(endpoint_file), "GROQ_BASE_URL": ""},
    )

    assert _endpoint_variables("ANTHROPIC_API_KEY", runtime_paths) == ["ANTHROPIC_BASE_URL"]
    assert _endpoint_variables("OPENAI_API_KEY", runtime_paths) == ["OPENAI_BASE_URL"]
    assert _endpoint_variables("GROQ_API_KEY", runtime_paths) == []


_GATEWAY = "https://gateway.example/v1"


@pytest.mark.parametrize(
    ("provider", "model_settings", "env_file", "exported", "reason"),
    [
        pytest.param(
            "openai",
            {"extra_kwargs": {"client_params": {"base_url": _GATEWAY}, "base_url": "https://other.example/v1"}},
            {},
            {},
            "models.gateway.extra_kwargs.client_params.base_url, models.gateway.extra_kwargs.base_url",
            id="client-params-base-url-over-base-url",
        ),
        pytest.param(
            "groq",
            {"extra_kwargs": {"base_url": "https://groq-proxy.example"}},
            {},
            {},
            "models.gateway.extra_kwargs.base_url",
            id="groq-host",
        ),
        pytest.param(
            "OpenAI",
            {"extra_kwargs": {"base_url": _GATEWAY}},
            {},
            {},
            "models.gateway.extra_kwargs.base_url",
            id="accepted-provider-spelling",
        ),
        pytest.param(
            "Anthropic",
            {"extra_kwargs": {"client_params": {"base_url": "https://gateway.example/anthropic"}}},
            {},
            {},
            "models.gateway.extra_kwargs.client_params.base_url",
            id="anthropic-client-params",
        ),
        pytest.param(
            "openrouter",
            {"extra_kwargs": {"client_params": {"base_url": "https://openrouter.ai/api/v1"}}},
            {},
            {},
            "models.gateway.extra_kwargs.client_params.base_url",
            id="openrouter-client-params",
        ),
        pytest.param("openai", {"host": _GATEWAY}, {}, {}, "models.gateway.host", id="model-host"),
        # The SDK sends a configured Authorization header in place of the key it is given.
        pytest.param(
            "openai",
            {
                "extra_kwargs": {
                    "client_params": {"base_url": _GATEWAY, "default_headers": {"Authorization": "Bearer gateway-key"}},
                },
            },
            {},
            {},
            "models.gateway.extra_kwargs.client_params.base_url, models.gateway.extra_kwargs.client_params.default_headers",
            id="authorization-header-at-a-gateway",
        ),
        pytest.param(
            "openai",
            {"extra_kwargs": {"default_headers": {"Authorization": "Bearer gateway-key"}}},
            {},
            {},
            "models.gateway.extra_kwargs.default_headers",
            id="authorization-header-alone",
        ),
        # google-genai takes the endpoint from http_options, in either spelling.
        pytest.param(
            "google",
            {"extra_kwargs": {"client_params": {"http_options": {"base_url": "https://gemini-gateway.example"}}}},
            {},
            {},
            "models.gateway.extra_kwargs.client_params.http_options.base_url",
            id="gemini-http-options",
        ),
        pytest.param(
            "gemini",
            {"extra_kwargs": {"client_params": {"http_options": {"baseUrl": "https://gemini-gateway.example"}}}},
            {},
            {},
            "models.gateway.extra_kwargs.client_params.http_options.baseUrl",
            id="gemini-http-options-camel-case",
        ),
        # client_params.vertexai moves the model to Vertex AI, which reads GOOGLE_VERTEX_BASE_URL.
        pytest.param(
            "google",
            {"extra_kwargs": {"client_params": {"vertexai": True}}},
            {"GOOGLE_VERTEX_BASE_URL": "https://vertex-gateway.example"},
            {},
            "GOOGLE_VERTEX_BASE_URL",
            id="vertexai-client-override",
        ),
        pytest.param(
            "gemini",
            {},
            {},
            {"GOOGLE_GEMINI_BASE_URL": "https://gemini-gateway.example"},
            "GOOGLE_GEMINI_BASE_URL",
            id="gemini-variable-exported",
        ),
        pytest.param("openai", {}, {"OPENAI_BASE_URL": _GATEWAY}, {}, "OPENAI_BASE_URL", id="openai-variable"),
        pytest.param(
            "anthropic",
            {},
            {},
            {"ANTHROPIC_BASE_URL": "https://gateway.example/anthropic"},
            "ANTHROPIC_BASE_URL",
            id="anthropic-variable-exported",
        ),
    ],
)
def test_doctor_skips_the_shared_key_check_wherever_an_endpoint_setting_or_variable_is_set(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    provider: str,
    model_settings: dict[str, object],
    env_file: dict[str, str],
    exported: dict[str, str],
    reason: str,
) -> None:
    """The shared key goes nowhere, neither to the custom server nor to the provider, and doctor says why."""
    env_key = env_key_for_provider(provider)
    assert env_key is not None
    runtime_paths = _runtime_with_env(tmp_path, {env_key: "shared", **env_file}, exported)
    sent = _record_key_checks(monkeypatch)
    config = Config(
        models={"gateway": ModelConfig(provider=provider, id="m", **model_settings)},
        router=RouterConfig(model="gateway"),
    )

    assert _check_providers(config, runtime_paths) == (0, 0, 1)
    assert sent == []
    output = " ".join(capsys.readouterr().out.split())
    assert f"{env_key} not checked: {reason} may send it elsewhere or send another key in its place" in output


@pytest.mark.parametrize(
    ("provider", "env_file", "url"),
    [
        ("openai", {}, "https://api.openai.com/v1/models"),
        ("groq", {}, "https://api.groq.com/openai/v1/models"),
        # Another family's endpoint variable and a Google name containing HOST do not count.
        ("anthropic", {"OPENAI_BASE_URL": _GATEWAY}, "https://api.anthropic.com/v1/models"),
        (
            "google",
            {"GOOGLE_GMAIL_ALLOWED_HOSTED_DOMAINS": "example.com"},
            "https://generativelanguage.googleapis.com/v1beta/models",
        ),
    ],
)
def test_doctor_checks_a_shared_key_at_the_provider_s_own_api(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    env_file: dict[str, str],
    url: str,
) -> None:
    """A model without an endpoint setting or variable gets the shared key checked at its provider's API."""
    env_key = env_key_for_provider(provider)
    assert env_key is not None
    runtime_paths = _runtime_with_env(tmp_path, {env_key: "shared", **env_file})
    sent = _record_key_checks(monkeypatch)
    config = Config(models={"default": ModelConfig(provider=provider, id="m")}, router=RouterConfig(model="default"))

    assert _check_providers(config, runtime_paths) == (1, 0, 0)
    assert [sent_url for sent_url, _headers in sent] == [url]


@pytest.mark.parametrize(
    ("provider", "extra_kwargs", "env_file"),
    [
        # The documented Azure setup: AZURE_OPENAI_ENDPOINT in .env, and a model may also set azure_endpoint.
        (
            "azure",
            {"azure_endpoint": "https://res.openai.azure.com", "azure_deployment": "d"},
            {"AZURE_OPENAI_ENDPOINT": "https://res.openai.azure.com"},
        ),
        ("zai", {"base_url": "https://api.z.ai/api/coding/paas/v4"}, {}),
    ],
)
def test_a_provider_without_a_key_check_gets_one_no_key_check_warning_whatever_its_endpoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    provider: str,
    extra_kwargs: dict[str, str],
    env_file: dict[str, str],
) -> None:
    """Doctor never probes such a key, so its endpoint settings are no reason for a not-checked warning per model."""
    env_key = env_key_for_provider(provider)
    assert env_key is not None
    runtime_paths = _runtime_with_env(tmp_path, {env_key: "k", **env_file})
    sent = _record_key_checks(monkeypatch)
    config = Config(
        models={
            "first": ModelConfig(provider=provider, id="m", extra_kwargs=extra_kwargs),
            "second": ModelConfig(provider=provider, id="m", extra_kwargs=extra_kwargs),
        },
        router=RouterConfig(model="first"),
    )

    assert _check_providers(config, runtime_paths) == (0, 0, 1)
    assert sent == []
    output = " ".join(capsys.readouterr().out.split())
    assert f"{provider}: could not validate {env_key} (no key check for this provider)" in output
    assert "not checked" not in output


@pytest.mark.parametrize(
    ("params", "headers", "probes"),
    [
        ({"profile": "company"}, "", 0),
        ({}, "X-Trace: hello\nAUTHORIZATION: Bearer private", 1),
        ({}, "x-API-KEY: private", 0),
        ({}, "X-Trace: hello", 1),
    ],
)
def test_doctor_does_not_probe_unbound_anthropic_keys_under_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    params: dict[str, object],
    headers: str,
    probes: int,
) -> None:
    """An Anthropic model with an unproven endpoint or a header credential cannot authorize the shared-key probe."""
    runtime_paths = _runtime_with_env(
        tmp_path,
        {"ANTHROPIC_API_KEY": "shared"},
        exported={"ANTHROPIC_CUSTOM_HEADERS": headers},
    )
    sent = _record_key_checks(monkeypatch)
    config = Config(
        ai_policy=AIPolicyConfig(default=["trusted"]),
        models={
            "default": ModelConfig(
                provider="anthropic",
                id="test",
                tags=["trusted"],
                extra_kwargs={"client_params": params},
            ),
        },
    )

    assert _check_providers(config, runtime_paths) == (probes, 0, 0)
    assert len(sent) == probes
    assert ("no permitted destination" in capsys.readouterr().out) == (probes == 0)


def test_doctor_does_not_read_credentials_for_blocked_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only permitted models on a route are checked for a model-specific credential."""
    runtime_paths = _runtime_with_env(tmp_path, {"OPENAI_API_KEY": "shared"})
    sent = _record_key_checks(monkeypatch)
    looked_up: list[str] = []

    def dashboard_key(model_name: str, _runtime_paths: RuntimePaths) -> None:
        looked_up.append(model_name)

    monkeypatch.setattr(provider_credentials, "dashboard_api_key", dashboard_key)
    config = Config(
        ai_policy=AIPolicyConfig(default=["trusted"]),
        models={
            "default": ModelConfig(provider="openai", id="allowed", tags=["trusted"]),
            "blocked": ModelConfig(provider="openai", id="blocked"),
        },
    )

    assert _check_providers(config, runtime_paths) == (1, 0, 0)
    assert len(sent) == 1
    assert set(looked_up) == {"default"}


@pytest.mark.parametrize("headers", ["Authorization: Bearer gw-token", "X-Api-Key: custom-key"])
def test_doctor_does_not_probe_an_anthropic_gateway_key_with_custom_headers_and_no_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    headers: str,
) -> None:
    """The gateway may receive or replace the shared key; the public API must not receive it."""
    paths = _runtime_with_env(
        tmp_path,
        {"ANTHROPIC_API_KEY": "gateway-key"},
        {"ANTHROPIC_CUSTOM_HEADERS": headers},
    )
    sent = _record_key_checks(monkeypatch)
    config = Config(
        models={"default": ModelConfig(provider="anthropic", id="test", extra_kwargs={"base_url": _GATEWAY})},
    )

    assert config.ai_policy is None
    assert _check_providers(config, paths) == (0, 0, 1)
    assert sent == []


def test_doctor_skips_an_endpoint_model_when_the_credential_store_is_unreadable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the store, a model with an endpoint setting may read the shared key, so it is not checked."""
    runtime_paths = _runtime_with_env(tmp_path, {"OPENAI_API_KEY": "shared"})
    sent = _record_key_checks(monkeypatch)

    def unreadable(*_args: object) -> bool:
        raise OSError

    monkeypatch.setattr("mindroom.cli.doctor.model_uses_own_credential", unreadable)
    gateway = {"client_params": {"base_url": _GATEWAY, "api_key": "proxy-key"}}
    config = Config(
        models={"gateway": ModelConfig(provider="openai", id="m", extra_kwargs=gateway)},
        router=RouterConfig(model="gateway"),
    )

    assert _check_providers(config, runtime_paths) == (0, 0, 1)
    assert sent == []


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("policy_enabled", [False, True])
def test_doctor_checks_a_shared_key_at_the_provider_s_own_api_beside_a_custom_endpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    provider: str,
    policy_enabled: bool,
) -> None:
    """A model on the provider's own API still gets the shared key checked there; the gateway model is not checked."""
    env_key = f"{provider.upper()}_API_KEY"
    runtime_paths = _runtime_with_env(tmp_path, {env_key: "shared"})
    sent = _record_key_checks(monkeypatch)
    gateway = {"client_params": {"base_url": _GATEWAY}}
    config = Config(
        ai_policy=AIPolicyConfig(default=["trusted"]) if policy_enabled else None,
        models={
            "hosted": ModelConfig(provider=provider, id="hosted", tags=["trusted"]),
            "gateway": ModelConfig(provider=provider, id="m", tags=["trusted"], extra_kwargs=gateway),
        },
        router=RouterConfig(model="hosted"),
    )

    assert _check_providers(config, runtime_paths) == (1, 0, 1)
    assert sent == [PROVIDER_KEY_CHECKS[provider].request("shared")]
    output = " ".join(capsys.readouterr().out.split())
    assert f"{env_key} not checked: models.gateway.extra_kwargs.client_params.base_url may send" in output


def test_probe_endpoint_variables_match_provider_builders() -> None:
    """The probe's runtime endpoint inputs track the builders that use those variables."""
    assert _RUNTIME_ENDPOINT_VARIABLES == ENDPOINT_VARIABLES | {
        "anthropic": "ANTHROPIC_BASE_URL",
        "google": "GOOGLE_GEMINI_BASE_URL",
    }


_GEMINI_BASE = "https://generativelanguage.googleapis.com"
_GEMINI_GATEWAY_REQUEST = {"generation_config": {"httpOptions": {"baseUrl": _GATEWAY}}}
_GEMINI_DEFAULT_REQUEST = {"generation_config": {"http_options": {"base_url": _GEMINI_BASE}}}


@pytest.mark.parametrize(
    ("settings", "runtime_url", "matches"),
    [
        ({"client_params": {"http_options": None}}, None, True),
        ({"client_params": {"http_options": None}}, _GATEWAY, False),
        ({"client_params": {"http_options": {"baseUrl": _GATEWAY}}}, None, False),
        ({"client_params": {"http_options": {"base_url": f"{_GEMINI_BASE}/"}}}, _GATEWAY, True),
        ({"client_params": {"http_options": []}}, None, False),
        (_GEMINI_GATEWAY_REQUEST, None, False),
        (_GEMINI_GATEWAY_REQUEST | {"generative_model_kwargs": {"http_options": {}}}, None, True),
        (_GEMINI_GATEWAY_REQUEST | {"generative_model_kwargs": {"http_options": None}}, None, True),
        (_GEMINI_DEFAULT_REQUEST | {"client_params": {"http_options": {"base_url": _GATEWAY}}}, None, False),
        (_GEMINI_DEFAULT_REQUEST, _GATEWAY, False),
        ({"generation_config": []}, None, False),
        ({"generative_model_kwargs": "invalid"}, None, False),
        ({"generation_config": {"httpOptions": []}}, None, False),
        ({"generative_model_kwargs": {"http_options": "invalid"}}, None, False),
    ],
)
def test_google_probe_checks_request_endpoint_and_fails_closed_on_opaque_options(
    tmp_path: Path,
    settings: dict[str, object],
    runtime_url: str | None,
    matches: bool,
) -> None:
    """Any used URL must match the probe, and opaque settings cannot establish a binding."""
    model = ModelConfig(provider="google", id="test", extra_kwargs=settings)
    paths = _runtime_with_env(tmp_path, {}, {"GOOGLE_GEMINI_BASE_URL": runtime_url} if runtime_url else {})
    assert model_uses_probe_endpoint(model, runtime_paths=paths) is matches


@pytest.mark.parametrize("policy_enabled", [False, True])
def test_doctor_skips_openai_key_with_process_authorization_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    policy_enabled: bool,
) -> None:
    """Do not probe a shared OpenAI key replaced by process-level SDK authorization."""
    paths = _runtime_with_env(
        tmp_path,
        {"OPENAI_API_KEY": "shared"},
        {"OPENAI_CUSTOM_HEADERS": "aUThorization: Bearer override"},
    )
    sent = _record_key_checks(monkeypatch)
    config = Config(
        ai_policy=AIPolicyConfig(default=["trusted"]) if policy_enabled else None,
        models={"default": ModelConfig(provider="openai", id="test", tags=["trusted"])},
    )
    assert _check_providers(config, paths) == (0, 0, int(not policy_enabled))
    assert not sent
    output = " ".join(capsys.readouterr().out.split())
    assert ("no permitted destination" if policy_enabled else "OPENAI_CUSTOM_HEADERS") in output


@pytest.mark.parametrize(
    ("provider", "api_key", "probe", "diagnostic"),
    [
        ("anthropic", "shared", True, "ANTHROPIC_API_KEY valid"),
        ("openai", "shared", False, "OPENAI_CUSTOM_HEADERS"),
        ("openai", None, False, "OPENAI_API_KEY not set"),
    ],
)
def test_doctor_respects_which_extraction_routes_read_openai_custom_headers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    provider: str,
    api_key: str | None,
    probe: bool,
    diagnostic: str,
) -> None:
    """The Anthropic route does not read OpenAI's process-level authorization override."""
    paths = _runtime_with_env(
        tmp_path,
        {f"{provider.upper()}_API_KEY": api_key} if api_key else {},
        {"OPENAI_CUSTOM_HEADERS": "Authorization: Bearer gw"},
    )
    sent = _record_key_checks(monkeypatch)
    config = Config(memory={"backend": "mem0", "llm": {"provider": provider, "config": {"model": "test"}}})
    assert _check_memory_llm(config, paths) == (int(probe), 0, int(not probe))
    assert sent == ([PROVIDER_KEY_CHECKS[provider].request("shared")] if probe else [])
    assert diagnostic in " ".join(capsys.readouterr().out.split())


def test_doctor_warns_once_per_model_when_no_model_reading_the_shared_key_is_checked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each model that reads the shared key and sets an endpoint gets its own warning, and the key is never sent."""
    runtime_paths = _runtime_with_env(tmp_path, {"OPENAI_API_KEY": "shared"})
    sent = _record_key_checks(monkeypatch)
    gateway = {"client_params": {"base_url": _GATEWAY}}
    config = Config(
        models={
            "first": ModelConfig(provider="openai", id="m", extra_kwargs=gateway),
            "second": ModelConfig(provider="openai", id="m", extra_kwargs=gateway),
        },
        router=RouterConfig(model="first"),
    )

    assert _check_providers(config, runtime_paths) == (0, 0, 2)
    assert sent == []


def test_doctor_names_a_setting_it_did_not_check_as_written(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A settings key that looks like Rich markup appears verbatim in the setting path doctor reports."""
    runtime_paths = _runtime_with_env(tmp_path, {"OPENAI_API_KEY": "shared"})
    sent = _record_key_checks(monkeypatch)
    config = Config(
        models={
            "fast": ModelConfig(
                provider="openai",
                id="m",
                extra_kwargs={"client_params": {"[/fast]": {"base_url": _GATEWAY}}},
            ),
        },
        router=RouterConfig(model="fast"),
    )

    assert _check_providers(config, runtime_paths) == (0, 0, 1)
    assert sent == []
    output = " ".join(capsys.readouterr().out.split())
    assert "OPENAI_API_KEY not checked: models.fast.extra_kwargs.client_params.[/fast].base_url may send" in output


def test_doctor_names_a_rejected_key_that_looks_like_markup_as_written(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A config error that quotes a bracketed key reaches the doctor report verbatim instead of breaking it."""
    (tmp_path / "config.yaml").write_text(
        'models:\n  default:\n    provider: ollama\n    id: gemma4\n  "[/fast]":\n    provider: ollama\n    id: gemma4\n'
        "router:\n  model: default\n",
        encoding="utf-8",
    )

    config, *_counts = _check_config_valid(resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml"))

    assert config is None
    assert "rename models.[/fast] and update every reference" in " ".join(capsys.readouterr().out.split())


def test_doctor_keeps_the_shared_key_from_an_endpoint_that_gets_the_model_s_client_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``client_params`` set an endpoint and a key, so the shared key goes only to the provider."""
    runtime_paths = _runtime_with_env(tmp_path, {"OPENAI_API_KEY": "shared"})
    sent = _record_key_checks(monkeypatch)
    client_params = {"base_url": "https://proxy.example/v1", "api_key": "proxy-key"}
    config = Config(
        models={
            "default": ModelConfig(provider="openai", id="gpt-6-astra", extra_kwargs={"client_params": client_params}),
        },
        router=RouterConfig(model="default"),
    )

    assert _check_providers(config, runtime_paths) == (1, 0, 0)
    assert sent == [("https://api.openai.com/v1/models", {"Authorization": "Bearer shared"})]


_DASHBOARD = "key saved in the dashboard"


@pytest.mark.parametrize(
    ("dashboard", "env_file", "used_key", "origin"),
    [
        pytest.param({"openai": "sk-dashboard"}, {}, "sk-dashboard", _DASHBOARD, id="dashboard"),
        pytest.param({"OPENAI_API_KEY": "sk-dashboard"}, {}, "sk-dashboard", _DASHBOARD, id="dashboard-variable-name"),
        pytest.param({}, {"OPENAI_API_KEY": "sk-env"}, "sk-env", "OPENAI_API_KEY", id="environment"),
        # A key saved in the dashboard wins over the variable.
        pytest.param(
            {"openai": "sk-dashboard"},
            {"OPENAI_API_KEY": "sk-env"},
            "sk-dashboard",
            _DASHBOARD,
            id="dashboard-over-environment",
        ),
        # The provider's own service, which the variable declares, wins over a key saved under the variable's name.
        pytest.param(
            {"OPENAI_API_KEY": "sk-dashboard"},
            {"OPENAI_API_KEY": "sk-env"},
            "sk-env",
            "OPENAI_API_KEY",
            id="environment-over-dashboard-variable-name",
        ),
    ],
)
def test_doctor_checks_the_shared_key_the_runtime_uses_and_names_where_it_came_from(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    dashboard: dict[str, str],
    env_file: dict[str, str],
    used_key: str,
    origin: str,
) -> None:
    """Doctor checks the key the runtime reads, from the environment or the dashboard, and never prints it."""
    runtime_paths = _runtime_with_env(tmp_path, env_file, dashboard=dashboard)
    sent = _record_key_checks(monkeypatch)
    config = Config(models={"default": ModelConfig(provider="openai", id="m")}, router=RouterConfig(model="default"))

    assert _check_providers(config, runtime_paths) == (1, 0, 0)
    assert get_api_key_for_provider("openai", runtime_paths) == used_key
    assert sent == [("https://api.openai.com/v1/models", {"Authorization": f"Bearer {used_key}"})]
    output = " ".join(capsys.readouterr().out.split())
    assert f"openai: {origin} valid" in output
    assert "sk-" not in output


def _seeds_file(tmp_path: Path, service: str, api_key: str) -> dict[str, str]:
    """Write a credential seed file declaring ``service``'s key and return the ``.env`` entry that names it."""
    seed = {"service": service, "credentials": {"api_key": {"value": api_key}}}
    (tmp_path / "seeds.json").write_text(json.dumps(seed), encoding="utf-8")
    return {"MINDROOM_CREDENTIAL_SEEDS_FILE": "seeds.json"}


@pytest.mark.parametrize(
    ("seeded", "env_file", "used_key", "origin"),
    [
        pytest.param("sk-seed", {}, "sk-seed", "MINDROOM_CREDENTIAL_SEEDS_FILE", id="seed"),
        # A seed is read after the provider's variable, so its key replaces the variable's.
        pytest.param(
            "sk-seed",
            {"OPENAI_API_KEY": "sk-env"},
            "sk-seed",
            "MINDROOM_CREDENTIAL_SEEDS_FILE",
            id="seed-over-variable",
        ),
        pytest.param(None, {"OPENAI_API_KEY_FILE": "openai.key"}, "sk-file", "OPENAI_API_KEY_FILE", id="file-variable"),
    ],
)
def test_doctor_names_an_environment_key_by_the_variable_that_supplies_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    seeded: str | None,
    env_file: dict[str, str],
    used_key: str,
    origin: str,
) -> None:
    """A seeded key is named by its seed declaration's variable, not by the provider's variable it never came from."""
    (tmp_path / "openai.key").write_text("sk-file\n", encoding="utf-8")
    seeds = _seeds_file(tmp_path, "openai", seeded) if seeded else {}
    runtime_paths = _runtime_with_env(tmp_path, {**env_file, **seeds})
    sent = _record_key_checks(monkeypatch)
    config = Config(models={"default": ModelConfig(provider="openai", id="m")}, router=RouterConfig(model="default"))

    assert _check_providers(config, runtime_paths) == (1, 0, 0)
    assert get_api_key_for_provider("openai", runtime_paths) == used_key
    assert sent == [("https://api.openai.com/v1/models", {"Authorization": f"Bearer {used_key}"})]
    assert f"openai: {origin} valid" in " ".join(capsys.readouterr().out.split())


def test_doctor_names_the_seed_declaration_that_supplies_the_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The inline declaration is read after the file, so its key wins and doctor names it."""
    file_seeds = [
        {"service": "anthropic", "credentials": {"api_key": "sk-json-seed"}},
        {"service": "openai", "credentials": {"api_key": "sk-file-seed"}},
    ]
    (tmp_path / "seeds.json").write_text(json.dumps(file_seeds), encoding="utf-8")
    json_seed = {"service": "openai", "credentials": {"api_key": "sk-json-seed"}}
    runtime_paths = _runtime_with_env(
        tmp_path,
        {"MINDROOM_CREDENTIAL_SEEDS_FILE": "seeds.json"},
        {"MINDROOM_CREDENTIAL_SEEDS_JSON": json.dumps(json_seed)},
    )
    sent = _record_key_checks(monkeypatch)
    config = Config(models={"default": ModelConfig(provider="openai", id="m")}, router=RouterConfig(model="default"))

    assert _check_providers(config, runtime_paths) == (1, 0, 0)
    assert sent == [("https://api.openai.com/v1/models", {"Authorization": "Bearer sk-json-seed"})]
    assert "openai: MINDROOM_CREDENTIAL_SEEDS_JSON valid" in " ".join(capsys.readouterr().out.split())


def test_doctor_does_not_check_a_key_an_earlier_release_copied_from_a_variable_since_removed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The next start no longer uses such a copy, so doctor reports the key as not set instead of checking it."""
    (tmp_path / ".env").write_text("", encoding="utf-8")
    runtime_paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})
    CredentialsManager(runtime_paths.storage_root / "credentials").save_credentials(
        "openai",
        {"api_key": "sk-old", "_source": "env"},
    )
    sent = _record_key_checks(monkeypatch)
    config = Config(models={"default": ModelConfig(provider="openai", id="m")}, router=RouterConfig(model="default"))

    assert _check_providers(config, runtime_paths) == (0, 0, 1)
    assert sent == []
    assert "openai: Set OPENAI_API_KEY (models: default)" in " ".join(capsys.readouterr().out.split())


@pytest.mark.parametrize(
    ("model_settings", "env_file", "reason"),
    [
        ({"extra_kwargs": {"base_url": _GATEWAY}}, {}, "models.default.extra_kwargs.base_url"),
        ({}, {"OPENAI_BASE_URL": _GATEWAY}, "OPENAI_BASE_URL"),
    ],
)
def test_doctor_does_not_check_a_dashboard_key_that_an_endpoint_setting_or_variable_may_send_elsewhere(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    model_settings: dict[str, object],
    env_file: dict[str, str],
    reason: str,
) -> None:
    """A key saved in the dashboard follows the same not-checked rule as one from the environment."""
    runtime_paths = _runtime_with_env(tmp_path, env_file, dashboard={"openai": "sk-dashboard"})
    sent = _record_key_checks(monkeypatch)
    config = Config(
        models={"default": ModelConfig(provider="openai", id="m", **model_settings)},
        router=RouterConfig(model="default"),
    )

    assert _check_providers(config, runtime_paths) == (0, 0, 1)
    assert sent == []
    output = " ".join(capsys.readouterr().out.split())
    assert f"openai: {_DASHBOARD} not checked: {reason} may send it elsewhere" in output


def test_doctor_checks_the_environment_variable_when_the_credential_store_is_unreadable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Without the store, doctor still checks the key the environment supplies."""
    runtime_paths = _runtime_with_env(tmp_path, {"OPENAI_API_KEY": "sk-env"})
    sent = _record_key_checks(monkeypatch)

    def unreadable(*_args: object) -> None:
        msg = "invalid encryption key"
        raise ValueError(msg)

    monkeypatch.setattr("mindroom.cli.doctor.provider_key_with_source", unreadable)
    config = Config(models={"default": ModelConfig(provider="openai", id="m")}, router=RouterConfig(model="default"))

    assert _check_providers(config, runtime_paths) == (1, 0, 0)
    assert sent == [("https://api.openai.com/v1/models", {"Authorization": "Bearer sk-env"})]
    assert "openai: OPENAI_API_KEY valid" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("provider", "dashboard", "exported", "expected", "sent_request", "line"),
    [
        (
            "openai",
            {"openai": "sk-dashboard"},
            {},
            (1, 0, 0),
            [("https://api.openai.com/v1/models", {"Authorization": "Bearer sk-dashboard"})],
            f"Memory LLM (openai/m): {_DASHBOARD} valid",
        ),
        (
            "openrouter",
            {"openrouter": "sk-dashboard"},
            {"OPENROUTER_API_KEY": "or-key"},
            (1, 0, 0),
            [("https://openrouter.ai/api/v1/key", {"Authorization": "Bearer or-key"})],
            "Memory LLM (openrouter/m): OPENROUTER_API_KEY valid",
        ),
    ],
)
def test_memory_llm_shared_key_saved_in_the_dashboard_is_checked_like_one_from_the_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    provider: str,
    dashboard: dict[str, str],
    exported: dict[str, str],
    expected: tuple[int, int, int],
    sent_request: list[tuple[str, dict[str, str]]],
    line: str,
) -> None:
    """Doctor checks the credential that extraction actually sends."""
    runtime_paths = _runtime_with_env(tmp_path, {}, exported, dashboard=dashboard)
    sent = _record_key_checks(monkeypatch)
    config = Config(
        memory={"backend": "mem0", "llm": {"provider": provider, "config": {"model": "m"}}},
        router=RouterConfig(model="default"),
    )

    assert _check_memory_llm(config, runtime_paths) == expected
    assert sent == sent_request
    assert line in " ".join(capsys.readouterr().out.split())


_OPENROUTER_KEY_CHECK = "https://openrouter.ai/api/v1/key"


@pytest.mark.parametrize(
    ("seeded", "env_file", "exported", "dashboard", "expected", "sent_request", "line"),
    [
        pytest.param(
            "sk-seed",
            {},
            {},
            {},
            (1, 0, 0),
            [(_OPENROUTER_KEY_CHECK, {"Authorization": "Bearer sk-seed"})],
            "Memory LLM (openrouter/m): MINDROOM_CREDENTIAL_SEEDS_FILE valid",
            id="seed-without-exported-variable",
        ),
        pytest.param(
            None,
            {},
            {"OPENROUTER_API_KEY": "or-key"},
            {},
            (1, 0, 0),
            [(_OPENROUTER_KEY_CHECK, {"Authorization": "Bearer or-key"})],
            "Memory LLM (openrouter/m): OPENROUTER_API_KEY valid",
            id="exported-variable",
        ),
        pytest.param(
            None,
            {"OPENROUTER_API_KEY": "or-key"},
            {},
            {"openrouter": "sk-dashboard"},
            (1, 0, 0),
            [(_OPENROUTER_KEY_CHECK, {"Authorization": "Bearer sk-dashboard"})],
            f"Memory LLM (openrouter/m): {_DASHBOARD} valid",
            id="env-file-variable",
        ),
    ],
)
def test_memory_llm_openrouter_checks_key_from_the_shared_resolver(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    seeded: str | None,
    env_file: dict[str, str],
    exported: dict[str, str],
    dashboard: dict[str, str],
    expected: tuple[int, int, int],
    sent_request: list[tuple[str, dict[str, str]]],
    line: str,
) -> None:
    """The credential source and value match the OpenRouter adapter's shared resolver."""
    seeds = _seeds_file(tmp_path, "openrouter", seeded) if seeded else {}
    runtime_paths = _runtime_with_env(tmp_path, {**env_file, **seeds}, exported, dashboard=dashboard)
    sent = _record_key_checks(monkeypatch)
    config = Config(
        memory={"backend": "mem0", "llm": {"provider": "openrouter", "config": {"model": "m"}}},
        router=RouterConfig(model="default"),
    )

    assert _check_memory_llm(config, runtime_paths) == expected
    assert sent == sent_request
    assert line in " ".join(capsys.readouterr().out.split())


@pytest.mark.parametrize(
    ("llm", "guidance"),
    [
        ({"provider": "openai"}, "memory.llm.provider: openrouter"),
        (
            {"provider": "openrouter", "config": {"models": ["example/model-a", "example/model-b"]}},
            "Replace memory.llm.config.models with a single memory.llm.config.model",
        ),
    ],
)
def test_doctor_reports_legacy_openrouter_binding_without_probing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    llm: dict[str, object],
    guidance: str,
) -> None:
    """Doctor refuses implicit legacy redirects and ambiguous fallback model lists before probing."""
    openai_key, openrouter_key = env_key_for_provider("openai"), env_key_for_provider("openrouter")
    assert openai_key is not None
    assert openrouter_key is not None
    paths = _runtime_with_env(tmp_path, {}, {openai_key: "test-openai", openrouter_key: "test-openrouter"})
    sent = _record_key_checks(monkeypatch)
    config = Config(memory={"backend": "mem0", "llm": llm})

    assert _check_memory_llm(config, paths) == (0, 1, 0)
    assert guidance in " ".join(capsys.readouterr().out.split())
    assert not sent


def test_doctor_names_a_rejected_key_by_where_it_came_from(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A rejected key saved in the dashboard is reported as that key, not as the variable the user may also set."""
    runtime_paths = _runtime_with_env(tmp_path, {"OPENAI_API_KEY": "sk-env"}, dashboard={"openai": "sk-dashboard"})
    monkeypatch.setattr(
        "mindroom.cli.doctor.httpx.get",
        lambda url, **_kwargs: httpx.Response(401, request=httpx.Request("GET", url)),
    )
    config = Config(
        models={"default": ModelConfig(provider="openai", id="m")},
        memory={"backend": "mem0", "llm": {"provider": "openai", "config": {"model": "m"}}},
        router=RouterConfig(model="default"),
    )

    assert _check_providers(config, runtime_paths) == (0, 1, 0)
    assert _check_memory_llm(config, runtime_paths) == (0, 1, 0)
    output = " ".join(capsys.readouterr().out.split())
    assert f"openai: {_DASHBOARD} invalid (HTTP 401)" in output
    assert f"Memory LLM (openai/m): {_DASHBOARD} invalid (HTTP 401)" in output
    assert "sk-" not in output


def test_memory_embedder_check_passes_on_healthy_probe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A healthy embedding round-trip counts as a pass."""
    monkeypatch.setattr("mindroom.cli.doctor.probe_embedder", lambda *_args: None)

    assert _check_memory_embedder(_openai_embedder_config(), _doctor_runtime_paths(tmp_path)) == (1, 0, 0)


def test_vertex_ai_memory_embedder_check_runs_an_embedding_round_trip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Vertex AI authenticates with Google Cloud credentials, so the check is one real embedding, not a key lookup."""
    monkeypatch.setattr("mindroom.cli.doctor.probe_embedder", lambda *_args: "embedder permission denied (HTTP 403)")
    config = Config(
        memory={"backend": "file", "embedder": {"provider": "vertex_ai", "config": {"model": "gemini-embedding-2"}}},
    )

    assert _check_memory_embedder(config, _doctor_runtime_paths(tmp_path)) == (0, 1, 0)
    output = " ".join(capsys.readouterr().out.split())
    assert "Memory embedder: vertex_ai/gemini-embedding-2 embedding request failed" in output
    assert "embedder permission denied (HTTP 403)" in output


def test_memory_embedder_check_fails_on_auth_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A credential rejection from the shared probe is a hard failure."""
    monkeypatch.setattr(
        "mindroom.cli.doctor.probe_embedder",
        lambda *_args: "embedder authentication failed (HTTP 401)",
    )

    assert _check_memory_embedder(_openai_embedder_config(), _doctor_runtime_paths(tmp_path)) == (0, 1, 0)


def test_memory_embedder_check_warns_when_endpoint_unreachable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unreachable endpoint stays an inconclusive warning, not a hard failure."""
    monkeypatch.setattr(
        "mindroom.cli.doctor.probe_embedder",
        lambda *_args: "embedder endpoint unreachable",
    )
    config = _openai_embedder_config(host="http://embeddings.local:9292/v1")

    assert _check_memory_embedder(config, _doctor_runtime_paths(tmp_path)) == (0, 0, 1)


@pytest.mark.parametrize(
    ("provider", "llm_config", "exported", "key_name", "reason"),
    [
        # The memory LLM sends the shared key to its configured endpoint.
        (
            "openai",
            {"model": "m", "openai_base_url": "https://mem-gateway.example/v1"},
            {},
            "OPENAI_API_KEY",
            "memory.llm.config.openai_base_url",
        ),
        # The memory LLM reaches OPENAI_BASE_URL, for the shared key and a configured one alike.
        (
            "openai",
            {"model": "m"},
            {"OPENAI_BASE_URL": "https://mem-gateway.example/v1"},
            "OPENAI_API_KEY",
            "OPENAI_BASE_URL",
        ),
        (
            "openai",
            {"model": "m", "api_key": "sk-litellm"},
            {"OPENAI_BASE_URL": "https://litellm.internal/v1"},
            "memory.llm.config.api_key",
            "OPENAI_BASE_URL",
        ),
        # The Anthropic memory LLM reaches ANTHROPIC_BASE_URL.
        (
            "anthropic",
            {"model": "m", "api_key": "sk-litellm"},
            {"ANTHROPIC_BASE_URL": "https://litellm.internal"},
            "memory.llm.config.api_key",
            "ANTHROPIC_BASE_URL",
        ),
        # A configured key is skipped too: doctor avoids probing when the route has endpoint overrides.
        (
            "openai",
            {"model": "m", "api_key": "sk-mem", "openai_base_url": "https://mem.example/v1"},
            {},
            "memory.llm.config.api_key",
            "memory.llm.config.openai_base_url",
        ),
        # The explicitly configured OpenRouter endpoint is not the provider's default API.
        (
            "openrouter",
            {"model": "m", "api_key": "gateway-key", "openrouter_base_url": "https://gateway.example/v1"},
            {"OPENROUTER_API_KEY": "exported-key"},
            "OPENROUTER_API_KEY",
            "memory.llm.config.openrouter_base_url",
        ),
        (
            "openrouter",
            {"model": "m", "api_key": "gateway-key", "openai_base_url": "https://gateway.example/v1"},
            {},
            "memory.llm.config.api_key",
            "memory.llm.config.openai_base_url",
        ),
    ],
)
def test_memory_llm_key_is_not_checked_wherever_an_endpoint_setting_or_variable_may_send_it_elsewhere(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    provider: str,
    llm_config: dict[str, str],
    exported: dict[str, str],
    key_name: str,
    reason: str,
) -> None:
    """A memory LLM key that may go to another server is sent nowhere, neither there nor to the provider."""
    env_key = env_key_for_provider(provider)
    assert env_key is not None
    runtime_paths = _runtime_with_env(tmp_path, {env_key: "shared"}, exported)
    sent = _record_key_checks(monkeypatch)
    config = Config(
        memory={"backend": "mem0", "llm": {"provider": provider, "config": llm_config}},
        router=RouterConfig(model="default"),
    )

    assert _check_memory_llm(config, runtime_paths) == (0, 0, 1)
    assert sent == []
    output = " ".join(capsys.readouterr().out.split())
    subject = f"Memory LLM ({provider}/m)"
    assert (
        f"{subject}: {key_name} not checked: {reason} may send it elsewhere or send another key in its place" in output
    )


@pytest.mark.parametrize(
    ("provider", "llm_config", "exported", "sent_request"),
    [
        (
            "openai",
            {"model": "m", "api_key": "sk-mem"},
            {},
            ("https://api.openai.com/v1/models", {"Authorization": "Bearer sk-mem"}),
        ),
        (
            "openrouter",
            {"model": "m", "api_key": "ignored-key", "openai_base_url": "https://unused.example/v1"},
            {"OPENROUTER_API_KEY": "or-key"},
            ("https://openrouter.ai/api/v1/key", {"Authorization": "Bearer or-key"}),
        ),
    ],
)
def test_memory_llm_key_is_checked_at_the_provider_s_own_api_without_endpoint_settings_or_variables(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    llm_config: dict[str, str],
    exported: dict[str, str],
    sent_request: tuple[str, dict[str, str]],
) -> None:
    """A memory LLM key with nothing that could redirect it is checked at its provider's own API."""
    runtime_paths = _runtime_with_env(tmp_path, {}, exported)
    sent = _record_key_checks(monkeypatch)
    config = Config(
        memory={"backend": "mem0", "llm": {"provider": provider, "config": llm_config}},
        router=RouterConfig(model="default"),
    )

    assert _check_memory_llm(config, runtime_paths) == (1, 0, 0)
    assert sent == [sent_request]


@pytest.mark.parametrize(
    ("headers", "overrides_key"),
    [("X-Api-Key: replacement", True), ("anthropic-beta: test\nAuthorization: Bearer replacement", False)],
)
@pytest.mark.parametrize("inline", [False, True], ids=["shared-key", "inline-key"])
def test_memory_llm_anthropic_only_key_header_replaces_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    headers: str,
    inline: bool,
    overrides_key: bool,
) -> None:
    """An explicit X-Api-Key replaces the configured key, but a bearer token coexists with it."""
    paths = _runtime_with_env(tmp_path, {"ANTHROPIC_API_KEY": "sk-shared"}, {"ANTHROPIC_CUSTOM_HEADERS": headers})
    sent = _record_key_checks(monkeypatch)
    llm_config = {"model": "m", **({"api_key": "sk-inline"} if inline else {})}
    config = Config(memory={"backend": "mem0", "llm": {"provider": "anthropic", "config": llm_config}})

    assert _check_memory_llm(config, paths) == ((0, 0, 1) if overrides_key else (1, 0, 0))
    if overrides_key:
        assert sent == []
        output = " ".join(capsys.readouterr().out.split())
        assert "API key not checked" in output
        assert "ANTHROPIC_CUSTOM_HEADERS" in output
    else:
        [(url, request_headers)] = sent
        assert url == "https://api.anthropic.com/v1/models"
        assert request_headers["x-api-key"] == ("sk-inline" if inline else "sk-shared")


def test_memory_llm_lines_name_a_model_that_looks_like_markup_as_written(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Every memory LLM key line names the provider and model, and a bracketed model reaches the output verbatim."""
    config = Config(
        memory={"backend": "mem0", "llm": {"provider": "openai", "config": {"model": "[/m]"}}},
        router=RouterConfig(model="default"),
    )

    assert _check_memory_llm(config, _runtime_with_env(tmp_path, {})) == (0, 0, 1)
    assert "Memory LLM (openai/[/m]): OPENAI_API_KEY not set" in capsys.readouterr().out


def test_memory_llm_of_a_provider_without_a_shared_key_is_not_probed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A provider MindRoom keeps no shared key for has no key check, so doctor warns that it could not validate one."""
    runtime_paths = _runtime_with_env(tmp_path, {})
    sent = _record_key_checks(monkeypatch)
    config = Config(
        memory={"backend": "mem0", "llm": {"provider": "litellm", "config": {"model": "m"}}},
        router=RouterConfig(model="default"),
    )

    assert _check_memory_llm(config, runtime_paths) == (0, 0, 1)
    assert sent == []
    output = " ".join(capsys.readouterr().out.split())
    assert "Memory LLM (litellm/m): could not validate API key (no key check for this provider)" in output


@pytest.mark.parametrize(
    ("env_file", "expected", "urls"),
    [
        ({}, (1, 0, 0), ["https://generativelanguage.googleapis.com/v1beta/models"]),
        ({"GOOGLE_GEMINI_BASE_URL": "https://embed-gateway.example"}, (0, 0, 1), []),
    ],
)
def test_memory_embedder_shared_key_is_checked_only_without_an_endpoint_variable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    env_file: dict[str, str],
    expected: tuple[int, int, int],
    urls: list[str],
) -> None:
    """A Mem0 gemini embedder reads GOOGLE_GEMINI_BASE_URL through google-genai, so doctor skips its key then."""
    runtime_paths = _runtime_with_env(tmp_path, {"GOOGLE_API_KEY": "shared", **env_file})
    sent = _record_key_checks(monkeypatch)
    embedder = {"provider": "gemini", "config": {"model": "gemini-embedding-2"}}
    config = Config(memory={"backend": "mem0", "embedder": embedder}, router=RouterConfig(model="default"))

    assert _check_memory_embedder(config, runtime_paths) == expected
    assert [url for url, _headers in sent] == urls


def test_memory_config_probes_embedder_for_knowledge_only_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Semantic knowledge bases without mem0 still get the embedder preflight."""
    embedder_checks: list[Config] = []

    def fake_embedder_check(
        config: Config,
        runtime_paths: RuntimePaths,
        *,
        vector_memory: bool,
    ) -> tuple[int, int, int]:
        del runtime_paths
        assert not vector_memory
        embedder_checks.append(config)
        return 1, 0, 0

    monkeypatch.setattr("mindroom.cli.doctor._check_memory_embedder", fake_embedder_check)
    docs_path = tmp_path / "docs"
    docs_path.mkdir()
    config = Config(
        memory={"backend": "none", "embedder": {"provider": "openai"}},
        knowledge_bases={"docs": {"mode": "semantic", "path": str(docs_path)}},
        router=RouterConfig(model="default"),
    )

    assert _check_memory_config(config, _doctor_runtime_paths(tmp_path)) == (2, 0, 0)
    assert embedder_checks


def test_doctor_shows_plugin_memory_without_builtin_probes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A sole plugin selector is visible and requires no built-in probe."""
    config = Config(memory={"backend": "plugin:notes"})
    assert _check_memory_config(config, _doctor_runtime_paths(tmp_path)) == (1, 0, 0)
    assert "Memory backend: plugin:notes" in capsys.readouterr().out


def test_memory_config_skips_embedder_without_semantic_consumers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A config with no semantic consumers keeps the old single pass line."""

    def fail_embedder_check(config: Config, runtime_paths: RuntimePaths) -> tuple[int, int, int]:
        del config, runtime_paths
        msg = "embedder check must not run"
        raise AssertionError(msg)

    monkeypatch.setattr("mindroom.cli.doctor._check_memory_embedder", fail_embedder_check)
    config = Config(memory={"backend": "none"}, router=RouterConfig(model="default"))

    assert _check_memory_config(config, _doctor_runtime_paths(tmp_path)) == (1, 0, 0)


def test_doctor_opens_the_credential_store_like_the_runtime_without_storing_env_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Doctor removes copies an earlier release imported, as `mindroom run` will, and stores no environment key."""
    monkeypatch.delenv("EMBEDDER_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    config_dir = tmp_path / "conf"
    config_dir.mkdir()
    (config_dir / ".env").write_text("EMBEDDER_API_KEY=sk-doctor-embedder\n", encoding="utf-8")
    store = CredentialsManager(tmp_path / "storage" / "credentials")
    store.save_credentials("openai", {"api_key": "sk-old", "_source": "env"})
    monkeypatch.setattr("mindroom.cli.doctor._check_matrix_homeserver", lambda **_kwargs: (1, 0, 0))

    # The config file is intentionally missing: the run still fails loudly on
    # that check, but the credential store must already have been opened.
    with pytest.raises(typer.Exit):
        doctor(config_path=config_dir / "config.yaml", storage_path=tmp_path / "storage")

    assert not store.get_credentials_path("openai").exists()
    assert not store.get_credentials_path("embedder").exists()
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_dir / "config.yaml",
        storage_path=tmp_path / "storage",
    )
    assert get_embedder_api_key(runtime_paths) == "sk-doctor-embedder"


def test_doctor_counts_an_unopenable_credential_store_as_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Malformed credential encryption config is reported without aborting checks."""
    config_path = tmp_path / "missing" / "config.yaml"

    def fail_credential_store(*_args: object) -> None:
        msg = "invalid encryption key"
        raise ValueError(msg)

    monkeypatch.setattr("mindroom.cli.doctor.get_runtime_credentials_manager", fail_credential_store)
    monkeypatch.setattr("mindroom.cli.doctor._check_matrix_homeserver", lambda **_kwargs: (1, 0, 0))

    with pytest.raises(typer.Exit):
        doctor(config_path=config_path, storage_path=tmp_path / "storage")

    output = capsys.readouterr().out
    assert "Could not open the credential store (invalid encryption key)" in output
    assert "1 warning" in output


_NOT_PAIRED_LINE = "Not paired yet: `mindroom run` will print a link to approve with your MindRoom Chat account"


@pytest.mark.parametrize(
    ("env_file", "expected", "line"),
    [
        ("", (1, 0, 0), _NOT_PAIRED_LINE),
        ("MATRIX_HOMESERVER=http://localhost:8008\n", (0, 0, 0), None),
        ("MINDROOM_PROVISIONING_URL=https://mindroom.chat\n", (1, 0, 0), _NOT_PAIRED_LINE),
        (
            "MINDROOM_PROVISIONING_URL=https://mindroom.chat\n"
            "MINDROOM_LOCAL_CLIENT_ID=id\nMINDROOM_LOCAL_CLIENT_SECRET=secret\n",
            (1, 0, 0),
            "Paired with MindRoom Chat",
        ),
        (
            "MINDROOM_PROVISIONING_URL=https://mindroom.chat\nMINDROOM_LOCAL_CLIENT_ID=id\n",
            (0, 1, 0),
            "Provisioning credentials are incomplete",
        ),
        ("MINDROOM_PROVISIONING_URL=https://mindroom.chat\nMATRIX_REGISTRATION_TOKEN=t\n", (0, 0, 0), None),
    ],
)
def test_pairing_check_reports_hosted_pairing_state(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    env_file: str,
    expected: tuple[int, int, int],
    line: str | None,
) -> None:
    """An unpaired hosted install before its first run is informational, so the macOS Check step can pass."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("agents: {}\n", encoding="utf-8")
    (tmp_path / ".env").write_text(env_file, encoding="utf-8")
    runtime_paths = resolve_primary_runtime_paths(config_path=config_path, process_env={})

    assert _check_pairing(runtime_paths) == expected

    output = " ".join(capsys.readouterr().out.split())
    if line is None:
        assert output == ""
    else:
        assert line in output


def test_doctor_summary_keeps_an_unpaired_first_run_free_of_warnings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Doctor includes the pairing line without adding a warning to the summary the macOS app parses."""
    for name in ("MINDROOM_PROVISIONING_URL", "MINDROOM_LOCAL_CLIENT_ID", "MINDROOM_LOCAL_CLIENT_SECRET"):
        monkeypatch.delenv(name, raising=False)
    config_dir = tmp_path / "conf"
    config_dir.mkdir()
    (config_dir / ".env").write_text("MINDROOM_PROVISIONING_URL=https://mindroom.chat\n", encoding="utf-8")
    monkeypatch.setattr("mindroom.cli.doctor._check_matrix_homeserver", lambda **_kwargs: (1, 0, 0))

    with pytest.raises(typer.Exit):
        doctor(config_path=config_dir / "config.yaml", storage_path=tmp_path / "storage")

    output = " ".join(capsys.readouterr().out.split())
    assert _NOT_PAIRED_LINE in output
    assert output.endswith("5 passed, 1 failed, 0 warnings")


def _versions_response(payload: dict[str, object]) -> httpx.Response:
    request = httpx.Request("GET", "https://matrix.test/_matrix/client/versions")
    return httpx.Response(200, request=request, json=payload)


def test_homeserver_check_ignores_msc4186_for_classic_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The default classic mode does not require MSC4186 support."""
    monkeypatch.setattr(
        "mindroom.cli.doctor.httpx.get",
        lambda *_args, **_kwargs: _versions_response({"versions": ["v1.11"], "unstable_features": {}}),
    )

    assert _check_matrix_homeserver(_doctor_runtime_paths(tmp_path), config=Config()) == (1, 0, 0)


@pytest.mark.parametrize("advertised", [True, False, "true", None])
def test_homeserver_check_requires_advertised_sliding_support(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    advertised: object,
) -> None:
    """Sliding configuration reports incompatible servers before bot startup."""
    config = Config()
    config.matrix_sync = MatrixSyncConfig.model_construct(mode="sliding")
    monkeypatch.setattr(
        "mindroom.cli.doctor.httpx.get",
        lambda *_args, **_kwargs: _versions_response(
            {"versions": ["v1.11"], "unstable_features": {"org.matrix.simplified_msc3575": advertised}},
        ),
    )
    expected = (1, 0, 0) if advertised is True else (0, 1, 0)
    assert _check_matrix_homeserver(_doctor_runtime_paths(tmp_path), config=config) == expected


def test_doctor_reports_invalid_memory_factory_and_keeps_loaded_config(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An invalid selected plugin fails validation without preventing other diagnostics."""
    write_memory_plugin(tmp_path / "notes", "async def create_memory_backend(settings): pass\n")
    paths = _doctor_runtime_paths(tmp_path)
    paths.config_path.write_text("plugins: [./notes]\nmemory: {backend: 'plugin:notes'}\n")
    config, passed, failed, warnings = _check_config_valid(paths)
    assert config is not None
    assert config.memory.backend == "plugin:notes"
    assert (passed, failed, warnings) == (0, 1, 0)
    output = capsys.readouterr().out
    assert "Config invalid:" in output
    assert "plugin:notes" in output


def test_doctor_reports_unreadable_memory_credentials_without_probing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Do not probe a fallback key the extraction runtime cannot resolve."""
    paths = _runtime_with_env(tmp_path, {"OPENAI_API_KEY": "fake-key"})
    sent = _record_key_checks(monkeypatch)

    def unreadable(*_args: object) -> None:
        msg = "synthetic credentials read failure"
        raise OSError(msg)

    monkeypatch.setattr("mindroom.memory.config.provider_key_with_source", unreadable)
    config = Config(memory={"backend": "vector", "llm": {"provider": "openai"}})
    assert _check_memory_llm(config, paths) == (0, 0, 1)
    assert "could not resolve" in capsys.readouterr().out
    assert not sent


@pytest.mark.parametrize(
    ("provider", "vector", "knowledge", "expected"),
    [
        ("huggingface", False, True, []),
        ("huggingface", True, True, []),
        ("huggingface", True, False, [True]),
        ("sentence_transformers", True, False, [True]),
        ("sentence_transformers", False, True, [False]),
    ],
)
def test_doctor_probes_only_supported_local_embedder_routes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    vector: bool,
    knowledge: bool,
    expected: list[bool],
) -> None:
    """Match the backend's local embedder support and prompted versus unprompted mode."""
    calls = []

    def probe(_paths: RuntimePaths, _model: str, *, unprompted: bool) -> tuple[bool, str]:
        calls.append(unprompted)
        return True, ""

    monkeypatch.setattr("mindroom.cli.doctor._validate_sentence_transformers_embedder", probe)
    config = Config(
        memory={"backend": "vector" if vector else "none", "embedder": {"provider": provider}},
        knowledge_bases={"docs": {"mode": "semantic", "path": str(tmp_path)}} if knowledge else {},
    )
    assert _check_memory_embedder(config, _doctor_runtime_paths(tmp_path), vector_memory=vector) == (
        (1, 0, 0) if expected else (0, 1, 0)
    )
    assert calls == expected
