"""Resolve model endpoints and match them against provider API key probes.

Each is one cheap, non-billable authenticated read the provider rejects for a key that is not valid.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from mindroom.model_defaults import (
    ANTHROPIC_BASE_URL_DEFAULT,
    CEREBRAS_HOST_DEFAULT,
    DEEPSEEK_BASE_URL_DEFAULT,
    GROQ_HOST_DEFAULT,
    OPENAI_BASE_URL_DEFAULT,
    OPENROUTER_BASE_URL_DEFAULT,
)
from mindroom.origins import normalized_origin
from mindroom.providers.names import provider_route

if TYPE_CHECKING:
    from mindroom.config.models import ModelConfig
    from mindroom.constants import RuntimePaths

__all__ = [
    "PROVIDER_KEY_CHECKS",
    "ProviderKeyCheck",
    "authored_model_endpoint",
    "effective_model_endpoint",
    "model_uses_probe_endpoint",
    "model_uses_probe_origin",
    "provider_endpoint_variables",
]

_DEFAULT_PROBE_BASE_URLS: dict[str, str] = {
    "anthropic": ANTHROPIC_BASE_URL_DEFAULT,
    "openai": OPENAI_BASE_URL_DEFAULT,
    "google": "https://generativelanguage.googleapis.com",
    "openrouter": OPENROUTER_BASE_URL_DEFAULT,
    "deepseek": DEEPSEEK_BASE_URL_DEFAULT,
    "cerebras": CEREBRAS_HOST_DEFAULT,
    "groq": GROQ_HOST_DEFAULT,
}
_RUNTIME_ENDPOINT_VARIABLES: dict[str, str] = {
    "anthropic": "ANTHROPIC_BASE_URL",
    "openai": "OPENAI_BASE_URL",
    "google": "GOOGLE_GEMINI_BASE_URL",
    "groq": "GROQ_BASE_URL",
    "cerebras": "CEREBRAS_BASE_URL",
}


@dataclass(frozen=True, slots=True, kw_only=True)
class ProviderKeyCheck:
    """One provider's key check: where it is sent and the header that carries the key after ``header_prefix``."""

    url: str
    header_name: str
    header_prefix: str = ""
    extra_headers: tuple[tuple[str, str], ...] = ()

    def request(self, api_key: str) -> tuple[str, dict[str, str]]:
        """Return the URL and headers that send ``api_key`` to the check's URL."""
        return self.url, {self.header_name: f"{self.header_prefix}{api_key}", **dict(self.extra_headers)}


def _bearer(url: str) -> ProviderKeyCheck:
    return ProviderKeyCheck(url=url, header_name="Authorization", header_prefix="Bearer ")


# By route, as ``provider_route`` names it. No ``zai`` entry: Z.ai's paas/v4 API exposes no read a key check could
# use, so a probe would misreport valid keys as broken.
PROVIDER_KEY_CHECKS: dict[str, ProviderKeyCheck] = {
    "anthropic": ProviderKeyCheck(
        url=f"{_DEFAULT_PROBE_BASE_URLS['anthropic']}/v1/models",
        header_name="x-api-key",
        extra_headers=(("anthropic-version", "2023-06-01"),),
    ),
    "openai": _bearer(f"{_DEFAULT_PROBE_BASE_URLS['openai']}/models"),
    # The key goes in the header the Gemini SDK uses, so proxy and HTTP logs never record it in the URL.
    "google": ProviderKeyCheck(
        url=f"{_DEFAULT_PROBE_BASE_URLS['google']}/v1beta/models",
        header_name="x-goog-api-key",
    ),
    # OpenRouter's key endpoint describes the key it is sent, so only a valid key reads it.
    "openrouter": _bearer(f"{_DEFAULT_PROBE_BASE_URLS['openrouter']}/key"),
    "deepseek": _bearer(f"{_DEFAULT_PROBE_BASE_URLS['deepseek']}/v1/models"),
    "cerebras": _bearer(f"{_DEFAULT_PROBE_BASE_URLS['cerebras']}/v1/models"),
    "groq": _bearer(f"{_DEFAULT_PROBE_BASE_URLS['groq']}/openai/v1/models"),
}


def authored_model_endpoint(model: ModelConfig) -> object:
    """Return the endpoint override read by the model's builder, without env or provider defaults."""
    settings = model.extra_kwargs or {}
    raw_client = settings.get("client_params")
    client = raw_client if isinstance(raw_client, Mapping) else {}
    route = provider_route(model.provider)
    if route == "google":
        options = client.get("http_options")
        return (options.get("base_url") or options.get("baseUrl")) if isinstance(options, Mapping) else None
    if route == "ollama":
        return client.get("host") or model.host
    if route in {"claude_code", "github_copilot", "synthetic"}:
        return None
    if route == "anthropic":
        # The Anthropic SDK receives even a null or empty client base_url instead of the top-level value.
        return client["base_url"] if "base_url" in client else settings.get("base_url")
    if route == "azure":
        endpoint = client.get("azure_endpoint") or settings.get("azure_endpoint")
        return endpoint or client.get("base_url") or settings.get("base_url")
    return client.get("base_url") or settings.get("base_url")


def effective_model_endpoint(
    model: ModelConfig,
    runtime_paths: RuntimePaths | None = None,
    *,
    default_base_url: str | None = None,
) -> object:
    """Resolve the authored endpoint, then its runtime variable, then the probe default."""
    if (authored := authored_model_endpoint(model)) is not None:
        return authored
    route = provider_route(model.provider)
    var = _RUNTIME_ENDPOINT_VARIABLES.get(route)
    if runtime_paths is not None and var and (env_val := runtime_paths.first_env_value((var,))):
        return env_val[0]
    return default_base_url if default_base_url is not None else _DEFAULT_PROBE_BASE_URLS.get(route)


def _probe_client_params(model: ModelConfig) -> Mapping[str, object] | None:
    """Fail closed when client options prevent determining which endpoint the model uses."""
    raw_client = (model.extra_kwargs or {}).get("client_params")
    if raw_client is not None and not isinstance(raw_client, Mapping):
        return None
    client = raw_client if raw_client is not None else {}
    route = provider_route(model.provider)
    if route == "anthropic" and ("profile" in client or "config" in client):
        return None
    if route == "google" and (raw_http := client.get("http_options")) is not None and not isinstance(raw_http, Mapping):
        return None
    return client


def _normalized_probe_endpoint(url: object) -> tuple[str, str] | None:
    if not isinstance(url, str):
        return None
    endpoint = url.strip()
    # Reject query/fragment delimiters and controls the parser could silently discard.
    if "?" in endpoint or "#" in endpoint or not endpoint.isprintable():
        return None
    origin = normalized_origin(endpoint)
    return (origin, urlsplit(endpoint).path.rstrip("/")) if origin is not None else None


def _normalized_probe_origin(url: object) -> str | None:
    return normalized[0] if (normalized := _normalized_probe_endpoint(url)) is not None else None


def model_uses_probe_endpoint(
    model: ModelConfig,
    default_base_url: str | None = None,
    *,
    runtime_paths: RuntimePaths | None = None,
) -> bool:
    """Check that a configured route uses the endpoint the credential probe represents."""
    if (client := _probe_client_params(model)) is None:
        return False
    route = provider_route(model.provider)
    expected_default = default_base_url if default_base_url is not None else _DEFAULT_PROBE_BASE_URLS.get(route)
    expected = _normalized_probe_endpoint(expected_default)
    if expected is None:
        return False
    endpoint = effective_model_endpoint(model, runtime_paths=runtime_paths, default_base_url=expected_default)
    return all(
        _normalized_probe_endpoint(url) == expected
        for url in (
            endpoint,
            model.host or expected_default,
            (model.extra_kwargs or {}).get("host") or expected_default,
            client.get("host") or expected_default,
        )
    )


def model_uses_probe_origin(
    model: ModelConfig,
    target_route: str,
    *,
    runtime_paths: RuntimePaths | None = None,
) -> bool:
    """Match a probe's origin even when a compatible model uses a different base path."""
    if _probe_client_params(model) is None:
        return False
    expected = _normalized_probe_origin(_DEFAULT_PROBE_BASE_URLS.get(target_route))
    endpoint = effective_model_endpoint(model, runtime_paths=runtime_paths)
    return expected is not None and _normalized_probe_origin(endpoint) == expected


def provider_endpoint_variables(env_key: str, runtime_paths: RuntimePaths) -> list[str]:
    """Return the set endpoint variables of ``env_key``'s provider family, such as ``OPENAI_BASE_URL``.

    Each is read as providers read it, so its ``<NAME>_FILE`` variable sets it and a blank export does not hide ``.env``.
    """
    family = env_key.removesuffix("API_KEY")
    names = {name.removesuffix("_FILE") for name in (*runtime_paths.process_env, *runtime_paths.env_file_values)}
    return sorted(
        name
        for name in names
        if name.startswith(family)
        and name.endswith(("_URL", "_HOST", "_ENDPOINT", "_API_BASE"))
        and runtime_paths.first_env_value((name,))
    )
