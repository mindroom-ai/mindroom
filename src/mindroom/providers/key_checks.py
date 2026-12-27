"""Resolve model endpoints and bind them to provider API key probes.

Each probe is a cheap, non-billable authenticated read that the provider rejects for an invalid key.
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
    "authored_gemini_upload_endpoint",
    "authored_gemini_vertexai",
    "authored_model_endpoint",
    "model_uses_probe_endpoint",
    "model_uses_probe_origin",
    "provider_endpoint_variables",
]

_RUNTIME_ENDPOINT_VARIABLES: dict[str, str] = {
    "anthropic": "ANTHROPIC_BASE_URL",
    "openai": "OPENAI_BASE_URL",
    "google": "GOOGLE_GEMINI_BASE_URL",
    "groq": "GROQ_BASE_URL",
    "cerebras": "CEREBRAS_BASE_URL",
}
_GEMINI_REQUEST_LAYERS = ("generative_model_kwargs", "generation_config")  # Higher precedence first.


@dataclass(frozen=True, slots=True, kw_only=True)
class ProviderKeyCheck:
    """One provider's key check: where it is sent and the header that carries the key after ``header_prefix``."""

    base_url: str
    path: str
    header_name: str
    header_prefix: str = ""
    extra_headers: tuple[tuple[str, str], ...] = ()

    def request(self, api_key: str) -> tuple[str, dict[str, str]]:
        """Return the URL and headers that send ``api_key`` to the check's URL."""
        headers = {self.header_name: f"{self.header_prefix}{api_key}", **dict(self.extra_headers)}
        return f"{self.base_url}{self.path}", headers


def _bearer(base_url: str, path: str) -> ProviderKeyCheck:
    return ProviderKeyCheck(base_url=base_url, path=path, header_name="Authorization", header_prefix="Bearer ")


# By route, as ``provider_route`` names it. No ``zai`` entry: Z.ai's paas/v4 API exposes no read a key check could
# use, so a probe would misreport valid keys as broken.
PROVIDER_KEY_CHECKS: dict[str, ProviderKeyCheck] = {
    "anthropic": ProviderKeyCheck(
        base_url=ANTHROPIC_BASE_URL_DEFAULT,
        path="/v1/models",
        header_name="x-api-key",
        extra_headers=(("anthropic-version", "2023-06-01"),),
    ),
    "openai": _bearer(OPENAI_BASE_URL_DEFAULT, "/models"),
    # The key goes in the header the Gemini SDK uses, so proxy and HTTP logs never record it in the URL.
    "google": ProviderKeyCheck(
        base_url="https://generativelanguage.googleapis.com",
        path="/v1beta/models",
        header_name="x-goog-api-key",
    ),
    # OpenRouter's key endpoint describes the key it is sent, so only a valid key reads it.
    "openrouter": _bearer(OPENROUTER_BASE_URL_DEFAULT, "/key"),
    "deepseek": _bearer(DEEPSEEK_BASE_URL_DEFAULT, "/v1/models"),
    "cerebras": _bearer(CEREBRAS_HOST_DEFAULT, "/v1/models"),
    "groq": _bearer(GROQ_HOST_DEFAULT, "/openai/v1/models"),
}


def _http_base_url(options: object) -> object:
    if isinstance(options, Mapping):
        return base_url if (base_url := options.get("base_url")) is not None else options.get("baseUrl")
    return None


def _gemini_client_url(client: object) -> object:
    return _http_base_url(client.get("http_options")) if isinstance(client, Mapping) else None


def _gemini_request_url(settings: Mapping[str, object]) -> object:
    # The first HTTP options object replaces the lower-precedence one, even when empty or null.
    for name in _GEMINI_REQUEST_LAYERS:
        if isinstance(layer := settings.get(name), Mapping) and ("http_options" in layer or "httpOptions" in layer):
            return _http_base_url(layer.get("http_options", layer.get("httpOptions")))
    return None


def authored_gemini_vertexai(model_config: ModelConfig) -> bool | None:
    """Resolve authored Gemini auth mode in SDK precedence order; unset leaves the environment in charge."""
    settings = model_config.extra_kwargs or {}
    raw_client = settings.get("client_params")
    client = raw_client if isinstance(raw_client, Mapping) else {}
    flags = (client.get("enterprise"), client.get("vertexai"), settings.get("vertexai"))
    return next((bool(flag) for flag in flags if flag is not None), None)


def authored_gemini_upload_endpoint(model: ModelConfig) -> tuple[bool | None, object] | None:
    """Return (authored Vertex mode, client URL) for a separate Gemini Developer API upload destination."""
    if (
        provider_route(model.provider) != "google"
        or model.uses_google_ai_ultra
        or (vertex := authored_gemini_vertexai(model)) is True
    ):
        return None
    settings = model.extra_kwargs or {}
    request, client = _gemini_request_url(settings), _gemini_client_url(settings.get("client_params"))
    origin = _normalized_probe_origin(request)
    if request is None or request == client or (origin is not None and origin == _normalized_probe_origin(client)):
        return None
    return vertex, client


def authored_model_endpoint(model: ModelConfig) -> object:
    """Return the endpoint override read by the model's builder, without env or provider defaults."""
    settings = model.extra_kwargs or {}
    raw_client = settings.get("client_params")
    client = raw_client if isinstance(raw_client, Mapping) else {}
    route = provider_route(model.provider)
    if route == "google":
        return url if (url := _gemini_request_url(settings)) is not None else _gemini_client_url(client)
    if route == "ollama":
        return client.get("host") or model.host
    if route in {"claude_code", "github_copilot", "synthetic"}:
        return None
    if route == "anthropic":
        # The Anthropic SDK receives even a null or empty client base_url instead of the top-level value.
        return client.get("base_url", settings.get("base_url"))
    if route == "azure" and (endpoint := client.get("azure_endpoint") or settings.get("azure_endpoint")):
        return endpoint
    return client.get("base_url") or settings.get("base_url")


def _runtime_endpoint(route: str, paths: RuntimePaths | None) -> str | None:
    var = _RUNTIME_ENDPOINT_VARIABLES.get(route)
    value = paths.first_env_value((var,)) if paths is not None and var else None
    return value[0] if value else None


def _effective_model_endpoint(model: ModelConfig, runtime_paths: RuntimePaths | None, default: str | None) -> object:
    if (authored := authored_model_endpoint(model)) is not None:
        return authored
    return _runtime_endpoint(provider_route(model.provider), runtime_paths) or default


def _probe_client_params(model: ModelConfig) -> Mapping[str, object] | None:
    """Fail closed when client options prevent determining which endpoint the model uses."""
    settings = model.extra_kwargs or {}
    raw_client = settings.get("client_params")
    if raw_client is not None and not isinstance(raw_client, Mapping):
        return None
    client = raw_client if raw_client is not None else {}
    route = provider_route(model.provider)
    if route == "anthropic" and ("profile" in client or "config" in client):
        return None
    if route == "google":
        for layer in (client, *(settings.get(name) for name in _GEMINI_REQUEST_LAYERS)):
            if layer is None:
                continue
            if not isinstance(layer, Mapping) or any(
                (options := layer.get(key)) is not None and not isinstance(options, Mapping)
                for key in ("http_options", "httpOptions")
            ):
                return None
    return client


def _normalized_probe_origin(url: object) -> str | None:
    # Reject controls the parser could silently discard, including inside a port.
    return normalized_origin(endpoint) if isinstance(url, str) and (endpoint := url.strip()).isprintable() else None


def _normalized_probe_endpoint(url: object) -> tuple[str, str] | None:
    if isinstance(url, str) and "?" not in url and "#" not in url and (origin := _normalized_probe_origin(url)):
        return origin, urlsplit(url.strip()).path.rstrip("/")
    return None


def model_uses_probe_endpoint(
    model: ModelConfig,
    default_base_url: str | None = None,
    *,
    runtime_paths: RuntimePaths | None = None,
) -> bool:
    """Check that a configured route uses the endpoint the credential probe represents."""
    if model.uses_google_ai_ultra or (client := _probe_client_params(model)) is None:
        return False
    route = provider_route(model.provider)
    if default_base_url is None and (probe := PROVIDER_KEY_CHECKS.get(route)) is not None:
        default_base_url = probe.base_url
    if (expected := _normalized_probe_endpoint(default_base_url)) is None:
        return False
    client_url = _gemini_client_url(client) if route == "google" else default_base_url
    if route == "google" and client_url is None:
        client_url = _runtime_endpoint(route, runtime_paths) or default_base_url
    return all(
        _normalized_probe_endpoint(url) == expected
        for url in (
            _effective_model_endpoint(model, runtime_paths, default_base_url),
            client_url,
            model.host or default_base_url,
            (model.extra_kwargs or {}).get("host") or default_base_url,
            client.get("host") or default_base_url,
        )
    )


def model_uses_probe_origin(
    model: ModelConfig,
    target_route: str,
    *,
    runtime_paths: RuntimePaths | None = None,
) -> bool:
    """Match a probe's origin even when a compatible model uses a different base path."""
    if (
        model.uses_google_ai_ultra
        or (target := PROVIDER_KEY_CHECKS.get(target_route)) is None
        or _probe_client_params(model) is None
    ):
        return False
    default = target.base_url if provider_route(model.provider) == target_route else None
    endpoint = _effective_model_endpoint(model, runtime_paths, default)
    target_origin = _normalized_probe_origin(target.base_url)
    return target_origin is not None and _normalized_probe_origin(endpoint) == target_origin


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
