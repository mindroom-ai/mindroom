"""The request that proves a provider API key valid, which ``mindroom doctor`` and the dashboard's provider setup send.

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

__all__ = ["PROVIDER_KEY_CHECKS", "ProviderKeyCheck", "model_uses_probe_endpoint", "provider_endpoint_variables"]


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
        url=f"{ANTHROPIC_BASE_URL_DEFAULT}/v1/models",
        header_name="x-api-key",
        extra_headers=(("anthropic-version", "2023-06-01"),),
    ),
    "openai": _bearer(f"{OPENAI_BASE_URL_DEFAULT}/models"),
    # The key goes in the header the Gemini SDK uses, so proxy and HTTP logs never record it in the URL.
    "google": ProviderKeyCheck(
        url="https://generativelanguage.googleapis.com/v1beta/models",
        header_name="x-goog-api-key",
    ),
    # OpenRouter's key endpoint describes the key it is sent, so only a valid key reads it.
    "openrouter": _bearer(f"{OPENROUTER_BASE_URL_DEFAULT}/key"),
    "deepseek": _bearer(f"{DEEPSEEK_BASE_URL_DEFAULT}/v1/models"),
    "cerebras": _bearer(f"{CEREBRAS_HOST_DEFAULT}/v1/models"),
    "groq": _bearer(f"{GROQ_HOST_DEFAULT}/openai/v1/models"),
}


def _normalized_probe_endpoint(url: object) -> tuple[str, str] | None:
    if not isinstance(url, str):
        return None
    endpoint = url.strip()
    # Reject query/fragment delimiters and controls the parser could silently discard.
    if "?" in endpoint or "#" in endpoint or not endpoint.isprintable():
        return None
    origin = normalized_origin(endpoint)
    return (origin, urlsplit(endpoint).path.rstrip("/")) if origin is not None else None


def model_uses_probe_endpoint(
    model: ModelConfig,
    default_base_url: str,
    *,
    runtime_base_url: str | None = None,
) -> bool:
    """Check that a configured route uses the endpoint the credential probe represents."""
    settings = model.extra_kwargs or {}
    client = settings.get("client_params")
    if client is None:
        client = {}
    if not isinstance(client, Mapping):
        return False
    authored = client.get("base_url") or settings.get("base_url")
    if provider_route(model.provider) == "anthropic":
        if "profile" in client or "config" in client:
            return False
        # Anthropic passes client_params through to its SDK, including an explicit null base_url.
        authored = client.get("base_url", authored)
    endpoint = (runtime_base_url or default_base_url) if authored is None else authored
    expected = _normalized_probe_endpoint(default_base_url)
    return expected is not None and all(
        _normalized_probe_endpoint(url) == expected
        for url in (
            endpoint,
            model.host or default_base_url,
            settings.get("host") or default_base_url,
            client.get("host") or default_base_url,
        )
    )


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
