"""Which key a configured model authenticates with: the dashboard key and missing-key checks.

The provider registry builds models with these rules; the CLI and the dashboard use them to report a model
that has no key before any request fails.
"""

from __future__ import annotations

from collections.abc import Mapping
from stat import S_ISREG
from typing import TYPE_CHECKING, Any

from mindroom.config.models import split_model_reference
from mindroom.config.schema_hints import ENV_PLACEHOLDER_PATTERN
from mindroom.constants import PROVIDER_ENV_KEYS
from mindroom.credentials.environment import get_secret_from_env
from mindroom.credentials.manager import get_runtime_shared_credentials_manager
from mindroom.credentials.sync import get_api_key_for_provider
from mindroom.providers.key_checks import authored_gemini_vertexai
from mindroom.providers.names import provider_route

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.config.models import ModelConfig
    from mindroom.constants import RuntimePaths
    from mindroom.llm.provider import CacheCredentialVersion

__all__ = [
    "api_key_env_reference",
    "dashboard_api_key",
    "env_auth_header_override",
    "gemini_uses_vertexai",
    "missing_model_api_key_provider",
    "model_api_key",
    "model_uses_own_credential",
    "model_uses_shared_provider_key",
    "model_with_dashboard_key",
    "own_api_key",
    "process_env_custom_headers",
    "prompt_cache_credential_version",
    "resolve_api_key_reference",
    "unset_api_key_variable",
    "uses_alternative_auth",
]

# Settings the provider adapters accept in place of ``api_key``.
_ALTERNATIVE_AUTH_KWARGS: dict[str, tuple[str, ...]] = {
    "anthropic": ("auth_token",),
    "azure": ("azure_ad_token", "azure_ad_token_provider"),
}

# Routes that authenticate without an API key and ignore a configured one.
_KEYLESS_ROUTES = frozenset({"bedrock_claude", "claude_code", "codex", "kimi", "synthetic", "vertexai_claude"})


# Native SDK fallbacks read these from the process, not from MindRoom's shared credential store.
_SDK_NATIVE_CREDENTIAL_ENV = {"anthropic": ("ANTHROPIC_AUTH_TOKEN",), "google": ("GEMINI_API_KEY",)}

_AUTH_HEADERS = frozenset({"authorization", "x-api-key"})
# The OpenAI SDK routes with model API-key settings, not the Codex CLI credential route.
_OPENAI_SDK_ROUTES = frozenset(
    {"openai", "openrouter", "deepseek", "groq", "cerebras", "zai", "llama_cpp", "kimi", "azure"},
)


def prompt_cache_credential_version(
    model_name: str,
    model_config: ModelConfig,
    runtime_paths: RuntimePaths,
) -> CacheCredentialVersion | None:
    """Bind eligible refresh to a configured model alias and the versions of its dashboard files."""
    route = provider_route(model_config.provider)
    if route not in {"anthropic", "openrouter"}:
        return None
    provider_variable = PROVIDER_ENV_KEYS[route]
    candidates = (api_key_env_reference(model_config), provider_variable, *_SDK_NATIVE_CREDENTIAL_ENV.get(route, ()))
    # A configured file source can rotate outside the dashboard. Never open it for a warmth proof.
    if any(name and runtime_paths.env_value(f"{name}_FILE") is not None for name in candidates):
        return None
    alias = split_model_reference(model_name)[0]
    manager = get_runtime_shared_credentials_manager(runtime_paths)
    versions: list[tuple[int, ...]] = []
    for service in (f"model:{alias}", route, provider_variable):
        try:
            info = manager.get_credentials_path(service).lstat()
        except FileNotFoundError:
            versions.append(())
        except OSError:
            return None
        else:
            if not S_ISREG(info.st_mode):
                return None
            versions.append((info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns))
    return alias, tuple(versions)


def dashboard_api_key(model_name: str, runtime_paths: RuntimePaths) -> str | None:
    """Return the key the dashboard saved for one model config (``model:<name>``), if any.

    ``name@level`` uses the key saved for ``name``.
    """
    service = f"model:{split_model_reference(model_name)[0]}"
    model_creds = get_runtime_shared_credentials_manager(runtime_paths).load_credentials(service)
    return model_creds.get("api_key") if model_creds else None


def model_with_dashboard_key(model_name: str, model_config: ModelConfig, runtime_paths: RuntimePaths) -> ModelConfig:
    """Return the model with the key the dashboard saved for it as its ``api_key``, which beats a configured one."""
    if dashboard_key := dashboard_api_key(model_name, runtime_paths):
        return model_config.model_copy(update={"api_key": dashboard_key})
    return model_config


def _client_params(model: ModelConfig) -> Mapping[str, Any]:
    params = (model.extra_kwargs or {}).get("client_params")
    return params if isinstance(params, Mapping) else {}


def own_api_key(model_config: ModelConfig) -> str | None:
    """Return the key a model's config sets, if any.

    ``extra_kwargs.client_params.api_key`` wins over ``api_key`` and ``extra_kwargs.api_key``, because the provider
    clients take ``client_params`` over every other client option.
    """
    client_params = _client_params(model_config)
    if provider_route(model_config.provider) == "anthropic" and "api_key" in client_params:
        return client_params["api_key"]
    return client_params.get("api_key") or model_config.configured_api_key()


def api_key_env_reference(model_config: ModelConfig) -> str | None:
    """Return ``NAME`` when the key the model's route sends is written as the whole value ``${NAME}``, else None."""
    key = own_api_key(model_config)
    if provider_route(model_config.provider) in _KEYLESS_ROUTES or not isinstance(key, str):
        return None
    reference = ENV_PLACEHOLDER_PATTERN.fullmatch(key)
    return reference.group(1) if reference else None


def _needs_no_key(model_config: ModelConfig, runtime_paths: RuntimePaths) -> bool:
    """Return whether the model authenticates another way and sets no ``client_params`` key, so it needs no key."""
    client_params = (model_config.extra_kwargs or {}).get("client_params") or {}
    return not client_params.get("api_key") and uses_alternative_auth(model_config, runtime_paths)


def unset_api_key_variable(model_config: ModelConfig, runtime_paths: RuntimePaths) -> str | None:
    """Return the variable the model's key references when the model needs it and the runtime environment sets none."""
    name = api_key_env_reference(model_config)
    if not name or get_secret_from_env(name, runtime_paths) is not None or _needs_no_key(model_config, runtime_paths):
        return None
    return name


def resolve_api_key_reference(model_config: ModelConfig, runtime_paths: RuntimePaths) -> ModelConfig:
    """Return the model with the ``${NAME}`` key its route sends replaced by that runtime env variable's value.

    When the variable is unset, a model that authenticates another way loses the key, and any other model comes back
    unchanged; ``unset_api_key_variable`` names its variable.
    """
    name = api_key_env_reference(model_config)
    if not name:
        return model_config
    value = get_secret_from_env(name, runtime_paths)
    if value is None and not _needs_no_key(model_config, runtime_paths):
        return model_config
    extra_kwargs = model_config.extra_kwargs or {}
    client_params = extra_kwargs.get("client_params") or {}
    if client_params.get("api_key"):
        client_params = {**client_params, "api_key": value}
        return model_config.model_copy(update={"extra_kwargs": {**extra_kwargs, "client_params": client_params}})
    update: dict[str, object] = {"api_key": value}
    if "api_key" in extra_kwargs:
        update["extra_kwargs"] = {key: setting for key, setting in extra_kwargs.items() if key != "api_key"}
    return model_config.model_copy(update=update)


def gemini_uses_vertexai(model_config: ModelConfig, runtime_paths: RuntimePaths) -> bool:
    """Return whether authored settings or the runtime env select Vertex AI for Gemini."""
    authored = authored_gemini_vertexai(model_config)
    return authored if authored is not None else runtime_paths.env_flag("GOOGLE_GENAI_USE_VERTEXAI")


def uses_alternative_auth(model_config: ModelConfig, runtime_paths: RuntimePaths) -> bool:
    """Return whether a model authenticates with a provider credential other than ``api_key``.

    Gemini on Vertex AI authenticates with Google Cloud credentials. Such a model never falls back to the provider's
    shared key; the provider adapters build it with this rule.
    """
    provider = provider_route(model_config.provider)
    if provider == "google":
        return gemini_uses_vertexai(model_config, runtime_paths)
    extra_kwargs = model_config.extra_kwargs or {}
    client_params = _client_params(model_config)
    return any(client_params.get(name, extra_kwargs.get(name)) for name in _ALTERNATIVE_AUTH_KWARGS.get(provider, ()))


def model_api_key(model_config: ModelConfig, runtime_paths: RuntimePaths) -> str | None:
    """Return the key a model authenticates with: its configured key, else its provider's shared key.

    A model that authenticates another way (``uses_alternative_auth``) never receives the shared key.
    """
    configured = own_api_key(model_config)
    if configured is not None or uses_alternative_auth(model_config, runtime_paths):
        return configured
    return get_api_key_for_provider(model_config.provider, runtime_paths=runtime_paths)


def process_env_custom_headers(
    route: str,
    runtime_paths: RuntimePaths,
    client_params: object = None,
) -> tuple[str | None, list[tuple[str, str]] | None]:
    """Read the SDK's process-only header variable, preserving duplicates; a placeholder is unreadable."""
    explicit_provider = isinstance(client_params, Mapping) and client_params.get("provider") is not None
    if route == "anthropic":
        variable = "ANTHROPIC_CUSTOM_HEADERS"
    elif route in _OPENAI_SDK_ROUTES and not explicit_provider:
        variable = "OPENAI_CUSTOM_HEADERS"
    else:
        return None, []
    raw = runtime_paths.process_env.get(variable, "")
    if ENV_PLACEHOLDER_PATTERN.fullmatch(raw.strip()):
        return variable, None
    headers = []
    for line in raw.split("\n"):
        name, colon, value = line.partition(":")
        if colon and (name := name.strip()):
            headers.append((name, value.strip()))
    return variable, headers


def env_auth_header_override(route: str, runtime_paths: RuntimePaths, client_params: object = None) -> str | None:
    """Name the process variable that replaces the key on the wire, if any."""
    variable, headers = process_env_custom_headers(route, runtime_paths, client_params)
    auth = "x-api-key" if route == "anthropic" else "authorization"
    return variable if any(name.casefold() == auth for name, _ in headers or ()) else None


def _model_has_auth_header_override(model: ModelConfig) -> bool:
    """Return whether configured headers can replace the model's provider key."""
    settings = model.extra_kwargs or {}
    raw_client = settings.get("client_params")
    if raw_client is not None and not isinstance(raw_client, Mapping):
        return True
    client = raw_client if raw_client is not None else {}
    request = settings.get("request_params") or {}
    layers = (
        settings.get("default_headers"),
        settings.get("extra_headers"),
        client.get("default_headers"),
        request.get("extra_headers") if isinstance(request, Mapping) else None,
    )
    # Anthropic sends a bearer token alongside its key, unlike the OpenAI SDK's Authorization override.
    auth_headers = {"x-api-key"} if provider_route(model.provider) == "anthropic" else _AUTH_HEADERS
    return any(
        any(isinstance(key, str) and key.casefold() in auth_headers for key in headers)
        if isinstance(headers, Mapping)
        else bool(headers)
        for headers in layers
    )


def model_uses_own_credential(model_name: str, model_config: ModelConfig, runtime_paths: RuntimePaths) -> bool:
    """Return whether a model authenticates without the provider's shared key.

    This includes a key in config (``own_api_key``), a provider's alternative credential such as Anthropic's
    ``auth_token``, Anthropic's process-level X-Api-Key override, or a dashboard key for the model (``model:<name>``).
    Reading the dashboard key raises ``OSError`` or ``ValueError`` if the store cannot be opened. Keyed OpenAI routes
    still need a key to build their clients even when a process-level Authorization header replaces it on the wire.
    """
    route = provider_route(model_config.provider)
    return bool(
        (route == "anthropic" and env_auth_header_override(route, runtime_paths))
        or own_api_key(model_config)
        or uses_alternative_auth(model_config, runtime_paths)
        or (
            not (route == "anthropic" and "api_key" in _client_params(model_config))
            and dashboard_api_key(model_name, runtime_paths)
        ),
    )


def model_uses_shared_provider_key(model_name: str, model_config: ModelConfig, runtime_paths: RuntimePaths) -> bool:
    """Return whether the model reads the shared provider key without overriding it."""
    route = provider_route(model_config.provider)
    client_params = (model_config.extra_kwargs or {}).get("client_params")
    return not (
        (route == "anthropic" and "api_key" in _client_params(model_config))
        or _model_has_auth_header_override(model_config)
        or env_auth_header_override(route, runtime_paths, client_params)
        or model_uses_own_credential(model_name, model_config, runtime_paths)
    )


def missing_model_api_key_provider(config: Config, runtime_paths: RuntimePaths, model_name: str) -> str | None:
    """Return the provider service a configured model needs a key for when none resolves, else None.

    A model needs no shared key when ``model_uses_own_credential`` holds; otherwise the shared
    provider key (including its env-var-named twin) or a native SDK process credential must resolve. Only providers that
    authenticate with one API key are checked, and unknown model names are left to config
    validation.
    """
    model_config = config.models.get(model_name)
    if model_config is None:
        return None
    provider = provider_route(model_config.provider)
    if provider == "ollama" or provider not in PROVIDER_ENV_KEYS:
        return None
    if model_uses_own_credential(model_name, model_config, runtime_paths):
        return None
    native_variables = _SDK_NATIVE_CREDENTIAL_ENV.get(provider, ())
    if provider == "anthropic" and "api_key" in (client_params := _client_params(model_config)):
        # A null SDK key allows process discovery, but still overrides shared or dashboard credentials.
        native_variables = (*native_variables, PROVIDER_ENV_KEYS[provider]) if client_params["api_key"] is None else ()
    elif get_api_key_for_provider(provider, runtime_paths=runtime_paths):
        return None
    for name in native_variables:
        value = runtime_paths.process_env.get(name, "").strip()
        if value and not ENV_PLACEHOLDER_PATTERN.fullmatch(value):
            return None
    return provider
