"""Build the OpenAI-family adapter for one configured model.

A model's key is its configured key (the provider registry folds in a key the dashboard saved for the model), else
the provider's shared key, which Azure and Z.ai may also take straight from their key variables. A route without a
usable key, a starter placeholder included, fails at its first request with the missing-key error.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit
from weakref import WeakKeyDictionary

from mindroom.constants import PROVIDER_ENV_KEYS
from mindroom.credentials.environment import get_secret_from_env
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.llm.errors import MISSING_API_KEY, AuthenticationFailed, ProviderError
from mindroom.llm.provider import (
    Capabilities,
    MediaKind,
    StructuredOutput,
)
from mindroom.logging_config import get_logger
from mindroom.model_defaults import (
    AZURE_OPENAI_API_VERSION_DEFAULT,
    CEREBRAS_HOST_DEFAULT,
    CODEX_BASE_URL,
    DEEPSEEK_BASE_URL_DEFAULT,
    GROQ_HOST_DEFAULT,
    OPENAI_BASE_URL_DEFAULT,
    OPENROUTER_BASE_URL_DEFAULT,
    OPENROUTER_SYSTEM_UPDATE_MODELS,
    ZAI_BASE_URL_DEFAULT,
    claude_rejects_sampling_controls,
    openai_rejects_sampling_controls,
    uses_official_codex_endpoint,
)
from mindroom.prompts import INLINE_MEDIA_FALLBACK_PROMPT
from mindroom.providers.credentials import model_api_key, own_api_key, uses_alternative_auth
from mindroom.providers.errors import CliLoginError, missing_api_key_error, provider_failure
from mindroom.providers.extra_kwargs import settings_from_extra_kwargs, settings_keys
from mindroom.providers.identity import model_identity
from mindroom.providers.model_families import parse_openai_gpt_version
from mindroom.providers.model_http_client import MODEL_HTTP_CLIENT
from mindroom.providers.names import provider_route
from mindroom.providers.openai.adapter_common import (
    SDKClients,
    is_openrouter_endpoint,
    native_tool_kind,
    uses_openai_local_tokenizer,
)
from mindroom.providers.openai.chat import ChatAdapter
from mindroom.providers.openai.chat_wire import (
    ChatWire,
    configured_chat_native_tool_kind,
    deepseek_request_thinks,
    preload_sdk_endpoint,
)
from mindroom.providers.openai.codex_auth import (
    CodexAuthError,
    borrow_codex_key,
    borrow_managed_codex_login,
    login_required_error,
    resolve_shared_codex_home,
    shared_login_required_error,
    user_codex_home,
    uses_dashboard_shared_codex,
    without_codex_auth_headers,
)
from mindroom.providers.openai.kimi_auth import KIMI_BASE_URL, KimiAuthError, borrow_kimi_token
from mindroom.providers.openai.live_image import supports_live_image
from mindroom.providers.openai.responses import CodexClientAuth, ResponsesAdapter, recover_sticky_replay
from mindroom.providers.openai.responses_wire import ResponsesWire
from mindroom.providers.openai.settings import (
    CEREBRAS_FIELDS,
    CHAT_FIELDS,
    CODEX_FIELDS,
    GROQ_FIELDS,
    OPENROUTER_DYNAMIC_ROUTING_KEYS,
    RESPONSES_FIELDS,
    ChatSettings,
    ResponsesSettings,
)
from mindroom.providers.openai.tool_search import openai_native_tool_search_supported
from mindroom.providers.prompt_cache_key import derive_agent_prompt_cache_key, derive_session_routing_key
from mindroom.providers.prompt_cache_policy import configured_prompt_cache_policy
from mindroom.providers.wire_options import merge_headers
from mindroom.runtime_env_policy import AZURE_OPENAI_ENV_BY_KEY

if TYPE_CHECKING:
    from collections.abc import Callable

    import httpx2
    from openai import AsyncOpenAI

    from mindroom.config.models import ModelConfig
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = [
    "ENDPOINT_VARIABLES",
    "OPENAI_FAMILY_PROVIDERS",
    "ProviderRuntime",
    "accepted_extra_kwargs",
    "build_provider",
    "check_extra_kwargs_values",
    "configured_openai_local_tokenizer",
    "supports_tool_free_requests",
]

logger = get_logger(__name__)

_OFFICIAL_RESPONSES_ENDPOINTS = frozenset({OPENAI_BASE_URL_DEFAULT, CODEX_BASE_URL})
_NATIVE_COMPACTION_AUTHORED_KEYS = frozenset({"context_management", "previous_response_id", "background", "store"})
# Request fields that let OpenRouter answer with another model than the configured id names.
_MODEL_REROUTING_KEYS = OPENROUTER_DYNAMIC_ROUTING_KEYS | {"model"}
# Request fields that let OpenRouter answer with another model or upstream provider than the configured id names.
_REROUTING_KEYS = (*_MODEL_REROUTING_KEYS, "provider")


@dataclass(frozen=True, slots=True, kw_only=True)
class _ChatRoute:
    """The fixed facts of one Chat Completions route.

    The ``openai`` and ``openrouter`` routes share their endpoint and credential rules with Responses.
    """

    api_key_env: str | None
    base_url: str | None = None
    accepted: frozenset[str] = CHAT_FIELDS
    structured_output: StructuredOutput = "native"
    # The runtime env variable that sets the endpoint when the config sets none.
    base_url_variable: str | None = None


_CHAT_ROUTES: dict[str, _ChatRoute] = {
    "openai": _ChatRoute(
        accepted=CHAT_FIELDS | {"prompt_cache_retention", "prompt_cache_options", "replay_reasoning_content"},
        base_url=OPENAI_BASE_URL_DEFAULT,
        api_key_env=PROVIDER_ENV_KEYS["openai"],
        base_url_variable="OPENAI_BASE_URL",
    ),
    "azure": _ChatRoute(
        api_key_env=PROVIDER_ENV_KEYS["azure"],
        accepted=CHAT_FIELDS
        | {"api_version", "azure_endpoint", "azure_deployment", "azure_ad_token", "azure_ad_token_provider"},
    ),
    "openrouter": _ChatRoute(
        base_url=OPENROUTER_BASE_URL_DEFAULT,
        api_key_env=PROVIDER_ENV_KEYS["openrouter"],
        accepted=CHAT_FIELDS | {"models", "extended_cache_time"},
    ),
    "deepseek": _ChatRoute(
        base_url=DEEPSEEK_BASE_URL_DEFAULT,
        api_key_env=PROVIDER_ENV_KEYS["deepseek"],
        accepted=CHAT_FIELDS | {"use_thinking"},
        structured_output="forced_tool",
    ),
    "zai": _ChatRoute(api_key_env=None, base_url=ZAI_BASE_URL_DEFAULT),
    "llama_cpp": _ChatRoute(
        api_key_env=None,
        base_url="http://127.0.0.1:8080/v1",
        accepted=CHAT_FIELDS | {"replay_reasoning_content"},
    ),
    "kimi": _ChatRoute(
        api_key_env=None,
        base_url=KIMI_BASE_URL,
        accepted=CHAT_FIELDS | {"kimi_home", "prompt_cache_key"},
    ),
    "groq": _ChatRoute(
        api_key_env=PROVIDER_ENV_KEYS["groq"],
        accepted=GROQ_FIELDS,
        structured_output="forced_tool",
        base_url_variable="GROQ_BASE_URL",
    ),
    "cerebras": _ChatRoute(
        api_key_env=PROVIDER_ENV_KEYS["cerebras"],
        accepted=CEREBRAS_FIELDS,
        structured_output="json_schema",
        base_url_variable="CEREBRAS_BASE_URL",
    ),
}
# The public Chat APIs' user-content unions, not particular models' abilities.
_CEREBRAS_HOST = urlsplit(CEREBRAS_HOST_DEFAULT).hostname
_CHAT_MEDIA_LIMITS: dict[str | None, frozenset[MediaKind]] = {
    urlsplit(OPENAI_BASE_URL_DEFAULT).hostname: frozenset({"video"}),
    urlsplit(DEEPSEEK_BASE_URL_DEFAULT).hostname: frozenset({"video"}),
    urlsplit(GROQ_HOST_DEFAULT).hostname: frozenset({"audio", "file", "video"}),
    _CEREBRAS_HOST: frozenset({"audio", "file", "video"}),
}
# Hosted APIs that llama-server never answers, so its HTTP 500 media wording stays a transient failure there.
_HOSTED_CHAT_HOSTS = frozenset(_CHAT_MEDIA_LIMITS) | {
    urlsplit(url).hostname for url in (OPENROUTER_BASE_URL_DEFAULT, ZAI_BASE_URL_DEFAULT, KIMI_BASE_URL, CODEX_BASE_URL)
}
# The endpoint variable of every route that reads one, by route.
ENDPOINT_VARIABLES = {key: route.base_url_variable for key, route in _CHAT_ROUTES.items() if route.base_url_variable}
# Every route this module builds, as ``provider_route`` names it.
OPENAI_FAMILY_PROVIDERS = frozenset(_CHAT_ROUTES) | {"codex"}
# The ``extra_kwargs`` keys each Responses route accepts.
type _ResponsesRoute = Literal["openai", "openrouter", "codex"]
_RESPONSES_ACCEPTED: dict[_ResponsesRoute, frozenset[str]] = {
    "openai": RESPONSES_FIELDS,
    "openrouter": RESPONSES_FIELDS,
    "codex": CODEX_FIELDS,
}
_ROUTE_KEY_VARIABLES = frozenset({"azure", "zai"})
# Providers whose models authenticate without the shared key.
_NO_SHARED_KEY = frozenset({"llama_cpp", "kimi"})


@dataclass(frozen=True, slots=True, kw_only=True)
class ProviderRuntime:
    """What building a provider needs beyond its config.

    ``execution_identity`` scopes the derived prompt-cache keys; ``codex_default_instructions`` is the configured
    prompt a Codex request sends as its instructions unless the model sets its own; ``http_client`` is the pooled
    client SDK clients send through.
    """

    runtime_paths: RuntimePaths
    execution_identity: ToolExecutionIdentity | None
    codex_default_instructions: str
    media_fallback_prompt: str = INLINE_MEDIA_FALLBACK_PROMPT
    http_client: httpx2.AsyncClient = MODEL_HTTP_CLIENT
    codex_requester_id: str | None = None
    credentials_resolved: bool = False


_VIDEO_BODY_OVERRIDES = (
    "input",
    "tools",
    "previous_response_id",
    "conversation",
    "context_management",
    "prompt",
    "background",
    "truncation",
)


def _configured_key(route_key: str, model_config: ModelConfig, runtime: ProviderRuntime) -> str | None:
    """Return the configured key, else the provider's shared key; routes in ``_NO_SHARED_KEY`` take no shared key."""
    if runtime.credentials_resolved or route_key in _NO_SHARED_KEY:
        return own_api_key(model_config)
    key = model_api_key(model_config, runtime.runtime_paths)
    # Azure and Z.ai keys may also come straight from their variables, including the ``_FILE`` forms.
    if key or uses_alternative_auth(model_config, runtime.runtime_paths) or route_key not in _ROUTE_KEY_VARIABLES:
        return key
    return get_secret_from_env(PROVIDER_ENV_KEYS[route_key], runtime_paths=runtime.runtime_paths)


def _provider_default_sampling(model_id: str) -> bool:
    """Return whether the model rejects a temperature, so overrides must leave sampling to the provider."""
    return claude_rejects_sampling_controls(model_id) or openai_rejects_sampling_controls(model_id)


def _authored_base_url(client_params: Mapping[str, Any] | None, base_url: str | None) -> str | None:
    """Return the endpoint a config sets; ``client_params`` wins over ``base_url``, as over every client option."""
    return (client_params or {}).get("base_url") or base_url


def _client_options(settings: ChatSettings | ResponsesSettings, *, base_url: str) -> dict[str, Any]:
    """Return the SDK client options a route configures; ``client_params`` is merged over them per client."""
    return {
        "organization": settings.organization,
        "base_url": base_url,
        "timeout": settings.timeout,
        "default_headers": settings.default_headers,
        "default_query": settings.default_query,
    }


def _sdk_client_kwargs(
    configured: Mapping[str, Any],
    settings: ChatSettings | ResponsesSettings,
    http_client: httpx2.AsyncClient,
) -> dict[str, Any]:
    """Return SDK client keywords: the configured values that are set, with ``client_params`` merged over them.

    ``client_params.base_url`` is already in the configured endpoint (Groq and Cerebras append their API path
    to it). The shared HTTP client and no SDK retries always win, since the request pipeline alone retries a failed
    request.
    """
    authored = {key: value for key, value in (settings.client_params or {}).items() if key != "base_url"}
    configured_values = {key: value for key, value in configured.items() if value is not None}
    options = configured_values | authored | {"http_client": http_client, "max_retries": 0}
    if isinstance(headers := options.get("default_headers"), Mapping):
        # The SDK overlays these defaults by exact key on its organization and project headers (which can be Omit).
        options["default_headers"] = merge_headers(headers)
    return options


def _with_effective_headers(client: AsyncOpenAI, options: Mapping[str, Any]) -> AsyncOpenAI:
    """Make custom defaults win case-insensitively over ambient headers and the SDK's built-in tenant names."""
    # Let the SDK process ambient authorization (including its mTLS rules) before normalizing its custom defaults.
    client._custom_headers = merge_headers(client._custom_headers, options.get("default_headers"))
    return client


def _cli_login_error(error: CliLoginError, *, provider: str) -> ProviderError:
    """Return the error of a CLI login whose token could not be borrowed.

    A token refresh that failed on the network or with a transient status is the provider's transient failure, as
    ``provider_failure`` decides; any other login failure, such as a missing login or a refresh token the CLI's
    server rejected, is final and tells the user to log in again. It carries the status that server answered, or
    401 for a login the server never answered, as a missing API key does.
    """
    return provider_failure(error, provider=provider) or AuthenticationFailed(
        str(error),
        provider=provider,
        status_code=error.status_code or 401,
    )


def _openai_client(
    api_key: str,
    options: Mapping[str, Any],
    settings: ChatSettings | ResponsesSettings,
    http_client: httpx2.AsyncClient,
) -> AsyncOpenAI:
    from mindroom.providers.openai import sdk_client  # noqa: PLC0415 - keep the SDK out of module import time

    kwargs = _sdk_client_kwargs({"api_key": api_key, **options}, settings, http_client)
    return _with_effective_headers(sdk_client.AsyncOpenAI(**kwargs), kwargs)


def _route_base_url(
    route_key: str,
    client_params: Mapping[str, Any] | None,
    base_url: str | None,
    runtime_paths: RuntimePaths,
) -> str:
    """Return a route's endpoint: the config's, else its endpoint variable's, else its default."""
    route = _CHAT_ROUTES[route_key]
    configured = _authored_base_url(client_params, base_url) or (
        get_secret_from_env(route.base_url_variable, runtime_paths=runtime_paths) if route.base_url_variable else None
    )
    # Groq and Cerebras endpoints are hosts, as configs for their SDKs give them; the route appends its API path.
    if route_key == "groq":
        return f"{(configured or GROQ_HOST_DEFAULT).rstrip('/')}/openai/v1"
    if route_key == "cerebras":
        return f"{(configured or CEREBRAS_HOST_DEFAULT).rstrip('/')}/v1"
    return configured or route.base_url or ""


def configured_openai_local_tokenizer(model: ModelConfig, model_id: str, runtime_paths: RuntimePaths) -> bool:
    """Make the same tokenizer decision for a model whose adapter has not been built."""
    route = provider_route(model.provider)
    if route not in OPENAI_FAMILY_PROVIDERS:
        return False

    def resolve_endpoint() -> str:
        extra = model.extra_kwargs or {}
        return _route_base_url(route, extra.get("client_params"), extra.get("base_url"), runtime_paths).rstrip("/")

    return uses_openai_local_tokenizer(route, model_id, resolve_endpoint, chat=model.api != "responses")


def _keyed_client_factory(
    route_key: str,
    settings: ChatSettings | ResponsesSettings,
    *,
    api_key: str | None,
    options: Mapping[str, Any],
    provider: str,
    runtime: ProviderRuntime,
) -> Callable[[], AsyncOpenAI]:
    """Return the factory of a client keyed by ``api_key``, else failing with the missing-key error.

    A route with no key variable gets the ``not-provided`` placeholder key instead of failing.
    """
    api_key_env = _CHAT_ROUTES[route_key].api_key_env

    def client() -> AsyncOpenAI:
        if not api_key and api_key_env is not None:
            raise missing_api_key_error(api_key_env, provider=provider)
        # The SDK client requires a key, so keyless OpenAI-compatible endpoints get a placeholder.
        return _openai_client(api_key or "not-provided", options, settings, runtime.http_client)

    return client


def _chat_client_factory(
    route_key: str,
    settings: ChatSettings,
    *,
    provider: str,
    api_key: str | None,
    alternative_auth: bool,
    base_url: str,
    runtime: ProviderRuntime,
) -> Callable[[], AsyncOpenAI]:
    """Return the SDK client factory of one Chat route, whose errors name ``provider``.

    ``alternative_auth`` says the route authenticates without a key.
    """
    route = _CHAT_ROUTES[route_key]
    http_client = runtime.http_client
    options = _client_options(settings, base_url=base_url)
    if route_key == "kimi":

        def kimi_client() -> AsyncOpenAI:
            try:
                token = borrow_kimi_token(kimi_home=settings.kimi_home)
            except KimiAuthError as error:
                raise _cli_login_error(error, provider=provider) from error
            return _openai_client(token, options, settings, http_client)

        return kimi_client
    if route_key == "azure":
        api_key_env = route.api_key_env
        assert api_key_env is not None

        def azure_client() -> AsyncOpenAI:
            from openai import AsyncAzureOpenAI  # noqa: PLC0415 - keep the SDK out of module import time

            if not (api_key or alternative_auth):
                msg = (
                    "Azure OpenAI authentication not configured. Please provide one of: "
                    f"{api_key_env} environment variable, azure_ad_token, or azure_ad_token_provider"
                )
                raise AuthenticationFailed(msg, provider=provider, status_code=401, code=MISSING_API_KEY)
            azure: dict[str, Any] = {
                **options,
                # Azure has no default endpoint, and the SDK rejects an empty base URL beside azure_endpoint.
                "base_url": base_url or None,
                "api_key": api_key,
                "api_version": settings.api_version or AZURE_OPENAI_API_VERSION_DEFAULT,
                "azure_endpoint": settings.azure_endpoint,
                "azure_deployment": settings.azure_deployment,
                "azure_ad_token": settings.azure_ad_token,
                "azure_ad_token_provider": settings.azure_ad_token_provider,
            }
            kwargs = _sdk_client_kwargs(azure, settings, http_client)
            return _with_effective_headers(AsyncAzureOpenAI(**kwargs), kwargs)

        return azure_client
    return _keyed_client_factory(
        route_key,
        settings,
        api_key=api_key,
        options=options,
        provider=provider,
        runtime=runtime,
    )


def _with_env_setting(extra_kwargs: dict[str, Any], setting: str, variable: str, runtime: ProviderRuntime) -> None:
    """Fill ``setting`` from ``variable`` in the runtime env, the ``.env`` beside the config included, unless set."""
    if setting not in extra_kwargs and (value := get_secret_from_env(variable, runtime_paths=runtime.runtime_paths)):
        extra_kwargs[setting] = value


def _with_agent_cache_key(extra_kwargs: dict[str, Any], runtime: ProviderRuntime) -> None:
    """Share cache accounting across one agent's threads unless the config sets its own key."""
    if "prompt_cache_key" in extra_kwargs or runtime.execution_identity is None:
        return
    extra_kwargs["prompt_cache_key"] = derive_agent_prompt_cache_key(
        runtime.execution_identity,
        storage_root=runtime.runtime_paths.storage_root,
    )


def _populate_azure_env(extra_kwargs: dict[str, Any], runtime: ProviderRuntime) -> None:
    for setting, key in (
        ("azure_endpoint", "endpoint"),
        ("api_version", "api_version"),
        ("azure_deployment", "deployment"),
    ):
        _with_env_setting(extra_kwargs, setting, AZURE_OPENAI_ENV_BY_KEY[key], runtime)


def _sends_system_updates(route_key: str, model_id: str, base_url: str, settings: ChatSettings) -> bool:
    """Return whether every request of this route reaches a model proven to take a system prompt update.

    That was proven for the listed models behind OpenRouter's own endpoint, with the system prompt cached for an hour.
    A request another gateway answers, or one whose settings let OpenRouter pick another model or upstream provider,
    may send the update as the user's text, and without that cache there is no prefix an update would keep. Whether a
    request caches its system prompt depends on what it authors too (``ChatAdapter.takes_system_update``).
    """
    return (
        route_key == "openrouter"
        and model_id in OPENROUTER_SYSTEM_UPDATE_MODELS
        and base_url.rstrip("/") == OPENROUTER_BASE_URL_DEFAULT
        and settings.cache_system_prompt
        and settings.extended_cache_time
        and not settings.models
        and not settings.has_body_overrides(_REROUTING_KEYS)
    )


def check_extra_kwargs_values(extra_kwargs: Mapping[str, object]) -> None:
    """Validate OpenAI-family wire controls after unsupported keys have been rejected."""
    _validate_codex_scope(extra_kwargs)
    value = extra_kwargs.get("replay_reasoning_content")
    if value is not None and not isinstance(value, bool):
        msg = f"extra_kwargs.replay_reasoning_content must be a boolean or null, not {type(value).__name__}"
        raise ValueError(msg)


def _preload_sdk_endpoint(endpoint: Literal["chat", "responses"]) -> None:
    from mindroom.providers.openai import sdk_client  # noqa: F401, PLC0415 - load the client at model build time

    preload_sdk_endpoint(endpoint)


def _build_chat(route_key: str, model_config: ModelConfig, runtime: ProviderRuntime) -> ChatAdapter:
    route = _CHAT_ROUTES[route_key]
    extra_kwargs = dict(model_config.extra_kwargs or {})
    if route_key == "kimi":
        _with_env_setting(extra_kwargs, "kimi_home", "KIMI_CODE_HOME", runtime)
        _with_agent_cache_key(extra_kwargs, runtime)
    if route_key == "azure":
        _populate_azure_env(extra_kwargs, runtime)
    settings = settings_from_extra_kwargs(
        ChatSettings,
        extra_kwargs,
        provider=model_config.provider,
        accepted=route.accepted,
    )
    check_extra_kwargs_values(extra_kwargs)
    _preload_sdk_endpoint("chat")
    api_key = _configured_key(route_key, model_config, runtime)
    if route_key in {"openrouter", "zai"} and not api_key:
        logger.warning("No API key found in environment or CredentialsManager", provider=route_key)
    base_url = _route_base_url(route_key, settings.client_params, settings.base_url, runtime.runtime_paths)
    endpoint = base_url
    if route_key == "azure" and not endpoint:
        endpoint = (settings.client_params or {}).get("azure_endpoint", settings.azure_endpoint)
    identity = model_identity(model_config, endpoint=endpoint.rstrip("/") if endpoint else None)
    sent_model_id = settings.sent_model_id(
        identity.id,
        openrouter=route_key == "openrouter" or identity.endpoint == OPENROUTER_BASE_URL_DEFAULT,
        models=settings.models,
    )
    structured_output = route.structured_output
    if route_key == "deepseek" and deepseek_request_thinks(settings):
        # DeepSeek rejects a forced tool call in thinking mode (https://api-docs.deepseek.com/api/create-chat-completion).
        structured_output = "json_mode"
    host = urlsplit(base_url).hostname
    omitted: frozenset[MediaKind] = _CHAT_MEDIA_LIMITS.get(host, frozenset())
    # Without a custom base URL the Azure client uses its own deployment protocol.
    azure_hosted = (route_key == "azure" and not base_url) or bool(host and host.endswith(".openai.azure.com"))
    if azure_hosted:
        omitted = frozenset({"video"})
    capabilities = Capabilities(
        structured_output=structured_output,
        omitted_media=omitted,
        media_protocol="chat",
        media_azure_route=settings.effective_azure_route(include_deployment=not base_url)
        if route_key == "azure"
        else None,
        media_model_id=sent_model_id,
        media_learning=settings.pins_media_route(sent_model_id),
        # Cerebras takes image_url parts, but their URLs must be inline data.
        url_media=frozenset() if host == _CEREBRAS_HOST else frozenset({"image"}),
        provider_default_sampling=_provider_default_sampling(sent_model_id or identity.id),
        prompt_cache=configured_prompt_cache_policy(model_config),
    )
    adapter = ChatAdapter(
        identity=identity,
        capabilities=capabilities,
        # OpenAI's own API takes the system prompt as ``developer``; OpenAI-compatible servers, such as vLLM and
        # llama.cpp behind the ``openai`` route, expect ``system``.
        wire=ChatWire(
            route=route_key,
            system_role="developer" if identity.endpoint == OPENAI_BASE_URL_DEFAULT else "system",
            replay_reasoning_content=settings.replay_reasoning_content,
            endpoint=identity.endpoint,
            llama_media_errors=bool(host) and host not in _HOSTED_CHAT_HOSTS and not azure_hosted,
        ),
        settings=settings,
        clients=SDKClients(
            _chat_client_factory(
                route_key,
                settings,
                provider=identity.provider,
                api_key=api_key,
                alternative_auth=uses_alternative_auth(model_config, runtime.runtime_paths),
                base_url=base_url,
                runtime=runtime,
            ),
            per_request=route_key == "kimi",
        ),
    )
    if not _sends_system_updates(route_key, identity.id, base_url, settings):
        return adapter
    return replace(adapter, capabilities=replace(capabilities, system_updates=adapter.takes_system_update))


def _supports_explicit_breakpoint(model_id: str, endpoint: str) -> bool:
    version = parse_openai_gpt_version(model_id)
    return endpoint == OPENAI_BASE_URL_DEFAULT and version is not None and version >= (5, 6)


def _native_compaction_supported(
    model_id: str,
    endpoint: str,
    store: bool | None,
    settings: ResponsesSettings,
    *,
    openrouter: bool,
) -> bool:
    """Native compaction needs explicit replay on a public route and no authored replay policy.

    OpenRouter's endpoint serves the same models under ``openai/`` IDs unless a field the request sends lets it
    answer with another model; ``request_params.extra_body`` replaces ``extra_body`` there.
    """
    if (
        store is True
        or (not openrouter and endpoint not in _OFFICIAL_RESPONSES_ENDPOINTS)
        or settings.has_body_overrides(_NATIVE_COMPACTION_AUTHORED_KEYS)
        or (openrouter and settings.has_body_overrides(_MODEL_REROUTING_KEYS))
    ):
        return False
    name = model_id.lower()
    if openrouter:
        name = name.removeprefix("openai/")
    if not name.startswith("gpt-"):
        return False
    version = parse_openai_gpt_version(name)
    return version is not None and (
        version == (5, 4)
        or version >= (6, 0)
        or name == "gpt-5.3-codex"
        or name.startswith(("gpt-5.3-codex-", "gpt-5.3-codex:", "gpt-5.3-codex@"))
    )


def _validate_codex_scope(extra: Mapping[str, object]) -> None:
    scope = extra.get("auth_scope", "shared")
    if scope not in ("shared", "user"):
        msg = 'auth_scope must be "shared" or "user"'
        raise ValueError(msg)
    if scope != "user":
        return
    if extra.get("codex_home") is not None:
        msg = 'auth_scope "user" cannot be combined with codex_home'
        raise ValueError(msg)
    # The host's shared login may be intentionally proxied; users only sign in to OpenAI.
    if not uses_official_codex_endpoint(extra):
        msg = 'auth_scope "user" must use the official Codex endpoint'
        raise ValueError(msg)


def _populate_codex_settings(
    extra_kwargs: dict[str, Any],
    runtime: ProviderRuntime,
    *,
    allow_dashboard: bool,
) -> Callable[[], CodexClientAuth]:
    _validate_codex_scope(extra_kwargs)
    personal = extra_kwargs.get("auth_scope") == "user"
    paths = runtime.runtime_paths
    if (
        personal
        and runtime.execution_identity is not None
        and runtime.execution_identity.requester_id
        and runtime.codex_requester_id is not None
    ):
        extra_kwargs["codex_home"] = str(
            user_codex_home(paths.storage_root, runtime.codex_requester_id, extra_kwargs.get("connection")),
        )
    configured_home = extra_kwargs.get("codex_home")
    if configured_home is not None and not isinstance(configured_home, str):
        msg = "codex_home must be a path string"
        raise ValueError(msg)

    def resolve() -> CodexClientAuth:
        # Adapters can be retained by fallback chains. Resolve again for every request, not just at build time.
        if personal:
            return CodexClientAuth(configured_home, get_runtime_credentials_manager(paths))
        login = resolve_shared_codex_home(paths, configured_home, allow_dashboard=allow_dashboard)
        if not login.managed:
            return CodexClientAuth(login.codex_home)
        try:
            return CodexClientAuth(login.codex_home, get_runtime_credentials_manager(paths))
        except (OSError, ValueError):
            raise shared_login_required_error() from None

    _with_agent_cache_key(extra_kwargs, runtime)
    if runtime.execution_identity is not None:
        extra_kwargs["session_id"] = derive_session_routing_key(
            runtime.execution_identity,
            storage_root=runtime.runtime_paths.storage_root,
        )
    return resolve


def _codex_clients(
    settings: ResponsesSettings,
    options: Mapping[str, Any],
    http_client: httpx2.AsyncClient,
    *,
    provider: str,
    resolve: Callable[[], CodexClientAuth],
) -> tuple[SDKClients, Callable[[AsyncOpenAI], CodexClientAuth | None]]:
    auth_by_client: WeakKeyDictionary[AsyncOpenAI, CodexClientAuth] = WeakKeyDictionary()

    def client_for_request() -> AsyncOpenAI:
        auth = resolve()
        if auth.manager is not None:
            if auth.home is None:
                raise login_required_error()
            login = borrow_managed_codex_login(
                auth.home,
                credentials_manager=auth.manager,
                user_scoped=settings.auth_scope == "user",
            )
            client = _managed_codex_client(login.access_token, login.account_id, settings, options, http_client)
            auth = replace(auth, owner=login.owner, account_id=login.account_id)
        else:
            try:
                token, account_id = borrow_codex_key(codex_home=auth.home)
            except CodexAuthError as error:
                raise _cli_login_error(error, provider=provider) from error
            headers = merge_headers(settings.default_headers, {"ChatGPT-Account-ID": account_id} if account_id else {})
            client = _openai_client(token, {**options, "default_headers": headers or None}, settings, http_client)
        auth_by_client[client] = auth
        return client

    return SDKClients(client_for_request, per_request=True), auth_by_client.get


def _managed_codex_client(
    token: str,
    account_id: str | None,
    settings: ResponsesSettings,
    options: Mapping[str, Any],
    http_client: httpx2.AsyncClient,
) -> AsyncOpenAI:
    from mindroom.providers.openai import sdk_client  # noqa: PLC0415 - keep the SDK out of module import time

    auth_headers = {"Authorization": f"Bearer {token}"}
    if account_id:
        auth_headers["ChatGPT-Account-ID"] = account_id
    headers = merge_headers(without_codex_auth_headers(settings.merged_client_default_headers()), auth_headers)
    kwargs = _sdk_client_kwargs(options, settings, http_client)
    kwargs["api_key"] = token
    kwargs["default_headers"] = headers
    client = sdk_client.AsyncOpenAI(**kwargs)
    # The SDK adds ambient headers, including a foreign account ID even when the login has no account ID.
    client._custom_headers = merge_headers(without_codex_auth_headers(client._custom_headers), headers)
    return client


def _build_responses(
    route_key: _ResponsesRoute,
    model_config: ModelConfig,
    runtime: ProviderRuntime,
) -> ResponsesAdapter:
    extra_kwargs = dict(model_config.extra_kwargs or {})
    codex_auth = (
        _populate_codex_settings(extra_kwargs, runtime, allow_dashboard=uses_dashboard_shared_codex(model_config))
        if route_key == "codex"
        else None
    )
    settings = settings_from_extra_kwargs(
        ResponsesSettings,
        extra_kwargs,
        provider=model_config.provider,
        accepted=_RESPONSES_ACCEPTED[route_key],
    )
    _preload_sdk_endpoint("responses")
    # One storage setting drives both request building and history replay.
    store = settings.effective_body_field("store", settings.store)
    if route_key == "codex":
        store = False if store is None else store
        base_url = _authored_base_url(settings.client_params, settings.base_url) or CODEX_BASE_URL
    else:
        base_url = _route_base_url(route_key, settings.client_params, settings.base_url, runtime.runtime_paths)
    endpoint = base_url.rstrip("/")
    identity = model_identity(model_config, endpoint=endpoint)
    model_id = identity.id
    # Both keyed providers use the OpenAI Responses wire; only the actual OpenRouter endpoint needs sticky replay.
    wire_route: Literal["openai", "codex"] = "codex" if route_key == "codex" else "openai"
    openrouter = wire_route == "openai" and endpoint == OPENROUTER_BASE_URL_DEFAULT
    sent_model_id = settings.sent_model_id(model_id, openrouter=openrouter)
    fixed_model_id = sent_model_id or ""
    if openrouter and store is None:
        # OpenRouter's Responses endpoint stores no response and rejects ``store: true``, which an unset one sends.
        store = False
    # Only OpenRouter binds encrypted replay state to the upstream that created it, so only this route resets it.
    reset_scope = f"{identity.provider}:{model_id}:{endpoint}" if openrouter else None
    native_compaction = _native_compaction_supported(
        fixed_model_id,
        endpoint,
        store,
        settings,
        openrouter=openrouter,
    )
    on_demand = (
        native_compaction
        and wire_route == "openai"
        and endpoint != CODEX_BASE_URL.rstrip("/")
        and not settings.has_body_overrides(("input",))
    )
    # Normalize only for media policy; other endpoint identities and feature gates stay unchanged.
    url = urlsplit(endpoint)
    media_endpoint = url._replace(netloc=url.netloc.lower().removesuffix(":443")).geturl()
    client_video = route_key == "openai" and media_endpoint == OPENAI_BASE_URL_DEFAULT
    include = settings.effective_body_field("include", settings.include)
    native_video = (
        client_video
        and not settings.has_body_overrides(_VIDEO_BODY_OVERRIDES)
        and settings.effective_body_field("tool_choice") in (None, "auto")
        and (include is None or (isinstance(include, list | tuple) and all(isinstance(item, str) for item in include)))
    )
    capabilities = Capabilities(
        structured_output="native",
        omitted_media=(
            frozenset({"video"})
            if not native_video and media_endpoint in _OFFICIAL_RESPONSES_ENDPOINTS
            else frozenset()
        ),
        native_client_video=native_video,
        media_protocol="responses",
        media_model_id=sent_model_id,
        media_learning=settings.pins_media_route(sent_model_id),
        url_media=frozenset({"file", "image"}),
        live_screen=supports_live_image(identity, settings),
        native_tool_search=openai_native_tool_search_supported(wire_route, fixed_model_id, base_url=base_url),
        native_compaction=native_compaction,
        native_compaction_on_demand=on_demand,
        native_compaction_trigger_optional=True,
        authored_native_compaction=bool(settings.effective_body_field("context_management")),
        explicitly_stored_continuation=store is not None and store is not False,
        provider_default_sampling=_provider_default_sampling(sent_model_id or model_id),
        replay_reset_scope=reset_scope,
        prompt_cache=configured_prompt_cache_policy(model_config),
    )
    wire = ResponsesWire(
        route=wire_route,
        store=store,
        explicit_breakpoint=wire_route == "openai" and _supports_explicit_breakpoint(fixed_model_id, endpoint),
        default_instructions=settings.default_instructions or runtime.codex_default_instructions,
        reset_scope=reset_scope,
        client_video=native_video,
        media_fallback_prompt=runtime.media_fallback_prompt,
    )
    http_client = runtime.http_client
    options = _client_options(settings, base_url=base_url)
    client_auth = None
    if codex_auth is not None:
        clients, client_auth = _codex_clients(
            settings,
            options,
            http_client,
            provider=identity.provider,
            resolve=codex_auth,
        )
    else:
        clients = SDKClients(
            _keyed_client_factory(
                route_key,
                settings,
                api_key=_configured_key(route_key, model_config, runtime),
                options=options,
                provider=identity.provider,
                runtime=runtime,
            ),
        )
    if openrouter:
        recover = partial(recover_sticky_replay, wire, settings)
        capabilities = replace(capabilities, sticky_replay_recovery=recover)
    return ResponsesAdapter(
        identity=identity,
        capabilities=capabilities,
        wire=wire,
        settings=settings,
        clients=clients,
        codex_auth=codex_auth,
        client_auth=client_auth,
    )


def _responses_route(model_config: ModelConfig, runtime_paths: RuntimePaths) -> _ResponsesRoute | None:
    """Return the Responses route that serves one OpenAI-family model, or None when Chat Completions serves it.

    ``provider: openai`` uses Responses when ``api: responses`` is set, or when ``api`` is unset and the
    configured model and endpoint support native tool search. ``provider: openrouter`` always requires explicit opt-in.
    """
    route_key = provider_route(model_config.provider)
    if route_key == "codex":
        return "codex"
    if route_key == "openrouter":
        return "openrouter" if model_config.api == "responses" else None
    if route_key != "openai":
        return None
    if model_config.api == "responses":
        return "openai"
    if model_config.api is not None:
        return None
    extra_kwargs = model_config.extra_kwargs or {}
    base_url = _route_base_url("openai", extra_kwargs.get("client_params"), extra_kwargs.get("base_url"), runtime_paths)
    return "openai" if openai_native_tool_search_supported("openai", model_config.id, base_url=base_url) else None


def accepted_extra_kwargs(model_config: ModelConfig, runtime_paths: RuntimePaths) -> frozenset[str]:
    """Return the ``extra_kwargs`` keys the route that serves one OpenAI-family model accepts."""
    if (responses_route := _responses_route(model_config, runtime_paths)) is not None:
        return settings_keys(ResponsesSettings, _RESPONSES_ACCEPTED[responses_route])
    return settings_keys(ChatSettings, _CHAT_ROUTES[provider_route(model_config.provider)].accepted)


def supports_tool_free_requests(model_config: ModelConfig, paths: RuntimePaths) -> bool:
    """Tell whether a configured OpenAI-family route can disable its hosted tools without dispatching a request."""
    route = provider_route(model_config.provider)
    extra_kwargs = model_config.extra_kwargs or {}
    responses_route = _responses_route(model_config, paths)
    if responses_route == "codex":
        return True
    endpoint = _route_base_url(route, extra_kwargs.get("client_params"), extra_kwargs.get("base_url"), paths)
    openrouter = is_openrouter_endpoint(route, endpoint)
    if responses_route is not None:
        # Responses tool declarations have an explicit off switch; OpenRouter can also opt into implicit search.
        if not openrouter:
            return True
        settings = settings_from_extra_kwargs(
            ResponsesSettings,
            extra_kwargs,
            provider=model_config.provider,
            accepted=_RESPONSES_ACCEPTED[responses_route],
        )
        params = {**settings.request_fields(), **(settings.request_params or {})}
        return native_tool_kind(params, model_config.id, openrouter=True) is None
    chat = settings_from_extra_kwargs(
        ChatSettings,
        extra_kwargs,
        provider=model_config.provider,
        accepted=_CHAT_ROUTES[route].accepted,
    )
    return configured_chat_native_tool_kind(model_config.id, chat, route=route, openrouter=openrouter) is None


def build_provider(model_config: ModelConfig, runtime: ProviderRuntime) -> ChatAdapter | ResponsesAdapter:
    """Return the adapter for one OpenAI-family model config, without the pipeline wrappers.

    The SDK loads here, with the model, so the model's first request does not import it.
    Raises ``ValueError`` for providers outside the family and for ``extra_kwargs`` the route does not accept.
    """
    route_key = provider_route(model_config.provider)
    if route_key not in OPENAI_FAMILY_PROVIDERS:
        msg = f"Provider {model_config.provider!r} is not an OpenAI-family provider"
        raise ValueError(msg)
    if (responses_route := _responses_route(model_config, runtime.runtime_paths)) is not None:
        return _build_responses(responses_route, model_config, runtime)
    return _build_chat(route_key, model_config, runtime)
