"""The identity of a configured model, read from its config alone.

Every provider builder takes its ``ModelIdentity`` from ``model_identity``, and pricing and budgets read the same rule
without building a provider, so learning a model's identity creates no SDK client or cloud session.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mindroom.credentials.environment import get_secret_from_env
from mindroom.llm.provider import ModelIdentity
from mindroom.llm.request_identity import v2_digest
from mindroom.model_defaults import ANTHROPIC_BASE_URL_DEFAULT, CODEX_GPT_ALIAS, CODEX_GPT_ENDPOINT
from mindroom.providers.names import ENDPOINT_VARIABLES, ROUTE_PROVIDERS, provider_route

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from mindroom.config.models import ModelConfig
    from mindroom.constants import RuntimePaths
    from mindroom.llm.prompt_cache import SessionWarmKey

# The prefixes of model ids as the Kimi Code and Codex CLI configs and LLM plugins write them, which the endpoints
# do not take, and the Codex aliases of the slugs the Codex endpoint accepts.
_KIMI_MODEL_PREFIX = "kimi-code/"
_CODEX_MODEL_PREFIX = "openai-codex/"
_CODEX_MODEL_ALIASES = {CODEX_GPT_ALIAS: CODEX_GPT_ENDPOINT}


def model_identity(model_config: ModelConfig, *, endpoint: str | None = None) -> ModelIdentity:
    """Return the identity of the model ``model_config`` configures, whose requests reach ``endpoint``.

    Its provider is the route's name (``ROUTE_PROVIDERS``) and its id the one the route sends: Kimi and Codex drop a
    CLI-config prefix, and Codex resolves its aliases. A builder passes the endpoint it resolves; pricing needs none.
    """
    route = provider_route(model_config.provider)
    model_id = model_config.id
    if route == "kimi":
        model_id = model_id.strip().removeprefix(_KIMI_MODEL_PREFIX)
    elif route == "codex":
        model_id = model_id.strip().removeprefix(_CODEX_MODEL_PREFIX)
        model_id = _CODEX_MODEL_ALIASES.get(model_id, model_id)
    return ModelIdentity(id=model_id, provider=ROUTE_PROVIDERS[route], endpoint=endpoint)


def resolve_base_url(
    route: str,
    runtime_paths: RuntimePaths,
    *,
    base_url: str | None = None,
    client_params: Mapping[str, Any] | None = None,
) -> str | None:
    """Resolve the configured base URL, then the route's runtime override, before provider defaults."""
    # Vertex fills the top-level URL from the runtime even when a later client option overrides it.
    if route != "vertexai_claude":
        base_url = (client_params or {}).get("base_url") or base_url
    if base_url:
        return base_url
    variable = ENDPOINT_VARIABLES.get(route)
    return get_secret_from_env(variable, runtime_paths=runtime_paths) if variable else None


# Unknown provider params may change the routed account or the cached input. Only drop known output/transport knobs.
_NON_PARTITIONING_OPTIONS = frozenset(
    {
        "max_tokens",
        "max_completion_tokens",
        "max_output_tokens",
        "temperature",
        "top_p",
        "top_k",
        "stop",
        "stop_sequences",
        "timeout",
    },
)


def session_warm_key(
    state_root: Path,
    entity: str,
    session: str,
    model: ModelConfig,
    *,
    runtime_paths: RuntimePaths,
    built_endpoint: str | None = None,
) -> SessionWarmKey:
    """Partition warmth by store and effective route, without opening a provider or retaining raw options."""
    route = provider_route(model.provider)
    options = model.model_dump(mode="json", include={"host", "api", "api_key", "extra_kwargs"}, fallback=str)
    extra = options["extra_kwargs"] or {}
    options["extra_kwargs"] = {key: value for key, value in extra.items() if key not in _NON_PARTITIONING_OPTIONS}
    endpoint = (built_endpoint if route == "anthropic" else None) or resolve_base_url(
        route,
        runtime_paths,
        base_url=extra.get("base_url"),
        client_params=extra.get("client_params"),
    )
    if route == "anthropic":
        endpoint = (endpoint or ANTHROPIC_BASE_URL_DEFAULT).rstrip("/")
    reasoning = model.reasoning.default if model.reasoning is not None else None
    return state_root, entity, session, model_identity(model), v2_digest((options, endpoint, reasoning))


__all__ = ["model_identity", "resolve_base_url", "session_warm_key"]
