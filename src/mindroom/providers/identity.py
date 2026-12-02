"""The identity of a configured model, read from its config alone.

Every provider builder takes its ``ModelIdentity`` from ``model_identity``, and pricing and budgets read the same rule
without building a provider, so learning a model's identity creates no SDK client or cloud session.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.credentials.environment import get_secret_from_env
from mindroom.llm.provider import ModelIdentity
from mindroom.llm.request_identity import v2_digest
from mindroom.model_defaults import ANTHROPIC_BASE_URL_DEFAULT, CODEX_GPT_ALIAS, CODEX_GPT_ENDPOINT
from mindroom.providers.names import ENDPOINT_VARIABLES, ROUTE_PROVIDERS, provider_route

if TYPE_CHECKING:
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
    runtime_endpoint = None
    if variable := ENDPOINT_VARIABLES.get(route):
        extra = model.extra_kwargs or {}
        client = extra.get("client_params") or {}
        if route == "anthropic":
            overridden = "base_url" in extra or "base_url" in client
        elif route == "vertexai_claude":
            overridden = "base_url" in extra
        else:
            overridden = bool(extra.get("base_url") or client.get("base_url"))
        if not overridden:
            # Anthropic is the only prewarm route with an env-resolved endpoint. On a hit, use
            # the built adapter's endpoint in case the file changed after the adapter read it.
            runtime_endpoint = (built_endpoint if route == "anthropic" else None) or get_secret_from_env(
                variable,
                runtime_paths=runtime_paths,
            )
            if route == "anthropic":
                runtime_endpoint = (runtime_endpoint or ANTHROPIC_BASE_URL_DEFAULT).rstrip("/")
    return (
        state_root,
        entity,
        session,
        model_identity(model),
        v2_digest((model.model_dump(mode="json", fallback=str), runtime_endpoint)),
    )


__all__ = ["model_identity", "session_warm_key"]
