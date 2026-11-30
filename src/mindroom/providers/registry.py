"""Build the provider a configured model answers with: its family's adapter inside the request pipeline.

A key the dashboard saved for the model (``model:<name>``) beats the configured key, which beats the provider's
shared key; Codex gets the configured default instructions; and every request goes through the model's idle
limit, the media fallback prompt, and the request log, then through its fallback chain when it has one.
"""

from __future__ import annotations

from functools import cache, partial
from typing import TYPE_CHECKING, Any, cast, get_args

from mindroom.ai_policy import (
    check_tags_allowed,
    is_model_allowed,
    log_ai_policy_blocked,
    model_tags,
    require_model_allowed,
)
from mindroom.config.models import (
    fallback_order,
    split_model_reference,
    unsupported_level_message,
)
from mindroom.llm.errors import AuthenticationFailed
from mindroom.logging_config import get_logger
from mindroom.providers.anthropic.settings import ACCEPTED_KEYS as CLAUDE_ACCEPTED_KEYS
from mindroom.providers.anthropic.settings import ENDPOINT_VARIABLES as CLAUDE_ENDPOINT_VARIABLES
from mindroom.providers.anthropic.settings import ClaudeRouteKind
from mindroom.providers.claude_code.settings import ClaudeCodeSettings
from mindroom.providers.credentials import (
    api_key_env_reference,
    model_with_dashboard_key,
    resolve_api_key_reference,
)
from mindroom.providers.extra_kwargs import reject_unsupported_extra_kwargs, settings_keys
from mindroom.providers.gemini.settings import GeminiSettings
from mindroom.providers.github_copilot.settings import GitHubCopilotSettings
from mindroom.providers.identity import model_identity
from mindroom.providers.names import provider_route
from mindroom.providers.ollama.settings import OllamaSettings
from mindroom.providers.openai.build import ENDPOINT_VARIABLES as OPENAI_ENDPOINT_VARIABLES
from mindroom.providers.openai.build import OPENAI_FAMILY_PROVIDERS, ProviderRuntime
from mindroom.providers.openai.build import accepted_extra_kwargs as openai_accepted_extra_kwargs
from mindroom.providers.openai.build import build_provider as build_openai_provider
from mindroom.providers.pipeline.compose import wrap_provider
from mindroom.providers.pipeline.connectivity import connectivity_retry_stream
from mindroom.providers.pipeline.fallback import ChainModel, fallback_stream
from mindroom.providers.pipeline.request_log import RequestLog
from mindroom.providers.pipeline.wrapped import WrappedProvider
from mindroom.providers.reasoning import apply_reasoning_level
from mindroom.providers.synthetic_adapter import SyntheticSettings
from mindroom.providers.synthetic_adapter import build_provider as build_synthetic_provider
from mindroom.token_counting.families import counter_for_model
from mindroom.tool_system.context_scope import current_budget_monitor, current_requester_id

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from mindroom.config.ai_policy import AIPurpose
    from mindroom.config.main import Config
    from mindroom.config.models import ModelConfig
    from mindroom.constants import RuntimePaths
    from mindroom.llm.provider import ModelProvider, ModelRequest, StreamEvent, TokenCounter
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = [
    "build_model_provider",
    "check_extra_kwargs",
    "configured_model",
    "fallback_chain",
    "model_token_counter",
    "stream_idle_timeout_seconds",
]

logger = get_logger(__name__)

_CLAUDE_PROVIDERS = frozenset(get_args(ClaudeRouteKind.__value__))
# A hosted API that sends no stream event for this long has stalled.
_DEFAULT_STREAM_IDLE_TIMEOUT_SECONDS = 300.0
# Local servers can stay silent for minutes while a request queues or a model loads.
_LOCAL_STREAM_PROVIDERS = frozenset({"ollama", "llama_cpp"})
# The runtime env variable each route reads its endpoint from when its config sets none, as the builders declare it.
_ENDPOINT_VARIABLES: dict[str, str] = {**OPENAI_ENDPOINT_VARIABLES, **CLAUDE_ENDPOINT_VARIABLES}
# The ``extra_kwargs`` keys of each provider whose one settings type takes every key it declares.
_SETTINGS_KEYS = {
    "claude_code": settings_keys(ClaudeCodeSettings),
    "github_copilot": settings_keys(GitHubCopilotSettings),
    "google": settings_keys(GeminiSettings),
    "ollama": settings_keys(OllamaSettings),
    "synthetic": settings_keys(SyntheticSettings),
}


def configured_model(config: Config, runtime_paths: RuntimePaths, model_name: str) -> ModelConfig:
    """Return the model configured as ``model_name``, with its reasoning level and the dashboard's key applied.

    A key written as ``${NAME}`` becomes that runtime env variable's value, and stays as written when it is unset.
    """
    if model_name not in config.models:
        msg = unsupported_level_message(config.models, model_name)
        if msg is None:
            available = ", ".join(sorted(config.models))
            msg = f"Unknown model: {model_name}. Available models: {available}"
        raise ValueError(msg)
    model_config = model_with_dashboard_key(model_name, config.models[model_name], runtime_paths)
    return resolve_api_key_reference(apply_reasoning_level(model_config), runtime_paths)


def _build_adapter(  # noqa: PLR0911 - one dispatch branch per provider family
    model_config: ModelConfig,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    execution_identity: ToolExecutionIdentity | None,
) -> ModelProvider:
    """Return the bare adapter of the family that serves ``model_config.provider``."""
    provider = provider_route(model_config.provider)
    if provider in OPENAI_FAMILY_PROVIDERS:
        runtime = ProviderRuntime(
            runtime_paths=runtime_paths,
            execution_identity=execution_identity,
            codex_default_instructions=config.get_prompt("CODEX_DEFAULT_INSTRUCTIONS"),
        )
        return build_openai_provider(model_config, runtime)
    if provider in _CLAUDE_PROVIDERS:
        from mindroom.providers.anthropic.messages import (  # noqa: PLC0415 - keep the anthropic SDK out of import time
            build_provider as build_claude_provider,
        )

        return build_claude_provider(model_config, runtime_paths)
    if provider == "google":
        from mindroom.providers.gemini.adapter import (  # noqa: PLC0415 - keep the google-genai SDK out of import time
            build_provider as build_gemini_provider,
        )

        return build_gemini_provider(model_config, runtime_paths)
    if provider == "ollama":
        from mindroom.providers.ollama.adapter import (  # noqa: PLC0415 - keep the ollama SDK out of import time
            build_provider as build_ollama_provider,
        )

        return build_ollama_provider(model_config, runtime_paths)
    if provider == "claude_code":
        from mindroom.providers.claude_code.builder import (  # noqa: PLC0415 - loads only for a model that uses it
            build_provider as build_claude_code_provider,
        )

        return build_claude_code_provider(model_config, runtime_paths, execution_identity=execution_identity)
    if provider == "github_copilot":
        from mindroom.providers.github_copilot.builder import (  # noqa: PLC0415 - loads only for a model that uses it
            build_provider as build_github_copilot_provider,
        )

        return build_github_copilot_provider(model_config, runtime_paths, execution_identity=execution_identity)
    if provider == "synthetic":
        return build_synthetic_provider(model_config, runtime_paths)
    msg = f"Unsupported AI provider: {model_config.provider}"
    raise ValueError(msg)


def _unset_key_stage(inner: ModelProvider, _request: ModelRequest, *, variable: str) -> AsyncIterator[StreamEvent]:
    """Fail a request of a model whose key references an unset variable, so the reference is never sent as a key."""
    msg = f"{variable} not set. This model's api_key reads the {variable} environment variable."
    raise AuthenticationFailed(msg, provider=inner.identity.provider, status_code=401)


def _policy_gate_stage(
    inner: ModelProvider,
    request: ModelRequest,
    *,
    config: Config,
    model_name: str,
    purpose: AIPurpose,
) -> AsyncIterator[StreamEvent]:
    require_model_allowed(config.ai_policy, config.models, model_name, purpose=purpose)
    return inner.stream(request)


def build_model_provider(
    config: Config,
    runtime_paths: RuntimePaths,
    model_name: str = "default",
    *,
    execution_identity: ToolExecutionIdentity | None = None,
    purpose: AIPurpose = "chat",
) -> ModelProvider:
    """Return the provider for the model configured as ``model_name``, with the full request pipeline.

    ``execution_identity`` scopes Codex and Kimi prompt-cache and session keys, and Claude Code and GitHub Copilot
    processes.
    Raises ``ValueError`` for an unknown model name, an unsupported provider, or ``extra_kwargs`` its route
    does not accept. A model with ``fallbacks`` answers through its fallback chain (``fallback_chain``), whose
    providers are built on first use.
    """
    provider = _build_single_provider(
        config,
        runtime_paths,
        model_name,
        execution_identity=execution_identity,
        purpose=purpose,
    )
    chain = fallback_chain(config, runtime_paths, model_name, execution_identity=execution_identity, purpose=purpose)
    if chain:
        bound_requester = execution_identity.requester_id if execution_identity is not None else None

        def allow_fallback(candidate_ref: str) -> bool:
            policy = config.ai_policy
            if not is_model_allowed(policy, config.models, candidate_ref, purpose=purpose):
                destination = f"models.{candidate_ref}"
                if error := check_tags_allowed(
                    policy,
                    purpose=purpose,
                    destination=destination,
                    tags=model_tags(config.models, candidate_ref),
                ):
                    log_ai_policy_blocked(
                        site="model_fallback",
                        purpose=purpose,
                        destination=destination,
                        error=error,
                        consequence="excluded_fallback",
                    )
                return False
            return config.budgets is None or _budget_allows_fallback(
                config,
                runtime_paths,
                bound_requester,
                candidate_ref,
            )

        stage = partial(
            fallback_stream,
            model_name=model_name,
            chain=chain,
            cooldown_key=_cooldown_key(config, model_name),
            allow_fallback=allow_fallback,
        )
        provider = WrappedProvider(provider, stage)
    provider = WrappedProvider(provider, partial(connectivity_retry_stream, runtime_paths=runtime_paths))
    return WrappedProvider(provider, partial(_policy_gate_stage, config=config, model_name=model_name, purpose=purpose))


def _budget_allows_fallback(
    config: Config,
    runtime_paths: RuntimePaths,
    bound_requester: str | None,
    candidate_ref: str,
) -> bool:
    from mindroom.budgets.monitor import budget_model  # noqa: PLC0415

    requester_id = bound_requester if bound_requester is not None else current_requester_id()
    return (
        budget_model(config, runtime_paths, current_budget_monitor(), requester_id, candidate_ref, log_fallback=False)
        == candidate_ref
    )


def _cooldown_key(config: Config, model_name: str) -> str:
    """Return a pure in-memory route key for ``model_name`` with no I/O or credential reads."""
    base_name = split_model_reference(model_name)[0]
    model = config.models[base_name]
    return f"{base_name}:{model.provider}:{model.id}:{model.host or ''}"


def fallback_chain(
    config: Config,
    runtime_paths: RuntimePaths,
    model_name: str,
    *,
    execution_identity: ToolExecutionIdentity | None = None,
    purpose: AIPurpose = "chat",
) -> tuple[ChainModel, ...]:
    """Return the models ``model_name`` falls back to, in ``fallback_order``, each built only when first tried.

    A fallback runs at the reasoning level of a ``name@level`` reference when it offers that level, else at its default.
    """
    name, level = split_model_reference(model_name)
    chain: list[ChainModel] = []
    for fallback in fallback_order(config.models, name):
        reference = f"{fallback}@{level}" if level is not None and f"{fallback}@{level}" in config.models else fallback
        # Built once per chain, on its first failover, and logged at debug since that happens per request.
        build = cache(
            partial(
                _build_single_provider,
                config,
                runtime_paths,
                reference,
                execution_identity=execution_identity,
                fallback=True,
                purpose=purpose,
            ),
        )
        chain.append(
            ChainModel(
                reference,
                config.models[fallback].context_window,
                build,
                cooldown_key=_cooldown_key(config, fallback),
            ),
        )
    return tuple(chain)


def _build_single_provider(
    config: Config,
    runtime_paths: RuntimePaths,
    model_name: str,
    *,
    execution_identity: ToolExecutionIdentity | None,
    fallback: bool = False,
    purpose: AIPurpose = "chat",
    enforce_policy: bool = True,
) -> ModelProvider:
    """Return the provider of the model configured as ``model_name`` alone, without its fallback chain."""
    if enforce_policy:
        require_model_allowed(config.ai_policy, config.models, model_name, purpose=purpose)
    model_config = configured_model(config, runtime_paths, model_name)
    adapter = _build_adapter(model_config, config, runtime_paths, execution_identity=execution_identity)
    # A reference ``configured_model`` left in place has no value, so it must not be sent as the key.
    if variable := api_key_env_reference(model_config):
        adapter = WrappedProvider(adapter, partial(_unset_key_stage, variable=variable))
    (logger.debug if fallback else logger.info)(
        "Using AI model",
        model=model_name,
        provider=model_config.provider,
        configured_id=model_config.id,
        effective_id=adapter.identity.id,
    )
    request_log = RequestLog(
        model_name=model_name,
        configured_provider=model_config.provider,
        debug=config.debug,
        storage_root=runtime_paths.storage_root,
    )
    provider = wrap_provider(
        adapter,
        idle_timeout_seconds=stream_idle_timeout_seconds(model_config, runtime_paths),
        media_fallback_prompt=config.get_prompt("INLINE_MEDIA_FALLBACK_PROMPT"),
        request_log=request_log,
    )
    if fallback:
        return WrappedProvider(
            provider,
            partial(_policy_gate_stage, config=config, model_name=model_name, purpose=purpose),
        )
    return provider


def model_token_counter(
    config: Config,
    runtime_paths: RuntimePaths,
    model_name: str,
    *,
    execution_identity: ToolExecutionIdentity | None = None,
) -> TokenCounter:
    """Return how the model configured as ``model_name`` counts tokens."""
    model = config.models.get(model_name)
    if model is not None:
        route = provider_route(model.provider)
        if route in {"bedrock_claude", "vertexai_claude", "claude_code", "google", "github_copilot"}:
            # These adapters can load cloud credentials or install SDKs while building; their counters don't need either.
            family = {"google": "gemini", "github_copilot": None}.get(route, "claude")
            return counter_for_model(model_identity(model), family=family)
    return _build_single_provider(
        config,
        runtime_paths,
        model_name,
        execution_identity=execution_identity,
        enforce_policy=False,
    ).token_counter


def _sets_base_url(value: object) -> bool:
    """Return whether settings, at any depth, point the client at an explicit endpoint."""
    if not isinstance(value, dict):
        return False
    settings = cast("dict[str, Any]", value)
    return any((key == "base_url" and bool(item)) or _sets_base_url(item) for key, item in settings.items())


def stream_idle_timeout_seconds(model_config: ModelConfig, runtime_paths: RuntimePaths) -> float | None:
    """Return the silence limit for one model's streamed requests, or None for no limit.

    Unset, hosted providers on their built-in endpoint get 300 s; local servers and configured endpoints, a
    ``base_url`` anywhere in ``extra_kwargs`` or the endpoint variable the model's route reads, get no limit; ``0``
    disables it.
    """
    if model_config.stream_idle_timeout_seconds is not None:
        return model_config.stream_idle_timeout_seconds or None
    provider = provider_route(model_config.provider)
    if provider in _LOCAL_STREAM_PROVIDERS or _sets_base_url(model_config.extra_kwargs):
        return None
    if (variable := _ENDPOINT_VARIABLES.get(provider)) and runtime_paths.first_env_value((variable,)):
        return None
    return _DEFAULT_STREAM_IDLE_TIMEOUT_SECONDS


def check_extra_kwargs(model_config: ModelConfig, runtime_paths: RuntimePaths) -> None:
    """Raise ``ValueError`` for an ``extra_kwargs`` key the route that serves ``model_config`` does not accept.

    Config load calls this so such a key fails before any model is built; it reads only the routes' key tables,
    so no provider SDK loads.
    """
    provider = provider_route(model_config.provider)
    if provider in OPENAI_FAMILY_PROVIDERS:
        allowed = openai_accepted_extra_kwargs(model_config, runtime_paths)
    elif provider in _CLAUDE_PROVIDERS:
        allowed = CLAUDE_ACCEPTED_KEYS[cast("ClaudeRouteKind", provider)]
    else:
        allowed = _SETTINGS_KEYS[provider]
    extra_kwargs = dict(model_config.extra_kwargs or {})
    # Each level writes the route's reasoning key, which the route must accept too.
    for level in model_config.reasoning.levels if model_config.reasoning else ():
        extra_kwargs.update(apply_reasoning_level(model_config.at_level(level)).extra_kwargs or {})
    reject_unsupported_extra_kwargs(extra_kwargs, allowed, provider=model_config.provider)
