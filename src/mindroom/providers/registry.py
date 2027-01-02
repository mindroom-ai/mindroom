"""Build the provider a configured model answers with: its family's adapter inside the request pipeline.

A key the dashboard saved for the model (``model:<name>``) beats the configured key, which beats the provider's
shared key; Codex gets the configured default instructions; and every request goes through the model's idle
limit, the media fallback prompt, and the request log, then through its fallback chain when it has one.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from enum import Enum
from functools import cache, partial
from typing import TYPE_CHECKING, Any, Final, TypedDict, cast, get_args

from mindroom.ai_policy import (
    check_tags_allowed,
    current_ai_policy_scope,
    payload_logging_opted_out,
    rebind_ai_policy_scope,
    refresh_active_ai_policy_scope,
    require_memory_llm_allowed,
    retained_model_tags,
)
from mindroom.background_tasks import run_blocking_until_complete, run_coroutine_until_complete
from mindroom.config.models import (
    fallback_references,
    split_model_reference,
    unsupported_level_message,
)
from mindroom.llm.errors import AuthenticationFailed, ModelStageError, ProviderError
from mindroom.llm.provider import ModelRequest
from mindroom.llm.request_context import bind_request_headers, current_llm_request_log_context
from mindroom.logging_config import get_logger
from mindroom.providers.anthropic.settings import ACCEPTED_KEYS as CLAUDE_ACCEPTED_KEYS
from mindroom.providers.anthropic.settings import ENDPOINT_VARIABLES as CLAUDE_ENDPOINT_VARIABLES
from mindroom.providers.anthropic.settings import ClaudeRouteKind
from mindroom.providers.claude_code.settings import ClaudeCodeSettings, ClaudeCodeTarget, configured_profile
from mindroom.providers.credentials import (
    api_key_env_reference,
    model_with_dashboard_key,
    resolve_api_key_reference,
)
from mindroom.providers.extra_kwargs import reject_unsupported_extra_kwargs, settings_from_extra_kwargs, settings_keys
from mindroom.providers.gemini.settings import GeminiSettings
from mindroom.providers.github_copilot.settings import GitHubCopilotSettings
from mindroom.providers.identity import model_identity
from mindroom.providers.names import provider_route
from mindroom.providers.ollama.settings import OllamaSettings
from mindroom.providers.openai.build import ENDPOINT_VARIABLES as OPENAI_ENDPOINT_VARIABLES
from mindroom.providers.openai.build import (
    OPENAI_FAMILY_PROVIDERS,
    ProviderRuntime,
    check_extra_kwargs_values,
    configured_openai_local_tokenizer,
)
from mindroom.providers.openai.build import accepted_extra_kwargs as openai_accepted_extra_kwargs
from mindroom.providers.openai.build import build_provider as build_openai_provider
from mindroom.providers.openai.build import supports_tool_free_requests as openai_supports_tool_free_requests
from mindroom.providers.openai.chat import ChatAdapter
from mindroom.providers.openai.codex_auth import (
    SHARED_CODEX_COOLDOWN_SCOPE,
    is_user_scoped_codex_model,
    user_codex_cooldown_scope,
    user_codex_usage_scope,
    uses_dashboard_shared_codex,
)
from mindroom.providers.openai.responses import ResponsesAdapter
from mindroom.providers.pipeline.compose import wrap_provider
from mindroom.providers.pipeline.connectivity import connectivity_retry_stream
from mindroom.providers.pipeline.fallback import ChainModel, fallback_stream
from mindroom.providers.pipeline.request_log import RequestLog, logged_stream
from mindroom.providers.pipeline.retry import retrying_stream
from mindroom.providers.pipeline.wrapped import RequestProjection, WrappedProvider
from mindroom.providers.reasoning import apply_reasoning_level
from mindroom.providers.synthetic_adapter import SyntheticSettings
from mindroom.providers.synthetic_adapter import build_provider as build_synthetic_provider
from mindroom.requester_identity import canonical_human_requester_id
from mindroom.token_counting.families import counter_for_model
from mindroom.tool_system.context_scope import current_budget_monitor, current_requester_id
from mindroom.tool_system.plugins import model_stage_binding
from mindroom.tool_system.runtime_context import current_execution_identity, live_runtime_config, logging_runtime_config

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Mapping, Sequence

    from mindroom.ai_policy import AIPolicyError, AIPolicyScope
    from mindroom.budgets.monitor import BudgetMonitor
    from mindroom.config.ai_policy import AIPurpose
    from mindroom.config.main import Config
    from mindroom.config.models import DebugConfig, ModelConfig
    from mindroom.constants import RuntimePaths
    from mindroom.llm.provider import ModelIdentity, ModelProvider, StreamEvent, TokenCounter
    from mindroom.providers.pipeline.fallback import FallbackEligibility
    from mindroom.providers.pipeline.wrapped import ModelStage
    from mindroom.tool_system.plugins import StageBinding
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = [
    "abuild_composer_model_provider",
    "abuild_model_provider",
    "build_model_provider",
    "build_single_model_provider",
    "check_extra_kwargs",
    "configured_model",
    "fallback_eligibility",
    "model_cooldown_key",
    "model_token_counter",
    "open_extraction_provider",
    "supports_tool_free_requests",
]

logger = get_logger(__name__)

_CLAUDE_PROVIDERS = frozenset(get_args(ClaudeRouteKind.__value__))
_COUNTER_FAMILIES = dict.fromkeys(_CLAUDE_PROVIDERS | {"claude_code"}, "claude") | {"google": "gemini"}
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


def _model_config(config: Config, model_name: str) -> ModelConfig:
    if (model := config.models.get(model_name)) is not None:
        return model
    if (msg := unsupported_level_message(config.models, model_name)) is None:
        msg = f"Unknown model: {model_name}. Available models: {', '.join(sorted(config.models))}"
    raise ValueError(msg)


def configured_model(config: Config, runtime_paths: RuntimePaths, model_name: str) -> ModelConfig:
    """Return the model configured as ``model_name``, with its reasoning level and the dashboard's key applied.

    A key written as ``${NAME}`` becomes that runtime env variable's value, and stays as written when it is unset.
    """
    model_config = model_with_dashboard_key(model_name, _model_config(config, model_name), runtime_paths)
    return resolve_api_key_reference(apply_reasoning_level(model_config), runtime_paths)


def supports_tool_free_requests(model: ModelConfig, paths: RuntimePaths) -> bool:
    """Check local configuration for routes that cannot honor ``tool_choice="none"``."""
    route = provider_route(model.provider)
    if route in OPENAI_FAMILY_PROVIDERS:
        return openai_supports_tool_free_requests(model, paths)
    if route == "google":
        settings = settings_from_extra_kwargs(GeminiSettings, model.extra_kwargs or {}, provider=model.provider)
        generation = settings.resolved_generation_config()
        cached = settings.cached_content if settings.cached_content is not None else generation.get("cached_content")
        return not (cached or generation.get("cachedContent") or settings.effective_http_extra_body())
    return True


def _build_adapter(  # noqa: PLR0911 - one dispatch branch per provider family
    model_config: ModelConfig,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    execution_identity: ToolExecutionIdentity | None,
    codex_requester_id: str | None,
    credentials_resolved: bool = False,
) -> ModelProvider:
    """Return the bare adapter of the family that serves ``model_config.provider``."""
    provider = provider_route(model_config.provider)
    if provider in OPENAI_FAMILY_PROVIDERS:
        runtime = ProviderRuntime(
            runtime_paths=runtime_paths,
            execution_identity=execution_identity,
            codex_default_instructions=config.get_prompt("CODEX_DEFAULT_INSTRUCTIONS"),
            media_fallback_prompt=config.get_prompt("INLINE_MEDIA_FALLBACK_PROMPT"),
            codex_requester_id=codex_requester_id,
            credentials_resolved=credentials_resolved,
        )
        return build_openai_provider(model_config, runtime)
    if provider in _CLAUDE_PROVIDERS:
        from mindroom.providers.anthropic.messages import (  # noqa: PLC0415 - keep the anthropic SDK out of import time
            build_provider as build_claude_provider,
        )

        return build_claude_provider(model_config, runtime_paths, credentials_resolved=credentials_resolved)
    if provider == "google":
        from mindroom.providers.gemini.adapter import (  # noqa: PLC0415 - keep the google-genai SDK out of import time
            build_provider as build_gemini_provider,
        )

        return build_gemini_provider(model_config, runtime_paths)
    if provider == "ollama":
        from mindroom.providers.ollama.adapter import (  # noqa: PLC0415 - keep the ollama SDK out of import time
            build_provider as build_ollama_provider,
        )

        return build_ollama_provider(model_config, runtime_paths, credentials_resolved=credentials_resolved)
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
        return build_synthetic_provider(model_config)
    msg = f"Unsupported AI provider: {model_config.provider}"
    raise ValueError(msg)


@asynccontextmanager
async def open_extraction_provider(
    model: ModelConfig,
    config: Config,
    runtime_paths: RuntimePaths,
) -> AsyncIterator[ModelProvider]:
    """Open a memory route with per-attempt policy and accounting, without chat fallback or deadlines."""

    def check_policy() -> None:
        require_memory_llm_allowed(config, live=live_runtime_config())

    def guard(inner: ModelProvider, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        async def on_send(body: Mapping[str, Any]) -> None:
            await request.on_send(body)
            # Adapters can await body preparation and client acquisition after stream admission.
            check_policy()

        check_policy()
        return logged_stream(inner, replace(request, on_send=on_send), log=log)

    log = RequestLog(
        model_name="memory.llm",
        configured_provider=model.provider,
        debug_config=lambda: None,
        storage_root=runtime_paths.storage_root,
    )
    check_policy()
    # Headless request headers belong to the agent's chat route, not this separately configured destination.
    with bind_request_headers(None):
        adapter = await run_blocking_until_complete(
            partial(
                _build_adapter,
                model,
                config,
                runtime_paths,
                execution_identity=None,
                codex_requester_id=None,
                credentials_resolved=True,
            ),
        )
        try:
            if isinstance(adapter, ChatAdapter):
                # Existing compatible memory endpoints need JSON object mode, not necessarily JSON Schema mode.
                adapter = replace(adapter, capabilities=replace(adapter.capabilities, structured_output="json_mode"))
            provider = WrappedProvider(adapter, guard)
            if model.provider in {"openai", "openrouter", "anthropic"}:
                provider = WrappedProvider(provider, partial(retrying_stream, wire_retries=2))
            yield provider
        finally:
            if (close := getattr(adapter, "aclose", None)) is not None:
                await run_coroutine_until_complete(close())


def _unset_key_stage(inner: ModelProvider, _request: ModelRequest, *, variable: str) -> AsyncIterator[StreamEvent]:
    """Fail a request of a model whose key references an unset variable, so the reference is never sent as a key."""
    msg = f"{variable} not set. This model's api_key reads the {variable} environment variable."
    raise AuthenticationFailed(msg, provider=inner.identity.provider, status_code=401)


def _model_denial(
    config: Config,
    model_name: str,
    purpose: AIPurpose,
    *,
    site: str,
    consequence: str = "refused",
    live: Config | None = None,
) -> AIPolicyError | None:
    return check_tags_allowed(
        (live or config).ai_policy,
        purpose=purpose,
        destination=f"models.{model_name}",
        tags=retained_model_tags(config, live or config, model_name),
        site=site,
        consequence=consequence,
    )


def _check_model_policy(
    config: Config,
    model_name: str,
    purpose: AIPurpose,
    bound_scope: AIPolicyScope | None,
) -> None:
    live = live_runtime_config() or config
    with rebind_ai_policy_scope(bound_scope), refresh_active_ai_policy_scope(live):
        if denial := _model_denial(config, model_name, purpose, site="model_provider", live=live):
            raise denial


def _policy_guard_stage(
    check_policy: Callable[[], None],
) -> Callable[[ModelProvider, ModelRequest], AsyncIterator[StreamEvent]]:
    """Refuse a request under the model's live policy and bound scope."""

    def guard(inner: ModelProvider, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        check_policy()
        return inner.stream(request)

    return guard


def build_model_provider(
    config: Config,
    runtime_paths: RuntimePaths,
    model_name: str = "default",
    *,
    execution_identity: ToolExecutionIdentity | None = None,
    purpose: AIPurpose = "chat",
) -> ModelProvider:
    """Build a configured provider with its full request pipeline and configured fallbacks.

    ``execution_identity`` scopes Codex and Kimi sessions and Claude Code and GitHub Copilot processes.
    Raises ``ValueError`` for an unknown model, unsupported provider, or unsupported provider settings.
    """
    return _build_model_provider(
        config,
        runtime_paths,
        model_name,
        execution_identity=execution_identity,
        purpose=purpose,
    )


def build_single_model_provider(
    config: Config,
    runtime_paths: RuntimePaths,
    model_name: str = "default",
    *,
    execution_identity: ToolExecutionIdentity | None = None,
    purpose: AIPurpose = "chat",
) -> ModelProvider:
    """Build one configured route with its standard pipeline, without attaching model fallbacks."""
    return _build_model_provider(
        config,
        runtime_paths,
        model_name,
        execution_identity=execution_identity,
        purpose=purpose,
        fallback_models=(),
    )


def _build_composer_model_provider(
    config: Config,
    runtime_paths: RuntimePaths,
    model_name: str,
    *,
    execution_identity: ToolExecutionIdentity,
    budget_monitor: BudgetMonitor | None,
    fallback_models: Sequence[str],
) -> ModelProvider:
    """Build a composer provider using its filtered fallback chain and the requester's detached budget monitor."""
    return _build_model_provider(
        config,
        runtime_paths,
        model_name,
        execution_identity=execution_identity,
        purpose="chat",
        budget_monitor=budget_monitor,
        fallback_models=fallback_models,
    )


class _Unset(Enum):
    VALUE = "unset"


_UNSET: Final = _Unset.VALUE


class _ModelBuildKwargs(TypedDict, total=False):
    execution_identity: ToolExecutionIdentity | None
    purpose: AIPurpose


async def abuild_model_provider(
    config: Config,
    runtime_paths: RuntimePaths,
    model_name: str | _Unset = _UNSET,
    *,
    execution_identity: ToolExecutionIdentity | _Unset | None = _UNSET,
    purpose: AIPurpose | _Unset = _UNSET,
) -> ModelProvider:
    """Build a configured provider with its full request pipeline and configured fallbacks.

    ``execution_identity`` scopes Codex and Kimi sessions and Claude Code and GitHub Copilot processes.
    Raises ``ValueError`` for an unknown model, unsupported provider, or unsupported provider settings.
    """
    # Leave omitted arguments to the sync builder, including replacements of that public seam.
    kwargs: _ModelBuildKwargs = {}
    if execution_identity is not _UNSET:
        kwargs["execution_identity"] = execution_identity
    if purpose is not _UNSET:
        kwargs["purpose"] = purpose
    model_args = () if model_name is _UNSET else (model_name,)
    return await asyncio.to_thread(build_model_provider, config, runtime_paths, *model_args, **kwargs)


async def abuild_composer_model_provider(
    config: Config,
    runtime_paths: RuntimePaths,
    model_name: str,
    *,
    execution_identity: ToolExecutionIdentity,
    budget_monitor: BudgetMonitor | None,
    fallback_models: Sequence[str],
) -> ModelProvider:
    """Build a composer provider using its filtered fallback chain and the requester's detached budget monitor."""
    return await asyncio.to_thread(
        _build_composer_model_provider,
        config,
        runtime_paths,
        model_name=model_name,
        execution_identity=execution_identity,
        budget_monitor=budget_monitor,
        fallback_models=fallback_models,
    )


def _build_model_provider(
    config: Config,
    runtime_paths: RuntimePaths,
    model_name: str = "default",
    *,
    execution_identity: ToolExecutionIdentity | None = None,
    purpose: AIPurpose = "chat",
    budget_monitor: BudgetMonitor | None = None,
    fallback_models: Sequence[str] | None = None,
) -> ModelProvider:
    binding = model_stage_binding(config, runtime_paths)
    if config.model_stage != (binding[0][2] if binding else None):
        msg = "The configured model stage does not match the publication"
        raise ModelStageError(msg)
    bound_scope = current_ai_policy_scope()
    provider = _build_single_provider(
        config,
        runtime_paths,
        model_name,
        execution_identity=execution_identity,
        purpose=purpose,
        bound_scope=bound_scope,
        binding=binding,
    )
    chain = _fallback_chain(
        config,
        runtime_paths,
        model_name,
        execution_identity=execution_identity,
        purpose=purpose,
        references=fallback_models,
        binding=binding,
    )
    if chain:
        stage = partial(
            fallback_stream,
            model_name=model_name,
            chain=chain,
            cooldown_key=model_cooldown_key(
                config,
                model_name,
                runtime_paths=runtime_paths,
                execution_identity=execution_identity,
            ),
            connection=config.models[model_name].codex_connection,
            allow_fallback=fallback_eligibility(
                config,
                runtime_paths,
                execution_identity=execution_identity,
                purpose=purpose,
                budget_monitor=budget_monitor,
            ),
        )
        # Cooldown can put a fallback first; require primary authorization before every chain entry.
        policy_guard = _policy_guard_stage(partial(_check_model_policy, config, model_name, purpose, bound_scope))
        provider = WrappedProvider(WrappedProvider(provider, stage), policy_guard)
    return WrappedProvider(provider, partial(connectivity_retry_stream, runtime_paths=runtime_paths))


def fallback_eligibility(
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    execution_identity: ToolExecutionIdentity | None = None,
    purpose: AIPurpose = "chat",
    budget_monitor: BudgetMonitor | None = None,
) -> FallbackEligibility:
    """Bind the requester and policy scope, checking current policy and budget spend at each candidate attempt."""
    bound_scope = current_ai_policy_scope()
    requester = execution_identity.requester_id if execution_identity is not None else None

    def allowed(candidate: str) -> bool:
        live = live_runtime_config() or config
        with rebind_ai_policy_scope(bound_scope), refresh_active_ai_policy_scope(live):
            if _model_denial(
                config,
                candidate,
                purpose,
                site="model_fallback",
                consequence="excluded_fallback",
                live=live,
            ):
                return False
        if live.budgets is None:
            return True
        from mindroom.budgets.monitor import budget_allows_model_fallback  # noqa: PLC0415

        return budget_allows_model_fallback(
            config,
            live,
            runtime_paths,
            budget_monitor or current_budget_monitor(),
            requester if requester is not None else current_requester_id(),
            candidate,
        )

    return allowed


def _codex_owner(config: Config, paths: RuntimePaths, identity: ToolExecutionIdentity | None) -> str | None:
    return canonical_human_requester_id(identity.requester_id, config, paths) if identity is not None else None


def model_cooldown_key(
    config: Config,
    model_name: str,
    *,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity | None = None,
) -> str:
    """Return the route key, partitioned by subscription target and allowance policy where applicable."""
    base_name = split_model_reference(model_name)[0]
    model = config.models[base_name]
    key = f"{base_name}:{model.provider}:{model.id}:{model.host or ''}"
    if is_user_scoped_codex_model(model):
        if model.requires_included_usage:
            key += ":included-usage-only"
        owner = _codex_owner(config, runtime_paths, execution_identity)
        key += user_codex_cooldown_scope(owner, model.codex_connection)
    elif uses_dashboard_shared_codex(model):
        key += SHARED_CODEX_COOLDOWN_SCOPE
    elif provider_route(model.provider) == "claude_code":
        key += f":{ClaudeCodeTarget.resolve(model.extra_kwargs).scope_key}"
    return key


def _fallback_chain(
    config: Config,
    runtime_paths: RuntimePaths,
    model_name: str,
    *,
    execution_identity: ToolExecutionIdentity | None = None,
    purpose: AIPurpose = "chat",
    references: Sequence[str] | None = None,
    binding: StageBinding | None,
) -> tuple[ChainModel, ...]:
    """Return the models ``model_name`` falls back to, in configured order, each built only when first tried.

    A fallback runs at the reasoning level of a ``name@level`` reference when it offers that level, else at its default.
    """
    bound_scope = current_ai_policy_scope()
    chain: list[ChainModel] = []
    for reference in fallback_references(config.models, model_name) if references is None else references:
        candidate = config.models[reference]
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
                bound_scope=bound_scope,
                binding=binding,
            ),
        )
        chain.append(
            ChainModel(
                reference,
                candidate.context_window,
                build,
                cooldown_key=model_cooldown_key(
                    config,
                    reference,
                    runtime_paths=runtime_paths,
                    execution_identity=execution_identity,
                ),
                connection=candidate.codex_connection,
            ),
        )
    return tuple(chain)


def _stage(binding: StageBinding, name: str, identity: ModelIdentity) -> ModelStage | None:
    msg = f"Selected model stage {binding[0][2]} could not bind a stage"
    try:
        result = binding[1](split_model_reference(name)[0], identity.provider, identity)
    except (Exception, SystemExit):
        raise ModelStageError(msg) from None
    if result is None:
        return None
    if isinstance(result, tuple) and len(result) == 2:
        stream, projection = result
        valid = isinstance(projection, RequestProjection) and callable(projection.rewrite)
        inputs = getattr(projection, "inputs", None)
        if valid and callable(stream) and (inputs is None or callable(inputs)):

            def project[**P, T](callback: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
                try:
                    return callback(*args, **kwargs)
                except (ModelStageError, ProviderError):
                    raise
                except Exception as error:
                    logger.warning("Stage projection failed", stage=binding[0][2], error_type=type(error).__name__)
                    detail = f"Selected model stage {binding[0][2]} could not project the request"
                    raise ModelStageError(detail) from None

            def rewrite(inner: ModelProvider, request: ModelRequest) -> ModelRequest:
                projected = project(projection.rewrite, inner, request)
                if not isinstance(projected, ModelRequest):
                    detail = (
                        f"Selected model stage {binding[0][2]} could not project the request: expected ModelRequest"
                    )
                    raise ModelStageError(detail)
                return projected

            checked_inputs = partial(project, inputs) if inputs is not None else None
            return stream, RequestProjection(rewrite, checked_inputs)
    raise ModelStageError(msg)


def _guard_stage(
    config: Config,
    paths: RuntimePaths,
    binding: StageBinding | None,
    check_policy: Callable[[], None],
) -> Callable[[ModelProvider, ModelRequest], AsyncIterator[StreamEvent]]:
    def check_publication() -> None:
        current = model_stage_binding(config, paths)
        if (current[0] if current else None) != (binding[0] if binding else None):
            msg = "The model stage publication changed; rebuild the model provider"
            raise ModelStageError(msg)

    def check_admission() -> None:
        check_policy()
        check_publication()

    def guard(inner: ModelProvider, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        async def on_send(body: Mapping[str, Any]) -> None:
            await request.on_send(body)
            check_publication()

        check_admission()
        # Video exchanges have multiple model POSTs beneath one logical send.
        check_dispatch = check_admission if inner.capabilities.native_client_video else check_publication
        return inner.stream(replace(request, on_send=on_send, check_dispatch=check_dispatch))

    return guard


def _debug_config(
    config: Config,
    execution_identity: ToolExecutionIdentity | None,
    bound_scope: AIPolicyScope | None,
) -> DebugConfig | None:
    live = logging_runtime_config() or config
    if not live.debug.log_llm_requests:
        return None
    identity = execution_identity or current_execution_identity()
    attributed = (
        current_llm_request_log_context().get("agent_id") if identity is None or not identity.agent_name else None
    )
    name = (identity.agent_name if identity else None) or (attributed if isinstance(attributed, str) else None)
    return None if payload_logging_opted_out(config, live, name, bound=bound_scope) else live.debug


def _build_single_provider(
    config: Config,
    runtime_paths: RuntimePaths,
    model_name: str,
    *,
    execution_identity: ToolExecutionIdentity | None,
    purpose: AIPurpose,
    bound_scope: AIPolicyScope | None,
    binding: StageBinding | None,
    fallback: bool = False,
) -> ModelProvider:
    """Return the provider of the model configured as ``model_name`` alone, without its fallback chain."""
    check_policy = partial(_check_model_policy, config, model_name, purpose, bound_scope)
    check_policy()
    model_config = configured_model(config, runtime_paths, model_name)
    codex_owner = (
        _codex_owner(config, runtime_paths, execution_identity) if is_user_scoped_codex_model(model_config) else None
    )
    adapter = _build_adapter(
        model_config,
        config,
        runtime_paths,
        execution_identity=execution_identity,
        codex_requester_id=codex_owner,
    )
    model_stage = _stage(binding, model_name, adapter.identity) if binding else None
    if model_stage is not None and isinstance(adapter, ResponsesAdapter) and adapter.wire.store is None:
        adapter = replace(adapter, wire=replace(adapter.wire, store=False))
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
        debug_config=partial(_debug_config, config, execution_identity, bound_scope),
        storage_root=runtime_paths.storage_root,
        codex_usage_scope=user_codex_usage_scope(codex_owner, model_config.codex_connection) if codex_owner else None,
        claude_explicit_profile=(
            provider_route(model_config.provider) == "claude_code"
            and configured_profile(model_config.extra_kwargs) is not None
        ),
    )

    guard = _guard_stage(config, runtime_paths, binding, check_policy)
    provider = wrap_provider(
        WrappedProvider(adapter, guard),
        idle_timeout_seconds=_stream_idle_timeout_seconds(model_config, runtime_paths),
        media_fallback_prompt=config.get_prompt("INLINE_MEDIA_FALLBACK_PROMPT"),
        request_log=request_log,
        model_stage=model_stage,
    )
    return WrappedProvider(provider, _policy_guard_stage(check_policy))


def model_token_counter(config: Config, runtime_paths: RuntimePaths, model_name: str) -> TokenCounter:
    """Return the route's counter without building the adapter or looking up its credentials."""
    model = _model_config(config, model_name)
    identity = model_identity(model)
    route = provider_route(model.provider)
    local_encoder = configured_openai_local_tokenizer(model, identity.id, runtime_paths)
    return counter_for_model(identity, local_encoder=local_encoder, family=_COUNTER_FAMILIES.get(route))


def _sets_base_url(value: object) -> bool:
    """Return whether settings, at any depth, point the client at an explicit endpoint."""
    if not isinstance(value, dict):
        return False
    settings = cast("dict[str, Any]", value)
    return any((key == "base_url" and bool(item)) or _sets_base_url(item) for key, item in settings.items())


def _stream_idle_timeout_seconds(model_config: ModelConfig, runtime_paths: RuntimePaths) -> float | None:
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
    """Raise ``ValueError`` for unsupported keys or invalid wire controls in ``extra_kwargs``.

    Config load calls this before building any models, without loading provider SDKs.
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
    if provider in OPENAI_FAMILY_PROVIDERS:
        check_extra_kwargs_values(extra_kwargs)
    elif provider == "claude_code":
        configured_profile(extra_kwargs)
