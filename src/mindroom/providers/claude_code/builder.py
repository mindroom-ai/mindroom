"""Load Claude Code's optional SDK only when building a selected model."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.llm.provider import Capabilities
from mindroom.providers.claude_code.settings import ClaudeCodeSettings, ClaudeCodeTarget
from mindroom.providers.extra_kwargs import settings_from_extra_kwargs
from mindroom.providers.identity import model_identity
from mindroom.providers.prompt_cache_key import derive_session_routing_key
from mindroom.providers.prompt_cache_policy import configured_prompt_cache_policy
from mindroom.tool_system.dependencies import ensure_optional_deps, optional_dependency_environment

if TYPE_CHECKING:
    from mindroom.config.models import ModelConfig
    from mindroom.constants import RuntimePaths
    from mindroom.providers.claude_code.adapter import ClaudeCodeProvider
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity


__all__ = ["build_provider"]


def build_provider(
    model_config: ModelConfig,
    runtime_paths: RuntimePaths,
    *,
    execution_identity: ToolExecutionIdentity | None,
    auto_install: bool = True,
) -> ClaudeCodeProvider:
    """Build the Claude Code adapter, loading its SDK before the first request."""
    target = ClaudeCodeTarget.resolve(model_config.extra_kwargs)
    settings = settings_from_extra_kwargs(ClaudeCodeSettings, model_config.extra_kwargs, provider=model_config.provider)
    ensure_optional_deps(["claude-agent-sdk"], "claude_agent", runtime_paths, auto_install=auto_install)
    with optional_dependency_environment():
        from mindroom.providers.claude_code.adapter import ClaudeCodeProvider  # noqa: PLC0415 - optional SDK

    storage_root = runtime_paths.storage_root
    return ClaudeCodeProvider(
        identity=model_identity(model_config),
        capabilities=Capabilities(
            structured_output="json_mode",
            omitted_media=frozenset({"audio", "video", "file"}),
            provider_default_sampling=True,
            strict_tool_continuation=True,
            prompt_cache=configured_prompt_cache_policy(model_config),
        ),
        settings=settings,
        storage_root=storage_root,
        target=target,
        scope=None
        if execution_identity is None
        else derive_session_routing_key(execution_identity, storage_root=storage_root),
    )
