"""Build a selected GitHub Copilot model, loading its SDK only then."""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from mindroom.llm.provider import Capabilities
from mindroom.providers.credentials import own_api_key
from mindroom.providers.extra_kwargs import settings_from_extra_kwargs
from mindroom.providers.github_copilot.settings import GitHubCopilotSettings
from mindroom.providers.identity import model_identity
from mindroom.providers.prompt_cache_key import derive_session_routing_key
from mindroom.tool_system.dependencies import ensure_optional_deps, optional_dependency_environment

if TYPE_CHECKING:
    from mindroom.config.models import ModelConfig
    from mindroom.constants import RuntimePaths
    from mindroom.providers.github_copilot.adapter import GitHubCopilotProvider
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["build_provider"]

_VALUE_ENV = "COPILOT_GITHUB_TOKEN"
_FILE_ENV = f"{_VALUE_ENV}_FILE"


def _cli_path(authored: str | None, runtime_paths: RuntimePaths) -> str | None:
    path = authored or runtime_paths.env_value("COPILOT_CLI_PATH")
    if path is None:
        return None
    # The child starts in an empty directory. Resolve relative paths before it changes cwd.
    if "/" not in path and "\\" not in path:
        return str(Path(found).absolute()) if (found := shutil.which(path)) else path
    return str(Path(path).expanduser().absolute())


def _configured_token(runtime_paths: RuntimePaths) -> tuple[str | None, str | None]:
    """Return the resolved token or the name of a configured source that couldn't supply one."""
    try:
        if (configured := runtime_paths.first_env_value((_VALUE_ENV,))) is not None:
            return configured[0], None
    except (OSError, RuntimeError, ValueError):
        # Path expansion/resolution can fail before the runtime helper tries to read the file.
        return None, _FILE_ENV
    for name in (_FILE_ENV, _VALUE_ENV):
        if name in runtime_paths.process_env or name in runtime_paths.env_file_values:
            return None, name
    return None, None


def build_provider(
    model_config: ModelConfig,
    runtime_paths: RuntimePaths,
    *,
    execution_identity: ToolExecutionIdentity | None,
    auto_install: bool = True,
) -> GitHubCopilotProvider:
    """Load the optional SDK and bind the model's credential and session scope."""
    settings = settings_from_extra_kwargs(
        GitHubCopilotSettings,
        model_config.extra_kwargs,
        provider=model_config.provider,
    )
    api_key = own_api_key(model_config)
    invalid_token_source = None
    if not api_key:
        api_key, invalid_token_source = _configured_token(runtime_paths)

    ensure_optional_deps(["microsoft-copilot-sdk"], "github_copilot", runtime_paths, auto_install=auto_install)
    with optional_dependency_environment():
        from mindroom.providers.github_copilot.adapter import GitHubCopilotProvider  # noqa: PLC0415 - optional SDK

    storage_root = runtime_paths.storage_root
    return GitHubCopilotProvider(
        identity=model_identity(model_config),
        capabilities=Capabilities(
            structured_output="json_mode",
            omitted_media=frozenset({"audio", "video", "file"}),
            provider_default_sampling=True,
            prompt_cache=None,
        ),
        settings=replace(settings, api_key=api_key),
        invalid_token_source=invalid_token_source,
        storage_root=storage_root,
        cli_path=_cli_path(settings.cli_path, runtime_paths),
        scope=None
        if execution_identity is None
        else derive_session_routing_key(execution_identity, storage_root=storage_root),
    )
