"""Start and reload the services that serve API turns without a Matrix fleet."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from mindroom.agents import ensure_default_agent_workspaces
from mindroom.background_tasks import create_background_task
from mindroom.embeddings.embedder_health import check_embedder_health, handle_embedder_config_reload
from mindroom.entity_resolution import persist_offline_entity_accounts
from mindroom.knowledge.status import reconcile_knowledge_mode_transition_states
from mindroom.matrix.state import has_real_matrix_accounts
from mindroom.orchestration.config_warnings import warn_about_config_risks
from mindroom.runtime_state import set_runtime_starting
from mindroom.startup_errors import PermanentStartupError

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.orchestration.services import RuntimeService

__all__ = ["apply_api_only_config", "initialize_api_only", "require_offline_storage", "sync_workspaces"]


def require_offline_storage(paths: RuntimePaths) -> None:
    """Refuse to use a Matrix deployment's accounts as offline identities."""
    if has_real_matrix_accounts(paths):
        msg = f"storage {paths.storage_root} holds a MindRoom instance's Matrix accounts; use separate --no-matrix storage"
        raise PermanentStartupError(msg)


async def sync_workspaces(config: Config, paths: RuntimePaths, previous_config: Config | None = None) -> None:
    """Prepare workspace defaults and reconcile knowledge settings before their services sync."""
    if previous_config is not None:
        await asyncio.to_thread(reconcile_knowledge_mode_transition_states, previous_config, config, paths)
    await asyncio.to_thread(ensure_default_agent_workspaces, config, paths)


async def initialize_api_only(
    config: Config,
    paths: RuntimePaths,
    *,
    initialize_plugins: Callable[[], Awaitable[None]],
    sync_mcp: Callable[[Config], Awaitable[set[str]]],
    services: tuple[RuntimeService, ...],
) -> None:
    """Start the API's dependencies without account preparation or room maintenance."""
    set_runtime_starting("Preparing agents for API requests")
    require_offline_storage(paths)
    persist_offline_entity_accounts(config, paths)
    await initialize_plugins()
    await sync_mcp(config)
    await sync_workspaces(config, paths)
    for service in services:
        await service.sync(config)
    create_background_task(check_embedder_health(config, paths, reason="startup"), name="embedder_startup_health_check")
    warn_about_config_risks(config, paths)


async def apply_api_only_config(
    current_config: Config,
    new_config: Config,
    paths: RuntimePaths,
    *,
    publish: Callable[[], Awaitable[None]],
    sync_mcp: Callable[[Config], Awaitable[set[str]]],
    services: tuple[RuntimeService, ...],
) -> bool:
    """Refresh API dependencies and publish the edit without reconciling the bot fleet."""
    require_offline_storage(paths)
    persist_offline_entity_accounts(new_config, paths)
    await publish()
    await sync_mcp(new_config)
    await sync_workspaces(new_config, paths, current_config)
    handle_embedder_config_reload(current_config, new_config, paths)
    for service in services:
        await service.sync(new_config)
    return current_config.agents.keys() != new_config.agents.keys()
