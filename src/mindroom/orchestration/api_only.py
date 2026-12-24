"""Start and reload the services that serve API turns without a Matrix fleet."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.background_tasks import create_background_task
from mindroom.embeddings.embedder_health import check_embedder_health, handle_embedder_config_reload
from mindroom.entity_resolution import persist_offline_entity_accounts
from mindroom.matrix.state import has_real_matrix_accounts
from mindroom.orchestration.config_warnings import warn_about_config_risks
from mindroom.orchestration.services import sync_workspaces
from mindroom.runtime_state import set_runtime_starting
from mindroom.startup_errors import PermanentStartupError

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.orchestration.services import RuntimeService

__all__ = ["apply_api_only_config", "require_offline_storage"]


def require_offline_storage(paths: RuntimePaths) -> None:
    """Refuse to use a Matrix deployment's accounts as offline identities."""
    if has_real_matrix_accounts(paths):
        msg = f"storage {paths.storage_root} holds a MindRoom instance's Matrix accounts; use separate --no-matrix storage"
        raise PermanentStartupError(msg)


async def apply_api_only_config(
    config: Config,
    paths: RuntimePaths,
    *,
    publish: Callable[[], Awaitable[None]],
    sync_mcp: Callable[[Config], Awaitable[set[str]]],
    services: tuple[RuntimeService, ...],
    previous: Config | None = None,
) -> None:
    """Start or refresh the API dependencies, without reconciling a fleet."""
    if previous is None:
        set_runtime_starting("Preparing agents for API requests")
    persist_offline_entity_accounts(config, paths)
    await publish()
    await sync_mcp(config)
    await sync_workspaces(config, paths, previous)
    if previous is not None:
        handle_embedder_config_reload(previous, config, paths)
    for service in services:
        await service.sync(config)
    if previous is None:
        create_background_task(
            check_embedder_health(config, paths, reason="startup"),
            name="embedder_startup_health_check",
        )
        warn_about_config_risks(config, paths)
