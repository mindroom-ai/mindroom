"""Bring a storage root to the current layout before anything in the process reads it."""

from __future__ import annotations

import sqlite3
import stat
from functools import partial
from typing import TYPE_CHECKING

from mindroom.attachments.storage import migrate_legacy_attachments
from mindroom.background_tasks import run_blocking_until_complete
from mindroom.credentials.legacy_tool_credentials import migrate_tool_credential_defaults
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.delegation.legacy_snapshots import migrate_subagent_sessions
from mindroom.delivery_replay import DeliveryReplayStoreError
from mindroom.external_triggers.store import external_trigger_replay_store
from mindroom.knowledge.git_source import migrate_legacy_knowledge_git_checkouts
from mindroom.knowledge.legacy_index_state import migrate_knowledge_index_state
from mindroom.knowledge_graph.ingestion import migrate_legacy_knowledge_graph_ingestion_state
from mindroom.legacy_state_root_records import migrate_state_root_records
from mindroom.logging_config import get_logger
from mindroom.matrix.sync_continuity import migrate_legacy_sync_continuity_files
from mindroom.mcp_gateway.store import migrate_existing_gateway_oauth_store
from mindroom.memory.auto_flush import migrate_legacy_auto_flush_state
from mindroom.memory.legacy_team_memory import migrate_team_memory
from mindroom.oauth.spotify import migrate_legacy_spotify_credentials
from mindroom.orchestration.agent_state_migration import migrate_agent_state, needs_agent_state_migration
from mindroom.private_storage.legacy_private_storage import migrate_private_storage
from mindroom.reminders.legacy_migration import migrate_legacy_reminders_database
from mindroom.session_storage.agent_storage import prepare_configured_conversation_storage, session_database_settings
from mindroom.session_storage.legacy_agno3_conversion import migrate_conversation_storage
from mindroom.slack.legacy_watch_migration import migrate_startup_slack_watches
from mindroom.workers.backends.docker import migrate_docker_worker_metadata
from mindroom.workers.backends.legacy_state_root_mounts import retire_state_root_worker_mounts

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = ["prepare_configured_storage", "prepare_runtime_storage"]

logger = get_logger(__name__)


def _unreadable_env_copies(runtime_paths: RuntimePaths) -> bool:
    credentials = runtime_paths.storage_root / "credentials"
    try:
        if not stat.S_ISDIR(credentials.stat().st_mode):
            return False
        return get_runtime_credentials_manager(runtime_paths).unreadable_env_copy_count > 0
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as exc:
        logger.warning("Could not check for old environment credential copies", error_type=type(exc).__name__)
        return True


async def prepare_runtime_storage(  # noqa: C901 - one ordered startup migration sequence
    runtime_paths: RuntimePaths,
    *,
    start_probes: Callable[[], None] | None = None,
    before_conversion: Callable[[], Awaitable[None]] | None = None,
) -> tuple[str, ...]:
    """Run pre-config startup migrations in the order they depend on.

    Retire the old worker mounts before starting probes or relocating state. If a relocation prerequisite needs a
    retry, return its blockers without opening v2 stores or calling ``before_conversion`` to load config.
    """
    relocate_agents = await run_blocking_until_complete(needs_agent_state_migration, runtime_paths)
    relocation_blockers: list[str] = []
    blockers: list[str] = []
    if relocate_agents:
        await migrate_private_storage(runtime_paths)
        await migrate_state_root_records(runtime_paths, blockers=relocation_blockers)
    await migrate_subagent_sessions(runtime_paths, blockers=blockers)
    await migrate_tool_credential_defaults(runtime_paths, blockers=blockers)
    await migrate_knowledge_index_state(runtime_paths, blockers=blockers)
    await run_blocking_until_complete(retire_state_root_worker_mounts, runtime_paths)
    if relocation_blockers:
        return tuple(relocation_blockers)
    if start_probes is not None:
        start_probes()
    if relocate_agents:
        await run_blocking_until_complete(migrate_agent_state, runtime_paths.storage_root)
    if await run_blocking_until_complete(_unreadable_env_copies, runtime_paths):
        blockers.append("legacy_env_credentials: unreadable stored credential documents")
    if runtime_paths.control_state_root is not None:
        replay = external_trigger_replay_store(runtime_paths.control_state_root)
        try:
            await run_blocking_until_complete(replay.migrate_legacy_shared_file)
        except DeliveryReplayStoreError as exc:
            blockers.append(f"external_trigger_replay: {exc}")
            logger.warning("External trigger replay migration skipped", error=str(exc))
    try:
        await run_blocking_until_complete(migrate_existing_gateway_oauth_store, runtime_paths.storage_root)
    except (OSError, sqlite3.Error) as exc:
        blockers.append(f"mcp_gateway_oauth: {type(exc).__name__}")
        logger.warning("MCP gateway OAuth migration skipped", error_type=type(exc).__name__)
    try:
        await run_blocking_until_complete(migrate_legacy_reminders_database, runtime_paths.storage_root)
    except (OSError, sqlite3.Error) as exc:
        blockers.append(f"reminders: {type(exc).__name__}")
        logger.warning("Reminders database migration skipped", error_type=type(exc).__name__)
    await run_blocking_until_complete(
        partial(migrate_legacy_sync_continuity_files, runtime_paths.storage_root, blockers=blockers),
    )
    if before_conversion is not None:
        await before_conversion()
    await migrate_conversation_storage(
        runtime_paths,
        blockers=blockers,
        defer=session_database_settings(runtime_paths).backend == "postgres",
    )
    await run_blocking_until_complete(
        partial(migrate_legacy_attachments, runtime_paths.storage_root, blockers=blockers),
    )
    await run_blocking_until_complete(
        partial(migrate_docker_worker_metadata, runtime_paths, blockers=blockers),
    )
    return tuple(blockers)


async def prepare_configured_storage(runtime_paths: RuntimePaths, config: Config) -> tuple[str, ...]:
    """Convert configured stores before the runtime or its services use them."""
    blockers: list[str] = []
    await migrate_team_memory(runtime_paths, config, blockers=blockers)
    await migrate_legacy_spotify_credentials(runtime_paths, config, blockers=blockers)
    await prepare_configured_conversation_storage(runtime_paths, config, blockers=blockers)
    # PostgreSQL does not import SQLite history. Check the retained ledger's progress before certifying the volume.
    defer = session_database_settings(runtime_paths, config).backend == "postgres"
    await migrate_legacy_auto_flush_state(runtime_paths, config, blockers=blockers, defer=defer)
    await migrate_legacy_knowledge_graph_ingestion_state(runtime_paths, config, blockers=blockers, defer=defer)
    await migrate_startup_slack_watches(runtime_paths, config, blockers=blockers)
    await migrate_legacy_knowledge_git_checkouts(runtime_paths, config, blockers=blockers)
    return tuple(blockers)
