"""Bring a storage root to the current layout before anything in the process reads it.

Keep startup migration checks O(1) on converged volumes: use a format gate, receipt, or fixed-path probe.
Retire pre-v2 convergence steps when MIN_SUPPORTED_STORAGE_FORMAT_VERSION reaches 2.
Ongoing invariants do not depend on the storage stamp.
"""

from __future__ import annotations

import sqlite3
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
from mindroom.mcp_gateway.store import migrate_existing_gateway_oauth_store
from mindroom.memory.auto_flush import migrate_legacy_auto_flush_state
from mindroom.memory.legacy_vector_memory import prepare_vector_memory
from mindroom.oauth.spotify import migrate_legacy_spotify_credentials
from mindroom.orchestration.agent_state_migration import migrate_agent_state, needs_agent_state_migration
from mindroom.private_storage.legacy_private_storage import migrate_private_storage
from mindroom.reminders.legacy_migration import migrate_legacy_reminders_database
from mindroom.session_storage.agent_storage import prepare_configured_conversation_storage, session_database_settings
from mindroom.session_storage.legacy_agno3_conversion import migrate_conversation_storage, should_sweep_startup_sqlite
from mindroom.slack.legacy_watch_migration import migrate_startup_slack_watches
from mindroom.storage_format import check_storage_format
from mindroom.workers.backends.docker import migrate_docker_worker_metadata
from mindroom.workers.backends.legacy_state_root_mounts import retire_state_root_worker_mounts

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.storage_format import VolumeFormatStatus

__all__ = ["prepare_configured_storage", "prepare_runtime_storage"]

logger = get_logger(__name__)


async def prepare_runtime_storage(  # noqa: C901, PLR0912 - one ordered startup migration sequence
    runtime_paths: RuntimePaths,
    *,
    start_probes: Callable[[], None] | None = None,
    before_conversion: Callable[[], Awaitable[None]] | None = None,
    initial_statuses: tuple[VolumeFormatStatus, ...] | None = None,
    completed_conversations: set[Path] | None = None,
) -> tuple[str, ...]:
    """Run pre-config startup migrations in the order they depend on.

    Retire the old worker mounts before starting probes or relocating state. If a relocation prerequisite needs a
    retry, return its blockers without opening v2 stores or calling ``before_conversion`` to load config.
    """
    statuses = initial_statuses or await run_blocking_until_complete(check_storage_format, runtime_paths)
    primary_v2_converged = statuses[0].v2_converged
    # The session stores share the primary unless inspection found a distinct volume.
    session_v2_converged = statuses[-1].v2_converged

    # Always-run invariant: validate workspace namespaces before deciding whether to relocate.
    relocate_agents = await run_blocking_until_complete(
        partial(needs_agent_state_migration, runtime_paths, initial_statuses=statuses),
    )
    relocation_blockers: list[str] = []
    blockers: list[str] = []

    # Pre-v2 convergence: relocation prerequisites.
    if relocate_agents:
        await migrate_private_storage(runtime_paths)
        await migrate_state_root_records(runtime_paths, blockers=relocation_blockers)

    # O(1) restart checks: receipts cover legacy snapshots and credential cleanups.
    await migrate_subagent_sessions(runtime_paths, blockers=blockers)
    await migrate_tool_credential_defaults(runtime_paths, blockers=blockers)

    # Pre-v2 convergence: sweep the primary volume's knowledge index state.
    if not primary_v2_converged:
        await migrate_knowledge_index_state(runtime_paths, blockers=blockers)

    # Always-run invariant: external worker mounts can outlive the storage format that created them.
    await run_blocking_until_complete(retire_state_root_worker_mounts, runtime_paths)
    if relocation_blockers:
        return tuple(relocation_blockers)
    if start_probes is not None:
        start_probes()

    # Pre-v2 convergence: relocate agent state after retiring worker mounts.
    if relocate_agents:
        await run_blocking_until_complete(migrate_agent_state, runtime_paths.storage_root)

    # Always-run invariant: harden the credential directory. A failure to open the store is fatal.
    credentials = await run_blocking_until_complete(get_runtime_credentials_manager, runtime_paths)
    if credentials.unreadable_env_copy_count:
        blockers.append("legacy_env_credentials: unreadable stored credential documents")

    # O(1) restart check: probe the fixed legacy replay file path.
    if runtime_paths.control_state_root is not None:
        replay = external_trigger_replay_store(runtime_paths.control_state_root)
        try:
            await run_blocking_until_complete(replay.migrate_legacy_shared_file)
        except DeliveryReplayStoreError as exc:
            blockers.append(f"external_trigger_replay: {exc}")
            logger.warning("External trigger replay migration skipped", error=str(exc))

    # Gateway OAuth checks its schema version, then scans gateway_selections for legacy arrays.
    try:
        await run_blocking_until_complete(migrate_existing_gateway_oauth_store, runtime_paths.storage_root)
    except (OSError, sqlite3.Error) as exc:
        blockers.append(f"mcp_gateway_oauth: {type(exc).__name__}")
        logger.warning("MCP gateway OAuth migration skipped", error_type=type(exc).__name__)

    # O(1) restart check: probe the fixed legacy reminders database path.
    try:
        await run_blocking_until_complete(migrate_legacy_reminders_database, runtime_paths.storage_root)
    except (OSError, sqlite3.Error) as exc:
        blockers.append(f"reminders: {type(exc).__name__}")
        logger.warning("Reminders database migration skipped", error_type=type(exc).__name__)

    if before_conversion is not None:
        await before_conversion()

    # Pre-v2 convergence: check retained SQLite on PostgreSQL. Live SQLite still prepares its stores on every boot.
    backend = session_database_settings(runtime_paths).backend
    if should_sweep_startup_sqlite(backend, session_v2_converged=session_v2_converged):
        await migrate_conversation_storage(
            runtime_paths,
            blockers=blockers,
            defer=backend == "postgres",
            completed=completed_conversations,
        )

    # Path-sensitive migration: the receipt skips the record sweep unless the root moved or the work is pending.
    await run_blocking_until_complete(
        partial(migrate_legacy_attachments, runtime_paths.storage_root, blockers=blockers),
    )

    # Pre-v2 convergence: sweep Docker worker metadata on the primary volume.
    if not primary_v2_converged:
        await run_blocking_until_complete(
            partial(migrate_docker_worker_metadata, runtime_paths, blockers=blockers),
        )
    return tuple(blockers)


async def prepare_configured_storage(
    runtime_paths: RuntimePaths,
    config: Config,
    *,
    initial_statuses: tuple[VolumeFormatStatus, ...] | None = None,
    completed_conversations: set[Path] | None = None,
) -> tuple[str, ...]:
    """Convert configured stores before the runtime or its services use them."""
    statuses = initial_statuses or await run_blocking_until_complete(check_storage_format, runtime_paths)
    blockers: list[str] = []

    # Finish the vector upgrade (including the earlier team merge) before any runtime can use these records.
    await prepare_vector_memory(runtime_paths, config)
    # Spotify probes credential paths for configured agents and discovered stored agent scopes.
    await migrate_legacy_spotify_credentials(runtime_paths, config, blockers=blockers)

    # Always-run invariant: PostgreSQL preflight, with the same session-volume gate for retained SQLite as above.
    await prepare_configured_conversation_storage(
        runtime_paths,
        config,
        blockers=blockers,
        session_v2_converged=statuses[-1].v2_converged,
        completed=completed_conversations,
    )

    # PostgreSQL does not import SQLite history. Check the retained ledger's progress before certifying the volume.
    defer = session_database_settings(runtime_paths, config).backend == "postgres"
    await migrate_legacy_auto_flush_state(runtime_paths, config, blockers=blockers, defer=defer)
    await migrate_legacy_knowledge_graph_ingestion_state(runtime_paths, config, blockers=blockers, defer=defer)

    # Probe a fixed path for Slack and the configured paths for Git before attempting adoption.
    await migrate_startup_slack_watches(runtime_paths, config, blockers=blockers)
    await migrate_legacy_knowledge_git_checkouts(runtime_paths, config, blockers=blockers)
    return tuple(blockers)
