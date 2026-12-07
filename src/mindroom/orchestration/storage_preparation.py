"""Bring a storage root to the current layout before anything in the process reads it."""

from __future__ import annotations

import sqlite3
from functools import partial
from typing import TYPE_CHECKING

from mindroom.attachments.storage import migrate_legacy_attachments
from mindroom.background_tasks import run_blocking_until_complete
from mindroom.credentials.legacy_tool_credentials import migrate_tool_credential_defaults
from mindroom.delegation.legacy_snapshots import migrate_subagent_sessions
from mindroom.delivery_replay import DeliveryReplayStoreError
from mindroom.external_triggers.store import external_trigger_replay_store
from mindroom.knowledge.legacy_index_state import migrate_knowledge_index_state
from mindroom.legacy_state_root_records import migrate_state_root_records
from mindroom.logging_config import get_logger
from mindroom.matrix.sync_continuity import migrate_legacy_sync_continuity_files
from mindroom.mcp_gateway.store import migrate_existing_gateway_oauth_store
from mindroom.private_storage.legacy_private_storage import migrate_private_storage
from mindroom.session_storage.legacy_agno3_conversion import migrate_conversation_storage
from mindroom.workers.backends.docker import migrate_docker_worker_metadata
from mindroom.workers.backends.legacy_state_root_mounts import retire_state_root_worker_mounts

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.constants import RuntimePaths

__all__ = ["prepare_runtime_storage"]

logger = get_logger(__name__)


async def prepare_runtime_storage(
    runtime_paths: RuntimePaths,
    *,
    before_conversion: Callable[[], object] | None = None,
) -> None:
    """Run pre-config startup migrations in the order they depend on.

    Old worker mounts of whole state roots retire before conversation storage converts, so no old worker can swap a
    sessions directory as it converts. ``before_conversion`` runs right before the conversion, which can take minutes.
    """
    await migrate_private_storage(runtime_paths)
    await migrate_state_root_records(runtime_paths)
    await migrate_subagent_sessions(runtime_paths)
    await migrate_tool_credential_defaults(runtime_paths)
    await migrate_knowledge_index_state(runtime_paths)
    await run_blocking_until_complete(partial(runtime_paths.storage_root.mkdir, parents=True, exist_ok=True))
    await run_blocking_until_complete(retire_state_root_worker_mounts, runtime_paths)
    if runtime_paths.control_state_root is not None:
        replay = external_trigger_replay_store(runtime_paths.control_state_root)
        try:
            await run_blocking_until_complete(replay.migrate_legacy_shared_file)
        except DeliveryReplayStoreError as exc:
            logger.warning("External trigger replay migration skipped", error=str(exc))
    try:
        await run_blocking_until_complete(migrate_existing_gateway_oauth_store, runtime_paths.storage_root)
    except (OSError, sqlite3.Error) as exc:
        logger.warning("MCP gateway OAuth migration skipped", error_type=type(exc).__name__)
    await run_blocking_until_complete(migrate_legacy_sync_continuity_files, runtime_paths.storage_root)
    if before_conversion is not None:
        before_conversion()
    await migrate_conversation_storage(runtime_paths)
    await run_blocking_until_complete(migrate_legacy_attachments, runtime_paths.storage_root)
    await run_blocking_until_complete(migrate_docker_worker_metadata, runtime_paths)
