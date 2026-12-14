"""Room cleanup utilities for removing stale bot memberships from Matrix rooms.

Configured agents manage their own room memberships; this module only
removes retired bot identities.

DM rooms are preserved and not cleaned up.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import nio

from mindroom.entity_resolution import entity_identity_registry, persisted_bot_user_ids
from mindroom.logging_config import get_logger
from mindroom.matrix.client_room_admin import get_joined_rooms, get_room_members
from mindroom.matrix.identity import MatrixID
from mindroom.matrix.rooms import is_dm_room
from mindroom.matrix.state import matrix_state_for_runtime

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = ["cleanup_all_orphaned_bots"]

logger = get_logger(__name__)


def _retired_bot_user_ids(config: Config, runtime_paths: RuntimePaths) -> frozenset[str]:
    """Return persisted bot Matrix user IDs that do not belong to any currently configured entity."""
    known_bot_user_ids = persisted_bot_user_ids(runtime_paths)
    registry = entity_identity_registry(config, runtime_paths)
    return frozenset(uid for uid in known_bot_user_ids if registry.current_entity_name_for_user_id(uid) is None)


async def _cleanup_orphaned_bots_in_room(
    client: nio.AsyncClient,
    room_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    retired_bot_user_ids: frozenset[str] | None = None,
) -> list[str]:
    """Remove orphaned bots from a single room.

    DM rooms and the root space are skipped to preserve them.

    Args:
        client: An authenticated Matrix client with kick permissions
        room_id: The room to check
        config: Current configuration
        runtime_paths: Explicit runtime context for Matrix state and identity resolution
        retired_bot_user_ids: Precomputed retired bot user IDs to avoid reloading state per room

    Returns:
        List of bot Matrix user IDs that were removed from the room

    """
    # Root-space membership is managed separately from ordinary room cleanup.
    state = matrix_state_for_runtime(runtime_paths)
    if room_id == state.space_room_id:
        logger.debug("orphaned_bot_cleanup_skipped_root_space", room_id=room_id)
        return []

    is_dm = await is_dm_room(client, room_id)
    if is_dm is None:
        logger.warning("orphaned_bot_cleanup_skipped_dm_status_unknown", room_id=room_id)
        return []
    if is_dm:
        logger.debug("orphaned_bot_cleanup_skipped_dm_room", room_id=room_id)
        return []

    member_ids = await get_room_members(client, room_id)
    if not member_ids:
        logger.warning("orphaned_bot_cleanup_members_unavailable", room_id=room_id)
        return []

    retired_ids = _retired_bot_user_ids(config, runtime_paths) if retired_bot_user_ids is None else retired_bot_user_ids
    removed_bots = []

    # The sweeping client is the owner account, never a retired identity, so
    # every orphan here is another account it can kick.
    for user_id in member_ids:
        # Current bots reconcile their own memberships after startup hooks and
        # pending invitations. This sweep only owns retired identities.
        if user_id in retired_ids:
            matrix_id = MatrixID.parse(user_id)
            logger.info(
                "orphaned_bot_found",
                agent=matrix_id.username,
                user_id=user_id,
                room_id=room_id,
            )

            if await _remove_orphaned_bot(client, room_id, matrix_id):
                removed_bots.append(user_id)

    return removed_bots


async def _remove_orphaned_bot(client: nio.AsyncClient, room_id: str, matrix_id: MatrixID) -> bool:
    """Kick one orphaned bot from a room, returning True on success."""
    user_id = matrix_id.full_id
    kick_response = await client.room_kick(room_id, user_id, reason="Bot no longer configured for this room")
    if isinstance(kick_response, nio.RoomKickResponse):
        logger.info("orphaned_bot_kicked", agent=matrix_id.username, room_id=room_id, user_id=user_id)
        return True
    logger.error(
        "orphaned_bot_kick_failed",
        agent=matrix_id.username,
        room_id=room_id,
        user_id=user_id,
        error=str(kick_response),
    )
    return False


async def cleanup_all_orphaned_bots(
    client: nio.AsyncClient,
    config: Config,
    runtime_paths: RuntimePaths,
) -> dict[str, list[str]]:
    """Remove retired bot identities from all rooms the client has access to.

    Called with the running owner account's client, which needs kick permission in
    the rooms it cleans and is never itself a retired identity.
    Configured entities manage their own memberships, even if startup has not
    completed or their invited-room retention records have not been restored.

    Returns:
        Dictionary mapping room IDs to lists of removed bot Matrix user IDs

    """
    kicked_bots: dict[str, list[str]] = {}
    retired_bot_user_ids = _retired_bot_user_ids(config, runtime_paths)
    if not retired_bot_user_ids:
        logger.info("No orphaned bots found in any room")
        return kicked_bots

    joined_rooms = await get_joined_rooms(client)
    if joined_rooms is None:
        return kicked_bots

    logger.info("orphaned_bot_cleanup_started", room_count=len(joined_rooms))

    # Only independent rooms overlap, and cancellation drains all workers before return.
    pending_rooms = iter(joined_rooms)

    async def clean_rooms() -> None:
        for room_id in pending_rooms:
            room_kicked = await _cleanup_orphaned_bots_in_room(
                client,
                room_id,
                config,
                runtime_paths,
                retired_bot_user_ids=retired_bot_user_ids,
            )
            if room_kicked:
                kicked_bots[room_id] = room_kicked

    async with asyncio.TaskGroup() as workers:
        for _ in range(min(4, len(joined_rooms))):
            workers.create_task(clean_rooms())

    total_kicked = sum(len(bots) for bots in kicked_bots.values())
    if total_kicked > 0:
        logger.info(
            "orphaned_bot_cleanup_completed",
            total_kicked=total_kicked,
            room_count=len(kicked_bots),
        )
    else:
        logger.info("No orphaned bots found in any room")

    return kicked_bots
