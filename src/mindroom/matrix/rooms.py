"""Matrix room management functions."""

from __future__ import annotations

import asyncio
import functools
import time
from enum import Enum
from typing import TYPE_CHECKING, Any

import aiohttp
import nio

from mindroom.access_policy import EffectiveRoomPolicy, resolve_room_policy
from mindroom.entity_resolution import managed_entity_power_user_ids_for_room
from mindroom.logging_config import get_logger
from mindroom.managed_avatars import room_avatar_path, root_space_avatar_path
from mindroom.matrix import state as matrix_state
from mindroom.matrix.avatar import room_has_avatar, set_room_avatar_from_file
from mindroom.matrix.client_room_admin import (
    RoomJoinOutcome,
    add_room_to_space,
    create_room,
    create_space,
    ensure_managed_room_power_levels,
    ensure_room_admin_power_levels,
    ensure_room_directory_visibility,
    ensure_room_encryption_enabled,
    ensure_room_join_rule,
    ensure_room_name,
    get_joined_rooms,
    join_room,
    leave_room,
)
from mindroom.matrix.filtered_state import read_filtered_room_state
from mindroom.matrix.room_reconciliation import RoomStateSnapshot, read_room_state
from mindroom.matrix.state import update_matrix_state
from mindroom.matrix.users import INTERNAL_USER_AGENT_NAME, load_agent_user, login_agent_http_client
from mindroom.matrix_identifiers import (
    extract_server_name_from_homeserver,
    managed_room_alias,
    managed_room_alias_localpart,
    managed_space_alias_localpart,
    server_emoji_alias_localpart,
    split_concrete_matrix_user_ids,
)
from mindroom.topic_generator import configured_room_topic, ensure_room_has_topic, generate_room_topic_ai

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Sequence
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = [
    "ensure_all_rooms_exist",
    "ensure_root_space",
    "ensure_server_emoji_room",
    "ensure_user_in_rooms",
    "filter_non_dm_rooms",
    "is_dm_room",
    "leave_non_dm_rooms",
    "reconcile_managed_rooms",
]

logger = get_logger(__name__)
_ROOT_SPACE_TOPIC = "Your MindRoom AI workspace"
_DENIED_ROOM_STATE_ERROR_CODES = frozenset({"M_FORBIDDEN", "M_NOT_FOUND"})
# MindRoom Chat hides rooms of this type and uses their MSC2545 emoji packs everywhere.
_SERVER_EMOJI_ROOM_TYPE = "io.mindroom.emoji"
_EMOJI_PACK_EVENT_TYPE = "im.ponies.room_emotes"
_POWER_LEVELS_EVENT_TYPE = "m.room.power_levels"
_MODERATOR_POWER_LEVEL = 50


class _AliasResolution(Enum):
    """How to proceed when a managed alias yields no room to use."""

    CREATE_WITH_ALIAS = "create_with_alias"
    CREATE_WITHOUT_ALIAS = "create_without_alias"
    RETRY_LATER = "retry_later"


async def _set_room_avatar(
    client: nio.AsyncClient,
    room_id: str,
    *,
    resolve_avatar: Callable[[], Awaitable[Path | None]],
    context: str,
) -> None:
    """Set a room avatar when the room has none yet, resolving the picture only then.

    Avatar reconciliation is cosmetic, so failures are logged but do not abort
    room or Space creation.
    """
    if await room_has_avatar(client, room_id):
        return
    avatar_path = await resolve_avatar()
    if avatar_path is None:
        return
    if await set_room_avatar_from_file(client, room_id, avatar_path):
        logger.info(
            "Set avatar for managed Matrix room",
            room_id=room_id,
            avatar_path=str(avatar_path),
            context=context,
        )
        return

    logger.warning(
        "Failed to set avatar for managed Matrix room",
        room_id=room_id,
        avatar_path=str(avatar_path),
        context=context,
    )


async def _configure_managed_room_access(
    client: nio.AsyncClient,
    room_key: str,
    room_id: str,
    room_policy: EffectiveRoomPolicy,
    *,
    context: str,
    snapshot: RoomStateSnapshot | None = None,
) -> bool:
    """Apply configured room joinability/discoverability policy for one managed room."""
    target_join_rule = room_policy.join_policy
    target_directory_visibility = "public" if room_policy.listed else "private"

    logger.info(
        "Applying managed room access policy",
        room_key=room_key,
        room_id=room_id,
        join_rule=target_join_rule,
        directory_visibility=target_directory_visibility,
        listed=room_policy.listed,
        context=context,
    )

    join_rule_ok = await ensure_room_join_rule(client, room_id, target_join_rule, snapshot=snapshot)
    visibility_ok = await ensure_room_directory_visibility(client, room_id, target_directory_visibility)
    if join_rule_ok and visibility_ok:
        return True

    failed = []
    if not join_rule_ok:
        failed.append(f"join_rule → {target_join_rule}")
    if not visibility_ok:
        failed.append(f"directory_visibility → {target_directory_visibility}")

    logger.error(
        "Managed room access policy failed to fully apply",
        room_key=room_key,
        room_id=room_id,
        failed_components=failed,
        join_rule_success=join_rule_ok,
        directory_visibility_success=visibility_ok,
        context=context,
        hint=(
            "Check earlier log warnings for the specific Matrix API error. "
            "Common causes: insufficient power level in the room, or server-level "
            "room_list_publication_rules restricting directory visibility changes."
        ),
    )
    return False


def _room_admin_user_ids(
    room_policy: EffectiveRoomPolicy,
) -> list[str]:
    """Return configured managed-room admins, skipping wildcard or placeholder entries."""
    concrete_ids, skipped = split_concrete_matrix_user_ids(room_policy.admins)
    if skipped:
        logger.warning("Skipping non-concrete room admin user IDs", user_ids=skipped)
    return concrete_ids


def _room_key_to_name(room_key: str) -> str:
    """Convert a room key to a human-readable room name.

    Args:
        room_key: The room key (e.g., 'dev', 'analysis_room')

    Returns:
        Human-readable room name (e.g., 'Dev', 'Analysis Room')

    """
    return room_key.replace("_", " ").title()


async def _reconcile_joined_existing_room(
    client: nio.AsyncClient,
    room_key: str,
    room_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    explicit_room_name: str | None,
    room_policy: EffectiveRoomPolicy,
    admin_user_ids: Sequence[str] = (),
    snapshot: RoomStateSnapshot | None = None,
) -> None:
    """Reconcile name, topic, power levels, encryption, and access policy for one joined managed room."""
    topic_room_name = explicit_room_name or _room_key_to_name(room_key)
    if explicit_room_name is not None:
        await ensure_room_name(client, room_id, explicit_room_name, snapshot=snapshot)
    await ensure_room_has_topic(client, room_id, room_key, topic_room_name, config, runtime_paths, snapshot=snapshot)
    await ensure_managed_room_power_levels(client, room_id, admin_user_ids, snapshot=snapshot)
    if room_policy.encrypted:
        await ensure_room_encryption_enabled(client, room_id, snapshot=snapshot)
    await _configure_managed_room_access(
        client=client,
        room_key=room_key,
        room_id=room_id,
        room_policy=room_policy,
        context="existing_room_reconciliation",
        snapshot=snapshot,
    )


def _alias_target_problem(state_events: list[dict[str, Any]], router_user_id: str, room_alias: str) -> str | None:
    """Return why a readable room is not the owner account's room for one managed alias, or None when it is."""
    state = {(event["type"], event["state_key"]): event for event in state_events}
    create_event = state.get(("m.room.create", ""), {})
    create_content = create_event.get("content")
    # Room version 12 gives additional creators the same unlimited power as the creator.
    additional_creators = create_content.get("additional_creators", []) if isinstance(create_content, dict) else []
    if create_event.get("sender") != router_user_id or additional_creators not in ([], [router_user_id]):
        return f"created by {create_event.get('sender')}, additional creators {additional_creators}"
    # Any account may point an alias at any room, and members with enough power may publish it there,
    # so only the canonical alias the owner account set when creating the room binds the alias to it.
    canonical_event = state.get(("m.room.canonical_alias", ""), {})
    canonical_content = canonical_event.get("content")
    if (
        canonical_event.get("sender") != router_user_id
        or not isinstance(canonical_content, dict)
        or canonical_content.get("alias") != room_alias
    ):
        return f"its canonical alias is not {room_alias} as set by the owner account"
    return None


async def _get_room_state(
    client: nio.AsyncClient,
    room_id: str,
    room_alias: str,
    event_types: Collection[str],
) -> nio.RoomGetStateResponse | nio.RoomGetStateError | None:
    """Read selected room state with event senders, returning a denial as is and None after a transient failure."""
    try:
        response = await read_filtered_room_state(client, room_id, event_types)
    except (aiohttp.ClientError, TimeoutError, ValueError):
        logger.warning("managed_alias_room_state_unreadable", room_alias=room_alias, room_id=room_id, exc_info=True)
        return None
    if isinstance(response, nio.RoomGetStateResponse) or response.status_code in _DENIED_ROOM_STATE_ERROR_CODES:
        return response
    logger.warning("managed_alias_room_state_unreadable", room_alias=room_alias, room_id=room_id, error=str(response))
    return None


async def _verify_alias_target(
    client: nio.AsyncClient,
    room_id: str,
    room_alias: str,
) -> str | _AliasResolution:
    """Return an unrecorded alias target when the owner account created it for this alias, or how to proceed instead."""
    response = await _get_room_state(client, room_id, room_alias, ("m.room.create", "m.room.canonical_alias"))
    if response is None:
        return _AliasResolution.RETRY_LATER
    if isinstance(response, nio.RoomGetStateError):
        # The owner account can read every room it created and is still joined to, so a denial is definitive.
        problem = f"its state is not readable by the owner account ({response.status_code})"
    else:
        problem = _alias_target_problem(response.events, str(client.user_id), room_alias)
    if problem is None:
        return room_id
    logger.error(
        "managed_alias_target_refused",
        room_alias=room_alias,
        room_id=room_id,
        reason=problem,
        hint="The alias points at a room the owner account did not create for it, so MindRoom does not adopt it.",
    )
    return _AliasResolution.CREATE_WITHOUT_ALIAS


async def _republish_missing_alias(client: nio.AsyncClient, room_alias: str, room_id: str) -> bool:
    """Point a deleted managed alias back at its recorded room; False only when the owner account lost the room."""
    response = await _get_room_state(client, room_id, room_alias, ("m.room.create", "m.room.member"))
    if isinstance(response, nio.RoomGetStateError):
        return False
    if response is None:
        return True
    members = {event["state_key"]: event["content"] for event in response.events if event["type"] == "m.room.member"}
    membership = members.get(client.user_id)
    if not isinstance(membership, dict) or membership.get("membership") != "join":
        return False
    put_response = await client.room_put_alias(room_alias, room_id)
    if not isinstance(put_response, nio.RoomPutAliasResponse):
        # Another account may have taken the alias meanwhile; the recorded room stays in use regardless.
        logger.warning(
            "managed_alias_republish_failed",
            room_alias=room_alias,
            room_id=room_id,
            error=str(put_response),
        )
    return True


async def _resolve_managed_alias(
    client: nio.AsyncClient,
    room_alias: str,
    recorded_room_id: str | None,
) -> str | _AliasResolution:
    """Return the room to use for one managed alias, or how to proceed without one.

    A recorded room stays authoritative because any account on a shared
    homeserver may publish, repoint, or delete a managed alias.
    Only an unrecorded alias target is verified before adoption.
    """
    response = await client.room_resolve_alias(room_alias)
    if isinstance(response, nio.RoomResolveAliasError) and response.status_code == "M_NOT_FOUND":
        if recorded_room_id is not None and await _republish_missing_alias(client, room_alias, recorded_room_id):
            return recorded_room_id
        return _AliasResolution.CREATE_WITH_ALIAS
    if not isinstance(response, nio.RoomResolveAliasResponse):
        logger.warning("managed_alias_lookup_failed", room_alias=room_alias, error=str(response))
        return recorded_room_id or _AliasResolution.RETRY_LATER
    room_id = str(response.room_id)
    if recorded_room_id is None:
        return await _verify_alias_target(client, room_id, room_alias)
    if room_id != recorded_room_id:
        logger.warning(
            "managed_alias_points_elsewhere",
            room_alias=room_alias,
            room_id=recorded_room_id,
            alias_room_id=room_id,
        )
    return recorded_room_id


async def _ensure_room_exists(
    client: nio.AsyncClient,
    room_key: str,
    config: Config,
    runtime_paths: RuntimePaths,
    room_policy: EffectiveRoomPolicy,
    room_name: str | None = None,
    power_users: list[str] | None = None,
    admin_user_ids: Sequence[str] = (),
) -> str | None:
    """Ensure a room exists, creating it if necessary.

    Args:
        client: Matrix client to use for room creation
        room_key: The room key/alias (without domain)
        config: Configuration with agent settings for topic generation
        runtime_paths: Explicit runtime context for room aliases, topics, and avatars
        room_name: Display name for the room (defaults to room_key with underscores replaced)
        power_users: List of user IDs to grant power levels to
        room_policy: Resolved membership room policy
        admin_user_ids: Concrete Matrix user IDs granted room admin power (100)

    Returns:
        Room ID if room exists or was created, None on failure

    """
    existing_room = matrix_state.load_rooms(runtime_paths=runtime_paths).get(room_key)
    if room_name is None:
        room_name = _room_key_to_name(room_key)

    # Resolving the alias recovers rooms that exist on the server but not in our state.
    server_name = extract_server_name_from_homeserver(client.homeserver, runtime_paths=runtime_paths)
    alias_localpart = managed_room_alias_localpart(room_key, runtime_paths=runtime_paths)
    full_alias = managed_room_alias(room_key, server_name, runtime_paths)

    resolution = await _resolve_managed_alias(client, full_alias, existing_room.room_id if existing_room else None)
    if resolution is _AliasResolution.RETRY_LATER:
        return None
    if isinstance(resolution, str):
        if existing_room is None:
            update_matrix_state(
                runtime_paths,
                lambda state: state.add_room(room_key, resolution, full_alias, room_name),
            )
            logger.info("managed_room_state_updated", room_key=room_key, room_id=resolution, room_alias=full_alias)
        return resolution

    # Either the alias is missing and the owner account lost any recorded room, or another account holds the alias
    if existing_room is not None:
        # Remove stale entry from state
        logger.debug("managed_room_state_entry_removed", room_key=room_key)
        update_matrix_state(runtime_paths, lambda state: state.rooms.pop(room_key, None))

    topic = configured_room_topic(room_key, config) or await generate_room_topic_ai(
        room_key,
        room_name,
        config,
        runtime_paths,
    )
    logger.info("managed_room_creation_started", room_key=room_key, topic=topic)

    created_room_id = await create_room(
        client=client,
        name=room_name,
        alias=alias_localpart if resolution is _AliasResolution.CREATE_WITH_ALIAS else None,
        topic=topic,
        power_users=power_users or [],
        admin_users=list(admin_user_ids),
        encrypted=room_policy.encrypted,
    )

    if created_room_id:
        # Record the managed alias even when another account holds it, so local lookups never resolve elsewhere.
        # An alias-less room lost before this record is saved stays untracked, and the next pass creates another.
        update_matrix_state(
            runtime_paths,
            lambda state: state.add_room(room_key, created_room_id, full_alias, room_name),
        )
        logger.info("managed_room_created", room_key=room_key, room_id=created_room_id, room_alias=full_alias)

        await _configure_managed_room_access(
            client=client,
            room_key=room_key,
            room_id=created_room_id,
            room_policy=room_policy,
            context="new_room_creation",
        )

        await _set_room_avatar(
            client,
            created_room_id,
            resolve_avatar=functools.partial(room_avatar_path, room_key, config, runtime_paths),
            context=f"managed_room:{room_key}",
        )

        return created_room_id
    logger.error("managed_room_creation_failed", room_key=room_key, room_alias=full_alias)
    return None


async def ensure_all_rooms_exist(
    client: nio.AsyncClient,
    config: Config,
    runtime_paths: RuntimePaths,
) -> dict[str, str]:
    """Resolve or create configured rooms before joining and reconciling them.

    Args:
        client: Matrix client to use for room creation
        config: Configuration with room settings
        runtime_paths: Explicit runtime context for room resolution and state updates

    Returns:
        Dict mapping room keys to room IDs

    """
    room_ids = {}
    managed_room_keys = config.managed_room_keys()
    pending_rooms = iter(managed_room_keys)

    async def reconcile_rooms() -> None:
        for room_key in pending_rooms:
            power_users = managed_entity_power_user_ids_for_room(room_key, config, runtime_paths)
            room_policy = resolve_room_policy(config, room_key)
            admin_user_ids = _room_admin_user_ids(room_policy)
            room_config = config.rooms.get(room_key)
            room_name = (room_config.display_name or _room_key_to_name(room_key)) if room_config is not None else None
            try:
                room_id = await _ensure_room_exists(
                    client=client,
                    room_key=room_key,
                    config=config,
                    runtime_paths=runtime_paths,
                    room_name=room_name,
                    power_users=power_users,
                    room_policy=room_policy,
                    admin_user_ids=admin_user_ids,
                )
            except RuntimeError:
                logger.exception(
                    "Failed to ensure managed room; continuing with remaining rooms",
                    room_key=room_key,
                )
                continue
            if room_id:
                room_ids[room_key] = room_id

    # Bound network fanout, retaining sequential policy mutations in each room.
    # TaskGroup drains/cancels sibling workers before config reload can proceed.
    async with asyncio.TaskGroup() as workers:
        for _ in range(min(4, len(managed_room_keys))):
            workers.create_task(reconcile_rooms())

    return room_ids


async def reconcile_managed_rooms(
    client: nio.AsyncClient,
    config: Config,
    runtime_paths: RuntimePaths,
    room_ids: dict[str, str],
) -> dict[str, RoomStateSnapshot]:
    """Apply managed policy after joining, retaining fresh state for invitations."""
    snapshots: dict[str, RoomStateSnapshot] = {}
    pending = iter(room_ids.items())
    locks: dict[str, asyncio.Lock] = {}

    async def reconcile_rooms() -> None:
        for room_key, room_id in pending:
            try:
                async with locks.setdefault(room_id, asyncio.Lock()):
                    snapshot = await read_room_state(
                        client,
                        room_id,
                        event_types=(
                            "m.room.create",
                            "m.room.member",
                            "m.room.name",
                            "m.room.topic",
                            _POWER_LEVELS_EVENT_TYPE,
                            "m.room.encryption",
                            "m.room.join_rules",
                        ),
                    )
                    if snapshot is None:
                        continue
                    snapshot.require_fetched("m.room.member")
                    membership = snapshot.events.get(("m.room.member", client.user_id), {})
                    if membership.get("membership") != "join":
                        logger.warning("Managed room is not joined; skipping policy", room_id=room_id)
                        continue
                    policy = resolve_room_policy(config, room_key)
                    room_config = config.rooms.get(room_key)
                    name = (
                        (room_config.display_name or _room_key_to_name(room_key)) if room_config is not None else None
                    )
                    await _reconcile_joined_existing_room(
                        client,
                        room_key,
                        room_id,
                        config,
                        runtime_paths,
                        explicit_room_name=name,
                        room_policy=policy,
                        admin_user_ids=_room_admin_user_ids(policy),
                        snapshot=snapshot,
                    )
                    snapshots[room_id] = snapshot
            except Exception:
                logger.exception("Failed managed room policy; continuing with remaining rooms", room_id=room_id)

    async with asyncio.TaskGroup() as workers:
        for _ in range(min(4, len(room_ids))):
            workers.create_task(reconcile_rooms())
    return snapshots


async def _ensure_root_space_exists(
    client: nio.AsyncClient,
    config: Config,
    runtime_paths: RuntimePaths,
) -> str | None:
    """Ensure the configured root Matrix Space exists and return its room ID."""
    known_space_room_id = matrix_state.matrix_state_for_runtime(runtime_paths).space_room_id
    joined_room_ids = await get_joined_rooms(client) or []
    if known_space_room_id and known_space_room_id in joined_room_ids:
        return known_space_room_id

    server_name = extract_server_name_from_homeserver(client.homeserver, runtime_paths=runtime_paths)
    alias_localpart = managed_space_alias_localpart(runtime_paths=runtime_paths)
    full_alias = f"#{alias_localpart}:{server_name}"
    resolution = await _resolve_managed_alias(client, full_alias, known_space_room_id or None)
    if resolution is _AliasResolution.RETRY_LATER:
        return None
    if isinstance(resolution, str):
        space_room_id = resolution
        joined_space = space_room_id in client.rooms or space_room_id in joined_room_ids
        if not joined_space and await join_room(client, space_room_id) is not RoomJoinOutcome.JOINED:
            logger.warning(
                "Resolved existing root space but the owner account could not join it; skipping reconciliation",
                space_room_id=space_room_id,
                space_alias=full_alias,
            )
            return None
        if known_space_room_id != space_room_id:
            update_matrix_state(runtime_paths, lambda state: state.set_space_room_id(space_room_id))
        return space_room_id

    space_room_id = await create_space(
        client=client,
        name=config.matrix_space.name,
        alias=alias_localpart if resolution is _AliasResolution.CREATE_WITH_ALIAS else None,
        topic=_ROOT_SPACE_TOPIC,
    )
    if space_room_id is not None:
        update_matrix_state(runtime_paths, lambda state: state.set_space_room_id(space_room_id))
    return space_room_id


async def ensure_root_space(
    client: nio.AsyncClient,
    config: Config,
    runtime_paths: RuntimePaths,
    room_ids: dict[str, str],
    *,
    admin_user_ids: set[str] | None = None,
) -> str | None:
    """Ensure the optional root Matrix Space exists and links the supplied managed rooms."""
    if not config.matrix_space.enabled:
        return None

    root_space_id = await _ensure_root_space_exists(client, config, runtime_paths)
    snapshot = (
        await read_room_state(
            client,
            root_space_id,
            event_types=("m.room.create", "m.room.name", _POWER_LEVELS_EVENT_TYPE, "m.space.child"),
        )
        if root_space_id is not None
        else None
    )
    if root_space_id is None or snapshot is None:
        return None
    if not await ensure_room_name(client, root_space_id, config.matrix_space.name, snapshot=snapshot):
        logger.warning("Failed to set root space name; skipping child linking", space_id=root_space_id)
        return None

    if admin_user_ids and not await ensure_room_admin_power_levels(
        client,
        root_space_id,
        admin_user_ids,
        snapshot=snapshot,
    ):
        logger.warning("Failed to grant root space admin power; skipping child linking", space_id=root_space_id)
        return None

    server_name = extract_server_name_from_homeserver(client.homeserver, runtime_paths=runtime_paths)
    for room_id in dict.fromkeys(room_ids.values()):
        if not await add_room_to_space(client, root_space_id, room_id, server_name, snapshot=snapshot):
            logger.warning(
                "Failed to link room to root space; aborting reconciliation",
                space_id=root_space_id,
                room_id=room_id,
            )
            return None

    await _set_room_avatar(
        client,
        root_space_id,
        resolve_avatar=functools.partial(root_space_avatar_path, runtime_paths),
        context="root_space",
    )

    return root_space_id


async def _is_server_emoji_room(client: nio.AsyncClient, room_id: str, room_alias: str) -> bool:
    """Return whether a room the owner account made for the alias is a server emoji room, not one made for another use."""
    response = await _get_room_state(client, room_id, room_alias, ("m.room.create",))
    if not isinstance(response, nio.RoomGetStateResponse):
        return False
    state = {(event["type"], event["state_key"]): event["content"] for event in response.events}
    create = state.get(("m.room.create", ""))
    # MindRoom Chat trusts an alias only in a local-only emoji room.
    if isinstance(create, dict) and create.get("type") == _SERVER_EMOJI_ROOM_TYPE and create.get("m.federate") is False:
        return True
    logger.error(
        "server_emoji_room_alias_taken",
        room_alias=room_alias,
        room_id=room_id,
        hint="The alias names a room MindRoom made for another use; no emoji room was created.",
    )
    return False


async def _ensure_server_emoji_room_exists(
    client: nio.AsyncClient,
    config: Config,
    runtime_paths: RuntimePaths,
    alias_localpart: str,
    full_alias: str,
) -> str | None:
    """Return the server emoji room, joining the owner account's room for the alias or creating it."""
    known_room_id = matrix_state.matrix_state_for_runtime(runtime_paths).server_emoji_room_id
    joined_room_ids = await get_joined_rooms(client) or []
    # Resolving the alias even for a joined room publishes it again when someone deleted it.
    resolution = await _resolve_managed_alias(client, full_alias, known_room_id)
    if resolution is _AliasResolution.RETRY_LATER:
        return None
    if resolution is _AliasResolution.CREATE_WITHOUT_ALIAS:
        # A room without the alias would be a second emoji room next to the one the alias names.
        logger.error("server_emoji_room_alias_taken", room_alias=full_alias, hint="No emoji room was created.")
        return None
    if isinstance(resolution, str):
        room_id = resolution
        if room_id != known_room_id and not await _is_server_emoji_room(client, room_id, full_alias):
            return None
        joined = room_id in client.rooms or room_id in joined_room_ids
        if not joined and await join_room(client, room_id) is not RoomJoinOutcome.JOINED:
            logger.warning("server_emoji_room_join_failed", room_alias=full_alias, room_id=room_id)
            return None
    else:
        name = config.server_emoji.name
        # The same shape as scripts/utilities/create_server_emoji_room.py: a hidden, local-only room any local
        # user may join, outside the room directory, holding one empty pack.
        response = await client.room_create(
            visibility=nio.RoomVisibility.private,
            alias=alias_localpart,
            name=name,
            room_type=_SERVER_EMOJI_ROOM_TYPE,
            federate=False,
            preset=nio.RoomPreset.public_chat,
            # Members may not post from the start, even when the power-level update below fails.
            power_level_override={"events_default": _MODERATOR_POWER_LEVEL},
            initial_state=[
                {
                    "type": _EMOJI_PACK_EVENT_TYPE,
                    "state_key": "",
                    "content": {"pack": {"display_name": name, "usage": ["emoticon"]}, "images": {}},
                },
            ],
        )
        if not isinstance(response, nio.RoomCreateResponse):
            logger.error("server_emoji_room_creation_failed", room_alias=full_alias, error=str(response))
            return None
        room_id = str(response.room_id)
    if known_room_id != room_id:
        update_matrix_state(runtime_paths, lambda state: state.set_server_emoji_room_id(room_id))
    return room_id


def _server_emoji_power_levels(levels: dict[str, Any], *, moderators_only: bool) -> dict[str, Any]:
    """Return power levels that let members, or only moderators, change the packs, and keep members from posting."""
    current_events = levels.get("events")
    events = dict(current_events) if isinstance(current_events, dict) else {}
    events[_EMOJI_PACK_EVENT_TYPE] = _MODERATOR_POWER_LEVEL if moderators_only else 0
    # Members join this hidden room by themselves and cannot mute it, so a message there would notify the whole server.
    # Explicit levels for message types would undercut events_default, so raise those too.
    for message_type in ("m.room.message", "m.room.encrypted"):
        if message_type in events:
            events[message_type] = max(events[message_type], _MODERATOR_POWER_LEVEL)
    events_default = max(levels.get("events_default", 0), _MODERATOR_POWER_LEVEL)
    return {**levels, "events": events, "events_default": events_default}


async def ensure_server_emoji_room(
    client: nio.AsyncClient,
    config: Config,
    runtime_paths: RuntimePaths,
) -> str | None:
    """Create and maintain the optional server custom emoji room, returning its room ID once it is ready."""
    if not config.server_emoji.enabled:
        return None

    server_name = extract_server_name_from_homeserver(client.homeserver, runtime_paths=runtime_paths)
    alias_localpart = server_emoji_alias_localpart(runtime_paths)
    full_alias = f"#{alias_localpart}:{server_name}"
    room_id = await _ensure_server_emoji_room_exists(client, config, runtime_paths, alias_localpart, full_alias)
    snapshot = (
        await read_room_state(
            client,
            room_id,
            event_types=("m.room.create", _POWER_LEVELS_EVENT_TYPE, "m.room.canonical_alias"),
        )
        if room_id is not None
        else None
    )
    if snapshot is not None:
        snapshot.require_fetched(_POWER_LEVELS_EVENT_TYPE, "m.room.canonical_alias")
    levels = snapshot.events.get((_POWER_LEVELS_EVENT_TYPE, "")) if snapshot is not None else None
    if room_id is None or snapshot is None or levels is None:
        return None

    # MindRoom Chat matches the room by its canonical alias, which deleting the alias also clears.
    canonical_alias = snapshot.events.get(("m.room.canonical_alias", ""))
    if not isinstance(canonical_alias, dict) or canonical_alias.get("alias") != full_alias:
        response = await client.room_put_state(room_id, "m.room.canonical_alias", {"alias": full_alias})
        if not isinstance(response, nio.RoomPutStateResponse):
            logger.warning(
                "server_emoji_room_alias_failed",
                room_alias=full_alias,
                room_id=room_id,
                error=str(response),
            )
            return None

    # Every other level stays as the homeserver or a room admin set it.
    desired_levels = _server_emoji_power_levels(levels, moderators_only=config.server_emoji.moderators_only)
    if desired_levels != levels:
        response = await client.room_put_state(room_id, _POWER_LEVELS_EVENT_TYPE, desired_levels)
        if not isinstance(response, nio.RoomPutStateResponse):
            logger.warning("server_emoji_room_power_levels_failed", room_id=room_id, error=str(response))
            return None
    admin_user_ids, _ = split_concrete_matrix_user_ids(config.room_defaults.admins)
    if not await ensure_room_admin_power_levels(client, room_id, admin_user_ids, snapshot=snapshot):
        logger.warning("server_emoji_room_power_levels_failed", room_id=room_id)
        return None

    logger.info("server_emoji_room_ready", room_alias=full_alias, room_id=room_id)
    return room_id


async def ensure_user_in_rooms(
    homeserver: str,
    room_ids: dict[str, str],
    runtime_paths: RuntimePaths,
    *,
    display_name: str,
) -> None:
    """Join the internal user account to every given room through an HTTP-only client.

    Args:
        homeserver: Matrix homeserver URL
        room_ids: Dict mapping room keys to room IDs
        runtime_paths: Explicit runtime context holding the saved account.
        display_name: The account's configured display name.

    """
    user = load_agent_user(INTERNAL_USER_AGENT_NAME, runtime_paths)
    if user is None:
        logger.warning("No user account found, skipping user room membership")
        return

    user.display_name = display_name
    user_client = await login_agent_http_client(homeserver, user, runtime_paths)
    try:
        logger.info("matrix_user_logged_in", user_id=user_client.user_id)
        joined_room_ids = set(await get_joined_rooms(user_client) or ())
        for room_key, room_id in room_ids.items():
            if room_id in joined_room_ids:
                continue
            join_outcome = await join_room(user_client, room_id)
            if join_outcome is RoomJoinOutcome.JOINED:
                joined_room_ids.add(room_id)
                logger.info("matrix_user_joined_room", user_id=user_client.user_id, room_id=room_id, room_key=room_key)
            else:
                logger.warning(
                    "matrix_user_room_join_failed",
                    user_id=user_client.user_id,
                    room_id=room_id,
                    room_key=room_key,
                )
    finally:
        await user_client.close()


_DM_ROOM_CACHE: dict[tuple[str, str], tuple[float, bool]] = {}
_DIRECT_ROOMS_CACHE: dict[str, tuple[float, set[str]]] = {}
_DM_ROOM_TTL: float = 300  # seconds
_DIRECT_ROOMS_TTL: float = 300  # seconds


def _dm_cache_key(client: nio.AsyncClient, room_id: str) -> tuple[str, str]:
    """Build a cache key that is scoped per user.

    DM membership via ``m.direct`` is account-specific, so room-only cache keys
    can leak incorrect results between different bot users.
    """
    return (str(client.user_id or ""), room_id)


async def _get_direct_room_ids(client: nio.AsyncClient) -> set[str] | None:
    """Get DM room IDs from the user's ``m.direct`` account data, or ``None`` when the read fails.

    Results are cached per user for ``_DIRECT_ROOMS_TTL`` seconds so that
    newly created DM rooms are picked up without a restart.
    """
    user_id = str(client.user_id or "")
    if not user_id:
        return set()

    cached = _DIRECT_ROOMS_CACHE.get(user_id)
    if cached is not None:
        ts, room_ids = cached
        if time.monotonic() - ts < _DIRECT_ROOMS_TTL:
            return room_ids

    response = await client.list_direct_rooms()
    transport = response.transport_response
    # nio parses a non-JSON error body, such as a proxy's 502 page, as an empty m.direct list.
    if (
        isinstance(response, nio.DirectRoomsResponse)
        and isinstance(transport, aiohttp.ClientResponse)
        and transport.status == 200
    ):
        direct_room_ids = {room_id for room_ids in response.rooms.values() for room_id in room_ids}
    elif isinstance(response, nio.DirectRoomsErrorResponse) and response.status_code == "M_NOT_FOUND":
        # No m.direct account data is a stable empty state for this user.
        direct_room_ids = set()
    else:
        return None
    _DIRECT_ROOMS_CACHE[user_id] = (time.monotonic(), direct_room_ids)
    return direct_room_ids


def _is_two_member_group_room(client: nio.AsyncClient, room_id: str) -> bool:
    """Check if nio models this room as an unnamed two-member group.

    Rooms with an explicit topic are excluded because DMs almost never have one,
    while small project rooms often do.
    """
    room_lookup = client.rooms
    if not isinstance(room_lookup, dict):
        return False

    room = room_lookup.get(room_id)
    if room is None or not room.is_group or room.member_count != 2:
        return False
    return not room.topic


def _has_is_direct_marker(state_events: list[dict[str, Any]]) -> bool:
    """Check ``m.room.member`` state events for the ``is_direct`` flag."""
    for event in state_events:
        if event.get("type") != "m.room.member":
            continue

        content = event.get("content")
        if isinstance(content, dict) and content.get("is_direct") is True:
            return True

    return False


async def is_dm_room(client: nio.AsyncClient, room_id: str) -> bool | None:
    """Check if a room is a Direct Message (DM) room.

    Detection uses multiple signals in this order:
    1. ``m.direct`` account data (via ``/account_data/m.direct``)
    2. Nio's in-memory room model for 2-member ad-hoc rooms
    3. Room state events with ``is_direct=true``

    Args:
        client: The Matrix client
        room_id: The room ID to check

    Returns:
        True if the room is a DM room, False if it is not, and None when the ``m.direct`` read or the room state read
        failed and the other signals do not mark the room as a DM, since the unread source alone may mark it

    """
    cache_key = _dm_cache_key(client, room_id)
    cached = _DM_ROOM_CACHE.get(cache_key)
    if cached is not None:
        ts, is_dm = cached
        if time.monotonic() - ts < _DM_ROOM_TTL:
            return is_dm

    direct_room_ids = await _get_direct_room_ids(client)
    if direct_room_ids is not None and room_id in direct_room_ids:
        _DM_ROOM_CACHE[cache_key] = (time.monotonic(), True)
        return True

    # Preserve DM-like rooms even when servers don't expose `is_direct` in state.
    if _is_two_member_group_room(client, room_id):
        _DM_ROOM_CACHE[cache_key] = (time.monotonic(), True)
        return True

    # Get the room state events, specifically member events.
    response = await read_filtered_room_state(client, room_id, ("m.room.member",))
    if not isinstance(response, nio.RoomGetStateResponse):
        return None

    is_dm = _has_is_direct_marker(response.events)
    # After a failed m.direct read only a marked room is known; nothing is cached, so the next call reads it again.
    if direct_room_ids is None:
        return is_dm or None
    _DM_ROOM_CACHE[cache_key] = (time.monotonic(), is_dm)
    return is_dm


async def filter_non_dm_rooms(client: nio.AsyncClient, room_ids: list[str]) -> list[str]:
    """Return rooms from *room_ids* that are not DM rooms, leaving out rooms whose DM status is unknown."""
    return [room_id for room_id in room_ids if await is_dm_room(client, room_id) is False]


async def _leave_room(
    client: nio.AsyncClient,
    room_id: str,
    *,
    leave_room_action: Callable[[str], Awaitable[bool]] | None,
) -> None:
    """Run one leave action and report its outcome."""
    success = await leave_room(client, room_id) if leave_room_action is None else await leave_room_action(room_id)
    if success:
        logger.info("room_left", room_id=room_id)
    else:
        logger.error("room_leave_failed", room_id=room_id)


async def _await_leave_operation(task: asyncio.Task[None]) -> asyncio.CancelledError | None:
    """Await a leave operation to completion despite caller cancellation."""
    cancellation: asyncio.CancelledError | None = None
    while True:
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            if task.done():
                task.result()
                return cancellation or exc
            cancellation = cancellation or exc
        else:
            return cancellation


async def leave_non_dm_rooms(
    client: nio.AsyncClient,
    room_ids: list[str],
    *,
    leave_room_action: Callable[[str], Awaitable[bool]] | None = None,
) -> None:
    """Leave non-DM rooms, settling each departure before continuing, and skip rooms whose DM status is unknown."""
    for room_id in room_ids:
        is_dm = await is_dm_room(client, room_id)
        if is_dm is None:
            logger.warning("dm_room_status_unknown_leave_skipped", room_id=room_id)
            continue
        if is_dm:
            logger.debug("dm_room_preserved", room_id=room_id)
            continue
        operation = asyncio.create_task(
            _leave_room(
                client,
                room_id,
                leave_room_action=leave_room_action,
            ),
            name="matrix_leave_room",
        )
        cancellation = await _await_leave_operation(operation)
        if cancellation is not None:
            raise cancellation
