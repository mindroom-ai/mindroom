"""Matrix room administration helpers."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Awaitable, Callable, Iterable, Mapping, MutableMapping
from enum import StrEnum
from http import HTTPStatus
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import aiohttp
import nio

from mindroom.logging_config import get_logger
from mindroom.matrix.event_types import (
    ACTIVE_RUNS_EVENT_TYPE,
    AUTO_APPROVE_WINDOWS_EVENT_TYPE,
    BACKGROUND_JOBS_EVENT_TYPE,
    CALL_MEMBER_EVENT_TYPE,
    MINDROOM_ACCOUNTS_EVENT_TYPE,
    MINDROOM_SERVER_EVENT_TYPE,
)
from mindroom.matrix.filtered_state import read_filtered_room_state
from mindroom.matrix.joined_members import read_joined_members
from mindroom.matrix.room_power import ROOM_ADMIN_POWER_LEVEL, has_privileged_creators, user_power_level
from mindroom.matrix.room_reconciliation import RoomStateSnapshot, read_room_creators, read_state_event
from mindroom.matrix.state import resolve_room_id
from mindroom.matrix.state_failures import (
    StateFailure,
    is_transient_homeserver_status,
    response_http_status,
    state_failure,
)
from mindroom.thread_tags import THREAD_TAGS_EVENT_TYPE

if TYPE_CHECKING:
    from mindroom.config.matrix import RoomDirectoryVisibility, RoomJoinRule
    from mindroom.constants import RuntimePaths

logger = get_logger(__name__)

_POWER_LEVELS_EVENT_TYPE = "m.room.power_levels"
# A Matrix errcode such as M_FORBIDDEN; anything else in that field may be free text, which is not repeated.
_MATRIX_ERRCODE = re.compile(r"[A-Za-z0-9_.]{1,64}")
_ROOM_ENCRYPTION_EVENT_TYPE = "m.room.encryption"
_ROOM_ENCRYPTION_CONTENT = {"algorithm": "m.megolm.v1.aes-sha2"}
_DEFAULT_STATE_EVENT_POWER_LEVEL = 50
_DEFAULT_USER_POWER_LEVEL = 0
_POWER_USER_POWER_LEVEL = 50

_MANAGED_ROOM_EVENT_POWER_LEVELS = {
    THREAD_TAGS_EVENT_TYPE: 0,
    CALL_MEMBER_EVENT_TYPE: 0,
    # Matrix lets a user write a state key that starts with @ only when it is that user's own ID.
    BACKGROUND_JOBS_EVENT_TYPE: 0,
    ACTIVE_RUNS_EVENT_TYPE: 0,
    MINDROOM_SERVER_EVENT_TYPE: 0,
    # The room's steward publishes the room's !auto_approve windows and MindRoom accounts, with whatever power it has.
    AUTO_APPROVE_WINDOWS_EVENT_TYPE: 0,
    MINDROOM_ACCOUNTS_EVENT_TYPE: 0,
}
_TERMINAL_ROOM_JOIN_ERROR_CODES = frozenset(
    {
        "M_BAD_STATE",
        "M_GUEST_ACCESS_FORBIDDEN",
        "M_UNRECOGNIZED",
    },
)


class RoomJoinOutcome(StrEnum):
    """Typed outcome for one Matrix room join attempt."""

    JOINED = "joined"
    ACCESS_DENIED = "access_denied"
    RETRYABLE_FAILURE = "retryable_failure"
    TERMINAL_FAILURE = "terminal_failure"


async def invite_to_room(
    client: nio.AsyncClient,
    room_id: str,
    user_id: str,
    *,
    reason: str | None = None,
) -> bool:
    """Invite a user to a room, with a ``reason`` the invitee reads before deciding to join."""
    if reason is None:
        response = await client.room_invite(room_id, user_id)
    else:
        # nio's room_invite sends no reason.
        response = await client._send(
            nio.RoomInviteResponse,
            "POST",
            nio.Api._build_path(["rooms", room_id, "invite"], {"access_token": client.access_token}),
            nio.Api.to_json({"user_id": user_id, "reason": reason}),
        )
    if isinstance(response, nio.RoomInviteResponse):
        logger.info("matrix_room_invited", room_id=room_id, user_id=user_id)
        return True
    logger.error("matrix_room_invite_failed", room_id=room_id, user_id=user_id, error=str(response))
    return False


async def kick_from_room(client: nio.AsyncClient, room_id: str, user_id: str) -> bool:
    """Remove a user from a room, which also withdraws a pending invitation."""
    response = await client.room_kick(room_id, user_id)
    if isinstance(response, nio.RoomKickResponse):
        logger.info("matrix_room_kicked", room_id=room_id, user_id=user_id)
        return True
    logger.error("matrix_room_kick_failed", room_id=room_id, user_id=user_id, error=str(response))
    return False


async def admin_join_room_user(client: nio.AsyncClient, room_id: str, user_id: str) -> bool:
    """Join one user through the Synapse-compatible admin API without changing invites."""
    return await admin_join_room_user_failure(client, room_id, user_id) is None


async def admin_join_room_user_failure(client: nio.AsyncClient, room_id: str, user_id: str) -> str | None:
    """Join one user like `admin_join_room_user`; return None, or why it failed.

    The reason is a phrase such as `answered HTTP 403 M_FORBIDDEN` or `had no access token`. It names only the HTTP
    status and a well-formed Matrix errcode, never the response's free text.
    """
    if not client.access_token:
        return "had no access token"
    path = f"/_synapse/admin/v1/join/{quote(room_id, safe='')}"
    response = await client.send(
        "POST",
        path,
        data=json.dumps({"user_id": user_id}),
        headers={
            "Authorization": f"Bearer {client.access_token}",
            "Content-Type": "application/json",
        },
    )
    try:
        if 200 <= response.status < 300:
            return None
        try:
            body = await response.json(content_type=None)
        except Exception:
            # A body that cannot be read or parsed, however it fails, still leaves the status to report.
            body = None
    finally:
        response.release()
    errcode = body.get("errcode") if isinstance(body, dict) else None
    if isinstance(errcode, str) and _MATRIX_ERRCODE.fullmatch(errcode):
        return f"answered HTTP {response.status} {errcode}"
    return f"answered HTTP {response.status}"


def _create_room_initial_state(
    client: nio.AsyncClient,
    power_users: list[str] | None,
    admin_users: list[str] | None,
    *,
    encrypted: bool,
    creators: frozenset[str],
    invite_power_level: int | None = None,
) -> list[dict[str, Any]]:
    """Build the initial state events for one managed room creation.

    ``creators`` are the users the new room's version gives unlimited power, which it forbids listing.
    """
    power_level_content: dict[str, Any] = {
        "users_default": _DEFAULT_USER_POWER_LEVEL,
        "state_default": _DEFAULT_STATE_EVENT_POWER_LEVEL,
        "events": dict(_MANAGED_ROOM_EVENT_POWER_LEVELS),
    }
    if invite_power_level is not None:
        power_level_content["invite"] = invite_power_level
    users: dict[str, int] = {}
    if power_users:
        users.update(dict.fromkeys(power_users, _POWER_USER_POWER_LEVEL))
    if admin_users:
        users.update(dict.fromkeys(admin_users, ROOM_ADMIN_POWER_LEVEL))
    if client.user_id:
        users[client.user_id] = ROOM_ADMIN_POWER_LEVEL
    users = {user_id: level for user_id, level in users.items() if user_id not in creators}
    if users:
        power_level_content["users"] = users
    initial_state: list[dict[str, Any]] = [{"type": _POWER_LEVELS_EVENT_TYPE, "content": power_level_content}]
    if encrypted:
        initial_state.append(
            {"type": _ROOM_ENCRYPTION_EVENT_TYPE, "state_key": "", "content": dict(_ROOM_ENCRYPTION_CONTENT)},
        )
    return initial_state


async def _new_room_version(client: nio.AsyncClient) -> str | None:
    """Return the room version the homeserver creates rooms with, or None when it does not say."""
    if not client.access_token:
        return None
    try:
        response = await client.send(
            "GET",
            "/_matrix/client/v3/capabilities",
            headers={"Authorization": f"Bearer {client.access_token}"},
        )
        try:
            if response.status != HTTPStatus.OK:
                return None
            payload = await response.json()
        finally:
            response.release()
    except (aiohttp.ClientError, TimeoutError, ValueError):
        # Creation then leaves the version to the server, as it did before capabilities were read.
        logger.warning("matrix_capabilities_unreadable", exc_info=True)
        return None
    capabilities = payload.get("capabilities") if isinstance(payload, dict) else None
    room_versions = capabilities.get("m.room_versions") if isinstance(capabilities, dict) else None
    default = room_versions.get("default") if isinstance(room_versions, dict) else None
    return default if isinstance(default, str) else None


async def create_room(
    client: nio.AsyncClient,
    name: str,
    alias: str | None = None,
    topic: str | None = None,
    power_users: list[str] | None = None,
    admin_users: list[str] | None = None,
    *,
    encrypted: bool = False,
    initial_state: list[dict[str, Any]] | None = None,
    invite_power_level: int | None = None,
) -> str | None:
    """Create a new Matrix room."""
    room_config: dict[str, Any] = {"name": name}
    if alias:
        room_config["alias"] = alias
    if topic:
        room_config["topic"] = topic
    # Pin the version the initial power levels are built for, so the server cannot pick another.
    room_version = await _new_room_version(client)
    creators = frozenset()
    if room_version is not None:
        room_config["room_version"] = room_version
        if has_privileged_creators(room_version) and client.user_id:
            creators = frozenset({client.user_id})
    room_config["initial_state"] = _create_room_initial_state(
        client,
        power_users,
        admin_users,
        encrypted=encrypted,
        creators=creators,
        invite_power_level=invite_power_level,
    )
    if initial_state:
        room_config["initial_state"].extend(initial_state)

    response = await client.room_create(**room_config)
    if isinstance(response, nio.RoomCreateResponse):
        logger.info("matrix_room_created", room_id=str(response.room_id), name=name)
        room_id = str(response.room_id)
        if power_users:
            for user_id in power_users:
                if user_id != client.user_id:
                    await invite_to_room(client, room_id, user_id)
        return room_id
    logger.error("matrix_room_creation_failed", name=name, error=str(response))
    return None


async def room_encryption_enabled(
    client: nio.AsyncClient,
    room_id: str,
    *,
    snapshot: RoomStateSnapshot | None = None,
) -> bool | None:
    """Return whether a room has encryption enabled, or None when the state is unreadable."""
    response = await read_state_event(client, room_id, _ROOM_ENCRYPTION_EVENT_TYPE, snapshot=snapshot)
    if isinstance(response, nio.RoomGetStateEventResponse):
        return True
    if isinstance(response, nio.RoomGetStateEventError) and state_failure(response) is StateFailure.MISSING:
        return False
    logger.warning("matrix_room_encryption_state_unreadable", room_id=room_id, error=str(response))
    return None


async def ensure_room_encryption_enabled(
    client: nio.AsyncClient,
    room_id: str,
    *,
    snapshot: RoomStateSnapshot | None = None,
) -> bool:
    """Enable Matrix encryption on a room if it is not already enabled.

    Enabling encryption is irreversible; this helper never disables it.
    Returns whether the room is encrypted after the call.
    """
    return await room_encryption_enable_failure(client, room_id, snapshot=snapshot) is None


async def room_encryption_enable_failure(
    client: nio.AsyncClient,
    room_id: str,
    *,
    snapshot: RoomStateSnapshot | None = None,
    put_state: Callable[..., Awaitable[nio.RoomPutStateResponse | nio.RoomPutStateError | None]] | None = None,
) -> str | None:
    """Enable encryption like `ensure_room_encryption_enabled`; return None once encrypted, or why not.

    A client that only answers writes through ``put_state``, the room steward's, whose None (no steward) is the
    empty reason. A refusal is the homeserver's errcode and reason, such as `M_FORBIDDEN: Encryption is disabled on
    this homeserver.`, which tells a server that refuses encryption apart from missing room permission.
    """
    enabled = await room_encryption_enabled(client, room_id, snapshot=snapshot)
    if enabled:
        return None
    if enabled is None:
        return "the room's encryption state could not be read"
    write = put_state or client.room_put_state
    response = await write(room_id, _ROOM_ENCRYPTION_EVENT_TYPE, dict(_ROOM_ENCRYPTION_CONTENT))
    if isinstance(response, nio.RoomPutStateResponse):
        cached_room = client.rooms.get(room_id)
        if cached_room is not None:
            # nio only encrypts sends once the cached room flips encrypted, which
            # normally happens on the next sync; flip it now so replies sent inside
            # the sync window (e.g. the `!encrypt` confirmation) are not plaintext.
            cached_room.encrypted = True
        logger.info("matrix_room_encryption_enabled", room_id=room_id)
        return None
    # A refusal the homeserver states, such as an account without the power, is expected and told to the person.
    refused = isinstance(response, nio.RoomPutStateError) and state_failure(response) is StateFailure.REFUSED
    log = logger.warning if refused else logger.error
    log("matrix_room_encryption_enable_failed", room_id=room_id, error=str(response))
    return "" if response is None else _describe_matrix_response_error(response)


def _with_event_power_level(
    power_levels_content: dict[str, Any],
    event_type: str,
    power_level: int,
) -> dict[str, Any]:
    """Return power-level content with one event-type override applied."""
    next_content = dict(power_levels_content)
    existing_events = power_levels_content.get("events")
    next_events = dict(existing_events) if isinstance(existing_events, dict) else {}
    next_events[event_type] = power_level
    next_content["events"] = next_events
    return next_content


async def ensure_managed_room_power_levels(  # noqa: PLR0911 - each unsafe Matrix state is a separate fail-closed exit
    client: nio.AsyncClient,
    room_id: str,
    admin_user_ids: Iterable[str] = (),
    *,
    snapshot: RoomStateSnapshot | None = None,
    creators: frozenset[str] | None = None,
) -> bool:
    """Reconcile managed-room power levels with one read-modify-write.

    Applies the PL0 state events used by MindRoom clients and grants configured
    room admins power level 100 in one conditional PUT.
    """
    current_response = await read_state_event(client, room_id, _POWER_LEVELS_EVENT_TYPE, snapshot=snapshot)
    if not isinstance(current_response, nio.RoomGetStateEventResponse):
        logger.error(
            "Failed to read room power levels for managed room reconciliation",
            room_id=room_id,
            error=_describe_matrix_response_error(current_response),
        )
        return False
    if not isinstance(current_response.content, dict):
        logger.error(
            "Room power levels state has unexpected content shape",
            room_id=room_id,
            content=current_response.content,
        )
        return False
    current_content = current_response.content
    if creators is None:
        creators = await read_room_creators(client, room_id, snapshot=snapshot)
    if creators is None:
        return False

    desired_content = current_content
    for event_type, power_level in _MANAGED_ROOM_EVENT_POWER_LEVELS.items():
        desired_content = _with_event_power_level(desired_content, event_type, power_level)
    concrete_admin_ids = {user_id for user_id in admin_user_ids if user_id}
    desired_content = _with_room_admin_power_levels(desired_content, concrete_admin_ids, creators)
    if desired_content == current_content:
        logger.debug(
            "Managed room power levels already configured",
            room_id=room_id,
            admin_user_ids=sorted(concrete_admin_ids),
        )
        return True

    if snapshot is not None:
        # Topics and other policy operations may have awaited since this snapshot.
        # A required read-modify-write must preserve current grants, not restore old ones.
        # The create event is immutable, so the snapshot's creators stay current.
        return await ensure_managed_room_power_levels(client, room_id, concrete_admin_ids, creators=creators)

    response = await client.room_put_state(
        room_id=room_id,
        event_type=_POWER_LEVELS_EVENT_TYPE,
        content=desired_content,
    )
    if isinstance(response, nio.RoomPutStateResponse):
        logger.info(
            "Updated managed room power levels",
            room_id=room_id,
            admin_user_ids=sorted(concrete_admin_ids),
        )
        return True

    logger.error(
        "Failed to update managed room power levels",
        room_id=room_id,
        admin_user_ids=sorted(concrete_admin_ids),
        error=_describe_matrix_response_error(response),
        hint="Ensure the service account is joined and can update m.room.power_levels.",
    )
    return False


def _with_room_admin_power_levels(
    power_levels_content: dict[str, Any],
    user_ids: Iterable[str],
    creators: frozenset[str],
) -> dict[str, Any]:
    """Return power-level content with users promoted to room admin, never lowering anyone.

    Use effective power so admins who inherit it need no override. Privileged creators
    already have unlimited power, and listing them would be rejected.
    """
    promotions = {
        user_id: ROOM_ADMIN_POWER_LEVEL
        for user_id in sorted(set(user_ids))
        if user_power_level(power_levels_content, user_id, creators) < ROOM_ADMIN_POWER_LEVEL
    }
    if not promotions:
        return power_levels_content
    existing_users = power_levels_content.get("users")
    return {
        **power_levels_content,
        "users": {**(existing_users if isinstance(existing_users, dict) else {}), **promotions},
    }


async def room_admin_power_user(  # noqa: PLR0911 - each unsafe Matrix state is a separate fail-closed exit
    client: nio.AsyncClient,
    room_id: str,
    user_ids: Iterable[str],
) -> str | None:
    """Return the first supplied user ID with Matrix room admin power."""
    concrete_user_ids = list(dict.fromkeys(user_id for user_id in user_ids if user_id))
    if not concrete_user_ids:
        return None

    try:
        current_response = await client.room_get_state_event(room_id, _POWER_LEVELS_EVENT_TYPE)
    except Exception as exc:  # fail closed for chat-admin checks
        logger.warning("Failed to read room power levels for admin check", room_id=room_id, error=str(exc))
        return None

    if not isinstance(current_response, nio.RoomGetStateEventResponse):
        logger.warning(
            "Room power levels unavailable for admin check",
            room_id=room_id,
            user_ids=sorted(concrete_user_ids),
            error=_describe_matrix_response_error(current_response),
        )
        return None
    if not isinstance(current_response.content, dict):
        logger.warning(
            "Room power levels state has unexpected content shape for admin check",
            room_id=room_id,
            user_ids=sorted(concrete_user_ids),
            content=current_response.content,
        )
        return None

    # Room version 12 never lists its creators, whose power is unlimited; they are read only for a user who
    # lacks listed admin power, and in candidate order, so the first qualifying user is still the one returned.
    creators: frozenset[str] | None = None
    for user_id in concrete_user_ids:
        if user_power_level(current_response.content, user_id) >= ROOM_ADMIN_POWER_LEVEL:
            return user_id
        if creators is None:
            creators = await read_room_creators(client, room_id) or frozenset()
        if user_id in creators:
            return user_id
    return None


async def ensure_room_admin_power_levels(  # noqa: PLR0911 - each unsafe Matrix state is a separate fail-closed exit
    client: nio.AsyncClient,
    room_id: str,
    user_ids: Iterable[str],
    *,
    snapshot: RoomStateSnapshot | None = None,
    write_allowed: Callable[[], bool] | None = None,
    creators: frozenset[str] | None = None,
) -> bool:
    """Grant Matrix room admin power while respecting a caller's live write authority."""
    concrete_user_ids = {user_id for user_id in user_ids if user_id}
    if not concrete_user_ids:
        return True

    current_response = await read_state_event(client, room_id, _POWER_LEVELS_EVENT_TYPE, snapshot=snapshot)
    if not isinstance(current_response, nio.RoomGetStateEventResponse) or not isinstance(
        current_response.content,
        dict,
    ):
        logger.error(
            "Failed to read valid room power levels for admin reconciliation",
            room_id=room_id,
            user_ids=sorted(concrete_user_ids),
            error=_describe_matrix_response_error(current_response),
        )
        return False
    current_content = current_response.content
    if creators is None:
        creators = await read_room_creators(client, room_id, snapshot=snapshot)
    if creators is None:
        return False
    desired_content = _with_room_admin_power_levels(current_content, concrete_user_ids, creators)
    if desired_content == current_content:
        logger.debug(
            "Room admins already have sufficient power",
            room_id=room_id,
            user_ids=sorted(concrete_user_ids),
            power_level=ROOM_ADMIN_POWER_LEVEL,
        )
        return True

    if snapshot is not None:
        return await ensure_room_admin_power_levels(
            client,
            room_id,
            concrete_user_ids,
            write_allowed=write_allowed,
            creators=creators,
        )

    if write_allowed is not None and not write_allowed():
        return False

    response = await client.room_put_state(
        room_id=room_id,
        event_type=_POWER_LEVELS_EVENT_TYPE,
        content=desired_content,
    )
    if isinstance(response, nio.RoomPutStateResponse):
        logger.info(
            "Updated room power levels for admins",
            room_id=room_id,
            user_ids=sorted(concrete_user_ids),
            power_level=ROOM_ADMIN_POWER_LEVEL,
        )
        return True

    logger.error(
        "Failed to update room power levels for admins",
        room_id=room_id,
        user_ids=sorted(concrete_user_ids),
        error=_describe_matrix_response_error(response),
        hint="Ensure the service account is joined and can update m.room.power_levels.",
    )
    return False


async def create_space(
    client: nio.AsyncClient,
    name: str,
    alias: str | None = None,
    topic: str | None = None,
) -> str | None:
    """Create a private Matrix Space."""
    room_config: dict[str, Any] = {
        "name": name,
        "space": True,
        "preset": nio.RoomPreset.private_chat,
    }
    if alias:
        room_config["alias"] = alias
    if topic:
        room_config["topic"] = topic

    response = await client.room_create(**room_config)
    if isinstance(response, nio.RoomCreateResponse):
        logger.info("matrix_space_created", room_id=str(response.room_id), name=name)
        return str(response.room_id)

    logger.error("matrix_space_creation_failed", name=name, error=str(response))
    return None


def _describe_matrix_response_error(response: object) -> str:
    """Convert a Matrix response object into a concise error string."""
    if isinstance(response, nio.ErrorResponse):
        if response.status_code and response.message:
            # Tuwunel already prefixes the errcode to its message.
            if str(response.message).startswith(f"{response.status_code}:"):
                return str(response.message)
            return f"{response.status_code}: {response.message}"
        if response.status_code:
            return str(response.status_code)
        if response.message:
            return str(response.message)
    return str(response)


async def _get_room_join_rule(
    client: nio.AsyncClient,
    room_id: str,
    *,
    snapshot: RoomStateSnapshot | None = None,
) -> str | None:
    """Read the current join rule from room state."""
    response = await read_state_event(client, room_id, "m.room.join_rules", snapshot=snapshot)
    if isinstance(response, nio.RoomGetStateEventResponse):
        join_rule = response.content.get("join_rule")
        if isinstance(join_rule, str):
            return join_rule
        logger.warning(
            "Room join rule state missing expected 'join_rule' field",
            room_id=room_id,
            content=response.content,
        )
        return None

    logger.warning(
        "Failed to read room join rule",
        room_id=room_id,
        error=_describe_matrix_response_error(response),
    )
    return None


async def _set_room_join_rule(
    client: nio.AsyncClient,
    room_id: str,
    join_rule: RoomJoinRule,
) -> bool:
    """Write the room join rule state event."""
    response = await client.room_put_state(
        room_id=room_id,
        event_type="m.room.join_rules",
        content={"join_rule": join_rule},
    )
    if isinstance(response, nio.RoomPutStateResponse):
        logger.info("Updated room join rule", room_id=room_id, join_rule=join_rule)
        return True

    logger.warning(
        "Failed to set room join rule",
        room_id=room_id,
        join_rule=join_rule,
        error=_describe_matrix_response_error(response),
        hint=(
            "Ensure the service account is joined to the room and has enough power "
            "to send m.room.join_rules state events."
        ),
    )
    return False


async def ensure_room_join_rule(
    client: nio.AsyncClient,
    room_id: str,
    target_join_rule: RoomJoinRule,
    *,
    snapshot: RoomStateSnapshot | None = None,
) -> bool:
    """Ensure a room has the desired join rule."""
    current_join_rule = await _get_room_join_rule(client, room_id, snapshot=snapshot)
    if current_join_rule == target_join_rule:
        logger.debug("Room join rule already configured", room_id=room_id, join_rule=target_join_rule)
        return True
    return await _set_room_join_rule(client, room_id, target_join_rule)


async def _get_room_directory_visibility(client: nio.AsyncClient, room_id: str) -> str | None:
    """Read the current room directory visibility."""
    response = await client.room_get_visibility(room_id)
    if isinstance(response, nio.RoomGetVisibilityResponse):
        return str(response.visibility)

    logger.warning(
        "Failed to read room directory visibility",
        room_id=room_id,
        error=_describe_matrix_response_error(response),
    )
    return None


async def _set_room_directory_visibility(
    client: nio.AsyncClient,
    room_id: str,
    visibility: RoomDirectoryVisibility,
) -> bool:
    """Set room visibility in the server room directory."""
    if not client.access_token:
        logger.warning(
            "Cannot set room directory visibility without access token",
            room_id=room_id,
            visibility=visibility,
        )
        return False

    _method, path = nio.Api.room_get_visibility(room_id)
    payload = json.dumps({"visibility": visibility})
    response = await client.send(
        "PUT",
        path,
        data=payload,
        headers={
            "Authorization": f"Bearer {client.access_token}",
            "Content-Type": "application/json",
        },
    )
    if 200 <= response.status < 300:
        response.release()
        logger.info("Updated room directory visibility", room_id=room_id, visibility=visibility)
        return True

    error_text = await response.text()
    response.release()
    hint = (
        "Ensure the service account is a room moderator/admin; Synapse requires sufficient "
        "power in the room to edit directory entries."
        if response.status == 403
        else "Check homeserver logs and Matrix API response for details."
    )
    logger.warning(
        "Failed to set room directory visibility",
        room_id=room_id,
        visibility=visibility,
        http_status=response.status,
        error=error_text,
        hint=hint,
    )
    return False


async def ensure_room_directory_visibility(
    client: nio.AsyncClient,
    room_id: str,
    target_visibility: RoomDirectoryVisibility,
) -> bool:
    """Ensure a room has the desired directory visibility."""
    current_visibility = await _get_room_directory_visibility(client, room_id)
    if current_visibility == target_visibility:
        logger.debug("Room directory visibility already configured", room_id=room_id, visibility=target_visibility)
        return True
    return await _set_room_directory_visibility(client, room_id, target_visibility)


async def ensure_room_name(
    client: nio.AsyncClient,
    room_id: str,
    name: str,
    *,
    snapshot: RoomStateSnapshot | None = None,
) -> bool:
    """Ensure a room or Space has the desired display name."""
    current_response = await read_state_event(client, room_id, "m.room.name", snapshot=snapshot)
    if isinstance(current_response, nio.RoomGetStateEventResponse) and current_response.content.get("name") == name:
        logger.debug("Room name already configured", room_id=room_id, name=name)
        return True

    response = await client.room_put_state(
        room_id=room_id,
        event_type="m.room.name",
        content={"name": name},
    )
    if isinstance(response, nio.RoomPutStateResponse):
        logger.info("Updated room name", room_id=room_id, name=name)
        return True

    logger.error(
        "Failed to update room name",
        room_id=room_id,
        name=name,
        error=_describe_matrix_response_error(response),
    )
    return False


async def add_room_to_space(
    client: nio.AsyncClient,
    space_id: str,
    room_id: str,
    via_server_name: str,
    *,
    snapshot: RoomStateSnapshot | None = None,
    personal_room: bool = False,
    write_allowed: Callable[[], bool] | None = None,
) -> bool:
    """Reconcile a managed Space link or create a non-suggested personal link without replacing valid state."""
    desired_content = {
        "via": [via_server_name],
        "suggested": not personal_room,
    }

    current_response = await read_state_event(client, space_id, "m.space.child", room_id, snapshot=snapshot)
    if isinstance(current_response, nio.RoomGetStateEventResponse):
        via = current_response.content.get("via")
        if current_response.content == desired_content or (
            personal_room
            and isinstance(via, list)
            and via
            and all(isinstance(server, str) and server for server in via)
        ):
            logger.debug("Room already linked under root space", space_id=space_id, room_id=room_id)
            return True
    elif personal_room and state_failure(current_response) is not StateFailure.MISSING:
        return False

    if write_allowed is not None and not write_allowed():
        return False

    response = await client.room_put_state(
        room_id=space_id,
        event_type="m.space.child",
        content=desired_content,
        state_key=room_id,
    )
    if isinstance(response, nio.RoomPutStateResponse):
        logger.info("Linked room under root space", space_id=space_id, room_id=room_id)
        return True

    logger.error(
        "Failed to link room under root space",
        space_id=space_id,
        room_id=room_id,
        error=_describe_matrix_response_error(response),
    )
    return False


async def join_room(client: nio.AsyncClient, room_id: str) -> RoomJoinOutcome:
    """Join a Matrix room and classify explicit terminal server rejections."""
    response = await client.join(room_id)
    if isinstance(response, nio.JoinResponse):
        rooms = client.rooms
        if isinstance(rooms, MutableMapping) and response.room_id not in rooms:
            rooms[response.room_id] = nio.MatrixRoom(
                room_id=response.room_id,
                own_user_id=client.user_id or "",
            )
        logger.info("matrix_room_joined", room_id=room_id)
        return RoomJoinOutcome.JOINED
    if isinstance(response, nio.JoinError) and response.status_code in _TERMINAL_ROOM_JOIN_ERROR_CODES:
        outcome = RoomJoinOutcome.TERMINAL_FAILURE
    elif isinstance(response, nio.JoinError) and response.status_code == "M_FORBIDDEN":
        outcome = RoomJoinOutcome.ACCESS_DENIED
    else:
        outcome = RoomJoinOutcome.RETRYABLE_FAILURE
    logger.warning(
        "matrix_room_join_failed",
        room_id=room_id,
        error=str(response),
        outcome=outcome.value,
    )
    return outcome


async def resolve_room_reference(
    client: nio.AsyncClient,
    room_ref: str,
    runtime_paths: RuntimePaths,
) -> str | nio.RoomResolveAliasError | None:
    """Return the room ID a room ID, room key, or alias names, or the homeserver's answer to an alias it cannot resolve.

    Rooms MindRoom created resolve from its own record, because any account may repoint an alias.
    Any other alias resolves through the room directory, and a room key with no recorded room names no room yet.
    """
    room_id = resolve_room_id(room_ref, runtime_paths)
    if room_id.startswith("!"):
        return room_id
    if not room_id.startswith("#"):
        return None
    response = await client.room_resolve_alias(room_id)
    return response.room_id if isinstance(response, nio.RoomResolveAliasResponse) else response


async def get_room_members(
    client: nio.AsyncClient,
    room_id: str,
    *,
    failure_level: Callable[[bool], int] = lambda _: logging.WARNING,
) -> set[str] | None:
    """Get the current members of a room, or ``None`` when the fetch fails."""
    try:
        response = await read_joined_members(client, room_id)
    except nio.LocalProtocolError as error:
        # The durable client can refuse a roster that concurrent membership changes made stale.
        response = error
    if isinstance(response, nio.JoinedMembersResponse):
        return {member.user_id for member in response.members}
    logger.log(failure_level(False), "matrix_room_members_fetch_failed", room_id=room_id, error=str(response))
    return None


async def get_room_membership(client: nio.AsyncClient, room_id: str, user_id: str) -> str | None:
    """Return a user's membership of a room from its state, such as ``invite`` or ``leave``, or ``None`` if unreadable."""
    response = await client.room_get_state_event(room_id, "m.room.member", user_id)
    if isinstance(response, nio.RoomGetStateEventResponse):
        membership = response.content.get("membership")
        return membership if isinstance(membership, str) else None
    logger.warning("matrix_room_membership_fetch_failed", room_id=room_id, user_id=user_id, error=str(response))
    return None


async def names_canonical_parent(client: nio.AsyncClient, room_id: str, parent_id: str) -> bool:
    """Return whether a room names `parent_id` as its canonical parent with `m.space.parent`."""
    response = await client.room_get_state_event(room_id, "m.space.parent", parent_id)
    return isinstance(response, nio.RoomGetStateEventResponse) and is_canonical_parent(response.content)


def is_canonical_parent(content: Mapping[str, object]) -> bool:
    """Return whether `m.space.parent` content names its room as the canonical parent."""
    return content.get("canonical") is True and bool(content.get("via"))


async def get_joined_rooms(client: nio.AsyncClient) -> list[str] | None:
    """Get all rooms the client has joined."""
    response = await client.joined_rooms()
    if isinstance(response, nio.JoinedRoomsResponse):
        return list(response.rooms)
    http_status = response_http_status(response)
    log = logger.warning if is_transient_homeserver_status(http_status) else logger.error
    log("matrix_joined_rooms_fetch_failed", error=str(response), http_status=http_status)
    return None


async def get_room_name(client: nio.AsyncClient, room_id: str) -> str:
    """Get the display name of a Matrix room."""
    response = await client.room_get_state_event(room_id, "m.room.name")
    if isinstance(response, nio.RoomGetStateEventResponse) and response.content.get("name"):
        return str(response.content["name"])

    response = await read_filtered_room_state(client, room_id, ("m.room.name", "m.room.member"))
    if not isinstance(response, nio.RoomGetStateResponse):
        return "Unnamed Room"

    for event in response.events:
        if event.get("type") == "m.room.name" and event.get("content", {}).get("name"):
            return str(event["content"]["name"])

    members = [
        event.get("content", {}).get("displayname", event.get("state_key", ""))
        for event in response.events
        if event.get("type") == "m.room.member"
        and event.get("content", {}).get("membership") == "join"
        and event.get("state_key") != client.user_id
    ]

    if len(members) == 1:
        return f"DM with {members[0]}"
    if members:
        return f"Room with {', '.join(members[:3])}" + (" and others" if len(members) > 3 else "")
    return "Unnamed Room"


async def leave_room(client: nio.AsyncClient, room_id: str) -> bool:
    """Leave a Matrix room."""
    response = await client.room_leave(room_id)
    if isinstance(response, nio.RoomLeaveResponse):
        logger.info("matrix_room_left", room_id=room_id)
        return True
    logger.error("matrix_room_leave_failed", room_id=room_id, error=str(response))
    return False


__all__ = [
    "RoomJoinOutcome",
    "add_room_to_space",
    "admin_join_room_user",
    "admin_join_room_user_failure",
    "create_room",
    "create_space",
    "ensure_managed_room_power_levels",
    "ensure_room_admin_power_levels",
    "ensure_room_directory_visibility",
    "ensure_room_encryption_enabled",
    "ensure_room_join_rule",
    "ensure_room_name",
    "get_joined_rooms",
    "get_room_members",
    "get_room_membership",
    "get_room_name",
    "invite_to_room",
    "is_canonical_parent",
    "join_room",
    "kick_from_room",
    "leave_room",
    "names_canonical_parent",
    "resolve_room_reference",
    "room_admin_power_user",
    "room_encryption_enable_failure",
    "room_encryption_enabled",
]
