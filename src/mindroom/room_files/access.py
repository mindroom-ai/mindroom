"""Shared fail-closed authorization for HTTP and native tool calls."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import nio

from mindroom.plugin_http import RoomPower
from mindroom.room_files.models import (
    MODERATOR_POWER_LEVEL,
    RoomAccess,
    RoomAccessForbiddenError,
    RoomAccessUnavailableError,
    RoomEncryptedError,
)

if TYPE_CHECKING:
    from collections.abc import Collection

__all__ = [
    "authorize_room_access",
    "encryption_state_unavailable",
    "require_purge_permission",
    "require_write_permission",
]

_AUTH_TYPES = {"m.room.create", "m.room.power_levels", "m.room.encryption"}
_CREATE_KEY = ("m.room.create", "")


def encryption_state_unavailable() -> RoomAccessUnavailableError:
    """Report unknown encryption state, never interpreting it as plaintext."""
    return RoomAccessUnavailableError(
        "encryption_state_unavailable",
        "The room's encryption state could not be verified.",
    )


def require_write_permission(access: RoomAccess) -> None:
    """Require the actor to be allowed to send room messages."""
    if not access.may_write:
        msg = "write_forbidden"
        raise RoomAccessForbiddenError(msg, "You may not change files in this room.")


def _state_key(event: object) -> tuple[str, str]:
    if not isinstance(event, Mapping) or not isinstance(event_type := event.get("type"), str):
        raise encryption_state_unavailable()
    if not isinstance(key := event.get("state_key"), str):
        if event_type == "m.room.encryption":
            raise RoomEncryptedError
        raise encryption_state_unavailable()
    if event_type != "m.room.encryption" and not isinstance(event.get("content"), dict):
        raise encryption_state_unavailable()
    return event_type, key


def _plaintext_power(state_response: nio.RoomGetStateResponse) -> RoomPower:
    auth_keys: set[tuple[str, str]] = set()
    create = None
    encrypted = False
    for event in state_response.events:
        event_type, key = _state_key(event)
        # Even a stray state key or malformed content cannot make a room plaintext.
        encrypted |= event_type == "m.room.encryption"
        if event_type in _AUTH_TYPES:
            if (event_type, key) in auth_keys:
                raise encryption_state_unavailable()
            auth_keys.add((event_type, key))
        if (event_type, key) == _CREATE_KEY:
            create = event
    if encrypted:
        raise RoomEncryptedError
    if create is None:
        raise encryption_state_unavailable()
    # Only the canonical create event may grant v12 creator power.
    try:
        power = RoomPower.from_state_events(
            state_response.room_id,
            [create, *(e for e in state_response.events if e is not create)],
        )
    except ValueError:
        raise encryption_state_unavailable() from None
    if power is None:
        raise encryption_state_unavailable()
    return power


def authorize_room_access(
    room_id: str,
    actor_id: str,
    members: Mapping[str, object],
    state_response: object,
    *,
    require_write: bool = False,
) -> RoomAccess:
    """Grant only against fresh membership and complete, unencrypted room state."""
    if (
        not isinstance(state_response, nio.RoomGetStateResponse)
        or state_response.room_id != room_id
        or not isinstance(state_response.events, list)
        or getattr(state_response, "has_invalid_encryption_state", False)
        or getattr(state_response, "has_dropped_untyped_state_event", False)
        or getattr(state_response, "dropped_state_event_types", frozenset()) & (_AUTH_TYPES | {"m.room.member"})
    ):
        raise encryption_state_unavailable()
    power = _plaintext_power(state_response)
    if actor_id not in members:
        msg = "not_joined"
        raise RoomAccessForbiddenError(msg, "You are not joined to this room.")
    access = RoomAccess(
        room_id,
        actor_id,
        power.may_send(actor_id, "m.room.message"),
        power.level(actor_id) >= MODERATOR_POWER_LEVEL,
    )
    if require_write:
        require_write_permission(access)
    return access


def require_purge_permission(access: RoomAccess, subtree_creators: Collection[str]) -> None:
    """Only a moderator or the creator of every entry may permanently purge a subtree."""
    if not access.is_moderator and (not subtree_creators or set(subtree_creators) != {access.actor_id}):
        msg = "purge_forbidden"
        raise RoomAccessForbiddenError(msg, "You may not permanently delete this trash entry.")
