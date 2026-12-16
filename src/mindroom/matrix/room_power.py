"""Matrix room power levels across room versions.

Room version 12 (MSC4289, also `org.matrix.hydra.11`) gives a room's creators, the sender of `m.room.create`
plus its `additional_creators`, unlimited power, and servers reject power levels that list them in `users`.
Earlier versions list the creator in `users` like any other member.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import cast

__all__ = [
    "ROOM_ADMIN_POWER_LEVEL",
    "create_content_room_version",
    "has_privileged_creators",
    "invite_power_level",
    "may_send_event",
    "privileged_creators",
    "send_power_level",
    "state_power_level",
    "user_power_level",
    "valid_power_levels",
]

_PRIVILEGED_CREATOR_PREVIEW_VERSION = "org.matrix.hydra.11"
_FIRST_PRIVILEGED_CREATOR_VERSION = 12
_STRING_POWER_LEVEL_ROOM_VERSIONS = frozenset(str(version) for version in range(1, 10))
_DEFAULT_USER_POWER_LEVEL = 0
# The level Matrix clients show as room admin, and the one MindRoom grants the users it makes room admins.
ROOM_ADMIN_POWER_LEVEL = 100


def has_privileged_creators(room_version: str) -> bool:
    """Return whether rooms of this version give their creators unlimited power."""
    if room_version == _PRIVILEGED_CREATOR_PREVIEW_VERSION:
        return True
    return room_version.isdigit() and int(room_version) >= _FIRST_PRIVILEGED_CREATOR_VERSION


def create_content_room_version(create_content: Mapping[str, object]) -> str:
    """Return the room version a create event's content declares; the spec defaults it to "1"."""
    room_version = create_content.get("room_version", "1")
    return room_version if isinstance(room_version, str) else "1"


def privileged_creators(create_event: Mapping[str, object]) -> frozenset[str]:
    """Return the users a full `m.room.create` event gives unlimited power, empty before room version 12."""
    content = create_event.get("content")
    if not isinstance(content, dict):
        return frozenset()
    typed_content = cast("Mapping[str, object]", content)
    if not has_privileged_creators(create_content_room_version(typed_content)):
        return frozenset()
    sender = create_event.get("sender")
    additional = typed_content.get("additional_creators")
    creators = {sender} if isinstance(sender, str) else set()
    if isinstance(additional, list):
        creators.update(user_id for user_id in additional if isinstance(user_id, str))
    return frozenset(creators)


def user_power_level(
    power_levels_content: Mapping[str, object],
    user_id: str,
    creators: frozenset[str] = frozenset(),
) -> float:
    """Return one user's effective power level: unlimited for a privileged creator, else the power-level state."""
    if user_id in creators:
        return math.inf
    users = power_levels_content.get("users")
    if isinstance(users, Mapping) and (level := _level(users.get(user_id))) is not None:
        return level
    users_default = _level(power_levels_content.get("users_default"))
    return users_default if users_default is not None else _DEFAULT_USER_POWER_LEVEL


def _level(value: object) -> int | None:
    """Return a power level: an integer, or the integer string room versions before 10 allow; else None."""
    if type(value) is int:
        return value
    if not isinstance(value, str) or not re.fullmatch(r"[ \t]*[+-]?[0-9]+[ \t]*", value):
        return None
    try:
        return int(value)
    except ValueError:
        return None


def valid_power_levels(content: Mapping[str, object], *, room_version: str) -> bool:
    """Check known power-level fields against the verified room version before applying defaults."""
    allow_strings = room_version in _STRING_POWER_LEVEL_ROOM_VERSIONS

    def valid(level: object) -> bool:
        return _level(level) is not None if allow_strings else type(level) is int

    scalars = {"ban", "events_default", "invite", "kick", "redact", "state_default", "users_default"}
    if any(not valid(content[name]) for name in scalars & content.keys()):
        return False
    for name in {"events", "notifications", "users"} & content.keys():
        levels = content[name]
        if not isinstance(levels, Mapping) or not all(
            isinstance(key, str) and valid(level) for key, level in levels.items()
        ):
            return False
    return True


def _event_power_level(
    power_levels_content: Mapping[str, object],
    event_type: str,
    *,
    default_key: str,
    default: int,
) -> int | None:
    """Read the event's level or its default; only absent keys permit fallback."""
    if not isinstance(power_levels_content, Mapping):
        return None
    if "events" in power_levels_content:
        events = power_levels_content["events"]
        if not isinstance(events, Mapping):
            return None
        if event_type in events:
            return _level(events[event_type])
    return _level(power_levels_content[default_key]) if default_key in power_levels_content else default


def send_power_level(power_levels_content: Mapping[str, object], event_type: str) -> int | None:
    """Return the message event's level, else ``events_default``, else 0; None when malformed."""
    return _event_power_level(power_levels_content, event_type, default_key="events_default", default=0)


def state_power_level(power_levels_content: Mapping[str, object], event_type: str) -> int | None:
    """Return the state event's level, else ``state_default``, else 50; None when malformed."""
    return _event_power_level(power_levels_content, event_type, default_key="state_default", default=50)


def invite_power_level(power_levels_content: Mapping[str, object]) -> int | None:
    """Return the power level inviting users needs: 0 when absent, None when the value is not a power level."""
    if not isinstance(power_levels_content, Mapping):
        return None
    return _level(power_levels_content["invite"]) if "invite" in power_levels_content else 0


def may_send_event(
    power_levels_content: Mapping[str, object],
    user_id: str,
    event_type: str,
    *,
    creators: frozenset[str] = frozenset(),
    encrypted: bool = False,
) -> bool:
    """Check non-state event send power, including the encrypted wrapper when used."""
    sent_as = (event_type, "m.room.encrypted") if encrypted else (event_type,)
    actual = user_power_level(power_levels_content, user_id, creators)
    return all(
        (required := send_power_level(power_levels_content, sent)) is not None and actual >= required
        for sent in sent_as
    )
