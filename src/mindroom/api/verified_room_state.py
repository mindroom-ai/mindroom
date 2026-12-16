"""Internal Matrix state checks shared by plugin HTTP and personal capture admission."""

from __future__ import annotations

import asyncio
from functools import partial
from typing import TYPE_CHECKING, Protocol, cast, runtime_checkable

import nio
from fastapi import HTTPException

from mindroom.api.room_reads import bounded_room_read
from mindroom.config.personal_agents import read_personal_agent_roster
from mindroom.matrix.identity import try_parse_historical_matrix_user_id
from mindroom.matrix.personal_room_store import (
    PERSONAL_ROOM_OWNERSHIP_EVENT,
    personal_room_ownership,
    personal_room_record_path,
    read_personal_room,
)
from mindroom.matrix.room_power import (
    has_privileged_creators,
    privileged_creators,
    send_power_level,
    user_power_level,
    valid_power_levels,
)
from mindroom.matrix_filtered_state import read_filtered_room_state

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    import aiohttp

    from mindroom.bot import AgentBot
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.matrix.personal_room_store import PersonalRoomRecord

__all__ = [
    "AUTH_STATE_TYPES",
    "POWER_STATE_TYPES",
    "indexed_external_room_state",
    "valid_matrix_user_id",
    "verified_create",
    "verified_room_state_events",
    "verify_private_personal_destination",
]

AUTH_STATE_TYPES = ("m.room.create", "m.room.power_levels")
POWER_STATE_TYPES = (*AUTH_STATE_TYPES, "m.room.encryption", "m.room.member")
_PERSONAL_ROOM_READ_FAILED = "Private personal-room state is unavailable."
_PERSONAL_ROOM_STATE_TYPES = (
    *POWER_STATE_TYPES,
    PERSONAL_ROOM_OWNERSHIP_EVENT,
    "m.room.join_rules",
    "m.room.history_visibility",
    "m.room.third_party_invite",
)
_KNOWN_ROOM_VERSIONS = {str(version) for version in range(1, 13)} | {"org.matrix.hydra.11"}


@runtime_checkable
class _RoomStateDropReport(Protocol):
    """The completeness metadata present when the Matrix decoder filters invalid events."""

    has_dropped_untyped_state_event: bool
    dropped_state_event_types: frozenset[str]


def verified_room_state_events(
    response: nio.RoomGetStateResponse | nio.RoomGetStateError,
    room_id: str,
    relevant_types: Collection[str],
    failed: str,
) -> list[dict[str, object]]:
    """Require the requested room and a complete read of the relevant event types."""
    if (
        not isinstance(response, nio.RoomGetStateResponse)
        or response.room_id != room_id
        or not isinstance(response.events, list)
        or any(isinstance(event, dict) and event.get("room_id", room_id) != room_id for event in response.events)
    ):
        raise HTTPException(503, failed)
    # Nio's base response does not drop events; a filtering response must attest completeness.
    if type(response) is not nio.RoomGetStateResponse and (
        not isinstance(response, _RoomStateDropReport)
        or response.has_dropped_untyped_state_event is not False
        or not isinstance(response.dropped_state_event_types, frozenset)
        or any(
            not isinstance(kind, str) or not kind or kind in relevant_types
            for kind in response.dropped_state_event_types
        )
    ):
        raise HTTPException(503, failed)
    return response.events


def indexed_external_room_state(
    response: nio.RoomGetStateResponse | nio.RoomGetStateError,
    room_id: str,
    types: Collection[str],
    failed: str,
) -> dict[tuple[str, str], dict[str, object]]:
    """Index a complete external capture snapshot without discarding conflicting or malformed evidence."""
    transport = cast("aiohttp.ClientResponse | None", response.transport_response)
    if transport is not None and (transport.status != 200 or transport.history):
        raise HTTPException(503, failed)
    state: dict[tuple[str, str], dict[str, object]] = {}
    for event in verified_room_state_events(response, room_id, types, failed):
        if (
            not isinstance(event, dict)
            or not isinstance(kind := event.get("type"), str)
            or not kind
            or not isinstance(key := event.get("state_key"), str)
            or not isinstance(content := event.get("content"), dict)
        ):
            raise HTTPException(503, failed)
        if kind not in types:
            continue
        # Ambiguous state is absence of proof, not proof that access was lost.
        if (kind, key) in state or (kind not in {"m.room.member", "m.room.third_party_invite"} and key):
            raise HTTPException(503, failed)
        if kind == "m.room.member" and (
            not valid_matrix_user_id(key)
            or content.get("membership") not in ("join", "leave", "ban", "invite", "knock")
        ):
            raise HTTPException(503, failed)
        state[kind, key] = event
    return state


def verified_create(create: dict[str, object] | None, failed: str) -> tuple[str, frozenset[str]]:
    """Validate the creation event and derive its room version and privileged creators."""
    if create is None or not valid_matrix_user_id(create.get("sender")):
        raise HTTPException(503, failed)
    content = cast("dict[str, object]", create["content"])
    version = content.get("room_version", "1")
    if not isinstance(version, str) or version not in _KNOWN_ROOM_VERSIONS:
        raise HTTPException(503, failed)
    if has_privileged_creators(version):
        additional = content.get("additional_creators", [])
        if not isinstance(additional, list) or not all(valid_matrix_user_id(user) for user in additional):
            raise HTTPException(503, failed)
    return version, privileged_creators(create)


def valid_matrix_user_id(value: object) -> bool:
    """Accept Matrix user IDs, including historical IDs present in room state."""
    return isinstance(value, str) and try_parse_historical_matrix_user_id(value) is not None


async def verify_private_personal_destination(
    config: Config,
    paths: RuntimePaths,
    bots: Mapping[str, AgentBot],
    user_id: str,
    room_id: str,
    *,
    retained_agent: str | None = None,
) -> str | None:
    """Return this exact room's private assistant, or None for confirmed ineligibility.

    Only revalidation supplies the pinned assistant as a retained agent. Unavailable evidence raises.
    """
    destination = await asyncio.to_thread(_personal_room_destination, config, paths, user_id, room_id, retained_agent)
    if destination is None:
        return None
    agent_name, record = destination
    bot = bots.get(agent_name)
    if bot is None or not bot.running or bot.runtime_paths != paths or (client := bot.client) is None:
        raise HTTPException(503, _PERSONAL_ROOM_READ_FAILED)
    verified = await bounded_room_read(
        room_id,
        partial(_verify_private_personal_room, client, room_id, record),
        _PERSONAL_ROOM_READ_FAILED,
    )
    if not bot.running or bot.client is not client:
        raise HTTPException(503, _PERSONAL_ROOM_READ_FAILED)
    return client.user_id if verified else None


def _personal_room_destination(
    config: Config,
    paths: RuntimePaths,
    user_id: str,
    room_id: str,
    retained_agent: str | None,
) -> tuple[str, PersonalRoomRecord] | None:
    settings = config.personal_rooms
    agent_name = settings.agent if settings is not None else retained_agent
    if agent_name is None or not valid_matrix_user_id(user_id):
        return None
    instance = config.personal_agent_instance(agent_name) if settings is None else None
    uses_template = agent_name in config.personal_agents
    roster = read_personal_agent_roster(paths) if settings is None or uses_template else []
    if settings is None and sum(entry.agent_name == agent_name for entry in roster) != int(instance is not None):
        return None  # A retained generated agent must still have one matching expanded instance and roster entry.
    if uses_template or instance is not None:
        # The live roster may have changed since config expansion; both must name this exact owner's instance.
        template = instance.template if instance is not None else agent_name
        matches = [entry for entry in roster if entry.template == template and entry.user_id == user_id]
        if (
            template not in config.personal_agents
            or len(matches) != 1
            or matches[0].pending
            or config.personal_agent_name(template, user_id) != matches[0].agent_name
            or (instance is not None and matches[0].agent_name != agent_name)
        ):
            return None
        agent_name = matches[0].agent_name
    if agent_name not in config.agents:
        return None
    record = read_personal_room(personal_room_record_path(paths, agent_name, user_id))
    if record is None or record.user_id != user_id or record.room_id != room_id or not room_id.startswith("!"):
        return None
    return agent_name, record


async def _verify_private_personal_room(client: nio.AsyncClient, room_id: str, record: PersonalRoomRecord) -> bool:
    visibility = await client.room_get_visibility(room_id)
    if not isinstance(visibility, nio.RoomGetVisibilityResponse) or visibility.room_id != room_id:
        raise HTTPException(503, _PERSONAL_ROOM_READ_FAILED)
    if visibility.visibility != "private":
        return False
    response = await read_filtered_room_state(client, room_id, _PERSONAL_ROOM_STATE_TYPES)
    state = indexed_external_room_state(response, room_id, _PERSONAL_ROOM_STATE_TYPES, _PERSONAL_ROOM_READ_FAILED)
    agent_id, user_id = client.user_id, record.user_id
    adoption = record.adoption
    creator = agent_id if adoption is None else adoption.creator_user_id
    history = "invited" if adoption is None else adoption.expected_history_visibility
    ownership = state.get((PERSONAL_ROOM_OWNERSHIP_EVENT, ""), {})
    create = state.get(("m.room.create", ""), {})

    def content_for(kind: str, key: str = "") -> Mapping[str, object]:
        return cast("Mapping[str, object]", state.get((kind, key), {}).get("content", {}))

    members = {key: content_for(kind, key)["membership"] for kind, key in state if kind == "m.room.member"}
    if (
        agent_id == user_id
        or {user for user, membership in members.items() if membership == "join"} != {agent_id, user_id}
        or any(membership in ("invite", "knock") for membership in members.values())
        or any(kind in {"m.room.encryption", "m.room.third_party_invite"} for kind, _ in state)
    ):
        return False

    version, creators = verified_create(create, _PERSONAL_ROOM_READ_FAILED)
    levels = content_for("m.room.power_levels")
    if not valid_power_levels(levels, room_version=version):
        raise HTTPException(503, _PERSONAL_ROOM_READ_FAILED)
    if (
        history == "shared"
        or (adoption is not None and adoption.agent_user_id != agent_id)
        or create.get("sender") != creator
        or ownership.get("sender") != agent_id
        or ownership.get("content") != personal_room_ownership(user_id, agent_id)
        or content_for("m.room.join_rules").get("join_rule") != "invite"
        or content_for("m.room.history_visibility").get("history_visibility") != history
    ):
        return False
    required = send_power_level(levels, "m.room.message")
    return (
        ("m.room.power_levels", "") in state
        and required is not None
        and all(user_power_level(levels, member, creators) >= required for member in (user_id, agent_id))
    )
