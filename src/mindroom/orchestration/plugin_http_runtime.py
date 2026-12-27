"""Live room reads for plugin HTTP routes, made through the orchestrator's running bots."""

from __future__ import annotations

import asyncio
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING

import nio
from fastapi import HTTPException

from mindroom.api.app_state import ensure_app_state
from mindroom.api.room_reads import read_in_room
from mindroom.matrix.history_visibility import read_room_history
from mindroom.matrix.joined_members import read_joined_members, read_plain_joined_members
from mindroom.matrix.room_reconciliation import read_room_state
from mindroom.matrix.rooms import is_dm_room

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    from fastapi import FastAPI

    from mindroom.bot import AgentBot
    from mindroom.matrix.history_visibility import RoomHistory
    from mindroom.matrix.room_reconciliation import RoomStateSnapshot

__all__ = ["bind_room_members", "unbind_room_members"]

_LOOKUP_FAILED = "Room membership lookup failed; try again."
_STATE_READ_FAILED = "Room state read failed; try again."
_DIRECT_LOOKUP_FAILED = "Direct message lookup failed; try again."
_HISTORY_READ_FAILED = "Room history read failed; try again."
# Match listing batches without letting concurrent requests exhaust Matrix HTTP connections.
_MAX_CONCURRENT_LISTING_LOOKUPS = 16


def bind_room_members(app: FastAPI, bots: Mapping[str, AgentBot]) -> None:
    """Publish readers of a room's joined users and names, its state and history, and whether it is a direct message.

    Each read is answered by the room's steward. ``bots`` must be the orchestrator's live mapping, read at each
    lookup, so a bot that stopped, left the room, or restarted with a new client counts as it is now, and one binding
    lasts for as long as the API serves.
    Callers that ask about a room's members while its lookup runs share that lookup, its answer or its failure, so a
    burst of requests makes one Matrix call; no answer is kept once its lookup ends, so a later caller asks again.
    """
    lookups: dict[tuple[str, bool], asyncio.Task[Mapping[str, str | None]]] = {}
    listing_slots = asyncio.Semaphore(_MAX_CONCURRENT_LISTING_LOOKUPS)

    async def read_listing(client: nio.AsyncClient, room_id: str) -> nio.JoinedMembersResponse | None:
        async with listing_slots:
            return await read_plain_joined_members(client, room_id)

    async def look_up(room_id: str, *, plain: bool) -> Mapping[str, str | None]:
        read = read_listing if plain else read_joined_members
        response = await read_in_room(
            app,
            room_id,
            lambda client: read(client, room_id),
            _LOOKUP_FAILED,
        )
        if not isinstance(response, nio.JoinedMembersResponse):
            raise HTTPException(503, _LOOKUP_FAILED)
        # Read-only, since every caller sharing the lookup gets this one mapping.
        return MappingProxyType({member.user_id: member.display_name or None for member in response.members})

    def forget(key: tuple[str, bool], lookup: asyncio.Task[Mapping[str, str | None]]) -> None:
        if lookups.get(key) is lookup:
            del lookups[key]
        if not lookup.cancelled():
            lookup.exception()  # Retrieved, so a lookup that fails after all its callers went away logs no error.

    async def room_members(room_id: str, *, plain: bool = False) -> Mapping[str, str | None]:
        key = (room_id, plain)
        lookup = lookups.get(key)
        # A finished lookup is never joined, even before its callback removes it.
        if lookup is None or lookup.done():
            lookup = lookups[key] = asyncio.create_task(look_up(room_id, plain=plain))
            lookup.add_done_callback(lambda done: forget(key, done))
        # Waiting never cancels the lookup, so a caller that goes away leaves it running for the others.
        await asyncio.wait([lookup])
        return lookup.result()

    state = ensure_app_state(app)
    state.room_members = room_members
    state.room_members_for_listing = partial(room_members, plain=True)
    # Registered sources can inspect arbitrary state; HTTP power checks only need these three types.
    state.room_state = partial(_room_state, app)
    state.room_power_state = partial(
        _room_state,
        app,
        event_types=("m.room.create", "m.room.power_levels", "m.room.encryption"),
    )
    state.room_direct = partial(_room_direct, app)
    state.room_history = partial(_room_history, app)
    state.room_bots = bots


async def _room_state(
    app: FastAPI,
    room_id: str,
    *,
    event_types: Collection[str] | None = None,
) -> RoomStateSnapshot:
    state = await read_in_room(
        app,
        room_id,
        lambda client: read_room_state(client, room_id, event_types=event_types),
        _STATE_READ_FAILED,
    )
    if state is None:
        raise HTTPException(503, _STATE_READ_FAILED)
    return state


async def _room_direct(app: FastAPI, room_id: str) -> bool:
    direct = await read_in_room(app, room_id, lambda client: is_dm_room(client, room_id), _DIRECT_LOOKUP_FAILED)
    if direct is None:
        raise HTTPException(503, _DIRECT_LOOKUP_FAILED)
    return direct


async def _room_history(app: FastAPI, room_id: str, user_id: str) -> RoomHistory | None:
    return await read_in_room(
        app,
        room_id,
        lambda client: read_room_history(client, room_id, user_id),
        _HISTORY_READ_FAILED,
    )


def unbind_room_members(app: FastAPI) -> None:
    """Withdraw the readers once the API stops serving."""
    state = ensure_app_state(app)
    state.room_members = None
    state.room_members_for_listing = None
    state.room_state = None
    state.room_power_state = None
    state.room_direct = None
    state.room_history = None
    state.room_bots = None
