"""Hook-to-Matrix room state query and write helpers."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any, cast

from mindroom.matrix_filtered_state import read_filtered_room_state

from .types import RoomStateEvent

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    import nio

    from .types import (
        HookRoomStateEventsQuerier,
        HookRoomStatePutter,
        HookRoomStateQuerier,
        HookRoomStateSnapshotQuerier,
    )

__all__ = [
    "build_hook_room_state_events_querier",
    "build_hook_room_state_putter",
    "build_hook_room_state_querier",
    "build_hook_room_state_snapshot_querier",
    "chain_hook_room_state_events_queriers",
    "chain_hook_room_state_putters",
    "chain_hook_room_state_queriers",
    "chain_hook_room_state_snapshot_queriers",
    "group_room_state_events",
]


async def _fetch_room_state(client: nio.AsyncClient, room_id: str, event_type: str) -> list[dict[str, Any]] | None:
    """Return the room's raw state events, or None on a Matrix error response."""
    import nio  # noqa: PLC0415 - keep nio out of the plugin API import chain

    resp = await read_filtered_room_state(client, room_id, (event_type,))
    return None if isinstance(resp, nio.RoomGetStateError) else resp.events


async def _query_hook_room_state_events(
    client: nio.AsyncClient,
    room_id: str,
    event_type: str,
) -> dict[str, RoomStateEvent] | None:
    """Read matching state events and keep metadata separate from plugin-writable content."""
    raw_events = await _fetch_room_state(client, room_id, event_type)
    if raw_events is None:
        return None
    events = {}
    for ev in raw_events:
        if (
            isinstance(ev, dict)
            and ev.get("type") == event_type
            and isinstance(state_key := ev.get("state_key"), str)
            and isinstance(sender := ev.get("sender"), str)
            and isinstance(content := ev.get("content"), dict)
        ):
            event_id = ev.get("event_id")
            ts = ev.get("origin_server_ts")
            events[state_key] = RoomStateEvent(
                event_type=event_type,
                state_key=state_key,
                sender=sender,
                content=content,
                event_id=event_id if isinstance(event_id, str) else None,
                origin_server_ts=ts if isinstance(ts, int) and not isinstance(ts, bool) else None,
            )
    return events


def build_hook_room_state_events_querier(client: nio.AsyncClient) -> HookRoomStateEventsQuerier:
    """Return a state event querier bound to one Matrix client."""
    return partial(_query_hook_room_state_events, client)


def _fall_back_on_none[**P, T](
    primary: Callable[P, Awaitable[T | None]],
    fallback: Callable[P, Awaitable[T | None]],
) -> Callable[P, Awaitable[T | None]]:
    async def query(*args: P.args, **kwargs: P.kwargs) -> T | None:
        result = await primary(*args, **kwargs)
        return result if result is not None else await fallback(*args, **kwargs)

    return query


def chain_hook_room_state_events_queriers(
    client: nio.AsyncClient,
    fallback: HookRoomStateEventsQuerier,
) -> HookRoomStateEventsQuerier:
    """Query the client's state first; fall back only on a Matrix error response."""
    return _fall_back_on_none(build_hook_room_state_events_querier(client), fallback)


async def _query_hook_room_state_snapshot(
    client: nio.AsyncClient,
    room_id: str,
    event_types: tuple[str, ...],
) -> dict[str, dict[str, RoomStateEvent]] | None:
    """Read selected types together, rejecting ambiguous or incomplete snapshots rather than skipping entries."""
    from nio import RoomGetStateError  # noqa: PLC0415 - keep nio out of the plugin API import chain

    resp = await read_filtered_room_state(client, room_id, event_types)
    if isinstance(resp, RoomGetStateError) or not isinstance(resp.events, list):
        return None
    # MindRoom's client filters malformed entries before exposing nio's events list.
    dropped_types = getattr(resp, "dropped_state_event_types", ())
    if getattr(resp, "has_dropped_untyped_state_event", False) is True or not set(event_types).isdisjoint(
        dropped_types,
    ):
        return None
    return group_room_state_events(resp.events, event_types)


def group_room_state_events(
    events: list[dict[str, Any]],
    event_types: tuple[str, ...],
) -> dict[str, dict[str, RoomStateEvent]] | None:
    """Keep metadata separate from content and reject malformed or duplicate entries of selected types."""
    grouped: dict[str, dict[str, RoomStateEvent]] = {event_type: {} for event_type in event_types}
    for ev in events:
        if not isinstance(ev, dict) or not isinstance(ev_type := ev.get("type"), str):
            return None
        if (bucket := grouped.get(ev_type)) is None:
            continue
        event_id = ev.get("event_id")
        ts = ev.get("origin_server_ts")
        if (
            not isinstance(state_key := ev.get("state_key"), str)
            or not isinstance(sender := ev.get("sender"), str)
            or not isinstance(content := ev.get("content"), dict)
            or (event_id is not None and not isinstance(event_id, str))
            or (ts is not None and (not isinstance(ts, int) or isinstance(ts, bool)))
            or state_key in bucket
        ):
            return None
        bucket[state_key] = RoomStateEvent(ev_type, state_key, sender, content, event_id, ts)
    return grouped


def build_hook_room_state_snapshot_querier(client: nio.AsyncClient) -> HookRoomStateSnapshotQuerier:
    """Return a snapshot querier bound to one Matrix client."""
    return partial(_query_hook_room_state_snapshot, client)


def chain_hook_room_state_snapshot_queriers(
    client: nio.AsyncClient,
    fallback: HookRoomStateSnapshotQuerier,
) -> HookRoomStateSnapshotQuerier:
    """Retry an unavailable snapshot as a whole, never merging state from different reads."""
    return _fall_back_on_none(build_hook_room_state_snapshot_querier(client), fallback)


async def _query_hook_room_state(
    client: nio.AsyncClient,
    room_id: str,
    event_type: str,
    state_key: str | None = None,
) -> dict[str, Any] | None:
    """Query Matrix room state with hook adapter semantics."""
    if state_key is not None:
        import nio  # noqa: PLC0415 - keep nio out of the plugin API import chain

        resp = await client.room_get_state_event(room_id, event_type, state_key)
        if isinstance(resp, nio.RoomGetStateEventError):
            return None
        return resp.content

    events = await _fetch_room_state(client, room_id, event_type)
    if events is None:
        return None
    return {ev["state_key"]: ev["content"] for ev in events if ev.get("type") == event_type}


def build_hook_room_state_querier(
    client: nio.AsyncClient,
) -> HookRoomStateQuerier:
    """Return a querier bound to one Matrix client.

    The returned adapter queries room state events via the Matrix client.
    When *state_key* is provided it fetches a single state event; when
    ``None`` it returns all events matching *event_type* as a
    ``{state_key: content}`` dict. Matrix error response objects are
    converted to ``None``; transport exceptions from the client
    propagate to the caller.
    """
    return cast("HookRoomStateQuerier", partial(_query_hook_room_state, client))


async def _put_hook_room_state(
    client: nio.AsyncClient,
    room_id: str,
    event_type: str,
    state_key: str,
    content: dict[str, Any],
) -> bool:
    """Write Matrix room state with hook adapter semantics."""
    import nio  # noqa: PLC0415

    resp = await client.room_put_state(room_id, event_type, content, state_key=state_key)
    return not isinstance(resp, nio.RoomPutStateError)


def build_hook_room_state_putter(
    client: nio.AsyncClient,
) -> HookRoomStatePutter:
    """Return a putter bound to one Matrix client.

    The returned adapter writes a single room state event via the Matrix
    client and returns ``True`` on success, ``False`` on Matrix error
    response. Transport exceptions from the client propagate to the
    caller.
    """
    return cast("HookRoomStatePutter", partial(_put_hook_room_state, client))


def chain_hook_room_state_queriers(
    client: nio.AsyncClient,
    fallback: HookRoomStateQuerier,
) -> HookRoomStateQuerier:
    """Query *client* first; fall back unless *client* is joined and got ``M_NOT_FOUND``."""

    async def _query(room_id: str, event_type: str, state_key: str | None) -> dict[str, Any] | None:
        import nio  # noqa: PLC0415

        if state_key is not None:
            resp = await client.room_get_state_event(room_id, event_type, state_key)
            if not isinstance(resp, nio.RoomGetStateEventError):
                return resp.content
            if resp.status_code == "M_NOT_FOUND" and room_id in client.rooms:
                return None
        else:
            result = await _query_hook_room_state(client, room_id, event_type, None)
            if result is not None:
                return result
        return await fallback(room_id, event_type, state_key)

    return _query


def chain_hook_room_state_putters(
    primary: HookRoomStatePutter | None,
    fallback: HookRoomStatePutter,
) -> HookRoomStatePutter:
    """Return a room-state putter that falls back on Matrix error responses."""
    if primary is None:
        return fallback

    async def _put(room_id: str, event_type: str, state_key: str, content: dict[str, Any]) -> bool:
        if await primary(room_id, event_type, state_key, content):
            return True
        return await fallback(room_id, event_type, state_key, content)

    return _put
