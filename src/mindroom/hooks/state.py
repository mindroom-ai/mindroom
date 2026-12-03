"""Hook-to-Matrix room state query and write helpers."""

from __future__ import annotations

from contextvars import ContextVar
from functools import partial
from typing import TYPE_CHECKING, Any, cast

from mindroom.constants import THREAD_TAGS_EVENT_TYPE
from mindroom.turn_restrictions import UNRESTRICTED, TurnRestrictions

if TYPE_CHECKING:
    import nio

    from mindroom.thread_tags import TagRemovalTracker

    from .types import HookRoomStatePutter, HookRoomStateQuerier


_hook_tag_removal_restrictions: ContextVar[TurnRestrictions] = ContextVar(
    "hook_tag_removal_restrictions",
    default=UNRESTRICTED,
)


async def _query_hook_room_state(
    client: nio.AsyncClient,
    room_id: str,
    event_type: str,
    state_key: str | None = None,
) -> dict[str, Any] | None:
    """Query Matrix room state with hook adapter semantics."""
    # Imported when a live client queries state so the tool-registry import
    # chain stays free of the nio matrix-client import (#1436).
    import nio  # noqa: PLC0415

    if state_key is not None:
        resp = await client.room_get_state_event(room_id, event_type, state_key)
        if isinstance(resp, nio.RoomGetStateEventError):
            return None
        return resp.content

    resp = await client.room_get_state(room_id)
    if isinstance(resp, nio.RoomGetStateError):
        return None
    return {ev["state_key"]: ev["content"] for ev in resp.events if ev.get("type") == event_type}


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
    *,
    tag_removal_tracker: TagRemovalTracker | None = None,
) -> bool:
    """Write Matrix room state with hook adapter semantics."""
    import nio  # noqa: PLC0415

    if event_type == THREAD_TAGS_EVENT_TYPE and not content:
        from mindroom.thread_tags import put_thread_tag_tombstone  # noqa: PLC0415 - keep slim hook imports

        resp = await put_thread_tag_tombstone(
            client,
            room_id,
            state_key,
            tag_removal_tracker=tag_removal_tracker,
            turn_restrictions=_hook_tag_removal_restrictions.get(),
        )
    else:
        resp = await client.room_put_state(room_id, event_type, content, state_key=state_key)
    return not isinstance(resp, nio.RoomPutStateError)


def build_hook_room_state_putter(
    client: nio.AsyncClient,
    *,
    tag_removal_tracker: TagRemovalTracker | None = None,
) -> HookRoomStatePutter:
    """Return a putter bound to one Matrix client.

    The returned adapter writes a single room state event via the Matrix
    client and returns ``True`` on success, ``False`` on Matrix error
    response. Transport exceptions from the client propagate to the
    caller.
    """
    return cast("HookRoomStatePutter", partial(_put_hook_room_state, client, tag_removal_tracker=tag_removal_tracker))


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
            return await fallback(room_id, event_type, state_key)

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
