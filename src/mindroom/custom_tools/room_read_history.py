"""Requester history windows for Matrix tools, resolved against one room-state snapshot."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import nio

from mindroom.matrix.event_info import origin_server_ts_from_event_source
from mindroom.matrix.history_visibility import RoomHistoryState
from mindroom.requester_identity import equivalent_requester_ids, is_human_requester_id, is_persisted_managed_entity_id
from mindroom.thread_tags import THREAD_TAGS_EVENT_TYPE

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

__all__ = [
    "HISTORY_SCOPED_STATE_TYPES",
    "RoomReadHistoryWindow",
    "read_history_scoped_state_content",
    "read_room_history_window",
]

HISTORY_SCOPED_STATE_TYPES = frozenset({THREAD_TAGS_EVENT_TYPE, "io.mindroom.thread.tags"})
_FULL_HISTORY = frozenset({"shared", "world_readable"})


async def _membership_cutoffs(
    context: ToolRuntimeContext,
    room_id: str,
    state: RoomHistoryState,
) -> tuple[int | None, int | None]:
    config, paths = context.current_config, context.runtime_paths
    human = is_human_requester_id(context.requester_id, config, paths)
    if human:
        members = state.joined_members.keys() & equivalent_requester_ids(context.requester_id, config, paths)
    else:
        members = {
            user_id
            for user_id in state.joined_members
            if user_id != context.client.user_id
            and user_id not in config.bot_accounts
            and not is_persisted_managed_entity_id(user_id, config, paths)
        }
        if not members and context.client.user_id in state.joined_members:
            members = {context.client.user_id}
    joined, invited = [], []
    for user_id in sorted(members):
        try:
            history = await state.history_for(context.client, room_id, user_id)
        except Exception:
            if not human:
                return None, None  # Every joined human must be able to read an automation's inputs.
            continue  # Another joined equivalent ID can independently prove access.
        assert history is not None
        if (since := history.since("joined")) is not None:
            joined.append(since)
        if (since := history.since("invited")) is not None:
            invited.append(since)
    combine = min if human else max
    return (combine(joined), combine(invited)) if joined and invited else (None, None)


@dataclass(slots=True, repr=False)
class RoomReadHistoryWindow:
    """One tool call's visibility filter, caching membership walks only when a cutoff is needed."""

    _context: ToolRuntimeContext
    _room_id: str
    _state: RoomHistoryState | None
    _visibility_ts: int | None
    _cutoffs: tuple[int | None, int | None] | None = None
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def allows_timestamp(self, timestamp: object) -> bool:
        """Return whether the timestamp is valid and within the requester's view."""
        if self._state is None or not isinstance(timestamp, int) or isinstance(timestamp, bool):
            return False
        visibility = self._state.visibility
        if self._visibility_ts is not None and timestamp < self._visibility_ts:
            visibility = "joined"  # A later relaxation must not expose earlier history.
        if visibility in _FULL_HISTORY:
            # This also preserves reads by owners who are only invited to their shared-history contact room.
            return True
        async with self._lock:
            if self._cutoffs is None:
                self._cutoffs = await _membership_cutoffs(self._context, self._room_id, self._state)
        joined, invited = self._cutoffs
        since = invited if visibility == "invited" else joined
        return since is not None and since <= timestamp

    async def allows_state_event(self, event: Mapping[str, Any]) -> bool:
        """Gate thread content in current room state; ordinary room metadata is not history."""
        return isinstance(event, dict) and (
            event.get("type") not in HISTORY_SCOPED_STATE_TYPES
            or await self.allows_timestamp(event.get("origin_server_ts"))
        )

    async def allows_event(self, event_id: str) -> bool:
        """Verify a mutation target that otherwise would not need to be fetched."""
        if self._state is None:
            return False
        try:
            response = await self._context.client.room_get_event(self._room_id, event_id)
        except Exception:
            return False
        return isinstance(response, nio.RoomGetEventResponse) and await self.allows_timestamp(
            origin_server_ts_from_event_source(response.event.source),
        )

    async def allows_thread(self, thread_id: str, messages: Sequence[ResolvedVisibleMessage]) -> bool:
        """Verify a complete thread before reading or replacing an aggregate summary."""
        for message in messages:
            if not await self.allows_message(message):
                return False
        return any(message.event_id == thread_id for message in messages)

    async def allows_message(self, message: ResolvedVisibleMessage) -> bool:
        """A folded message exposes both its original and its visible replacement."""
        return await self.allows_timestamp(message.timestamp) and (
            message.edited_timestamp is None or await self.allows_timestamp(message.edited_timestamp)
        )


async def read_room_history_window(
    context: ToolRuntimeContext,
    room_id: str,
    *,
    state_events: Sequence[Mapping[str, Any]] | None = None,
) -> RoomReadHistoryWindow:
    """Load history policy (reusing state if available); unreadable policy allows no history."""
    try:
        if state_events is None:
            response = await context.client.room_get_state(room_id)
            if not isinstance(response, nio.RoomGetStateResponse):
                return RoomReadHistoryWindow(context, room_id, None, None)
            state_events = response.events
        state = RoomHistoryState.from_events(state_events)
        timestamp = origin_server_ts_from_event_source(state.visibility_event)
        if not isinstance(timestamp, int):
            return RoomReadHistoryWindow(context, room_id, state if state.visibility_event is None else None, None)
    except Exception:
        return RoomReadHistoryWindow(context, room_id, None, None)
    return RoomReadHistoryWindow(context, room_id, state, timestamp)


async def read_history_scoped_state_content(
    context: ToolRuntimeContext,
    room_id: str,
    event_type: str,
    state_key: str,
) -> dict[str, Any] | None:
    """Read one history-scoped state event; the content-only endpoint cannot prove its timestamp."""
    try:
        response = await context.client.room_get_state(room_id)
    except Exception:
        return None
    if not isinstance(response, nio.RoomGetStateResponse):
        return None
    window = await read_room_history_window(context, room_id, state_events=response.events)
    for event in response.events:
        if (
            isinstance(event, dict)
            and event.get("type") == event_type
            and event.get("state_key") == state_key
            and isinstance(content := event.get("content"), dict)
            and await window.allows_state_event(event)
        ):
            return content
    return None
