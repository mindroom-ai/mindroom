"""Requester authorization for thread-link evidence."""

from __future__ import annotations

import asyncio
from contextlib import aclosing, suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import nio
from aiohttp import ClientError
from nio.api import RelationshipType

from mindroom.contacts.store import is_contact_room
from mindroom.custom_tools.attachment_helpers import room_access_allowed
from mindroom.custom_tools.room_read_history import RoomReadHistoryWindow, is_thread_summary_content
from mindroom.matrix.client_visible_messages import (
    is_visible_poll_start_event,
    is_visible_room_message,
    room_timeline_event_source,
)
from mindroom.matrix.conversation_hydration import readable_event
from mindroom.matrix.event_info import EventInfo
from mindroom.matrix.room_thread_pages import RoomThreadsPageError, raw_room_event
from mindroom.matrix.thread_fork_access import RoomAudience, read_room_audience
from mindroom.matrix.thread_links import Endpoint, is_event_id, is_room_id
from mindroom.matrix.thread_membership import (
    ThreadMembershipAccess,
    ThreadResolution,
    ThreadResolutionState,
    resolve_event_thread_membership,
)
from mindroom.requester_identity import equivalent_requester_ids, is_human_requester_id

if TYPE_CHECKING:
    from nio.events import BadEventType

    from mindroom.tool_system.runtime_context import ToolRuntimeContext

__all__ = ["LINK_READ_ERRORS", "LinkAccess"]

LINK_READ_ERRORS = (ClientError, nio.LocalProtocolError, nio.RemoteProtocolError, OSError, ValueError, RuntimeError)


@dataclass(slots=True)
class LinkAccess:
    """Cache verified snapshots for this invocation only; never trust sync membership alone."""

    context: ToolRuntimeContext
    _rooms: dict[str, tuple[RoomAudience, RoomReadHistoryWindow] | None] = field(default_factory=dict)
    _events: dict[tuple[str, str], dict[str, Any] | None] = field(default_factory=dict)

    def cached_encrypted(self, room_id: str) -> bool:
        """Recognize encryption reported by sync, even after a clear snapshot."""
        client = self.context.client
        cached = client.rooms.get(room_id)
        return room_id in client.encrypted_rooms or (cached is not None and cached.encrypted)

    async def room(self, room_id: str) -> tuple[RoomAudience, RoomReadHistoryWindow] | None:
        """Require known room state, tool read scope, and membership for both agent and requester."""
        if room_id not in self._rooms:
            self._rooms[room_id] = await self._read_room(room_id)
        return self._rooms[room_id]

    async def _read_room(self, room_id: str) -> tuple[RoomAudience, RoomReadHistoryWindow] | None:
        ctx = self.context
        config, paths = ctx.current_config, ctx.runtime_paths
        try:
            if (
                not is_room_id(room_id)
                or not is_human_requester_id(ctx.requester_id, config, paths)
                or is_contact_room(paths, room_id)
                or not await room_access_allowed(ctx, room_id)
            ):
                return None
            state = await read_room_audience(ctx.client, room_id)
        except LINK_READ_ERRORS:
            return None
        if state is None or ctx.client.user_id not in state.history.joined_members:
            return None
        if not (state.history.joined_members.keys() & equivalent_requester_ids(ctx.requester_id, config, paths)):
            return None
        return state, RoomReadHistoryWindow(ctx, room_id, state.history, _for_requester=True)

    def timeline_event(self, room_id: str, event: nio.Event | BadEventType | None) -> nio.Event | None:
        """Read a non-redacted timeline event, decrypting wire events with available keys."""
        # Check the envelope first: nio does not carry redaction metadata forward when decrypting.
        if not isinstance(event, nio.Event) or room_timeline_event_source(event, room_id) is None:
            return None
        if isinstance(event, nio.MegolmEvent):
            wire_relation = event.source["content"].get("m.relates_to", ...)
            event.room_id = room_id  # Room-scoped relations may omit room_id.
            event = readable_event(self.context.client, event)
            if (
                event is None
                or room_timeline_event_source(event, room_id) is None
                or event.source["content"].get("m.relates_to", ...) != wire_relation
            ):
                return None
        return event

    async def visible(self, room_id: str, timestamp: object) -> bool:
        """Check the requester's history for link evidence."""
        room = await self.room(room_id)
        return room is not None and await room[1].allows_timestamp(timestamp)

    async def event(self, room_id: str, event_id: str) -> dict[str, Any] | None:
        """Read an original message, subject to requester history and current redaction."""
        key = (room_id, event_id)
        if key not in self._events:
            self._events[key] = await self._read_event(room_id, event_id)
        return self._events[key]

    async def _read_event(self, room_id: str, event_id: str) -> dict[str, Any] | None:
        if not is_event_id(event_id) or (room := await self.room(room_id)) is None:
            return None
        try:
            event = await raw_room_event(self.context.client, room_id, event_id)
        except (RoomThreadsPageError, *LINK_READ_ERRORS):
            return None
        source = self._message_source(room_id, event)
        if (
            source is not None
            and source.get("event_id") == event_id
            and await room[1].allows_timestamp(source.get("origin_server_ts"))
        ):
            return source
        return None

    def _message_source(self, room_id: str, event: nio.Event | BadEventType | None) -> dict[str, Any] | None:
        event = self.timeline_event(room_id, event)
        if (
            event is not None
            and (is_visible_room_message(event) or is_visible_poll_start_event(event))
            and isinstance(content := event.source.get("content"), dict)
            # Derived summaries can require a full (potentially encrypted) history walk.
            and not is_thread_summary_content(content)
        ):
            return event.source
        return None

    async def root(self, endpoint: Endpoint) -> dict[str, Any] | None:
        """Prove the original root is readable by the requester."""
        source = await self.event(endpoint.room_id, endpoint.thread_id)
        return source if source is not None and EventInfo.from_event(source).can_be_thread_root else None

    async def endpoint(self, room_id: str, event_id: str) -> Endpoint | None:
        """Resolve a readable root or reply to a readable thread root."""
        source = await self.event(room_id, event_id)
        if source is None:
            return None
        info = EventInfo.from_event(source)
        if info.is_edit or (root := await self._thread_for(room_id, event_id, info)) is None:
            return None
        endpoint = Endpoint(room_id, root)
        return endpoint if await self.root(endpoint) is not None else None

    async def _thread_for(
        self,
        room_id: str,
        event_id: str,
        info: EventInfo,
    ) -> str | None:
        if info.can_be_thread_root:
            return event_id
        if info.thread_id is not None:
            return info.thread_id

        async def fetch(ancestor_room: str, ancestor_id: str) -> EventInfo | None:
            source = await self.event(ancestor_room, ancestor_id)
            return EventInfo.from_event(source) if source is not None else None

        async def no_lookup(_room: str, _event: str) -> None:
            return None  # A journal shortcut may cross inaccessible ancestors.

        async def prove(root_room: str, root_id: str) -> ThreadResolution:
            if await self._has_visible_thread_child(root_room, root_id):
                return ThreadResolution(ThreadResolutionState.THREADED, root_id)
            return ThreadResolution(ThreadResolutionState.INDETERMINATE)

        resolution = await resolve_event_thread_membership(
            room_id,
            info,
            access=ThreadMembershipAccess(no_lookup, fetch, prove),
        )
        return resolution.thread_id

    async def _has_visible_thread_child(self, room_id: str, root_id: str) -> bool:
        """Prove a native child without depending on the local index or triggering hydration."""
        limit = 8
        with suppress(*LINK_READ_ERRORS, TimeoutError):
            async with (
                asyncio.timeout(3),
                aclosing(
                    self.context.client.room_get_event_relations(
                        room_id,
                        root_id,
                        rel_type=RelationshipType.thread,
                        limit=limit,
                    ),
                ) as children,
            ):
                # The SDK limit is per page, not a cap on its iterator.
                for _ in range(limit):
                    event = await anext(children, None)
                    if event is None:
                        break
                    source = self._message_source(room_id, event)
                    if (
                        source is not None
                        and is_event_id(child_id := source.get("event_id"))
                        and child_id != root_id
                        and EventInfo.from_event(source).thread_id == root_id
                        and await self.visible(room_id, source.get("origin_server_ts"))
                    ):
                        return True
        return False
