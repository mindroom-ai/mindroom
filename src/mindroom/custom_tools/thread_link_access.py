"""Requester and output-audience authorization for thread-link evidence."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import nio
from aiohttp import ClientError

from mindroom.contacts.store import is_contact_room
from mindroom.custom_tools.attachment_helpers import room_access_allowed
from mindroom.custom_tools.room_read_history import RoomReadHistoryWindow
from mindroom.matrix.client_visible_messages import room_timeline_event_source
from mindroom.matrix.conversation_hydration import readable_event
from mindroom.matrix.event_info import EventInfo
from mindroom.matrix.event_types import VISIBLE_MESSAGE_EVENT_TYPES
from mindroom.matrix.history_visibility import is_valid_history_timestamp
from mindroom.matrix.thread_fork_access import RoomAudience, read_room_audience, room_audience_has_history
from mindroom.matrix.thread_links import Endpoint, is_event_id, is_room_id
from mindroom.matrix.thread_membership import (
    ThreadMembershipAccess,
    ThreadResolution,
    ThreadResolutionState,
    resolve_event_thread_membership,
)
from mindroom.requester_identity import equivalent_requester_ids, is_human_requester_id

if TYPE_CHECKING:
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

__all__ = ["LINK_READ_ERRORS", "LinkAccess"]

LINK_READ_ERRORS = (ClientError, nio.LocalProtocolError, nio.RemoteProtocolError, OSError, ValueError)


@dataclass(slots=True)
class LinkAccess:
    """Cache verified snapshots for this invocation only; never trust sync membership alone."""

    context: ToolRuntimeContext
    # Only use encrypted reads to operate on opaque Matrix metadata, never for shared disclosure.
    for_wire: bool = field(default=False, kw_only=True)
    _rooms: dict[str, tuple[RoomAudience, RoomReadHistoryWindow] | None] = field(default_factory=dict)
    _events: dict[tuple[str, str], dict[str, Any] | None] = field(default_factory=dict)
    _audience: dict[tuple[str, str, int], bool] = field(default_factory=dict)

    async def room(self, room_id: str) -> tuple[RoomAudience, RoomReadHistoryWindow] | None:
        """Check both the tool's read scope and the real requester's joined membership."""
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
            audience = await read_room_audience(ctx.client, room_id)
        except LINK_READ_ERRORS:
            return None
        if audience is None or ctx.client.user_id not in audience.history.joined_members:
            return None
        cached = ctx.client.rooms.get(room_id)
        # Fail closed on inconsistent delivery state; the bot's keys cannot prove anyone else's.
        if (cached is not None and cached.encrypted != audience.encrypted) or (
            audience.encrypted and not self.for_wire
        ):
            return None
        if not (audience.history.joined_members.keys() & equivalent_requester_ids(ctx.requester_id, config, paths)):
            return None
        return audience, RoomReadHistoryWindow(ctx, room_id, audience.history, _for_requester=True)

    def event_source(self, room_id: str, event: nio.Event) -> dict[str, Any] | None:
        """Reject foreign or redacted events, and read ciphertext only for wire operations."""
        if not self.for_wire and (isinstance(event, nio.MegolmEvent) or event.decrypted):
            return None
        if isinstance(event, nio.MegolmEvent) and not event.room_id:
            event.room_id = room_id
        clear = readable_event(self.context.client, event)
        return room_timeline_event_source(clear, room_id) if clear is not None else None

    async def visible(self, room_id: str, *timestamps: object, output_room_id: str | None = None) -> bool:
        """Check requester and audience history for the allowed evidence channel."""
        output_room_id = self.context.room_id if output_room_id is None else output_room_id
        if room_id == output_room_id:
            source = output = await self.room(room_id)
        else:
            source, output = await asyncio.gather(self.room(room_id), self.room(output_room_id))
        if source is None or output is None:
            return False
        for ts in timestamps:
            if not is_valid_history_timestamp(ts) or not await source[1].allows_timestamp(ts):
                return False
            key = (room_id, output_room_id, ts)
            if key not in self._audience:
                ctx = self.context
                self._audience[key] = await room_audience_has_history(
                    ctx.client,
                    ctx.current_config,
                    ctx.runtime_paths,
                    source=(room_id, source[0]),
                    output=(output_room_id, output[0]),
                    requester_id=ctx.requester_id,
                    timestamp=ts,
                )
            if not self._audience[key]:
                return False
        return True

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
            response = await self.context.client.room_get_event(room_id, event_id)
        except LINK_READ_ERRORS:
            return None
        if not isinstance(response, nio.RoomGetEventResponse) or not isinstance(response.event, nio.Event):
            return None
        source = self.event_source(room_id, response.event)
        if (
            source is None
            or source.get("event_id") != event_id
            or source.get("type") not in VISIBLE_MESSAGE_EVENT_TYPES
            or not isinstance(source.get("content"), dict)
            or not await room[1].allows_raw_event(source)
        ):
            return None
        return source

    async def anchor(
        self,
        endpoint: Endpoint,
        event_id: str,
        *,
        output_room_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Verify that a live event is the claimed root or a reply that belongs to it."""
        source = await self.event(endpoint.room_id, event_id)
        if source is None:
            return None
        info = EventInfo.from_event(source)
        if event_id == endpoint.thread_id:
            valid = info.can_be_thread_root
        else:
            valid = (
                not info.is_edit
                and await self._thread_for(endpoint.room_id, event_id, info, output_room_id) == endpoint.thread_id
            )
        if valid and await self.visible(
            endpoint.room_id,
            source.get("origin_server_ts"),
            output_room_id=output_room_id,
        ):
            return source
        return None

    async def endpoint(self, room_id: str, event_id: str) -> tuple[Endpoint, str] | None:
        """Resolve an accessible message permalink or tool target to its original anchor and root."""
        source = await self.event(room_id, event_id)
        if source is None:
            return None
        info = EventInfo.from_event(source)
        if info.is_edit and is_event_id(original := info.original_event_id):
            if not await self.visible(room_id, source.get("origin_server_ts")):
                return None
            event_id = original
            if (source := await self.event(room_id, event_id)) is None:
                return None
            info = EventInfo.from_event(source)
        if not await self.visible(room_id, source.get("origin_server_ts")) or info.is_edit:
            return None
        root = await self._thread_for(room_id, event_id, info, None)
        if root is not None and await self.anchor(endpoint := Endpoint(room_id, root), root):
            return endpoint, event_id
        return None

    async def _thread_for(
        self,
        room_id: str,
        event_id: str,
        info: EventInfo,
        output_room_id: str | None,
    ) -> str | None:
        if info.can_be_thread_root:
            return event_id
        if info.thread_id is not None:
            return info.thread_id

        async def fetch(ancestor_room: str, ancestor_id: str) -> EventInfo | None:
            source = await self.event(ancestor_room, ancestor_id)
            timestamp = (source or {}).get("origin_server_ts")
            return (
                EventInfo.from_event(source)
                if await self.visible(ancestor_room, timestamp, output_room_id=output_room_id)
                else None
            )

        async def no_lookup(_room: str, _event: str) -> None:
            return None  # A journal shortcut may cross inaccessible ancestors.

        async def prove(root_room: str, root_id: str) -> ThreadResolution:
            # Inspect the indexed window only. Legacy ancestry never starts a hydration.
            page = await self.context.conversation_reader.read(room_id=root_room, thread_id=root_id, limit=8)
            for message in page.messages:
                if message.logical_event_id != root_id:
                    child = await fetch(root_room, message.logical_event_id)
                    if child is not None and child.thread_id == root_id:
                        return ThreadResolution(ThreadResolutionState.THREADED, root_id)
            return ThreadResolution(ThreadResolutionState.INDETERMINATE)

        resolution = await resolve_event_thread_membership(
            room_id,
            info,
            event_id=event_id,
            access=ThreadMembershipAccess(no_lookup, fetch, prove),
        )
        return resolution.thread_id
