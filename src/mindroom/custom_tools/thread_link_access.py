"""Requester and output-audience authorization for thread-link evidence."""

from __future__ import annotations

import asyncio
from contextlib import aclosing, suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import nio
from aiohttp import ClientError
from nio.api import RelationshipType

from mindroom.contacts.store import is_contact_room, read_contacts
from mindroom.custom_tools.attachment_helpers import room_access_allowed
from mindroom.custom_tools.room_read_history import RoomReadHistoryWindow, is_thread_summary_content
from mindroom.matrix.client_visible_messages import (
    is_visible_poll_start_event,
    is_visible_room_message,
    room_timeline_event_source,
)
from mindroom.matrix.event_info import EventInfo
from mindroom.matrix.history_visibility import is_valid_history_timestamp
from mindroom.matrix.room_membership import cached_joined_member_ids
from mindroom.matrix.room_thread_pages import RoomThreadsPageError, raw_room_event, raw_room_messages_page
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
    from collections.abc import Sequence

    from nio.events import BadEventType

    from mindroom.tool_system.runtime_context import ToolRuntimeContext

__all__ = ["LINK_READ_ERRORS", "LinkAccess"]

LINK_READ_ERRORS = (ClientError, nio.LocalProtocolError, nio.RemoteProtocolError, OSError, ValueError)


@dataclass(slots=True)
class LinkAccess:
    """Cache verified snapshots for this invocation only; never trust sync membership alone."""

    context: ToolRuntimeContext
    _rooms: dict[str, tuple[RoomAudience, RoomReadHistoryWindow] | None] = field(default_factory=dict)
    _events: dict[tuple[str, str], dict[str, Any] | None] = field(default_factory=dict)

    async def discovery_rooms(self) -> list[str]:
        """Prefilter partial discovery; selected rooms and evidence still need live authorization."""
        ctx = self.context
        output = await self.room(ctx.room_id)
        if output is None or output[0].history.visibility == "world_readable":
            return []
        config, paths = ctx.current_config, ctx.runtime_paths
        audience = output[0].members | {ctx.requester_id}
        required = [equivalent_requester_ids(member, config, paths) for member in audience]
        excluded = {ctx.room_id, *ctx.client.encrypted_rooms}
        excluded.update(record.room_id for record in read_contacts(paths).contacts if record.room_id is not None)
        return sorted(
            room_id
            for room_id, room in ctx.client.rooms.items()
            if room_id not in excluded
            and not room.encrypted
            and is_room_id(room_id)
            and (joined := cached_joined_member_ids(room))
            and all(not joined.isdisjoint(ids) for ids in required)
        )

    async def room(self, room_id: str) -> tuple[RoomAudience, RoomReadHistoryWindow] | None:
        """Require a proven clear room, tool read scope, and current requester membership."""
        client = self.context.client
        cached = client.rooms.get(room_id)
        if room_id in client.encrypted_rooms or (cached is not None and cached.encrypted):
            return None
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
        if audience is None or audience.encrypted or ctx.client.user_id not in audience.history.joined_members:
            return None
        if not (audience.history.joined_members.keys() & equivalent_requester_ids(ctx.requester_id, config, paths)):
            return None
        return audience, RoomReadHistoryWindow(ctx, room_id, audience.history, _for_requester=True)

    @staticmethod
    def event_source(room_id: str, event: nio.Event | BadEventType | None) -> dict[str, Any] | None:
        """Accept only original cleartext timeline events, never decrypted history."""
        if not isinstance(event, nio.Event) or isinstance(event, nio.MegolmEvent) or event.decrypted:
            return None
        return room_timeline_event_source(event, room_id)

    async def recent_sources(
        self,
        room_id: str,
        *,
        event_types: Sequence[str],
        limit: int,
    ) -> list[tuple[str, dict[str, Any]]]:
        """Read one bounded page of original cleartext timeline sources."""
        try:
            page = await raw_room_messages_page(self.context.client, room_id, start=None, event_types=event_types)
        except RoomThreadsPageError:
            return []
        return [
            (event_id, source)
            for event in page.chunk[:limit]
            if (source := self.event_source(room_id, event)) is not None
            and isinstance(event_id := source.get("event_id"), str)
        ]

    async def visible(self, room_id: str, timestamp: object, *, output_room_id: str | None = None) -> bool:
        """Check requester and output audience history for clear evidence."""
        output_room_id = self.context.room_id if output_room_id is None else output_room_id
        if room_id == output_room_id:
            source = output = await self.room(room_id)
        else:
            source, output = await asyncio.gather(self.room(room_id), self.room(output_room_id))
        if source is None or output is None:
            return False
        if not is_valid_history_timestamp(timestamp) or not await source[1].allows_timestamp(timestamp):
            return False
        ctx = self.context
        return await room_audience_has_history(
            ctx.client,
            ctx.current_config,
            ctx.runtime_paths,
            source=(room_id, source[0]),
            output=(output_room_id, output[0]),
            timestamp=timestamp,
        )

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
        source = self.event_source(room_id, event)
        if (
            source is not None
            and (is_visible_room_message(event) or is_visible_poll_start_event(event))
            and isinstance(content := source.get("content"), dict)
            # Derived summaries can require a full (potentially encrypted) history walk.
            and not is_thread_summary_content(content)
        ):
            return source
        return None

    async def anchor(
        self,
        endpoint: Endpoint,
        event_id: str,
        *,
        output_room_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Prove the live root and, for a reply, its membership and visibility too."""
        if (
            event_id != endpoint.thread_id
            and await self.anchor(endpoint, endpoint.thread_id, output_room_id=output_room_id) is None
        ):
            return None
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
        if info.is_edit:
            if not is_event_id(original := info.original_event_id) or not await self.visible(
                room_id,
                source.get("origin_server_ts"),
            ):
                return None
            event_id = original
            sender = source.get("sender")
            if (source := await self.event(room_id, event_id)) is None or source.get("sender") != sender:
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
            if await self._has_visible_thread_child(root_room, root_id, output_room_id):
                return ThreadResolution(ThreadResolutionState.THREADED, root_id)
            return ThreadResolution(ThreadResolutionState.INDETERMINATE)

        resolution = await resolve_event_thread_membership(
            room_id,
            info,
            access=ThreadMembershipAccess(no_lookup, fetch, prove),
        )
        return resolution.thread_id

    async def _has_visible_thread_child(self, room_id: str, root_id: str, output_room_id: str | None) -> bool:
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
                        and await self.visible(room_id, source.get("origin_server_ts"), output_room_id=output_room_id)
                    ):
                        return True
        return False
