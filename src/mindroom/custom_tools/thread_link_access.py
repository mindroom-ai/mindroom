"""Requester and output-audience authorization for thread-link evidence."""

from __future__ import annotations

import asyncio
from contextlib import aclosing, suppress
from dataclasses import dataclass, field
from itertools import batched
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
from mindroom.matrix.room_membership import cached_joined_member_ids, room_membership_is_complete
from mindroom.matrix.room_thread_pages import RoomThreadsPageError, raw_room_event, raw_room_messages_page
from mindroom.matrix.thread_fork_access import RoomAudience, read_room_audience, room_audience_has_history
from mindroom.matrix.thread_links import LINK_EVENT_TYPE, Endpoint, is_event_id, is_room_id
from mindroom.matrix.thread_membership import (
    ThreadMembershipAccess,
    ThreadResolution,
    ThreadResolutionState,
    resolve_event_thread_membership,
)
from mindroom.requester_identity import equivalent_requester_ids, is_human_requester_id

if TYPE_CHECKING:
    from collections.abc import Set as AbstractSet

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

    async def discovery_rooms(self, *, limit: int) -> list[str]:
        """Return a bounded prefix of rooms verified for the requester and output audience."""
        ctx = self.context
        output = await self.room(ctx.room_id)
        if output is None or output[0].history.visibility == "world_readable":
            return []
        config, paths = ctx.current_config, ctx.runtime_paths
        audience = output[0].members | {ctx.requester_id}
        required = [equivalent_requester_ids(member, config, paths) for member in audience]
        excluded = {ctx.room_id, *ctx.client.encrypted_rooms}
        excluded.update(record.room_id for record in read_contacts(paths).contacts if record.room_id is not None)

        def includes_audience(joined: AbstractSet[str]) -> bool:
            return all(not joined.isdisjoint(ids) for ids in required)

        # Use complete cached rosters only to skip rooms, never to authorize a page hint.
        candidates = sorted(
            room_id
            for room_id, room in ctx.client.rooms.items()
            if room_id not in excluded
            and not room.encrypted
            and is_room_id(room_id)
            and (not room_membership_is_complete(room) or includes_audience(cached_joined_member_ids(room)))
        )

        async def verify(room_id: str) -> str | None:
            with suppress(TimeoutError):
                async with asyncio.timeout(2):
                    source = await self.room(room_id)
                    if source is not None and includes_audience(source[0].history.joined_members.keys()):
                        return room_id
            return None

        authorized: list[str] = []
        # Verify just enough for the requested page and one lookahead, without unbounded fan-out or wait.
        with suppress(TimeoutError):
            async with asyncio.timeout(5):
                for batch in batched(candidates, 8, strict=False):
                    verified = await asyncio.gather(*(verify(room_id) for room_id in batch))
                    authorized.extend(room_id for room_id in verified if room_id is not None)
                    if len(authorized) >= limit:
                        break
        return authorized[:limit]

    def cached_encrypted(self, room_id: str) -> bool:
        """Treat either sync encryption signal as a denial, even after a clear snapshot."""
        client = self.context.client
        cached = client.rooms.get(room_id)
        return room_id in client.encrypted_rooms or (cached is not None and cached.encrypted)

    async def room(self, room_id: str) -> tuple[RoomAudience, RoomReadHistoryWindow] | None:
        """Require a proven clear room, tool read scope, and current requester membership."""
        if self.cached_encrypted(room_id):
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

    async def recent_markers(self, room_id: str) -> list[dict[str, Any]]:
        """Read one bounded page of original cleartext markers for discovery."""
        if await self.room(room_id) is None:
            return []
        try:
            page = await raw_room_messages_page(
                self.context.client,
                room_id,
                start=None,
                event_types=(LINK_EVENT_TYPE,),
            )
        except RoomThreadsPageError:
            return []
        return [source for event in page.chunk[:100] if (source := self.event_source(room_id, event)) is not None]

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

    async def root(self, endpoint: Endpoint, *, output_room_id: str | None = None) -> dict[str, Any] | None:
        """Prove the original root and its visibility in the output room."""
        source = await self.event(endpoint.room_id, endpoint.thread_id)
        if (
            source is not None
            and EventInfo.from_event(source).can_be_thread_root
            and await self.visible(endpoint.room_id, source.get("origin_server_ts"), output_room_id=output_room_id)
        ):
            return source
        return None

    async def endpoint(self, room_id: str, event_id: str) -> Endpoint | None:
        """Resolve a readable root or reply to a readable thread root."""
        source = await self.event(room_id, event_id)
        if source is None or not await self.visible(room_id, source.get("origin_server_ts")):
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
            timestamp = (source or {}).get("origin_server_ts")
            return EventInfo.from_event(source) if await self.visible(ancestor_room, timestamp) else None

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
