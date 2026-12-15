"""Best-effort thread origin on the actual Matrix tool send, never a second message."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindroom.custom_tools.thread_link_access import LinkAccess
from mindroom.custom_tools.thread_link_markers import send_link_marker
from mindroom.logging_config import get_logger
from mindroom.matrix.thread_links import (
    Endpoint,
    LinkMarker,
    LocalOrigin,
    is_event_id,
    new_link_id,
    origin_content,
    parse_origin,
)
from mindroom.turn_restrictions import TurnRestrictions, turn_restrictions_from_trusted_content

if TYPE_CHECKING:
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

__all__ = ["prepare_origin", "publish_origin"]

logger = get_logger(__name__)
# Auxiliary reads and writes cannot use up matrix_message's delivery deadline.
_ORIGIN_TIMEOUT = 3.0


@dataclass(frozen=True, slots=True)
class _RemoteOrigin:
    """In-memory pairing for one send attempt, never a copy of the source message."""

    source: Endpoint
    event_id: str
    id: str


async def _visible_source(
    access: LinkAccess,
    source: Endpoint,
    anchor: str,
    output_room_id: str,
) -> bool:
    return await access.anchor(source, anchor, output_room_id=source.room_id) is not None and (
        output_room_id == source.room_id
        or await access.anchor(source, anchor, output_room_id=output_room_id) is not None
    )


async def prepare_origin(
    context: ToolRuntimeContext,
    room_id: str,
    thread_id: str | None,
    *,
    starts_thread: bool,
) -> tuple[dict[str, object], _RemoteOrigin | None]:
    """Associate a real outgoing message with the turn which caused it, when permitted."""
    root = context.resolved_thread_id
    if (
        not is_event_id(root)
        or (not starts_thread and thread_id is None)
        or (room_id == context.room_id and thread_id == root)
    ):
        return {}, None
    try:
        async with asyncio.timeout(_ORIGIN_TIMEOUT):
            access = LinkAccess(context)
            source = Endpoint(context.room_id, root)
            if not await _visible_source(access, source, root, room_id) or (
                thread_id is not None
                and await access.anchor(Endpoint(room_id, thread_id), thread_id, output_room_id=room_id) is None
            ):
                return {}, None
            anchor = root
            trigger = context.visible_turn_source_event_id
            if (
                is_event_id(trigger)
                and trigger != root
                and (selection := await access.endpoint(source.room_id, trigger)) is not None
            ):
                # An edit drives the turn, but its verified original is the visible jump target.
                endpoint, event_id = selection
                if endpoint == source and (
                    room_id == source.room_id or await access.anchor(source, event_id, output_room_id=room_id)
                ):
                    anchor = event_id
            if room_id == source.room_id:
                return origin_content(LocalOrigin(root, anchor)), None
            remote = _RemoteOrigin(source, anchor, new_link_id())
            return origin_content(remote.id), remote
    except Exception:
        logger.warning("Thread origin could not be prepared", exc_info=True)
        return {}, None


async def publish_origin(
    context: ToolRuntimeContext,
    origin: _RemoteOrigin | None,
    room_id: str,
    thread_id: str | None,
    event_id: str,
) -> None:
    """Try the local marker only after proving the actual delivery."""
    if origin is None:
        return
    try:
        async with asyncio.timeout(_ORIGIN_TIMEOUT):
            access = LinkAccess(context)
            source = origin.source
            if not await _visible_source(access, source, origin.event_id, room_id):
                return
            destination = Endpoint(room_id, thread_id or event_id)
            event = await access.anchor(destination, event_id, output_room_id=room_id)
            if (
                event is None
                or event.get("sender") != context.client.user_id
                or parse_origin(event["content"]) != origin.id
            ):
                return
            restrictions = TurnRestrictions.combine(
                (context.turn_restrictions, turn_restrictions_from_trusted_content(event["content"])),
            )
            marker = LinkMarker("origin", origin.id, source.thread_id, origin.event_id)
            await send_link_marker(context.client, source.room_id, marker, restrictions)
    except Exception:
        logger.warning("Thread origin marker could not be sent", exc_info=True)
