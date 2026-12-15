"""Best-effort thread origin on the actual Matrix tool send, never a second message."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindroom.custom_tools.thread_link_access import LinkAccess
from mindroom.logging_config import get_logger
from mindroom.matrix.client_delivery import send_message_result
from mindroom.matrix.provenance import TurnOutput
from mindroom.matrix.thread_links import (
    LINK_EVENT_TYPE,
    ORIGIN_KEY,
    Endpoint,
    LinkMarker,
    is_event_id,
    link_content,
    new_link_id,
    parse_origin,
)
from mindroom.matrix_content_keys import SUPPRESS_PUSH_KEY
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

    room_id: str
    thread_id: str
    event_id: str
    id: str


async def _visible_source(
    access: LinkAccess,
    source: Endpoint,
    anchor: str,
    output_room_id: str,
) -> bool:
    for event_id in dict.fromkeys((source.thread_id, anchor)):
        if not await access.anchor(source, event_id, output_room_id=source.room_id):
            return False
        if output_room_id != source.room_id and not await access.anchor(
            source,
            event_id,
            output_room_id=output_room_id,
        ):
            return False
    return True


async def _origin_visible(
    access: LinkAccess,
    source: Endpoint,
    anchor: str,
    room_id: str,
    thread_id: str | None,
) -> bool:
    if not await _visible_source(access, source, anchor, room_id):
        return False
    # Before a new thread is delivered, _visible_source already proves the destination room is clear.
    return thread_id is None or bool(
        await access.anchor(Endpoint(room_id, thread_id), thread_id, output_room_id=room_id),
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
            if not await _origin_visible(access, source, root, room_id, thread_id):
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
                return {ORIGIN_KEY: {"v": 1, "thread_id": root, "event_id": anchor}}, None
            remote = _RemoteOrigin(source.room_id, root, anchor, new_link_id())
            return {ORIGIN_KEY: {"v": 1, "id": remote.id}}, remote
    except Exception:
        logger.warning("Thread origin could not be prepared", exc_info=True)
        return {}, None


async def publish_origin(
    context: ToolRuntimeContext,
    origin: _RemoteOrigin | None,
    destination: Endpoint,
    event_id: str,
) -> None:
    """Try the local marker only after proving the actual delivery."""
    if origin is None:
        return
    try:
        async with asyncio.timeout(_ORIGIN_TIMEOUT):
            access = LinkAccess(context)
            source = Endpoint(origin.room_id, origin.thread_id)
            room_id = destination.room_id
            if not await _origin_visible(access, source, origin.event_id, room_id, destination.thread_id):
                return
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
            await send_message_result(
                context.client,
                origin.room_id,
                {
                    **link_content(LinkMarker("origin", origin.id, origin.thread_id, origin.event_id)),
                    SUPPRESS_PUSH_KEY: True,
                },
                provenance=TurnOutput(restrictions),
                message_type=LINK_EVENT_TYPE,
            )
    except Exception:
        logger.warning("Thread origin marker could not be sent", exc_info=True)
