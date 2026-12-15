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

__all__ = ["RemoteOrigin", "prepare_origin", "publish_origin"]

logger = get_logger(__name__)
# Auxiliary reads and writes cannot use up matrix_message's delivery deadline.
_ORIGIN_TIMEOUT = 3.0


@dataclass(frozen=True, slots=True)
class RemoteOrigin:
    """Only durable IDs, never a copy of the source message or its sender's text."""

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
    if not await access.anchor(source, anchor, output_room_id=source.room_id):
        return False
    return output_room_id == source.room_id or bool(await access.anchor(source, anchor, output_room_id=output_room_id))


async def prepare_origin(
    context: ToolRuntimeContext,
    room_id: str,
    thread_id: str | None,
    *,
    starts_thread: bool,
    keyed: bool = False,
) -> tuple[dict[str, object], RemoteOrigin | None]:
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
            if not await _visible_source(access, source, root, room_id):
                return {}, None
            if keyed and not await _clear_pair(access, source.room_id, room_id):
                # Neither a pending payload nor its plaintext receipt can safely hold the pair.
                return {}, None
            trigger = context.membership_turn_id  # The envelope's source; not necessarily the reply target.
            anchor = (
                trigger if is_event_id(trigger) and await _visible_source(access, source, trigger, room_id) else root
            )
            if room_id == source.room_id:
                return {ORIGIN_KEY: {"v": 1, "thread_id": root, "event_id": anchor}}, None
            remote = RemoteOrigin(source.room_id, root, anchor, new_link_id())
            return {ORIGIN_KEY: {"v": 1, "id": remote.id}}, remote
    except Exception:
        logger.warning("Thread origin could not be prepared", exc_info=True)
        return {}, None


async def _clear_pair(access: LinkAccess, source_room_id: str, destination_room_id: str) -> bool:
    for room_id in (source_room_id, destination_room_id):
        snapshot = await access.room(room_id)
        cached = access.context.client.rooms.get(room_id)
        if snapshot is None or snapshot[0].encrypted or (cached is not None and cached.encrypted):
            return False
    return True


async def publish_origin(
    context: ToolRuntimeContext,
    origin: RemoteOrigin | None,
    room_id: str,
    *,
    transaction_id: str | None = None,
    replay_receipt: tuple[str, str] | None = None,
) -> None:
    """Try the local marker after delivery; a replay must prove the unchanged pair again."""
    if origin is None:
        return
    try:
        async with asyncio.timeout(_ORIGIN_TIMEOUT):
            access = LinkAccess(context)
            source = Endpoint(origin.room_id, origin.thread_id)
            if not await _visible_source(access, source, source.thread_id, room_id) or not await _visible_source(
                access,
                source,
                origin.event_id,
                room_id,
            ):
                return
            restrictions = context.turn_restrictions
            if replay_receipt is not None:
                if not await _clear_pair(access, source.room_id, room_id):
                    return
                event_id, root_id = replay_receipt
                destination = Endpoint(room_id, root_id)
                if not await access.anchor(destination, root_id, output_room_id=room_id):
                    return
                event = await access.anchor(destination, event_id, output_room_id=room_id)
                if event is None or event.get("sender") != context.client.user_id:
                    return
                content = event["content"]
                if parse_origin(content) != origin.id:
                    return
                restrictions = TurnRestrictions.combine((restrictions, turn_restrictions_from_trusted_content(content)))
            await send_message_result(
                context.client,
                origin.room_id,
                {
                    **link_content(LinkMarker("origin", origin.id, origin.thread_id, origin.event_id)),
                    SUPPRESS_PUSH_KEY: True,
                },
                provenance=TurnOutput(restrictions),
                message_type=LINK_EVENT_TYPE,
                transaction_id=transaction_id,
            )
    except Exception:
        logger.warning("Thread origin marker could not be sent", exc_info=True)
