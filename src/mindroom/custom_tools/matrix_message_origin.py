"""Best-effort thread origin on the actual Matrix tool send, never a second message."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindroom.contacts.store import is_contact_room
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
)
from mindroom.matrix_content_keys import SUPPRESS_PUSH_KEY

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


async def prepare_origin(
    context: ToolRuntimeContext,
    room_id: str,
    thread_id: str | None,
    *,
    starts_thread: bool,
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
        if any(is_contact_room(context.runtime_paths, rid) for rid in {context.room_id, room_id}):
            return {}, None
        endpoint = Endpoint(context.room_id, root)
        trigger = context.reply_to_event_id
        if room_id == context.room_id:
            anchor = root
            if is_event_id(trigger) and trigger != root:
                with suppress(Exception):
                    async with asyncio.timeout(_ORIGIN_TIMEOUT):
                        info = await context.relations.event_info(context.room_id, trigger)
                        if (
                            info is not None
                            and not info.is_edit
                            and (
                                info.thread_id == root
                                or (
                                    info.thread_id is None
                                    and info.has_relations
                                    and await context.relations.admitted_thread_id(context.room_id, trigger) == root
                                )
                            )
                        ):
                            anchor = trigger
            return {ORIGIN_KEY: {"v": 1, "thread_id": root, "event_id": anchor}}, None
        async with asyncio.timeout(_ORIGIN_TIMEOUT):
            access = LinkAccess(context)
            if not await access.anchor(endpoint, root, output_room_id=room_id):
                return {}, None
            anchor = (
                trigger
                if is_event_id(trigger) and await access.anchor(endpoint, trigger, output_room_id=room_id)
                else root
            )
            remote = RemoteOrigin(context.room_id, root, anchor, new_link_id())
            return {ORIGIN_KEY: {"v": 1, "id": remote.id}}, remote
    except Exception:
        logger.warning("Thread origin could not be prepared", exc_info=True)
        return {}, None


async def publish_origin(
    context: ToolRuntimeContext,
    origin: RemoteOrigin | None,
    *,
    transaction_id: str | None = None,
) -> None:
    """Try the local source marker after the underlying message has a receipt."""
    if origin is None:
        return
    try:
        async with asyncio.timeout(_ORIGIN_TIMEOUT):
            if await LinkAccess(context).room(origin.room_id) is None:
                return
            await send_message_result(
                context.client,
                origin.room_id,
                {
                    **link_content(LinkMarker("origin", origin.id, origin.thread_id, origin.event_id)),
                    SUPPRESS_PUSH_KEY: True,
                },
                provenance=TurnOutput(context.turn_restrictions),
                message_type=LINK_EVENT_TYPE,
                transaction_id=transaction_id,
            )
    except Exception:
        logger.warning("Thread origin marker could not be sent", exc_info=True)
