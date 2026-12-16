"""Best-effort pairing after the original successful matrix_message send."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from mindroom.custom_tools.thread_link_access import LinkAccess
from mindroom.custom_tools.thread_link_markers import mutate_pair
from mindroom.logging_config import get_logger
from mindroom.matrix.event_info import EventInfo
from mindroom.matrix.thread_links import Endpoint
from mindroom.turn_restrictions import TurnRestrictions, turn_restrictions_from_trusted_content

if TYPE_CHECKING:
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

__all__ = ["link_delivered_thread"]

logger = get_logger(__name__)


async def link_delivered_thread(
    context: ToolRuntimeContext,
    *,
    room_id: str,
    thread_id: str,
    event_id: str,
) -> None:
    """Use the authoritative turn and acknowledged destination, never model-supplied provenance."""
    source_id = context.resolved_thread_id
    if source_id is None:
        return
    focus, dest = Endpoint(context.room_id, source_id), Endpoint(room_id, thread_id)
    if focus == dest:
        return
    # The normal send and any durable receipt are already complete. No retry or repair on failure.
    try:
        async with asyncio.timeout(3):
            access = LinkAccess(context)
            delivered = await access.event(room_id, event_id)
            if delivered is None or delivered.get("sender") != context.client.user_id:
                return
            info = EventInfo.from_event(delivered)
            if not (info.can_be_thread_root if event_id == thread_id else info.thread_id == thread_id):
                return
            if not await access.visible(room_id, delivered.get("origin_server_ts"), output_room_id=room_id):
                return
            restrictions = TurnRestrictions.combine(
                (context.turn_restrictions, turn_restrictions_from_trusted_content(delivered["content"])),
            )
            await mutate_pair(access, "link", focus, dest, restrictions)
    except Exception:
        # Optional metadata must never turn a delivered message into a failed send.
        logger.debug("Could not link delivered Matrix thread")
