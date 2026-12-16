"""Bounded discovery of visible Matrix thread links, using only marker records."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import TYPE_CHECKING

from mindroom.custom_tools.thread_link_access import LINK_READ_ERRORS
from mindroom.custom_tools.thread_link_markers import active_link_ids, marker_pairs, read_local_markers, room_markers

if TYPE_CHECKING:
    from mindroom.custom_tools.thread_link_access import LinkAccess
    from mindroom.custom_tools.thread_link_markers import LinkRecord
    from mindroom.matrix.thread_links import Endpoint

__all__ = ["collect_thread_links"]

_ROOM_LIMIT = 8
_RESULT_LIMIT = 40


async def collect_thread_links(
    access: LinkAccess,
    focus: Endpoint,
    other: Endpoint | None,
    *,
    room_page: int,
    result_page: int,
) -> tuple[list[dict[str, str]], int | None, int | None]:
    """Scan recent markers in one room batch, or check two roots directly."""
    peers: list[Endpoint] = []
    next_room = None
    with suppress(TimeoutError):
        async with asyncio.timeout(20):
            local, complete = await read_local_markers(access, focus)
            if not complete:
                return [], None, None
            if other is None:
                if not any(record.visible and record.marker.op == "link" for record in local):
                    return [], None, None
                offset = room_page * _ROOM_LIMIT
                end = offset + _ROOM_LIMIT
                rooms = await access.discovery_rooms(limit=end + 1)
                batch = [focus.room_id, *rooms[offset:end]]
                if len(rooms) > end:
                    next_room = room_page + 1
                candidates = await _discover(access, focus, local, batch)
            else:
                candidates = [other]
            for peer in candidates:
                # Discovery pages may omit tombstones or include unreadable or redacted roots.
                if await access.root(peer) is None:
                    continue
                remote, complete = await read_local_markers(access, peer)
                if complete and active_link_ids(local | remote, focus, peer):
                    peers.append(peer)
    start = result_page * _RESULT_LIMIT
    end = start + _RESULT_LIMIT
    return (
        [{"room_id": ep.room_id, "thread_id": ep.thread_id} for ep in peers[start:end]],
        result_page + 1 if len(peers) > end else None,
        next_room,
    )


async def _discover(
    access: LinkAccess,
    focus: Endpoint,
    local: set[LinkRecord],
    batch: list[str],
) -> list[Endpoint]:
    async def scan(room_id: str) -> set[LinkRecord]:
        with suppress(*LINK_READ_ERRORS, TimeoutError):
            async with asyncio.timeout(2):
                return {record for record in await room_markers(access, room_id) if record.endpoint != focus}
        return set()

    candidates = local.union(*await asyncio.gather(*(scan(room_id) for room_id in batch)))
    return sorted({b if a == focus else a for _, a, b in marker_pairs(candidates) if focus in (a, b)})
