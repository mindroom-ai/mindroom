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
    result_page: int,
) -> tuple[list[dict[str, str]], int | None]:
    """Scan recent markers in one bounded room window, or check two roots directly."""
    peers: list[Endpoint] = []
    with suppress(TimeoutError):
        async with asyncio.timeout(20):
            local, raw_count = await read_local_markers(access, focus)
            if raw_count is None:
                return [], None
            if other is None:
                if not any(record.visible and record.marker.op == "link" for record in local):
                    return [], None
                rooms = await access.discovery_rooms(limit=_ROOM_LIMIT)
                candidates = await _discover(access, focus, local, [focus.room_id, *rooms])
            else:
                candidates = [other]
            for peer in candidates:
                # Discovery pages may omit tombstones or include unreadable or redacted roots.
                if await access.root(peer) is None:
                    continue
                remote, raw_count = await read_local_markers(access, peer)
                if raw_count is not None and active_link_ids(local | remote, focus, peer):
                    peers.append(peer)
    start = result_page * _RESULT_LIMIT
    end = start + _RESULT_LIMIT
    return (
        [{"room_id": ep.room_id, "thread_id": ep.thread_id} for ep in peers[start:end]],
        result_page + 1 if len(peers) > end else None,
    )


async def _discover(
    access: LinkAccess,
    focus: Endpoint,
    local: set[LinkRecord],
    rooms: list[str],
) -> list[Endpoint]:
    async def scan(room_id: str) -> set[LinkRecord]:
        with suppress(*LINK_READ_ERRORS, TimeoutError):
            async with asyncio.timeout(2):
                return {record for record in await room_markers(access, room_id) if record.endpoint != focus}
        return set()

    candidates = local.union(*await asyncio.gather(*(scan(room_id) for room_id in rooms)))
    return sorted({b if a == focus else a for _, a, b in marker_pairs(candidates) if focus in (a, b)})
