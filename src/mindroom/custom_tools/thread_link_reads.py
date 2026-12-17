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

_LinkKey = tuple[str, str]


def _link_key(record: LinkRecord) -> _LinkKey:
    return record.sender, record.marker.id


async def collect_thread_links(
    access: LinkAccess,
    focus: Endpoint,
    other: Endpoint | None,
    *,
    result_page: int,
) -> tuple[list[dict[str, str]], int | None]:
    """Discover links locally first, or check two known roots directly."""
    peers: list[Endpoint] = []
    with suppress(TimeoutError):
        async with asyncio.timeout(20):
            local, raw_count = await read_local_markers(access, focus)
            if raw_count is None:
                return [], None
            if other is None:
                # A focus tombstone cancels the ID regardless of sender or visibility.
                canceled = {record.marker.id for record in local if record.marker.op == "unlink"}
                keys = {
                    _link_key(record)
                    for record in local
                    if record.visible and record.marker.op == "link" and record.marker.id not in canceled
                }
                if not keys:
                    return [], None
                candidates, invalidated = await _discover(access, focus, local, keys)
                # A read of just two roots must not resurrect a key seen at three endpoints.
                local = {
                    record for record in local if record.marker.op != "link" or _link_key(record) not in invalidated
                }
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
    keys: set[_LinkKey],
) -> tuple[list[Endpoint], set[_LinkKey]]:
    async def scan(room_id: str, *, budget: float) -> set[LinkRecord]:
        with suppress(*LINK_READ_ERRORS, TimeoutError):
            async with asyncio.timeout(budget):
                return {record for record in await room_markers(access, room_id) if record.endpoint != focus}
        return set()

    endpoints = {key: {focus} for key in keys}

    def observe(records: set[LinkRecord]) -> None:
        for record in records:
            if record.marker.op == "link" and (key := _link_key(record)) in endpoints:
                endpoints[key].add(record.endpoint)

    discovered = await scan(focus.room_id, budget=5)
    observe(discovered)
    # Other rooms cannot unlink a local pair. Look farther only for keys with no
    # distinct endpoint yet, while honoring ambiguous keys in all evidence we do see.
    if any(len(seen) == 1 for seen in endpoints.values()):
        rooms = await access.discovery_rooms(limit=_ROOM_LIMIT)
        for records in await asyncio.gather(*(scan(room_id, budget=2) for room_id in rooms)):
            observe(records)
            discovered.update(records)

    invalidated = {key for key, seen in endpoints.items() if len(seen) > 2}
    candidates = {b if a == focus else a for _, a, b in marker_pairs(local | discovered) if focus in (a, b)}
    return sorted(candidates), invalidated
