"""Classic and Simplified Sliding settings for the durable Matrix session."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from nio.durable import DurableSyncConfig, SlidingSyncConfig

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from nio.durable import DurableSync

    from mindroom.config.main import Config

__all__ = ["bot_ingestion_config", "has_received_sliding_input", "probe_initial_room_state", "subscribe_sliding_rooms"]

_SLIDING_SYNC_REQUIRED_STATE: tuple[tuple[str, str], ...] = (
    ("m.room.create", ""),
    ("m.room.name", ""),
    ("m.room.topic", ""),
    ("m.room.avatar", ""),
    ("m.room.encryption", ""),
    ("m.room.member", "$LAZY"),
    # The rooms each room lists under it, which the bots in that room join.
    ("m.space.child", "*"),
)


def _sliding_room_config(timeline_limit: int) -> dict[str, object]:
    return {
        "timeline_limit": timeline_limit,
        "required_state": [list(entry) for entry in _SLIDING_SYNC_REQUIRED_STATE],
    }


def _sliding_sync_room_subscriptions(room_ids: Iterable[str], timeline_limit: int) -> dict[str, object]:
    """Subscribe to the given resolved rooms, including rooms outside discovery."""
    return {room_id: _sliding_room_config(timeline_limit) for room_id in room_ids if room_id.startswith("!")}


def has_received_sliding_input(session: DurableSync | None) -> bool:
    """Distinguish new network observations from input replayed before this session polls."""
    source = session._sliding if session is not None else None
    # Pinned nio sets this only when accepting a network response, not when draining its WAL.
    return source is not None and source.accepted_generation is not None


async def probe_initial_room_state(session: DurableSync, room_id: str) -> bool | None:
    """Return whether the joined room is ready, or None while awaiting its state."""
    try:
        async with asyncio.timeout(0):
            ready = await session.wait_for_room_ready(room_id)
    except TimeoutError:
        return None
    # Pinned nio can send to a known encrypted rejoin before the sync frame that establishes its
    # receive baseline. Use nio's existing baseline, the same one it uses to classify history.
    if (
        ready
        and (room := session.client.rooms.get(room_id)) is not None
        and room.encrypted
        and session._metadata.get(room_id, {}).get("baseline") is not True
    ):
        return None
    return ready


async def subscribe_sliding_rooms(
    session: DurableSync,
    config: Config,
    current_rooms: Callable[[], Iterable[str] | None],
) -> None:
    """Subscribe a Sliding source to these rooms and to each joined room whose state nio still waits for.

    Sliding Sync reports a room only through its room list or a subscription, so a joined room outside the list,
    such as one a join just reset or one whose join a restart left unobserved, needs a subscription until its state
    arrives. A Classic source syncs every room.
    """
    if config.matrix_sync.mode != "sliding":
        return
    awaited = [
        room_id for room_id in tuple(session.client.rooms) if await probe_initial_room_state(session, room_id) is None
    ]
    # Compose explicit demand after the awaited probes, not from a stale pre-await snapshot.
    room_ids = current_rooms()
    if room_ids is None:
        return
    await session.update_sliding_subscriptions(
        _sliding_sync_room_subscriptions((*room_ids, *awaited), config.matrix_sync.sliding_timeline_limit),
    )


def bot_ingestion_config(
    config: Config,
    *,
    agent_name: str,
    room_ids: list[str],
    timeout_ms: int,
    sync_filter: dict[str, object],
) -> DurableSyncConfig:
    """Build source settings while both transports retain durable batch ownership."""
    sliding = None
    if config.matrix_sync.mode == "sliding":
        timeline_limit = config.matrix_sync.sliding_timeline_limit
        sliding = SlidingSyncConfig(
            conn_id=f"mindroom-{agent_name}",
            lists={"mindroom": {"ranges": [[0, 99]], **_sliding_room_config(timeline_limit)}},
            room_subscriptions=_sliding_sync_room_subscriptions(room_ids, timeline_limit),
            extensions={
                "to_device": {"enabled": True},
                "e2ee": {"enabled": True},
                "account_data": {"enabled": True},
            },
        )
    return DurableSyncConfig(
        max_response_bytes=config.matrix_sync.max_response_bytes,
        max_pending_bytes=config.matrix_sync.max_pending_bytes,
        sync_timeout_ms=timeout_ms,
        sync_filter=sync_filter,
        sliding=sliding,
    )
