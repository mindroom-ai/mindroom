"""Ordered, opaque desktop packets for one explicitly bound LiveKit peer."""

from __future__ import annotations

import asyncio
import base64
import json
from collections import deque
from contextvars import ContextVar
from typing import TYPE_CHECKING, Final
from uuid import uuid4

if TYPE_CHECKING:
    from collections.abc import Callable

    from livekit import rtc

__all__ = ["LiveRelay", "desktop_turn", "valid_packet"]

_TOPIC = "mindroom.desktop.live.v1"
_MAX_EVENT = 12_800
_MAX_PACKET = 12_000
_INVALIDATE: Final = (
    "participant_connected",
    "participant_disconnected",
    "disconnected",
    "reconnecting",
    "reconnected",
    "connection_state_changed",
)
# Snapshot on GPT-Live submission, not when a queued delegation gets the lock.
desktop_turn: ContextVar[str | None] = ContextVar("desktop_turn", default=None)


def valid_packet(packet: object) -> bool:
    """Only transport canonical bounded base64, never interpret the ciphertext."""
    if not isinstance(packet, str) or not 0 < len(packet) <= _MAX_PACKET:
        return False
    try:
        return base64.b64encode(base64.b64decode(packet, validate=True)).decode() == packet
    except ValueError:
        return False


class LiveRelay:
    """One child-side registration; a new bind always gets new listeners and a fresh queue."""

    def __init__(
        self,
        room: rtc.Room,
        binding: str,
        identity: str,
        share_id: str,
        receive: Callable[[str | None], None],
        media_ready: Callable[[], bool],
    ) -> None:
        from livekit import rtc  # noqa: PLC0415

        self.binding = binding
        self.turn = binding
        self._media_ready = media_ready
        self._room = room
        self._identity = identity
        self._participant = room.remote_participants.get(identity)
        self._share_id = share_id
        self._receive = receive
        self._connected = rtc.ConnectionState.CONN_CONNECTED
        self._reliable = rtc.DataPacketKind.KIND_RELIABLE
        self._queue: deque[str] = deque()
        self._publisher: asyncio.Task[None] | None = None
        self.closed = False
        room.on("data_received", self._on_data)
        for event in _INVALIDATE:
            room.on(event, self.close)
        if not self._ready():
            self.close()

    def _ready(self) -> bool:
        peers = self._room.remote_participants
        return (
            self._media_ready()
            and self._room.connection_state == self._connected
            and len(peers) == 1
            and self._participant is not None
            and self._participant.identity == self._identity
            and peers.get(self._identity) is self._participant
        )

    def _on_data(self, event: rtc.DataPacket) -> None:
        if self.closed or event.topic != _TOPIC or event.kind != self._reliable:
            return
        if not self._ready():
            self.close()
            return
        if event.participant is not self._participant or len(event.data) > _MAX_EVENT:
            return
        try:
            # Count pairs before building a dict so duplicate fields cannot hide an ambiguous share.
            body = json.loads(
                event.data.decode(),
                object_pairs_hook=lambda pairs: dict(pairs) if len(pairs) == 3 else None,
            )
        except (ValueError, RecursionError):
            return
        if (
            isinstance(body, dict)
            and body.keys() == {"v", "share_id", "packet"}
            and type(body["v"]) is int
            and body["v"] == 1
            and body["share_id"] == self._share_id
            and valid_packet(body["packet"])
        ):
            self._receive(body["packet"])

    def interrupt(self) -> None:
        """Rotate the delegation stamp without invalidating the ordered AEAD stream."""
        if not self.closed:
            self.turn = uuid4().hex
            self._receive(self.turn + ":interrupt")

    def send(self, packet: str, *, final: bool) -> None:
        """A terminal cancellation supersedes queued work, including after local barge-in."""
        if final:
            self.close()
        elif self.closed:
            return
        if len(self._queue) >= (1 << 20) // _MAX_EVENT:
            self.close()
            return
        self._queue.append(packet)
        if final or self._publisher is None or self._publisher.done():
            self._publisher = asyncio.create_task(self._publish())

    async def _publish(self) -> None:
        try:
            while self._queue and self._ready():
                envelope = {"v": 1, "share_id": self._share_id, "packet": self._queue.popleft()}
                async with asyncio.timeout(3):  # Never outwait the maximum actionable frame age.
                    await self._room.local_participant.publish_data(
                        json.dumps(envelope).encode(),
                        reliable=True,
                        destination_identities=[self._identity],
                        topic=_TOPIC,
                    )
            if self._queue:
                self.close()
        except Exception:
            self.close()

    def close(self, *_args: object) -> None:
        """Fence both directions before notifying the other process."""
        if self.closed:
            return
        self.closed = True
        self._room.off("data_received", self._on_data)
        for event in _INVALIDATE:
            self._room.off(event, self.close)
        self._queue.clear()
        if self._publisher is not None:
            self._publisher.cancel()
        self._receive(None)
