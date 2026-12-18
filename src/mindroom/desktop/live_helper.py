"""A single local, expiring offer. Pinned Olm carries only ephemeral public keys and the call binding."""

from __future__ import annotations

import asyncio
import base64
import time
from contextlib import suppress
from typing import TYPE_CHECKING, cast
from uuid import UUID, uuid4

from mindroom.desktop.live_bridge import LiveBridge
from mindroom.desktop.live_crypto import LiveCipher, LiveHandshake
from mindroom.desktop.protocol import DESKTOP_LIVE_SESSION_EVENT_TYPE, event_content
from mindroom.matrix.olm_to_device import authenticated_sender_matches, send_encrypted_to_device

if TYPE_CHECKING:
    from collections.abc import Callable

    import nio

    from mindroom.desktop.bridge import DesktopBridge

__all__ = ["LiveHelper"]
_DENIED = "Live desktop negotiation failed."
_OBSERVATION_REPLY_SECONDS = 2.0  # Leave headroom for pairing and transport within the agent's 3s request timeout.

type _ReservedObservation = tuple[str, int, asyncio.TimerHandle]


class LiveHelper:
    """Scoped to one native open request; dispatch never blocks the native reader or cancellation."""

    def __init__(
        self,
        bridge: DesktopBridge,
        parameters: dict[str, object],
        emit: Callable[[str | None], None],
        *,
        active: Callable[[], bool] = lambda: True,
    ) -> None:
        fields = {"room_id", "user_id", "device_id", "agent_user_id", "agent_device_id", "track_sid", "share_id"}
        data = cast("dict[str, str]", parameters)
        source = parameters.get("source")
        if (
            parameters.keys() != fields | {"source"}
            or not isinstance(source, dict)
            or any(
                not isinstance(data[k], str) or not 0 < len(data[k]) <= 255 or not data[k].isprintable() for k in fields
            )
            or str(UUID(data["share_id"])) != data["share_id"]
            or not bridge.client.device_id
            or data["device_id"] == bridge.client.device_id
            or bridge.live_answer is not None
        ):
            raise ValueError(_DENIED)
        self._bridge = bridge
        self._emit = emit
        self._active = active
        self._answer_key: str | None = None
        self._answered = asyncio.Event()
        self._keys = LiveHandshake()
        self._offer: dict[str, object] = {
            **parameters,
            "helper_device_id": bridge.client.device_id,
            "key": self._keys.public_key,
        }
        self._cipher: LiveCipher | None = None
        self._ready = asyncio.Event()
        self._monitor: asyncio.Task[None] | None = None
        self._work: asyncio.Task[None] | None = None
        self._work_generation = 0
        self._reserved_observation: _ReservedObservation | None = None
        self._challenge: tuple[str, float] | None = None
        self._until = time.monotonic() + 10
        self.closed = False
        self._live = LiveBridge(
            bridge,
            user_id=data["user_id"],
            room_id=data["room_id"],
            agent_user_id=data["agent_user_id"],
            agent_device_id=data["agent_device_id"],
            source=source,
            connected=self._connected,
        )

    def _connected(self) -> bool:
        return not self.closed and time.monotonic() < self._until and self._active()

    async def open(self) -> None:
        """Wait for both directions of the data route, not merely Olm delivery."""
        if self.closed or self._monitor:
            raise ValueError(_DENIED)
        self._monitor = asyncio.create_task(self._watch())
        try:
            await self._negotiate()
        except BaseException:
            self.close()
            raise

    async def _negotiate(self) -> None:
        async with asyncio.timeout(10):
            if not await self._live.confirm():
                raise ValueError(_DENIED)
        self._until = time.monotonic() + 14
        async with asyncio.timeout(14):
            self._bridge.live_answer = self._answer
            await send_encrypted_to_device(
                self._bridge.client,
                self._live.controller,
                event_type=DESKTOP_LIVE_SESSION_EVENT_TYPE,
                content=self._offer,
                authorize=self._live.valid,
            )
            # Olm callbacks may run before the sending task resumes. Never ping on an
            # aborted offer, even if the pinned reply has already been delivered.
            await self._answered.wait()
            key = self._answer_key
            if not key or not self._live.valid():
                raise ValueError(_DENIED)
            self._cipher = self._keys.finish(key, self._offer, helper=True)
            self._ping()
            await self._ready.wait()
            if self._live.valid():
                return
        raise ValueError(_DENIED)

    def _answer(self, event: nio.AuthenticatedToDeviceEvent) -> None:
        if self._answered.is_set() or not authenticated_sender_matches(
            self._bridge.client,
            event,
            self._live.controller,
        ):
            return
        try:
            reply = event_content(event.source)
            if reply.get("offer") != self._keys.public_key or not isinstance(key := reply.get("key"), str):
                return
            self._answer_key = key
            self._answered.set()
        except Exception:
            self.close()

    def _send(self, message: dict[str, object]) -> None:
        if self._cipher is None or not self._live.valid():
            raise ValueError(_DENIED)
        self._emit(self._cipher.seal(message))

    def _ping(self) -> None:
        self._challenge = uuid4().hex, time.monotonic()
        self._send({"ping": self._challenge[0]})

    async def _watch(self) -> None:
        try:
            while self._live.valid():
                await asyncio.sleep(0.35)
                if self._cipher and not self._challenge:
                    self._ping()
        except Exception:
            return
        finally:
            self.close()

    def packet(self, packet: str) -> None:
        """Authenticate and reserve sequence immediately, even when waiting for physical confirmation."""
        if not self._cipher or not self._live.valid():
            self.close()
            return
        try:
            body = self._cipher.open(packet)
            if self._challenge and body == {"pong": self._challenge[0]}:
                # A buffered response can never extend liveness beyond its original local challenge.
                self._until = self._challenge[1] + 1.5
                self._challenge = None
                if not self._ready.is_set():
                    self._send({"ready": True})
                    self._ready.set()
            elif body == {"cancel": True}:
                self._clear_reserved_observation()
                self._live.interrupt()
            elif body == {"close": True}:
                self.close()
            elif (
                self._ready.is_set()
                and isinstance(request := body.get("id"), str)
                and isinstance(command := body.get("command"), dict)
            ):
                self._admit(request, command)
            else:
                self.close()
        except Exception:
            self.close()

    def _admit(self, request: str, command: dict[str, object]) -> None:
        generation = self._live.generation
        if self._work is None or self._work.done():
            self._work_generation = generation
            self._work = asyncio.create_task(self._run(request, command, generation))
        elif (
            generation != self._work_generation
            and self._reserved_observation is None
            and command == {"action": "observe"}
        ):
            timer = asyncio.get_running_loop().call_later(
                _OBSERVATION_REPLY_SECONDS,
                self._expire_reserved_observation,
            )
            self._reserved_observation = request, generation, timer
        else:
            self._send({"id": request, "result": {"ok": False, "error": "busy"}})

    def _clear_reserved_observation(self) -> None:
        reserved, self._reserved_observation = self._reserved_observation, None
        if reserved is not None:
            reserved[2].cancel()

    def _expire_reserved_observation(self) -> None:
        reserved, self._reserved_observation = self._reserved_observation, None
        if reserved is None:
            return
        request, generation, _ = reserved
        if generation != self._live.generation:
            return
        try:
            self._send({"id": request, "result": {"ok": False, "error": "busy"}})
        except Exception:
            self.close()

    async def _run(self, request: str, command: dict[str, object], generation: int) -> None:
        reserved = None
        try:
            while True:
                await self._reply(request, command, generation, reserved)
                next_observation = self._reserved_observation
                if next_observation is None or next_observation is reserved:
                    return
                # execute() has released serialization, but the reply timer still covers capture.
                reserved = next_observation
                request, generation, _ = reserved
                self._work_generation = generation
                command = {"action": "observe"}
        finally:
            self._clear_reserved_observation()

    async def _reply(
        self,
        request: str,
        command: dict[str, object],
        generation: int,
        reserved: _ReservedObservation | None,
    ) -> None:
        try:
            if generation != self._live.generation:
                return
            if not self._live.valid():
                self.close()
                return
            result = await self._live.execute(command)
            if generation != self._live.generation:
                return
            if reserved is None or self._reserved_observation is reserved:
                jpeg = result.pop("jpeg", None)
                if isinstance(jpeg, bytes):
                    for start in range(0, len(jpeg), 6000):
                        self._send({"id": request, "chunk": base64.b64encode(jpeg[start : start + 6000]).decode()})
                self._send({"id": request, "result": result})
            if result.get("error") == "user_takeover":
                self.close()
        except Exception:
            self.close()

    def close(self) -> None:
        """Invalidate ongoing OS delivery synchronously; never wait on a potentially blocked action."""
        if self.closed:
            return
        self.closed = True
        self._clear_reserved_observation()
        self._bridge.live_answer = None
        self._answered.set()
        self._ready.set()
        if self._monitor and self._monitor is not asyncio.current_task():
            self._monitor.cancel()
        self._live.cancel()
        if self._cipher:
            self._cipher.close()
        with suppress(Exception):
            self._emit(None)
