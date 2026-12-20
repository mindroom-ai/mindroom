"""Paired desktop end of a single private call. No persistent commands, images, keys or retries."""

from __future__ import annotations

import asyncio
import base64
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol
from uuid import uuid4

from mindroom.desktop.live_crypto import LiveCipher, LiveHandshake
from mindroom.desktop.protocol import DESKTOP_LIVE_SESSION_EVENT_TYPE, event_content
from mindroom.matrix.olm_to_device import authenticated_sender_matches, send_encrypted_to_device

if TYPE_CHECKING:
    from collections.abc import Callable

    import nio

    from mindroom.desktop.configuration import DesktopComputer
    from mindroom.matrix_rtc.screen_share import ScreenShare

__all__ = ["LiveDesktop", "LiveMedia", "Observation", "delegated_desktop"]
delegated_desktop: ContextVar[LiveDesktop | None] = ContextVar("delegated_desktop", default=None)


class LiveMedia(Protocol):
    """Only the consent-verified screen subscriber can originate these samples."""

    def current_screen_share(self) -> ScreenShare | None:
        """Return the currently authorized and fresh media binding."""
        ...

    def set_screen_listener(self, callback: Callable[[ScreenShare | None], None]) -> None:
        """Observe first sample and any loss of consent or freshness."""
        ...

    async def wait_desktop_bound(self) -> bool:
        """Acknowledge this exact listener before the helper can send its first proof."""
        ...

    def close_desktop(self) -> None:
        """Fence both relay directions; the receiver gets a synchronous terminal notification."""
        ...

    def current_desktop_turn(self) -> bool:
        """Match the exact unsteered delegation epoch."""
        ...

    def bind_desktop(
        self,
        receive: Callable[[str | None], None],
        *,
        identity: str,
        share_id: str,
    ) -> Callable[[str], None]:
        """Install the targeted reliable packet relay."""
        ...


@dataclass(slots=True, repr=False)
class Observation:
    """One helper-originated window, consumed by one response and never a tool argument."""

    state_id: str
    jpeg: bytes
    deadline: float


@dataclass(slots=True)
class _Pending:
    future: asyncio.Future[dict[str, object]]
    request: str = field(default_factory=lambda: uuid4().hex)
    data: bytearray = field(default_factory=bytearray, repr=False)


class LiveDesktop:
    """Never reuse a negotiation after a call, roster, share, controller or transport changes."""

    def __init__(
        self,
        client: nio.AsyncClient,
        media: LiveMedia,
        pairing: Callable[[], DesktopComputer | None],
        authorized: Callable[[], bool],
    ) -> None:
        self._client = client
        self._media = media
        self._pairing = pairing
        self._authorized = authorized
        self._cipher: LiveCipher | None = None
        self._send: Callable[[str], None] | None = None
        self._share: ScreenShare | None = None
        self._offer: nio.AuthenticatedToDeviceEvent | None = None
        self._computer: DesktopComputer | None = None
        self._pending: _Pending | None = None
        self._frame: Observation | None = None
        self._heartbeat: asyncio.Task[None] | None = None
        self._watchdog: asyncio.TimerHandle | None = None
        self._ready = False
        self.closed = False

    def _current(self) -> bool:
        return bool(
            not self.closed
            and self._offer
            and self._computer
            and self._share
            and self._share.source == "screen"
            and self._media.current_screen_share() == self._share
            and self._authorized()
            and authenticated_sender_matches(self._client, self._offer, self._computer.pin),
        )

    def _sample(self, share: ScreenShare | None) -> None:
        if self._share != share:
            self.close()

    async def offer(self, event: nio.AuthenticatedToDeviceEvent) -> None:
        """Authenticate both devices and the live publication before acknowledging an offer."""
        if self._offer is not None or self.closed or event.type != DESKTOP_LIVE_SESSION_EVENT_TYPE:
            return
        self._offer = event
        try:
            async with asyncio.timeout(12):
                data = event_content(event.source)
                row = await asyncio.to_thread(self._pairing)
                if (
                    row is None
                    or not authenticated_sender_matches(self._client, event, row.pin)
                    or data.get("helper_device_id") != row.pin.device_id
                    or data.get("agent_device_id") != self._client.device_id
                    or data.get("agent_user_id") != self._client.user_id
                    or data.get("device_id") == row.pin.device_id
                    or not isinstance(key := data.get("key"), str)
                    or not isinstance(source := data.get("source"), dict)
                    or source.get("kind") != "window"
                ):
                    self.close()
                    return
                self._computer = row
                # The picker may have sent the offer before the first screen frame has arrived.
                sample = asyncio.Event()
                self._media.set_screen_listener(lambda _: sample.set())
                if self._media.current_screen_share() is None:
                    await sample.wait()
                share = self._media.current_screen_share()
                if (
                    share is None
                    or share.source != "screen"
                    or share.user_id != row.pin.user_id
                    or (share.room_id, share.user_id, share.device_id, share.share_id, share.track_sid)
                    != tuple(data.get(name) for name in ("room_id", "user_id", "device_id", "share_id", "track_sid"))
                ):
                    self.close()
                    return
                self._share = share
                if not self._current():
                    self.close()
                    return
                keys = LiveHandshake()
                self._cipher = keys.finish(key, data, helper=False)
                self._send = self._media.bind_desktop(
                    self._receive,
                    identity=share.identity,
                    share_id=share.share_id,
                )
                self._media.set_screen_listener(self._sample)
                if not await self._media.wait_desktop_bound() or not self._current():
                    self.close()
                    return
                self._arm_timeout(14)
                await send_encrypted_to_device(
                    self._client,
                    row.pin,
                    event_type=DESKTOP_LIVE_SESSION_EVENT_TYPE,
                    content={"offer": key, "key": keys.public_key},
                    authorize=self._current,
                )
        except asyncio.CancelledError:
            self.close()
            raise
        except Exception:
            self.close()

    def _arm_timeout(self, seconds: float) -> None:
        if self._watchdog:
            self._watchdog.cancel()
        self._watchdog = asyncio.get_running_loop().call_later(seconds, self.close)

    def _transmit(self, message: dict[str, object]) -> None:
        if self._send and self._cipher:
            self._send(self._cipher.seal(message))

    async def _refresh(self, ping: str) -> None:
        try:
            if await asyncio.to_thread(self._pairing) == self._computer and self._current():
                self._transmit({"pong": ping})
                return
        except Exception:
            self.close()
            return
        self.close()

    def _receive(self, packet: str | None) -> None:  # noqa: C901 - one ordered authenticated stream
        try:
            if packet is None:
                self._finish()
                return
            if not self._cipher or not self._current():
                self.close()
                return
            if packet == "":  # Local, non-wire speech-start notification.
                self.interrupt()
                return
            body = self._cipher.open(packet)
            if isinstance(ping := body.get("ping"), str):
                self._arm_timeout(2)
                if self._heartbeat is not None and not self._heartbeat.done():
                    self.close()
                    return
                self._heartbeat = asyncio.create_task(self._refresh(ping))
            elif body == {"ready": True}:
                self._ready = True
            elif (pending := self._pending) and body.get("id") == pending.request and not pending.future.done():
                if isinstance(chunk := body.get("chunk"), str):
                    pending.data.extend(base64.b64decode(chunk, validate=True))
                    if len(pending.data) > 256 * 1024:
                        self.close()
                elif isinstance(result := body.get("result"), dict):
                    pending.future.set_result(result)
        except Exception:
            self.close()

    def interrupt(self) -> None:
        """Invalidate old response and command capabilities synchronously, without closing voice."""
        if self._frame is not None:
            self.discard(self._frame)
        pending, self._pending = self._pending, None
        if pending and not pending.future.done():
            pending.data.clear()
            pending.future.set_result({"ok": False, "error": "interrupted", "action_outcome": "unknown"})
        try:
            self._transmit({"close" if self.closed else "cancel": True})
        except Exception:
            self.close()

    def close(self) -> None:
        """Release live material, fence queued callbacks and request synchronous cancellation."""
        if self._send is not None:
            self._media.close_desktop()  # Synchronous terminal notification gets priority over queued packets.
        self._finish()

    def _finish(self) -> None:
        if not self.closed:
            self.closed = True
            if self._watchdog:
                self._watchdog.cancel()
            self.interrupt()
            if self._cipher:
                self._cipher.close()
            self._send = None

    async def _request(self, command: dict[str, object]) -> tuple[dict[str, object], bytes]:
        denied: dict[str, object] = {"ok": False, "error": "live_desktop_unavailable", "action_outcome": "not_sent"}
        if self.closed or not self._ready or self._pending or not self._media.current_desktop_turn():
            return denied, b""
        pending = self._pending = _Pending(asyncio.get_running_loop().create_future())
        try:
            async with asyncio.timeout(3):
                if await asyncio.to_thread(self._pairing) != self._computer or not self._current():
                    self.close()
                    return denied, b""
                if self._pending is not pending or not self._media.current_desktop_turn():
                    return denied, b""
                self._transmit({"id": pending.request, "command": command})
                return await pending.future, bytes(pending.data)
        except asyncio.CancelledError:
            self.interrupt()
            raise
        except Exception:
            self.close()
            return {"ok": False, "error": "transport_lost", "action_outcome": "unknown"}, b""
        finally:
            if self._pending is pending:
                self._pending = None

    async def observe(self) -> Observation | None:
        """Obtain only the exact selected window. The helper enforces its own stricter delivery clock."""
        deadline = time.monotonic() + 3
        result, jpeg = await self._request({"action": "observe"})
        state = result.get("state_id")
        if (
            self._current()
            and self._media.current_desktop_turn()
            and result.get("ok") is True
            and isinstance(state, str)
            and jpeg.startswith(b"\xff\xd8\xff")
            and jpeg.endswith(b"\xff\xd9")
        ):
            self._frame = Observation(state, jpeg, deadline)
            return self._frame
        return None

    def matches(self, share: object) -> bool:
        """Do not bind a queued delegation, even if its publisher later shares again."""
        return share is self._share and self._ready and self._current() and self._media.current_desktop_turn()

    def discard(self, image: Observation) -> None:
        """Erase the per-turn image, including from any stale callback closure."""
        if self._frame is image:
            self._frame = None
        image.jpeg = b""

    def fresh(self, image: Observation) -> bool:
        """Recheck on model dispatch and on the matching invocation, never just at turn start."""
        return (
            self._frame is image
            and time.monotonic() < image.deadline
            and self._media.current_desktop_turn()
            and self._current()
        )

    async def act(self, image: Observation, command: dict[str, object]) -> dict[str, object]:
        """At most one invocation per observed window; never retry an uncertain mutation."""
        if not self.fresh(image) or command.get("action") not in ("annotate", "clear_annotations", "click", "drag"):
            return {"ok": False, "error": "stale_frame", "action_outcome": "not_sent"}
        self.discard(image)
        result, _ = await self._request({**command, "state_id": image.state_id})
        return result
