"""Account-scoped, acknowledged presentation through the local macOS Chat supervisor."""

from __future__ import annotations

import asyncio
import math
import re
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, cast
from uuid import uuid4

from mindroom.desktop import os_safety
from mindroom.desktop.native_protocol import NATIVE_PROTOCOL_VERSION
from mindroom.desktop.protocol import DesktopProtocolError

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.desktop.accessibility import AccessibilityState, InputDestination
    from mindroom.desktop.bridge import DesktopControllerPolicy
    from mindroom.desktop.protocol import DesktopCommand
    from mindroom.desktop.shell import DesktopApprovalInterlock

__all__ = ["DesktopOverlay", "OverlayHost"]

_UNAVAILABLE = "On-screen annotations and confirmation require the MindRoom Chat macOS app HUD."
_CANCELLED = "Local confirmation or annotation cancelled. Nothing was sent; request fresh app state."
_MAX_GROUPS = 20
_DRAW_ACK_SECONDS = 3.0
_CONFIRM_SECONDS = 15.0
_WATCH_SECONDS = 0.2


class _TargetProvider(Protocol):
    def set_excluded_window_ids(self, window_ids: frozenset[int], interactive_window_ids: frozenset[int]) -> None: ...
    def annotation_target(self, destination: InputDestination) -> AccessibilityState: ...


def _point(state: AccessibilityState, x: object, y: object) -> tuple[int, int]:
    # Native hello/status must not load the optional desktop provider stack.
    from mindroom.desktop.provider import normalized_point  # noqa: PLC0415

    return normalized_point(state.window, x=cast("int", x), y=cast("int", y), active_image_rect=state.active_image_rect)


def _primitive(state: AccessibilityState, shape: dict[str, object]) -> dict[str, object]:
    result = shape.copy()
    kind = shape["kind"]
    window = state.window
    if kind == "arrow":
        for suffix in ("1", "2"):
            x, y = f"x{suffix}", f"y{suffix}"
            result[x], result[y] = _point(state, shape[x], shape[y])
        if (result["x1"], result["y1"]) == (result["x2"], result["y2"]):
            msg = "Annotation arrow endpoints map to the same point."
            raise DesktopProtocolError(msg)
    elif kind == "circle":
        cx, cy, radius = (cast("int", shape[key]) for key in ("cx", "cy", "r"))
        _point(state, cx - radius, cy - radius)
        _point(state, cx + radius, cy + radius)
        result["cx"], result["cy"] = _point(state, cx, cy)
        result["r"] = round(radius * min(window.width, window.height) / 1000)
        if not 4 <= result["r"] <= 600:
            msg = "Circle radius must map to 4-600 screen points."
            raise DesktopProtocolError(msg)
    else:
        x, y = cast("int", shape["x"]), cast("int", shape["y"])
        result["x"], result["y"] = _point(state, x, y)
        if kind == "rect":
            width, height = cast("int", shape["width"]), cast("int", shape["height"])
            _point(state, x + width, y + height)
            x0, y0, x1, y1 = state.active_image_rect or (0, 0, 1000, 1000)
            result["width"] = max(1, round(width * window.width / (x1 - x0)))
            result["height"] = max(1, round(height * window.height / (y1 - y0)))
    return result


def _pill(command: DesktopCommand, state: AccessibilityState) -> dict[str, object]:
    params = command.parameters
    if command.action == "drag":
        x, y = _point(state, params["start_x"], params["start_y"])
        end = _point(state, params["end_x"], params["end_y"])
        action = f"Drag from {(x, y)} to {end}"
    else:
        x, y = _point(state, params["x"], params["y"])
        count = 2 if command.action == "double_click" else params.get("click_count", 1)
        modifiers = "+".join(cast("list[str]", params.get("modifiers", [])))
        action = f"{modifiers} {params['button']}-click x{count} at {(x, y)}".strip()
    # Never show the remote app argument, window title, AX text, or arbitrary consent copy.
    target = state.app_id
    if not target.isascii() or not target.isprintable() or target != os_safety.redact_sensitive_text(target):
        raise DesktopProtocolError(_CANCELLED)
    summary = f"{action} · {target}"
    if len(summary) > 120:
        raise DesktopProtocolError(_CANCELLED)
    return {"type": "confirm_show", "x": x, "y": y, "summary": summary}


def _safe_screen() -> bool:
    return (
        not os_safety.is_macos_screen_locked()
        and os_safety.find_visible_protected_security_app(
            include_password_managers=True,
        )
        is None
    )


@dataclass(frozen=True, slots=True)
class _Owner:
    controller: str
    session: str
    requester: str
    agent: str


@dataclass(slots=True)
class _Presentation:
    owner: _Owner
    name: str | None
    authorized: Callable[[], bool]
    signal: asyncio.Event = field(default_factory=asyncio.Event)
    accepted: bool = False
    sent: bool = False
    expires: float = math.inf
    live_identity: str | None = None


class OverlayHost:
    """One trusted Electron pipe, exclusion set, and physical confirmation surface per device."""

    def __init__(self) -> None:
        self.emit: Callable[[dict[str, object]], bool] | None = None
        self._slots: dict[str, DesktopOverlay] = {}
        self._windows: frozenset[int] = frozenset()
        self._interactive: frozenset[int] = frozenset()
        self._prompt: tuple[str, str] | None = None
        self.available = False
        self.generation = object()

    def attach(self, account: str, provider: _TargetProvider) -> DesktopOverlay:
        """Bind a provider before starting any Matrix command workers."""
        if account in self._slots:
            msg = "A desktop HUD is already attached for this account."
            raise RuntimeError(msg)
        provider.set_excluded_window_ids(self._windows, self._interactive)
        slot = DesktopOverlay(self, account, provider)
        self._slots[account] = slot
        return slot

    def windows(self, ids: frozenset[int], *, available: bool, interactive: frozenset[int] | None = None) -> None:
        """Replace the union atomically on the native loop, including during slot startup."""
        self._windows = ids
        self._interactive = ids if interactive is None else interactive
        self.available = available and self.emit is not None
        if not self.available:
            self.generation = object()
        for slot in self._slots.values():
            slot.provider.set_excluded_window_ids(ids, self._interactive)
            if not self.available:
                slot.cancel()
        if not available:
            # The supervisor publishes false only *after* the retiring child has exited.
            self._prompt = None

    def disconnect(self) -> None:
        """Deny pending work on a broken output pipe, even if stdin is still open."""
        self.available = False
        self.generation = object()
        for slot in self._slots.values():
            slot.cancel()
        self.emit = None

    def before_approval(self) -> None:
        """Never leave agent-supplied marks next to a device approval surface."""
        for slot in self._slots.values():
            slot._clear_drawings()

    def confirming(self) -> bool:
        """Keep synthetic input blocked through orderOut, even after a local revoke."""
        return self._prompt is not None

    def event(self, account: str, event: dict[str, object]) -> None:
        """Route only a validated local event; old or duplicate generations have no authority."""
        if event["type"] == "confirm_result":
            if self._prompt != (account, event["requestId"]):
                return
            self._prompt = None
        if (slot := self._slots.get(account)) is not None:
            slot.receive(event)

    def send(self, account: str, command: dict[str, object]) -> bool:
        """Submit without waiting for space on the shared output descriptor."""
        frame = {"v": NATIVE_PROTOCOL_VERSION, "type": "overlay", "account_key": account, "command": command}
        return self.emit is not None and self.emit(frame)

    def show(self, account: str, token: str, command: dict[str, object]) -> bool:
        """Allow one pill until orderOut or supervisor loss, never guessing pipe latency."""
        if self.confirming() or not self.send(account, command):
            return False
        self._prompt = (account, token)
        return True

    def detach(self, account: str) -> None:
        """Forget a retiring provider without disturbing the other slots."""
        self._slots.pop(account, None)


class DesktopOverlay:
    """Loop-owned pending decisions and short-lived drawings for exactly one bridge run."""

    def __init__(self, host: OverlayHost, account: str, provider: _TargetProvider) -> None:
        self.host = host
        self.account = account
        self.provider = provider
        self._active: dict[str, _Presentation] = {}
        self._closed = False
        self._watch: asyncio.TimerHandle | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self.on_change: Callable[[frozenset[str]], None] | None = None

    def _changed(self) -> None:
        if self.on_change is not None:
            self.on_change(frozenset(p.owner.controller for p in self._active.values()))
        if self._active and self._watch is None:
            self._loop = asyncio.get_running_loop()
            self._watch = self._loop.call_later(_WATCH_SECONDS, self._sweep)
        elif not self._active and self._watch is not None:
            self._watch.cancel()
            self._watch = None

    def _sweep(self) -> None:
        self._watch = None
        now = asyncio.get_running_loop().time()
        safe = _safe_screen()
        for token, item in list(self._active.items()):
            if not safe or now >= item.expires or not item.authorized():
                self._remove(token)
        self._changed()

    def interrupt(self) -> None:
        """Schedule UI teardown from the physical Escape tap, never writing from that thread."""
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self.cancel)

    def cancel(self, controller_key: str | None = None, *, session_id: str | None = None) -> None:
        """Withdraw local or live-session authority, including requests still waiting to present."""
        for token, item in list(self._active.items()):
            if (controller_key is None or controller_key == item.owner.controller) and (
                session_id is None or session_id == item.owner.session
            ):
                self._remove(token)

    def _clear_drawings(self, owner: _Owner | None = None, name: str | None = None) -> None:
        """Withdraw explicit IDs only. A remote clear is always scoped to its exact owner."""
        for token, item in list(self._active.items()):
            if item.name is None or (owner is not None and owner != item.owner):
                continue
            if (name is None or name == item.name) and not self._remove(token):
                raise DesktopProtocolError(_UNAVAILABLE)

    def close(self) -> None:
        """Unbind the slot and release its last timer before provider teardown."""
        if not self._closed:
            self._closed = True
            self.cancel()
            self.host.detach(self.account)
            self.on_change = None
            self._loop = None

    def _remove(self, token: str, *, notify: bool = True) -> bool:
        item = self._active.pop(token, None)
        if item is None:
            return True
        item.signal.set()
        self._changed()
        if not notify or not item.sent:
            return True
        if item.name is None:
            return self.host.send(self.account, {"type": "confirm_cancel", "requestId": token})
        return self.host.send(self.account, {"type": "clear", "id": token})

    def receive(self, event: dict[str, object]) -> None:
        """Only the first matching acknowledgement can settle the pending command."""
        token = str(event.get("requestId", event.get("id")))
        item = self._active.get(token)
        if item is None or not item.sent or (item.name is None) != (event["type"] == "confirm_result"):
            return
        if event["type"] == "annotation_dismissed":
            self._remove(token, notify=False)
        elif not item.signal.is_set():
            if item.name is None:
                item.sent = False  # orderOut acknowledged
                item.accepted = event["decision"] == "approve"
            else:
                item.accepted = True
            item.signal.set()

    async def present(
        self,
        command: DesktopCommand,
        controller_key: str,
        destination: InputDestination | None,
        *,
        authorized: Callable[[], bool],
        remaining: Callable[[], float],
        interlock: DesktopApprovalInterlock,
    ) -> dict[str, object]:
        """Revalidate a target before presentation and again before accepting the decision."""
        if self._closed or not self.host.available:
            raise DesktopProtocolError(_UNAVAILABLE)
        owner = _Owner(controller_key, command.session_id, command.requester_id, command.agent_name)
        name = cast("str | None", command.parameters.get("annotation_id"))
        if command.action == "clear_annotations":
            self._clear_drawings(owner, name)
            return {"action_outcome": "completed"}
        if command.action == "annotate":
            name = name or uuid4().hex
            self._clear_drawings(owner, name)
        if destination is None:
            raise DesktopProtocolError(_CANCELLED)
        await self._request(_Presentation(owner, name, authorized), remaining, interlock, command, destination)
        return {"action_outcome": "completed", "annotation_id": name}

    async def confirm_live(
        self,
        controller_key: str,
        controller: DesktopControllerPolicy,
        session_id: str,
        *,
        authorized: Callable[[], bool],
        remaining: Callable[[], float],
        interlock: DesktopApprovalInterlock,
    ) -> None:
        """Authorize live mode, never the actions themselves, without accepting any consent copy."""
        if len(controller.allowed_agent_names) != 1:
            raise DesktopProtocolError(_CANCELLED)
        (agent,) = controller.allowed_agent_names
        pin = controller.controller
        identity = f"Agent {agent} | {pin.user_id} | Device {pin.device_id}"
        if (
            len(identity) > 160
            or any(not re.fullmatch(r"[A-Za-z0-9@._:/=+~-]+", field) for field in (agent, pin.user_id, pin.device_id))
            or os_safety.redact_sensitive_text(identity) != identity
        ):
            raise DesktopProtocolError(_CANCELLED)
        owner = _Owner(controller_key, session_id, pin.user_id, agent)
        await self._request(_Presentation(owner, None, authorized, live_identity=identity), remaining, interlock)

    async def _request(
        self,
        item: _Presentation,
        remaining: Callable[[], float],
        interlock: DesktopApprovalInterlock,
        command: DesktopCommand | None = None,
        destination: InputDestination | None = None,
    ) -> None:
        if self._closed or not self.host.available or len(self._active) >= _MAX_GROUPS:
            raise DesktopProtocolError(_UNAVAILABLE)
        confirming = item.name is None
        token = str(uuid4()) if confirming else uuid4().hex
        self._active[token] = item
        self._changed()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + min(remaining(), _CONFIRM_SECONDS if confirming else _DRAW_ACK_SECONDS)
        # Wake the interlock or signal wait without abandoning a provider worker during shutdown.
        timer = loop.call_at(deadline, self._remove, token)

        def check() -> float:
            seconds = min(remaining(), deadline - loop.time())
            if seconds <= 0 or token not in self._active or not item.authorized() or not _safe_screen():
                raise DesktopProtocolError(_CANCELLED)
            return seconds

        keep = False
        try:
            async with interlock.approval(item.signal) if confirming else nullcontext():
                if item.signal.is_set():
                    raise DesktopProtocolError(_CANCELLED)
                state = (
                    None
                    if destination is None
                    else await asyncio.to_thread(self.provider.annotation_target, destination)
                )
                self._send(command, state, token, item, check())
                await item.signal.wait()
                if not item.accepted or token not in self._active:
                    raise DesktopProtocolError(_CANCELLED)
                if (
                    confirming
                    and destination is not None
                    and state != await asyncio.to_thread(self.provider.annotation_target, destination)
                ):
                    raise DesktopProtocolError(_CANCELLED)
                check()
                keep = not confirming
        finally:
            timer.cancel()
            if not keep:
                self._remove(token)

    def _send(
        self,
        command: DesktopCommand | None,
        state: AccessibilityState | None,
        token: str,
        item: _Presentation,
        seconds: float,
    ) -> None:
        if item.name is None:
            if command is None:
                pill: dict[str, object] = {
                    "type": "confirm_show",
                    "x": 0,
                    "y": 0,
                    "summary": "Enable live control of your shared window for this call?",
                    "detail": item.live_identity,
                }
            else:
                assert state is not None
                pill = _pill(command, state)
            pill.update(requestId=token, timeoutMs=max(1, int(seconds * 1000)))
            item.sent = self.host.show(self.account, token, pill)
        else:
            assert command is not None
            assert state is not None
            ttl = cast("int", command.parameters["ttl_ms"])
            shapes = cast("list[dict[str, object]]", command.parameters["primitives"])
            draw: dict[str, object] = {
                "type": "draw",
                "id": token,
                "ttlMs": ttl,
                "primitives": [_primitive(state, p) for p in shapes],
            }
            item.expires = asyncio.get_running_loop().time() + ttl / 1000
            item.sent = self.host.send(self.account, draw)
        if not item.sent:
            raise DesktopProtocolError(_UNAVAILABLE)
