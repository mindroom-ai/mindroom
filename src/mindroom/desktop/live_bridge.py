"""Volatile, single-window dispatch for one authenticated live call on the local helper."""

from __future__ import annotations

import asyncio
import threading
from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast
from uuid import uuid4, uuid5

from mindroom.desktop.accessibility import PRIMARY_SCREEN_APP_ID
from mindroom.desktop.observations import DesktopObservations
from mindroom.desktop.os_safety import DesktopGUIError
from mindroom.desktop.protocol import DesktopCommand, DesktopProtocolError, DesktopResponse
from mindroom.desktop.provider import LocalDesktopProvider

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.desktop.accessibility import AccessibilityState
    from mindroom.desktop.bridge import DesktopBridge
    from mindroom.desktop.displays import DisplayGeometry
    from mindroom.desktop.protocol import DesktopAction

__all__ = ["LiveBridge"]

_MAX_AGE_SECONDS = 3.0
_DENIED = "Live desktop unavailable."


@dataclass(frozen=True, slots=True)
class _Frame:
    started: float
    layout: tuple[DisplayGeometry, ...]
    observations: DesktopObservations


def _source(source: dict[str, object]) -> tuple[str, int, int]:
    app, window, pid = source.get("app_id"), source.get("window_id"), source.get("pid")
    if (
        source.keys() != {"kind", "app_id", "window_id", "pid"}
        or source["kind"] != "window"
        or not isinstance(app, str)
        or not app.strip()
        or app == PRIMARY_SCREEN_APP_ID
        or type(window) is not int
        or not 0 < window < 2**32
        or type(pid) is not int
        or not 0 < pid < 2**31
    ):
        raise ValueError(_DENIED)
    return app, window, pid


def _failure(code: str, outcome: object = "not_sent") -> dict[str, object]:
    return {
        "ok": False,
        "error": code,
        "action_outcome": outcome if outcome in ("not_sent", "partial", "completed") else "unknown",
    }


def _guide_mark(x: int, y: int) -> dict[str, object]:
    radius = 30
    if min(x, y, 1000 - x, 1000 - y) >= radius:
        return {"kind": "circle", "cx": x, "cy": y, "r": radius}

    # Inset only the tail by one diameter, keeping the tip on the requested control.
    inset = 2 * radius
    x1 = max(inset, min(x, 1000 - inset))
    y1 = max(inset, min(y, 1000 - inset))
    return {"kind": "arrow", "x1": x1, "y1": y1, "x2": x, "y2": y}


class LiveBridge:
    """One non-resumable local capability; the authenticated transcript owns call and share membership."""

    def __init__(
        self,
        bridge: DesktopBridge,
        *,
        user_id: str,
        room_id: str,
        agent_user_id: str,
        agent_device_id: str,
        source: dict[str, object],
        connected: Callable[[], bool] = lambda: True,
    ) -> None:
        self.generation = 0
        self._connected = connected
        self._app, self._window, self._pid = _source(source)
        if (
            not isinstance(room_id, str)
            or not room_id.startswith("!")
            or len(room_id) <= 1
            or not isinstance(bridge.provider, LocalDesktopProvider)
            or bridge.live_overlay_cancel is None
            or bridge.client.user_id != user_id
            or user_id == agent_user_id
        ):
            raise ValueError(_DENIED)
        self._bridge = bridge
        self._provider = bridge.provider
        self._dismiss = bridge.live_overlay_cancel
        self._user_id = user_id
        self._session = uuid5(uuid4(), room_id).hex
        self._ended = threading.Event()
        self._frame: _Frame | None = None
        self._busy = self._confirmed = False
        with ExitStack() as lifetime:
            self._entry, self._current = lifetime.enter_context(
                bridge.live_control(user_id, agent_user_id, agent_device_id, self._app),
            )
            self.controller = self._entry.controller
            if not self._authorized():
                raise ValueError(_DENIED)
            self._lifetime = lifetime.pop_all()

    def _authorized(self) -> bool:
        # The bridge freshly queries Matrix before each dispatch. Also reject a pin
        # retired locally while waiting for consent or between individual posts.
        olm = self._bridge.client.olm
        if self._ended.is_set() or not self._connected() or olm is None or not self._current():
            return False
        pin = self.controller
        device = olm.device_store[pin.user_id].get(pin.device_id)
        return (
            device is not None
            and not device.deleted
            and not device.blacklisted
            and device.ed25519 == pin.ed25519
            and self._bridge.provider is self._provider
            and self._bridge.live_overlay_cancel is self._dismiss
        )

    async def confirm(self) -> bool:
        """Require the helper's physical opt-in while the Esc tap and exact grant are active."""
        if self._confirmed or not self.valid():
            return False
        accepted = await self._bridge.confirm_live_control(
            self._entry,
            session_id=self._session,
            authorized=self._authorized,
        )
        self._confirmed = accepted is True and self.valid()
        return self._confirmed

    def valid(self) -> bool:
        """Poll local authority on the helper loop, never refreshing an expired grant."""
        if self._authorized():
            return True
        self.cancel()
        return False

    def interrupt(self) -> None:
        """Revoke this turn's work, including pending consent, without consuming the control lease."""
        self.generation += 1
        self._frame = None
        self._dismiss(self._session)

    def cancel(self) -> None:
        """Fence threads first, then drop the observation and clear only our own UI."""
        if not self._ended.is_set():
            self._ended.set()
            try:
                self.interrupt()
            finally:
                self._lifetime.close()

    def _command(self, request: dict[str, object], frame: _Frame) -> DesktopCommand:  # noqa: C901, PLR0912 - closed per-action wire allowlist
        action = request.get("action")
        params: dict[str, object] = {"app": self._app}
        if action == "observe" and len(request) == 1:
            action = "get_app_state"
            params["window_id"] = self._window
        elif action in ("click", "drag", "annotate", "clear_annotations"):
            coords = {"x", "y"} if action != "clear_annotations" else set()
            if action == "drag":
                coords.update(("end_x", "end_y"))
            label = request.pop("label", None) if action == "annotate" else None
            if label is not None and (not isinstance(label, str) or not 1 <= len(label) <= 80):
                raise DesktopProtocolError(_DENIED)
            if request.keys() != {"action", "state_id", *coords} or any(
                type(n := request[key]) is not int or not 0 <= n <= 1000 for key in coords
            ):
                raise DesktopProtocolError(_DENIED)
            if frame.observations.input_destination(request["state_id"]) is None:
                raise DesktopProtocolError(_DENIED)
            if action == "clear_annotations":
                params = {"annotation_id": self._session}
            else:
                params["state_id"] = request["state_id"]
                x, y = request["x"], request["y"]
                if action == "annotate":
                    primitives = [_guide_mark(cast("int", x), cast("int", y))]
                    if label is not None:
                        primitives.append({"kind": "label", "text": label, "x": x, "y": y})
                    params.update(annotation_id=self._session, primitives=primitives)
                elif action == "drag":
                    params.update(start_x=x, start_y=y, end_x=request["end_x"], end_y=request["end_y"], confirm=True)
                else:
                    params.update(x=x, y=y, confirm=True)
        else:
            raise DesktopProtocolError(_DENIED)
        now = round(self._bridge.clock() * 1000)
        remaining = _MAX_AGE_SECONDS - (self._bridge.monotonic_clock() - frame.started)
        return DesktopCommand(
            request_id=uuid4().hex,
            session_id=self._session,
            sequence=0,
            issued_at_ms=now,
            expires_at_ms=now + int(remaining * 1000),
            action=cast("DesktopAction", action),
            requester_id=self._user_id,
            agent_name=next(iter(self._entry.allowed_agent_names)),
            parameters=params,
        )

    async def _dispatch(self, request: dict[str, object], generation: int) -> dict[str, object]:
        bridge = self._bridge
        frame = self._frame
        if request.get("action") == "observe":
            self._frame = None
            frame = _Frame(
                bridge.monotonic_clock(),
                self._provider.live_layout(),
                DesktopObservations(clock=bridge.monotonic_clock),
            )
        if frame is None:
            return _failure("stale_frame")

        command = self._command(request, frame)
        acknowledged_mark = False

        def allowed() -> bool:
            return (
                self._authorized()
                and generation == self.generation
                and bool(frame.layout)
                and self._provider.live_layout() == frame.layout
                and (
                    acknowledged_mark
                    or (
                        0 <= bridge.monotonic_clock() - frame.started < _MAX_AGE_SECONDS
                        and bridge.clock() * 1000 < command.expires_at_ms
                    )
                )
                and not self._ended.is_set()
            )

        if command.action in {"click", "drag"}:
            self._frame = None  # Never retry a mutation against the same local state, even on uncertain delivery.
        with self._provider.live_window(self._app, self._window, self._pid):
            result = await bridge.execute_live(command, self._entry, frame.observations, allowed)
        if result.result.get("error_code") == "user_takeover":
            self._frame = None
            return _failure("user_takeover", result.result.get("action_outcome", "not_sent"))
        if not allowed():
            self._frame = None
            completed = command.action in {"click", "drag"} and result.result.get("action_completed") is True
            return _failure(
                "stale_frame",
                result.result.get("action_outcome", "completed" if completed else "not_sent"),
            )
        outcome = result.result.get("action_outcome")
        if (isinstance(result, DesktopResponse) and not result.ok) or outcome not in (None, "completed"):
            return _failure("action_denied", outcome or "not_sent")
        if command.action == "get_app_state":
            state = None if isinstance(result, DesktopResponse) else result.observed_state
            return self._remember(frame, state, result.result.get("jpeg"))
        # Only this mark's sweep retains this callback after ACK. The observation admits
        # the drawing, not its duration; a new command always gets its own freshness gate.
        acknowledged_mark = command.action == "annotate"
        return {"ok": True}

    def _remember(self, frame: _Frame, state: AccessibilityState | None, jpeg: object) -> dict[str, object]:
        if state is None or state.app_id != self._app or state.window_id != self._window:
            return _failure("stale_frame")
        if not isinstance(jpeg, bytes) or not 0 < len(jpeg) <= 256 * 1024:
            return _failure("capture_unavailable")
        self._frame = frame
        return {"ok": True, "state_id": state.state_id, "jpeg": jpeg}

    async def execute(self, command: dict[str, object]) -> dict[str, object]:
        """Admit one authenticated operation, returning pixels only to the encrypted in-memory reply."""
        if not self._confirmed or self._busy or not self.valid():
            return _failure("policy_denied")
        self._busy = True
        # Cancellation must not release serialization or the device interlock
        # until an already-running to_thread worker has released held input.
        task = asyncio.create_task(self._dispatch(dict(command), self.generation))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            self.cancel()
            await asyncio.shield(asyncio.gather(task, return_exceptions=True))
            raise
        except (DesktopProtocolError, DesktopGUIError):
            return _failure("action_denied")
        except Exception:
            self.cancel()
            raise ValueError(_DENIED) from None
        finally:
            self._busy = False
