"""Track human input on the existing Escape tap and yield before foreground dispatch."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from mindroom.desktop.macos_event_source import detect_physical_input_conflict
from mindroom.desktop.os_safety import EscapeInterruptMonitor, UserTakeoverError

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["KEYBOARD_ACTIONS", "PhysicalInputMonitor", "QuietPeriodConfig", "foreground_focus", "foreground_recipient"]

# Stable CGEventType values; no framework imports at startup. Include releases and all drag kinds.
_MOVE = 5
_KEYBOARD = (10, 11, 12)
_CLICK = (1, 2, 3, 4, 6, 7, 22, 25, 26, 27)
KEYBOARD_ACTIONS = frozenset({"type_text", "paste", "keypress", "symbolic_hotkey"})


@dataclass(frozen=True, slots=True)
class QuietPeriodConfig:
    """Foreground quiet intervals, using monotonic milliseconds and logical points."""

    pointer_quiet_ms: int = 600
    click_quiet_ms: int = 1200
    keyboard_quiet_ms: int = 1000
    max_yield_ms: int = 2500
    pointer_deadzone_pt: float = 12
    deadzone_window_ms: int = 250


_DEFAULT_QUIET = QuietPeriodConfig()


def foreground_recipient(ax: Any) -> tuple[object, object, object] | None:  # noqa: ANN401
    """Read only AX identities, never field contents, window titles or process IDs."""
    try:
        root = ax.AXUIElementCreateSystemWide()
        status, app = ax.AXUIElementCopyAttributeValue(root, "AXFocusedApplication", None)
        if status or app is None:
            return None
        status, window = ax.AXUIElementCopyAttributeValue(app, "AXFocusedWindow", None)
        if status or window is None:
            return None
        status, element = ax.AXUIElementCopyAttributeValue(app, "AXFocusedUIElement", None)
        if status or element is None:
            return None
    except Exception:
        return None
    return app, window, element


def foreground_focus() -> tuple[object, ...] | None:
    """Pin AX identities, never text. A missing identity cannot authorize delayed global input."""
    try:
        import ApplicationServices  # noqa: PLC0415
        import Quartz  # noqa: PLC0415

        if (recipient := foreground_recipient(ApplicationServices)) is None:
            return None
        # A drag or moving a window can leave AX focus unchanged but move the click target.
        # Keep only IDs and logical bounds of visible normal windows in stacking order.
        cg: Any = Quartz
        options = cg.kCGWindowListOptionOnScreenOnly | cg.kCGWindowListExcludeDesktopElements
        geometry = tuple(
            (info[cg.kCGWindowNumber], info[cg.kCGWindowBounds])
            for info in cg.CGWindowListCopyWindowInfo(options, 0)
            if info[cg.kCGWindowLayer] == 0
        )
    except Exception:
        return None
    return *recipient, geometry


class PhysicalInputMonitor(EscapeInterruptMonitor):
    """One pass-through tap, retaining only activity times and a short-term movement anchor."""

    def __init__(
        self,
        on_escape: Callable[[], None],
        *,
        config: QuietPeriodConfig = _DEFAULT_QUIET,
        monotonic_clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        quartz_loader: Callable[[], Any] | None = None,
    ) -> None:
        super().__init__(on_escape, monotonic_clock=monotonic_clock, quartz_loader=quartz_loader)
        self._config, self._sleep = config, sleep
        self._moved = self._clicked = self._typed = self._sampled = -math.inf
        self._anchor = (0.0, 0.0)

    def _event_mask(self, quartz: Any) -> int:  # noqa: ANN401
        return sum(int(quartz.CGEventMaskBit(kind)) for kind in (_MOVE, *_KEYBOARD, *_CLICK))

    def _tap_enabled(self, quartz: Any) -> None:  # noqa: ANN401
        # The tap is deliberately disarmed between actions. Query hardware idle ages *after*
        # enabling it so the first action and re-enables have no blind interval.
        now = self._monotonic_clock()

        def last(kinds: tuple[int, ...]) -> float:
            try:
                idle = min(float(quartz.CGEventSourceSecondsSinceLastEventType(1, kind)) for kind in kinds)
                return now - max(0.0, idle)
            except Exception:
                return now  # Observe one full quiet window if the idle probe is unavailable.

        self._moved = max(self._moved, last((_MOVE,)))
        self._clicked = max(self._clicked, last(_CLICK))
        self._typed = max(self._typed, last(_KEYBOARD))
        self._sampled = -math.inf

    def _physical_activity(self, quartz: Any, event_type: int, event: object) -> None:  # noqa: ANN401
        now = self._monotonic_clock()
        if event_type in _KEYBOARD:
            self._typed = now
        elif event_type in _CLICK:
            self._clicked = now
        elif event_type == _MOVE:
            point = quartz.CGEventGetLocation(event)
            if now - self._sampled > self._config.deadzone_window_ms / 1000:
                # Include the first event's delta, even for one fast motion followed by silence.
                dx, dy = (quartz.CGEventGetIntegerValueField(event, field) for field in (4, 5))
                self._anchor = point.x - dx, point.y - dy
            self._sampled = now
            if math.dist(self._anchor, (point.x, point.y)) >= self._config.pointer_deadzone_pt:
                self._moved, self._anchor = now, (point.x, point.y)

    def _quiet_until(self, action: str) -> float:
        with self._lock:
            until = self._clicked + self._config.click_quiet_ms / 1000
            if action not in KEYBOARD_ACTIONS:
                until = max(until, self._moved + self._config.pointer_quiet_ms / 1000)
            if action not in {"hover", "scroll"}:
                until = max(until, self._typed + self._config.keyboard_quiet_ms / 1000)
            return until

    def quiet_remaining_seconds(self, action: str) -> float:
        """Time until all relevant modalities are quiet."""
        return max(0.0, self._quiet_until(action) - self._monotonic_clock())

    def wait_for_foreground_quiet(
        self,
        action: str,
        *,
        check: Callable[[], None],
        deadline: float,
        on_yield: Callable[[bool], None],
    ) -> Callable[[bool], None]:
        """Wait only before preparation; return a non-waiting physical guard for subsequent posts."""
        stop = min(deadline, self._monotonic_clock() + self._config.max_yield_ms / 1000)
        yielding = False
        release_quiet_ms = 0
        released_until = -math.inf
        try:
            while True:
                check()
                held = detect_physical_input_conflict(check_mouse_buttons=True)
                now = self._monotonic_clock()
                if now >= stop:
                    raise UserTakeoverError
                # A hold can predate the tap and polling can see the release before its callback.
                if held:
                    release_quiet_ms = max(
                        release_quiet_ms,
                        self._config.click_quiet_ms if held.mouse_buttons else 0,
                        self._config.keyboard_quiet_ms if held.modifiers else 0,
                    )
                else:
                    released_until = max(released_until, now + release_quiet_ms / 1000)
                    release_quiet_ms = 0
                remaining = max(self.quiet_remaining_seconds(action), released_until - now)
                if not held and remaining <= 0:
                    break
                if not yielding:
                    yielding = True
                    on_yield(True)
                    continue
                self._sleep(min(0.05, remaining or 0.05, stop - now))
        finally:
            if yielding:
                on_yield(False)

        return self._delivery_guard(action, now)

    def _delivery_guard(self, action: str, quiet_at: float) -> Callable[[bool], None]:
        def validate(posted: bool) -> None:
            # During a chord or drag the aggregate state can reflect our own down event.
            # A scroll never holds anything, even after moving or posting a wheel chunk.
            synthetic_hold = posted and action in {"drag", "keypress", "paste", "symbolic_hotkey"}
            if (
                not self.armed
                or (not synthetic_hold and detect_physical_input_conflict(check_mouse_buttons=True))
                or self._quiet_until(action) > quiet_at
            ):
                raise UserTakeoverError(input_sent=posted)

        return validate
