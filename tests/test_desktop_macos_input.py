"""Quartz global HID and SkyLight background PID-routed input invariants."""

from __future__ import annotations

import ctypes
import re
import sys
from importlib import import_module
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from mindroom.desktop import macos_input, macos_keycodes, macos_skylight
from mindroom.desktop.accessibility import AccessibilityError, DesktopRect
from mindroom.desktop.displays import DisplayMappingError, macos_displays
from mindroom.desktop.macos_input import (
    click,
    click_background,
    cursor_position,
    drag,
    drag_background,
    keypress,
    keypress_background,
    move_background,
    screen_size,
    scroll,
    scroll_background,
    type_text_background,
)
from mindroom.desktop.os_safety import MINDROOM_SYNTHETIC_EVENT_USER_DATA, UserInterruptedError
from mindroom.desktop.provider import LocalDesktopProvider, _scroll_clicks

if TYPE_CHECKING:
    from collections.abc import Callable

WINDOW_RECT = DesktopRect(100, 200, 800, 600)
_SCROLL_PID = 42
_SCROLL_WINDOW_ID = 99

type _SendScroll = Callable[[str, tuple[int, int], int | None], object]


@pytest.fixture
def quartz(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Replace only the external Quartz event emitter."""
    posted: list[dict[str, object]] = []
    pid_posted: list[tuple[int, dict[str, object]]] = []

    def set_field(event: dict[str, object], field: int, value: int) -> None:
        event.setdefault("fields", {})[field] = value  # type: ignore[union-attr]
        event[field] = value

    def set_flags(event: dict[str, object], flags: int) -> None:
        event["flags"] = flags

    def set_location(event: dict[str, object], point: tuple[int, int]) -> None:
        event["point"] = point

    def set_unicode(event: dict[str, object], length: int, text: str) -> None:
        event["unicode"] = (length, text)

    api = SimpleNamespace(
        kCGEventLeftMouseDown=1,
        kCGEventLeftMouseUp=2,
        kCGEventLeftMouseDragged=3,
        kCGEventRightMouseDown=4,
        kCGEventRightMouseUp=5,
        kCGEventOtherMouseDown=6,
        kCGEventOtherMouseUp=7,
        kCGEventMouseMoved=8,
        kCGMouseButtonLeft=0,
        kCGMouseButtonRight=1,
        kCGMouseButtonCenter=2,
        kCGMouseEventClickState=10,
        kCGHIDEventTap=0,
        kCGScrollEventUnitLine=1,
        kCGEventFlagsChanged=12,
        kCGEventFlagMaskCommand=0x00100000,
        kCGEventFlagMaskControl=0x00040000,
        kCGEventFlagMaskShift=0x00020000,
        CGEventCreateMouseEvent=lambda _source, kind, point, button: {"kind": kind, "point": point, "button": button},
        CGEventCreateKeyboardEvent=lambda _source, keycode, down: {"keycode": keycode, "down": down},
        CGEventSetIntegerValueField=set_field,
        CGEventSetFlags=set_flags,
        CGEventSetType=lambda event, kind: event.update(kind=kind),
        CGEventSetLocation=set_location,
        CGEventKeyboardSetUnicodeString=set_unicode,
        CGEventCreateScrollWheelEvent=lambda _source, _unit, _axes, vertical, horizontal: {
            "wheel": (vertical, horizontal),
        },
        CGEventPost=lambda _tap, event: posted.append(dict(event)),
        CGEventPostToPid=lambda pid, event: pid_posted.append((pid, dict(event))),
        posted=posted,
        pid_posted=pid_posted,
    )
    monkeypatch.setitem(sys.modules, "Quartz", api)
    monkeypatch.setattr("mindroom.desktop.macos_input.time.sleep", lambda _delay: None)
    monkeypatch.setattr(macos_keycodes, "_current_layout_letters", lambda **_kwargs: None)
    return api


@pytest.fixture
def skylight(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Capture SkyLight background routing calls cleanly without private frameworks."""
    state = SimpleNamespace(
        window_local=False,
        post_returns=True,
        activations=[],
        posts=[],
    )

    def set_int(event: dict[str, object], field: int, value: int) -> bool:
        event.setdefault("sl_fields", {})[field] = value  # type: ignore[union-attr]
        return True

    def set_loc(event: dict[str, object], x: float, y: float) -> bool:
        event["win_loc"] = (x, y)
        return True

    def post(pid: int, event: dict[str, object], *, attach_auth_message: bool = False) -> bool:
        if not state.post_returns:
            return False
        state.posts.append((pid, dict(event), attach_auth_message))
        return True

    monkeypatch.setattr(
        "mindroom.desktop.macos_input.macos_skylight.window_location_is_window_local",
        lambda: state.window_local,
    )
    monkeypatch.setattr("mindroom.desktop.macos_input.macos_skylight.set_integer_field", set_int)
    monkeypatch.setattr("mindroom.desktop.macos_input.macos_skylight.set_window_location", set_loc)
    monkeypatch.setattr("mindroom.desktop.macos_input.macos_skylight.post_to_pid", post)
    monkeypatch.setattr(
        "mindroom.desktop.macos_input.macos_skylight.activate_without_raise",
        lambda pid, wid: state.activations.append((pid, wid)) or True,
    )
    return state


def test_double_click_preserves_negative_points_and_click_count(quartz: SimpleNamespace) -> None:
    """A secondary-display click must not be clamped onto the primary display."""
    click(-1200, 300, button="left", count=2, check=lambda _point: None)
    assert [event["point"] for event in quartz.posted] == [(-1200, 300)] * 4
    assert [event[10] for event in quartz.posted] == [1, 1, 2, 2]


def test_drag_releases_button_after_failed_pointer_check(quartz: SimpleNamespace) -> None:
    """A pointer check failing during motion must still post the matching mouse-up event."""
    checks = 0

    def check(_point: tuple[int, int]) -> None:
        nonlocal checks
        checks += 1
        if checks == 3:
            msg = "stop"
            raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match="stop"):
        drag((-1800, 100), (-1200, 400), duration=0.1, check=check)
    assert quartz.posted[0]["kind"] == quartz.kCGEventMouseMoved
    assert quartz.posted[1]["kind"] == quartz.kCGEventLeftMouseDown
    assert quartz.posted[-1]["kind"] == quartz.kCGEventLeftMouseUp
    assert all(event["point"][0] < 0 for event in quartz.posted)


def test_adaptive_drag_timing_and_easing() -> None:
    """Straight drags ease in and out; rounding and stationary samples don't lose time."""
    for duration, steps in ((0.1, 10), (0.5, 30), (2, 120)):
        path = macos_input._interpolate_drag_path([(0, 0), (10000, 0)], duration=duration)
        assert len(path) == steps
        assert path[-1][0] == (10000, 0)
        assert 0 < path[0][0][0] == 10000 - path[-2][0][0] < 10000 / steps
        assert sum(delay for _, delay in path) == pytest.approx(duration)
    short = macos_input._interpolate_drag_path([(0, 0), (2, 0)], duration=2)
    assert [point for point, _ in short] == [(1, 0), (2, 0)]
    assert sum(delay for _, delay in short) == pytest.approx(2)
    assert macos_input._interpolate_drag_path([(1, 2)] * 3, duration=1) == [((1, 2), 1)]


def test_polyline_preserves_every_corner_and_arc_length_timing() -> None:
    """Even a segment shorter than one sample cannot be short-circuited on a fast path."""
    corners = [(x, x % 2) for x in range(17)]
    end = (16, 1000)
    path = macos_input._interpolate_drag_path([*corners, end], duration=0.1)
    assert [point for point, _ in path] == [*corners[1:], end]
    assert sum(delay for _, delay in path) == pytest.approx(0.1)
    assert path[-1][1] == pytest.approx(0.1 * 1000 / (1000 + 16 * 2**0.5))
    path = macos_input._interpolate_drag_path([(0, 0), (3, 0), (3, 0), (3, 1)], duration=1)
    assert [point for point, _ in path] == [(1, 0), (2, 0), (3, 0), (3, 1)]
    assert sum(delay for _, delay in path[:3]) == pytest.approx(0.75)
    assert sum(delay for _, delay in path) == pytest.approx(1)


def test_rejected_drag_down_does_not_post_an_orphan_release(quartz: SimpleNamespace) -> None:
    """A refusal inside the down post leaves only the already-delivered hover."""
    post = quartz.CGEventPost

    def reject(tap: int, event: dict[str, object]) -> None:
        if event["kind"] == quartz.kCGEventLeftMouseDown:
            raise UserInterruptedError(input_sent=True)
        post(tap, event)

    quartz.CGEventPost = reject
    with pytest.raises(UserInterruptedError):
        drag((0, 0), (50, 50), duration=0.1)
    assert [e["kind"] for e in quartz.posted] == [quartz.kCGEventMouseMoved]


@pytest.mark.parametrize("background", [False, True])
def test_failed_drag_post_releases_at_last_delivered_corner(
    quartz: SimpleNamespace,
    skylight: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    *,
    background: bool,
) -> None:
    """A successful check is not a successful post; never release on the failed target."""
    start, corner, end = (150, 250), (550, 250), (550, 450)
    post = macos_skylight.post_to_pid if background else quartz.CGEventPost

    def fail_after_corner(target: int, event: dict[str, object], **kwargs: object) -> object:
        if event["kind"] == quartz.kCGEventLeftMouseDragged and event["point"][1] > corner[1]:
            msg = "post failed"
            raise RuntimeError(msg)
        return post(target, event, **kwargs)

    def send() -> None:
        if background:
            monkeypatch.setattr(macos_skylight, "post_to_pid", fail_after_corner)
            drag_background(
                42,
                start,
                end,
                duration=0.1,
                waypoints=[corner],
                window_id=99,
                window_rect=WINDOW_RECT,
                check=lambda _: None,
            )
        else:
            monkeypatch.setattr(quartz, "CGEventPost", fail_after_corner)
            drag(start, end, duration=0.1, waypoints=[corner])

    with pytest.raises(RuntimeError, match="post failed"):
        send()
    events = [event for _, event, _ in skylight.posts] if background else quartz.posted
    assert [(event["kind"], event["point"]) for event in events[-2:]] == [(3, corner), (2, corner)]


@pytest.mark.parametrize("total", [-2000, -43, -40, -39, 1, 39, 40, 41, 1999])
def test_pixel_scroll_deltas_are_exact(total: int) -> None:
    """Preserve sign, remainder and small one-shot adjustments."""
    chunks = macos_input._split_scroll_delta(total)
    assert sum(chunks) == total
    assert len(chunks) == (1 if abs(total) < 40 else 4)
    assert all(delta * total > 0 for delta in chunks)
    assert max(chunks) - min(chunks) <= 1


def test_pixel_scroll_fallback_revalidates_each_pid_chunk(quartz: SimpleNamespace, skylight: SimpleNamespace) -> None:
    """The older wheel constructor still uses pixel units, the same window, and no HID."""
    quartz.kCGScrollEventUnitPixel = 0
    quartz.CGEventCreateScrollWheelEvent = lambda _source, unit, _axes, dy, dx: {"wheel": (unit, dy, dx)}

    def check(point: tuple[int, int]) -> None:
        assert point == (250, 300)
        if len(skylight.posts) == 3:  # settle move + 2 chunks
            raise UserInterruptedError(input_sent=True)

    with pytest.raises(UserInterruptedError):
        scroll_background(
            42,
            250,
            300,
            clicks=41,
            horizontal=True,
            unit="pixel",
            window_id=99,
            window_rect=WINDOW_RECT,
            check=check,
        )
    wheels = [event for _, event, _ in skylight.posts[1:]]
    assert [event["wheel"] for event in wheels] == [(0, 0, -11), (0, 0, -10)]
    assert all(event["win_loc"] == (150, 100) and event["sl_fields"][91] == 99 for event in wheels)
    assert not quartz.posted


@pytest.mark.parametrize(
    ("clicks", "horizontal", "expected_wheel"),
    [(6, True, (0, -6)), (-6, True, (0, 6)), (6, False, (6, 0)), (-6, False, (-6, 0))],
)
def test_scroll_wheel_uses_expected_axis_and_sign(
    quartz: SimpleNamespace,
    clicks: int,
    expected_wheel: tuple[int, int],
    *,
    horizontal: bool,
) -> None:
    """Global scroll moves to the target and posts the requested direction in Quartz's convention."""
    scroll(-500, 100, clicks=clicks, horizontal=horizontal, check=lambda _point: None)
    assert quartz.posted[0]["point"] == (-500, 100)
    assert quartz.posted[1] == {"wheel": expected_wheel, "point": (-500, 100)}


def test_drag_revalidates_after_hover_before_press(quartz: SimpleNamespace) -> None:
    """Moving to the start can reveal a menu; reject changed state before pressing."""

    def reject() -> None:
        assert [event["kind"] for event in quartz.posted] == [quartz.kCGEventMouseMoved]
        msg = "target changed after hover"
        raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match="target changed"):
        drag((-1800, 100), (-1200, 400), duration=0.1, check=lambda _point: None, before_press=reject)
    assert len(quartz.posted) == 1


def test_drag_start_covered_before_press_posts_no_unpaired_release(quartz: SimpleNamespace) -> None:
    """A start point that becomes covered after the hover gets neither a press nor a release."""
    checked: list[tuple[int, int]] = []

    def check(point: tuple[int, int]) -> None:
        checked.append(point)
        if len(checked) == 2:
            msg = "covered"
            raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match="covered"):
        drag((-1800, 100), (-1200, 400), duration=0.1, check=check)
    assert checked == [(-1800, 100), (-1800, 100)]
    assert [event["kind"] for event in quartz.posted] == [quartz.kCGEventMouseMoved]


@pytest.mark.parametrize("window_local", [False, True])
def test_click_background_stamps_fields_primes_left_and_handles_macos27_coords(
    quartz: SimpleNamespace,
    skylight: SimpleNamespace,
    window_local: bool,
) -> None:
    """Background left double-click activates without raise, primes at (-1, -1), zeroes flags, and skips auth."""
    skylight.window_local = window_local
    click_background(42, 250, 350, button="left", count=2, window_id=99, window_rect=WINDOW_RECT, check=lambda _p: None)

    assert quartz.posted == []  # Never touches global HID tap.
    assert skylight.activations == [(42, 99)]
    assert [auth for _, _, auth in skylight.posts] == [False] * 7
    events = [ev for _, ev, _ in skylight.posts]
    assert [ev["kind"] for ev in events] == [
        quartz.kCGEventMouseMoved,
        quartz.kCGEventLeftMouseDown,
        quartz.kCGEventLeftMouseUp,
        quartz.kCGEventLeftMouseDown,
        quartz.kCGEventLeftMouseUp,
        quartz.kCGEventLeftMouseDown,
        quartz.kCGEventLeftMouseUp,
    ]
    # Off-screen primer stays (-1.0, -1.0) on BOTH macOS < 27 and macOS >= 27.
    assert events[1]["win_loc"] == (-1.0, -1.0)
    assert events[2]["win_loc"] == (-1.0, -1.0)
    expected_loc = (150.0, 150.0) if window_local else (250.0, 350.0)
    assert events[0]["win_loc"] == expected_loc
    assert events[3]["win_loc"] == expected_loc
    # Every event zeroes modifier flags and stamps PID + window IDs + phase/click_state/subtype.
    assert all(ev["flags"] == 0 for ev in events)
    assert all(
        ev["sl_fields"][40] == 42
        and ev["sl_fields"][51] == 99
        and ev["sl_fields"][91] == 99
        and ev["sl_fields"][92] == 99
        for ev in events
    )
    assert [ev["sl_fields"][0] for ev in events] == [2, 1, 2, 3, 3, 3, 3]
    assert [ev["sl_fields"][1] for ev in events] == [0, 1, 1, 1, 1, 2, 2]
    assert all(ev["sl_fields"][7] == 3 for ev in events)
    assert len({ev["sl_fields"][58] for ev in events}) == 1


def test_right_click_hover_scroll_and_cg_post_to_pid_fallback(
    quartz: SimpleNamespace,
    skylight: SimpleNamespace,
) -> None:
    """Right-click omits left primer; hover/scroll never touch HID; unavailable SkyLight falls back to CGEventPostToPid."""
    click_background(
        42,
        250,
        350,
        button="right",
        count=1,
        window_id=99,
        window_rect=WINDOW_RECT,
        check=lambda _p: None,
    )
    assert [ev["kind"] for _, ev, _ in skylight.posts] == [
        quartz.kCGEventMouseMoved,
        quartz.kCGEventRightMouseDown,
        quartz.kCGEventRightMouseUp,
    ]
    assert skylight.posts[1][1]["sl_fields"][3] == 1

    skylight.posts.clear()
    skylight.activations.clear()
    move_background(42, 300, 400, window_id=99, window_rect=WINDOW_RECT, check=lambda _p: None)
    assert skylight.activations == []
    assert len(skylight.posts) == 1
    assert skylight.posts[0][1]["kind"] == quartz.kCGEventMouseMoved

    # SkyLight unavailable -> falls back to CGEventPostToPid for scroll too.
    skylight.post_returns = False
    scroll_background(
        42,
        300,
        400,
        clicks=-6,
        horizontal=True,
        window_id=99,
        window_rect=WINDOW_RECT,
        check=lambda _p: None,
    )
    assert quartz.posted == []
    assert len(quartz.pid_posted) == 2
    wheel_pid, wheel_ev = quartz.pid_posted[1]
    assert wheel_pid == 42
    assert wheel_ev["wheel"] == (0, 6)
    assert wheel_ev["point"] == (300, 400)
    assert wheel_ev["flags"] == 0
    assert wheel_ev["sl_fields"][40] == 42
    assert wheel_ev["sl_fields"][51] == 99


@pytest.mark.usefixtures("quartz")
@pytest.mark.parametrize("window_local", [False, True])
@pytest.mark.parametrize(("rect", "expected_win_loc"), [(WINDOW_RECT, (150.0, 175.0)), (None, (250.0, 375.0))])
def test_scroll_background_uses_window_local_wheel_coordinates(
    skylight: SimpleNamespace,
    window_local: bool,
    rect: DesktopRect | None,
    expected_win_loc: tuple[float, float],
) -> None:
    """Wheel hit-testing uses window coordinates regardless of the mouse coordinate convention."""
    skylight.window_local = window_local
    point = (250, 375)
    scroll_background(42, *point, clicks=3, horizontal=False, window_id=99, window_rect=rect, check=lambda _: None)

    [wheel] = [event for _, event, _ in skylight.posts if "wheel" in event]
    assert wheel["point"] == point
    assert wheel["win_loc"] == expected_win_loc


@pytest.mark.skipif(sys.platform != "darwin", reason="Requires macOS Quartz/AppKit")
class TestNativeMacOSScroll:
    """Inspect native events without opening a window or sending input to the session."""

    @pytest.fixture
    def send_scroll(self, monkeypatch: pytest.MonkeyPatch) -> _SendScroll:
        """Substitute the window list and intercept final delivery; build all events with Quartz and SkyLight."""
        quartz = import_module("Quartz")
        posted: list[tuple[int | None, object]] = []

        def capture_hid(tap: int, event: object) -> None:
            assert tap == quartz.kCGHIDEventTap
            posted.append((None, event))

        def capture_pid(pid: int, event: object, *, attach_auth_message: bool = False) -> bool:
            assert not attach_auth_message
            posted.append((pid, event))
            return True

        window = {
            quartz.kCGWindowOwnerPID: _SCROLL_PID,
            quartz.kCGWindowNumber: _SCROLL_WINDOW_ID,
            quartz.kCGWindowLayer: 0,
            quartz.kCGWindowBounds: quartz.CGRectCreateDictionaryRepresentation(
                ((WINDOW_RECT.x, WINDOW_RECT.y), (WINDOW_RECT.width, WINDOW_RECT.height)),
            ),
        }
        monkeypatch.setattr(quartz, "CGWindowListCopyWindowInfo", lambda *_args: [window])
        monkeypatch.setattr(quartz, "CGEventPost", capture_hid)
        monkeypatch.setattr(quartz, "CGEventPostToPid", capture_pid)
        monkeypatch.setattr(macos_skylight, "post_to_pid", capture_pid)
        # Initialize the foreground hit-test snapshot without starting AX or discovering the desktop.
        provider = LocalDesktopProvider.__new__(LocalDesktopProvider)
        provider.set_excluded_window_ids(frozenset())

        def send(direction: str, point: tuple[int, int], pid: int | None) -> object:
            posted.clear()
            provider._scroll_input(
                direction,
                _scroll_clicks(direction, pages=1),
                *point,
                process_id=pid,
                window_rect=WINDOW_RECT,
                window_id=_SCROLL_WINDOW_ID if pid is not None else None,
            )
            # The move/settle events are captured too, so neither path can move the cursor.
            [(recipient, event)] = [
                post for post in posted if quartz.CGEventGetType(post[1]) == quartz.kCGEventScrollWheel
            ]
            assert recipient == pid
            return event

        return send

    @pytest.mark.parametrize("pid", [pytest.param(None, id="hid"), pytest.param(_SCROLL_PID, id="background")])
    @pytest.mark.parametrize(
        ("direction", "expected_delta"),
        [("down", (0.0, -3.0)), ("up", (0.0, 3.0)), ("right", (-3.0, 0.0)), ("left", (3.0, 0.0))],
        ids=["down", "up", "right", "left"],
    )
    def test_appkit_wheel_direction_and_location(
        self,
        send_scroll: _SendScroll,
        pid: int | None,
        direction: str,
        expected_delta: tuple[float, float],
    ) -> None:
        """Wheel payloads preserve line units, direction, and the requested screen point."""
        appkit, quartz = import_module("AppKit"), import_module("Quartz")
        point = (250, 375)
        event = send_scroll(direction, point, pid)
        ns_event = appkit.NSEvent.eventWithCGEvent_(event)
        assert ns_event.type() == appkit.NSEventTypeScrollWheel
        assert ns_event.hasPreciseScrollingDeltas() is False
        assert (ns_event.scrollingDeltaX(), ns_event.scrollingDeltaY()) == expected_delta
        location = quartz.CGEventGetLocation(event)
        assert (location.x, location.y) == point
        if pid is not None:
            assert ns_event.windowNumber() == _SCROLL_WINDOW_ID

    def test_background_wheel_window_coordinates(self, send_scroll: _SendScroll) -> None:
        """Read the wheel's actual stored local coordinates, even without an NSWindow."""
        appkit, objc = import_module("AppKit"), import_module("objc")

        class CGPoint(ctypes.Structure):
            _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]

        get_window_location = ctypes.CDLL(macos_skylight._CG).CGEventGetWindowLocation
        get_window_location.argtypes = [ctypes.c_void_p]
        get_window_location.restype = CGPoint

        first = send_scroll("down", (250, 375), _SCROLL_PID)
        second = send_scroll("down", (290, 400), _SCROLL_PID)
        local_points = [get_window_location(objc.pyobjc_id(event)) for event in (first, second)]
        assert [(point.x, point.y) for point in local_points] == [(150.0, 175.0), (190.0, 200.0)]

        # With no registered NSWindow, AppKit reports flipped screen coordinates instead of the stored local point.
        a, b = [appkit.NSEvent.eventWithCGEvent_(event).locationInWindow() for event in (first, second)]
        assert (b.x - a.x, b.y - a.y) == (40.0, -25.0)


@pytest.mark.parametrize(
    ("action", "delay", "expected_buttons"),
    [("click", 0.05, 0), ("drag", 0.05, 0), ("click", 0.015, 0), ("drag", 0.1, 2), ("drag", 0.001, 2)],
)
def test_escape_during_background_pointer_setup_does_not_press_at_target(
    quartz: SimpleNamespace,
    skylight: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    *,
    action: str,
    delay: float,
    expected_buttons: int,
) -> None:
    """Escape before the primer or real press must not click the target; a started primer gets its mouse-up."""
    interrupted = False

    def sleep(seconds: float) -> None:
        nonlocal interrupted
        if seconds == delay:
            interrupted = True
            if delay == 0.001:
                raise UserInterruptedError(input_sent=True)

    def check(_point: tuple[int, int]) -> None:
        if interrupted:
            raise UserInterruptedError(input_sent=True)

    monkeypatch.setattr("mindroom.desktop.macos_input.time.sleep", sleep)
    if action == "click":
        with pytest.raises(UserInterruptedError):
            click_background(42, 150, 250, button="left", count=1, window_id=99, window_rect=WINDOW_RECT, check=check)
    else:
        with pytest.raises(UserInterruptedError):
            drag_background(
                42,
                (150, 250),
                (550, 450),
                duration=0.2,
                window_id=99,
                window_rect=WINDOW_RECT,
                check=check,
            )
    assert quartz.posted == []
    assert len(skylight.posts) == expected_buttons + (delay != 0.05)
    buttons = [event for _, event, _ in skylight.posts[1:]]
    assert all(event["win_loc"] == (-1.0, -1.0) for event in buttons)
    if buttons:
        assert [event["kind"] for event in buttons] == [quartz.kCGEventLeftMouseDown, quartz.kCGEventLeftMouseUp]


def test_drag_background_uses_subtype_zero_and_releases_on_mid_drag_failure(
    quartz: SimpleNamespace,
    skylight: SimpleNamespace,
) -> None:
    """Background drag revalidates before primer/press, uses subtype=0, and releases mouse-up on interruption."""

    def check(_point: tuple[int, int]) -> None:
        if any(event["kind"] == quartz.kCGEventLeftMouseDragged for _, event, _ in skylight.posts):
            msg = "window moved"
            raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match="window moved"):
        drag_background(
            42,
            (150, 250),
            (550, 450),
            duration=0.1,
            window_id=99,
            window_rect=WINDOW_RECT,
            check=check,
        )
    events = [ev for _, ev, _ in skylight.posts]
    # Hover + primer down/up + down + 1 dragged + finally up.
    assert [ev["kind"] for ev in events[:4]] == [
        quartz.kCGEventMouseMoved,
        quartz.kCGEventLeftMouseDown,
        quartz.kCGEventLeftMouseUp,
        quartz.kCGEventLeftMouseDown,
    ]
    assert events[-1]["kind"] == quartz.kCGEventLeftMouseUp
    assert all(ev["sl_fields"][7] == 0 for ev in events[3:])
    assert all(auth is False for _, _, auth in skylight.posts)


@pytest.mark.usefixtures("quartz")
@pytest.mark.parametrize("action", ["type_text", "keypress"])
def test_background_keyboard_checks_focus_after_activation_before_delivery(
    skylight: SimpleNamespace,
    action: str,
) -> None:
    """If the pinned window focuses a password field, no key events (even modifiers) are posted."""

    def require_nonsecure_focus() -> None:
        assert skylight.activations == [(42, 99)]
        msg = "Secure text field took focus; no keyboard input was sent."
        raise AccessibilityError(msg)

    if action == "type_text":
        with pytest.raises(AccessibilityError, match="no keyboard input was sent"):
            type_text_background(42, 99, "abc", before_chunk=require_nonsecure_focus, before_focus=lambda: None)
    else:
        with pytest.raises(AccessibilityError, match="no keyboard input was sent"):
            keypress_background(42, 99, ("command", "a"), before_deliver=require_nonsecure_focus)
    assert skylight.posts == []


@pytest.mark.usefixtures("quartz")
def test_type_text_background_chunks_utf16_as_unicode_only(skylight: SimpleNamespace) -> None:
    """Typing activates once, guards each chunk, keeps CR/LF/Tab as Unicode on keycode 0, and attaches auth."""
    # 15 ASCII chars + emoji (2 UTF-16 units) splits before the emoji; CR/LF/Tab stay Unicode (never Return/Tab).
    text = ("a" * 15) + "🙂\r\nx\ty" + ("b" * 12)
    checks = 0
    focus_checks = 0

    def before_focus() -> None:
        nonlocal focus_checks
        assert not skylight.activations
        focus_checks += 1

    def before_chunk() -> None:
        nonlocal checks
        assert skylight.activations == [(42, 99)]
        checks += 1

    type_text_background(42, 99, text, before_chunk=before_chunk, before_focus=before_focus)
    assert skylight.activations == [(42, 99)]  # Activated once before first chunk.
    assert focus_checks == 1
    assert checks == 3
    assert all(auth is True for _, _, auth in skylight.posts)
    downs = [ev for _, ev, _ in skylight.posts if ev["down"]]
    assert [(ev["keycode"], ev.get("unicode")) for ev in downs] == [
        (0, (15, "a" * 15)),
        (0, (16, "🙂\r\nx\ty" + ("b" * 9))),
        (0, (3, "bbb")),
    ]
    assert all(ev["keycode"] == 0 for _, ev, _ in skylight.posts)
    assert all(ev["flags"] == 0 for _, ev, _ in skylight.posts)
    assert all(ev["sl_fields"] == {40: 42, 51: 99, 91: 99, 92: 99} for _, ev, _ in skylight.posts)


def test_keypress_background_brackets_chord_with_pid_local_modifier_transitions(
    quartz: SimpleNamespace,
    skylight: SimpleNamespace,
) -> None:
    """Deliver the same sequence as a real chord without posting any event to global HID."""
    command = quartz.kCGEventFlagMaskCommand | 0x00000008
    shift = quartz.kCGEventFlagMaskShift | 0x00000002
    keypress_background(42, 99, ("command", "shift", "z"))
    assert skylight.activations == [(42, 99)]
    assert all(pid == 42 and auth for pid, _, auth in skylight.posts)
    assert all(ev["sl_fields"] == {40: 42, 51: 99, 91: 99, 92: 99} for _, ev, _ in skylight.posts)
    assert [(ev["keycode"], ev["down"], ev["flags"], ev.get("kind")) for _, ev, _ in skylight.posts] == [
        (55, True, command, 12),
        (56, True, command | shift, 12),
        (6, True, command | shift, None),
        (6, False, command | shift, None),
        (56, False, command, 12),
        (55, False, 0, 12),
    ]
    assert quartz.posted == []

    # Fallback to CGEventPostToPid when SkyLight is unavailable; window_id=None omits window stamping.
    skylight.post_returns = False
    keypress_background(42, None, ("enter",))
    assert [(pid, ev["keycode"], ev["down"]) for pid, ev in quartz.pid_posted] == [(42, 36, True), (42, 36, False)]
    assert all(
        "sl_fields" not in ev and ev["fields"] == {42: MINDROOM_SYNTHETIC_EVENT_USER_DATA}
        for _, ev in quartz.pid_posted
    )


def test_macos_primary_geometry_matches_display_logical_points(quartz: SimpleNamespace) -> None:
    """Retina backing pixels do not affect primary geometry; uncertain bounds fail closed."""
    quartz.CGMainDisplayID = lambda: 5
    quartz.CGGetActiveDisplayList = lambda *_args: (0, (5,), 1)
    bounds = SimpleNamespace(origin=SimpleNamespace(x=0.0, y=0.0), size=SimpleNamespace(width=1512.0, height=982.0))
    quartz.CGDisplayBounds = lambda _display: bounds
    quartz.CGDisplayRotation = lambda _display: 0.0
    quartz.CGDisplayCopyDisplayMode = lambda display: display
    quartz.CGDisplayModeGetPixelWidth = lambda _display: 3024
    quartz.CGDisplayModeGetPixelHeight = lambda _display: 1964
    quartz.CGEventCreate = lambda _source: "cursor"
    quartz.CGEventGetLocation = lambda _event: SimpleNamespace(x=-2.0, y=20.0)
    screen = macos_displays()[0]
    assert screen_size() == (screen.bounds.width, screen.bounds.height) == (1512, 982)
    assert cursor_position() == (-2, 20)
    bounds.size.width = 1512.5
    with pytest.raises(DisplayMappingError, match="uncertain logical bounds"):
        screen_size()


def test_macos_hid_keypress_guard_flags_and_tagging(quartz: SimpleNamespace) -> None:
    """Guard before posting, preserve the chord flags on the key, and stamp all six HID events."""
    checked = False

    def check() -> None:
        nonlocal checked
        assert not quartz.posted
        checked = True

    keypress(("command", "shift", "f"), before_deliver=check)
    assert checked
    events = quartz.posted
    assert [(e["keycode"], e["down"], e.get("kind")) for e in events] == [
        (55, True, 12),
        (56, True, 12),
        (3, True, None),
        (3, False, None),
        (56, False, 12),
        (55, False, 12),
    ]
    cmd, shift = 0x00100008, 0x00020002
    assert [e["flags"] for e in events] == [cmd, cmd | shift, cmd | shift, cmd | shift, cmd, 0]
    assert all(e[42] == MINDROOM_SYNTHETIC_EVENT_USER_DATA for e in events)


@pytest.mark.parametrize("guard_fails", [True, False])
def test_macos_hid_keypress_releases_only_posted_downs(quartz: SimpleNamespace, *, guard_fails: bool) -> None:
    """A guard rejection posts nothing, and a mid-chord failure releases only the delivered modifier."""
    post = quartz.CGEventPost

    def fail_on_shift(tap: int, event: dict[str, object]) -> None:
        assert tap == quartz.kCGHIDEventTap
        if event["keycode"] == 56:
            raise UserInterruptedError(input_sent=True)
        post(tap, event)

    def guard() -> None:
        if guard_fails:
            raise UserInterruptedError(input_sent=False)

    quartz.CGEventPost = fail_on_shift
    with pytest.raises(UserInterruptedError):
        keypress(("command", "shift", "f"), before_deliver=guard)
    assert [(e["keycode"], e["down"]) for e in quartz.posted] == ([] if guard_fails else [(55, True), (55, False)])


def test_macos_input_passes_synthetic_event_source(quartz: SimpleNamespace, skylight: SimpleNamespace) -> None:
    """Quartz mouse, scroll, and keyboard events receive a zero-suppression tagged source."""
    sources: list[dict[str, object]] = []

    def create_source(state_id: int) -> dict[str, object]:
        src: dict[str, object] = {"state_id": state_id}
        sources.append(src)
        return src

    quartz.kCGEventSourceStateHIDSystemState = 1
    quartz.CGEventSourceCreate = create_source
    quartz.CGEventSourceSetLocalEventsSuppressionInterval = lambda src, interval: src.__setitem__(
        "suppression",
        interval,
    )
    quartz.CGEventSourceSetUserData = lambda src, data: src.__setitem__("user_data", data)
    quartz.CGEventCreateMouseEvent = lambda source, kind, point, button: {
        "source": source,
        "kind": kind,
        "point": point,
        "button": button,
    }
    quartz.CGEventCreateScrollWheelEvent = lambda source, _unit, _axes, vertical, horizontal: {
        "source": source,
        "wheel": (vertical, horizontal),
    }
    quartz.CGEventCreateKeyboardEvent = lambda source, keycode, down: {
        "source": source,
        "keycode": keycode,
        "down": down,
    }
    click(10, 20, button="left", count=1)
    scroll(10, 20, clicks=-3, horizontal=False)
    keypress(("command", "z"))
    keypress_background(42, 99, ("command", "z"))

    assert sources
    assert all(
        src == {"state_id": 1, "suppression": 0.0, "user_data": MINDROOM_SYNTHETIC_EVENT_USER_DATA} for src in sources
    )
    assert all(event["source"] is not None for event in quartz.posted)
    assert all(event["source"] is not None for _, event, _ in skylight.posts)


@pytest.mark.parametrize(
    ("keys", "expected_code"),
    [
        (("command", "v"), 9),
        (("cmd", "k"), 40),
        (("command", "shift", "f"), 3),
        (("shift", "k"), 9),
        (("k",), 9),
    ],
)
def test_keypress_uses_command_layout_for_hid_and_pid_routes(
    quartz: SimpleNamespace,
    skylight: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    keys: tuple[str, ...],
    expected_code: int,
) -> None:
    """Command aliases select the shortcut layer; other modifiers do not change the base key lookup."""
    command_layout = {"v": 9, "k": 40, "f": 3}
    plain_layout = {"v": 47, "k": 9, "f": 16}
    monkeypatch.setattr(macos_keycodes, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(
        macos_keycodes,
        "_current_layout_letters",
        lambda *, command: command_layout if command else plain_layout,
    )

    keypress(keys)
    keypress_background(42, 99, keys)

    assert [e["keycode"] for e in quartz.posted if e["down"] and "kind" not in e] == [expected_code]
    assert [e["keycode"] for _, e, _ in skylight.posts if e["down"] and "kind" not in e] == [expected_code]


@pytest.mark.usefixtures("quartz", "skylight")
@pytest.mark.parametrize("keys", [(), ("cmd", "invalid")])
def test_keypress_rejects_unsupported_keys_with_route_specific_error(keys: tuple[str, ...]) -> None:
    """Neither route attempts keyboard delivery for an empty or unsupported chord."""
    chord = re.escape(repr(list(keys)))
    with pytest.raises(ValueError, match=rf"^Unsupported macOS key chord: {chord}\.$"):
        keypress(keys)
    with pytest.raises(ValueError, match=rf"^Unsupported macOS background key chord: {chord}\.$"):
        keypress_background(42, 99, keys)
