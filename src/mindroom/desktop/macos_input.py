"""Bounded Quartz global HID and SkyLight background PID-routed input on macOS."""

from __future__ import annotations

import itertools
import time
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

from mindroom.desktop import macos_skylight
from mindroom.desktop.displays import macos_display_bounds
from mindroom.desktop.macos_event_source import create_synthetic_event_source
from mindroom.desktop.macos_keycodes import resolve_macos_keycode
from mindroom.desktop.os_safety import DesktopGUIError, tag_macos_synthetic_event

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from mindroom.desktop.accessibility import DesktopRect

_CLICK_GROUP_IDS = itertools.count(1)
_MAX_UTF16_UNITS = 16
_CMD_FLAG_MASK = 0x00100000
_ALT_FLAG_MASK = 0x00080000
_CTRL_FLAG_MASK = 0x00040000
_SHIFT_FLAG_MASK = 0x00020000
_CMD_DEVICE_MASK = 0x00000008
_ALT_DEVICE_MASK = 0x00000020
_CTRL_DEVICE_MASK = 0x00000001
_SHIFT_DEVICE_MASK = 0x00000002
_MODIFIER_KEYCODES = {"cmd": 55, "command": 55, "shift": 56, "alt": 58, "option": 58, "ctrl": 59, "control": 59}


@dataclass(frozen=True, slots=True)
class _PidTarget:
    pid: int
    window_id: int | None
    window_rect: DesktopRect | None
    group: int


def _quartz() -> Any:  # noqa: ANN401 - Optional PyObjC exposes a dynamic framework module.
    import Quartz  # noqa: PLC0415

    return Quartz


def _button_spec(api: Any, button: str) -> tuple[int, int, int, int]:  # noqa: ANN401
    return {
        "left": (api.kCGEventLeftMouseDown, api.kCGEventLeftMouseUp, api.kCGMouseButtonLeft, 0),
        "right": (api.kCGEventRightMouseDown, api.kCGEventRightMouseUp, api.kCGMouseButtonRight, 1),
        "middle": (api.kCGEventOtherMouseDown, api.kCGEventOtherMouseUp, api.kCGMouseButtonCenter, 2),
    }[button]


def _create_mouse_event(api: Any, kind: int, point: tuple[int, int], button: int) -> object:  # noqa: ANN401
    source = create_synthetic_event_source(api)
    event = api.CGEventCreateMouseEvent(source, kind, point, button)
    if event is None:
        msg = "macOS could not create a pointer event; the action outcome may be unknown."
        raise RuntimeError(msg)
    return event


def _create_scroll_event(api: Any, point: tuple[int, int], *, clicks: int, horizontal: bool) -> Any:  # noqa: ANN401
    # Callers pass +clicks for up/right and -clicks for down/left.
    # Quartz uses +up/-down on wheel1 and +left/-right on wheel2.
    source = create_synthetic_event_source(api)
    event = api.CGEventCreateScrollWheelEvent(
        source,
        api.kCGScrollEventUnitLine,
        2,
        0 if horizontal else clicks,
        -clicks if horizontal else 0,
    )
    if event is None:
        msg = "macOS could not create a scroll event."
        raise RuntimeError(msg)
    # A wheel event can inherit the pre-move cursor position because kCGEventMouseMoved is asynchronous.
    api.CGEventSetLocation(event, point)
    return event


def _modifier_flags(api: Any, modifiers: Sequence[str]) -> int:  # noqa: ANN401
    masks = {
        "cmd": int(getattr(api, "kCGEventFlagMaskCommand", _CMD_FLAG_MASK)) | _CMD_DEVICE_MASK,
        "command": int(getattr(api, "kCGEventFlagMaskCommand", _CMD_FLAG_MASK)) | _CMD_DEVICE_MASK,
        "alt": int(getattr(api, "kCGEventFlagMaskAlternate", _ALT_FLAG_MASK)) | _ALT_DEVICE_MASK,
        "option": int(getattr(api, "kCGEventFlagMaskAlternate", _ALT_FLAG_MASK)) | _ALT_DEVICE_MASK,
        "ctrl": int(getattr(api, "kCGEventFlagMaskControl", _CTRL_FLAG_MASK)) | _CTRL_DEVICE_MASK,
        "control": int(getattr(api, "kCGEventFlagMaskControl", _CTRL_FLAG_MASK)) | _CTRL_DEVICE_MASK,
        "shift": int(getattr(api, "kCGEventFlagMaskShift", _SHIFT_FLAG_MASK)) | _SHIFT_DEVICE_MASK,
    }
    flags = 0
    for modifier in modifiers:
        if modifier not in masks:
            msg = f"Unsupported macOS modifier: {modifier!r}."
            raise ValueError(msg)
        flags |= masks[modifier]
    return flags


def _mouse(kind: int, point: tuple[int, int], button: int, *, count: int = 1, flags: int = 0) -> None:
    api = _quartz()
    event = _create_mouse_event(api, kind, point, button)
    api.CGEventSetIntegerValueField(event, api.kCGMouseEventClickState, count)
    if flags:
        api.CGEventSetFlags(event, flags)
    api.CGEventPost(api.kCGHIDEventTap, event)


def _run_check(check: Callable[[tuple[int, int]], None] | None, point: tuple[int, int]) -> None:
    if check is not None:
        check(point)


def _set_int_field(api: Any, event: object, field: int, value: int) -> None:  # noqa: ANN401
    if not macos_skylight.set_integer_field(event, field, value):
        api.CGEventSetIntegerValueField(event, field, value)


def _window_location(
    point: tuple[int, int],
    window_rect: DesktopRect | None,
    *,
    preserve_raw: bool = False,
) -> tuple[float, float]:
    if not preserve_raw and window_rect is not None and macos_skylight.window_location_is_window_local():
        return float(point[0] - window_rect.x), float(point[1] - window_rect.y)
    return float(point[0]), float(point[1])


def _stamp_window_fields(api: Any, event: object, pid: int, window_id: int | None) -> None:  # noqa: ANN401
    _set_int_field(api, event, 40, pid)
    if window_id is not None:
        for field in (51, 91, 92):
            _set_int_field(api, event, field, window_id)


def _deliver_pid_event(api: Any, pid: int, event: object, *, attach_auth_message: bool) -> None:  # noqa: ANN401
    if not macos_skylight.post_to_pid(pid, event, attach_auth_message=attach_auth_message):
        api.CGEventPostToPid(pid, event)


def _post_pid_mouse(
    target: _PidTarget,
    kind: int,
    point: tuple[int, int],
    button: int,
    *,
    phase: int = 3,
    click_state: int = 1,
    button_number: int = 0,
    subtype: int = 3,
    preserve_raw: bool = False,
    flags: int = 0,
) -> None:
    api = _quartz()
    event = _create_mouse_event(api, kind, point, button)
    for field, value in ((0, phase), (1, click_state), (3, button_number), (7, subtype), (58, target.group)):
        _set_int_field(api, event, field, value)
    _stamp_window_fields(api, event, target.pid, target.window_id)
    loc_x, loc_y = _window_location(point, target.window_rect, preserve_raw=preserve_raw)
    macos_skylight.set_window_location(event, loc_x, loc_y)
    api.CGEventSetFlags(event, flags)
    _deliver_pid_event(api, target.pid, event, attach_auth_message=False)


def _activate_window(pid: int, window_id: int | None, *, before_focus: Callable[[], None] | None = None) -> None:
    if window_id is not None:
        if before_focus is not None:
            before_focus()
        macos_skylight.activate_without_raise(pid, window_id)
        time.sleep(0.05)


def _post_pid_move(target: _PidTarget, point: tuple[int, int]) -> None:
    api = _quartz()
    _post_pid_mouse(target, api.kCGEventMouseMoved, point, api.kCGMouseButtonLeft, phase=2, click_state=0)


def _settle_pointer(target: _PidTarget, point: tuple[int, int], on_post: Callable[[], None] | None) -> None:
    _post_pid_move(target, point)
    if on_post is not None:
        on_post()
    time.sleep(0.015)


def _post_left_primer(target: _PidTarget) -> None:
    api = _quartz()
    try:
        _post_pid_mouse(target, api.kCGEventLeftMouseDown, (-1, -1), api.kCGMouseButtonLeft, phase=1, preserve_raw=True)
        time.sleep(0.001)
    finally:
        _post_pid_mouse(target, api.kCGEventLeftMouseUp, (-1, -1), api.kCGMouseButtonLeft, phase=2, preserve_raw=True)
    time.sleep(0.1)


def screen_size() -> tuple[int, int]:
    """Return the primary display dimensions in Quartz logical points, not backing pixels."""
    bounds = macos_display_bounds(_quartz().CGMainDisplayID())
    return bounds.width, bounds.height


def cursor_position() -> tuple[int, int]:
    """Return the cursor's global logical position."""
    api = _quartz()
    event = api.CGEventCreate(None)
    if event is None:
        msg = "macOS could not read the cursor position."
        raise DesktopGUIError(msg)
    point = api.CGEventGetLocation(event)
    return int(point.x), int(point.y)


def _key_chord_events(
    api: Any,  # noqa: ANN401
    keycode: int,
    modifiers: Sequence[str],
    unicode_chunk: str | None = None,
) -> list[tuple[object, object]]:
    source = create_synthetic_event_source(api)

    def make_event(code: int, down: bool, flags: int, *, modifier: bool = False) -> object:
        event = api.CGEventCreateKeyboardEvent(source, code, down)
        if event is None:
            msg = "macOS could not create a keyboard event."
            raise RuntimeError(msg)
        if modifier:
            api.CGEventSetType(event, api.kCGEventFlagsChanged)
        elif unicode_chunk is not None:
            api.CGEventKeyboardSetUnicodeString(event, len(unicode_chunk.encode("utf-16-le")) // 2, unicode_chunk)
        api.CGEventSetFlags(event, flags)
        tag_macos_synthetic_event(api, event)
        return event

    # The key-up occurs with all modifiers held; each flags-changed release clears only its own modifier.
    pairs = []
    flags = 0
    for modifier in modifiers:
        code = _MODIFIER_KEYCODES[modifier]
        next_flags = flags | _modifier_flags(api, (modifier,))
        pairs.append((make_event(code, True, next_flags, modifier=True), make_event(code, False, flags, modifier=True)))
        flags = next_flags
    pairs.append((make_event(keycode, True, flags), make_event(keycode, False, flags)))
    return pairs


def _deliver_key_chord(
    pairs: list[tuple[object, object]],
    post: Callable[[object], None],
    *,
    before_deliver: Callable[[], None] | None,
    delay: float = 0,
) -> None:
    def release(event: object, *, last: bool) -> None:
        post(event)
        if delay and not last:
            time.sleep(delay)

    with ExitStack() as releases:
        if before_deliver is not None:
            before_deliver()
        for index, (down, up) in enumerate(pairs):
            post(down)
            releases.callback(release, up, last=index == 0)
            if delay:
                time.sleep(delay)


def _post_pid_key(
    pid: int,
    keycode: int,
    *,
    window_id: int | None = None,
    modifiers: Sequence[str] = (),
    focus_window: bool = False,
    unicode_chunk: str | None = None,
    before_focus: Callable[[], None] | None = None,
    before_deliver: Callable[[], None] | None = None,
) -> None:
    api = _quartz()
    pairs = _key_chord_events(api, keycode, modifiers, unicode_chunk)
    if window_id is not None:
        for down, up in pairs:
            _stamp_window_fields(api, down, pid, window_id)
            _stamp_window_fields(api, up, pid, window_id)
    if focus_window:
        _activate_window(pid, window_id, before_focus=before_focus)
    _deliver_key_chord(
        pairs,
        partial(_deliver_pid_event, api, pid, attach_auth_message=True),
        before_deliver=before_deliver,
        delay=0.008,
    )


def _resolve_key_chord(keys: Sequence[str], *, background: bool = False) -> tuple[int, Sequence[str]]:
    modifiers = keys[:-1]
    keycode = resolve_macos_keycode(keys[-1], command="command" in modifiers or "cmd" in modifiers) if keys else None
    if keycode is None:
        route = "background " if background else ""
        msg = f"Unsupported macOS {route}key chord: {list(keys)!r}."
        raise ValueError(msg)
    return keycode, modifiers


def keypress(keys: Sequence[str], *, before_deliver: Callable[[], None] | None = None) -> None:
    """Post one normalized chord to the foreground HID tap, pairing every delivered down with an up."""
    keycode, modifiers = _resolve_key_chord(keys)
    api = _quartz()
    pairs = _key_chord_events(api, keycode, modifiers)
    _deliver_key_chord(pairs, partial(api.CGEventPost, api.kCGHIDEventTap), before_deliver=before_deliver)


def chunk_utf16(text: str) -> list[str]:
    """Fit text into Quartz Unicode events by UTF-16 units without splitting a Unicode code point."""
    chunks: list[str] = []
    start = utf16_units = 0
    for index, ch in enumerate(text):
        units = 2 if ord(ch) > 0xFFFF else 1
        if utf16_units + units > _MAX_UTF16_UNITS:
            chunks.append(text[start:index])
            start, utf16_units = index, 0
        utf16_units += units
    if start < len(text):
        chunks.append(text[start:])
    return chunks


def move(x: int, y: int, *, check: Callable[[tuple[int, int]], None] | None = None) -> None:
    """Move to a global logical point without primary-screen clamping."""
    api = _quartz()
    _run_check(check, (x, y))
    _mouse(api.kCGEventMouseMoved, (x, y), api.kCGMouseButtonLeft)


def click(
    x: int,
    y: int,
    *,
    button: str,
    count: int,
    modifiers: Sequence[str] = (),
    check: Callable[[tuple[int, int]], None] | None = None,
) -> None:
    """Post matching down/up pairs with explicit click counts and optional modifiers on the global HID tap."""
    api = _quartz()
    down, up, mouse_button, _ = _button_spec(api, button)
    flags = _modifier_flags(api, modifiers) if modifiers else 0
    for click_count in range(1, count + 1):
        _run_check(check, (x, y))
        try:
            _mouse(down, (x, y), mouse_button, count=click_count, flags=flags)
            _run_check(check, (x, y))
        finally:
            _mouse(up, (x, y), mouse_button, count=click_count, flags=flags)
        if click_count < count:
            time.sleep(0.1)


def drag(
    start: tuple[int, int],
    end: tuple[int, int],
    *,
    duration: float,
    check: Callable[[tuple[int, int]], None] | None = None,
    before_press: Callable[[], object] | None = None,
) -> None:
    """Keep the left button paired through bounded global-HID motion and interruption."""
    api = _quartz()
    move(*start, check=check)
    if before_press is not None:
        before_press()
    point = start
    _run_check(check, start)
    try:
        _mouse(api.kCGEventLeftMouseDown, start, api.kCGMouseButtonLeft)
        for step in range(1, 21):
            target = (
                round(start[0] + (end[0] - start[0]) * step / 20),
                round(start[1] + (end[1] - start[1]) * step / 20),
            )
            _run_check(check, target)
            point = target
            _mouse(api.kCGEventLeftMouseDragged, point, api.kCGMouseButtonLeft)
            time.sleep(duration / 20)
        _run_check(check, point)
    finally:
        _mouse(api.kCGEventLeftMouseUp, point, api.kCGMouseButtonLeft)


def scroll(
    x: int,
    y: int,
    *,
    clicks: int,
    horizontal: bool,
    check: Callable[[tuple[int, int]], None] | None = None,
) -> None:
    """Post a line-based wheel event on the global HID tap."""
    api = _quartz()
    move(x, y, check=check)
    _run_check(check, (x, y))
    event = _create_scroll_event(api, (x, y), clicks=clicks, horizontal=horizontal)
    api.CGEventPost(api.kCGHIDEventTap, event)


def move_background(
    pid: int,
    x: int,
    y: int,
    *,
    window_id: int | None,
    window_rect: DesktopRect | None,
    check: Callable[[tuple[int, int]], None],
) -> None:
    """Deliver a background hover event directly to one app without moving the physical cursor."""
    check((x, y))
    _post_pid_move(_PidTarget(pid, window_id, window_rect, next(_CLICK_GROUP_IDS)), (x, y))


def click_background(
    pid: int,
    x: int,
    y: int,
    *,
    button: str,
    count: int,
    window_id: int | None,
    window_rect: DesktopRect | None,
    check: Callable[[tuple[int, int]], None],
    on_post: Callable[[], None] | None = None,
    modifiers: Sequence[str] = (),
) -> None:
    """Deliver background click events with optional count/modifiers without raising the app or moving the cursor."""
    api = _quartz()
    down_kind, up_kind, mouse_button, button_number = _button_spec(api, button)
    flags = _modifier_flags(api, modifiers) if modifiers else 0
    target = _PidTarget(pid, window_id, window_rect, next(_CLICK_GROUP_IDS))
    check((x, y))
    _activate_window(pid, window_id)
    check((x, y))
    _settle_pointer(target, (x, y), on_post)
    if button == "left":
        check((x, y))
        _post_left_primer(target)
    for click_count in range(1, count + 1):
        check((x, y))
        pressed = False
        try:
            _post_pid_mouse(
                target,
                down_kind,
                (x, y),
                mouse_button,
                click_state=click_count,
                button_number=button_number,
                flags=flags,
            )
            pressed = True
            time.sleep(0.001 if button == "left" else 0.025)
        finally:
            if pressed:
                _post_pid_mouse(
                    target,
                    up_kind,
                    (x, y),
                    mouse_button,
                    click_state=click_count,
                    button_number=button_number,
                    flags=flags,
                )
        if click_count < count:
            time.sleep(0.08)


def drag_background(
    pid: int,
    start: tuple[int, int],
    end: tuple[int, int],
    *,
    duration: float,
    window_id: int | None,
    window_rect: DesktopRect | None,
    check: Callable[[tuple[int, int]], None],
    on_post: Callable[[], None] | None = None,
    before_press: Callable[[], object] | None = None,
) -> None:
    """Deliver a background left-button drag directly to one app and always release on failure."""
    api = _quartz()
    target = _PidTarget(pid, window_id, window_rect, next(_CLICK_GROUP_IDS))
    check(start)
    _activate_window(pid, window_id)
    check(start)
    _settle_pointer(target, start, on_post)
    if before_press is not None:
        before_press()
    check(start)
    _post_left_primer(target)
    check(start)
    point, pressed = start, False
    try:
        _post_pid_mouse(target, api.kCGEventLeftMouseDown, start, api.kCGMouseButtonLeft, subtype=0)
        pressed = True
        for step in range(1, 21):
            next_point = (
                round(start[0] + (end[0] - start[0]) * step / 20),
                round(start[1] + (end[1] - start[1]) * step / 20),
            )
            check(next_point)
            point = next_point
            _post_pid_mouse(target, api.kCGEventLeftMouseDragged, point, api.kCGMouseButtonLeft, subtype=0)
            time.sleep(duration / 20)
        check(point)
    finally:
        if pressed:
            _post_pid_mouse(target, api.kCGEventLeftMouseUp, point, api.kCGMouseButtonLeft, subtype=0)


def scroll_background(
    pid: int,
    x: int,
    y: int,
    *,
    clicks: int,
    horizontal: bool,
    window_id: int | None,
    window_rect: DesktopRect | None,
    check: Callable[[tuple[int, int]], None],
    on_post: Callable[[], None] | None = None,
) -> None:
    """Deliver a line-based wheel event directly to one app without moving the physical cursor."""
    api = _quartz()
    check((x, y))
    _settle_pointer(_PidTarget(pid, window_id, window_rect, next(_CLICK_GROUP_IDS)), (x, y), on_post)
    check((x, y))
    event = _create_scroll_event(api, (x, y), clicks=clicks, horizontal=horizontal)
    # Unlike mouse events, AppKit always reads wheel window locations as window-local, top-left coordinates.
    loc_x, loc_y = (x, y) if window_rect is None else (x - window_rect.x, y - window_rect.y)
    macos_skylight.set_window_location(event, float(loc_x), float(loc_y))
    _stamp_window_fields(api, event, pid, window_id)
    api.CGEventSetFlags(event, 0)
    _deliver_pid_event(api, pid, event, attach_auth_message=False)


def type_text_background(
    pid: int,
    window_id: int | None,
    text: str,
    *,
    before_chunk: Callable[[], None],
    before_focus: Callable[[], None],
) -> None:
    """Post bounded UTF-16 Unicode chunks directly to one background PID on keycode 0."""
    for index, chunk in enumerate(chunk_utf16(text)):
        _post_pid_key(
            pid,
            0,
            window_id=window_id,
            unicode_chunk=chunk,
            focus_window=index == 0,
            before_focus=before_focus,
            before_deliver=before_chunk,
        )


def keypress_background(
    pid: int,
    window_id: int | None,
    keys: Sequence[str],
    *,
    before_deliver: Callable[[], None] | None = None,
) -> None:
    """Post one normalized macOS key chord directly to one background PID."""
    keycode, modifiers = _resolve_key_chord(keys, background=True)
    _post_pid_key(
        pid,
        keycode,
        window_id=window_id,
        modifiers=modifiers,
        focus_window=True,
        before_deliver=before_deliver,
    )


__all__ = [
    "chunk_utf16",
    "click",
    "click_background",
    "cursor_position",
    "drag",
    "drag_background",
    "keypress",
    "keypress_background",
    "move",
    "move_background",
    "screen_size",
    "scroll",
    "scroll_background",
    "type_text_background",
]
