"""Native X11/Win32 ABI and input invariants without a graphical session."""

from __future__ import annotations

import ctypes as c
from itertools import product
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock, call

import pytest
from PIL import Image, ImageGrab

from mindroom.desktop import input as desktop_input
from mindroom.desktop import macos_input, windows_input, x11_input
from mindroom.desktop.os_safety import DesktopGUIError, UserInterruptedError

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture
def x11(monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    """Expose the native functions while exercising real X11 session setup and event ordering."""
    handle = 0x123456789
    library = Mock()
    library.XOpenDisplay.return_value = handle
    library.XDefaultScreen.return_value = 0
    library.XStringToKeysym.side_effect = lambda name: int.from_bytes(name)
    library.XKeysymToKeycode.side_effect = lambda _d, symbol: {ord("a"): 38, ord("A"): 38}.get(symbol, 50)

    def get_layout(_d: int, _device: int, state: object) -> int:
        c.cast(state, c.POINTER(x11_input._XkbState)).contents.group = 1
        return 0

    library.XkbGetState.side_effect = get_layout
    library.XkbKeycodeToKeysym.side_effect = lambda _d, code, group, level: (
        ord("aA"[level]) if (code, group) == (38, 1) else 0
    )
    xtst = Mock()
    load = Mock(side_effect=[OSError, library, xtst])
    monkeypatch.setattr(x11_input.c, "CDLL", load)
    monkeypatch.setattr(x11_input.time, "sleep", lambda _delay: None)
    monkeypatch.setenv("DISPLAY", ":7")
    x11_input._libraries.cache_clear()
    try:
        yield SimpleNamespace(xlib=library, xtst=xtst, load=load, handle=handle)
    finally:
        x11_input._libraries.cache_clear()


@pytest.fixture
def win32(monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    """Decode the actual user32 input packets at the mocked foreign-function boundary."""
    api = Mock()
    api.GetSystemMetrics.side_effect = [1920, 1080]
    sent: list[tuple[int, ...]] = []

    def send(count: int, pointer: object, size: int) -> int:
        assert count == 1
        assert size == (40 if c.sizeof(c.c_void_p) == 8 else 28)
        event = c.cast(pointer, c.POINTER(windows_input._Input)).contents
        data = event.data.ki if event.type else event.data.mi
        sent.append((data.wVk, data.wScan, data.dwFlags) if event.type else (data.mouseData, data.dwFlags))
        return 1

    api.SendInput.side_effect = send
    load = Mock(return_value=api)
    monkeypatch.setattr(windows_input.c, "WinDLL", load, raising=False)
    monkeypatch.setattr(windows_input.time, "sleep", lambda _delay: None)
    windows_input._user32.cache_clear()
    try:
        yield SimpleNamespace(api=api, sent=sent, load=load)
    finally:
        windows_input._user32.cache_clear()


def test_x11_layout_validates_whole_text_then_resolves_shift_and_chunks(x11: SimpleNamespace) -> None:
    """The last unmappable character prevents all typing, and active group level 1 holds Shift."""
    guard = Mock()
    for unmapped in ("😀", "\0"):
        with pytest.raises(DesktopGUIError, match="active X11 keyboard layout"):
            x11_input.type_text("a" * 32 + unmapped, before_chunk=guard)
    guard.assert_not_called()
    x11.xtst.XTestFakeKeyEvent.assert_not_called()
    assert x11.xlib.XCloseDisplay.call_args_list == [call(x11.handle)] * 2
    assert x11.xlib.XOpenDisplay.restype is c.c_void_p
    assert [call.args[0] for call in x11.load.call_args_list] == ["libX11.so.6", "libX11.so", "libXtst.so.6"]

    x11_input.type_text("a" * 32 + "A", before_chunk=guard)
    assert guard.call_count == 2
    inputs = [call.args for call in x11.xtst.XTestFakeKeyEvent.call_args_list]
    h = x11.handle
    assert inputs == [(h, 38, 1, 0), (h, 38, 0, 0)] * 32 + [
        (h, k, down, 0) for k, down in [(50, 1), (38, 1), (38, 0), (50, 0)]
    ]


def test_x11_rejects_missing_xtest_and_closes_display(x11: SimpleNamespace) -> None:
    """A display without XTEST cannot deliver input."""
    x11.xtst.XTestQueryExtension.return_value = 0
    with pytest.raises(DesktopGUIError, match="XTEST extension"):
        x11_input.move(3, 5)
    x11.xtst.XTestFakeMotionEvent.assert_not_called()
    x11.xlib.XCloseDisplay.assert_called_once_with(x11.handle)


def test_x11_click_interrupt_releases_modifiers_and_capture_never_falls_back(
    x11: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An interrupted double click releases Shift, and capture passes an explicit XCB display."""
    guard = Mock(side_effect=[None, UserInterruptedError(input_sent=True)])
    with pytest.raises(UserInterruptedError):
        x11_input.click(3, 5, button="middle", count=2, modifiers=("shift",), check=guard)
    assert [call.args[1:3] for call in x11.xtst.XTestFakeButtonEvent.call_args_list] == [(2, 1), (2, 0)]
    assert [call.args[1:3] for call in x11.xtst.XTestFakeKeyEvent.call_args_list] == [(50, 1), (50, 0)]
    assert x11.xlib.mock_calls[-2:] == [call.XFlush(x11.handle), call.XCloseDisplay(x11.handle)]

    grab = Mock()
    monkeypatch.setattr(ImageGrab, "grab", grab)
    monkeypatch.setattr(Image.core, "HAVE_XCB", False, raising=False)
    with pytest.raises(DesktopGUIError, match="XCB"):
        x11_input.capture()
    grab.assert_not_called()
    monkeypatch.setattr(Image.core, "HAVE_XCB", True, raising=False)
    assert x11_input.capture() is grab.return_value
    grab.assert_called_once_with(xdisplay=":7")


def test_windows_dpi_capture_unicode_and_wheel(win32: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercises DPI ordering, the primary capture flag, surrogate pairs, native Enter/Tab, and signed wheel data."""
    grab = Mock()
    monkeypatch.setattr(ImageGrab, "grab", grab)
    assert windows_input.screen_size() == (1920, 1080)
    assert windows_input.capture() is grab.return_value
    grab.assert_called_once_with(all_screens=False)
    win32.load.assert_called_once_with("user32", use_last_error=True)
    win32.api.SetProcessDPIAware.assert_called_once_with()
    assert win32.api.mock_calls[0][0] == "SetProcessDPIAware"

    guard = Mock()
    windows_input.type_text("a" * 31 + "😀\n\t", before_chunk=guard)
    assert guard.call_count == 2
    assert win32.sent == [(0, 97, 4), (0, 97, 6)] * 31 + [
        (0, 0xD83D, 4),
        (0, 0xD83D, 6),
        (0, 0xDE00, 4),
        (0, 0xDE00, 6),
        (13, 0, 0),
        (13, 0, 2),
        (9, 0, 0),
        (9, 0, 2),
    ]
    windows_input.scroll(5, 8, clicks=-2, horizontal=True)
    assert win32.sent[-1] == (2**32 - 240, 0x1000)
    win32.api.SetCursorPos.assert_called_once_with(5, 8)


def test_windows_short_write_unwinds_successful_downs(win32: SimpleNamespace) -> None:
    """A failed extended-key down releases the held modifier, not the unmoved navigation key."""
    send = win32.api.SendInput.side_effect

    def short_write(*args: object) -> int:
        send(*args)
        return 0 if win32.sent[-1] == (0x25, 0, 1) else 1

    win32.api.SendInput.side_effect = short_write
    with pytest.raises(DesktopGUIError, match="SendInput"):
        windows_input.keypress(("shift", "left"))
    assert win32.sent == [(0xA0, 0, 0), (0x25, 0, 1), (0xA0, 0, 2)]


@pytest.mark.parametrize("backend", ["x11", "win32"])
def test_drag_releases_after_motion_fails(backend: str, request: pytest.FixtureRequest) -> None:
    """Both native drags revalidate after moving and release even on failed motion."""
    native = request.getfixturevalue(backend)
    guard = Mock()
    if backend == "x11":
        native.xtst.XTestFakeMotionEvent.side_effect = [1, 0]
        with pytest.raises(DesktopGUIError, match="XTEST"):
            x11_input.drag((0, 0), (50, 10), duration=0.2, before_press=guard)
        assert [call.args[1:3] for call in native.xtst.XTestFakeButtonEvent.call_args_list] == [(1, 1), (1, 0)]
    else:
        native.api.SetCursorPos.side_effect = [1, 0]
        with pytest.raises(DesktopGUIError, match="move"):
            windows_input.drag((0, 0), (50, 10), duration=0.2, before_press=guard)
        assert native.sent == [(0, 2), (0, 4)]
    guard.assert_called_once_with()


def test_every_allowed_chord_has_a_native_mapping(
    x11: SimpleNamespace,
    win32: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise every normalized policy chord, including explicit Command refusals on X11/Win32."""
    create = Mock(side_effect=lambda _source, key, down: (key, down))
    quartz = SimpleNamespace(
        CGEventCreateKeyboardEvent=create,
        CGEventSetFlags=Mock(),
        CGEventSetIntegerValueField=Mock(),
        CGEventSetType=Mock(),
        CGEventPost=Mock(),
        kCGEventFlagsChanged=12,
        kCGHIDEventTap=0,
    )
    monkeypatch.setattr(macos_input, "_quartz", lambda: quartz)
    mods = ("shift", "ctrl", "command", "cmd")
    keys = desktop_input.DESKTOP_SAFE_KEYS | desktop_input._EDIT_KEYS | desktop_input._SELECTION_KEYS
    tested = set()
    for length in range(3):
        for raw in product(*([mods] * length), keys):
            try:
                chord = desktop_input.normalize_key_chord(list(raw))
            except ValueError:
                continue
            tested.add(chord)
            quartz.CGEventPost.reset_mock()
            macos_input.keypress(chord)
            assert quartz.CGEventPost.call_count == 2 * len(chord)
            for backend, events in [(x11_input, x11.xtst.XTestFakeKeyEvent), (windows_input, win32.api.SendInput)]:
                events.reset_mock()
                if chord[0] == "command":
                    with pytest.raises(DesktopGUIError, match="Command"):
                        backend.keypress(chord)
                    events.assert_not_called()
                else:
                    backend.keypress(chord)
                    assert events.call_count == 2 * len(chord)
    assert len(tested) == 53
