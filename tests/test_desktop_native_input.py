"""Native X11/Win32 ABI and input invariants without a graphical session."""

from __future__ import annotations

import ctypes as c
import select
import shutil
import signal
import subprocess
import sys
from itertools import product
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock, call

import pytest
from PIL import Image, ImageGrab

from mindroom.desktop import _x11_worker, macos_input, windows_input, x11_input
from mindroom.desktop import input as desktop_input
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
        c.cast(state, c.POINTER(_x11_worker._XkbState)).contents.group = 1
        return 0

    def get_keycodes(_d: int, low: object, high: object) -> None:
        c.cast(low, c.POINTER(c.c_int)).contents.value = 8
        c.cast(high, c.POINTER(c.c_int)).contents.value = 50

    library.XDisplayKeycodes.side_effect = get_keycodes
    library.XkbGetState.side_effect = get_layout
    library.KeySymToUcs4.side_effect = lambda symbol: symbol if 0 < symbol < 0x100 else 0
    library.XkbKeycodeToKeysym.side_effect = lambda _d, code, group, level: (
        ord("aA"[level]) if (code, group) == (38, 1) else 0
    )
    xtst = Mock()
    load = Mock(side_effect=[OSError, library, xtst])
    monkeypatch.setattr(_x11_worker.c, "CDLL", load)
    monkeypatch.setattr(_x11_worker.time, "sleep", lambda _delay: None)
    monkeypatch.setenv("DISPLAY", ":7")
    _x11_worker._libraries.cache_clear()
    try:
        yield SimpleNamespace(xlib=library, xtst=xtst, load=load, handle=handle)
    finally:
        _x11_worker._libraries.cache_clear()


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
            _x11_worker.type_text("a" * 32 + unmapped, before_chunk=guard)
    guard.assert_not_called()
    x11.xtst.XTestFakeKeyEvent.assert_not_called()
    assert x11.xlib.XCloseDisplay.call_args_list == [call(x11.handle)] * 2
    assert x11.xlib.XOpenDisplay.restype is c.c_void_p
    assert [call.args[0] for call in x11.load.call_args_list] == ["libX11.so.6", "libX11.so", "libXtst.so.6"]

    _x11_worker.type_text("a" * 32 + "A", before_chunk=guard)
    assert guard.call_count == 2
    inputs = [call.args for call in x11.xtst.XTestFakeKeyEvent.call_args_list]
    h = x11.handle
    assert inputs == [(h, 38, 1, 0), (h, 38, 0, 0)] * 32 + [
        (h, k, down, 0) for k, down in [(50, 1), (38, 1), (38, 0), (50, 0)]
    ]


def test_x11_resolves_legacy_and_unicode_keysyms(x11: SimpleNamespace) -> None:
    """The standard Russian layout uses Cyrillic_ya/Cyrillic_YA rather than Unicode-prefixed keysyms."""
    symbols = {(24, 0): 0x06D1, (24, 1): 0x06F1, (25, 0): 0x010010D0}
    codepoints = {0x06D1: ord("я"), 0x06F1: ord("Я"), 0x010010D0: ord("ა")}
    x11.xlib.XkbKeycodeToKeysym.side_effect = lambda _d, code, _group, level: symbols.get((code, level), 0)
    x11.xlib.KeySymToUcs4.side_effect = lambda symbol: codepoints.get(symbol, 0)

    _x11_worker.type_text("яЯა")

    assert [call.args[1:3] for call in x11.xtst.XTestFakeKeyEvent.call_args_list] == [
        (24, 1),
        (24, 0),
        (50, 1),
        (24, 1),
        (24, 0),
        (50, 0),
        (25, 1),
        (25, 0),
    ]


@pytest.mark.skipif(sys.platform != "linux" or shutil.which("Xvfb") is None, reason="requires Xvfb on Linux")
def test_x11_disconnect_during_input_leaves_caller_alive(monkeypatch: pytest.MonkeyPatch) -> None:
    """A real Xlib I/O disconnect during typing is confined to the input helper."""
    with subprocess.Popen(
        ["Xvfb", "-displayfd", "1", "-screen", "0", "320x240x24", "-nolisten", "tcp", "-noreset"],
        stdout=subprocess.PIPE,
        text=True,
    ) as server:
        try:
            assert server.stdout is not None
            assert select.select([server.stdout], [], [], 10)[0], "Xvfb did not report readiness"
            display = server.stdout.readline().strip()
            assert display.isdecimal(), "Xvfb did not assign a display"
            monkeypatch.setenv("DISPLAY", f":{display}")
            assert x11_input.screen_size() == (320, 240)

            # Refusals still propagate the original guard error from the caller, not the helper.
            interrupted = UserInterruptedError(input_sent=True)
            check = Mock(side_effect=[None, interrupted])
            with pytest.raises(UserInterruptedError) as exc:
                x11_input.click(3, 5, button="left", count=2, modifiers=("shift",), check=check)
            assert exc.value is interrupted
            assert check.call_args_list == [call((3, 5))] * 2

            chunks = 0

            def before_chunk() -> None:
                nonlocal chunks
                chunks += 1
                if chunks == 2:
                    server.terminate()
                    server.wait(timeout=10)

            with pytest.raises(DesktopGUIError, match="X11 input helper exited"):
                x11_input.type_text("a" * 33, before_chunk=before_chunk)
            assert chunks == 2
        finally:
            server.kill()
            server.wait(timeout=10)


@pytest.mark.skipif(sys.platform != "linux", reason="requires Linux X11 worker processes")
def test_x11_drag_releases_button_when_bridge_exits() -> None:
    """SIGTERM of just the bridge stops the helper's drag without leaving the button down."""
    worker = """
import os
import sys
import time
from unittest.mock import Mock
from mindroom.desktop import _x11_worker

bridge_pid = os.getppid()

def motion(_display, _screen, x, y, _delay):
    print(f'move {x} {y}', file=sys.stderr, flush=True)
    return 1

def button(_display, _number, down, _delay):
    print('down' if down else 'up', file=sys.stderr, flush=True)
    if down:
        # Do not resume the drag until the test terminates the bridge.
        deadline = time.monotonic() + 5
        while os.getppid() == bridge_pid and time.monotonic() < deadline:
            time.sleep(0.01)
    return 1

_x11_worker._libraries = lambda: (Mock(), Mock(XTestFakeMotionEvent=motion, XTestFakeButtonEvent=button))
_x11_worker._main()
"""
    bridge = """
import os
import subprocess
import sys
from mindroom.desktop import x11_input

spawn = subprocess.Popen
x11_input.subprocess.Popen = lambda _args, **kwargs: spawn([sys.executable, '-P', '-c', sys.argv[1]], **kwargs)
os.environ['DISPLAY'] = ':7'
x11_input.drag((0, 0), (100, 100), duration=0.2, before_press=lambda: None)
"""
    with subprocess.Popen(
        [sys.executable, "-P", "-c", bridge, worker],
        stderr=subprocess.PIPE,
        bufsize=0,
    ) as process:
        try:
            assert process.stderr is not None
            for expected in (b"move 0 0\n", b"down\n"):
                assert select.select([process.stderr], [], [], 10)[0]
                assert process.stderr.readline() == expected
            process.terminate()
            # The helper inherits stderr, so reading to EOF also verifies the helper exited.
            _, events = process.communicate(timeout=10)
            assert process.returncode == -signal.SIGTERM
            assert events == b"up\n"
        finally:
            process.kill()


def test_x11_rejects_missing_xtest_and_closes_display(x11: SimpleNamespace) -> None:
    """A display without XTEST cannot deliver input."""
    x11.xtst.XTestQueryExtension.return_value = 0
    with pytest.raises(DesktopGUIError, match="XTEST extension"):
        _x11_worker.move(3, 5)
    x11.xtst.XTestFakeMotionEvent.assert_not_called()
    x11.xlib.XCloseDisplay.assert_called_once_with(x11.handle)


def test_x11_click_interrupt_releases_modifiers_and_capture_never_falls_back(
    x11: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An interrupted double click releases Shift, and capture passes an explicit XCB display."""
    guard = Mock(side_effect=[None, UserInterruptedError(input_sent=True)])
    with pytest.raises(UserInterruptedError):
        _x11_worker.click(3, 5, button="middle", count=2, modifiers=("shift",), check=guard)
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
            _x11_worker.drag((0, 0), (50, 10), duration=0.2, before_press=guard)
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
            for backend, events in [(_x11_worker, x11.xtst.XTestFakeKeyEvent), (windows_input, win32.api.SendInput)]:
                events.reset_mock()
                if chord[0] == "command":
                    with pytest.raises(DesktopGUIError, match="Command"):
                        backend.keypress(chord)
                    events.assert_not_called()
                else:
                    backend.keypress(chord)
                    assert events.call_count == 2 * len(chord)
    assert len(tested) == 53
