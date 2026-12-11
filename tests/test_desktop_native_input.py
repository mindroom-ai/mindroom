"""Native X11/Win32 ABI and input invariants without a graphical session."""

from __future__ import annotations

import ctypes as c
import errno
import os
import selectors
import shutil
import signal
import subprocess
import sys
import time
from contextlib import contextmanager, suppress
from itertools import product
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock, call

import pytest
from PIL import Image, ImageGrab

from mindroom.desktop import _x11_worker, macos_input, windows_input
from mindroom.desktop import input as desktop_input
from mindroom.desktop.os_safety import DesktopGUIError, DesktopInputOutcomeUnknownError, UserInterruptedError
from mindroom.desktop.windows_input import WindowsInput
from mindroom.desktop.x11_input import X11Input
from tests.process_helpers import ensure_high_fd_headroom

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path
    from typing import IO


# Half of pytest's --timeout 60 (pyproject.toml), leaving time for the test and cleanup.
_XVFB_READY_TIMEOUT_SECONDS = 30.0


@pytest.fixture
def x11(monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    """Expose the native functions while exercising real X11 session setup and event ordering."""
    handle = 0x123456789
    library = Mock()
    library.XOpenDisplay.return_value = handle
    library.XDefaultScreen.return_value = 0
    names = {
        name.encode(): ord(name) if len(name) == 1 else 0xFF00 + index
        for index, name in enumerate(dict.fromkeys(_x11_worker._KEY_NAMES.values()))
    }
    symbols = {38: ord("a"), 50: names[b"Shift_L"]}
    symbols.update(enumerate(sorted(set(names.values()) - set(symbols.values())), 51))
    library.XStringToKeysym.side_effect = names.get
    masks = {names[b"Shift_L"]: 1, names[b"Control_L"]: 4, names[b"Alt_L"]: 8}
    library.XkbKeysymToModifiers.side_effect = lambda _d, symbol: masks.get(symbol, 0)

    def get_layout(_d: int, _device: int, state: object) -> int:
        c.cast(state, c.POINTER(_x11_worker._XkbState)).contents.group = 1
        return 0

    def get_keycodes(_d: int, low: object, high: object) -> None:
        c.cast(low, c.POINTER(c.c_int)).contents.value = 8
        c.cast(high, c.POINTER(c.c_int)).contents.value = max(symbols)

    def lookup(_d: int, code: int, state: int, _mods: object, result: object) -> int:
        assert state >> 13 == 1
        symbol = symbols.get(code, 0)
        if state & 1 and ord("a") <= symbol <= ord("z"):
            symbol -= 32
        c.cast(result, c.POINTER(c.c_ulong)).contents.value = symbol
        return int(bool(symbol))

    library.XDisplayKeycodes.side_effect = get_keycodes
    library.XkbGetState.side_effect = get_layout
    library.KeySymToUcs4.side_effect = lambda symbol: symbol if 0 < symbol < 0x100 else 0
    library.XkbLookupKeySym.side_effect = lookup
    xtst = Mock()
    load = Mock(side_effect=[OSError, library, xtst])
    monkeypatch.setattr(c, "CDLL", load)
    monkeypatch.setattr(time, "sleep", lambda _delay: None)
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
    monkeypatch.setattr(c, "WinDLL", load, raising=False)
    monkeypatch.setattr(time, "sleep", lambda _delay: None)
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
            _x11_worker._type_text("a" * 32 + unmapped, before_chunk=guard)
    guard.assert_not_called()
    x11.xtst.XTestFakeKeyEvent.assert_not_called()
    assert x11.xlib.XCloseDisplay.call_args_list == [call(x11.handle)] * 2
    assert x11.xlib.XOpenDisplay.restype is c.c_void_p
    assert [call.args[0] for call in x11.load.call_args_list] == ["libX11.so.6", "libX11.so", "libXtst.so.6"]

    _x11_worker._type_text("a" * 32 + "A", before_chunk=guard)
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
    lookup = x11.xlib.XkbLookupKeySym.side_effect

    def lookup_non_ascii(d: int, code: int, state: int, mods: object, result: object) -> int:
        if symbol := symbols.get((code, state & 1)):
            c.cast(result, c.POINTER(c.c_ulong)).contents.value = symbol
            return 1
        return lookup(d, code, state, mods, result)

    x11.xlib.XkbLookupKeySym.side_effect = lookup_non_ascii
    x11.xlib.KeySymToUcs4.side_effect = lambda symbol: codepoints.get(symbol, 0)

    _x11_worker._type_text("яЯა")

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


def test_x11_chord_fallback_does_not_send_an_unrelated_ascii_letter(x11: SimpleNamespace) -> None:
    """An inactive group's Ctrl+A is not safe if the key sends Ctrl+Q in the active group."""
    lookup = x11.xlib.XkbLookupKeySym.side_effect

    def lookup_remapped(d: int, code: int, state: int, mods: object, result: object) -> int:
        if code == 38:
            c.cast(result, c.POINTER(c.c_ulong)).contents.value = ord("q" if state >> 13 == 1 else "a")
            return 1
        return lookup(d, code, (1 << 13) | (state & 0xFF), mods, result)

    x11.xlib.XkbLookupKeySym.side_effect = lookup_remapped
    guard = Mock()
    with pytest.raises(DesktopGUIError, match="cannot deliver the requested chord"):
        _x11_worker._keypress(("ctrl", "a"), before_deliver=guard)
    guard.assert_not_called()
    x11.xtst.XTestFakeKeyEvent.assert_not_called()


def test_x11_chord_rejects_a_modifier_that_switches_groups(x11: SimpleNamespace) -> None:
    """Left Shift under planned Ctrl resolves to ISO_Next_Group, not Shift_L."""
    lookup = x11.xlib.XkbLookupKeySym.side_effect
    masks = x11.xlib.XkbKeysymToModifiers.side_effect
    next_group = 0xFE08

    def lookup_shift(d: int, code: int, state: int, mods: object, result: object) -> int:
        if code == 50 and state & 4:
            c.cast(result, c.POINTER(c.c_ulong)).contents.value = next_group
            return 1
        return lookup(d, code, state, mods, result)

    x11.xlib.XkbLookupKeySym.side_effect = lookup_shift
    x11.xlib.XkbKeysymToModifiers.side_effect = lambda d, symbol: 5 if symbol == next_group else masks(d, symbol)

    with pytest.raises(DesktopGUIError, match="does not map modifier 'shift'"):
        _x11_worker._keypress(("ctrl", "shift", "z"))
    x11.xtst.XTestFakeKeyEvent.assert_not_called()


@pytest.mark.parametrize("key", ["x", "c"])
def test_x11_chord_fallback_checks_every_group(
    x11: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    key: str,
) -> None:
    """With Russian active, both US variants must agree on a Latin shortcut."""
    ctrl = x11.xlib.XStringToKeysym(b"Control_L")
    # US QWERTY, US Dvorak, Russian, and a fourth group with a non-character keysym (F1).
    keysyms = {
        37: (ctrl,) * 4,
        38: (ord("a"), ord("a"), 0x06C6, 0),
        53: (ord("x"), ord("q"), 0x06DE, 0),
        54: (ord("c"), ord("c"), 0x06D3, 0xFFBE),
        56: (ord("b"), ord("x"), 0x06C9, 0),
    }
    codepoints = {0x06C6: 0x0444, 0x06DE: 0x0447, 0x06D3: 0x0441, 0x06C9: 0x0438}
    x11.xlib.KeySymToUcs4.side_effect = lambda symbol: codepoints.get(symbol, symbol if symbol < 0x100 else 0)
    with _x11_worker._display() as d:
        monkeypatch.setattr(d, "_keyboard", lambda: (range(37, 57), 2 << 13))
        monkeypatch.setattr(d, "_lookup", lambda code, state: keysyms.get(code, (0,) * 4)[state >> 13])
        assert d.chord(("ctrl", "a")) == [37, 38]
        with pytest.raises(DesktopGUIError, match="cannot deliver the requested chord"):
            d.chord(("ctrl", key))


def test_x11_chord_fallback_prefers_earliest_matching_group(
    x11: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If two keys qualify, the earliest matching group wins over the lowest keycode."""
    ctrl = x11.xlib.XStringToKeysym(b"Control_L")
    keysyms = {37: (ctrl,) * 4, 38: (ord("ф"), ord("a"), ord("ф"), 0), 39: (ord("a"), ord("э"), ord("э"), 0)}
    x11.xlib.KeySymToUcs4.side_effect = lambda symbol: symbol
    with _x11_worker._display() as d:
        monkeypatch.setattr(d, "_keyboard", lambda: (range(37, 40), 2 << 13))
        monkeypatch.setattr(d, "_lookup", lambda code, state: keysyms[code][state >> 13])
        assert d.chord(("ctrl", "a")) == [37, 39]


def _wait_until_readable(stream: IO[str] | IO[bytes], *, timeout: float) -> bool:
    """Wait for pipe readability without select()'s descriptor limit."""
    with selectors.DefaultSelector() as selector:
        selector.register(stream, selectors.EVENT_READ)
        return bool(selector.select(timeout))


def test_wait_until_readable_handles_high_fd_pipe(request: pytest.FixtureRequest) -> None:
    """An empty high-fd pipe times out, then becomes readable when data is written."""
    fcntl = pytest.importorskip("fcntl")
    resource = pytest.importorskip("resource")
    min_fd = 1024  # FD_SETSIZE on Linux and macOS.
    ensure_high_fd_headroom(request, resource, min_fd)

    read_fd, write_fd = os.pipe()
    try:
        try:
            high_fd = fcntl.fcntl(read_fd, fcntl.F_DUPFD_CLOEXEC, min_fd)
        except OSError as exc:
            if exc.errno in {errno.EMFILE, errno.EINVAL}:
                pytest.skip("No free file descriptor >= FD_SETSIZE")
            raise
        finally:
            os.close(read_fd)
        with os.fdopen(high_fd, "rb") as high_reader:
            assert high_reader.fileno() >= min_fd
            assert not _wait_until_readable(high_reader, timeout=0)
            os.write(write_fd, b"x")
            assert _wait_until_readable(high_reader, timeout=1)
            assert high_reader.read(1) == b"x"
    finally:
        os.close(write_fd)


@contextmanager
def _run_xvfb(
    command: list[str],
    stderr_path: Path,
    *,
    ready_timeout: float = _XVFB_READY_TIMEOUT_SECONDS,
    stop_timeout: float = 5.0,
) -> Iterator[tuple[subprocess.Popen[str], str]]:
    with (
        stderr_path.open("wb") as stderr,
        subprocess.Popen(command, stdout=subprocess.PIPE, stderr=stderr, encoding="ascii", errors="replace") as server,
    ):
        try:
            assert server.stdout is not None
            # Xvfb writes the full line to -displayfd in one write.
            line = server.stdout.readline() if _wait_until_readable(server.stdout, timeout=ready_timeout) else None
            number = line.strip() if line is not None else ""
            if not number.isdecimal():
                if line is not None and not line.endswith("\n") and server.poll() is None:
                    # EOF can arrive just before the server exits.
                    with suppress(subprocess.TimeoutExpired):
                        server.wait(timeout=1.0)
                reason = "Xvfb did not report readiness" if line is None else "Xvfb did not assign a display"
                diagnostics = stderr_path.read_text(encoding="utf-8", errors="replace")
                msg = f"{reason} (returncode={server.poll()}):\n{diagnostics}"
                raise AssertionError(msg)
            yield server, f":{number}"
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=stop_timeout)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait(timeout=stop_timeout)


@pytest.mark.skipif(sys.platform != "linux", reason="requires Linux pipe selection")
def test_xvfb_readiness_failure_reports_exit_and_stderr(tmp_path: Path) -> None:
    """An early exit before reporting a display includes the server diagnostics."""
    script = "import os, sys; print('startup failed', file=sys.stderr, flush=True); os.close(1); sys.exit(7)"
    with (
        pytest.raises(AssertionError, match="returncode=7") as error,
        _run_xvfb([sys.executable, "-c", script], tmp_path / "xvfb.stderr"),
    ):
        pytest.fail("unexpected display")
    assert "startup failed" in str(error.value)


@pytest.mark.skipif(sys.platform != "linux", reason="requires Linux pipe selection and signals")
@pytest.mark.parametrize("ignore_sigterm", [False, True], ids=["graceful", "sigkill-fallback"])
def test_xvfb_teardown_tries_sigterm_first(tmp_path: Path, ignore_sigterm: bool) -> None:
    """Only a server that keeps running after SIGTERM needs SIGKILL."""
    script = f"""
import signal, sys

signal.signal(signal.SIGTERM, signal.SIG_DFL)
# Block before reporting readiness so sigwait can consume a SIGTERM that
# arrives immediately afterward, instead of losing the wakeup in signal.pause().
signal.pthread_sigmask(signal.SIG_BLOCK, {{signal.SIGTERM}})
print(123, flush=True)
while True:
    signal.sigwait({{signal.SIGTERM}})
    print('received SIGTERM', file=sys.stderr, flush=True)
    if not {ignore_sigterm!r}:
        sys.exit(0)
"""
    stderr_path = tmp_path / "xvfb.stderr"
    with _run_xvfb([sys.executable, "-c", script], stderr_path, stop_timeout=2.0) as (server, display):
        assert display == ":123"
    assert server.returncode == (-signal.SIGKILL if ignore_sigterm else 0)
    assert "received SIGTERM" in stderr_path.read_text(encoding="utf-8")


@pytest.fixture
def xvfb(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> Iterator[tuple[subprocess.Popen[str], str]]:
    """Supply a disposable display that is never connected to the user's desktop."""
    if sys.platform != "linux" or shutil.which("Xvfb") is None:
        pytest.skip("requires Xvfb on Linux")
    extra_args = getattr(request, "param", ())
    command = [
        "Xvfb",
        "-displayfd",
        "1",
        "-screen",
        "0",
        "320x240x24",
        "-nolisten",
        "tcp",
        "-noreset",
        "-extension",
        "GLX",
        *extra_args,
    ]
    with _run_xvfb(command, tmp_path / "xvfb.stderr") as (server, display):
        monkeypatch.setenv("DISPLAY", display)
        yield server, display


def _load_x11_keymap(display: str, symbols: str) -> None:
    if shutil.which("xkbcomp") is None:
        pytest.skip("requires xkbcomp")
    keymap = """xkb_keymap {
        xkb_keycodes { include "evdev+aliases(qwerty)" };
        xkb_types { include "complete" };
        xkb_compatibility { include "complete" };
        xkb_symbols { CUSTOM_SYMBOLS };
        xkb_geometry { include "pc(pc105)" };
    };""".replace("CUSTOM_SYMBOLS", symbols)
    root = os.getenv("XKB_CONFIG_ROOT", "/usr/share/X11/xkb")
    subprocess.run(["xkbcomp", "-w", "0", f"-I{root}", "-", display], input=keymap, text=True, check=True, timeout=10)


@pytest.mark.parametrize("shifted_meta", [False, True], ids=["standard-us", "shifted-meta"])
def test_x11_shift_alt_click(xvfb: tuple[subprocess.Popen[str], str], shifted_meta: bool) -> None:
    """Shift may select Meta_L on the Alt key without changing its modifier mask."""
    _, display = xvfb
    if shifted_meta:
        _load_x11_keymap(
            display,
            'key <LALT> { type="TWO_LEVEL", [Alt_L, Meta_L] };'
            "key <LFSH> { [Shift_L] }; modifier_map Mod1 { <LALT> }; modifier_map Shift { <LFSH> };",
        )
    else:
        _load_x11_keymap(display, 'include "pc+us+inet(evdev)"')
    backend = X11Input()
    backend.click(3, 5, button="left", count=1, modifiers=("shift", "alt"))
    assert backend.cursor_position() == (3, 5)


@pytest.mark.usefixtures("xvfb")
@pytest.mark.parametrize("xvfb", [("-extension", "XTEST")], indirect=True, ids=["no-xtest"])
def test_x11_observes_display_with_xtest_disabled() -> None:
    """Observation still works on a server that rejects input before moving the cursor."""
    backend = X11Input()
    assert backend.screen_size() == (320, 240)
    x, y = backend.cursor_position()
    assert 0 <= x < 320
    assert 0 <= y < 240
    with pytest.raises(DesktopGUIError, match="XTEST extension") as error:
        backend.move(3, 5)
    assert type(error.value) is DesktopGUIError
    assert backend.cursor_position() == (x, y)


@pytest.mark.usefixtures("xvfb")
def test_x11_ctrl_shift_shortcut_does_not_switch_groups() -> None:
    """Reject Ctrl+Shift+Z on layouts that bind Ctrl+Shift to a group toggle."""
    if shutil.which("setxkbmap") is None:
        pytest.skip("requires setxkbmap")
    subprocess.run(["setxkbmap", "-layout", "us,ru", "-option", "grp:ctrl_shift_toggle"], check=True, timeout=10)
    with _x11_worker._display() as d:
        assert d._keyboard()[1] >> 13 == 0
        with pytest.raises(DesktopGUIError, match="does not map modifier 'shift'"):
            X11Input().keypress(("ctrl", "shift", "z"))
        assert d._keyboard()[1] >> 13 == 0


@pytest.mark.usefixtures("xvfb")
@pytest.mark.parametrize("sent", [False, True], ids=["preflight", "after-input"])
def test_x11_async_protocol_error_reports_delivery_status(sent: bool) -> None:
    """A queued BadWindow is surfaced even when no synchronous Xlib call detects it."""
    expected = DesktopInputOutcomeUnknownError if sent else DesktopGUIError

    def queue_error() -> None:
        with _x11_worker._display() as d:
            if sent:
                d.move(3, 5)
            destroy = d.x11.XDestroyWindow
            destroy.argtypes = [c.c_void_p, c.c_ulong]
            destroy.restype = c.c_int
            destroy(d.handle, 0)  # Queue a request against the invalid window ID None.

    with pytest.raises(expected, match="X11 server rejected") as error:
        queue_error()
    assert type(error.value) is expected
    assert _x11_worker._screen_size() == (320, 240)  # The next connection starts with a clean error flag.


def test_x11_disconnect_during_input_leaves_caller_alive(xvfb: tuple[subprocess.Popen[str], str]) -> None:
    """A real Xlib I/O disconnect during typing reports unknown without killing the caller."""
    server, _ = xvfb
    backend = X11Input()
    assert backend.screen_size() == (320, 240)

    interrupted = UserInterruptedError(input_sent=True)
    check = Mock(side_effect=[None, interrupted])
    with pytest.raises(UserInterruptedError) as exc:
        backend.click(3, 5, button="left", count=2, modifiers=("shift",), check=check)
    assert exc.value is interrupted
    assert check.call_args_list == [call((3, 5))] * 2

    with pytest.raises(DesktopGUIError, match="active X11 keyboard layout") as preflight:
        backend.type_text("a😀")
    assert type(preflight.value) is DesktopGUIError

    chunks = 0

    def before_chunk() -> None:
        nonlocal chunks
        chunks += 1
        if chunks == 2:
            server.terminate()
            server.wait(timeout=10)

    with pytest.raises(DesktopInputOutcomeUnknownError, match="X11 input helper exited"):
        backend.type_text("a" * 33, before_chunk=before_chunk)
    assert chunks == 2


def _lock_x11_group(group: int) -> None:
    with _x11_worker._display() as d:
        lock = d.x11.XkbLockGroup
        lock.argtypes = [c.c_void_p, c.c_uint, c.c_uint]
        lock.restype = c.c_int
        assert lock(d.handle, _x11_worker._XKB_USE_CORE_KBD, group)
        assert d._keyboard()[1] >> 13 == group  # Synchronous read after locking the group.


@pytest.mark.parametrize("second_layout", ["us(dvorak)", "ru"])
def test_x11_chords_prefer_active_layout_and_typing_never_falls_back(
    xvfb: tuple[subprocess.Popen[str], str],
    monkeypatch: pytest.MonkeyPatch,
    second_layout: str,
) -> None:
    """Dvorak shortcuts use their active mapping; Russian shortcuts use Latin accelerator keycodes."""
    _, display = xvfb
    _load_x11_keymap(display, f'include "pc+us+{second_layout}:2+inet(evdev)"')
    _lock_x11_group(1)

    downs: list[tuple[int, int, int]] = []
    post = _x11_worker._Display._post

    def capture_down(d: _x11_worker._Display, operation: Callable[..., int], code: int, down: int) -> None:
        if down:
            _, state = d._keyboard()  # Read what earlier modifier downs actually did on the server.
            assert state >> 13 == 1, "the active group must not change while sending input"
            downs.append((d._lookup(code, state), state & 0xFF, d._lookup(code, state & 0xFF)))
        post(d, operation, code, down)

    monkeypatch.setattr(_x11_worker._Display, "_post", capture_down)
    if second_layout == "ru":
        _x11_worker._keypress(("ctrl", "a"))
        assert downs[-1] == (0x06C6, 4, ord("a"))  # Cyrillic_ef on the US A key.
        downs.clear()
        with pytest.raises(DesktopGUIError, match="active X11 keyboard layout"):
            _x11_worker._type_text("фa")
        assert downs == []
        _x11_worker._type_text("ф")
        assert downs == [(0x06C6, 0, ord("a"))]
    else:
        _x11_worker._keypress(("ctrl", "x"))
        assert downs[-1] == (ord("x"), 4, ord("b"))  # US QWERTY B is X in Dvorak.
        downs.clear()
        _x11_worker._type_text("a 1A")
        assert [entry[:2] for entry in downs] == [
            (ord("a"), 0),
            (ord(" "), 0),
            (ord("1"), 0),
            (0xFFE1, 0),
            (ord("A"), 1),
        ]


def test_x11_chords_reject_conflicting_latin_layouts(xvfb: tuple[subprocess.Popen[str], str]) -> None:
    """With Russian active, QWERTY and Dvorak disagree on X but agree on A."""
    if shutil.which("setxkbmap") is None:
        pytest.skip("requires setxkbmap")
    _, display = xvfb
    subprocess.run(
        ["setxkbmap", "-display", display, "-layout", "us,us,ru", "-variant", ",dvorak,"],
        check=True,
        timeout=10,
    )
    _lock_x11_group(2)

    backend = X11Input()
    with pytest.raises(DesktopGUIError, match="cannot deliver the requested chord"):
        backend.keypress(("ctrl", "x"))
    backend.keypress(("ctrl", "a"))


@pytest.mark.usefixtures("xvfb")
def test_x11_drag_releases_button_on_process_group_hangup() -> None:
    """A terminal-style group hangup kills the bridge but not the worker's release cleanup."""
    bridge = """
from mindroom.desktop.x11_input import X11Input
X11Input().drag((5, 5), (200, 200), duration=5, before_press=lambda: None)
"""
    button1_mask = 1 << 8
    with _x11_worker._display() as d:
        root = d.x11.XRootWindow(d.handle, d.screen)
        x, y, mask = c.c_int(), c.c_int(), c.c_uint()

        def buttons() -> int:
            assert d.x11.XQueryPointer(
                d.handle,
                root,
                c.byref(c.c_ulong()),
                c.byref(c.c_ulong()),
                c.byref(x),
                c.byref(y),
                c.byref(c.c_int()),
                c.byref(c.c_int()),
                c.byref(mask),
            )
            return mask.value

        with subprocess.Popen(
            [sys.executable, "-P", "-c", bridge],
            stderr=subprocess.PIPE,
            start_new_session=True,
        ) as p:
            try:
                deadline = time.monotonic() + 10
                while not buttons() & button1_mask:
                    assert p.poll() is None, "bridge exited before pressing button 1"
                    assert time.monotonic() < deadline, "drag did not press button 1"
                    time.sleep(0.01)
                os.killpg(p.pid, signal.SIGHUP)
                # The detached helper inherits stderr; EOF also waits for the helper's cleanup.
                _, stderr = p.communicate(timeout=10)
                assert p.returncode == -signal.SIGHUP, stderr
                assert not buttons() & button1_mask
                assert (x.value, y.value) != (200, 200)
            finally:
                p.kill()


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

_x11_worker._libraries = lambda *, require_xtest: (Mock(), Mock(XTestFakeMotionEvent=motion, XTestFakeButtonEvent=button))
_x11_worker._main()
"""
    bridge = """
import os
import subprocess
import sys
from mindroom.desktop.x11_input import X11Input

spawn = subprocess.Popen
subprocess.Popen = lambda _args, **kwargs: spawn([sys.executable, '-P', '-c', sys.argv[1]], **kwargs)
os.environ['DISPLAY'] = ':7'
X11Input().drag((0, 0), (100, 100), duration=0.2, before_press=lambda: None)
"""
    with subprocess.Popen(
        [sys.executable, "-P", "-c", bridge, worker],
        stderr=subprocess.PIPE,
        bufsize=0,
    ) as process:
        try:
            assert process.stderr is not None
            for expected in (b"move 0 0\n", b"down\n"):
                assert _wait_until_readable(process.stderr, timeout=10)
                assert process.stderr.readline() == expected
            process.terminate()
            # The helper inherits stderr, so reading to EOF also verifies the helper exited.
            _, events = process.communicate(timeout=10)
            assert process.returncode == -signal.SIGTERM
            assert events == b"up\n"
        finally:
            process.kill()


@pytest.mark.parametrize("has_xtst", [False, True], ids=["missing-library", "missing-extension"])
def test_x11_observation_does_not_load_xtest(x11: SimpleNamespace, has_xtst: bool) -> None:
    """A working Xlib connection is sufficient to read screen and cursor geometry."""
    if not has_xtst:
        x11.load.side_effect = [OSError, x11.xlib, OSError, OSError]
    x11.xtst.XTestQueryExtension.return_value = 0
    x11.xlib.XDisplayWidth.return_value = 320
    x11.xlib.XDisplayHeight.return_value = 240
    x11.xlib.XRootWindow.return_value = 1
    x11.xlib.XQueryPointer.return_value = 1

    assert _x11_worker._screen_size() == (320, 240)
    assert _x11_worker._cursor_position() == (0, 0)
    assert x11.load.call_args_list == [call("libX11.so.6"), call("libX11.so")]
    x11.xtst.XTestQueryExtension.assert_not_called()


def test_x11_rejects_missing_xtest_and_closes_display(x11: SimpleNamespace) -> None:
    """A display without XTEST cannot deliver input."""
    x11.xtst.XTestQueryExtension.return_value = 0
    with pytest.raises(DesktopGUIError, match="XTEST extension"):
        _x11_worker._move(3, 5)
    x11.xtst.XTestFakeMotionEvent.assert_not_called()
    x11.xlib.XCloseDisplay.assert_called_once_with(x11.handle)


def test_x11_click_interrupt_releases_modifiers_and_capture_never_falls_back(
    x11: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An interrupted double click releases Shift, and capture passes an explicit XCB display."""
    guard = Mock(side_effect=[None, UserInterruptedError(input_sent=True)])
    with pytest.raises(UserInterruptedError):
        _x11_worker._click(3, 5, button="middle", count=2, modifiers=("shift",), check=guard)
    assert [call.args[1:3] for call in x11.xtst.XTestFakeButtonEvent.call_args_list] == [(2, 1), (2, 0)]
    assert [call.args[1:3] for call in x11.xtst.XTestFakeKeyEvent.call_args_list] == [(50, 1), (50, 0)]
    assert x11.xlib.mock_calls[-2:] == [call.XFlush(x11.handle), call.XCloseDisplay(x11.handle)]

    backend = X11Input()
    grab = Mock()
    monkeypatch.setattr(ImageGrab, "grab", grab)
    monkeypatch.setattr(Image.core, "HAVE_XCB", False, raising=False)
    with pytest.raises(DesktopGUIError, match="XCB"):
        backend.capture()
    grab.assert_not_called()
    monkeypatch.setattr(Image.core, "HAVE_XCB", True, raising=False)
    assert backend.capture() is grab.return_value
    grab.assert_called_once_with(xdisplay=":7")


def test_windows_dpi_capture_unicode_and_wheel(win32: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercises DPI ordering, the primary capture flag, surrogate pairs, native Enter/Tab, and signed wheel data."""
    backend = WindowsInput()
    grab = Mock()
    monkeypatch.setattr(ImageGrab, "grab", grab)
    assert backend.screen_size() == (1920, 1080)
    assert backend.capture() is grab.return_value
    grab.assert_called_once_with(all_screens=False)
    win32.load.assert_called_once_with("user32", use_last_error=True)
    win32.api.SetProcessDPIAware.assert_called_once_with()
    assert win32.api.mock_calls[0][0] == "SetProcessDPIAware"

    guard = Mock()
    backend.type_text("a" * 31 + "😀\n\t", before_chunk=guard)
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
    backend.scroll(5, 8, clicks=-2, horizontal=True)
    assert win32.sent[-1] == (2**32 - 240, 0x1000)
    win32.api.SetCursorPos.assert_called_once_with(5, 8)


def test_windows_short_write_unwinds_successful_downs(win32: SimpleNamespace) -> None:
    """A failed extended-key down releases the held modifier, not the unmoved navigation key."""
    send = win32.api.SendInput.side_effect

    def short_write(*args: object) -> int:
        send(*args)
        return 0 if win32.sent[-1] == (0x25, 0, 1) else 1

    win32.api.SendInput.side_effect = short_write
    with pytest.raises(DesktopInputOutcomeUnknownError, match="SendInput"):
        WindowsInput().keypress(("shift", "left"))
    assert win32.sent == [(0xA0, 0, 0), (0x25, 0, 1), (0xA0, 0, 2)]


@pytest.mark.parametrize("backend", ["x11", "win32"])
def test_drag_releases_after_motion_fails(backend: str, request: pytest.FixtureRequest) -> None:
    """Both native drags revalidate after moving and release even on failed motion."""
    native = request.getfixturevalue(backend)
    guard = Mock()
    if backend == "x11":
        native.xtst.XTestFakeMotionEvent.side_effect = [1, 0]
        with pytest.raises(DesktopGUIError, match="XTEST"):
            _x11_worker._drag((0, 0), (50, 10), duration=0.2, before_press=guard)
        assert [call.args[1:3] for call in native.xtst.XTestFakeButtonEvent.call_args_list] == [(1, 1), (1, 0)]
    else:
        native.api.SetCursorPos.side_effect = [1, 0]
        with pytest.raises(DesktopGUIError, match="move"):
            WindowsInput().drag((0, 0), (50, 10), duration=0.2, before_press=guard)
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
    deliveries = [(_x11_worker._keypress, x11.xtst.XTestFakeKeyEvent), (WindowsInput().keypress, win32.api.SendInput)]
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
            for keypress, events in deliveries:
                events.reset_mock()
                if chord[0] == "command":
                    with pytest.raises(DesktopGUIError, match="Command"):
                        keypress(chord)
                    events.assert_not_called()
                else:
                    keypress(chord)
                    assert events.call_count == 2 * len(chord)
    assert len(tested) == 53
