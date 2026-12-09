"""Primary Windows screen capture and input via Pillow and user32."""

from __future__ import annotations

import ctypes as c
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import cache
from itertools import batched
from typing import TYPE_CHECKING

from mindroom.desktop.os_safety import DesktopGUIError, DesktopInputOutcomeUnknownError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from PIL.Image import Image

__all__ = ["WindowsInput"]

# Use fixed-width Win32 types even when imported on another OS. ULONG_PTR follows pointer width.
_LONG, _DWORD, _WORD, _ULONG_PTR = c.c_int32, c.c_uint32, c.c_uint16, c.c_size_t


class _Point(c.Structure):
    _fields_ = [("x", _LONG), ("y", _LONG)]
    x: int
    y: int


class _MouseInput(c.Structure):
    _fields_ = [
        ("dx", _LONG),
        ("dy", _LONG),
        ("mouseData", _DWORD),
        ("dwFlags", _DWORD),
        ("time", _DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _KeyboardInput(c.Structure):
    _fields_ = [("wVk", _WORD), ("wScan", _WORD), ("dwFlags", _DWORD), ("time", _DWORD), ("dwExtraInfo", _ULONG_PTR)]


class _HardwareInput(c.Structure):
    _fields_ = [("uMsg", _DWORD), ("wParamL", _WORD), ("wParamH", _WORD)]


class _InputData(c.Union):
    _fields_ = (("mi", _MouseInput), ("ki", _KeyboardInput), ("hi", _HardwareInput))


class _Input(c.Structure):
    _fields_ = [("type", _DWORD), ("data", _InputData)]


_KEYEVENTF_EXTENDEDKEY, _KEYEVENTF_KEYUP, _KEYEVENTF_UNICODE = 1, 2, 4
_VK_RETURN, _VK_TAB = 0x0D, 0x09
_VK = {
    "backspace": 0x08,
    "delete": 0x2E,
    "down": 0x28,
    "end": 0x23,
    "enter": _VK_RETURN,
    "esc": 0x1B,
    "escape": 0x1B,
    "home": 0x24,
    "left": 0x25,
    "pagedown": 0x22,
    "pageup": 0x21,
    "return": _VK_RETURN,
    "right": 0x27,
    "space": 0x20,
    "tab": _VK_TAB,
    "up": 0x26,
    "shift": 0xA0,
    "ctrl": 0xA2,
    "alt": 0xA4,
    **{key: ord(key.upper()) for key in "acxvzfslk"},
}
_EXTENDED = {"delete", "down", "end", "home", "left", "pagedown", "pageup", "right", "up"}
_BUTTONS = {"left": (0x0002, 0x0004), "right": (0x0008, 0x0010), "middle": (0x0020, 0x0040)}


@cache
def _user32() -> c.CDLL:
    api = c.WinDLL("user32", use_last_error=True)  # ty: ignore[missing-attribute]
    for name, (result, *arguments) in {
        "SetProcessDPIAware": (c.c_int,),
        "IsProcessDPIAware": (c.c_int,),
        "GetSystemMetrics": (c.c_int, c.c_int),
        "GetCursorPos": (c.c_int, c.POINTER(_Point)),
        "SetCursorPos": (c.c_int, c.c_int, c.c_int),
        "SendInput": (c.c_uint, c.c_uint, c.POINTER(_Input), c.c_int),
    }.items():
        function = getattr(api, name)
        function.argtypes = arguments
        function.restype = result
    if not api.SetProcessDPIAware() and not api.IsProcessDPIAware():
        msg = "Could not make Windows desktop coordinates DPI-aware."
        raise DesktopGUIError(msg)
    return api


@dataclass
class _InputSession:
    api: c.CDLL
    sent: bool = False

    def send(self, event: _Input) -> None:
        if self.api.SendInput(1, c.byref(event), c.sizeof(event)) != 1:
            msg = "Windows SendInput did not deliver the input event (Windows may block input to elevated apps)."
            error = DesktopInputOutcomeUnknownError if self.sent else DesktopGUIError
            raise error(msg)
        self.sent = True

    def move(self, x: int, y: int) -> None:
        if not self.api.SetCursorPos(x, y):
            msg = "Could not move the Windows cursor."
            error = DesktopInputOutcomeUnknownError if self.sent else DesktopGUIError
            raise error(msg)
        self.sent = True


def _mouse(session: _InputSession, flags: int, data: int = 0) -> None:
    session.send(_Input(0, _InputData(mi=_MouseInput(0, 0, data, flags, 0, 0))))


@contextmanager
def _button(session: _InputSession, button: str) -> Iterator[None]:
    down, up = _BUTTONS[button]
    _mouse(session, down)
    try:
        yield
    finally:
        _mouse(session, up)


def _key(session: _InputSession, vk: int, scan: int, flags: int) -> None:
    session.send(_Input(1, _InputData(ki=_KeyboardInput(vk, scan, flags, 0, 0))))


def _chord(keys: Sequence[str]) -> list[tuple[int, int, int]]:
    plan = []
    for key in keys:
        if key in {"cmd", "command"}:
            msg = "Command is not supported on Windows; use Ctrl for editing shortcuts."
            raise DesktopGUIError(msg)
        if key not in _VK:
            msg = f"Unsupported Windows key: {key!r}."
            raise DesktopGUIError(msg)
        plan.append((_VK[key], 0, _KEYEVENTF_EXTENDEDKEY if key in _EXTENDED else 0))
    return plan


@contextmanager
def _keys(session: _InputSession, keys: Sequence[tuple[int, int, int]]) -> Iterator[None]:
    with ExitStack() as held:
        for vk, scan, flags in keys:
            _key(session, vk, scan, flags)
            held.callback(_key, session, vk, scan, flags | _KEYEVENTF_KEYUP)
        yield


class WindowsInput:
    """Primary-screen capture and input for Windows."""

    def screen_size(self) -> tuple[int, int]:
        """Return primary-screen dimensions in pixels."""
        api = _user32()
        return api.GetSystemMetrics(0), api.GetSystemMetrics(1)

    def cursor_position(self) -> tuple[int, int]:
        """Return the cursor's desktop position in pixels."""
        point = _Point()
        if not _user32().GetCursorPos(c.byref(point)):
            msg = "Could not read the Windows cursor position."
            raise DesktopGUIError(msg)
        return point.x, point.y

    def move(self, x: int, y: int) -> None:
        """Move the Windows cursor in screen coordinates."""
        _InputSession(_user32()).move(x, y)

    def click(
        self,
        x: int,
        y: int,
        *,
        button: str,
        count: int,
        modifiers: Sequence[str] = (),
        check: Callable[[tuple[int, int]], None] | None = None,
    ) -> None:
        """Click with optional modifiers, releasing only successfully pressed keys and buttons."""
        chord = _chord(modifiers)
        session = _InputSession(_user32())
        if check is not None:
            check((x, y))
        session.move(x, y)
        with _keys(session, chord):
            for index in range(count):
                if index:
                    time.sleep(0.1)
                    if check is not None:
                        check((x, y))
                    session.move(x, y)
                with _button(session, button):
                    pass

    def drag(
        self,
        start: tuple[int, int],
        end: tuple[int, int],
        *,
        duration: float,
        before_press: Callable[[], object],
    ) -> None:
        """Move to the start, revalidate, then drag with a guaranteed button release attempt."""
        session = _InputSession(_user32())
        session.move(*start)
        before_press()
        with _button(session, "left"):
            for step in range(1, 21):
                time.sleep(duration / 20)
                session.move(*(round(a + (b - a) * step / 20) for a, b in zip(start, end, strict=True)))

    def scroll(self, x: int, y: int, *, clicks: int, horizontal: bool) -> None:
        """Scroll via the vertical or horizontal Win32 wheel event."""
        session = _InputSession(_user32())
        session.move(x, y)
        _mouse(session, 0x1000 if horizontal else 0x0800, _DWORD(clicks * 120).value)

    def keypress(self, keys: Sequence[str], *, before_deliver: Callable[[], None] | None = None) -> None:
        """Resolve a normalized chord before sending any key-downs."""
        chord = _chord(keys)
        session = _InputSession(_user32())
        if before_deliver is not None:
            before_deliver()
        with _keys(session, chord):
            pass

    def type_text(self, text: str, *, before_chunk: Callable[[], None] | None = None) -> None:
        """Type UTF-16-LE using Unicode packet keys, preserving native Enter and Tab behavior."""
        try:
            codepoints = [(ch, ch.encode("utf-16-le")) for ch in text]
        except UnicodeEncodeError as exc:
            msg = "Windows desktop typing requires valid Unicode text."
            raise DesktopGUIError(msg) from exc
        session = _InputSession(_user32())
        for chunk in batched(codepoints, 32, strict=False):
            if before_chunk is not None:
                before_chunk()
            for ch, raw in chunk:
                if ch in "\n\t":
                    keys = [(_VK_RETURN if ch == "\n" else _VK_TAB, 0, 0)]
                else:
                    keys = [
                        (0, int.from_bytes(u16, "little"), _KEYEVENTF_UNICODE) for u16 in batched(raw, 2, strict=True)
                    ]
                for key in keys:
                    with _keys(session, [key]):
                        pass
                time.sleep(0.01)

    def capture(self) -> Image:
        """Capture only the primary display, using DPI-aware screen coordinates."""
        from PIL import ImageGrab  # noqa: PLC0415

        _user32()
        try:
            return ImageGrab.grab(all_screens=False)
        except OSError as exc:
            msg = "Could not capture the Windows primary screen."
            raise DesktopGUIError(msg) from exc
