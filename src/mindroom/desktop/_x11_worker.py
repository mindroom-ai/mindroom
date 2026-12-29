"""Short-lived Xlib/XTEST worker: Xlib may exit the process on transport loss."""

from __future__ import annotations

import ctypes as c
import json
import select
import sys
import time
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from functools import cache
from itertools import batched
from typing import TYPE_CHECKING

from mindroom.desktop.os_safety import DesktopGUIError, DesktopInputOutcomeUnknownError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

__all__ = []

_KEY_NAMES = {
    "backspace": "BackSpace",
    "delete": "Delete",
    "down": "Down",
    "end": "End",
    "enter": "Return",
    "esc": "Escape",
    "escape": "Escape",
    "home": "Home",
    "left": "Left",
    "pagedown": "Next",
    "pageup": "Prior",
    "return": "Return",
    "right": "Right",
    "space": "space",
    "tab": "Tab",
    "up": "Up",
    "shift": "Shift_L",
    "ctrl": "Control_L",
    "alt": "Alt_L",
    **{key: key for key in "acxvzfslk"},
}
_BUTTONS = {"left": 1, "middle": 2, "right": 3}
_TEXT_KEYSYMS = {0xFF0D: ord("\n"), 0xFF09: ord("\t")}
_PTR, _INT, _UINT, _ULONG = c.c_void_p, c.c_int, c.c_uint, c.c_ulong
_PINT, _PULONG = c.POINTER(_INT), c.POINTER(_ULONG)
_ERROR_HANDLER = c.CFUNCTYPE(_INT, _PTR, _PTR)
_XKB_USE_CORE_KBD = 0x0100
_XKB_GROUP_SHIFT, _XKB_MAX_GROUPS = 13, 4
_SHIFT, _LOCK, _CTRL = 1, 2, 4
_MODIFIER_MASKS = {"shift": _SHIFT, "ctrl": _CTRL}
_NUM_LOCK, _ISO_LEFT_TAB = 0xFF7F, 0xFE20
_bridge_pipe: select.poll | None = None
_x_error = False


class _XkbState(c.Structure):
    _fields_ = [
        ("group", c.c_ubyte),
        ("locked_group", c.c_ubyte),
        ("base_group", c.c_ushort),
        ("latched_group", c.c_ushort),
        ("mods", c.c_ubyte),
        ("other_mods", c.c_ubyte * 8),
        ("ptr_buttons", c.c_ushort),
    ]


@_ERROR_HANDLER
def _record_x_error(_display: int, _event: int) -> int:
    global _x_error
    _x_error = True
    return 0


def _load_soname(name: str) -> c.CDLL:
    for suffix in (".so.6", ".so"):
        try:
            return c.CDLL(name + suffix)
        except OSError:
            continue
    msg = f"X11 desktop input requires {name}; install libX11 and libXtst (libxtst6 on Debian/Ubuntu)."
    raise DesktopGUIError(msg)


@cache
def _libraries(*, require_xtest: bool) -> tuple[c.CDLL, c.CDLL | None]:
    x11 = _load_soname("libX11")
    xtst = _load_soname("libXtst") if require_xtest else None
    for library, signatures in (
        (
            x11,
            {
                "XOpenDisplay": (_PTR, c.c_char_p),
                "XCloseDisplay": (_INT, _PTR),
                "XDefaultScreen": (_INT, _PTR),
                "XRootWindow": (_ULONG, _PTR, _INT),
                "XDisplayWidth": (_INT, _PTR, _INT),
                "XDisplayHeight": (_INT, _PTR, _INT),
                "XQueryPointer": (_INT, _PTR, _ULONG, _PULONG, _PULONG, _PINT, _PINT, _PINT, _PINT, c.POINTER(_UINT)),
                "XFlush": (_INT, _PTR),
                "XSync": (_INT, _PTR, _INT),
                "XSetErrorHandler": (_ERROR_HANDLER, _ERROR_HANDLER),
                "XStringToKeysym": (_ULONG, c.c_char_p),
                "KeySymToUcs4": (_UINT, _ULONG),
                "XDisplayKeycodes": (_INT, _PTR, _PINT, _PINT),
                "XkbGetState": (_INT, _PTR, _UINT, c.POINTER(_XkbState)),
                "XkbLookupKeySym": (_INT, _PTR, c.c_ubyte, _UINT, c.POINTER(_UINT), _PULONG),
                "XkbKeysymToModifiers": (_UINT, _PTR, _ULONG),
            },
        ),
        (
            xtst,
            {
                "XTestQueryExtension": (_INT, _PTR, _PINT, _PINT, _PINT, _PINT),
                "XTestFakeKeyEvent": (_INT, _PTR, _UINT, _INT, _ULONG),
                "XTestFakeButtonEvent": (_INT, _PTR, _UINT, _INT, _ULONG),
                "XTestFakeMotionEvent": (_INT, _PTR, _INT, _INT, _INT, _ULONG),
            },
        ),
    ):
        if library is None:
            continue
        for name, (result, *arguments) in signatures.items():
            function = getattr(library, name)
            function.argtypes = arguments
            function.restype = result
    x11.XSetErrorHandler(_record_x_error)
    return x11, xtst


@dataclass
class _Display:
    x11: c.CDLL
    xtst: c.CDLL | None
    handle: int
    screen: int
    sent: bool = False

    def send(self, operation: Callable[..., int], *args: int) -> None:
        if _bridge_pipe is not None and _bridge_pipe.poll(0):
            raise _InputCancelledError
        self._post(operation, *args)

    # Releases call this directly so they still run on bridge disconnect.
    def _post(self, operation: Callable[..., int], *args: int) -> None:
        if not operation(self.handle, *args, 0):
            msg = "XTEST could not send an input event."
            error = DesktopInputOutcomeUnknownError if self.sent else DesktopGUIError
            raise error(msg)
        self.sent = True
        self.x11.XFlush(self.handle)

    def move(self, x: int, y: int) -> None:
        assert self.xtst is not None
        self.send(self.xtst.XTestFakeMotionEvent, self.screen, x, y)

    @contextmanager
    def button(self, number: int) -> Iterator[None]:
        assert self.xtst is not None
        self.send(self.xtst.XTestFakeButtonEvent, number, 1)
        try:
            yield
        finally:
            self._post(self.xtst.XTestFakeButtonEvent, number, 0)

    @contextmanager
    def keys(self, codes: Sequence[int]) -> Iterator[None]:
        assert self.xtst is not None
        with ExitStack() as held:
            for code in codes:
                self.send(self.xtst.XTestFakeKeyEvent, code, 1)
                held.callback(self._post, self.xtst.XTestFakeKeyEvent, code, 0)
            yield

    def _keyboard(self) -> tuple[range, int]:
        state = _XkbState()
        if self.x11.XkbGetState(self.handle, _XKB_USE_CORE_KBD, c.byref(state)) != 0:
            msg = "Could not read the active X11 keyboard layout."
            raise DesktopGUIError(msg)
        low, high = _INT(), _INT()
        self.x11.XDisplayKeycodes(self.handle, c.byref(low), c.byref(high))
        # XkbBuildCoreState: the effective group occupies bits 13-14 above the modifier flags.
        group = state.group & (_XKB_MAX_GROUPS - 1)
        return range(low.value, high.value + 1), (group << _XKB_GROUP_SHIFT) | state.mods

    def _require_modifiers(self, state: int, allowed: int) -> None:
        num_lock = self.x11.XkbKeysymToModifiers(self.handle, _NUM_LOCK)
        if (state & 0xFF) & ~(allowed | _LOCK | num_lock):
            msg = "Release the active X11 keyboard modifiers before sending input."
            raise DesktopGUIError(msg)

    def _lookup(self, code: int, state: int) -> int:
        symbol = _ULONG()
        if self.x11.XkbLookupKeySym(self.handle, code, state, None, c.byref(symbol)):
            return symbol.value
        return 0

    def _named_symbol(self, key: str) -> int:
        if key in {"cmd", "command"}:
            msg = "Command is not supported on X11; use Ctrl for editing shortcuts."
            raise DesktopGUIError(msg)
        if name := _KEY_NAMES.get(key):
            return self.x11.XStringToKeysym(name.encode("ascii"))
        return 0

    def _modifier(self, key: str, keycodes: range, state: int) -> tuple[int, int]:
        symbol = self._named_symbol(key)
        mask = self.x11.XkbKeysymToModifiers(self.handle, symbol) if symbol else 0
        if mask and mask == _MODIFIER_MASKS.get(key, mask):
            for code in keycodes:
                if self._lookup(code, state & ~0xFF) != symbol:
                    continue
                effective = self._lookup(code, state)
                if effective == symbol or (effective and self.x11.XkbKeysymToModifiers(self.handle, effective) == mask):
                    return code, mask
        msg = f"The active X11 keyboard layout does not map modifier {key!r}."
        raise DesktopGUIError(msg)

    def _modifiers(self, keys: Sequence[str], keycodes: range, state: int) -> tuple[list[int], int]:
        plan = []
        for key in keys:
            code, mask = self._modifier(key, keycodes, state)
            if state & mask != mask:
                plan.append(code)
            state |= mask
        return plan, state

    def click_modifiers(self, keys: Sequence[str]) -> list[int]:
        if not keys:
            return []
        keycodes, state = self._keyboard()
        return self._modifiers(keys, keycodes, state)[0]

    def chord(self, keys: Sequence[str]) -> list[int]:
        *modifiers, key = keys
        keycodes, state = self._keyboard()
        self._require_modifiers(state, _SHIFT if "shift" in modifiers else 0)
        prefix, state = self._modifiers(modifiers, keycodes, state)
        symbol = self._named_symbol(key)
        if symbol:
            symbols = {symbol}
            latin_letter = len(key) == 1 and key.isascii() and key.islower()
            if latin_letter:
                symbols.add(ord(key.upper()))  # Shift or Caps Lock may change case, but not the chord's letter.
            if key == "tab" and "shift" in modifiers:
                symbols.add(_ISO_LEFT_TAB)
            for code in keycodes:
                if self._lookup(code, state) in symbols:
                    return [*prefix, code]
            if latin_letter and "ctrl" in modifiers and (code := self._latin_accelerator(symbols, keycodes, state)):
                return [*prefix, code]
        msg = f"The active X11 keyboard layout cannot deliver the requested chord for {key!r}."
        raise DesktopGUIError(msg)

    def _latin_accelerator(self, symbols: set[int], keycodes: range, state: int) -> int | None:
        def is_non_ascii_letter(symbol: int) -> bool:
            codepoint = self.x11.KeySymToUcs4(symbol)
            return 0x7F < codepoint <= 0x10FFFF and chr(codepoint).isalpha()

        # Toolkits such as GTK can match Latin accelerators in another configured group.
        # Reject a key that could trigger a different shortcut in any group.
        alternates = [
            (group << _XKB_GROUP_SHIFT) | (state & 0xFF)
            for group in range(_XKB_MAX_GROUPS)
            if group != state >> _XKB_GROUP_SHIFT
        ]
        for alternate in alternates:
            for code in keycodes:
                if self._lookup(code, alternate) not in symbols or not is_non_ascii_letter(self._lookup(code, state)):
                    continue
                if all(
                    (symbol := self._lookup(code, other)) == 0 or symbol in symbols or is_non_ascii_letter(symbol)
                    for other in alternates
                    if other != alternate
                ):
                    return code
        return None

    def text_keys(self, text: str) -> list[tuple[int, ...]]:
        keycodes, state = self._keyboard()
        self._require_modifiers(state, _SHIFT)
        codepoints = tuple(map(ord, text))
        needed = set(codepoints)
        layout: dict[int, tuple[int, ...]] = {}
        # Effective lookup respects the keyboard map's group fallback and key-specific modifier levels.
        # Convert actual keysyms, including legacy Cyrillic and Greek as well as Unicode-prefixed symbols.
        for shifted in (False, True):
            if shifted and state & _SHIFT:
                break  # Do not release a Shift key held by the user.
            prefix = (self._modifier("shift", keycodes, state)[0],) if shifted else ()
            for code in keycodes:
                symbol = self._lookup(code, state | _SHIFT if shifted else state)
                if ch := _TEXT_KEYSYMS.get(symbol) or self.x11.KeySymToUcs4(symbol):
                    layout.setdefault(ch, (*prefix, code))
            if needed <= layout.keys():
                return [layout[ch] for ch in codepoints]
        msg = "The active X11 keyboard layout cannot type this text using unmodified keys or Shift."
        raise DesktopGUIError(msg)


@contextmanager
def _display(*, require_xtest: bool = True) -> Iterator[_Display]:
    global _x_error
    _x_error = False
    x11, xtst = _libraries(require_xtest=require_xtest)
    if not (handle := x11.XOpenDisplay(None)):  # Xlib reads the inherited DISPLAY.
        msg = "Could not open the X11 DISPLAY."
        raise DesktopGUIError(msg)
    try:
        if xtst is not None and not xtst.XTestQueryExtension(handle, *(c.byref(_INT()) for _ in range(4))):
            msg = "The X11 display does not support the XTEST extension."
            raise DesktopGUIError(msg)
        display = _Display(x11, xtst, handle, x11.XDefaultScreen(handle))
        yield display
        x11.XSync(handle, 0)
    finally:
        x11.XFlush(handle)
        x11.XCloseDisplay(handle)
    if _x_error:
        msg = "The X11 server rejected a desktop request."
        raise (DesktopInputOutcomeUnknownError if display.sent else DesktopGUIError)(msg)


def _screen_size() -> tuple[int, int]:
    """Return the X11 screen size in pixels."""
    with _display(require_xtest=False) as d:
        return d.x11.XDisplayWidth(d.handle, d.screen), d.x11.XDisplayHeight(d.handle, d.screen)


def _cursor_position() -> tuple[int, int]:
    """Return the cursor's root-window position."""
    with _display(require_xtest=False) as d:
        root = d.x11.XRootWindow(d.handle, d.screen)
        x, y = _INT(), _INT()
        if not d.x11.XQueryPointer(
            d.handle,
            root,
            c.byref(_ULONG()),
            c.byref(_ULONG()),
            c.byref(x),
            c.byref(y),
            c.byref(_INT()),
            c.byref(_INT()),
            c.byref(_UINT()),
        ):
            msg = "Could not read the cursor on the X11 screen."
            raise DesktopGUIError(msg)
        return x.value, y.value


def _move(x: int, y: int) -> None:
    """Move the cursor on the X11 screen."""
    with _display() as d:
        d.move(x, y)


def _click(
    x: int,
    y: int,
    *,
    button: str,
    count: int,
    modifiers: Sequence[str] = (),
    check: Callable[[tuple[int, int]], None] | None = None,
) -> None:
    """Click with optional modifiers, releasing only successfully pressed keys and buttons."""
    with _display() as d:
        codes = d.click_modifiers(modifiers)
        if check is not None:
            check((x, y))
        d.move(x, y)
        with d.keys(codes):
            for index in range(count):
                if index:
                    time.sleep(0.1)
                    if check is not None:
                        check((x, y))
                    d.move(x, y)
                with d.button(_BUTTONS[button]):
                    pass


def _drag(start: tuple[int, int], end: tuple[int, int], *, duration: float, before_press: Callable[[], object]) -> None:
    """Move to the start, revalidate, then drag with a guaranteed button release attempt."""
    with _display() as d:
        d.move(*start)
        before_press()
        with d.button(1):
            for step in range(1, 21):
                time.sleep(duration / 20)
                d.move(*(round(a + (b - a) * step / 20) for a, b in zip(start, end, strict=True)))


def _scroll(x: int, y: int, *, clicks: int, horizontal: bool) -> None:
    """Scroll via X11 wheel buttons (up/down/left/right: 4/5/6/7)."""
    with _display() as d:
        d.move(x, y)
        button = (7 if clicks > 0 else 6) if horizontal else (4 if clicks > 0 else 5)
        for _ in range(abs(clicks)):
            with d.button(button):
                pass


def _keypress(keys: Sequence[str], *, before_deliver: Callable[[], None] | None = None) -> None:
    """Resolve a normalized chord before sending any key-downs."""
    with _display() as d:
        codes = d.chord(keys)
        if before_deliver is not None:
            before_deliver()
        with d.keys(codes):
            pass


def _type_text(text: str, *, before_chunk: Callable[[], None] | None = None) -> None:
    """Validate all text against the active layout before emitting bounded chunks."""
    with _display() as d:
        plan = d.text_keys(text)
        for chunk in batched(plan, 32, strict=False):
            if before_chunk is not None:
                before_chunk()
            for codes in chunk:
                with d.keys(codes):
                    pass
                time.sleep(0.01)


_OPERATIONS = {
    op.__name__.removeprefix("_"): op
    for op in (_screen_size, _cursor_position, _move, _click, _drag, _scroll, _keypress, _type_text)
}


class _InputCancelledError(Exception):
    """The bridge refused delivery or closed its pipe; unwind held input."""


def _check(point: tuple[int, int] | None = None) -> None:
    print(json.dumps(["guard", point]), flush=True)
    if sys.stdin.readline() != "true\n":
        raise _InputCancelledError


def _main() -> None:
    global _bridge_pipe
    # The bridge owns the write end of stdin. Watch for hangup without consuming guard replies.
    _bridge_pipe = select.poll()
    _bridge_pipe.register(sys.stdin, select.POLLHUP)
    if not (request := sys.stdin.readline()):
        return
    operation, args, kwargs, guard = json.loads(request)
    if guard is not None:
        kwargs[guard] = _check
    try:
        result = _OPERATIONS[operation](*args, **kwargs)
    except DesktopGUIError as exc:
        kind = "unknown" if isinstance(exc, DesktopInputOutcomeUnknownError) else "error"
        print(json.dumps([kind, str(exc)]), flush=True)
    except _InputCancelledError:
        pass  # The bridge is gone or already has the original guard exception.
    else:
        print(json.dumps(["result", result]), flush=True)


if __name__ == "__main__":
    with suppress(BrokenPipeError):
        _main()
