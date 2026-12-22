"""Resolve configured macOS navigation shortcuts by symbolic ID, never by array position or defaults."""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from mindroom.desktop.input import ALLOWED_SYMBOLIC_HOTKEYS
from mindroom.desktop.os_safety import DesktopGUIError

__all__ = ["SymbolicHotkey", "resolve_symbolic_hotkey"]

# HIToolbox Events.h virtual keycodes and Quartz device-independent modifier flags.
_SPACE, _GRAVE = 0x31, 0x32
_COMMAND, _OPTION, _CONTROL = 0x100000, 0x80000, 0x40000
# An allowed name is not authority to post whatever chord a preference contains.
_SAFE_CHORDS = {
    "next_window": {(_GRAVE, _COMMAND): ("command",)},
    "input_source_prev": {(_SPACE, _CONTROL): ("control",)},
    "input_source_next": {(_SPACE, _CONTROL | _OPTION): ("control", "option")},
    "spotlight": {(_SPACE, _COMMAND): ("command",), (_SPACE, _OPTION): ("option",)},
}


@dataclass(frozen=True, slots=True)
class SymbolicHotkey:
    """An enabled, verified navigation chord, not a caller-supplied keycode."""

    keycode: int
    modifiers: tuple[str, ...]


def _configured_chord(name: str, value: object) -> SymbolicHotkey | None:
    if not isinstance(value, Mapping) or value.get("type") != "standard":
        return None
    params = value.get("parameters")
    if not isinstance(params, Sequence) or len(params) != 3:
        return None
    # PyObjC bridges CFNumbers as int subclasses. Never coerce floats, booleans or strings.
    if any(not isinstance(item, int) or isinstance(item, bool) for item in params):
        return None
    character, keycode, flags = params
    if character not in {0xFFFF, ord("`" if keycode == _GRAVE else " ")}:
        return None
    modifiers = _SAFE_CHORDS[name].get((keycode, flags))
    return None if modifiers is None else SymbolicHotkey(keycode, modifiers)


def resolve_symbolic_hotkey(name: str) -> SymbolicHotkey | None:
    """Read current, explicitly enabled settings; a missing entry does not establish a binding."""
    if name not in ALLOWED_SYMBOLIC_HOTKEYS:
        msg = "This macOS symbolic hotkey is not allowed."
        raise DesktopGUIError(msg)
    if sys.platform != "darwin":
        return None
    try:
        import CoreFoundation  # noqa: PLC0415

        table = CoreFoundation.CFPreferencesCopyAppValue(  # ty: ignore[missing-attribute]
            "AppleSymbolicHotKeys",
            "com.apple.symbolichotkeys",
        )
    except Exception:  # PyObjC can also raise a framework-specific error.
        table = None
    entry = table.get(str(ALLOWED_SYMBOLIC_HOTKEYS[name])) if isinstance(table, Mapping) else None
    reason = "could not be verified"
    if isinstance(entry, Mapping):
        if entry.get("enabled") is False:
            reason = "is disabled"
        elif entry.get("enabled") is True:
            if chord := _configured_chord(name, entry.get("value")):
                return chord
            reason = "has an unsupported binding"
    msg = f"macOS shortcut {name!r} {reason}. Check System Settings > Keyboard > Keyboard Shortcuts."
    raise DesktopGUIError(msg)
