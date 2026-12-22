"""Layout-aware macOS virtual keycode resolution via Carbon HIToolbox."""

from __future__ import annotations

import ctypes
import sys
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from ctypes import POINTER, c_int32, c_ssize_t, c_uint8, c_uint16, c_uint32, c_ulong, c_void_p
from threading import current_thread, main_thread
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

# Carbon/CoreFoundation C symbols are loaded dynamically via ctypes.
# ruff: noqa: ANN401

_HITOOLBOX = "/System/Library/Frameworks/Carbon.framework/Frameworks/HIToolbox.framework/HIToolbox"
_CARBON = "/System/Library/Frameworks/Carbon.framework/Carbon"
_CORESERVICES = "/System/Library/Frameworks/CoreServices.framework/CoreServices"
_CF = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"

_UC_KEY_ACTION_DOWN = 0
# UCKeyTranslate takes the high byte of the legacy Carbon modifiers (cmdKey = 1 << 8).
_UC_KEY_COMMAND_STATE = 1
_UC_KEY_TRANSLATE_NO_DEAD_KEYS_MASK = 1 << 0
_VIRTUAL_KEYCODE_COUNT = 128
_MAX_TRANSLATED_CHARS = 4
_MAX_LAYOUT_CACHE = 8

_FIXED_KEYCODES: dict[str, int] = {
    "return": 36,
    "enter": 36,
    "tab": 48,
    "space": 49,
    "backspace": 51,
    "escape": 53,
    "esc": 53,
    "home": 115,
    "pageup": 116,
    "delete": 117,
    "end": 119,
    "pagedown": 121,
    "left": 123,
    "right": 124,
    "down": 125,
    "up": 126,
}

_US_QWERTY_LETTER_KEYCODES: dict[str, int] = {
    "a": 0,
    "b": 11,
    "c": 8,
    "d": 2,
    "e": 14,
    "f": 3,
    "g": 5,
    "h": 4,
    "i": 34,
    "j": 38,
    "k": 40,
    "l": 37,
    "m": 46,
    "n": 45,
    "o": 31,
    "p": 35,
    "q": 12,
    "r": 15,
    "s": 1,
    "t": 17,
    "u": 32,
    "v": 9,
    "w": 13,
    "x": 7,
    "y": 16,
    "z": 6,
}

_SPECS: dict[str, tuple[tuple[str, ...], list[Any], Any]] = {
    "TISCopyCurrentKeyboardLayoutInputSource": ((_HITOOLBOX, _CARBON), [], c_void_p),
    "TISGetInputSourceProperty": ((_HITOOLBOX, _CARBON), [c_void_p, c_void_p], c_void_p),
    "LMGetKbdType": ((_HITOOLBOX, _CARBON), [], c_uint8),
    "UCKeyTranslate": (
        (_HITOOLBOX, _CARBON, _CORESERVICES),
        [
            c_void_p,
            c_uint16,
            c_uint16,
            c_uint32,
            c_uint32,
            c_uint32,
            POINTER(c_uint32),
            c_ulong,
            POINTER(c_ulong),
            POINTER(c_uint16),
        ],
        c_int32,
    ),
    "CFDataGetBytePtr": ((_CF,), [c_void_p], c_void_p),
    "CFDataGetLength": ((_CF,), [c_void_p], c_ssize_t),
    "CFRelease": ((_CF,), [c_void_p], None),
}

_CONST_PATHS: dict[str, tuple[str, ...]] = {
    "kTISPropertyUnicodeKeyLayoutData": (_HITOOLBOX, _CARBON),
}

_libs: dict[str, Any] = {}
_symbols: dict[str, Any] = {}
_constants: dict[str, int | None] = {}
_layout_cache: dict[tuple[bytes, int, bool], dict[str, int]] = {}
_scoped_keycode: ContextVar[tuple[str, bool, int] | None] = ContextVar("desktop_macos_keycode", default=None)


def _load_library(path: str) -> Any:
    if path not in _libs:
        try:
            _libs[path] = ctypes.CDLL(path)
        except OSError:
            _libs[path] = None
    return _libs[path]


def _sym(name: str) -> Any:
    if name in _symbols:
        return _symbols[name]
    paths, argtypes, restype = _SPECS[name]
    for path in paths:
        lib = _load_library(path)
        fn = getattr(lib, name, None) if lib is not None else None
        if fn is None:
            continue
        with suppress(AttributeError):
            fn.argtypes, fn.restype = argtypes, restype
        _symbols[name] = fn
        return fn
    _symbols[name] = None
    return None


def _syms(*names: str) -> tuple[Any, ...] | None:
    resolved = tuple(_sym(name) for name in names)
    return resolved if all(resolved) else None


def _const_ptr(name: str) -> int | None:
    if name in _constants:
        return _constants[name]
    for path in _CONST_PATHS[name]:
        lib = _load_library(path)
        if lib is None:
            continue
        try:
            value = c_void_p.in_dll(lib, name).value
        except ValueError:
            continue
        if value:
            _constants[name] = value
            return value
    _constants[name] = None
    return None


def _scan_layout(uc_key_translate: Any, layout_ptr: int, kbd_type: int, *, command: bool) -> dict[str, int]:
    mapping: dict[str, int] = {}
    chars = (c_uint16 * _MAX_TRANSLATED_CHARS)()
    for keycode in range(_VIRTUAL_KEYCODE_COUNT):
        dead_key_state = c_uint32(0)
        actual_length = c_ulong(0)
        status = int(
            uc_key_translate(
                c_void_p(layout_ptr),
                c_uint16(keycode),
                c_uint16(_UC_KEY_ACTION_DOWN),
                c_uint32(_UC_KEY_COMMAND_STATE if command else 0),
                c_uint32(kbd_type),
                c_uint32(_UC_KEY_TRANSLATE_NO_DEAD_KEYS_MASK),
                ctypes.byref(dead_key_state),
                c_ulong(_MAX_TRANSLATED_CHARS),
                ctypes.byref(actual_length),
                chars,
            ),
        )
        if status != 0 or actual_length.value != 1:
            continue
        ch = chr(chars[0])
        if "a" <= ch <= "z" and ch not in mapping:
            mapping[ch] = keycode
    return mapping


def _current_layout_letters(*, command: bool) -> dict[str, int] | None:
    # TIS/TSM can require the main thread of a process running an app event loop.
    if current_thread() is not main_thread():
        return None
    fns = _syms(
        "TISCopyCurrentKeyboardLayoutInputSource",
        "TISGetInputSourceProperty",
        "LMGetKbdType",
        "UCKeyTranslate",
        "CFDataGetBytePtr",
        "CFDataGetLength",
        "CFRelease",
    )
    prop_key = _const_ptr("kTISPropertyUnicodeKeyLayoutData")
    if fns is None or prop_key is None:
        return None
    copy_source, get_property, get_kbd_type, uc_key_translate, get_byte_ptr, get_length, cf_release = fns
    source = copy_source()
    if not source:
        return None
    try:
        # TISGetInputSourceProperty follows the Get rule: do not CFRelease layout_data.
        layout_data = get_property(c_void_p(source), c_void_p(prop_key))
        if not layout_data:
            return None
        layout_ptr = get_byte_ptr(c_void_p(layout_data))
        layout_len = int(get_length(c_void_p(layout_data)))
        if not layout_ptr or layout_len <= 0:
            return None
        kbd_type = int(get_kbd_type())
        cache_key = (ctypes.string_at(layout_ptr, layout_len), kbd_type, command)
        mapping = _layout_cache.get(cache_key)
        if mapping is None:
            mapping = _scan_layout(uc_key_translate, int(layout_ptr), kbd_type, command=command)
            if len(_layout_cache) >= _MAX_LAYOUT_CACHE:
                _layout_cache.pop(next(iter(_layout_cache)))
            _layout_cache[cache_key] = mapping
        return mapping
    finally:
        # TISCopyCurrentKeyboardLayoutInputSource follows the Copy rule: always CFRelease.
        cf_release(c_void_p(source))


def resolve_macos_keycode(key: str, *, command: bool = False, allow_fallback: bool = True) -> int | None:
    """Resolve a base key on the active layout, using the shortcut layer when Command is held."""
    fixed = _FIXED_KEYCODES.get(key)
    if fixed is not None:
        return fixed
    if len(key) != 1 or not ("a" <= key <= "z"):
        return None
    if sys.platform == "darwin":
        scoped = _scoped_keycode.get()
        if current_thread() is not main_thread() and scoped is not None and scoped[:2] == (key, command):
            return scoped[2]
        layout = _current_layout_letters(command=command)
        if layout is not None and key in layout:
            return layout[key]
    return _US_QWERTY_LETTER_KEYCODES.get(key) if allow_fallback else None


@contextmanager
def macos_keycode_scope(keys: Sequence[str], *, require_layout: bool = False) -> Iterator[bool]:
    """Resolve one normalized letter chord on the main thread, indicating whether dispatch is safe."""
    if sys.platform != "darwin" or not keys or keys[-1] not in _US_QWERTY_LETTER_KEYCODES:
        yield True
        return
    key, command = keys[-1], "command" in keys[:-1]
    keycode = resolve_macos_keycode(key, command=command, allow_fallback=not require_layout)
    if keycode is None:
        yield False
        return
    token = _scoped_keycode.set((key, command, keycode))
    try:
        yield True
    finally:
        _scoped_keycode.reset(token)


__all__ = ["macos_keycode_scope", "resolve_macos_keycode"]
