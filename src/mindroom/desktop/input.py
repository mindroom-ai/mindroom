"""Shared finite input policy; system shortcuts are separate from application-local keys."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

# MindRoom's own windows grant shell auto-approval, control leases, and app access, so agents must not target them directly.
_MINDROOM_APP_IDS = frozenset(
    {
        "chat.mindroom.menubar",
        "chat.mindroom.desktophelper",
        "chat.mindroom.control-hud",
        "chat.mindroom.update-hud",
        "chat.mindroom.app",
        "chat.mindroom.app.helper",
        "chat.mindroom.app.helper.Renderer",
        "chat.mindroom.app.helper.GPU",
        "chat.mindroom.app.helper.Plugin",
    },
)

_MINDROOM_APP_IDS_LOWER = frozenset(app_id.lower() for app_id in _MINDROOM_APP_IDS)

DESKTOP_SAFE_KEYS = frozenset(
    {
        "backspace",
        "delete",
        "down",
        "end",
        "enter",
        "esc",
        "escape",
        "home",
        "left",
        "pagedown",
        "pageup",
        "return",
        "right",
        "space",
        "tab",
        "up",
    },
)
DESKTOP_SCROLL_DIRECTIONS = frozenset({"up", "down", "left", "right"})
MAX_SCROLL_PIXELS = 2000
MAX_DRAG_WAYPOINTS = 16
ALLOWED_SYMBOLIC_HOTKEYS = {"next_window": 27, "input_source_prev": 60, "input_source_next": 61, "spotlight": 64}
CLICK_MODIFIERS = frozenset({"cmd", "shift", "alt", "ctrl"})
PASTE_FORMATS = frozenset({"text", "md", "html"})
_SELECTION_KEYS = frozenset(
    {"left", "right", "up", "down", "home", "end", "pageup", "pagedown", "tab", "enter", "return"},
)
_EDIT_KEYS = frozenset({"a", "c", "x", "v", "z", "f", "s", "l", "k", "enter", "return"})
_SHIFT_COMMAND_KEYS = frozenset({"z", "f"})
_CHORD_MODIFIER_ALIASES = {"cmd": "command"}
_CLICK_MODIFIER_ALIASES = {
    "cmd": "cmd",
    "command": "cmd",
    "shift": "shift",
    "alt": "alt",
    "option": "alt",
    "ctrl": "ctrl",
    "control": "ctrl",
}


def is_mindroom_app(app_id: str) -> bool:
    """Match known MindRoom bundle IDs or the reserved namespace, ignoring case."""
    normalized = app_id.lower()
    return normalized in _MINDROOM_APP_IDS_LOWER or normalized.startswith("chat.mindroom.")


def normalize_key_chord(keys: list[str]) -> tuple[str, ...]:
    """Normalize only explicitly allowed navigation and editing combinations."""
    if not keys or any(not isinstance(key, str) for key in keys):
        msg = "Keyboard chord is not allowed."
        raise ValueError(msg)
    raw = tuple(key.strip().lower() for key in keys)
    if len(raw) == 1:
        if raw[0] in DESKTOP_SAFE_KEYS:
            return raw
        msg = "Keyboard chord is not allowed; use approved app-local editing or navigation keys."
        raise ValueError(msg)
    modifiers = tuple(_CHORD_MODIFIER_ALIASES.get(modifier, modifier) for modifier in raw[:-1])
    key = raw[-1]
    if len(modifiers) == len(set(modifiers)):
        if modifiers == ("shift",) and key in _SELECTION_KEYS:
            return (*modifiers, key)
        if modifiers in {("command",), ("ctrl",)} and key in _EDIT_KEYS:
            return (*modifiers, key)
        if key in _SHIFT_COMMAND_KEYS and set(modifiers) in ({"command", "shift"}, {"ctrl", "shift"}):
            return ("command" if "command" in modifiers else "ctrl", "shift", key)
    msg = "Keyboard chord is not allowed; use approved app-local editing or navigation keys."
    raise ValueError(msg)


def normalize_click_modifiers(modifiers: Sequence[str] | None) -> tuple[str, ...]:
    """Normalize optional click modifier names to canonical ``cmd``/``shift``/``alt``/``ctrl`` tokens."""
    if not modifiers:
        return ()
    if isinstance(modifiers, (str, bytes)) or any(not isinstance(item, str) for item in modifiers):
        msg = "Click modifiers must be a list of cmd, shift, alt, or ctrl."
        raise ValueError(msg)
    result: list[str] = []
    seen: set[str] = set()
    for raw in modifiers:
        canonical = _CLICK_MODIFIER_ALIASES.get(raw.strip().lower())
        if canonical is None or canonical in seen:
            msg = f"Unsupported or duplicate click modifier: {raw!r}."
            raise ValueError(msg)
        seen.add(canonical)
        result.append(canonical)
    return tuple(result)


__all__ = [
    "ALLOWED_SYMBOLIC_HOTKEYS",
    "CLICK_MODIFIERS",
    "DESKTOP_SAFE_KEYS",
    "DESKTOP_SCROLL_DIRECTIONS",
    "MAX_DRAG_WAYPOINTS",
    "MAX_SCROLL_PIXELS",
    "PASTE_FORMATS",
    "is_mindroom_app",
    "normalize_click_modifiers",
    "normalize_key_chord",
]
