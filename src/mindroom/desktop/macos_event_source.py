"""Quartz CGEventSource helpers for synthetic event stamping and live HID conflict detection on macOS."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any

from mindroom.desktop.os_safety import MINDROOM_SYNTHETIC_EVENT_USER_DATA

# Dynamic PyObjC Quartz module exposes attributes synthesized at runtime.
# ruff: noqa: ANN401

__all__ = [
    "PhysicalInputConflict",
    "create_synthetic_event_source",
    "detect_physical_input_conflict",
]

_HID_SYSTEM_STATE = 1
_COMBINED_SESSION_STATE = 0

_MODIFIER_SPECS: tuple[tuple[str, str, int], ...] = (
    ("command", "kCGEventFlagMaskCommand", 0x00100000),
    ("control", "kCGEventFlagMaskControl", 0x00040000),
    ("option", "kCGEventFlagMaskAlternate", 0x00080000),
    ("shift", "kCGEventFlagMaskShift", 0x00020000),
)

_MODIFIER_LABELS: dict[str, str] = {
    "command": "Command",
    "control": "Control",
    "option": "Option",
    "shift": "Shift",
}

_MOUSE_BUTTON_SPECS: tuple[tuple[str, str, int], ...] = (
    ("left", "kCGMouseButtonLeft", 0),
    ("right", "kCGMouseButtonRight", 1),
    ("middle", "kCGMouseButtonCenter", 2),
)


@dataclass(frozen=True, slots=True)
class PhysicalInputConflict:
    """Live physical HID modifier keys or mouse buttons currently held by the user."""

    modifiers: tuple[str, ...] = ()
    mouse_buttons: tuple[str, ...] = ()

    def describe(self) -> str:
        """Return a concise human-readable description of the held physical inputs."""
        parts: list[str] = []
        if self.modifiers:
            modifier_names = "+".join(_MODIFIER_LABELS.get(name, name.capitalize()) for name in self.modifiers)
            parts.append(f"{modifier_names} key(s)")
        if self.mouse_buttons:
            noun = "button" if len(self.mouse_buttons) == 1 else "buttons"
            parts.append(f"{'+'.join(self.mouse_buttons)} mouse {noun}")
        if not parts:
            return "physical input held"
        return f"physical {' and '.join(parts)} held"


def _load_quartz() -> Any | None:
    if sys.platform != "darwin":
        return None
    try:
        import Quartz  # noqa: PLC0415
    except ImportError:
        return None
    return Quartz


def create_synthetic_event_source(
    quartz: Any,
    *,
    suppression_interval: float = 0.0,
) -> object | None:
    """Create a Quartz CGEventSource with local-event suppression disabled and MindRoom's synthetic tag stamped."""
    create = getattr(quartz, "CGEventSourceCreate", None)
    if not callable(create):
        return None

    hid_state = getattr(quartz, "kCGEventSourceStateHIDSystemState", None)
    combined_state = getattr(quartz, "kCGEventSourceStateCombinedSessionState", None)
    if hid_state is not None:
        candidate_states = [int(hid_state)]
        fallback = _COMBINED_SESSION_STATE if combined_state is None else int(combined_state)
        if fallback != candidate_states[0]:
            candidate_states.append(fallback)
    elif combined_state is not None:
        candidate_states = [int(combined_state)]
    else:
        candidate_states = [_HID_SYSTEM_STATE, _COMBINED_SESSION_STATE]

    source: object | None = None
    for state_id in candidate_states:
        source = create(state_id)
        if source is not None:
            break
    if source is None:
        return None

    set_suppression = getattr(quartz, "CGEventSourceSetLocalEventsSuppressionInterval", None)
    if callable(set_suppression):
        set_suppression(source, float(suppression_interval))

    set_user_data = getattr(quartz, "CGEventSourceSetUserData", None)
    if callable(set_user_data):
        set_user_data(source, MINDROOM_SYNTHETIC_EVENT_USER_DATA)

    return source


def detect_physical_input_conflict(
    quartz: Any | None = None,
    *,
    check_modifiers: bool = True,
    check_mouse_buttons: bool = False,
) -> PhysicalInputConflict | None:
    """Inspect live macOS hardware HID state for physically held modifier keys or mouse buttons."""
    if not check_modifiers and not check_mouse_buttons:
        return None

    api = _load_quartz() if quartz is None else quartz
    if api is None:
        return None

    hid_state = int(getattr(api, "kCGEventSourceStateHIDSystemState", _HID_SYSTEM_STATE))

    held_modifiers: list[str] = []
    if check_modifiers and callable(flags_state := getattr(api, "CGEventSourceFlagsState", None)):
        flags = int(flags_state(hid_state))
        for name, attr, default_mask in _MODIFIER_SPECS:
            mask = int(getattr(api, attr, default_mask))
            if flags & mask:
                held_modifiers.append(name)

    held_buttons: list[str] = []
    if check_mouse_buttons and callable(button_state := getattr(api, "CGEventSourceButtonState", None)):
        for name, attr, default_button in _MOUSE_BUTTON_SPECS:
            button_id = int(getattr(api, attr, default_button))
            if bool(button_state(hid_state, button_id)):
                held_buttons.append(name)

    if not held_modifiers and not held_buttons:
        return None
    return PhysicalInputConflict(
        modifiers=tuple(held_modifiers),
        mouse_buttons=tuple(held_buttons),
    )
