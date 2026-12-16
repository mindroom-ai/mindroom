"""Tests for Quartz CGEventSource creation and live physical HID conflict detection."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from mindroom.desktop.macos_event_source import (
    PhysicalInputConflict,
    create_synthetic_event_source,
    detect_physical_input_conflict,
)
from mindroom.desktop.os_safety import MINDROOM_SYNTHETIC_EVENT_USER_DATA

_CMD = 0x00100000
_CTRL = 0x00040000
_OPT = 0x00080000
_SHIFT = 0x00020000


def _make_quartz(
    *,
    flags: int = 0,
    pressed_buttons: set[int] | None = None,
    source_obj: object | None = None,
) -> SimpleNamespace:
    buttons = pressed_buttons or set()
    calls: list[tuple[str, tuple[object, ...]]] = []
    created_source = object() if source_obj is None else source_obj

    def create(state: int) -> object | None:
        calls.append(("create", (state,)))
        return created_source

    def set_suppression(source: object, interval: float) -> None:
        calls.append(("set_suppression", (source, interval)))

    def set_user_data(source: object, user_data: int) -> None:
        calls.append(("set_user_data", (source, user_data)))

    def flags_state(state: int) -> int:
        calls.append(("flags_state", (state,)))
        return flags

    def button_state(state: int, button: int) -> bool:
        calls.append(("button_state", (state, button)))
        return button in buttons

    return SimpleNamespace(
        kCGEventSourceStateHIDSystemState=1,
        kCGEventSourceStateCombinedSessionState=0,
        kCGEventFlagMaskCommand=_CMD,
        kCGEventFlagMaskControl=_CTRL,
        kCGEventFlagMaskAlternate=_OPT,
        kCGEventFlagMaskShift=_SHIFT,
        kCGMouseButtonLeft=0,
        kCGMouseButtonRight=1,
        kCGMouseButtonCenter=2,
        CGEventSourceCreate=create,
        CGEventSourceSetLocalEventsSuppressionInterval=set_suppression,
        CGEventSourceSetUserData=set_user_data,
        CGEventSourceFlagsState=flags_state,
        CGEventSourceButtonState=button_state,
        calls=calls,
        source=created_source,
    )


def test_create_synthetic_event_source_configures_suppression_and_user_data() -> None:
    """Default creation disables local-event suppression and stamps MindRoom's synthetic tag."""
    quartz = _make_quartz()
    source = create_synthetic_event_source(quartz)
    assert source is quartz.source
    assert quartz.calls == [
        ("create", (1,)),
        ("set_suppression", (quartz.source, 0.0)),
        ("set_user_data", (quartz.source, MINDROOM_SYNTHETIC_EVENT_USER_DATA)),
    ]


def test_create_synthetic_event_source_accepts_custom_suppression_interval() -> None:
    """Custom suppression interval is passed as float to Quartz."""
    quartz = _make_quartz()
    source = create_synthetic_event_source(quartz, suppression_interval=0.125)
    assert source is quartz.source
    assert ("set_suppression", (quartz.source, 0.125)) in quartz.calls


def test_create_synthetic_event_source_falls_back_to_combined_session_state() -> None:
    """If HID state returns None, creation falls back to kCGEventSourceStateCombinedSessionState."""
    fallback_source = object()
    seen_states: list[int] = []

    def create(state: int) -> object | None:
        seen_states.append(state)
        return fallback_source if state == 0 else None

    quartz = SimpleNamespace(
        kCGEventSourceStateHIDSystemState=1,
        kCGEventSourceStateCombinedSessionState=0,
        CGEventSourceCreate=create,
    )
    assert create_synthetic_event_source(quartz) is fallback_source
    assert seen_states == [1, 0]


def test_create_synthetic_event_source_uses_combined_state_when_hid_constant_missing() -> None:
    """When only kCGEventSourceStateCombinedSessionState is present, use it directly."""
    created = object()
    seen_states: list[int] = []
    quartz = SimpleNamespace(
        kCGEventSourceStateCombinedSessionState=0,
        CGEventSourceCreate=lambda state: seen_states.append(state) or created,
    )
    assert create_synthetic_event_source(quartz) is created
    assert seen_states == [0]


def test_create_synthetic_event_source_fail_soft_when_creator_missing_or_returns_none() -> None:
    """Missing CGEventSourceCreate or a None return value fails soft without raising."""
    assert create_synthetic_event_source(SimpleNamespace()) is None

    setter_called = False

    def mark_called(*_args: object) -> None:
        nonlocal setter_called
        setter_called = True

    quartz = SimpleNamespace(
        CGEventSourceCreate=lambda _state: None,
        CGEventSourceSetLocalEventsSuppressionInterval=mark_called,
        CGEventSourceSetUserData=mark_called,
    )
    assert create_synthetic_event_source(quartz) is None
    assert not setter_called


def test_create_synthetic_event_source_fail_soft_when_optional_setters_absent() -> None:
    """Minimal stubs without setter functions still return the created event source."""
    created = object()
    quartz = SimpleNamespace(CGEventSourceCreate=lambda _state: created)
    assert create_synthetic_event_source(quartz) is created


def test_detect_physical_input_conflict_returns_none_when_nothing_held() -> None:
    """Idle HID state reports no conflict whether mouse buttons are checked or not."""
    quartz = _make_quartz()
    assert detect_physical_input_conflict(quartz) is None
    assert detect_physical_input_conflict(quartz, check_mouse_buttons=True) is None


@pytest.mark.parametrize(
    ("flags", "expected_modifiers", "expected_description"),
    [
        (_CMD, ("command",), "physical Command key(s) held"),
        (_CTRL, ("control",), "physical Control key(s) held"),
        (_OPT, ("option",), "physical Option key(s) held"),
        (_SHIFT, ("shift",), "physical Shift key(s) held"),
        (_SHIFT | _CMD, ("command", "shift"), "physical Command+Shift key(s) held"),
        (
            _SHIFT | _OPT | _CTRL | _CMD,
            ("command", "control", "option", "shift"),
            "physical Command+Control+Option+Shift key(s) held",
        ),
    ],
)
def test_detect_physical_input_conflict_modifiers_and_description(
    flags: int,
    expected_modifiers: tuple[str, ...],
    expected_description: str,
) -> None:
    """Single and combined physical modifier keys are reported in canonical order."""
    quartz = _make_quartz(flags=flags)
    conflict = detect_physical_input_conflict(quartz)
    assert conflict == PhysicalInputConflict(modifiers=expected_modifiers)
    assert conflict is not None
    assert conflict.describe() == expected_description


def test_detect_physical_input_conflict_mouse_buttons_opt_in() -> None:
    """Mouse button state is ignored by default and reported when check_mouse_buttons=True."""
    quartz = _make_quartz(pressed_buttons={0})
    assert detect_physical_input_conflict(quartz, check_mouse_buttons=False) is None
    assert all(name != "button_state" for name, _args in quartz.calls)

    conflict = detect_physical_input_conflict(quartz, check_mouse_buttons=True)
    assert conflict == PhysicalInputConflict(mouse_buttons=("left",))
    assert conflict is not None
    assert conflict.describe() == "physical left mouse button held"


def test_detect_physical_input_conflict_multiple_mouse_buttons() -> None:
    """Multiple pressed mouse buttons preserve canonical left/right/middle order."""
    quartz = _make_quartz(pressed_buttons={2, 0})
    conflict = detect_physical_input_conflict(quartz, check_modifiers=False, check_mouse_buttons=True)
    assert conflict == PhysicalInputConflict(mouse_buttons=("left", "middle"))
    assert conflict is not None
    assert conflict.describe() == "physical left+middle mouse buttons held"
    assert all(name != "flags_state" for name, _args in quartz.calls)


def test_detect_physical_input_conflict_combined_modifiers_and_mouse_button() -> None:
    """Simultaneous physical modifiers and mouse buttons produce a combined conflict description."""
    quartz = _make_quartz(flags=_CMD, pressed_buttons={0})
    conflict = detect_physical_input_conflict(quartz, check_modifiers=True, check_mouse_buttons=True)
    assert conflict == PhysicalInputConflict(modifiers=("command",), mouse_buttons=("left",))
    assert conflict is not None
    assert conflict.describe() == "physical Command key(s) and left mouse button held"


def test_detect_physical_input_conflict_off_macos_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """When quartz is omitted off macOS, detection returns None without importing Quartz."""
    monkeypatch.setattr(sys, "platform", "linux")
    assert detect_physical_input_conflict() is None


def test_detect_physical_input_conflict_on_macos_lazy_imports_quartz(monkeypatch: pytest.MonkeyPatch) -> None:
    """When quartz is omitted on macOS, detection lazily imports Quartz and fails soft if missing."""
    monkeypatch.setattr(sys, "platform", "darwin")
    quartz = _make_quartz(flags=_CMD)
    monkeypatch.setitem(sys.modules, "Quartz", quartz)
    assert detect_physical_input_conflict() == PhysicalInputConflict(modifiers=("command",))

    monkeypatch.setitem(sys.modules, "Quartz", None)
    assert detect_physical_input_conflict() is None


def test_detect_physical_input_conflict_fail_soft_when_state_functions_absent() -> None:
    """Stubs missing CGEventSourceFlagsState or CGEventSourceButtonState return None safely."""
    assert detect_physical_input_conflict(SimpleNamespace(), check_modifiers=True, check_mouse_buttons=True) is None


def test_detect_physical_input_conflict_uses_default_constants_on_minimal_stub() -> None:
    """Minimal stubs exposing only state functions still resolve default HID flags and button IDs."""
    quartz = SimpleNamespace(
        CGEventSourceFlagsState=lambda state: _OPT if state == 1 else 0,
        CGEventSourceButtonState=lambda state, button: state == 1 and button == 1,
    )
    conflict = detect_physical_input_conflict(quartz, check_modifiers=True, check_mouse_buttons=True)
    assert conflict == PhysicalInputConflict(modifiers=("option",), mouse_buttons=("right",))
    assert conflict is not None
    assert conflict.describe() == "physical Option key(s) and right mouse button held"


def test_detect_physical_input_conflict_disabled_checks_returns_none() -> None:
    """Disabling both checks returns None without touching Quartz."""
    quartz = _make_quartz(flags=_CMD, pressed_buttons={0})
    assert detect_physical_input_conflict(quartz, check_modifiers=False, check_mouse_buttons=False) is None
    assert quartz.calls == []
