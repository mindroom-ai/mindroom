"""Explicit app-local keyboard, scroll, and MindRoom app exclusion policy."""

import pytest

from mindroom.desktop.accessibility import app_targetable
from mindroom.desktop.input import normalize_key_chord


@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        (["Enter"], ("enter",)),
        (["space"], ("space",)),
        (["shift", "left"], ("shift", "left")),
        (["shift", "return"], ("shift", "return")),
        (["shift", "enter"], ("shift", "enter")),
        (["command", "a"], ("command", "a")),
        (["cmd", "s"], ("command", "s")),
        (["command", "l"], ("command", "l")),
        (["cmd", "k"], ("command", "k")),
        (["cmd", "enter"], ("command", "enter")),
        (["ctrl", "c"], ("ctrl", "c")),
        (["shift", "command", "z"], ("command", "shift", "z")),
        (["cmd", "shift", "f"], ("command", "shift", "f")),
    ],
)
def test_safe_edit_and_navigation_chords(keys: list[str], expected: tuple[str, ...]) -> None:
    """Safe edit chords normalize modifiers without admitting unrelated shortcuts."""
    assert normalize_key_chord(keys) == expected


@pytest.mark.parametrize(
    "keys",
    [
        [],
        ["command", "tab"],
        ["command", "q"],
        ["command", "w"],
        ["command", "space"],
        ["cmd", "option", "esc"],
        ["alt", "f4"],
        ["ctrl", "alt", "delete"],
        ["command", "command", "a"],
        ["cmd", "command", "a"],
        ["f12"],
    ],
)
def test_global_or_unapproved_chords_are_rejected(keys: list[str]) -> None:
    """Unapproved chords never become global keyboard input."""
    with pytest.raises(ValueError, match="allowed"):
        normalize_key_chord(keys)


@pytest.mark.parametrize(
    "app_id",
    [
        "chat.mindroom.menubar",
        "chat.mindroom.desktophelper",
        "chat.mindroom.app",
        "chat.mindroom.app.helper",
        "chat.mindroom.app.helper.Renderer",
        "chat.mindroom.app.helper.GPU",
        "chat.mindroom.app.helper.Plugin",
        "chat.mindroom.control-hud",
        "chat.mindroom.update-hud",
        "CHAT.MINDROOM.CONTROL-HUD",
        "chat.mindroom.future-helper",
    ],
)
def test_mindroom_bundle_ids_are_never_targetable(app_id: str) -> None:
    """Neither Full Access nor an explicit allowlist can target MindRoom apps."""
    assert not app_targetable(app_id, frozenset(), all_apps=True)
    assert not app_targetable(app_id, frozenset({app_id}), all_apps=False)


@pytest.mark.parametrize("app_id", ["com.apple.TextEdit", "chat.mindroomish.editor"])
def test_full_access_allows_apps_outside_the_reserved_namespace(app_id: str) -> None:
    """The reserved prefix ends at the bundle ID component boundary."""
    assert app_targetable(app_id, frozenset(), all_apps=True)
