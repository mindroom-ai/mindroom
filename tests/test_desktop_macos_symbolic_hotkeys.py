"""System shortcuts must be explicitly configured, enabled and safe by name and physical chord."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mindroom.desktop.macos_symbolic_hotkeys import resolve_symbolic_hotkey
from mindroom.desktop.os_safety import DesktopGUIError


@pytest.fixture
def preferences(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Never read the host's actual preferences."""
    read = Mock()
    monkeypatch.setitem(sys.modules, "CoreFoundation", SimpleNamespace(CFPreferencesCopyAppValue=read))
    monkeypatch.setattr(sys, "platform", "darwin")
    return read


def _binding(*parameters: object) -> dict[str, object]:
    return {"enabled": True, "value": {"type": "standard", "parameters": list(parameters)}}


def test_unknown_or_unsupported_never_probes_host(preferences: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    """Unrecognized names and non-macOS requests never load preferences."""
    with pytest.raises(DesktopGUIError, match="not allowed"):
        resolve_symbolic_hotkey("lock_screen")
    monkeypatch.setattr(sys, "platform", "linux")
    assert resolve_symbolic_hotkey("spotlight") is None
    preferences.assert_not_called()


@pytest.mark.parametrize(
    ("name", "identifier", "code", "flags", "modifiers"),
    [
        ("next_window", "27", 50, 0x100000, ("command",)),
        ("input_source_prev", "60", 49, 0x40000, ("control",)),
        ("input_source_next", "61", 49, 0xC0000, ("control", "option")),
        ("spotlight", "64", 49, 0x100000, ("command",)),
        ("spotlight", "64", 49, 0x80000, ("option",)),
    ],
)
def test_exact_preference_id_and_chord(
    preferences: Mock,
    name: str,
    identifier: str,
    code: int,
    flags: int,
    modifiers: tuple[str, ...],
) -> None:
    """A sparse, reordered table resolves only the requested entry and never caches it."""
    preferences.return_value = {"99": _binding(113, 12, 0x100000), identifier: _binding(65535, code, flags)}
    chord = resolve_symbolic_hotkey(name)
    preferences.assert_called_once_with("AppleSymbolicHotKeys", "com.apple.symbolichotkeys")
    assert chord is not None
    assert (chord.keycode, chord.modifiers) == (code, modifiers)
    preferences.return_value = {identifier: {"enabled": False}}
    with pytest.raises(DesktopGUIError, match=r"disabled.*System Settings"):
        resolve_symbolic_hotkey(name)


@pytest.mark.parametrize(
    "entry",
    [
        None,
        {"enabled": True},
        {**_binding(32, 49, 0x100000), "enabled": 1},
        {"enabled": True, "value": {"type": "other", "parameters": [32, 49, 0x100000]}},
        _binding(32, 49),
        _binding(32, 49.0, 0x100000),
        _binding(32, 49, True),
        _binding(32, 49, 0),
        _binding(32, 49, 0x100001),
        _binding(32, 50, 0x100000),
        _binding(113, 12, 0x100000),  # Command-Q is not Spotlight.
    ],
)
def test_never_posts_an_unsafe_or_malformed_binding(preferences: Mock, entry: object) -> None:
    """No coercion, flag masking, default or substitution from another symbolic ID."""
    preferences.return_value = {"64": entry, "65": _binding(32, 49, 0x100000)}
    with pytest.raises(DesktopGUIError, match="System Settings"):
        resolve_symbolic_hotkey("spotlight")


def test_missing_and_unreadable_preferences_are_not_defaults(preferences: Mock) -> None:
    """Missing and failed reads do not imply Apple defaults are active."""
    preferences.side_effect = [None, {}, [_binding(32, 49, 0x100000)], OSError("private data")]
    for _ in range(4):
        with pytest.raises(DesktopGUIError, match="System Settings") as exc:
            resolve_symbolic_hotkey("spotlight")
        assert "private data" not in str(exc.value)
