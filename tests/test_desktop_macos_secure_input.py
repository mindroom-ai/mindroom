"""Tests for macOS Secure Event Input detection and fail-soft guard."""

from __future__ import annotations

import ctypes
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

from mindroom.desktop import macos_secure_input
from mindroom.desktop.macos_secure_input import SecureInputState, ensure_not_secure_input, secure_input_state
from mindroom.desktop.os_safety import DesktopGUIError

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture(autouse=True)
def _reset_secure_input_cache() -> Iterator[None]:
    macos_secure_input._resolve_secure_input_fn.cache_clear()
    yield
    macos_secure_input._resolve_secure_input_fn.cache_clear()


def _install_fake_hitoolbox(
    monkeypatch: pytest.MonkeyPatch,
    *,
    enabled: bool,
    path: str = macos_secure_input._HITOOLBOX_PATH,
) -> SimpleNamespace:
    def is_enabled() -> bool:
        return enabled

    lib = SimpleNamespace(IsSecureEventInputEnabled=is_enabled)

    def fake_cdll(requested_path: str) -> object:
        if requested_path == path:
            return lib
        msg = f"missing library: {requested_path}"
        raise OSError(msg)

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(ctypes, "CDLL", fake_cdll)
    return lib


def test_off_macos_returns_disabled_and_ensure_is_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-macOS platforms report Secure Event Input disabled without touching ctypes."""
    monkeypatch.setattr(sys, "platform", "linux")

    def fail_cdll(path: str) -> object:
        msg = f"unexpected CDLL({path!r}) off macOS"
        raise AssertionError(msg)

    monkeypatch.setattr(ctypes, "CDLL", fail_cdll)

    assert secure_input_state() == SecureInputState(enabled=False, owner_pid=None)
    ensure_not_secure_input()


def test_fail_soft_when_carbon_libraries_missing_or_raise_oserror(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing HIToolbox/Carbon libraries fail soft to disabled without raising."""
    attempted: list[str] = []

    def missing_cdll(path: str) -> object:
        attempted.append(path)
        msg = f"cannot open {path}"
        raise OSError(msg)

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(ctypes, "CDLL", missing_cdll)

    assert secure_input_state() == SecureInputState(enabled=False, owner_pid=None)
    ensure_not_secure_input()
    assert attempted == [macos_secure_input._HITOOLBOX_PATH, macos_secure_input._CARBON_PATH]


def test_falls_back_to_carbon_framework_when_hitoolbox_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    """When HIToolbox fails to load, Carbon is queried as fallback and configures argtypes/restype."""
    lib = _install_fake_hitoolbox(monkeypatch, enabled=True, path=macos_secure_input._CARBON_PATH)
    monkeypatch.setattr(
        macos_secure_input,
        "_load_quartz",
        lambda: SimpleNamespace(CGSessionCopyCurrentDictionary=lambda: {"kCGSSessionSecureInputPID": 4321}),
    )

    state = secure_input_state()
    assert state == SecureInputState(enabled=True, owner_pid=4321)
    assert lib.IsSecureEventInputEnabled.argtypes == []
    assert lib.IsSecureEventInputEnabled.restype is ctypes.c_bool


def test_disabled_skips_session_owner_pid_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    """When IsSecureEventInputEnabled() returns False, session dictionary lookup is skipped."""
    _install_fake_hitoolbox(monkeypatch, enabled=False)

    load_quartz = Mock()
    monkeypatch.setattr(macos_secure_input, "_load_quartz", load_quartz)

    assert secure_input_state() == SecureInputState(enabled=False, owner_pid=None)
    ensure_not_secure_input()
    load_quartz.assert_not_called()


def test_enabled_with_owner_pid_raises_actionable_desktop_gui_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Active Secure Event Input with a valid owner PID surfaces the PID in DesktopGUIError."""
    _install_fake_hitoolbox(monkeypatch, enabled=True)
    monkeypatch.setattr(
        macos_secure_input,
        "_load_quartz",
        lambda: SimpleNamespace(
            kCGSSessionSecureInputPID="kCGSSessionSecureInputPID",
            CGSessionCopyCurrentDictionary=lambda: {"kCGSSessionSecureInputPID": 1234},
        ),
    )

    state = secure_input_state()
    assert state == SecureInputState(enabled=True, owner_pid=1234)

    with pytest.raises(DesktopGUIError) as exc_info:
        ensure_not_secure_input()

    message = str(exc_info.value)
    assert "Secure Event Input" in message
    assert "PID 1234" in message


@pytest.mark.parametrize(
    "session_info",
    [
        {},
        None,
        {"kCGSSessionSecureInputPID": 0},
        {"kCGSSessionSecureInputPID": -7},
        {"kCGSSessionSecureInputPID": True},
        {"kCGSSessionSecureInputPID": "1234"},
    ],
)
def test_enabled_without_valid_owner_pid_raises_without_pid_text(
    monkeypatch: pytest.MonkeyPatch,
    session_info: object,
) -> None:
    """Missing or invalid owner PID degrades cleanly to owner_pid=None and omits PID from the error."""
    _install_fake_hitoolbox(monkeypatch, enabled=True)
    monkeypatch.setattr(
        macos_secure_input,
        "_load_quartz",
        lambda: SimpleNamespace(CGSessionCopyCurrentDictionary=lambda: session_info),
    )

    state = secure_input_state()
    assert state == SecureInputState(enabled=True, owner_pid=None)

    with pytest.raises(DesktopGUIError) as exc_info:
        ensure_not_secure_input()

    message = str(exc_info.value)
    assert "Secure Event Input" in message
    assert "PID" not in message


def test_enabled_when_owner_pid_lookup_raises_fails_soft(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exceptions during Quartz owner PID lookup still report enabled=True with owner_pid=None."""
    _install_fake_hitoolbox(monkeypatch, enabled=True)

    def broken_quartz() -> object:
        msg = "Quartz unavailable"
        raise RuntimeError(msg)

    monkeypatch.setattr(macos_secure_input, "_load_quartz", broken_quartz)

    state = secure_input_state()
    assert state == SecureInputState(enabled=True, owner_pid=None)

    with pytest.raises(DesktopGUIError) as exc_info:
        ensure_not_secure_input(state=state)

    message = str(exc_info.value)
    assert "Secure Event Input" in message
    assert "PID" not in message


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS-only smoke test")
def test_real_macos_secure_input_state_smoke() -> None:
    """Real macOS lookup must find the Carbon symbol, not silently fall back to disabled."""
    assert callable(macos_secure_input._resolve_secure_input_fn())
    state = secure_input_state()
    assert isinstance(state, SecureInputState)
    assert isinstance(state.enabled, bool)
    assert state.owner_pid is None or (isinstance(state.owner_pid, int) and state.owner_pid > 0)
