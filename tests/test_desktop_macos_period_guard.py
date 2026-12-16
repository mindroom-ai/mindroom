"""Tests for the macOS NSAutomaticPeriodSubstitutionEnabled guard."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import pytest

from mindroom.desktop.macos_period_guard import (
    PeriodSubstitutionGuard,
    needs_period_substitution_guard,
)


@dataclass
class _FakePrefsStore:
    enabled: bool | None = True
    marker: str | None = None
    ops: list[tuple[str, object]] = field(default_factory=list)
    fail_read_enabled: bool = False
    fail_write_enabled: bool = False
    fail_write_enabled_on: list[bool | None] = field(default_factory=list)
    fail_read_marker: bool = False
    fail_write_marker: bool = False
    fail_write_marker_on: list[str | None] = field(default_factory=list)

    def read_enabled(self) -> bool | None:
        self.ops.append(("read_enabled", self.enabled))
        if self.fail_read_enabled:
            msg = "read enabled error"
            raise OSError(msg)
        return self.enabled

    def write_enabled(self, value: bool | None) -> None:
        self.ops.append(("write_enabled", value))
        if self.fail_write_enabled or value in self.fail_write_enabled_on:
            msg = "write enabled error"
            raise OSError(msg)
        self.enabled = value

    def read_marker(self) -> str | None:
        self.ops.append(("read_marker", self.marker))
        if self.fail_read_marker:
            msg = "read marker error"
            raise OSError(msg)
        return self.marker

    def write_marker(self, value: str | None) -> None:
        self.ops.append(("write_marker", value))
        if self.fail_write_marker or value in self.fail_write_marker_on:
            msg = "write marker error"
            raise OSError(msg)
        self.marker = value

    def make_guard(self) -> PeriodSubstitutionGuard:
        return PeriodSubstitutionGuard(
            read_enabled=self.read_enabled,
            write_enabled=self.write_enabled,
            read_restore_marker=self.read_marker,
            write_restore_marker=self.write_marker,
        )


def test_needs_period_substitution_guard() -> None:
    """Any text containing an ASCII space requires the period substitution guard."""
    assert needs_period_substitution_guard("hello world") is True
    assert needs_period_substitution_guard("hello") is False
    assert needs_period_substitution_guard("  ") is True
    assert needs_period_substitution_guard("") is False
    assert needs_period_substitution_guard(" ") is True
    assert needs_period_substitution_guard("hello\tworld") is False
    assert needs_period_substitution_guard("hello\nworld") is False


def test_guard_when_preference_was_true() -> None:
    """When enabled is True, guard writes marker 'true', disables, then restores True and clears marker."""
    store = _FakePrefsStore(enabled=True)
    guard = store.make_guard()

    with guard:
        assert store.enabled is False
        assert store.marker == "true"

    assert store.enabled is True
    assert store.marker is None
    assert store.ops == [
        ("read_marker", None),
        ("read_enabled", True),
        ("write_marker", "true"),
        ("write_enabled", False),
        ("write_enabled", True),
        ("write_marker", None),
    ]


def test_guard_when_preference_was_unset() -> None:
    """When enabled is None (unset), guard writes marker 'unset', disables, then unsets and clears marker."""
    store = _FakePrefsStore(enabled=None)
    guard = store.make_guard()

    with guard:
        assert store.enabled is False
        assert store.marker == "unset"

    assert store.enabled is None
    assert store.marker is None
    assert store.ops == [
        ("read_marker", None),
        ("read_enabled", None),
        ("write_marker", "unset"),
        ("write_enabled", False),
        ("write_enabled", None),
        ("write_marker", None),
    ]


def test_guard_when_preference_already_false() -> None:
    """When enabled is already False, guard leaves preferences and restore marker untouched."""
    store = _FakePrefsStore(enabled=False)
    guard = store.make_guard()

    with guard:
        assert store.enabled is False
        assert store.marker is None

    assert store.enabled is False
    assert store.marker is None
    assert store.ops == [
        ("read_marker", None),
        ("read_enabled", False),
    ]


def test_guard_ref_counting_nested_and_exception_safety() -> None:
    """Nested acquires only disable once on 0->1 and restore once on 1->0, including on exceptions."""
    store = _FakePrefsStore(enabled=True)
    guard = store.make_guard()

    with guard:
        assert store.enabled is False
        assert store.marker == "true"
        with guard:
            assert store.enabled is False
            assert store.marker == "true"
        # Still held by outer context.
        assert store.enabled is False
        assert store.marker == "true"

    assert store.enabled is True
    assert store.marker is None
    write_enabled_ops = [op for op in store.ops if op[0] == "write_enabled"]
    write_marker_ops = [op for op in store.ops if op[0] == "write_marker"]
    assert write_enabled_ops == [("write_enabled", False), ("write_enabled", True)]
    assert write_marker_ops == [("write_marker", "true"), ("write_marker", None)]

    # Extra release while idle is a safe no-op.
    ops_before = len(store.ops)
    guard.release()
    assert len(store.ops) == ops_before

    # Exception inside context still restores cleanly.
    def _raise_inside() -> None:
        with guard:
            assert store.enabled is False
            msg = "typing failed"
            raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match="typing failed"):
        _raise_inside()
    assert store.enabled is True
    assert store.marker is None


def test_guard_release_force_all_restores_nested() -> None:
    """release(force_all=True) clears nested count > 1 and restores once."""
    store = _FakePrefsStore(enabled=True)
    guard = store.make_guard()

    guard.acquire()
    guard.acquire()
    guard.acquire()
    assert store.enabled is False
    assert store.marker == "true"

    guard.release(force_all=True)
    assert store.enabled is True
    assert store.marker is None

    # Subsequent release is a no-op because count was cleared to 0.
    ops_after_force = len(store.ops)
    guard.release()
    assert len(store.ops) == ops_after_force

    # A subsequent acquire works cleanly from 0 -> 1.
    with guard:
        assert store.enabled is False
    assert store.enabled is True
    assert store.marker is None


def test_guard_release_force_all_when_not_overridden() -> None:
    """release(force_all=True) when preference was already False clears count without writing."""
    store = _FakePrefsStore(enabled=False)
    guard = store.make_guard()

    guard.acquire()
    guard.acquire()
    guard.release(force_all=True)
    assert store.enabled is False
    assert store.marker is None
    assert [op for op in store.ops if op[0].startswith("write_")] == []


def test_crash_recovery_leftover_true_and_unset() -> None:
    """Leftover 'true' and 'unset' crash markers restore the pre-crash preference and clear the marker."""
    store_true = _FakePrefsStore(enabled=False, marker="true")
    guard_true = store_true.make_guard()
    assert guard_true._recover_if_needed_locked() is True
    assert store_true.enabled is True
    assert store_true.marker is None
    assert guard_true._recover_if_needed_locked() is False

    store_unset = _FakePrefsStore(enabled=False, marker="unset")
    guard_unset = store_unset.make_guard()
    assert guard_unset._recover_if_needed_locked() is True
    assert store_unset.enabled is None
    assert store_unset.marker is None
    assert guard_unset._recover_if_needed_locked() is False


def test_crash_recovery_noop_when_active_or_unknown_marker() -> None:
    """Recovery is a no-op while guard is held or when the stored marker is unknown."""
    store = _FakePrefsStore(enabled=True)
    guard = store.make_guard()
    with guard:
        assert store.marker == "true"
        assert guard._recover_if_needed_locked() is False
        assert store.enabled is False
        assert store.marker == "true"
    assert store.enabled is True
    assert store.marker is None

    unknown_store = _FakePrefsStore(enabled=False, marker="corrupted")
    unknown_guard = unknown_store.make_guard()
    assert unknown_guard._recover_if_needed_locked() is False
    assert unknown_store.enabled is False
    assert [op for op in unknown_store.ops if op[0] == "write_enabled"] == []


def test_acquire_runs_crash_recovery_before_reading() -> None:
    """First acquire recovers a crashed prior override so release restores the true pre-crash value."""
    store = _FakePrefsStore(enabled=False, marker="true")
    guard = store.make_guard()

    with guard:
        assert store.enabled is False
        assert store.marker == "true"

    assert store.enabled is True
    assert store.marker is None


def test_fault_tolerance_read_and_marker_errors() -> None:
    """Exceptions in read/write callbacks never propagate; failed disable cleans up the restore marker."""
    # Failure reading current preference: no writes, no exception.
    read_err_store = _FakePrefsStore(enabled=True, fail_read_enabled=True)
    with read_err_store.make_guard():
        pass
    assert [op for op in read_err_store.ops if op[0].startswith("write_")] == []

    # Failure writing restore marker: never writes False to preference.
    marker_err_store = _FakePrefsStore(enabled=True, fail_write_marker=True)
    with marker_err_store.make_guard():
        pass
    assert marker_err_store.enabled is True
    assert [op for op in marker_err_store.ops if op[0] == "write_enabled"] == []

    # Failure writing False to preference: cleans up restore marker and does not restore on release.
    disable_err_store = _FakePrefsStore(enabled=True, fail_write_enabled_on=[False])
    with disable_err_store.make_guard():
        assert disable_err_store.marker is None
        assert disable_err_store.enabled is True
    assert disable_err_store.ops == [
        ("read_marker", None),
        ("read_enabled", True),
        ("write_marker", "true"),
        ("write_enabled", False),
        ("write_marker", None),
    ]

    # Failure writing False AND failure cleaning up marker: still never raises.
    double_err_store = _FakePrefsStore(
        enabled=True,
        fail_write_enabled_on=[False],
        fail_write_marker_on=[None],
    )
    with double_err_store.make_guard():
        pass


def test_fault_tolerance_release_and_recovery_errors() -> None:
    """Release and recovery errors never propagate and preserve the marker when restore fails."""
    # Failed restore during release keeps marker intact so later recovery can restore.
    restore_err_store = _FakePrefsStore(enabled=True, fail_write_enabled_on=[True])
    guard = restore_err_store.make_guard()
    with guard:
        assert restore_err_store.enabled is False
        assert restore_err_store.marker == "true"
    assert restore_err_store.enabled is False
    assert restore_err_store.marker == "true"

    # Once preference writes succeed again, the next acquire/release recovers and clears the marker.
    restore_err_store.fail_write_enabled_on.clear()
    with guard:
        assert restore_err_store.enabled is False
        assert restore_err_store.marker == "true"
    assert restore_err_store.enabled is True
    assert restore_err_store.marker is None

    # Failed marker clear on release never raises.
    clear_err_store = _FakePrefsStore(enabled=True, fail_write_marker_on=[None])
    with clear_err_store.make_guard():
        pass
    assert clear_err_store.enabled is True

    # Errors during recovery return False and never raise.
    rec_read_err = _FakePrefsStore(enabled=False, marker="true", fail_read_marker=True)
    assert rec_read_err.make_guard()._recover_if_needed_locked() is False

    rec_write_err = _FakePrefsStore(enabled=False, marker="true", fail_write_enabled=True)
    assert rec_write_err.make_guard()._recover_if_needed_locked() is False
    assert rec_write_err.marker == "true"

    rec_clear_err = _FakePrefsStore(enabled=False, marker="true", fail_write_marker_on=[None])
    assert rec_clear_err.make_guard()._recover_if_needed_locked() is False
    assert rec_clear_err.enabled is True


def test_non_darwin_default_is_pure_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default guard without custom callbacks is a pure no-op off macOS."""
    monkeypatch.setattr("mindroom.desktop.macos_period_guard.sys.platform", "linux")

    def _forbid_cf() -> object:
        msg = "CoreFoundation must not be loaded off macOS"
        raise AssertionError(msg)

    monkeypatch.setattr("mindroom.desktop.macos_period_guard._load_core_foundation", _forbid_cf)

    guard = PeriodSubstitutionGuard()
    with guard:
        pass
    guard.release(force_all=True)

    # Injected callbacks still work on non-darwin platforms (e.g. unit tests on Linux CI).
    store = _FakePrefsStore(enabled=True)
    with store.make_guard():
        assert store.enabled is False
    assert store.enabled is True


def test_guard_thread_safety() -> None:
    """Concurrent threads acquiring and releasing the guard end cleanly restored."""
    store = _FakePrefsStore(enabled=True)
    guard = store.make_guard()
    barrier = threading.Barrier(8)
    errors: list[BaseException] = []

    def _worker() -> None:
        try:
            barrier.wait()
            for _ in range(25):
                with guard:
                    assert store.enabled is False
        except BaseException as exc:  # pragma: no cover - test failure collector
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert store.enabled is True
    assert store.marker is None
