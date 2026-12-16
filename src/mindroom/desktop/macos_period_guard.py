"""Fault-tolerant, ref-counted macOS NSAutomaticPeriodSubstitutionEnabled guard."""

from __future__ import annotations

import ctypes
import functools
import sys
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["PeriodSubstitutionGuard", "needs_period_substitution_guard"]

logger = get_logger(__name__)

_CF_PATH = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
_CF_STRING_ENCODING_UTF8 = 0x08000100
_CF_NUMBER_SINT64_TYPE = 4

_PREF_KEY_PERIOD_SUBSTITUTION = "NSAutomaticPeriodSubstitutionEnabled"
_RESTORE_DOMAIN = "io.mindroom.desktop"
_RESTORE_KEY = "MindRoomPeriodSubstitutionRestore"
_RESTORE_MARKER_TRUE = "true"
_RESTORE_MARKER_UNSET = "unset"


@dataclass(frozen=True, slots=True)
class _CoreFoundation:
    lib: ctypes.CDLL
    any_application: ctypes.c_void_p
    bool_true: ctypes.c_void_p
    bool_false: ctypes.c_void_p


@functools.lru_cache(maxsize=1)
def _load_core_foundation() -> _CoreFoundation:
    vp = ctypes.c_void_p
    cf = ctypes.CDLL(_CF_PATH)
    cf.CFStringCreateWithCString.argtypes = [vp, ctypes.c_char_p, ctypes.c_uint32]
    cf.CFStringCreateWithCString.restype = vp
    cf.CFStringGetTypeID.argtypes = []
    cf.CFStringGetTypeID.restype = ctypes.c_ulong
    cf.CFStringGetLength.argtypes = [vp]
    cf.CFStringGetLength.restype = ctypes.c_ssize_t
    cf.CFStringGetMaximumSizeForEncoding.argtypes = [ctypes.c_ssize_t, ctypes.c_uint32]
    cf.CFStringGetMaximumSizeForEncoding.restype = ctypes.c_ssize_t
    cf.CFStringGetCString.argtypes = [vp, ctypes.c_char_p, ctypes.c_ssize_t, ctypes.c_uint32]
    cf.CFStringGetCString.restype = ctypes.c_ubyte
    cf.CFBooleanGetTypeID.argtypes = []
    cf.CFBooleanGetTypeID.restype = ctypes.c_ulong
    cf.CFBooleanGetValue.argtypes = [vp]
    cf.CFBooleanGetValue.restype = ctypes.c_ubyte
    cf.CFNumberGetTypeID.argtypes = []
    cf.CFNumberGetTypeID.restype = ctypes.c_ulong
    cf.CFNumberGetValue.argtypes = [vp, ctypes.c_ssize_t, vp]
    cf.CFNumberGetValue.restype = ctypes.c_ubyte
    cf.CFGetTypeID.argtypes = [vp]
    cf.CFGetTypeID.restype = ctypes.c_ulong
    cf.CFRelease.argtypes = [vp]
    cf.CFRelease.restype = None
    cf.CFPreferencesCopyAppValue.argtypes = [vp, vp]
    cf.CFPreferencesCopyAppValue.restype = vp
    cf.CFPreferencesSetAppValue.argtypes = [vp, vp, vp]
    cf.CFPreferencesSetAppValue.restype = None
    cf.CFPreferencesAppSynchronize.argtypes = [vp]
    cf.CFPreferencesAppSynchronize.restype = ctypes.c_ubyte

    any_app = vp.in_dll(cf, "kCFPreferencesAnyApplication")
    bool_true = vp.in_dll(cf, "kCFBooleanTrue")
    bool_false = vp.in_dll(cf, "kCFBooleanFalse")
    if not (any_app.value and bool_true.value and bool_false.value):
        msg = "Failed to load required CoreFoundation preference constants."
        raise OSError(msg)
    return _CoreFoundation(
        lib=cf,
        any_application=any_app,
        bool_true=bool_true,
        bool_false=bool_false,
    )


def _cf_string(cf: _CoreFoundation, text: str) -> ctypes.c_void_p:
    raw = cf.lib.CFStringCreateWithCString(None, text.encode("utf-8"), _CF_STRING_ENCODING_UTF8)
    if not raw:
        msg = f"Failed to allocate CoreFoundation string for {text!r}."
        raise OSError(msg)
    return ctypes.c_void_p(raw)


def _cf_string_to_str(cf: _CoreFoundation, value: ctypes.c_void_p) -> str | None:
    if cf.lib.CFGetTypeID(value) != cf.lib.CFStringGetTypeID():
        return None
    length = int(cf.lib.CFStringGetLength(value))
    max_size = int(cf.lib.CFStringGetMaximumSizeForEncoding(length, _CF_STRING_ENCODING_UTF8)) + 1
    if max_size <= 0:
        return None
    buf = ctypes.create_string_buffer(max_size)
    if not cf.lib.CFStringGetCString(value, buf, max_size, _CF_STRING_ENCODING_UTF8):
        return None
    return buf.value.decode("utf-8")


def _read_macos_period_substitution() -> bool | None:
    if sys.platform != "darwin":
        return None
    cf = _load_core_foundation()
    key = _cf_string(cf, _PREF_KEY_PERIOD_SUBSTITUTION)
    value_ptr: ctypes.c_void_p | None = None
    try:
        raw_value = cf.lib.CFPreferencesCopyAppValue(key, cf.any_application)
        if not raw_value:
            return None
        value_ptr = ctypes.c_void_p(raw_value)
        type_id = cf.lib.CFGetTypeID(value_ptr)
        if type_id == cf.lib.CFBooleanGetTypeID():
            return bool(cf.lib.CFBooleanGetValue(value_ptr))
        if type_id == cf.lib.CFNumberGetTypeID():
            number = ctypes.c_int64(0)
            if cf.lib.CFNumberGetValue(value_ptr, _CF_NUMBER_SINT64_TYPE, ctypes.byref(number)):
                return bool(number.value)
        return None
    finally:
        if value_ptr is not None:
            cf.lib.CFRelease(value_ptr)
        cf.lib.CFRelease(key)


def _write_macos_period_substitution(enabled: bool | None) -> None:
    if sys.platform != "darwin":
        return
    cf = _load_core_foundation()
    key = _cf_string(cf, _PREF_KEY_PERIOD_SUBSTITUTION)
    try:
        cf_value = None if enabled is None else (cf.bool_true if enabled else cf.bool_false)
        cf.lib.CFPreferencesSetAppValue(key, cf_value, cf.any_application)
        if not cf.lib.CFPreferencesAppSynchronize(cf.any_application):
            msg = "CFPreferencesAppSynchronize failed for NSGlobalDomain."
            raise OSError(msg)
    finally:
        cf.lib.CFRelease(key)


def _read_macos_restore_marker() -> str | None:
    if sys.platform != "darwin":
        return None
    cf = _load_core_foundation()
    key = _cf_string(cf, _RESTORE_KEY)
    domain: ctypes.c_void_p | None = None
    value_ptr: ctypes.c_void_p | None = None
    try:
        domain = _cf_string(cf, _RESTORE_DOMAIN)
        raw_value = cf.lib.CFPreferencesCopyAppValue(key, domain)
        if not raw_value:
            return None
        value_ptr = ctypes.c_void_p(raw_value)
        return _cf_string_to_str(cf, value_ptr)
    finally:
        if value_ptr is not None:
            cf.lib.CFRelease(value_ptr)
        if domain is not None:
            cf.lib.CFRelease(domain)
        cf.lib.CFRelease(key)


def _write_macos_restore_marker(marker: str | None) -> None:
    if sys.platform != "darwin":
        return
    cf = _load_core_foundation()
    key = _cf_string(cf, _RESTORE_KEY)
    domain: ctypes.c_void_p | None = None
    cf_value: ctypes.c_void_p | None = None
    try:
        domain = _cf_string(cf, _RESTORE_DOMAIN)
        if marker is not None:
            cf_value = _cf_string(cf, marker)
        cf.lib.CFPreferencesSetAppValue(key, cf_value, domain)
        if not cf.lib.CFPreferencesAppSynchronize(domain):
            msg = f"CFPreferencesAppSynchronize failed for {_RESTORE_DOMAIN}."
            raise OSError(msg)
    finally:
        if cf_value is not None:
            cf.lib.CFRelease(cf_value)
        if domain is not None:
            cf.lib.CFRelease(domain)
        cf.lib.CFRelease(key)


def needs_period_substitution_guard(text: str) -> bool:
    """Return True if typing ``text`` could trigger macOS double-space period substitution."""
    return " " in text


class PeriodSubstitutionGuard:
    """Ref-counted, crash-safe guard that temporarily disables macOS double-space period substitution."""

    def __init__(
        self,
        *,
        read_enabled: Callable[[], bool | None] | None = None,
        write_enabled: Callable[[bool | None], None] | None = None,
        read_restore_marker: Callable[[], str | None] | None = None,
        write_restore_marker: Callable[[str | None], None] | None = None,
    ) -> None:
        self._uses_native_backend = (
            read_enabled is None
            and write_enabled is None
            and read_restore_marker is None
            and write_restore_marker is None
        )
        self._read_enabled = read_enabled or _read_macos_period_substitution
        self._write_enabled = write_enabled or _write_macos_period_substitution
        self._read_restore_marker = read_restore_marker or _read_macos_restore_marker
        self._write_restore_marker = write_restore_marker or _write_macos_restore_marker
        self._lock = threading.Lock()
        self._count = 0
        self._overridden = False
        self._prior_value: bool | None = None

    def _is_noop_platform(self) -> bool:
        return self._uses_native_backend and sys.platform != "darwin"

    def _recover_if_needed_locked(self) -> bool:
        if self._count > 0:
            return False
        try:
            marker = self._read_restore_marker()
        except Exception:
            logger.warning("desktop_period_guard_recovery_read_failed", exc_info=True)
            return False
        if marker == _RESTORE_MARKER_TRUE:
            restore_value: bool | None = True
        elif marker == _RESTORE_MARKER_UNSET:
            restore_value = None
        else:
            if marker is not None:
                logger.warning("desktop_period_guard_unknown_restore_marker", marker=marker)
            return False
        try:
            self._write_enabled(restore_value)
        except Exception:
            logger.warning("desktop_period_guard_recovery_restore_failed", marker=marker, exc_info=True)
            return False
        try:
            self._write_restore_marker(None)
        except Exception:
            logger.warning("desktop_period_guard_recovery_marker_clear_failed", marker=marker, exc_info=True)
            return False
        return True

    def _disable_if_enabled_locked(self) -> None:
        self._recover_if_needed_locked()
        self._overridden = False
        self._prior_value = None
        try:
            current = self._read_enabled()
        except Exception:
            logger.warning("desktop_period_guard_read_failed", exc_info=True)
            return
        if current is False:
            return
        marker = _RESTORE_MARKER_TRUE if current is True else _RESTORE_MARKER_UNSET
        try:
            self._write_restore_marker(marker)
        except Exception:
            logger.warning("desktop_period_guard_marker_write_failed", exc_info=True)
            return
        try:
            self._write_enabled(False)
        except Exception:
            logger.warning("desktop_period_guard_disable_failed", exc_info=True)
            try:
                self._write_restore_marker(None)
            except Exception:
                logger.warning("desktop_period_guard_marker_cleanup_failed", exc_info=True)
            return
        self._overridden = True
        self._prior_value = current

    def acquire(self) -> None:
        """Acquire or increment the period-substitution suppression guard."""
        if self._is_noop_platform():
            return
        with self._lock:
            if self._count == 0:
                self._disable_if_enabled_locked()
            self._count += 1

    def release(self, *, force_all: bool = False) -> None:
        """Decrement the reference count (or force-clear on teardown) and restore once idle."""
        if self._is_noop_platform():
            return
        with self._lock:
            should_restore = False
            if force_all:
                self._count = 0
                should_restore = self._overridden
            elif self._count > 0:
                self._count -= 1
                if self._count == 0:
                    should_restore = self._overridden
            if not should_restore:
                return
            prior_value = self._prior_value
            self._overridden = False
            self._prior_value = None
            try:
                self._write_enabled(prior_value)
            except Exception:
                logger.warning("desktop_period_guard_restore_failed", exc_info=True)
                return
            try:
                self._write_restore_marker(None)
            except Exception:
                logger.warning("desktop_period_guard_marker_clear_failed", exc_info=True)

    def __enter__(self) -> PeriodSubstitutionGuard:
        """Acquire on context entry."""
        self.acquire()
        return self

    def __exit__(self, *_: object) -> None:
        """Release on context exit."""
        self.release()
