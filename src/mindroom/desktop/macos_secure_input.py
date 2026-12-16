"""Detect macOS Secure Event Input so synthetic keyboard actions fail with actionable errors."""

from __future__ import annotations

import ctypes
import sys
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

from mindroom.desktop.os_safety import DesktopGUIError
from mindroom.logging_config import get_logger

logger = get_logger(__name__)

_HITOOLBOX_PATH = "/System/Library/Frameworks/Carbon.framework/Versions/A/Frameworks/HIToolbox.framework/HIToolbox"
_CARBON_PATH = "/System/Library/Frameworks/Carbon.framework/Carbon"
_FRAMEWORK_PATHS: tuple[str, ...] = (_HITOOLBOX_PATH, _CARBON_PATH)
_SECURE_INPUT_SYMBOL = "IsSecureEventInputEnabled"
_SECURE_INPUT_PID_KEY = "kCGSSessionSecureInputPID"
_SECURE_INPUT_PID_ALT_KEY = "CGSSessionSecureInputPID"

_libs: dict[str, Any] = {}
_symbols: dict[str, Any] = {}


@dataclass(frozen=True, slots=True)
class SecureInputState:
    """Snapshot of macOS Secure Event Input state and its best-effort owning PID."""

    enabled: bool
    owner_pid: int | None = None


def _load_library(path: str) -> Any:  # noqa: ANN401 - Dynamic ctypes handle for macOS system frameworks.
    if path not in _libs:
        try:
            _libs[path] = ctypes.CDLL(path)
        except OSError:
            _libs[path] = None
    return _libs[path]


def _resolve_secure_input_fn() -> Any:  # noqa: ANN401 - Dynamic ctypes callable for IsSecureEventInputEnabled.
    if _SECURE_INPUT_SYMBOL in _symbols:
        return _symbols[_SECURE_INPUT_SYMBOL]
    for path in _FRAMEWORK_PATHS:
        lib = _load_library(path)
        fn = getattr(lib, _SECURE_INPUT_SYMBOL, None) if lib is not None else None
        if fn is None:
            continue
        with suppress(AttributeError):
            fn.argtypes = []
            fn.restype = ctypes.c_bool
        _symbols[_SECURE_INPUT_SYMBOL] = fn
        return fn
    _symbols[_SECURE_INPUT_SYMBOL] = None
    return None


def _load_quartz() -> Any:  # noqa: ANN401 - Optional PyObjC exposes a dynamic framework module.
    import Quartz  # noqa: PLC0415

    return Quartz


def _parse_positive_pid(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    pid = int(value)
    return pid if pid > 0 else None


def _resolve_secure_input_owner_pid() -> int | None:
    try:
        quartz = _load_quartz()
        info = quartz.CGSessionCopyCurrentDictionary()
    except Exception:
        logger.debug("desktop_secure_input_owner_pid_lookup_failed", exc_info=True)
        return None
    if not isinstance(info, Mapping):
        return None
    pid_key = getattr(quartz, _SECURE_INPUT_PID_KEY, _SECURE_INPUT_PID_KEY)
    for key in (pid_key, _SECURE_INPUT_PID_KEY, _SECURE_INPUT_PID_ALT_KEY):
        if (pid := _parse_positive_pid(info.get(key))) is not None:
            return pid
    return None


def secure_input_state() -> SecureInputState:
    """Return whether macOS Secure Event Input is active and its best-effort owner PID."""
    if sys.platform != "darwin":
        return SecureInputState(enabled=False)
    fn = _resolve_secure_input_fn()
    if fn is None:
        return SecureInputState(enabled=False)
    try:
        enabled = bool(fn())
    except Exception:
        logger.warning("desktop_secure_input_check_failed", exc_info=True)
        return SecureInputState(enabled=False)
    if not enabled:
        return SecureInputState(enabled=False)
    return SecureInputState(enabled=True, owner_pid=_resolve_secure_input_owner_pid())


def ensure_not_secure_input(*, state: SecureInputState | None = None) -> None:
    """Raise ``DesktopGUIError`` when macOS Secure Event Input blocks synthetic keyboard input."""
    resolved = secure_input_state() if state is None else state
    if not resolved.enabled:
        return
    if resolved.owner_pid is not None and resolved.owner_pid > 0:
        msg = (
            f"macOS Secure Event Input is active (PID {resolved.owner_pid}), so keyboard input is blocked. "
            "Unfocus the password field or disable Secure Keyboard Entry and retry."
        )
    else:
        msg = (
            "macOS Secure Event Input is active, so keyboard input is blocked. "
            "Unfocus the password field or disable Secure Keyboard Entry and retry."
        )
    raise DesktopGUIError(msg)


__all__ = [
    "SecureInputState",
    "ensure_not_secure_input",
    "secure_input_state",
]
