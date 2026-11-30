"""macOS OS safety guards, credential redaction, and per-app guidance for the desktop bridge."""

from __future__ import annotations

import ctypes
import math
import os
import re
import sys
import threading
import time
from typing import TYPE_CHECKING, Any

from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable

logger = get_logger(__name__)

PROTECTED_SECURITY_APP_IDS: frozenset[str] = frozenset(
    {
        "com.apple.SecurityAgent",
        "com.apple.LocalAuthentication.UIAgent",
        "com.apple.LocalAuthenticationRemoteService",
        "com.apple.Passwords",
        "com.apple.keychainaccess",
    },
)
_PROTECTED_SECURITY_APP_IDS_LOWER = frozenset(app_id.lower() for app_id in PROTECTED_SECURITY_APP_IDS)

SCREEN_LOCKED_ERROR = "Screen is locked. Unlock the Mac before running desktop GUI actions."
USER_INTERRUPTED_ERROR = "Control revoked by user pressing Esc — re-observe before asking to resume"
MINDROOM_SYNTHETIC_EVENT_USER_DATA = 0x4D524454  # ASCII "MRDT" tag stamped on MindRoom synthetic CGEvents.

_IOKIT_PATH = "/System/Library/Frameworks/IOKit.framework/IOKit"
_CF_PATH = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"

_BEARER_VALUE = r"(?=[A-Za-z0-9._~+/=-]*[0-9._+/=-])[A-Za-z0-9._~+/=-]{8,}|[A-Za-z0-9._~+/=-]{20,}"
_API_KEY_BODY = (
    r"sk-(?:proj-|ant-|svcacct-|live-|test-)?[A-Za-z0-9_-]{12,}|sk_(?:live|test)_[A-Za-z0-9]{16,}"
    r"|gh[po]_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{16,}|xox[baprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{20,}"
)
_PEM_KEY_RE = r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
_STATIC_REDACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(_PEM_KEY_RE), "[REDACTED_SECRET]"),
    (re.compile(rf"(?i)\bBearer\s+(?:{_BEARER_VALUE})"), "[REDACTED_BEARER]"),
    (re.compile(r"(?<![A-Z0-9])(?:AKIA|ASIA)[0-9A-Z]{16}(?![A-Z0-9])"), "[REDACTED_AWS_KEY]"),
    (re.compile(rf"(?<![A-Za-z0-9_-])(?:{_API_KEY_BODY})(?![A-Za-z0-9_-])"), "[REDACTED_API_KEY]"),
)
_SECRET_ASSIGN_RE = re.compile(
    r"(?i)(\b[A-Z0-9_]*?(?:password|passwd|secret|api[_-]?key|access[_-]?token|"
    r"auth[_-]?token|refresh[_-]?token|private[_-]?key|client[_-]?secret)[A-Z0-9_-]*\s*[:=]\s*)"
    r"([\"']?)([^\s\"'`,;}{]{8,})\2",
)
_CREDIT_CARD_RE = re.compile(r"(?<![0-9A-Za-z])(?:\d[ -]?){12,18}\d(?![0-9A-Za-z])")
_BENIGN_PLACEHOLDERS = frozenset(
    {"required", "optional", "disabled", "enabled", "unchanged", "placeholder", "redacted"},
)
_MASK_CHARS = frozenset({"•", "*", "●"})

_PER_APP_GUIDANCE_HINTS: dict[str, str] = {
    "com.tinyspeck.slackmacgap": (
        "Slack hint: newlines (\\n) or Enter in the composer may send immediately; avoid bare \\n while drafting, "
        "confirm with the user before sending, and focus the channel composer before typing."
    ),
    "notion.id": (
        "Notion hint: block editors often expose sparse AX values; click a target block before typing, "
        "prefer keyboard navigation or slash commands, and verify edits via fresh state or screenshot."
    ),
    "com.apple.iWork.Numbers": (
        "Numbers hint: select an exact cell before typing or editing formulas, confirm entries with Return or Tab, "
        "and avoid bare newlines inside cell input."
    ),
    "com.apple.finder": (
        "Finder hint: prefer read-only desktop folder tools or shell for listing/reading files; "
        "in Finder UI, select an item before acting and confirm before moving to Trash or deleting."
    ),
}


def _load_quartz() -> Any:  # noqa: ANN401 - Optional PyObjC exposes a dynamic framework module.
    import Quartz  # noqa: PLC0415

    return Quartz


def is_protected_system_app(bundle_id: str) -> bool:
    """Return whether ``bundle_id`` is a hard-blocked macOS security or credential UI."""
    return bundle_id.strip().lower() in _PROTECTED_SECURITY_APP_IDS_LOWER


def is_macos_screen_locked() -> bool:
    """Return whether the current macOS graphical session is locked (always ``False`` off macOS)."""
    if sys.platform != "darwin":
        return False
    try:
        info = _load_quartz().CGSessionCopyCurrentDictionary()
    except Exception:
        logger.warning("desktop_screen_lock_check_failed", exc_info=True)
        return False
    return bool(info.get("CGSSessionScreenIsLocked", False)) if info else False


def _create_macos_display_sleep_assertion(reason: str) -> int | None:
    if sys.platform != "darwin":
        return None
    vp, cf, iokit = ctypes.c_void_p, ctypes.CDLL(_CF_PATH), ctypes.CDLL(_IOKIT_PATH)
    cf.CFStringCreateWithCString.argtypes = [vp, ctypes.c_char_p, ctypes.c_uint32]
    cf.CFStringCreateWithCString.restype = vp
    cf.CFRelease.argtypes, cf.CFRelease.restype = [vp], None
    iokit.IOPMAssertionCreateWithDescription.argtypes = [
        *[vp] * 5,
        ctypes.c_double,
        vp,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    iokit.IOPMAssertionCreateWithDescription.restype = ctypes.c_int32
    allocated: list[ctypes.c_void_p] = []
    try:
        for text in ("PreventUserIdleDisplaySleep", "MindRoom Desktop Control", reason):
            if not (raw := cf.CFStringCreateWithCString(None, text.encode("utf-8"), 0x08000100)):
                msg = "Failed to allocate CoreFoundation string for IOKit assertion."
                raise OSError(msg)
            allocated.append(vp(raw))
        assertion_id = ctypes.c_uint32(0)
        args = (allocated[0], allocated[1], None, allocated[2], None, 0.0, None, ctypes.byref(assertion_id))
        if (status := iokit.IOPMAssertionCreateWithDescription(*args)) != 0:
            logger.warning("desktop_display_sleep_assertion_create_failed", status=int(status))
            return None
        return int(assertion_id.value)
    finally:
        for ptr in allocated:
            cf.CFRelease(ptr)


def _release_macos_display_sleep_assertion(assertion_id: int) -> None:
    if sys.platform != "darwin":
        return
    iokit = ctypes.CDLL(_IOKIT_PATH)
    iokit.IOPMAssertionRelease.argtypes, iokit.IOPMAssertionRelease.restype = [ctypes.c_uint32], ctypes.c_int32
    if (status := iokit.IOPMAssertionRelease(ctypes.c_uint32(assertion_id))) != 0:
        logger.warning("desktop_display_sleep_assertion_release_failed", status=int(status))


class DisplaySleepAssertion:
    """Ref-counted IOKit PreventUserIdleDisplaySleep guard; no-op on non-macOS and fault-tolerant."""

    def __init__(
        self,
        *,
        reason: str = "MindRoom desktop control action in progress",
        create_assertion: Callable[[str], int | None] | None = None,
        release_assertion: Callable[[int], None] | None = None,
    ) -> None:
        self._reason = reason
        self._create_assertion = create_assertion or _create_macos_display_sleep_assertion
        self._release_assertion = release_assertion or _release_macos_display_sleep_assertion
        self._lock, self._count = threading.Lock(), 0
        self._assertion_id: int | None = None

    def acquire(self) -> None:
        """Acquire or increment the active display-sleep prevention assertion."""
        with self._lock:
            if self._count == 0:
                try:
                    self._assertion_id = self._create_assertion(self._reason)
                except Exception:
                    logger.warning("desktop_display_sleep_assertion_acquire_error", exc_info=True)
                    self._assertion_id = None
            self._count += 1

    def release(self, *, force_all: bool = False) -> None:
        """Decrement the reference count (or force-clear on teardown) and release once idle."""
        assertion_id: int | None = None
        with self._lock:
            if force_all:
                self._count, assertion_id, self._assertion_id = 0, self._assertion_id, None
            elif self._count > 0:
                self._count -= 1
                if self._count == 0:
                    assertion_id, self._assertion_id = self._assertion_id, None
        if assertion_id is not None:
            try:
                self._release_assertion(assertion_id)
            except Exception:
                logger.warning("desktop_display_sleep_assertion_release_error", exc_info=True)

    def __enter__(self) -> DisplaySleepAssertion:
        """Acquire on context entry."""
        self.acquire()
        return self

    def __exit__(self, *_: object) -> None:
        """Release on context exit."""
        self.release()


def _is_luhn_valid(digits: str) -> bool:
    total, parity = 0, len(digits) % 2
    for idx, ch in enumerate(digits):
        digit = ord(ch) - 48
        total += (digit * 2 - 9 if digit > 4 else digit * 2) if idx % 2 == parity else digit
    return total % 10 == 0


def _replace_secret_assignment(match: re.Match[str]) -> str:
    prefix, quote, value = match.group(1), match.group(2), match.group(3)
    if value.startswith("[REDACTED_") or value.lower() in _BENIGN_PLACEHOLDERS or set(value) <= _MASK_CHARS:
        return match.group(0)
    return f"{prefix}{quote}[REDACTED_SECRET]{quote}"


def _replace_credit_card(match: re.Match[str]) -> str:
    raw = match.group(0)
    if " " in raw and "-" in raw:
        return raw
    digits = raw.replace(" ", "").replace("-", "")
    if not (13 <= len(digits) <= 19) or len(set(digits)) <= 1:
        return raw
    return "[REDACTED_CREDIT_CARD]" if _is_luhn_valid(digits) else raw


def redact_sensitive_text(text: str) -> str:
    """Redact credentials, API keys, Bearer tokens, and Luhn-valid card numbers from UI text."""
    if not text:
        return text
    redacted = text
    for pattern, replacement in _STATIC_REDACTIONS:
        redacted = pattern.sub(replacement, redacted)
    return _CREDIT_CARD_RE.sub(_replace_credit_card, _SECRET_ASSIGN_RE.sub(_replace_secret_assignment, redacted))


def _cg_int(quartz: Any, event: object, attr: str, default_field: int) -> int:  # noqa: ANN401
    return int(quartz.CGEventGetIntegerValueField(event, int(getattr(quartz, attr, default_field))))


def tag_macos_synthetic_event(quartz: Any, event: object) -> None:  # noqa: ANN401 - Dynamic PyObjC module.
    """Stamp a synthetic macOS CGEvent so the passive Esc kill-switch ignores MindRoom input."""
    if callable(set_field := getattr(quartz, "CGEventSetIntegerValueField", None)):
        set_field(event, int(getattr(quartz, "kCGEventSourceUserData", 42)), MINDROOM_SYNTHETIC_EVENT_USER_DATA)


def is_physical_escape_event(
    quartz: Any,  # noqa: ANN401 - Dynamic PyObjC module.
    event_type: int,
    event: object,
    *,
    own_pid: int | None = None,
) -> bool:
    """Return whether a tapped CGEvent is a non-synthetic physical Escape key-down press."""
    pid = os.getpid() if own_pid is None else own_pid
    private_state = int(getattr(quartz, "kCGEventSourceStatePrivate", -1))
    return (
        event_type == quartz.kCGEventKeyDown
        and _cg_int(quartz, event, "kCGKeyboardEventKeycode", 9) == 53
        and _cg_int(quartz, event, "kCGEventSourceUserData", 42) != MINDROOM_SYNTHETIC_EVENT_USER_DATA
        and _cg_int(quartz, event, "kCGEventSourceUnixProcessID", 41) != pid
        and _cg_int(quartz, event, "kCGEventSourceStateID", 45) != private_state
    )


class EscapeInterruptMonitor:
    """Listen-only macOS CGEventTap watcher that fires ``on_escape`` on physical Esc presses."""

    def __init__(
        self,
        on_escape: Callable[[], None],
        *,
        debounce_seconds: float = 0.25,
        monotonic_clock: Callable[[], float] = time.monotonic,
        quartz_loader: Callable[[], Any] | None = None,
    ) -> None:
        self._on_escape, self._debounce_seconds = on_escape, debounce_seconds
        self._monotonic_clock, self._quartz_loader = monotonic_clock, quartz_loader
        self._lock, self._active, self._last_trigger = threading.Lock(), False, -math.inf
        self._thread: threading.Thread | None = None
        self._run_loop: object | None = None
        self._tap: object | None = None

    def start(self) -> bool:
        """Arm the passive Esc monitor on a daemon thread; graceful no-op off macOS or without permission."""
        if self._quartz_loader is None and sys.platform != "darwin":
            return False
        with self._lock:
            if self._active:
                return True
            self._active, ready = True, threading.Event()
            thread = threading.Thread(target=self._run_tap_loop, args=(ready,), name="escape-monitor", daemon=True)
            self._thread = thread
        thread.start()
        ready.wait(timeout=1.0)
        with self._lock:
            return self._active and self._tap is not None

    def stop(self) -> None:
        """Disarm the monitor and stop its CFRunLoop thread cleanly."""
        with self._lock:
            self._active = False
            run_loop, thread, self._thread = self._run_loop, self._thread, None
        if run_loop is not None:
            try:
                (self._quartz_loader or _load_quartz)().CFRunLoopStop(run_loop)
            except Exception:
                logger.warning("desktop_escape_monitor_stop_failed", exc_info=True)
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)

    def handle_event(self, event_type: int, event: object, *, quartz: Any) -> object:  # noqa: ANN401
        """Process one tapped event: re-enable disabled taps and fire debounced Esc callbacks."""
        disabled = (
            int(getattr(quartz, "kCGEventTapDisabledByTimeout", 0xFFFFFFFE)),
            int(getattr(quartz, "kCGEventTapDisabledByUserInput", 0xFFFFFFFF)),
        )
        if event_type in disabled:
            with self._lock:
                tap = self._tap if self._active else None
            if tap is not None:
                quartz.CGEventTapEnable(tap, True)
            return event
        if is_physical_escape_event(quartz, event_type, event):
            with self._lock:
                now = self._monotonic_clock()
                should_fire = self._active and now - self._last_trigger >= self._debounce_seconds
                if should_fire:
                    self._last_trigger = now
            if should_fire:
                try:
                    self._on_escape()
                except Exception:
                    logger.exception("desktop_escape_interrupt_callback_failed")
        return event

    def _run_tap_loop(self, ready: threading.Event) -> None:
        quartz: Any = None
        tap = source = run_loop = None
        try:
            quartz = (self._quartz_loader or _load_quartz)()
            tap = quartz.CGEventTapCreate(
                quartz.kCGHIDEventTap,
                quartz.kCGHeadInsertEventTap,
                quartz.kCGEventTapOptionListenOnly,
                quartz.CGEventMaskBit(quartz.kCGEventKeyDown),
                lambda _p, etype, ev, _r: self.handle_event(etype, ev, quartz=quartz),
                None,
            )
            if tap is None:
                logger.warning("desktop_escape_tap_unavailable")
                with self._lock:
                    self._active = False
                return
            source, run_loop = quartz.CFMachPortCreateRunLoopSource(None, tap, 0), quartz.CFRunLoopGetCurrent()
            quartz.CFRunLoopAddSource(run_loop, source, quartz.kCFRunLoopCommonModes)
            quartz.CGEventTapEnable(tap, True)
            with self._lock:
                if not self._active:
                    return
                self._tap, self._run_loop = tap, run_loop
            ready.set()
            quartz.CFRunLoopRun()
        except Exception:
            logger.warning("desktop_escape_monitor_failed", exc_info=True)
            with self._lock:
                self._active = False
        finally:
            ready.set()
            with self._lock:
                self._tap = self._run_loop = None
            if quartz is not None and tap is not None:
                try:
                    quartz.CGEventTapEnable(tap, False)
                    if run_loop is not None and source is not None:
                        quartz.CFRunLoopRemoveSource(run_loop, source, quartz.kCFRunLoopCommonModes)
                    if callable(invalidate := getattr(quartz, "CFMachPortInvalidate", None)):
                        invalidate(tap)
                except Exception:
                    logger.warning("desktop_escape_monitor_cleanup_failed", exc_info=True)


def per_app_guidance_hint(app_id: str) -> str | None:
    """Return a concise one-line interaction hint for known tricky macOS apps, or ``None``."""
    return _PER_APP_GUIDANCE_HINTS.get(app_id)


__all__ = [
    "MINDROOM_SYNTHETIC_EVENT_USER_DATA",
    "PROTECTED_SECURITY_APP_IDS",
    "SCREEN_LOCKED_ERROR",
    "USER_INTERRUPTED_ERROR",
    "DisplaySleepAssertion",
    "EscapeInterruptMonitor",
    "is_macos_screen_locked",
    "is_physical_escape_event",
    "is_protected_system_app",
    "per_app_guidance_hint",
    "redact_sensitive_text",
    "tag_macos_synthetic_event",
]
