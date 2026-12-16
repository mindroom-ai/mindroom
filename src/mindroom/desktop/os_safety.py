"""macOS OS safety guards, credential redaction, and per-app guidance for the desktop bridge."""

from __future__ import annotations

import ctypes
import math
import os
import re
import sys
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable

logger = get_logger(__name__)

_PROTECTED_SECURITY_APP_IDS: frozenset[str] = frozenset(
    {
        "com.apple.SecurityAgent",
        "com.apple.LocalAuthentication.UIAgent",
        "com.apple.LocalAuthenticationRemoteService",
        "com.apple.Passwords",
        "com.apple.keychainaccess",
    },
)
_PROTECTED_SECURITY_APP_IDS_LOWER = frozenset(app_id.lower() for app_id in _PROTECTED_SECURITY_APP_IDS)
# Direct targeting only. Seeing one of these apps does not block primary-screen access.
_PASSWORD_MANAGER_PREFIXES = (
    "com.1password.",
    "com.agilebits.onepassword",
    "com.bitwarden.desktop",
    "com.bitwarden.beta.desktop",
    "org.keepassxc.",
    "com.dashlane.dashlane",
    "me.proton.pass.",
    "in.sinew.enpass",
)
_PROTECTED_WINDOW_OWNER_NAMES: dict[str, str] = {
    "securityagent": "com.apple.SecurityAgent",
    "localauthenticationuiagent": "com.apple.LocalAuthentication.UIAgent",
    "localauthenticationremoteservice": "com.apple.LocalAuthenticationRemoteService",
    "passwords": "com.apple.Passwords",
    "keychain access": "com.apple.keychainaccess",
}
_SECURITY_CHECK_UNAVAILABLE = "<unverified>"

OBSERVATION_STOPPED_ERROR = "Desktop access stopped before a new observation could be taken."
SCREEN_LOCKED_ERROR = "Screen is locked. Unlock the Mac before running desktop GUI actions."
USER_INTERRUPTED_ERROR = "Control interrupted by user pressing Esc — re-observe before asking to resume"
MINDROOM_SYNTHETIC_EVENT_USER_DATA = 0x4D524454  # ASCII "MRDT" tag stamped on MindRoom synthetic CGEvents.


@dataclass(frozen=True, slots=True)
class AppAccessRefusal:
    """A policy denial that downstream callers can distinguish from an operation failure."""

    reason: Literal[
        "screen_locked",
        "protected_app",
        "allowlist",
        "computer_control_ended",
        "desktop_stopped",
        "caller_not_allowed",
    ]
    message: str

    def __str__(self) -> str:
        """Render the user-facing denial."""
        return self.message


class DesktopGUIError(RuntimeError):
    """Keep app-policy denials typed across accessibility and provider error boundaries."""

    def __init__(self, error: str | AppAccessRefusal) -> None:
        self.refusal = error if isinstance(error, AppAccessRefusal) else None
        super().__init__(str(error))


class DesktopInputOutcomeUnknownError(DesktopGUIError):
    """Native input may have been delivered before the operation failed."""


class UserInterruptedError(RuntimeError):
    """Raised when physical Esc interrupts an in-flight desktop input action."""

    def __init__(self, *, input_sent: bool = False, partial: bool = False) -> None:
        super().__init__(USER_INTERRUPTED_ERROR)
        self.input_sent = input_sent or partial
        self.action_outcome: Literal["partial", "unknown", "not_sent"] = (
            "partial" if partial else "unknown" if input_sent else "not_sent"
        )


_IOKIT_PATH = "/System/Library/Frameworks/IOKit.framework/IOKit"
_CF_PATH = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"

_BEARER_VALUE = r"(?=[A-Za-z0-9._~+/=-]*[0-9._+/=-])[A-Za-z0-9._~+/=-]{8,}|[A-Za-z0-9._~+/=-]{20,}"
_SK_PREFIXED = r"sk-(?:proj-|ant-|svcacct-|live-|test-)(?=[A-Za-z0-9_-]*[0-9])[A-Za-z0-9_-]{12,}"
_SK_BARE = r"sk-(?=[A-Za-z0-9]*[0-9])(?=[A-Za-z0-9]*[A-Za-z])[A-Za-z0-9]{20,}"
_API_KEY_BODY = (
    rf"{_SK_PREFIXED}|{_SK_BARE}|sk_(?:live|test)_[A-Za-z0-9]{{16,}}"
    r"|gh[pousr]_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{16,}|xox[baprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{20,}"
)
_PEM_KEY_RE = (
    r"-----BEGIN [A-Z0-9 ]{0,40}PRIVATE KEY(?: BLOCK)?-----[\s\S]*?"
    r"(?:-----END [A-Z0-9 ]{0,40}PRIVATE KEY(?: BLOCK)?-----|\Z)"
)
_STATIC_REDACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(_PEM_KEY_RE), "[REDACTED_PRIVATE_KEY]"),
    (re.compile(rf"(?i)\bBearer\s+(?:{_BEARER_VALUE})"), "[REDACTED_BEARER]"),
    (re.compile(r"(?<![A-Z0-9])(?:AKIA|ASIA)[0-9A-Z]{16}(?![A-Z0-9])"), "[REDACTED_AWS_KEY]"),
    (re.compile(rf"(?<![A-Za-z0-9_-])(?:{_API_KEY_BODY})(?![A-Za-z0-9_-])"), "[REDACTED_API_KEY]"),
    (
        re.compile(r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+(?![A-Za-z0-9_-])"),
        "[REDACTED_JWT]",
    ),
)
_ASSIGNMENT_NAME_PATTERN = (
    r"(?:[A-Z0-9]+[_-])*(?:password|passwd|secret|api[_-]?key|access[_-]?token|"
    r"auth[_-]?token|refresh[_-]?token|private[_-]?key|client[_-]?secret)"
    r"(?:[_-](?:key|token|value|val|hash|pass|pwd|secret|access_key|id))?"
)
# If the closing quote opens a nested assignment, redact through the end of that line.
_SECRET_ASSIGN_RE = re.compile(
    rf"(?i)(\b{_ASSIGNMENT_NAME_PATTERN}(\s*[:=]\s*))"
    rf"(?:([\"'])((?:(?!\3)[^\r\n])*?(?P<nested>\b{_ASSIGNMENT_NAME_PATTERN}[^\S\r\n]*[:=][^\S\r\n]*)|"
    r"(?:(?!\3)[^\r\n]){8,})\3(?(nested)[^\r\n]*)|([^\s\"'`,;}{]{8,}))",
)
_DOTTED_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+$")
_CREDIT_CARD_RE = re.compile(r"(?<![0-9A-Za-z])(?:\d[ -]?){12,18}\d(?![0-9A-Za-z])")
_BENIGN_PLACEHOLDERS = frozenset(
    {"required", "optional", "disabled", "enabled", "unchanged", "placeholder", "redacted"},
)
_MASK_CHARS = frozenset({"•", "*", "●"})
_SECRET_PUNCT = frozenset("/+=$!@#%^&*~")

_MESSAGING_APP_HINT = (
    "Messaging hint: Return/Enter sends immediately; avoid bare \\n while drafting, "
    "verify the active chat/recipient before typing, and confirm with the user before sending."
)
_MAIL_APP_HINT = (
    "Mail hint: verify To, CC, and Subject and focus the message body before typing; "
    "confirm with the user before sending."
)
_TERMINAL_APP_HINT = (
    "Terminal hint: prefer the desktop shell tool for running commands and reading full output; "
    "confirm with the user before running destructive or irreversible commands."
)
_CODE_EDITOR_HINT = (
    "Code editor hint: prefer desktop file/shell tools for reading or editing files; "
    "in the UI, use the app menus for commands instead of fragile sidebar tree clicks."
)
_SPREADSHEET_APP_HINT = (
    "Spreadsheet hint: select an exact cell or formula bar before typing, commit entries with Return or Tab, "
    "and avoid bare \\n inside cell input."
)
_DOCUMENT_DECK_APP_HINT = (
    "Document/slide hint: click the target body, text box, or slide canvas before typing, "
    "and verify layout or formatting changes via fresh state or screenshot."
)
_NON_CHROMIUM_BROWSER_HINT = (
    "Browser hint: non-Chromium browsers cannot be driven by the desktop browser target; "
    "use Cmd+L to focus the address bar, wait for pages to load, and confirm before form submissions or logins."
)
_ELECTRON_WORKSPACE_HINT = (
    "Workspace hint: custom web views often expose sparse AX trees; try a command palette (Cmd+K where supported), "
    "focus the target editor before typing, and verify edits via fresh state or screenshot."
)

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
    "com.apple.MobileSMS": _MESSAGING_APP_HINT,
    "com.hnc.Discord": _MESSAGING_APP_HINT,
    "ru.keepcoder.Telegram": _MESSAGING_APP_HINT,
    "net.whatsapp.WhatsApp": _MESSAGING_APP_HINT,
    "com.apple.mail": _MAIL_APP_HINT,
    "com.microsoft.Outlook": _MAIL_APP_HINT,
    "com.apple.Terminal": _TERMINAL_APP_HINT,
    "com.googlecode.iterm2": _TERMINAL_APP_HINT,
    "com.mitchellh.ghostty": _TERMINAL_APP_HINT,
    "dev.warp.Warp-Stable": _TERMINAL_APP_HINT,
    "com.microsoft.VSCode": _CODE_EDITOR_HINT,
    "com.todesktop.230313mzl4w4u92": _CODE_EDITOR_HINT,
    "com.microsoft.Excel": _SPREADSHEET_APP_HINT,
    "com.apple.iWork.Pages": _DOCUMENT_DECK_APP_HINT,
    "com.apple.iWork.Keynote": _DOCUMENT_DECK_APP_HINT,
    "com.apple.Notes": (
        "Notes hint: verify the selected note in the sidebar and click inside the note body before typing, "
        "since Return in the note list can change focus instead of inserting text."
    ),
    "com.apple.iCal": (
        "Calendar hint: verify the date, time zone, target calendar, and attendees before saving, "
        "and confirm with the user before sending invites or deleting events."
    ),
    "com.apple.Preview": (
        "Preview hint: prefer desktop file tools for reading text from local files; "
        "rendered PDF and image pages expose sparse AX trees, so verify annotations or selections via screenshot."
    ),
    "com.apple.Safari": _NON_CHROMIUM_BROWSER_HINT,
    "org.mozilla.firefox": _NON_CHROMIUM_BROWSER_HINT,
    "com.figma.Desktop": (
        "Canvas hint: design canvases render outside the AX tree; inspect visual positions via screenshot, "
        "use keyboard shortcuts or the layers panel to select objects, and verify changes visually."
    ),
    "md.obsidian": _ELECTRON_WORKSPACE_HINT,
    "com.linear": _ELECTRON_WORKSPACE_HINT,
    "com.apple.systempreferences": (
        "System Settings hint: panes load asynchronously and some toggles require authentication; "
        "use the search field to locate a pane and confirm with the user before changing system or privacy settings."
    ),
}


def _load_quartz() -> Any:  # noqa: ANN401 - Optional PyObjC exposes a dynamic framework module.
    import Quartz  # noqa: PLC0415

    return Quartz


def _load_appkit() -> Any:  # noqa: ANN401 - Optional PyObjC exposes a dynamic framework module.
    import AppKit  # noqa: PLC0415

    return AppKit


def is_protected_system_app(bundle_id: str) -> bool:
    """Return whether ``bundle_id`` is a hard-blocked macOS security or credential UI."""
    return bundle_id.strip().lower() in _PROTECTED_SECURITY_APP_IDS_LOWER


def is_protected_app(bundle_id: str) -> bool:
    """Return whether an app is blocked from direct targeting, regardless of control scope."""
    normalized = bundle_id.strip().lower()
    return normalized in _PROTECTED_SECURITY_APP_IDS_LOWER or normalized.startswith(_PASSWORD_MANAGER_PREFIXES)


def protected_security_app_error(bundle_id: str, *, via_primary_screen: bool = False) -> str:
    """Return a clear refusal for direct app targeting or the primary-screen visibility guard."""
    if bundle_id == _SECURITY_CHECK_UNAVAILABLE:
        return "Primary-screen access is blocked because macOS could not verify whether a protected security app is visible."
    if via_primary_screen:
        return (
            f"Primary-screen access is blocked while protected macOS security app {bundle_id!r} "
            "is frontmost or visible on screen."
        )
    kind = "macOS security app" if is_protected_system_app(bundle_id) else "password manager"
    return f"Desktop application {bundle_id!r} is a protected {kind} and cannot be observed or controlled."


def _resolve_owner_bundle_id(
    info: Mapping[object, Any],
    pid_key: object,
    name_key: object,
    pid_to_bundle: dict[int, str],
    appkit: Any,  # noqa: ANN401
) -> str | None:
    if isinstance(owner_pid := info.get(pid_key), int):
        pid = int(owner_pid)
        if pid in pid_to_bundle:
            return pid_to_bundle[pid]
        running_cls = getattr(appkit, "NSRunningApplication", None) if appkit is not None else None
        lookup = (
            getattr(running_cls, "runningApplicationWithProcessIdentifier_", None) if running_cls is not None else None
        )
        if callable(lookup) and (app := lookup(pid)) is not None and isinstance(bid := app.bundleIdentifier(), str):
            pid_to_bundle[pid] = bid
            return bid
    owner_name = info.get(name_key)
    return _PROTECTED_WINDOW_OWNER_NAMES.get(owner_name.strip().lower()) if isinstance(owner_name, str) else None


def _is_visible_window(info: Mapping[object, Any], alpha_key: object, bounds_key: object) -> bool:
    alpha = info.get(alpha_key, 1.0)
    if isinstance(alpha, (int, float)) and float(alpha) <= 0.0:
        return False
    bounds = info.get(bounds_key)
    return not (
        isinstance(bounds, Mapping) and (float(bounds.get("Width", 1)) <= 0 or float(bounds.get("Height", 1)) <= 0)
    )


def _find_onscreen_protected_window(
    quartz_loader: Callable[[], Any] | None,
    pid_to_bundle: dict[int, str],
    appkit: Any,  # noqa: ANN401
) -> str | None:
    try:
        quartz = (quartz_loader or _load_quartz)()
        opts = int(quartz.kCGWindowListOptionOnScreenOnly) | int(quartz.kCGWindowListExcludeDesktopElements)
        windows = quartz.CGWindowListCopyWindowInfo(opts, int(getattr(quartz, "kCGNullWindowID", 0))) or ()
        pid_key = getattr(quartz, "kCGWindowOwnerPID", "kCGWindowOwnerPID")
        name_key = getattr(quartz, "kCGWindowOwnerName", "kCGWindowOwnerName")
        alpha_key = getattr(quartz, "kCGWindowAlpha", "kCGWindowAlpha")
        bounds_key = getattr(quartz, "kCGWindowBounds", "kCGWindowBounds")
        for info in windows:
            if not _is_visible_window(info, alpha_key, bounds_key):
                continue
            bid = _resolve_owner_bundle_id(info, pid_key, name_key, pid_to_bundle, appkit)
            if bid is not None and is_protected_system_app(bid):
                return bid
    except Exception:
        logger.warning("desktop_protected_app_window_check_failed", exc_info=True)
        return _SECURITY_CHECK_UNAVAILABLE
    return None


def find_visible_protected_security_app(
    *,
    appkit_loader: Callable[[], Any] | None = None,
    quartz_loader: Callable[[], Any] | None = None,
) -> str | None:
    """Return a protected macOS security bundle ID if one is frontmost or has a visible on-screen window."""
    if appkit_loader is None and quartz_loader is None and sys.platform != "darwin":
        return None
    appkit: Any = None
    pid_to_bundle: dict[int, str] = {}
    if appkit_loader is not None or sys.platform == "darwin":
        try:
            appkit = (appkit_loader or _load_appkit)()
            workspace = appkit.NSWorkspace.sharedWorkspace()
            on_main_thread = threading.current_thread() is threading.main_thread()
            if on_main_thread:
                frontmost = workspace.frontmostApplication()
                if (
                    frontmost is not None
                    and isinstance(bid := frontmost.bundleIdentifier(), str)
                    and is_protected_system_app(bid)
                ):
                    return bid
            # Apple documents runningApplications and NSRunningApplication reads as thread-safe.
            # Their cached state refreshes on the main run loop, which the bridge pumps.
            for app in workspace.runningApplications() or ():
                if isinstance(bid := app.bundleIdentifier(), str):
                    if not on_main_thread and is_protected_system_app(bid) and app.isActive():
                        return bid
                    pid_to_bundle[int(app.processIdentifier())] = bid
        except Exception:
            logger.warning("desktop_protected_app_frontmost_check_failed", exc_info=True)
            return _SECURITY_CHECK_UNAVAILABLE
    if quartz_loader is not None or sys.platform == "darwin":
        return _find_onscreen_protected_window(quartz_loader, pid_to_bundle, appkit)
    return None


def is_macos_screen_locked() -> bool:
    """Treat an unavailable session as locked on macOS (always ``False`` off macOS)."""
    if sys.platform != "darwin":
        return False
    try:
        info = _load_quartz().CGSessionCopyCurrentDictionary()
        # An unlocked graphical session normally omits the lock key.
        return not info or bool(info.get("CGSSessionScreenIsLocked", False))
    except Exception:
        logger.warning("desktop_screen_lock_check_failed", exc_info=True)
        return True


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
    prefix, sep, quoted, quoted_value, nested, bare_value = match.groups()
    quote = quoted or ""
    value = quoted_value if quoted else bare_value
    if (
        re.fullmatch(r"\[REDACTED_[A-Z_]+\]", value) is not None
        or value.lower() in _BENIGN_PLACEHOLDERS
        or set(value) <= _MASK_CHARS
        or _DOTTED_IDENT_RE.fullmatch(value) is not None
    ):
        return match.group(0)
    has_digit = any(ch.isdigit() for ch in value)
    has_punct = any(ch in _SECRET_PUNCT for ch in value)
    has_sep = "_" in value or "-" in value
    is_tight_eq = sep == "="
    looks_secret = (
        nested is not None
        or "[REDACTED_" in value  # A token rule may have masked only part of this assignment.
        or has_digit
        or has_punct
        or (bool(quote) and (has_sep or len(value) >= 12 or any(ch.isspace() for ch in value)))
        or (is_tight_eq and (has_sep or len(value) >= 16))
    )
    return f"{prefix}{quote}[REDACTED_SECRET]{quote}" if looks_secret else match.group(0)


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
    """Stamp a synthetic macOS CGEvent so the Esc kill-switch ignores MindRoom input."""
    if callable(set_field := getattr(quartz, "CGEventSetIntegerValueField", None)):
        set_field(event, int(getattr(quartz, "kCGEventSourceUserData", 42)), MINDROOM_SYNTHETIC_EVENT_USER_DATA)


def _is_physical_escape_event(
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
    """Pass-through macOS CGEventTap watcher (Accessibility permission) that fires ``on_escape`` on physical Esc."""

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
        self._lock, self._active, self._generation, self._last_trigger = threading.Lock(), False, 0, -math.inf
        self._thread: threading.Thread | None = None
        self._run_loop: object | None = None
        self._tap: object | None = None

    def start(self) -> bool:
        """Arm the Esc monitor on a daemon thread; graceful no-op off macOS or without Accessibility tap permission."""
        if self._quartz_loader is None and sys.platform != "darwin":
            return False
        with self._lock:
            if self._active and self._tap is not None:
                return True
            self._generation += 1
            generation = self._generation
            self._active, self._tap, self._run_loop = True, None, None
            ready = threading.Event()
            thread = threading.Thread(
                target=self._run_tap_loop,
                args=(generation, ready),
                name="escape-monitor",
                daemon=True,
            )
            self._thread = thread
        thread.start()
        ready.wait(timeout=1.0)
        with self._lock:
            return self._active and self._generation == generation and self._tap is not None

    def stop(self, *, wait: bool = False) -> None:
        """Disarm the monitor and signal its CFRunLoop to stop; only joins when ``wait=True``."""
        with self._lock:
            self._active = False
            self._generation += 1
            run_loop, thread = self._run_loop, self._thread
            self._tap = self._run_loop = self._thread = None
        if run_loop is not None:
            try:
                (self._quartz_loader or _load_quartz)().CFRunLoopStop(run_loop)
            except Exception:
                logger.warning("desktop_escape_monitor_stop_failed", exc_info=True)
        if wait and thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)

    def handle_event(
        self,
        event_type: int,
        event: object,
        *,
        quartz: Any,  # noqa: ANN401
        tap: object | None = None,
        generation: int | None = None,
    ) -> object:
        """Process one tapped event: re-enable disabled taps and fire debounced Esc callbacks, returning event."""
        try:
            disabled = (
                int(getattr(quartz, "kCGEventTapDisabledByTimeout", 0xFFFFFFFE)),
                int(getattr(quartz, "kCGEventTapDisabledByUserInput", 0xFFFFFFFF)),
            )
            if event_type in disabled:
                with self._lock:
                    is_current = self._active and (generation is None or self._generation == generation)
                    active_tap = (tap if tap is not None else self._tap) if is_current else None
                if active_tap is not None:
                    quartz.CGEventTapEnable(active_tap, True)
                return event
            if _is_physical_escape_event(quartz, event_type, event):
                with self._lock:
                    now = self._monotonic_clock()
                    is_current = self._active and (generation is None or self._generation == generation)
                    should_fire = is_current and now - self._last_trigger >= self._debounce_seconds
                    if should_fire:
                        self._last_trigger = now
                if should_fire:
                    try:
                        self._on_escape()
                    except Exception:
                        logger.exception("desktop_escape_interrupt_callback_failed")
        except Exception:
            logger.exception("desktop_escape_event_handler_failed")
        return event

    def _run_tap_loop(self, generation: int, ready: threading.Event) -> None:
        quartz: Any = None
        tap = source = run_loop = None
        try:
            quartz = (self._quartz_loader or _load_quartz)()
            tap_option = int(getattr(quartz, "kCGEventTapOptionDefault", 0))
            tap = quartz.CGEventTapCreate(
                quartz.kCGHIDEventTap,
                quartz.kCGHeadInsertEventTap,
                tap_option,
                quartz.CGEventMaskBit(quartz.kCGEventKeyDown),
                lambda _p, etype, ev, _r: self.handle_event(etype, ev, quartz=quartz, tap=tap, generation=generation),
                None,
            )
            if tap is None:
                logger.warning("desktop_escape_tap_unavailable")
                return
            source, run_loop = quartz.CFMachPortCreateRunLoopSource(None, tap, 0), quartz.CFRunLoopGetCurrent()
            quartz.CFRunLoopAddSource(run_loop, source, quartz.kCFRunLoopCommonModes)
            quartz.CGEventTapEnable(tap, True)
            with self._lock:
                if not self._active or self._generation != generation:
                    return
                self._tap, self._run_loop = tap, run_loop
            ready.set()
            quartz.CFRunLoopRun()
        except Exception:
            logger.warning("desktop_escape_monitor_failed", exc_info=True)
        finally:
            ready.set()
            with self._lock:
                if self._generation == generation:
                    self._tap = self._run_loop = None
                    self._active = False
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
    "OBSERVATION_STOPPED_ERROR",
    "SCREEN_LOCKED_ERROR",
    "USER_INTERRUPTED_ERROR",
    "AppAccessRefusal",
    "DesktopGUIError",
    "DesktopInputOutcomeUnknownError",
    "DisplaySleepAssertion",
    "EscapeInterruptMonitor",
    "UserInterruptedError",
    "find_visible_protected_security_app",
    "is_macos_screen_locked",
    "is_protected_app",
    "is_protected_system_app",
    "per_app_guidance_hint",
    "protected_security_app_error",
    "redact_sensitive_text",
    "tag_macos_synthetic_event",
]
