"""Machine-local Matrix desktop command processor."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import sys
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from functools import partial
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from typing import TYPE_CHECKING, Literal, cast
from uuid import uuid4

from mindroom.browser.input_authority import BROWSER_INPUT_GUARD, BrowserInputDeniedError, BrowserInputGuard
from mindroom.desktop import macos_input_monitor
from mindroom.desktop.accessibility import (
    PRIMARY_SCREEN_APP_ID,
    AccessibilityActionOutcomeUnknownError,
    AccessibilityBlockingSheetError,
    AccessibilityError,
    AccessibilityScrollPartialError,
    AccessibilityWindowChangedError,
    BoundedBackoff,
    app_access_refusal,
    app_targetable,
    command_app_scope,
    desktop_app_scope,
    matches_wait_condition,
    state_fingerprint,
)
from mindroom.desktop.browser_contract import (
    BROWSER_OUTCOME_UNKNOWN_WARNING,
    BROWSER_STOP_ACTION,
    PARALLEL_EXPLICIT_TARGETS,
    BrowserImage,
    BrowserProvider,
    BrowserProviderResult,
    PlaywrightActionOutcomeUnknownError,
    PlaywrightBrowserError,
    browser_action_requires_control,
    browser_command_parameters,
    browser_provider_capabilities,
    parallel_browser_target,
)
from mindroom.desktop.command_journal import DesktopCommandJournal, controller_journal_key
from mindroom.desktop.command_parameters import (
    optional_bool_parameter,
    optional_str_parameter,
    reject_unexpected_parameters,
    required_str_parameter,
)
from mindroom.desktop.file_actions import execute_file
from mindroom.desktop.filesystem import DesktopFilesystem, DesktopFilesystemError
from mindroom.desktop.gui_actions import (
    InputAuthority,
    InputMonitorUnavailableError,
    InputRefusedError,
    execute_batch_step,
    execute_fallback_control,
    execute_semantic_control,
    gui_input_scope,
    run_input,
)
from mindroom.desktop.macos_ax_activation import CHROMIUM_APP_IDS
from mindroom.desktop.media import MEDIA_UPLOAD_TIMEOUT_SECONDS, DesktopMediaError, upload_encrypted_media
from mindroom.desktop.observations import (
    DesktopObservations,
    ObservedRootRef,
    ResolvedBatchStep,
    redact_accessibility_state,
)
from mindroom.desktop.os_safety import (
    USER_INTERRUPTED_ERROR,
    AppAccessRefusal,
    DesktopGUIError,
    DesktopInputOutcomeUnknownError,
    DisplaySleepAssertion,
    EscapeInterruptMonitor,
    UserInterruptedError,
    UserTakeoverError,
    per_app_guidance_hint,
)
from mindroom.desktop.protocol import (
    DESKTOP_APP_ACTIONS,
    DESKTOP_APP_CONTROL_ACTIONS,
    DESKTOP_APP_STATE_FILTER_PARAMETERS,
    DESKTOP_BROWSER_ACTIONS,
    DESKTOP_COMMAND_EVENT_TYPE,
    DESKTOP_CONTROL_ACTIONS,
    DESKTOP_FILE_ACTIONS,
    DESKTOP_LIVE_SESSION_EVENT_TYPE,
    DESKTOP_OVERLAY_ACTIONS,
    DESKTOP_RESPONSE_EVENT_TYPE,
    DESKTOP_SEMANTIC_CONTROL_ACTIONS,
    DESKTOP_SHELL_ACTIONS,
    MAX_BATCH_STEPS,
    MAX_SETTLE_MS,
    DesktopAppStateOptions,
    DesktopCommand,
    DesktopObservationMode,
    DesktopProtocolError,
    DesktopResponse,
    batch_duration_ms,
    desktop_app_state_options,
    desktop_display_id,
    desktop_full_state,
    desktop_observation_mode,
    desktop_settle_ms,
    desktop_wait_for_timeout_ms,
    desktop_wait_state,
    desktop_window_id,
    event_content,
    normalize_gui_control_action,
    normalize_overlay_action,
    validate_batch_steps,
)
from mindroom.desktop.provider import (
    BackgroundClickEffectUnverifiedError,
    DesktopProvider,
    DesktopProviderError,
    missing_macos_desktop_permissions,
)
from mindroom.desktop.reply_fitting import fits_inline, leftmost_fitting, response_metrics, success_response
from mindroom.desktop.shell import DesktopShell, DesktopShellError
from mindroom.desktop.shell_actions import caller_shell_status, execute_shell, shell_status
from mindroom.logging_config import get_logger
from mindroom.matrix.olm_to_device import (
    OlmToDeviceError,
    OlmToDeviceSendAbortedError,
    authenticated_sender_matches,
    resolve_pinned_device,
    send_encrypted_to_device,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator
    from contextlib import AbstractContextManager
    from pathlib import Path

    import nio
    from nio import AuthenticatedToDeviceEvent

    from mindroom.desktop.accessibility import AccessibilityState, DesktopAppScope, InputDestination
    from mindroom.desktop.command_journal import DesktopCommandJournalEntry
    from mindroom.desktop.overlay import DesktopOverlay
    from mindroom.desktop.protocol import EncryptedDesktopMedia
    from mindroom.desktop.shell import DesktopApprovalInterlock, DesktopShellRequest
    from mindroom.matrix.device_identity import PinnedMatrixDevice

logger = get_logger(__name__)


def _helper_version() -> str:
    """Return the installed MindRoom package version for helper skew diagnostics."""
    try:
        return package_version("mindroom")
    except PackageNotFoundError:
        return "development"


_MAX_FUTURE_SKEW_MS = 30_000
# Checking a handle is an observation; starting or killing a command has effects that must not repeat.
_EFFECTFUL_SHELL_ACTIONS = frozenset({"run_shell", "kill_shell"})
_STOP_DELIVERY_TIMEOUT_SECONDS = 2.0
_BROWSER_ESCAPE = object()
type _ActiveControl = asyncio.Task[BrowserProviderResult] | Literal["browser_setup", "live"] | None
type _ControlDomain = Literal["native", "browser"]
_MAX_ERROR_CHARS = 2_048
_READ_STATE_PARAMETERS: dict[str, frozenset[str]] = {
    "get_app_state": frozenset({"app", "display_id", "full_state", "window_id", *DESKTOP_APP_STATE_FILTER_PARAMETERS}),
    "screenshot": frozenset({"app", "display_id", "window_id"}),
}
_OBSERVATION_ACCESS_ENDED = "Access to this application ended before the observation could be returned."
_OMITTED_STATE_WARNING = "Desktop state exceeded the inline reply size limit and was omitted."
_JOURNAL_SCREENSHOT_APP_ID = "screenshot_app_id"
_BATCH_FOLLOW_UP_ADVICE = "inspect the fresh app state before deciding the next step."
_CHROMIUM_BROWSER_HINT = (
    "Stable-targeted desktop browser control is enabled on this bridge; prefer "
    "browser_read/browser_control(target='desktop') for web pages, forms, and navigation, "
    "and reserve desktop AX actions for OS native dialogs."
)
_DEFAULT_FOLLOW_UP_WAIT_BUDGET_MS = 450
_TREE_REPLY_HEADROOM_SECONDS = 0.5
_SCREENSHOT_REPLY_HEADROOM_SECONDS = 1.0
_MAX_HEADROOM_FRACTION = 0.25
_WAIT_FOR_BACKOFF_SECONDS = (0.05, 0.1, 0.15, 0.25)
_MAX_HINTED_APP_SESSIONS = 256


def _interruption_domain(command: DesktopCommand) -> _ControlDomain | None:
    if command.action == "browser_control":
        return None if command.parameters.get("browser_action") == BROWSER_STOP_ACTION else "browser"
    return "native" if command.action in DESKTOP_CONTROL_ACTIONS else None


async def _run_macos_application_events() -> None:  # noqa: C901 - keep AppKit setup and pumping under one owner.
    """Keep macOS application and display caches current while asyncio owns the main thread."""
    if sys.platform != "darwin":
        return
    if threading.current_thread() is not threading.main_thread():
        msg = "The macOS desktop bridge must run on the main thread."
        raise RuntimeError(msg)

    from CoreFoundation import (  # noqa: PLC0415
        CFRunLoopRunInMode,  # ty: ignore[missing-module-member]
        kCFRunLoopDefaultMode,  # ty: ignore[missing-module-member]
    )
    from objc import autorelease_pool  # noqa: PLC0415

    app = None
    with autorelease_pool():
        try:
            import AppKit  # noqa: PLC0415
            from Foundation import NSDate, NSDefaultRunLoopMode  # noqa: PLC0415  # ty: ignore[missing-module-member]
            from Quartz import CGSessionCopyCurrentDictionary  # noqa: PLC0415  # ty: ignore[missing-module-member]

            # Do not connect NSApplication to WindowServer without a Quartz GUI session.
            if CGSessionCopyCurrentDictionary():
                prohibited = AppKit.NSApplicationActivationPolicyProhibited  # ty: ignore[missing-attribute]
                candidate = AppKit.NSApp()  # ty: ignore[missing-attribute]
                # Account bridges share the helper process. Only configure a singleton we create.
                if candidate is None:
                    candidate = AppKit.NSApplication.sharedApplication()  # ty: ignore[missing-attribute]
                    if candidate.activationPolicy() != prohibited:
                        candidate.setActivationPolicy_(prohibited)
                if candidate.activationPolicy() == prohibited and not candidate.isRunning():
                    # Prime AppKit once per pump; display geometry still comes only from Quartz.
                    AppKit.NSScreen.screens()  # ty: ignore[missing-attribute]
                    past = NSDate.distantPast()
                    app = candidate
        except Exception:
            # The original CF pump and shell remain useful even if the optional refresh cannot initialize.
            logger.warning("desktop_macos_display_refresh_unavailable")

    while True:
        # NSWorkspace and NSRunningApplication update only on the main Cocoa
        # run loop. Keep pumping while native worker threads wait for launches
        # and activation; a refresh only before dispatch cannot observe either.
        with autorelease_pool():
            CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.0, False)
            if app is not None:
                # The hot-add probe used at most eight nonblocking polls per turn; leave time for asyncio workers.
                for _ in range(8):
                    event = app.nextEventMatchingMask_untilDate_inMode_dequeue_(
                        AppKit.NSEventMaskAppKitDefined,  # ty: ignore[missing-attribute]
                        past,
                        NSDefaultRunLoopMode,
                        True,
                    )
                    if event is None:
                        break
                    if event.subtype() == AppKit.NSEventSubtypeScreenChanged:  # ty: ignore[missing-attribute]
                        app.sendEvent_(event)
        await asyncio.sleep(0.05)


class _DesktopBridgeStoppedError(RuntimeError):
    """Admission is fenced while the local bridge is stopping."""


@dataclass(frozen=True, slots=True)
class DesktopControllerPolicy:
    """Pinned controller identity, its allowed human/agent callers, and its pairing ID."""

    controller: PinnedMatrixDevice
    allowed_requester_ids: frozenset[str]
    allowed_agent_names: frozenset[str]
    pairing_id: str | None = None

    def __post_init__(self) -> None:
        """Require explicit non-empty requester and agent allowlists."""
        if not self.allowed_requester_ids:
            msg = "Desktop bridge requires at least one allowed requester Matrix ID."
            raise ValueError(msg)
        if not self.allowed_agent_names:
            msg = "Desktop bridge requires at least one allowed agent name."
            raise ValueError(msg)
        if any(not value.strip() for value in self.allowed_requester_ids):
            msg = "Desktop bridge requester IDs must not be empty."
            raise ValueError(msg)
        if any(not value.strip() for value in self.allowed_agent_names):
            msg = "Desktop bridge agent names must not be empty."
            raise ValueError(msg)

    def _caller_allowed(self, request: DesktopCommand | DesktopShellRequest) -> bool:
        """Return whether this controller's allowlist admits the human and agent provenance."""
        return request.requester_id in self.allowed_requester_ids and request.agent_name in self.allowed_agent_names


@dataclass(frozen=True, slots=True)
class DesktopBridgePolicy:
    """Local authority for one running desktop bridge process."""

    controller: PinnedMatrixDevice
    allowed_requester_ids: frozenset[str]
    allowed_agent_names: frozenset[str]
    allowed_app_ids: frozenset[str]
    allow_control: bool = False
    control_lease_expires_at_ms: int | None = None
    browser_enabled: bool = False
    allowed_file_roots: tuple[Path, ...] = ()
    shell_enabled: bool = False
    controllers: tuple[DesktopControllerPolicy, ...] = ()

    def __post_init__(self) -> None:
        """Require explicit caller and agent allowlists, unique controllers, and a lease expiry only with control."""
        if any(not value.strip() for value in self.allowed_app_ids):
            msg = "Desktop bridge application IDs must not be empty."
            raise ValueError(msg)
        if not self.allow_control and self.control_lease_expires_at_ms is not None:
            msg = "Observe-only desktop bridge cannot carry a control lease expiry."
            raise ValueError(msg)
        if self.controllers:
            primary = self.controllers[0]
            if (
                primary.controller != self.controller
                or primary.allowed_requester_ids != self.allowed_requester_ids
                or primary.allowed_agent_names != self.allowed_agent_names
            ):
                msg = "Desktop bridge primary controller fields must match controllers[0]."
                raise ValueError(msg)
        seen_devices: set[tuple[str, str]] = set()
        for entry in self._effective_controllers:
            device_key = (entry.controller.user_id, entry.controller.device_id)
            if device_key in seen_devices:
                msg = "Desktop bridge controllers must not contain duplicate devices."
                raise ValueError(msg)
            seen_devices.add(device_key)

    @property
    def _effective_controllers(self) -> tuple[DesktopControllerPolicy, ...]:
        """Return all configured controllers, defaulting to the top-level primary controller."""
        return self.controllers or (
            DesktopControllerPolicy(self.controller, self.allowed_requester_ids, self.allowed_agent_names),
        )

    def _caller_allowed(self, command: DesktopCommand, controller_key: str | None = None) -> bool:
        """Return whether local static policy admits the human and agent provenance for one controller."""
        if controller_key is None:
            return command.requester_id in self.allowed_requester_ids and command.agent_name in self.allowed_agent_names
        for entry in self._effective_controllers:
            if controller_journal_key(entry.controller) == controller_key:
                return entry._caller_allowed(command)
        return False


@dataclass(frozen=True, slots=True)
class _ControlGrant:
    deadline: float
    expires_at_ms: int | None
    computer: bool


@dataclass(frozen=True, slots=True)
class _InputLease:
    grant: _ControlGrant | None
    deadline: float


@dataclass(frozen=True, slots=True)
class _ParkedInput:
    controller_key: str
    grant: _ControlGrant | None
    expires_at_ms: int


@dataclass(frozen=True, slots=True)
class _PreparedCommand:
    command: DesktopCommand
    mode: DesktopObservationMode
    settle_ms: int
    settle_ms_supplied: bool = False
    input_destination: InputDestination | None = None
    pinned_window_id: int | None = None
    previous_fingerprint: str | None = None
    app_state_options: DesktopAppStateOptions = field(default_factory=DesktopAppStateOptions)
    observed_root: ObservedRootRef | None = None
    batch_steps: tuple[ResolvedBatchStep, ...] = ()
    display_id: str | None = None
    input_lease: _InputLease | None = None
    live_interrupted: Callable[[], bool] | None = None


@dataclass(slots=True)
class _ActionProgress:
    """Accumulate confirmed steps separately from evidence that local input may have run."""

    total_steps: int | None = None
    completed_steps: int = 0
    last_destination: InputDestination | None = None
    outcome: Literal["not_sent", "partial", "unknown", "completed"] = "not_sent"

    @property
    def action_may_have_run(self) -> bool:
        return self.outcome != "not_sent"

    def step_completed(self, *, mutating: bool) -> None:
        self.completed_steps += 1
        if mutating:
            self.outcome = "partial"

    def record_error(self, exc: Exception) -> None:
        # A refusal before sending this step's input cannot erase earlier effects.
        if isinstance(exc, (UserInterruptedError, UserTakeoverError)) and exc.input_sent:
            self.outcome = exc.action_outcome
        elif isinstance(exc, (AccessibilityActionOutcomeUnknownError, DesktopInputOutcomeUnknownError)) or (
            isinstance(exc, InputMonitorUnavailableError) and exc.input_sent
        ):
            self.outcome = "unknown"
        elif isinstance(exc, AccessibilityScrollPartialError) or (
            isinstance(exc, AccessibilityBlockingSheetError) and exc.input_sent
        ):
            self.outcome = "partial"

    def fields(self, action: str, *, interrupted: bool = False) -> dict[str, object]:
        result: dict[str, object] = {"action": action}
        if self.outcome != "completed":
            result["action_outcome"] = self.outcome
        if not interrupted and self.outcome in {"completed", "partial"}:
            result["action_completed"] = self.outcome == "completed"
        if self.total_steps is not None:
            result.update(completed_steps=self.completed_steps, total_steps=self.total_steps)
        return result


@dataclass(frozen=True, slots=True)
class _Execution:
    result: dict[str, object]
    observed_state: AccessibilityState | None = None
    follow_up_app: str | None = None
    follow_up_destination: InputDestination | None = None
    pinned_window_id: int | None = None
    previous_fingerprint: str | None = None
    browser_image: BrowserImage | None = None
    include_bounds: bool = False
    allow_diff: bool = True


@dataclass(frozen=True, slots=True)
class _FollowUpObservation:
    state: AccessibilityState
    pinned_window_id: int | None
    warning: str | None = None


@dataclass
class DesktopBridge:
    """Validate, execute, and answer pinned encrypted desktop commands."""

    client: nio.AsyncClient
    provider: DesktopProvider | None
    policy: DesktopBridgePolicy
    browser_provider: BrowserProvider | None = None
    filesystem: DesktopFilesystem | None = None
    shell: DesktopShell | None = None
    approval_interlock: DesktopApprovalInterlock | None = None
    overlay: DesktopOverlay | None = None
    _overlay_keys: frozenset[str] = field(default_factory=frozenset, init=False)
    clock: Callable[[], float] = time.time
    monotonic_clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    journal_path: Path | None = None
    legacy_journal_path: Path | None = None
    preserved_controller_keys: frozenset[str] = frozenset()  # Saved pins excluded for this temporary run.
    display_sleep_assertion: DisplaySleepAssertion = field(default_factory=DisplaySleepAssertion)
    escape_monitor_factory: Callable[[Callable[[], None]], EscapeInterruptMonitor] | None = None
    on_foreground_yield_changed: Callable[[bool], None] | None = None
    live_answer: Callable[[AuthenticatedToDeviceEvent], None] | None = None
    live_overlay_cancel: Callable[[str], None] | None = None
    _journal: DesktopCommandJournal = field(init=False)
    _observations: DesktopObservations = field(init=False)
    _escape_monitor: EscapeInterruptMonitor = field(init=False, repr=False)
    _controllers: dict[str, DesktopControllerPolicy] = field(default_factory=dict, init=False)
    _in_flight: dict[tuple[str, str], DesktopCommand] = field(default_factory=dict, init=False)
    _execution_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)
    _shell_start_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)
    _delivery_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)
    _work_available: asyncio.Event = field(default_factory=asyncio.Event, init=False)
    _shell_work_available: asyncio.Event = field(default_factory=asyncio.Event, init=False)
    _response_available: asyncio.Event = field(default_factory=asyncio.Event, init=False)
    _delivery_keys: dict[str, dict[str, str]] = field(default_factory=dict, init=False, repr=False)
    _capacity_available: asyncio.Event = field(default_factory=asyncio.Event, init=False)
    _stopped: asyncio.Event = field(default_factory=asyncio.Event, init=False)
    _accepting: bool = field(default=True, init=False)
    # The durable queue stores requests, never authority: a restart cannot inherit a grant.
    _input_leases: dict[tuple[str, str], _InputLease] = field(default_factory=dict, init=False, repr=False)
    _control_grants: dict[str, _ControlGrant] = field(default_factory=dict, init=False)
    _control_lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)
    _revoked_computer_controllers: set[str] = field(default_factory=set, init=False, repr=False)
    _user_interrupted_event: threading.Event = field(default_factory=threading.Event, init=False, repr=False)
    _batch_sleep_task: asyncio.Future[None] | None = field(default=None, init=False, repr=False)
    _interrupted_controllers: dict[str, set[_ControlDomain]] = field(default_factory=dict, init=False, repr=False)
    _retired_interruptions: set[str] = field(default_factory=set, init=False, repr=False)
    _escape_pending: bool = field(default=False, init=False, repr=False)
    _active_controls: dict[_ActiveControl, str] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )
    _parked_browser_input: dict[asyncio.Task[object], _ParkedInput] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )
    _escape_kill_switch_armed: bool = field(default=False, init=False)
    _hinted_app_sessions: OrderedDict[tuple[str, str, str], None] = field(
        default_factory=OrderedDict,
        init=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        """Pair each enabled capability with its provider and convert the lease label to a local deadline."""
        if self.policy.browser_enabled != (self.browser_provider is not None):
            msg = "Desktop browser policy and local browser provider must be enabled together."
            raise ValueError(msg)
        if bool(self.policy.allowed_app_ids) != (self.provider is not None):
            msg = "Desktop app policy and local GUI provider must be enabled together."
            raise ValueError(msg)
        if bool(self.policy.allowed_file_roots) != (self.filesystem is not None):
            msg = "Desktop file policy and local filesystem provider must be enabled together."
            raise ValueError(msg)
        if self.policy.shell_enabled != (self.shell is not None):
            msg = "Desktop shell policy and local shell provider must be enabled together."
            raise ValueError(msg)
        self._controllers = {
            controller_journal_key(entry.controller): entry for entry in self.policy._effective_controllers
        }
        self._observations = DesktopObservations(clock=self.monotonic_clock)
        self._journal = DesktopCommandJournal.load(
            self.journal_path,
            controller_key=self._primary_controller_key(),
            legacy_path=self.legacy_journal_path,
        )
        if self.policy.control_lease_expires_at_ms is not None:
            remaining_seconds = max(0.0, self.policy.control_lease_expires_at_ms / 1000 - self.clock())
            grant = _ControlGrant(
                deadline=self.monotonic_clock() + remaining_seconds,
                expires_at_ms=self.policy.control_lease_expires_at_ms,
                computer=False,
            )
            self._control_grants = dict.fromkeys(self._controllers, grant)
        elif self.policy.allow_control:
            expired = _ControlGrant(deadline=-math.inf, expires_at_ms=None, computer=False)
            self._control_grants = dict.fromkeys(self._controllers, expired)
        self._escape_monitor = (
            macos_input_monitor.PhysicalInputMonitor(self._on_physical_escape, monotonic_clock=self.monotonic_clock)
            if self.escape_monitor_factory is None
            else self.escape_monitor_factory(self._on_physical_escape)
        )

    @property
    def _user_interrupted(self) -> bool:
        """Return whether any controller is currently interrupted by the user pressing physical Esc."""
        with self._control_lock:
            return bool(self._interrupted_controllers) or self._user_interrupted_event.is_set()

    def _is_controller_interrupted(
        self,
        controller_key: str,
        domain: _ControlDomain | None = None,
        *,
        live: bool = False,
    ) -> bool:
        with self._control_lock:
            needed = self._interrupted_controllers.get(controller_key)
            # A new live session has its own local consent and observations. Never clear the
            # ordinary latch for it: Esc rotates the exact grant pinned before the prompt.
            if live and needed == {"native"}:
                return self._user_interrupted_event.is_set()
            return bool(needed) if domain is None else needed is not None and domain in needed

    @contextmanager
    def _interruption_boundary(self) -> Iterator[None]:
        """Order loop-owned journal transitions with Esc, without holding the tap lock for a queue drain."""
        while True:
            self._settle_pending_escape()
            with self._control_lock:
                if not self._escape_pending:
                    yield
                    return

    def _settle_pending_escape(self) -> None:
        with self._control_lock:
            if not self._escape_pending:
                return
            self._escape_pending = False
            interrupted = set(self._interrupted_controllers)
        try:
            for entry in self._queued_commands():
                command = entry.command
                assert command is not None
                if (domain := _interruption_domain(command)) is not None:
                    response = self._user_interrupted_response(command, extra={"action_outcome": "not_sent"})
                    self._remember_response(command, entry.command_fingerprint, response, entry.controller_key)
                    with self._control_lock:
                        self._interrupted_controllers.setdefault(entry.controller_key, set()).add(domain)
                    interrupted.add(entry.controller_key)
            for key in interrupted:
                self._observations.invalidate_inputs(key)
        except Exception:
            with self._control_lock:
                self._escape_pending = True
            raise

    def _clear_interruption(self, controller_key: str, domain: _ControlDomain | None = None) -> bool:
        needed = self._interrupted_controllers.get(controller_key)
        if needed is not None and domain is not None and domain not in needed:
            return True
        if (needed is not None or controller_key in self._retired_interruptions) and (
            controller_key in self._active_controls.values()
            or any(
                key == controller_key and _interruption_domain(command) is not None
                for (key, _), command in self._in_flight.items()
            )
        ):
            return False
        if needed is None:
            return True
        if domain is not None:
            needed.discard(domain)
        if domain is None or not needed:
            del self._interrupted_controllers[controller_key]
        return True

    def _disarm_safety_guards(self) -> None:
        with self._control_lock:
            self._escape_kill_switch_armed = False
            self._user_interrupted_event.clear()
            self._active_controls.clear()
        try:
            self._escape_monitor.stop(wait=True)
        finally:
            self.display_sleep_assertion.release(force_all=True)

    def _active_parked_controller_keys(self) -> set[str]:
        now_ms = round(self.clock() * 1000)
        return {
            parked.controller_key
            for task, parked in self._parked_browser_input.items()
            if not task.done()
            and (grant := parked.grant) is not None
            and self._control_grants.get(parked.controller_key) is grant
            and self._grant_active(grant)
            and parked.expires_at_ms > now_ms
        }

    def _overlay_activity(self, keys: frozenset[str]) -> None:
        with self._control_lock:
            self._overlay_keys = keys
            self._stop_idle_escape_monitor()

    def _stop_idle_escape_monitor(self) -> None:
        # Called with the control lock: a later scope must not start before this nonjoining stop.
        if self._escape_kill_switch_armed and not (
            self._active_controls or self._overlay_keys or self._active_parked_controller_keys()
        ):
            self._escape_kill_switch_armed = False
            self._escape_monitor.stop(wait=False)

    @contextmanager
    def _active_control_scope(self, controller_key: str, operation: _ActiveControl = None) -> Iterator[None]:
        with self._control_lock:
            need_start = not self._active_controls and not self._escape_kill_switch_armed
            self._active_controls[operation] = controller_key
        try:
            if need_start:
                # start() waits for the tap thread; its callback takes the control lock.
                armed = False
                try:
                    armed = self._escape_monitor.start()
                finally:
                    with self._control_lock:
                        self._escape_kill_switch_armed = armed
                        if not armed:
                            self._escape_monitor.stop(wait=False)
            with self.display_sleep_assertion:
                yield
        finally:
            with self._control_lock:
                self._active_controls.pop(operation, None)
                if not self._active_controls:
                    self._user_interrupted_event.clear()
                self._stop_idle_escape_monitor()

    def _interrupt_overlays(self) -> None:
        if self._overlay_keys and self.overlay is not None:
            self.overlay.interrupt()
            for controller_key in self._overlay_keys:
                self._interrupted_controllers.setdefault(controller_key, set()).add("native")

    def _on_physical_escape(self) -> None:
        with self._control_lock:
            if not self._escape_kill_switch_armed and not self._active_controls:
                return
            parked_keys = self._active_parked_controller_keys()
            if not self._active_controls and not parked_keys and not self._overlay_keys:
                self._stop_idle_escape_monitor()
                return
            self._escape_pending = True
            # Keep the leases but invalidate dialog consent, even after re-observation clears the latch.
            self._control_grants = {key: replace(grant) for key, grant in self._control_grants.items()}
            if self._active_controls:
                self._user_interrupted_event.set()
            if (sleeper := self._batch_sleep_task) is not None:
                sleeper.get_loop().call_soon_threadsafe(sleeper.cancel)
            already_interrupted = set(self._interrupted_controllers)
            for operation, key in self._active_controls.items():
                if isinstance(operation, asyncio.Task) and self._accepting and key not in already_interrupted:
                    operation.get_loop().call_soon_threadsafe(operation.cancel, _BROWSER_ESCAPE)
                self._interrupted_controllers.setdefault(key, set()).add(
                    "native" if operation in (None, "live") else "browser",
                )
            self._interrupt_overlays()
            for key in parked_keys:
                self._interrupted_controllers.setdefault(key, set()).add("browser")
            for (key, _), command in self._in_flight.items():
                if (domain := _interruption_domain(command)) is not None:
                    self._interrupted_controllers.setdefault(key, set()).add(domain)
            self._stop_idle_escape_monitor()
        logger.info("desktop_control_interrupted_by_user_escape")

    def _match_controller(self, event: AuthenticatedToDeviceEvent) -> str | None:
        for controller_key, entry in self._controllers.items():
            if authenticated_sender_matches(self.client, event, entry.controller):
                return controller_key
        return None

    async def on_to_device_event(self, event: AuthenticatedToDeviceEvent) -> None:
        """Persist authenticated admission before the durable sync consumer acknowledges."""
        if not self._accepting:
            raise _DesktopBridgeStoppedError
        if (
            event.type == DESKTOP_LIVE_SESSION_EVENT_TYPE
            and self.live_answer is not None
            and self._match_controller(event) is not None
        ):
            self.live_answer(event)
        if event.type != DESKTOP_COMMAND_EVENT_TYPE:
            return
        controller_key = self._match_controller(event)
        if controller_key is None:
            logger.warning("desktop_command_sender_rejected", sender=event.sender)
            return
        try:
            command = DesktopCommand.from_content(event_content(event.source))
        except DesktopProtocolError as exc:
            logger.warning("desktop_command_malformed", reason=str(exc))
            return
        self._admit_command(command, controller_key)

    def _admit_command(self, command: DesktopCommand, controller_key: str) -> None:
        fingerprint = _command_fingerprint(command)
        with self._interruption_boundary():
            if self._replay_cached(command, fingerprint, controller_key):
                return
            if error := self._policy_error(command, controller_key):
                self._queue_response(self._pre_dispatch_error(command, error), controller_key)
            elif error := self._journal.sequence_error(command, controller_key):
                self._queue_response(self._error_response(command, error), controller_key)
            elif command.action == "request_status":
                self._queue_response(self._request_status_response(command, controller_key), controller_key)
            else:
                self._journal.admit(command, fingerprint, controller_key)
                if command.action in DESKTOP_APP_CONTROL_ACTIONS:
                    self._input_leases[controller_key, command.request_id] = self._input_lease(command, controller_key)
                (self._shell_work_available if command.action == "run_shell" else self._work_available).set()

    def _replay_cached(self, command: DesktopCommand, fingerprint: str, controller_key: str) -> bool:
        cached = self._journal.get(command.request_id, controller_key)
        if cached is None:
            return False
        if cached.command_fingerprint != fingerprint:
            self._queue_response(
                self._error_response(command, "Desktop request ID was reused with different command content."),
                controller_key,
            )
        elif cached.response is not None:
            self._queue_response(cached.response, controller_key)
        elif cached.state == "started" and (controller_key, command.request_id) not in self._in_flight:
            self._remember_response(command, fingerprint, self._interrupted_response(command), controller_key)
        return True

    def _request_status_response(self, command: DesktopCommand, controller_key: str) -> DesktopResponse:
        try:
            return success_response(command, result=self._request_status(command, controller_key))
        except DesktopProtocolError as exc:
            return self._error_response(command, str(exc))

    def _request_status(self, command: DesktopCommand, controller_key: str) -> dict[str, object]:
        """Read a caller's retained receipt without waiting for the action executor."""
        reject_unexpected_parameters(command.parameters, allowed=frozenset({"request_id"}))
        request_id = required_str_parameter(command.parameters, "request_id")
        entry = self._journal.get(request_id, controller_key)
        result: dict[str, object] = {"request_id": request_id, "state": "not_found"}
        if (
            entry is None
            or entry.command is None
            or entry.command.requester_id != command.requester_id
            or entry.command.agent_name != command.agent_name
            or entry.command.action == "request_status"
        ):
            return result
        if entry.state == "started":
            result["state"] = "running" if (controller_key, request_id) in self._in_flight else "unknown"
        else:
            result["state"] = entry.state
        if entry.response is not None:
            result["response"] = entry.response.to_content()
            if entry.response.result.get("action_outcome") == "unknown":
                result["state"] = "unknown"
        return result

    def _queue_response(self, response: DesktopResponse, controller_key: str) -> None:
        self._journal.queue_response(response, controller_key)
        self._response_available.set()

    def _remember_response(
        self,
        command: DesktopCommand,
        fingerprint: str,
        response: DesktopResponse,
        controller_key: str,
        *,
        retired: bool = False,
    ) -> None:
        retired = retired or controller_key not in self._controllers
        self._journal.remember_response(command, fingerprint, response, controller_key, delivered=retired)
        self._input_leases.pop((controller_key, command.request_id), None)
        (self._capacity_available if retired else self._response_available).set()

    def _recover_interrupted(self) -> None:
        """Record uncertain outcomes for started work without an active executor."""
        for entry in self._journal.started(all_controllers=True, exclude_controllers=self.preserved_controller_keys):
            command = entry.command
            if command is not None and (entry.controller_key, command.request_id) not in self._in_flight:
                response = self._interrupted_response(command)
                self._remember_response(command, entry.command_fingerprint, response, entry.controller_key)

    def _queued_commands(self) -> list[DesktopCommandJournalEntry]:
        return self._journal.queued(all_controllers=True, exclude_controllers=self.preserved_controller_keys)

    async def _execute_pending(self, *, shell_starts: bool) -> None:
        """Drain admitted work, with shell approval independent of the desktop executor."""
        lock = self._shell_start_lock if shell_starts else self._execution_lock
        if lock.locked():
            return
        async with lock:
            if shell_starts:
                for entry in self._queued_commands():
                    if not self._accepting:
                        break
                    if entry.command is not None and entry.command.action == "run_shell":
                        await self._execute_entry(entry)
            else:
                await self._drain_desktop()

    async def _drain_desktop(self) -> None:  # noqa: C901
        active: dict[str, tuple[str, str]] = {}
        parallel = self._parallel_browser_enabled()

        async def execute_tab(entry: DesktopCommandJournalEntry, target: str) -> None:
            try:
                await self._execute_entry(entry)
            finally:
                del active[target]
                self._work_available.set()

        async with asyncio.TaskGroup() as group:
            while True:
                self._work_available.clear()
                self._settle_pending_escape()
                for entry in self._queued_commands():
                    if not self._accepting:
                        break
                    command = entry.command
                    assert command is not None
                    entry_key = (entry.controller_key, command.request_id)
                    if command.action == "run_shell" or entry_key in active.values():
                        continue
                    target = parallel_browser_target(command) if parallel else None
                    # A recovery snapshot waits until interrupted controls have exited.
                    if command.parameters.get("browser_action") == "snapshot" and self._is_controller_interrupted(
                        entry.controller_key,
                        "browser",
                    ):
                        target = None
                    if target is None:
                        if active:
                            break  # The first global entry is a barrier, even while it cannot start.
                        await self._execute_entry(entry)
                    elif target not in active:
                        active[target] = entry_key
                        group.create_task(execute_tab(entry, target), name=f"desktop_tab:{target}")
                if not active and not self._work_available.is_set():
                    break
                await self._work_available.wait()  # Admission or completion can make a tab runnable.

    async def _execute_entry(self, entry: DesktopCommandJournalEntry) -> None:
        command = entry.command
        assert command is not None
        controller_key = entry.controller_key
        in_flight_key = (controller_key, command.request_id)
        with self._interruption_boundary():
            if not self._accepting or not self._command_still_queued(entry):
                return
            controller = self._controllers.get(controller_key)
        started_at = self.monotonic_clock()
        try:
            response = await self._process(entry, controller)
            if response is None:
                return
            wire_result = _without_screenshot_scope(response.result)
            response = replace(
                response,
                result={
                    **response.result,
                    "metrics": response_metrics(
                        elapsed_ms=max(0, round((self.monotonic_clock() - started_at) * 1000)),
                        structured_bytes=len(json.dumps(wire_result, ensure_ascii=False).encode()),
                        screenshot_bytes=response.screenshot.size if response.screenshot is not None else 0,
                    ),
                },
            )
            with self._interruption_boundary():
                if in_flight_key not in self._in_flight and not self._command_still_queued(entry):
                    return
                retired = self._pairing_changed(controller, self._controllers.get(controller_key))
                self._remember_response(command, entry.command_fingerprint, response, controller_key, retired=retired)
            logger.info(
                "desktop_command_completed",
                request_id=command.request_id,
                action=command.action,
                ok=response.ok,
            )
        finally:
            with self._control_lock:
                self._in_flight.pop(in_flight_key, None)
                if controller_key in self._retired_interruptions and self._clear_interruption(controller_key):
                    self._retired_interruptions.remove(controller_key)

    async def _deliver_pending(self, failed_controllers: set[str] | None = None) -> bool:
        """Make one delivery pass and report whether authorization changed, requiring a fresh snapshot."""
        rescope = False
        failed_controllers = set() if failed_controllers is None else failed_controllers
        async with self._delivery_lock:
            for delivery_id, controller_key, response in self._journal.pending_responses_with_controller():
                if (
                    controller_key in self.preserved_controller_keys
                    or controller_key in failed_controllers
                    or not self._journal.response_is_pending(delivery_id)
                ):
                    continue
                if (entry := self._controllers.get(controller_key)) is not None:
                    # An explicit replay after acknowledgment or removal needs a fresh wire transaction.
                    nonce = self._delivery_keys.setdefault(controller_key, {}).setdefault(delivery_id, uuid4().hex)
                    try:
                        state_id = await self._send_response(response, delivery_id, controller_key, entry, nonce)
                    except OlmToDeviceSendAbortedError:
                        self._response_available.set()
                        rescope = True
                        continue
                    except OlmToDeviceError:
                        logger.exception("desktop_response_delivery_failed", request_id=response.request_id)
                        failed_controllers.add(controller_key)
                        continue
                    if self._delivery_keys.get(controller_key, {}).get(delivery_id) != nonce:
                        continue
                    if state_id is not None:
                        self._observations.mark_delivered(state_id, controller_key=controller_key)
                self._journal.mark_delivered(delivery_id)
                self._delivery_keys.get(controller_key, {}).pop(delivery_id, None)
                self._capacity_available.set()
        return rescope

    async def wait_for_capacity(self) -> None:
        """Wait until response delivery frees admission capacity."""
        await self._capacity_available.wait()
        self._capacity_available.clear()

    async def run(self) -> None:
        """Run independent action and response workers until locally stopped."""
        self._recover_interrupted()
        self._work_available.set()
        self._shell_work_available.set()
        self._response_available.set()
        async with asyncio.TaskGroup() as group:
            application_events = (
                group.create_task(_run_macos_application_events(), name="desktop_application_events")
                if self.provider is not None
                else None
            )
            executor = group.create_task(self._execute_loop(shell_starts=False), name="desktop_executor")
            shell_executor = group.create_task(self._execute_loop(shell_starts=True), name="desktop_shell_executor")
            sender = group.create_task(self._deliver_loop(), name="desktop_responses")
            await self._stopped.wait()
            executor.cancel()
            shell_executor.cancel()
            sender.cancel()
            if application_events is not None:
                application_events.cancel()

    async def _execute_loop(self, *, shell_starts: bool) -> None:
        work_available = self._shell_work_available if shell_starts else self._work_available
        while True:
            await work_available.wait()
            work_available.clear()
            await self._execute_pending(shell_starts=shell_starts)

    async def _deliver_loop(self) -> None:
        while True:
            await self._response_available.wait()
            self._response_available.clear()
            await self._deliver_pending()
            if self._journal.has_pending_responses(exclude_controllers=self.preserved_controller_keys):
                await asyncio.sleep(1)
                self._response_available.set()

    def local_status(self) -> dict[str, object]:
        """Report local authority, including pending shell details only for the local approver.

        ``file_roots`` is reported in full here: the native NDJSON channel the Mac app reads over
        has no to-device size limit, unlike the remote ``status`` action reply.
        """
        status = self._bridge_status()
        remaining, expires_at_ms = self._top_level_lease_summary()
        # The live scope arms Esc before consent. Only local approval binds the answer route;
        # keep Stop available between packets without announcing control over the opt-in prompt.
        with self._control_lock:
            live_key = self._active_controls.get("live")
            live = (
                live_key is not None
                and self.live_answer is not None
                and not self._user_interrupted_event.is_set()
                and self._control_available(live_key)
            )
        return {
            **status,
            "file_roots": self.filesystem.list_folders()["folders"] if self.filesystem is not None else [],
            "gui_mode": status["gui_mode"] if self._accepting else "stopped",
            "lease_expires_at_ms": expires_at_ms,
            "lease_remaining_seconds": remaining,
            "active_action": next(
                (cmd.action for cmd in self._in_flight.values() if cmd.action != "run_shell"),
                "live" if live else None,
            ),
            "shell": shell_status(self.shell),
            "controllers": {key: self._controller_local_status(key) for key in self._controllers},
        }

    def decide_local_shell(
        self,
        approval_id: str,
        *,
        approved: bool,
        auto_approve_seconds: int,
        auto_approve_until_revoked: bool = False,
    ) -> dict[str, object]:
        """Settle the exact pending shell request; call on the event loop that runs the bridge."""
        self._running_shell().decide(
            approval_id,
            approved=approved,
            auto_approve_seconds=auto_approve_seconds,
            auto_approve_until_revoked=auto_approve_until_revoked,
        )
        return self.local_status()

    def grant_local_shell(
        self,
        duration_seconds: int | None = None,
        *,
        until_revoked: bool = False,
        controller_key: str | None = None,
    ) -> dict[str, object]:
        """Auto-approve shell requests for one controller (or the primary controller when omitted)."""
        shell = self._running_shell()
        target = self._primary_controller_key() if controller_key is None else self._require_controller(controller_key)
        shell.grant(duration_seconds, until_revoked=until_revoked, controller_key=target)
        return self.local_status()

    def revoke_local_shell(self, controller_key: str | None = None) -> dict[str, object]:
        """End auto-approval, reject pending approval, and kill handles for one controller or all controllers."""
        shell = self._enabled_shell()
        if controller_key is not None:
            self._require_controller(controller_key)
        shell.revoke(controller_key=controller_key)
        return self.local_status()

    def kill_local_shell_handle(self, handle: str) -> dict[str, object]:
        """Kill any caller's handle from the local management channel; its owner's check reports it killed."""
        self._enabled_shell().kill_handle(handle)
        return self.local_status()

    def _enabled_shell(self) -> DesktopShell:
        if self.shell is None:
            msg = "Local shell access is disabled."
            raise ValueError(msg)
        return self.shell

    def _running_shell(self) -> DesktopShell:
        shell = self._enabled_shell()
        if not self._accepting:
            msg = "The desktop bridge is stopping."
            raise ValueError(msg)
        return shell

    def _primary_controller_key(self) -> str:
        return controller_journal_key(self.policy.controller)

    def _require_controller(self, controller_key: str) -> str:
        if controller_key not in self._controllers:
            msg = "Unknown desktop controller."
            raise ValueError(msg)
        return controller_key

    def grant_local_control(
        self,
        duration_seconds: int | None = None,
        *,
        computer: bool = False,
        controller_key: str | None = None,
    ) -> dict[str, object]:
        """Grant control only through the local helper's private management channel; it is never saved.

        A duration grants a bounded lease over the saved apps.
        ``computer`` instead grants every app but MindRoom's own and the primary screen until revoked or stopped.
        """
        timed = computer is False and type(duration_seconds) is int and 60 <= duration_seconds <= 3600
        if not timed and not (computer is True and duration_seconds is None):
            msg = "Local control must last 60 to 3600 seconds over the saved apps, or cover the computer until revoked."
            raise ValueError(msg)
        if not self._accepting:
            msg = "Restart the stopped bridge before granting control."
            raise ValueError(msg)
        if self.provider is None:
            msg = "Desktop GUI is unavailable."
            raise ValueError(msg)
        target = self._primary_controller_key() if controller_key is None else self._require_controller(controller_key)
        with self._interruption_boundary():
            if not self._clear_interruption(target):
                msg = "Wait for interrupted desktop control to finish before granting control again."
                raise ValueError(msg)
            if self.overlay is not None:
                self.overlay.cancel(target)
            self._revoked_computer_controllers.discard(target)
            self._control_grants[target] = _ControlGrant(
                deadline=math.inf if duration_seconds is None else self.monotonic_clock() + duration_seconds,
                expires_at_ms=None if duration_seconds is None else round((self.clock() + duration_seconds) * 1000),
                computer=computer,
            )
            self._stop_idle_escape_monitor()
        return self.local_status()

    def grant_control(
        self,
        duration_seconds: int | None = None,
        *,
        computer: bool = False,
        controller_key: str | None = None,
    ) -> dict[str, object]:
        """Grant live GUI control for one controller (or the primary controller when omitted)."""
        return self.grant_local_control(duration_seconds, computer=computer, controller_key=controller_key)

    def revoke_local_control(self, controller_key: str | None = None) -> dict[str, object]:
        """Drop live control and its computer scope immediately without cancelling active workers."""
        if controller_key is not None:
            self._require_controller(controller_key)
        if self.overlay is not None:
            self.overlay.cancel(controller_key)
        with self._control_lock:
            if controller_key is None:
                # HUD Stop uses an unscoped revoke; the history only informs later denial wording.
                self._revoked_computer_controllers.update(
                    key for key, grant in self._control_grants.items() if grant.computer
                )
                self._control_grants.clear()
            else:
                self._revoked_computer_controllers.discard(controller_key)
                self._control_grants.pop(controller_key, None)
            self._stop_idle_escape_monitor()
        return self.local_status()

    def revoke_control(self, controller_key: str | None = None) -> dict[str, object]:
        """Revoke live GUI control for one controller or all configured controllers."""
        return self.revoke_local_control(controller_key=controller_key)

    @staticmethod
    def _pairing_changed(source: DesktopControllerPolicy | None, target: DesktopControllerPolicy | None) -> bool:
        return source is None or target is None or source.pairing_id != target.pairing_id

    def require_controller_upsert_allowed(self) -> None:
        """Reject adding or replacing a pairing after admission has been fenced."""
        if not self._accepting:
            msg = "The desktop bridge is stopping."
            raise ValueError(msg)

    def _withdraw_changed_overlays(self, controllers: dict[str, DesktopControllerPolicy]) -> None:
        if self.overlay is not None:
            for key, policy in self._controllers.items():
                if policy != controllers.get(key):
                    self.overlay.cancel(key)

    def update_controllers(self, controllers: tuple[DesktopControllerPolicy, ...]) -> dict[str, object]:
        """Replace live pairings, including clearing them all before unpaired shutdown."""
        new_map = {controller_journal_key(entry.controller): entry for entry in controllers}
        if any(self._pairing_changed(self._controllers.get(key), entry) for key, entry in new_map.items()):
            self.require_controller_upsert_allowed()
        # The policy requires a primary controller; an empty live map is used only before unpaired shutdown.
        next_policy = self.policy
        if controllers:
            next_policy = replace(
                self.policy,
                controller=controllers[0].controller,
                allowed_requester_ids=controllers[0].allowed_requester_ids,
                allowed_agent_names=controllers[0].allowed_agent_names,
                controllers=controllers,
            )
        # Replay protection follows the pinned device; live grants follow the pairing.
        invalidated_keys = [
            key for key, entry in self._controllers.items() if self._pairing_changed(entry, new_map.get(key))
        ]
        with self._interruption_boundary():
            self._withdraw_changed_overlays(new_map)
            self._controllers = new_map
            self.policy = next_policy
            for key in invalidated_keys:
                self._control_grants.pop(key, None)
                self._revoked_computer_controllers.discard(key)
                # Retire this pairing's Esc latch after settlement, even if Esc hasn't fired yet.
                self._retired_interruptions.add(key)
                if self._clear_interruption(key):
                    self._retired_interruptions.remove(key)
            self._stop_idle_escape_monitor()

        def caller_allowed(request: DesktopShellRequest) -> bool:
            entry = new_map.get(request.controller_key)
            return entry is not None and entry._caller_allowed(request)

        if self.shell is not None:
            self.shell.cancel_disallowed_pending(caller_allowed)
            for key in invalidated_keys:
                self.shell.revoke(controller_key=key)
        # A journal write failure must not prevent revoking live shell authority.
        for key in invalidated_keys:
            if key not in new_map:
                self.retire_controller(key)
        return self.local_status()

    def retire_controller(self, controller_key: str) -> None:
        """Retire a pin's queued work and invalidate any ongoing outbox delivery."""
        self._journal.retire_controller(controller_key)
        for key in list(self._input_leases):
            if key[0] == controller_key:
                del self._input_leases[key]
        self._delivery_keys.pop(controller_key, None)
        self._capacity_available.set()

    def fence(self) -> None:
        """Synchronously end admission, control and shell access before teardown waits."""
        with self._control_lock:
            if not self._accepting:
                return
            self._accepting = False
            for operation, key in self._active_controls.items():
                if (
                    isinstance(operation, asyncio.Task)
                    and not operation.cancelling()
                    and key not in self._interrupted_controllers
                ):
                    operation.cancel()
            for parked in self._parked_browser_input:
                if not parked.cancelling():
                    parked.cancel()
        self.revoke_local_control()
        if self.shell is not None:
            self.shell.fence()

    async def stop(self) -> None:
        """Fence admission, settle active work, and give recorded replies a bounded final delivery."""
        self.fence()
        if self.shell is not None:
            await self.shell.close()
        async with self._execution_lock, self._shell_start_lock:
            try:
                with self._interruption_boundary():
                    self._escape_kill_switch_armed = False
                try:
                    # Native/CLI shutdown closes transport immediately after this method returns.
                    # Include an already-busy sender in the bound; undelivered receipts stay durable.
                    async with asyncio.timeout(_STOP_DELIVERY_TIMEOUT_SECONDS):
                        failed_controllers: set[str] = set()
                        if await self._deliver_pending(failed_controllers):
                            await self._deliver_pending(failed_controllers)
                except TimeoutError:
                    logger.warning("desktop_stop_response_delivery_timed_out")
                except Exception:
                    # Delivery is best effort; its failure must not stop callers releasing resources.
                    logger.exception("desktop_stop_response_delivery_failed")
            finally:
                try:
                    self._disarm_safety_guards()
                finally:
                    self._stopped.set()

    def close(self) -> None:
        """Close durable command storage, pinned folders, safety guards, and provider AX enablements after workers stop."""
        try:
            if self.overlay is not None:
                self.overlay.close()
                self.overlay = None
            self._disarm_safety_guards()
        finally:
            try:
                if self.provider is not None:
                    close_provider = getattr(self.provider, "close", None)
                    if callable(close_provider):
                        close_provider()
                    else:
                        reset_ax = getattr(self.provider, "reset_ax_enablements", None)
                        if callable(reset_ax):
                            reset_ax()
            finally:
                try:
                    self._journal.close()
                finally:
                    if self.filesystem is not None:
                        self.filesystem.close()

    @contextmanager
    def live_control(
        self,
        user_id: str,
        agent_user_id: str,
        agent_device_id: str,
        app_id: str,
    ) -> Iterator[tuple[DesktopControllerPolicy, Callable[[], bool]]]:
        """Pin an existing controller and grant; keep the shared Esc tap armed between packets."""
        matches = [
            (key, entry)
            for key, entry in self._controllers.items()
            if (entry.controller.user_id, entry.controller.device_id) == (agent_user_id, agent_device_id)
            and entry.pairing_id
            and user_id in entry.allowed_requester_ids
            and len(entry.allowed_agent_names) == 1
        ]
        if len(matches) != 1 or "live" in self._active_controls or self.approval_interlock is None:
            msg = "Live desktop controller unavailable."
            raise ValueError(msg)
        key, entry = matches[0]
        with self._interruption_boundary():
            grant = self._control_grants.get(key)
            unwinding = self._is_controller_interrupted(key) and self._execution_lock.locked()

        def current() -> bool:
            if not self._escape_monitor.armed:
                return False
            with self._control_lock:
                if not (
                    self._accepting
                    and self._escape_kill_switch_armed
                    and self._controllers.get(key) is entry
                    and self._control_grants.get(key) is grant
                    and self._control_policy_error(key, live=True) is None
                    and self.client.user_id == user_id
                ):
                    return False
                scope = self._app_scope(key)
            return app_access_refusal(app_id, allowed_app_ids=self.policy.allowed_app_ids, scope=scope) is None

        if unwinding or self._control_policy_error(key, live=True) or self._app_access_refusal(app_id, key):
            msg = "Live desktop control unavailable."
            raise ValueError(msg)
        with self._active_control_scope(key, "live"):
            yield entry, current

    async def execute_live(
        self,
        command: DesktopCommand,
        controller: DesktopControllerPolicy,
        observations: DesktopObservations,
        allowed: Callable[[], bool],
    ) -> _Execution | DesktopResponse:
        """Run one locally constructed command without durable admission, follow-ups or media delivery."""
        key = controller_journal_key(controller.controller)
        if (
            self._active_controls.get("live") != key
            or command.action not in {"get_app_state", "click", "drag", "annotate", "clear_annotations"}
            or (command.action in {"click", "drag"} and command.parameters.get("confirm") is not True)
            or not allowed()
            or self._policy_error(command, key, live=True)
        ):
            return self._error_response(command, "Live desktop access ended.")
        lease = self._input_lease(command, key)
        async with asyncio.timeout(max(0.0, lease.deadline - self.monotonic_clock())):
            await resolve_pinned_device(self.client, controller.controller)
        if self._execution_lock.locked() or not allowed() or self._policy_error(command, key, live=True):
            return self._error_response(command, "Live desktop unavailable.")

        def interrupted() -> bool:
            return self._user_interrupted_event.is_set() or not allowed()

        async with self._execution_lock:
            try:
                prepared = self._prepare_command(command, key, live_observations=observations)
                if command.action == "get_app_state":
                    prepared = replace(prepared, mode="screenshot")
                with desktop_app_scope(
                    lambda: (
                        "stopped" if interrupted() else self._command_app_scope(command, key, controller.pairing_id)
                    ),
                    input_refusal=lambda app: self._app_input_refusal(app, key),
                ):
                    prepared = replace(prepared, input_lease=lease, live_interrupted=interrupted)
                    result = await self._execute_safely(prepared, key)
                    if isinstance(result, _Execution) and result.observed_state is not None:
                        state = result.observed_state
                        self._require_safe_observation(state.app_id)
                        if interrupted() or missing_macos_desktop_permissions():
                            return self._error_response(command, "Window capture unavailable.")
                        capture = await asyncio.to_thread(
                            self._required_gui_provider().screenshot,
                            app_id=state.app_id,
                            state_id=state.state_id,
                        )
                        self._require_safe_observation(state.app_id)
                        if interrupted() or capture.mime_type != "image/jpeg":
                            return self._error_response(command, "Window capture interrupted.")
                        result.result["jpeg"] = capture.content
                        observations.remember(
                            result.observed_state,
                            command,
                            controller_key=key,
                            screenshot_captured=True,
                            tree_captured=False,
                            pinned_window_id=prepared.pinned_window_id,
                        )
                    return result
            except (DesktopGUIError, DesktopShellError, UserInterruptedError) as exc:
                progress = _ActionProgress()
                progress.record_error(exc)
                if progress.action_may_have_run:
                    self._invalidate_app_diff_bases_for_command(command)
                return self._error_response(command, "Live action denied.", result=progress.fields(command.action))
            finally:
                # A journal worker can have consumed its wakeup while we held its lane.
                self._work_available.set()

    async def _process(
        self,
        entry: DesktopCommandJournalEntry,
        controller: DesktopControllerPolicy | None,
    ) -> DesktopResponse | None:
        command, controller_key = entry.command, entry.controller_key
        assert command is not None
        if error := self._policy_error(command, controller_key):
            return self._pre_dispatch_error(command, error)
        pin_error = None
        assert controller is not None
        try:
            await resolve_pinned_device(self.client, controller.controller)
        except OlmToDeviceError as exc:
            pin_error = str(exc)
        # Removal or Esc settlement can retire a selected command during pin verification.
        if not self._command_still_queued(entry):
            return None
        current = self._controllers.get(controller_key)
        policy_error = (
            "Desktop controller pairing changed before execution."
            if current is not None and current.pairing_id != controller.pairing_id
            else pin_error or self._policy_error(command, controller_key)
        )
        lease = self._input_leases.get((controller_key, command.request_id))
        if command.action in DESKTOP_APP_CONTROL_ACTIONS and lease is None:
            policy_error = policy_error or "Desktop input no longer has its original local grant."
        if policy_error is not None:
            return self._pre_dispatch_error(command, policy_error)
        try:
            prepared = self._prepare_command(command, controller_key)
        except DesktopProtocolError as exc:
            return self._pre_dispatch_error(command, str(exc))
        uses_app_scope = command.action in DESKTOP_APP_ACTIONS or command.action == "list_apps"
        with self._interruption_boundary():
            # Stop new app observations, but let the file lane drain and the fenced shell return its refusal.
            fenced = uses_app_scope and not self._accepting
            if fenced or not self._command_still_queued(entry):
                return None
            self._journal.remember_started(command, entry.command_fingerprint, controller_key)
            self._in_flight[controller_key, command.request_id] = command
        params = {
            key: value for key, value in prepared.command.parameters.items() if key not in {"observation", "settle_ms"}
        }
        prepared = replace(prepared, command=replace(prepared.command, parameters=params), input_lease=lease)
        scope = (
            desktop_app_scope(
                lambda: self._command_app_scope(command, controller_key, controller.pairing_id),
                input_refusal=lambda app_id: self._app_input_refusal(app_id, controller_key),
            )
            if uses_app_scope
            else nullcontext()
        )
        with scope:
            execution = await self._execute_safely(prepared, controller_key)
            return await self._execution_response(
                command,
                execution,
                prepared.mode,
                controller_key,
                settle_ms=prepared.settle_ms,
                settle_ms_supplied=prepared.settle_ms_supplied,
            )

    def _command_still_queued(self, selected: DesktopCommandJournalEntry) -> bool:
        assert selected.command is not None
        current = self._journal.get(selected.command.request_id, selected.controller_key)
        return (
            current is not None
            and current.state == "queued"
            and current.command_fingerprint == selected.command_fingerprint
        )

    def _prepare_command(
        self,
        command: DesktopCommand,
        controller_key: str,
        *,
        live_observations: DesktopObservations | None = None,
    ) -> _PreparedCommand:
        if command.action in DESKTOP_OVERLAY_ACTIONS:
            command = replace(command, parameters=normalize_overlay_action(command.action, command.parameters))
        elif "confirm" in command.parameters:
            args = normalize_gui_control_action(
                command.action,
                command.parameters,
                allow_element_ref=False,
                allowed_extra_keys=frozenset({"app", "state_id", "observation", "settle_ms"}),
            )
            command = replace(command, parameters={**command.parameters, **args})
        if command.action in DESKTOP_FILE_ACTIONS | DESKTOP_SHELL_ACTIONS:
            unexpected = sorted({"observation", "settle_ms", "window_id"} & command.parameters.keys())
            if unexpected:
                msg = f"Unexpected desktop parameters: {', '.join(unexpected)}."
                raise DesktopProtocolError(msg)
        mode = desktop_observation_mode(command.action, command.parameters.get("observation", "both"))
        settle_ms_supplied = "settle_ms" in command.parameters
        settle_ms = desktop_settle_ms(
            command.action,
            command.parameters.get("settle_ms"),
            supplied=settle_ms_supplied,
            mode=mode,
        )
        requested_window_id = desktop_window_id(
            command.action,
            command.parameters.get("window_id"),
            supplied="window_id" in command.parameters,
        )
        display_id = desktop_display_id(command.action, command.parameters)
        if display_id is not None and self._app_scope(controller_key) != "computer":
            msg = "Selecting a display requires active whole-computer control."
            raise DesktopProtocolError(msg)
        options = desktop_app_state_options(command.action, command.parameters, mode=mode)
        desktop_full_state(
            command.action,
            command.parameters.get("full_state", False),
            supplied="full_state" in command.parameters,
        )
        if settle_ms > 0 and command.expires_at_ms - round(self.clock() * 1000) <= settle_ms:
            msg = "Desktop settle_ms exceeds the remaining command lifetime."
            raise DesktopProtocolError(msg)
        if command.action == "batch":
            reject_unexpected_parameters(
                command.parameters,
                allowed=frozenset({"app", "state_id", "steps", "observation", "settle_ms"}),
            )
            validated_steps = validate_batch_steps(command.parameters.get("steps"), settle_ms=settle_ms)
            total_delay_ms = batch_duration_ms(validated_steps, settle_ms=settle_ms)
            if total_delay_ms > 0 and command.expires_at_ms - round(self.clock() * 1000) <= total_delay_ms:
                msg = "Desktop batch wait/drag and settle duration exceeds the remaining command lifetime."
                raise DesktopProtocolError(msg)
            batch_steps = self._observations.resolve_batch(command, validated_steps, controller_key=controller_key)
            destination = self._observations.input_destination(command.parameters.get("state_id"))
            input_steps = [step.destination for step in batch_steps if step.destination is not None]
            self._require_display_scope(controller_key, destination, *input_steps)
            previous_fingerprint = (
                self._observations.state_fingerprint(input_steps[0].state_id) if len(input_steps) == 1 else None
            )
            return _PreparedCommand(
                command=command,
                mode=mode,
                settle_ms=settle_ms,
                settle_ms_supplied=settle_ms_supplied,
                input_destination=destination,
                previous_fingerprint=previous_fingerprint,
                batch_steps=batch_steps,
            )
        observed_root = (
            self._observations.resolve_root_ref(command, controller_key=controller_key)
            if command.action == "get_app_state" and options.root_ref is not None
            else None
        )
        if "state_id" in command.parameters:
            observations = live_observations or self._observations
            resolved = observations.resolve(command, controller_key=controller_key)
            state_id = resolved.parameters["state_id"]
            destination = observations.input_destination(state_id)
            self._require_display_scope(controller_key, destination)
            return _PreparedCommand(
                command=resolved,
                mode=mode,
                settle_ms=settle_ms,
                settle_ms_supplied=settle_ms_supplied,
                input_destination=destination,
                previous_fingerprint=observations.state_fingerprint(state_id),
                app_state_options=options,
                observed_root=observed_root,
            )
        return _PreparedCommand(
            command=command,
            mode=mode,
            settle_ms=settle_ms,
            settle_ms_supplied=settle_ms_supplied,
            pinned_window_id=requested_window_id,
            display_id=display_id,
            app_state_options=options,
            observed_root=observed_root,
        )

    def _require_display_scope(self, key: str, *targets: InputDestination | None) -> None:
        if any(t is not None and t.requires_computer for t in targets) and self._app_scope(key) != "computer":
            msg = "The observed display requires active whole-computer control; request fresh app state."
            raise DesktopProtocolError(msg)

    def _poll_deadline_monotonic(
        self,
        command: DesktopCommand,
        *,
        mode: DesktopObservationMode,
    ) -> float:
        remaining_seconds = max(0.0, command.expires_at_ms / 1000.0 - self.clock())
        desired_headroom = _TREE_REPLY_HEADROOM_SECONDS if mode == "tree" else _SCREENSHOT_REPLY_HEADROOM_SECONDS
        headroom = min(desired_headroom, remaining_seconds * _MAX_HEADROOM_FRACTION)
        return self.monotonic_clock() + max(0.0, remaining_seconds - headroom)

    async def _execution_response(
        self,
        command: DesktopCommand,
        execution: _Execution | DesktopResponse,
        mode: DesktopObservationMode,
        controller_key: str,
        *,
        settle_ms: int = 0,
        settle_ms_supplied: bool = False,
    ) -> DesktopResponse:
        """Collect the requested fresh observation after an action."""
        if isinstance(execution, DesktopResponse):
            return execution
        is_partial = execution.result.get("action_outcome") == "partial"
        effective_mode: DesktopObservationMode = "both" if is_partial and mode == "none" else mode
        is_follow_up = execution.follow_up_app is not None
        if is_follow_up and effective_mode != "none":
            execution = await self._attach_follow_up_state(
                command,
                execution,
                controller_key,
                mode=effective_mode,
                settle_ms=0 if is_partial else settle_ms,
                settle_ms_supplied=False if is_partial else settle_ms_supplied,
            )
            if isinstance(execution, DesktopResponse):
                return execution
        if command.action in DESKTOP_APP_ACTIONS:
            execution = replace(execution, result={**execution.result, "observation": {"mode": effective_mode}})
            if effective_mode == "tree":
                return self._finalize_app_response(
                    command,
                    execution.result,
                    observed_state=execution.observed_state,
                    mode=effective_mode,
                    controller_key=controller_key,
                    pinned_window_id=execution.pinned_window_id,
                    include_bounds=execution.include_bounds,
                    allow_diff=execution.allow_diff,
                )
        if execution.browser_image is not None:
            return await self._browser_image_response(command, execution, controller_key=controller_key)
        observed_state = execution.observed_state
        if observed_state is None:
            return success_response(command, result=execution.result)
        return self._observation_refused(
            command,
            execution.result,
            observed_state.app_id,
            controller_key,
        ) or await self._capture_response(
            command,
            result=execution.result,
            observed_state=observed_state,
            mode=effective_mode,
            controller_key=controller_key,
            is_follow_up=is_follow_up,
            pinned_window_id=execution.pinned_window_id,
            include_bounds=execution.include_bounds,
            allow_diff=execution.allow_diff,
        )

    async def _browser_image_response(
        self,
        command: DesktopCommand,
        execution: _Execution,
        *,
        controller_key: str,
    ) -> DesktopResponse:
        image = execution.browser_image
        if image is None:
            return success_response(command, result=execution.result)
        extension = "png" if image.mime_type == "image/png" else "jpg"
        try:
            screenshot = await upload_encrypted_media(
                self.client,
                image.content,
                mime_type=image.mime_type,
                filename=f"browser-{command.request_id}.{extension}",
                timeout_seconds=MEDIA_UPLOAD_TIMEOUT_SECONDS,
            )
        except DesktopMediaError as exc:
            return self._capture_error_response(
                command,
                result=execution.result,
                error=str(exc),
                controller_key=controller_key,
            )
        except Exception:
            logger.exception("browser_image_upload_failed", action=command.action)
            return self._capture_error_response(
                command,
                result=execution.result,
                error="Browser image upload failed.",
                controller_key=controller_key,
            )
        return success_response(command, result=execution.result, screenshot=screenshot)

    def _input_lease(self, command: DesktopCommand, key: str) -> _InputLease:
        with self._control_lock:
            deadline = self.monotonic_clock() + (command.expires_at_ms / 1000 - self.clock())
            return _InputLease(self._control_grants.get(key), deadline)

    def _input_authority(
        self,
        command: DesktopCommand,
        key: str,
        lease: _InputLease,
        live_interrupted: Callable[[], bool] | None,
    ) -> InputAuthority:
        app_id = required_str_parameter(command.parameters, "app")
        grant, deadline = lease.grant, lease.deadline
        live = live_interrupted is not None
        # The orderOut acknowledgement retires the prompt, not this action's dependency
        # on that exact HUD. A new supervisor may never inherit the previous approval.
        overlay = self.overlay if command.parameters.get("confirm") is True else None
        generation = overlay.host.generation if overlay is not None else None

        def check() -> None:
            # The call, observation and route can expire between constructing and posting a native event.
            if live_interrupted is not None and live_interrupted():
                raise UserInterruptedError
            if overlay is not None and (self.overlay is not overlay or overlay.host.generation is not generation):
                msg = "Local confirmation HUD disconnected. Request fresh app state before acting."
                raise InputRefusedError(msg)
            with self._control_lock:
                if self._user_interrupted_event.is_set() or self._is_controller_interrupted(key, live=live):
                    raise UserInterruptedError
                if error := self._policy_error(command, key, live=live):
                    raise InputRefusedError(error)
                if not self._accepting or grant is None or self._control_grants.get(key) is not grant:
                    msg = "Local desktop control grant ended or was replaced."
                    raise InputRefusedError(msg)
                if self.monotonic_clock() >= deadline:
                    msg = "Desktop command expired before local execution."
                    raise InputRefusedError(msg)

        monitor = self._escape_monitor
        return InputAuthority(
            app_id,
            check,
            min(deadline, grant.deadline) if grant is not None else deadline,
            monitor if isinstance(monitor, macos_input_monitor.PhysicalInputMonitor) else None,
            self.on_foreground_yield_changed,
        )

    async def _execute_safely(
        self,
        prepared: _PreparedCommand,
        controller_key: str,
    ) -> _Execution | DesktopResponse:
        command = prepared.command
        try:
            scope: AbstractContextManager[None] = nullcontext()
            if command.action in DESKTOP_APP_CONTROL_ACTIONS:
                lease = prepared.input_lease or self._input_lease(command, controller_key)
                prepared = replace(prepared, input_lease=lease)
                authority = self._input_authority(command, controller_key, lease, prepared.live_interrupted)
                authority.check()
                scope = gui_input_scope(authority)
            with scope:
                return await self._execute(prepared, controller_key)
        except UserInterruptedError as exc:
            progress = _ActionProgress()
            progress.record_error(exc)
            return self._action_interrupted_response(command, progress)
        except (
            AccessibilityActionOutcomeUnknownError,
            DesktopInputOutcomeUnknownError,
            PlaywrightActionOutcomeUnknownError,
        ) as exc:
            if isinstance(exc, (AccessibilityError, DesktopInputOutcomeUnknownError)):
                self._invalidate_app_diff_bases_for_command(command)
            return self._unknown_control_response(command, reason=str(exc))
        except (
            DesktopGUIError,
            DesktopProtocolError,
            PlaywrightBrowserError,
            DesktopFilesystemError,
            DesktopShellError,
        ) as exc:
            if isinstance(exc, AccessibilityError):
                self._invalidate_app_diff_bases_for_command(command)
            respond = self._pre_dispatch_error if isinstance(exc, InputRefusedError) else self._error_response
            return (
                self._blocking_sheet_response(command, exc)
                if isinstance(exc, AccessibilityBlockingSheetError)
                else respond(command, self._with_shell_hint(str(exc)))
            )
        except Exception:
            if prepared.live_interrupted is not None:
                raise
            logger.exception(
                "desktop_command_execution_failed",
                request_id=command.request_id,
                action=command.action,
            )
            if command.action in DESKTOP_CONTROL_ACTIONS | _EFFECTFUL_SHELL_ACTIONS:
                return self._unknown_control_response(command)
            return self._error_response(command, "Local desktop operation failed.")

    def _follow_up_guard(
        self,
        command: DesktopCommand,
        execution: _Execution,
        app_id: str,
        controller_key: str,
        *,
        mode: DesktopObservationMode,
    ) -> DesktopResponse | None:
        if command.action in DESKTOP_CONTROL_ACTIONS and self._is_controller_interrupted(controller_key):
            return self._action_interrupted_response(command, _ActionProgress(outcome="unknown"), app_id=app_id)
        refused = self._observation_refused(
            command,
            execution.result,
            app_id,
            controller_key,
        )
        if refused is not None:
            return refused
        if round(self.clock() * 1000) >= command.expires_at_ms:
            warning = _follow_up_warning(
                execution.result,
                partial=(
                    "The command expired before a follow-up observation could be taken; "
                    "request get_app_state before deciding the next step."
                ),
                completed=(
                    "The desktop action completed, but the command expired before a follow-up observation could be "
                    "taken; do not repeat the action automatically. Request get_app_state before deciding the next step."
                ),
            )
            return self._finalize_app_response(
                command,
                {**execution.result, "warning": warning, "follow_up_state": "expired"},
                observed_state=None,
                mode=mode,
                controller_key=controller_key,
                pinned_window_id=execution.pinned_window_id,
                include_bounds=execution.include_bounds,
                allow_diff=execution.allow_diff,
            )
        return None

    async def _attach_follow_up_state(
        self,
        command: DesktopCommand,
        execution: _Execution,
        controller_key: str,
        *,
        mode: DesktopObservationMode,
        settle_ms: int = 0,
        settle_ms_supplied: bool = False,
    ) -> _Execution | DesktopResponse:
        app_id = execution.follow_up_app
        if app_id is None:
            return execution
        previous_fingerprint = execution.previous_fingerprint if mode != "screenshot" else None
        use_change_aware_wait = previous_fingerprint is not None
        blocked = self._follow_up_guard(command, execution, app_id, controller_key, mode=mode)
        if blocked is None and not use_change_aware_wait and settle_ms > 0:
            deadline = self._poll_deadline_monotonic(command, mode=mode)
            sleep_seconds = min(settle_ms / 1000.0, max(0.0, deadline - self.monotonic_clock()))
            if sleep_seconds > 0.0:
                await self.sleep(sleep_seconds)
                blocked = self._follow_up_guard(command, execution, app_id, controller_key, mode=mode)
        if blocked is not None:
            return blocked
        wait_budget_ms = 0
        if use_change_aware_wait:
            wait_budget_ms = settle_ms if settle_ms_supplied else _DEFAULT_FOLLOW_UP_WAIT_BUDGET_MS
        deadline = self._poll_deadline_monotonic(command, mode=mode)
        try:
            obs = await self._observe_follow_up_state(
                app_id,
                include_elements=mode != "screenshot",
                pinned_window_id=execution.pinned_window_id,
                destination=execution.follow_up_destination,
                previous_fingerprint=previous_fingerprint,
                wait_budget_ms=wait_budget_ms,
                deadline_monotonic=deadline,
            )
        except Exception:
            if refused := self._observation_refused(command, execution.result, app_id, controller_key):
                return refused
            logger.exception(
                "desktop_control_follow_up_state_failed",
                request_id=command.request_id,
                action=command.action,
            )
            warning = _follow_up_warning(
                execution.result,
                partial="Fresh app state could not be read; request get_app_state before deciding the next step.",
                completed=(
                    "The desktop action completed, but fresh app state could not be read; do not repeat the action "
                    "automatically. Request get_app_state before deciding the next step."
                ),
            )
            return success_response(
                command,
                result={**execution.result, "warning": warning, "follow_up_state": "failed"},
            )
        # Re-check shutdown, live access and TTL after waiting before retaining fresh state.
        blocked = self._follow_up_guard(command, execution, app_id, controller_key, mode=mode)
        if blocked is not None:
            return blocked
        follow_up_result = execution.result
        if obs.warning is not None:
            follow_up_result = {
                **follow_up_result,
                "warning": _follow_up_warning(follow_up_result, partial=obs.warning),
            }
        return _Execution(
            result=follow_up_result,
            observed_state=obs.state,
            pinned_window_id=obs.pinned_window_id,
            include_bounds=execution.include_bounds,
            allow_diff=execution.allow_diff and obs.warning is None,
        )

    def _require_safe_observation(self, app_id: str) -> None:
        if refusal := self._app_access_refusal(app_id):
            raise DesktopProviderError(refusal)

    async def _observe_follow_up_state(
        self,
        app_id: str,
        *,
        include_elements: bool,
        pinned_window_id: int | None,
        destination: InputDestination | None = None,
        previous_fingerprint: str | None = None,
        wait_budget_ms: int = 0,
        deadline_monotonic: float | None = None,
    ) -> _FollowUpObservation:
        self._require_safe_observation(app_id)
        provider = self._required_gui_provider()
        # Only expanded screens need explicit pinning. An implicit primary must stay implicit.
        screen = destination if destination is not None and destination.is_screen else None
        display_id = screen.display_id if screen is not None and screen.requires_computer else None
        warning = None
        try:
            state = await asyncio.to_thread(
                provider.get_app_state,
                app_id,
                include_elements=include_elements,
                window_id=pinned_window_id,
                previous_fingerprint=previous_fingerprint,
                wait_budget_ms=wait_budget_ms,
                deadline_monotonic=deadline_monotonic,
                display_id=display_id,
                primary_only=screen is not None and not screen.requires_computer,
            )
        except AccessibilityError as exc:
            if pinned_window_id is None or exc.refusal is not None:
                raise
            self._require_safe_observation(app_id)
            state = await asyncio.to_thread(
                provider.get_app_state,
                app_id,
                include_elements=include_elements,
                window_id=None,
                deadline_monotonic=deadline_monotonic,
            )
            warning = f"Pinned window {pinned_window_id} closed; follow-up fell back to the active window."
            pinned_window_id = None
        self._require_safe_observation(app_id)
        if screen is not None and (
            state.topology_id != screen.topology_id
            or state.display_id != screen.display_id
            or state.requires_computer != screen.requires_computer
        ):
            msg = "The screen binding changed during input; request fresh app state."
            raise DesktopProviderError(msg)
        return _FollowUpObservation(state, pinned_window_id, warning=warning)

    async def _retry_follow_up_capture(
        self,
        command: DesktopCommand,
        *,
        result: dict[str, object],
        mode: DesktopObservationMode,
        controller_key: str,
        app_id: str,
        pinned_window_id: int | None,
        include_bounds: bool,
        original_error: AccessibilityWindowChangedError,
    ) -> DesktopResponse:
        """Re-observe and screenshot once on post-action window/geometry change within remaining command TTL."""
        if refused := self._observation_refused(command, result, app_id, controller_key):
            self._observations.invalidate_diff_bases(app_id)
            return refused
        obs = await self._observe_follow_up_state(
            app_id,
            include_elements=mode != "screenshot",
            pinned_window_id=pinned_window_id,
            deadline_monotonic=self._poll_deadline_monotonic(command, mode=mode),
        )
        if refused := self._observation_refused(command, result, app_id, controller_key):
            self._observations.invalidate_diff_bases(app_id)
            return refused
        retry_result = (
            {
                **result,
                "warning": _follow_up_warning(result, partial=obs.warning, completed=obs.warning),
            }
            if obs.warning is not None
            else result
        )
        if round(self.clock() * 1000) >= command.expires_at_ms:
            self._observations.invalidate_diff_bases(app_id)
            response = self._capture_error_response(
                command,
                result=retry_result,
                error=self._with_shell_hint(str(original_error)),
                observed_state=obs.state,
                mode=mode,
                controller_key=controller_key,
                pinned_window_id=obs.pinned_window_id,
                include_bounds=include_bounds,
                allow_diff=False,
            )
            self._observations.invalidate_diff_bases(app_id)
            return response
        self._observations.invalidate_diff_bases(app_id)
        return await self._capture_response(
            command,
            result=retry_result,
            observed_state=obs.state,
            mode=mode,
            controller_key=controller_key,
            is_follow_up=False,
            pinned_window_id=obs.pinned_window_id,
            include_bounds=include_bounds,
            allow_diff=False,
        )

    async def _capture_response(
        self,
        command: DesktopCommand,
        *,
        result: dict[str, object],
        observed_state: AccessibilityState,
        mode: DesktopObservationMode,
        controller_key: str,
        is_follow_up: bool = False,
        pinned_window_id: int | None = None,
        include_bounds: bool = False,
        allow_diff: bool = True,
    ) -> DesktopResponse:
        app_id, state_id = observed_state.app_id, observed_state.state_id
        try:
            try:
                self._require_safe_observation(app_id)
                capture = await asyncio.to_thread(
                    self._required_gui_provider().screenshot,
                    app_id=app_id,
                    state_id=state_id,
                )
                self._require_safe_observation(app_id)
            except AccessibilityWindowChangedError as exc:
                if (
                    app_id == PRIMARY_SCREEN_APP_ID
                    or not is_follow_up
                    or round(self.clock() * 1000) >= command.expires_at_ms
                ):
                    raise
                return await self._retry_follow_up_capture(
                    command,
                    result=result,
                    mode=mode,
                    controller_key=controller_key,
                    app_id=app_id,
                    pinned_window_id=pinned_window_id,
                    include_bounds=include_bounds,
                    original_error=exc,
                )
            if refused := self._observation_refused(
                command,
                result,
                app_id,
                controller_key,
                requires_computer=observed_state.requires_computer,
            ):
                return refused
            screenshot = await upload_encrypted_media(
                self.client,
                capture.content,
                mime_type=capture.mime_type,
                filename=f"desktop-{command.request_id}.jpg",
                timeout_seconds=MEDIA_UPLOAD_TIMEOUT_SECONDS,
            )
        except (DesktopGUIError, DesktopMediaError) as exc:
            invalidate_diff = isinstance(exc, AccessibilityError)
            if invalidate_diff:
                self._observations.invalidate_diff_bases(app_id)
            error = self._with_shell_hint(str(exc))
        except Exception:
            logger.exception("desktop_follow_up_screenshot_failed", action=command.action)
            error = "Local screenshot operation failed."
            invalidate_diff = False
        else:
            return self._finalize_app_response(
                command,
                {
                    **result,
                    "screen": {"width": capture.screen_width, "height": capture.screen_height},
                    "capture": {
                        "x": capture.capture_x,
                        "y": capture.capture_y,
                        "width": capture.capture_width,
                        "height": capture.capture_height,
                    },
                    "image": {"width": capture.image_width, "height": capture.image_height},
                    **({"coordinates": capture.coordinates} if capture.coordinates is not None else {}),
                },
                observed_state=observed_state,
                mode=mode,
                controller_key=controller_key,
                screenshot=screenshot,
                pinned_window_id=pinned_window_id,
                include_bounds=include_bounds,
                allow_diff=allow_diff,
            )
        response = self._capture_error_response(
            command,
            result=result,
            error=error,
            observed_state=observed_state,
            mode=mode,
            controller_key=controller_key,
            pinned_window_id=pinned_window_id,
            include_bounds=include_bounds,
            allow_diff=allow_diff,
        )
        if invalidate_diff:
            # Also mark the just-remembered capture-error state ineligible (conservative; next read sends full).
            self._observations.invalidate_diff_bases(app_id)
        return response

    def _policy_error(self, command: DesktopCommand, controller_key: str, *, live: bool = False) -> str | None:
        now_ms = round(self.clock() * 1000)
        controller_entry = self._controllers.get(controller_key)
        error: str | None
        if command.issued_at_ms > now_ms + _MAX_FUTURE_SKEW_MS:
            error = "Desktop command was issued too far in the future."
        elif command.expires_at_ms <= now_ms:
            error = "Desktop command expired before local execution."
        elif controller_entry is None or not controller_entry._caller_allowed(command):
            error = "Desktop command requester or agent is not allowed by local policy."
        elif command.action in DESKTOP_FILE_ACTIONS | DESKTOP_SHELL_ACTIONS:
            error = self._local_capability_error(command.action)
        elif command.action in DESKTOP_BROWSER_ACTIONS:
            error = self._browser_policy_error(command, controller_key)
        else:
            if command.action in DESKTOP_APP_ACTIONS:
                app_id = command.parameters.get("app")
                if refusal := self._app_access_refusal(
                    app_id if isinstance(app_id, str) else None,
                    controller_key,
                    check_screen=False,
                ):
                    return refusal.message
            error = (
                self._control_policy_error(controller_key, live=live)
                if command.action in DESKTOP_CONTROL_ACTIONS
                else None
            )
        return error

    def _control_policy_error(
        self,
        controller_key: str | None = None,
        *,
        esc_interruptible: bool = True,
        live: bool = False,
    ) -> str | None:
        key = self._primary_controller_key() if controller_key is None else controller_key
        with self._control_lock:
            if esc_interruptible and self._is_controller_interrupted(key, live=live):
                return USER_INTERRUPTED_ERROR
            grant = self._control_grants.get(key)
        if grant is None:
            return "Desktop control is disabled; this bridge is observe-only."
        if not self._grant_active(grant):
            return "Local desktop control lease has expired."
        return None

    def _local_capability_error(self, action: str) -> str | None:
        if action in DESKTOP_FILE_ACTIONS and not self.policy.allowed_file_roots:
            return "Local file access is disabled."
        if action in DESKTOP_SHELL_ACTIONS and not self.policy.shell_enabled:
            return "Local shell access is disabled."
        return None

    def _browser_policy_error(self, command: DesktopCommand, controller_key: str) -> str | None:
        if not self.policy.browser_enabled or self.browser_provider is None:
            return "Playwright browser extension support is disabled on this desktop bridge."
        try:
            browser_action, _browser_parameters = browser_command_parameters(command.parameters)
            requires_control = browser_action_requires_control(browser_action)
        except (DesktopProtocolError, PlaywrightBrowserError) as exc:
            return str(exc)
        expected_action = "browser_control" if requires_control else "browser_observe"
        if command.action != expected_action:
            return "Desktop browser command used the wrong observe/control classification."
        if not requires_control:
            return None
        return self._control_policy_error(controller_key, esc_interruptible=browser_action != BROWSER_STOP_ACTION)

    async def _execute(self, prepared: _PreparedCommand, controller_key: str) -> _Execution | DesktopResponse:
        command = prepared.command
        if command.action in DESKTOP_FILE_ACTIONS:
            return _Execution(await execute_file(self.filesystem, command))
        if command.action in DESKTOP_SHELL_ACTIONS:
            result = await execute_shell(self.client, self.shell, command, controller_key=controller_key)
            if (
                command.action == "kill_shell"
                and result.get("state") == "not_found"
                and isinstance(request_id := result.get("request_id"), str)
                and self._cancel_queued_shell_start(command, controller_key, request_id)
            ):
                result["state"] = "cancelled"
            return _Execution(result)
        if command.action == "clear_annotations":
            return await self._present(prepared, controller_key)
        # The approval interlock must settle *before* admission as agent input, never inside it.
        deferred = command.parameters.get("confirm") is True
        with self._agent_input() if command.action in DESKTOP_CONTROL_ACTIONS and not deferred else nullcontext():
            if command.action in DESKTOP_BROWSER_ACTIONS:
                return await self._execute_browser(command, controller_key)
            return await self._execute_desktop(prepared, controller_key)

    def _cancel_queued_shell_start(self, kill: DesktopCommand, controller_key: str, request_id: str) -> bool:
        entry = self._journal.get(request_id, controller_key)
        if (
            entry is None
            or entry.state != "queued"
            or (start := entry.command) is None
            or start.action != "run_shell"
            or (start.requester_id, start.agent_name) != (kill.requester_id, kill.agent_name)
        ):
            return False
        response = self._error_response(start, "The queued local shell request was cancelled; the command did not run.")
        self._remember_response(start, entry.command_fingerprint, response, controller_key)
        return True

    async def _execute_browser(self, command: DesktopCommand, controller_key: str) -> _Execution | DesktopResponse:
        browser = self.browser_provider
        assert browser is not None  # Checked by _browser_policy_error.
        action, parameters = browser_command_parameters(command.parameters)
        control = command.action == "browser_control"
        if control and self.provider is None:
            msg = "Desktop GUI is unavailable for browser control."
            raise DesktopProtocolError(msg)
        # Browser stop is exclusive cleanup, not an input operation that Esc can cancel or fence.
        reobserve = action in {"snapshot", "tabs"} and self._is_controller_interrupted(controller_key, "browser")
        if reobserve:
            with self._control_lock:
                if self._interrupted_controllers.keys() & self._active_controls.values():
                    return self._user_interrupted_response(command)
        result = (
            await browser.execute(action, parameters)
            if action == BROWSER_STOP_ACTION
            else await self._run_browser_action(browser, command, controller_key, action, parameters)
        )
        if isinstance(result, DesktopResponse):
            return result
        payload = result.payload
        if reobserve and payload.get("status") == "ok" and (action == "snapshot" or result.authoritative_empty_tabs):
            with self._interruption_boundary():
                if not self._clear_interruption(controller_key, "browser"):
                    return self._user_interrupted_response(command)
        return _Execution(
            {**payload, PARALLEL_EXPLICIT_TARGETS: self._parallel_browser_enabled()},
            browser_image=result.image,
        )

    def _park_browser_input(self, parked: _ParkedInput, task: asyncio.Task[object]) -> None:
        timer: asyncio.TimerHandle | None = None
        grant = parked.grant

        def reevaluate(child: asyncio.Task[object] | None = None) -> None:
            nonlocal timer
            with self._control_lock:
                if child is not None:
                    self._parked_browser_input.pop(child, None)
                    if timer is not None:
                        timer.cancel()
                elif grant is not None and not task.done():
                    expires = min(parked.expires_at_ms, grant.expires_at_ms or math.inf)
                    remaining = min(expires / 1000 - self.clock(), grant.deadline - self.monotonic_clock())
                    if remaining > 0:
                        timer = task.get_loop().call_later(remaining, reevaluate)
                self._stop_idle_escape_monitor()

        with self._control_lock:
            if task.done():
                return
            if not self._accepting:
                task.cancel()
                return
            self._parked_browser_input[task] = parked
            reevaluate()
            task.add_done_callback(reevaluate)

    def _browser_input_guard(self, command: DesktopCommand, controller_key: str, *, control: bool) -> BrowserInputGuard:
        with self._control_lock:
            pairing = self._controllers[controller_key].pairing_id
            grant = self._control_grants.get(controller_key)

        def check() -> None:
            with self._control_lock:
                controller = self._controllers.get(controller_key)
                if not self._accepting:
                    msg = "Desktop access stopped while browser action was running."
                elif control and controller_key in self._interrupted_controllers:
                    raise asyncio.CancelledError(_BROWSER_ESCAPE)
                elif controller is None or controller.pairing_id != pairing or not controller._caller_allowed(command):
                    msg = "Desktop command requester or agent is no longer allowed by local policy."
                elif control and (grant is None or self._control_grants.get(controller_key) is not grant):
                    msg = "Local desktop control grant ended or was replaced."
                elif control and grant is not None and not self._grant_active(grant):
                    msg = "Local desktop control lease has expired."
                else:
                    return
            raise BrowserInputDeniedError(msg)

        def check_deadline() -> None:
            if command.expires_at_ms <= round(self.clock() * 1000):
                msg = "Desktop command expired before local execution."
                raise BrowserInputDeniedError(msg)

        parked = _ParkedInput(controller_key, grant if control else None, command.expires_at_ms)
        return BrowserInputGuard(
            check,
            lambda: not self._accepting,
            partial(self._park_browser_input, parked),
            check_deadline=check_deadline,
        )

    async def _run_browser_action(  # noqa: C901 - classify refusals, dry cancellation, and in-flight interruption
        self,
        browser: BrowserProvider,
        command: DesktopCommand,
        controller_key: str,
        action: str,
        parameters: dict[str, object],
    ) -> BrowserProviderResult | DesktopResponse:
        stopped = "Desktop access stopped while browser action was running."
        control = command.action == "browser_control"
        may_mutate = control and action != "pdf"

        guard = self._browser_input_guard(command, controller_key, control=control)

        async def run() -> BrowserProviderResult:
            guard.check()
            # Validate the lifetime at task entry, even if scheduling delayed the provider call.
            if (error := self._policy_error(command, controller_key)) is not None:
                raise DesktopProtocolError(error)
            if may_mutate and not getattr(browser, "guarded_dispatch", False):
                guard.mark_dispatch()  # An opaque provider is a single driver handoff.
            result = await browser.execute(action, parameters)
            if not self._accepting:
                raise BrowserInputDeniedError(stopped)
            if control and self._is_controller_interrupted(controller_key):
                raise asyncio.CancelledError(_BROWSER_ESCAPE)
            return result

        token = BROWSER_INPUT_GUARD.set(guard)
        try:
            if not control:
                return await run()
            # Let exclusive setup acquire or time out its handles, without permitting more input.
            operation: _ActiveControl = (
                "browser_setup"
                if action in {"start", "open"}
                else asyncio.create_task(run(), name="desktop_browser_control")
            )
            with self._active_control_scope(controller_key, operation):
                return await operation if isinstance(operation, asyncio.Task) else await run()
        except BrowserInputDeniedError as exc:
            err = PlaywrightActionOutcomeUnknownError if may_mutate and guard.dispatches else PlaywrightBrowserError
            raise err(str(exc)) from exc
        except asyncio.CancelledError as exc:
            owner = asyncio.current_task()
            if owner is not None and owner.cancelling():
                raise
            if exc.args == (_BROWSER_ESCAPE,):
                extra = {"action_outcome": "unknown"} if may_mutate and guard.dispatches else {}
                return self._user_interrupted_response(command, extra={"action": command.action, **extra})
            err = PlaywrightActionOutcomeUnknownError if may_mutate and guard.dispatches else PlaywrightBrowserError
            detail = stopped if not self._accepting else "Desktop browser operation was cancelled."
            raise err(detail) from exc
        finally:
            BROWSER_INPUT_GUARD.reset(token)

    def _gui_permission_error(self, command: DesktopCommand, *, mode: DesktopObservationMode) -> str | None:
        missing = missing_macos_desktop_permissions()
        if not missing:
            return None
        app_id = command.parameters.get("app")
        required: list[str] = []
        if command.action == "screenshot":
            required = [name for name in ("Screen Recording",) if name in missing]
        elif command.action == "get_app_state":
            needed = (
                ("Accessibility", "Screen Recording")
                if app_id == PRIMARY_SCREEN_APP_ID and mode == "tree"
                else (("Screen Recording",) if app_id == PRIMARY_SCREEN_APP_ID else ("Accessibility",))
            )
            required = [name for name in needed if name in missing]
        elif (command.action == "wait_for" and app_id != PRIMARY_SCREEN_APP_ID) or (
            command.action in DESKTOP_CONTROL_ACTIONS and command.action != "launch_app"
        ):
            required = [name for name in ("Accessibility",) if name in missing]
        if not required:
            return None
        names = " and ".join(required)
        suffix = " Shell commands remain available." if self.policy.shell_enabled else ""
        return f"macOS {names} permission is not granted yet.{suffix}"

    def _invalidate_app_diff_bases_for_command(self, command: DesktopCommand) -> None:
        app_id = command.parameters.get("app")
        if isinstance(app_id, str) and ("state_id" in command.parameters or command.action == "batch"):
            self._observations.invalidate_diff_bases(app_id)

    def _with_shell_hint(self, error: str) -> str:
        if "request get_app_state" in error.lower() and "full_state=true" not in error.lower():
            error = f"{error} Pass full_state=True on desktop_read(action='get_app_state') for a complete tree."
        if (
            self.policy.shell_enabled
            and ("Accessibility" in error or "Screen Recording" in error)
            and "shell commands remain available" not in error.lower()
        ):
            return f"{error} Shell commands remain available."
        return error

    async def _execute_desktop(
        self,
        prepared: _PreparedCommand,
        controller_key: str,
    ) -> _Execution | DesktopResponse:
        command = prepared.command
        mode = prepared.mode
        parameters = command.parameters
        if command.action == "status":
            reject_unexpected_parameters(parameters, allowed=frozenset())
            return await self._status_execution(command, controller_key)
        if refusal := app_access_refusal(scope=command_app_scope() or "saved_apps", check_screen=False):
            raise InputRefusedError(refusal)
        if command.action == "list_apps":
            return await self._list_apps_execution(command, controller_key)
        provider = self._required_gui_provider()
        if permission_error := self._gui_permission_error(command, mode=mode):
            # Keep the lock refusal first, but report missing TCC before probing primary-screen visibility.
            raise InputRefusedError(app_access_refusal() or permission_error)
        if refusal := self._app_access_refusal(required_str_parameter(parameters, "app"), controller_key):
            raise InputRefusedError(refusal)
        if command.action == "launch_app":
            return await self._launch_app(provider, command, command.parameters, controller_key)
        if command.action in _READ_STATE_PARAMETERS:
            return await self._execute_app_state_read(provider, prepared, controller_key)
        if command.action == "wait_for":
            return await self._execute_wait_for(provider, prepared, controller_key)
        execute = self._execute_batch if command.action == "batch" else self._execute_gui_control
        return await execute(provider, prepared, controller_key)

    async def _list_apps_execution(self, command: DesktopCommand, controller_key: str) -> _Execution:
        reject_unexpected_parameters(command.parameters, allowed=frozenset())
        apps = await asyncio.to_thread(self.provider.list_apps) if self.provider is not None else []
        if refusal := app_access_refusal(scope=command_app_scope() or "saved_apps", check_screen=False):
            raise DesktopProviderError(refusal)
        # Computer scope lists every running Dock app, so the reply keeps the prefix that fits, primary screen first.
        listed = sorted(
            (app.to_result() for app in apps if self._observation_allowed(app.app_id, controller_key)),
            key=lambda app: app["id"] != PRIMARY_SCREEN_APP_ID,
        )

        def reply(dropped: int) -> dict[str, object]:
            return {"apps": listed[: len(listed) - dropped], "apps_truncated": dropped > 0}

        return _Execution(reply(leftmost_fitting(command, 0, len(listed), reply)))

    async def confirm_live_control(
        self,
        controller: DesktopControllerPolicy,
        *,
        session_id: str,
        authorized: Callable[[], bool],
        timeout: float = 10.0,  # noqa: ASYNC109 - also sets the user-visible native countdown
    ) -> bool:
        """Require separate physical consent inside the authenticated live controller's armed scope."""
        key = controller_journal_key(controller.controller)
        grant = self._control_grants.get(key)
        if (
            self.overlay is None
            or self.approval_interlock is None
            or grant is None
            or not session_id
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            return False

        def current() -> bool:
            return (
                self._accepting
                and self._escape_kill_switch_armed
                and self._escape_monitor.armed
                and self._controllers.get(key) is controller
                and self._control_grants.get(key) is grant
                and self._control_policy_error(key, live=True) is None
                and authorized()
            )

        if not current():
            return False
        self.overlay.on_change = self._overlay_activity
        try:
            await self.overlay.confirm_live(
                key,
                controller,
                session_id,
                authorized=current,
                remaining=lambda: min(timeout, grant.deadline - self.monotonic_clock()),
                interlock=self.approval_interlock,
            )
        except (DesktopProtocolError, DesktopShellError):
            return False
        return current()

    async def _present(
        self,
        prepared: _PreparedCommand,
        key: str,
    ) -> DesktopResponse:
        command = prepared.command
        overlay = self.overlay
        if overlay is None or self.approval_interlock is None:
            msg = "On-screen annotations and confirmation require the MindRoom Chat macOS app HUD."
            return self._error_response(command, msg, result={"action_outcome": "not_sent"})
        armed = self._escape_kill_switch_armed and self._escape_monitor.armed
        if command.action != "clear_annotations" and not armed:
            msg = "Local HUD requires the physical Escape monitor."
            return self._error_response(command, msg, result={"action_outcome": "not_sent"})
        overlay.on_change = self._overlay_activity
        lease = prepared.input_lease or self._input_lease(command, key)
        grant = lease.grant
        controller = self._controllers.get(key)
        live = prepared.live_interrupted is not None

        def authorized() -> bool:
            if not self._escape_monitor.armed or (prepared.live_interrupted and prepared.live_interrupted()):
                return False
            with self._control_lock:
                return (
                    self._accepting
                    and grant is not None
                    and self._control_grants.get(key) is grant
                    and self._grant_active(grant)
                    and self._controllers.get(key) == controller
                    and not self._is_controller_interrupted(key, live=live)
                )

        def remaining() -> float:
            if grant is None:
                return 0.0
            expires = min(command.expires_at_ms, grant.expires_at_ms or command.expires_at_ms)
            return min(expires / 1000 - self.clock(), min(lease.deadline, grant.deadline) - self.monotonic_clock())

        try:
            result = await overlay.present(
                command,
                key,
                prepared.input_destination,
                authorized=authorized,
                remaining=remaining,
                interlock=self.approval_interlock,
            )
        except (DesktopProtocolError, DesktopGUIError) as exc:
            if self._is_controller_interrupted(key, live=live):
                return self._user_interrupted_response(command, extra={"action_outcome": "not_sent"})
            return self._error_response(command, str(exc), result={"action_outcome": "not_sent"})
        return success_response(command, result=result)

    async def _confirmation_guard(self, destination: InputDestination, action: str) -> Callable[[bool], None]:
        # The approved display is not the recipient. Bind AX focus and normal-window stacking
        # before showing the pill; never retarget after orderOut, even if the tap is quiet.
        focus = await asyncio.to_thread(macos_input_monitor.foreground_focus) if destination.is_screen else None
        if destination.is_screen and focus is None:
            raise UserTakeoverError

        def check(posted: bool) -> None:
            current = macos_input_monitor.foreground_focus() if focus is not None else None
            if not self._escape_monitor.armed:
                raise InputMonitorUnavailableError(input_sent=posted)
            # Only clicks start with a down; a drag posts a move first. A prior click may
            # focus the clicked field, but the app, window and stacking geometry must stay pinned.
            if posted and action in {"click", "double_click"} and focus is not None and current is not None:
                changed = current[:2] != focus[:2] or current[3:] != focus[3:]
            else:
                changed = current != focus
            if changed:
                raise UserTakeoverError(input_sent=posted)

        return check

    def _confirmed_input(self, prepared: _PreparedCommand) -> AbstractContextManager[None]:
        # Recheck the live turn after the asynchronous prompt, before entering the device interlock.
        if prepared.live_interrupted is not None and prepared.live_interrupted():
            raise UserInterruptedError
        return self._agent_input()

    async def _execute_gui_control(
        self,
        provider: DesktopProvider,
        prepared: _PreparedCommand,
        controller_key: str,
    ) -> _Execution | DesktopResponse:
        command = prepared.command
        destination = prepared.input_destination
        required_str_parameter(command.parameters, "state_id")
        assert destination is not None
        app_id = destination.app_id
        live = prepared.live_interrupted is not None
        if self._is_controller_interrupted(controller_key, live=live):
            return self._user_interrupted_response(command)
        progress = _ActionProgress()
        result: dict[str, object]
        with self._active_control_scope(controller_key):
            confirm = command.parameters.get("confirm") is True
            try:
                check_consent = await self._confirmation_guard(destination, command.action) if confirm else None
                if confirm or command.action == "annotate":
                    response = await self._present(prepared, controller_key)
                    if not response.ok or not confirm:
                        return response
                    params = {k: v for k, v in command.parameters.items() if k != "confirm"}
                    command = replace(command, parameters=params)
                if command.action in DESKTOP_SEMANTIC_CONTROL_ACTIONS:
                    await execute_semantic_control(
                        provider,
                        command,
                        destination=destination,
                        is_interrupted=self._user_interrupted_event.is_set,
                    )
                else:
                    with self._confirmed_input(prepared) if confirm else nullcontext():
                        await execute_fallback_control(
                            provider,
                            command,
                            destination=destination,
                            is_interrupted=prepared.live_interrupted or self._user_interrupted_event.is_set,
                            check_consent=check_consent,
                            deadline_monotonic=self._poll_deadline_monotonic(command, mode=prepared.mode),
                        )
            except (InputMonitorUnavailableError, UserTakeoverError, UserInterruptedError) as exc:
                return self._physical_interruption(command, controller_key, exc, progress, live=live)
            except BackgroundClickEffectUnverifiedError as exc:
                self._observations.invalidate_diff_bases(app_id)
                result = self._unknown_control_result(command, exc, progress=progress)
            except AccessibilityScrollPartialError as exc:
                self._observations.invalidate_diff_bases(app_id)
                progress.record_error(exc)
                result = {**progress.fields(command.action), "warning": str(exc)}
            else:
                progress.outcome = "completed"
                result = progress.fields(command.action)
            finally:
                self._observations.invalidate_fingerprints(app_id)
        if self._is_controller_interrupted(controller_key, live=live):
            progress.outcome = "unknown"
            return self._action_interrupted_response(command, progress, app_id=app_id)
        return _Execution(
            self._with_chromium_browser_hint(result, app_id),
            follow_up_app=app_id,
            follow_up_destination=destination,
            pinned_window_id=destination.pinned_window_id,
            previous_fingerprint=prepared.previous_fingerprint if progress.outcome != "partial" else None,
        )

    async def _execute_app_state_read(
        self,
        provider: DesktopProvider,
        prepared: _PreparedCommand,
        controller_key: str,
    ) -> _Execution:
        command = prepared.command
        options = prepared.app_state_options
        observed_root = prepared.observed_root
        reject_unexpected_parameters(command.parameters, allowed=_READ_STATE_PARAMETERS[command.action])
        optional_bool_parameter(command.parameters, "full_state")
        state = await asyncio.to_thread(
            provider.get_app_state,
            required_str_parameter(command.parameters, "app"),
            include_elements=prepared.mode != "screenshot",
            window_id=prepared.pinned_window_id,
            interactive_only=options.interactive_only,
            query=options.query,
            root_state_id=None if observed_root is None else observed_root.state_id,
            root_element_index=None if observed_root is None else observed_root.element_index,
            deadline_monotonic=self._poll_deadline_monotonic(command, mode=prepared.mode),
            display_id=prepared.display_id,
        )
        result = self._with_chromium_browser_hint({"action": command.action}, state.app_id)
        result = self._with_first_access_app_hint(
            result,
            command=command,
            controller_key=controller_key,
            app_id=state.app_id,
        )
        return _Execution(
            result,
            observed_state=state,
            pinned_window_id=prepared.pinned_window_id,
            include_bounds=options.include_bounds,
        )

    async def _launch_app(
        self,
        provider: DesktopProvider,
        command: DesktopCommand,
        parameters: dict[str, object],
        controller_key: str,
    ) -> _Execution | DesktopResponse:
        reject_unexpected_parameters(parameters, allowed=frozenset({"app"}))
        app_id = required_str_parameter(parameters, "app")
        if self._is_controller_interrupted(controller_key):
            return self._user_interrupted_response(command)
        with self._active_control_scope(controller_key):
            try:
                await run_input(command.action, partial(provider.launch_app, app_id))
            finally:
                self._observations.invalidate_diff_bases(app_id)
                self._observations.invalidate_fingerprints(app_id)
        if self._is_controller_interrupted(controller_key):
            progress = _ActionProgress(outcome="unknown")
            return self._user_interrupted_response(command, extra=progress.fields(command.action, interrupted=True))
        return _Execution(
            self._with_chromium_browser_hint(_ActionProgress(outcome="completed").fields(command.action), app_id),
            follow_up_app=app_id,
        )

    async def _execute_batch(
        self,
        provider: DesktopProvider,
        prepared: _PreparedCommand,
        controller_key: str,
    ) -> _Execution | DesktopResponse:
        command = prepared.command
        batch_steps = prepared.batch_steps
        if not batch_steps:
            msg = "Desktop batch requires at least one validated step."
            raise DesktopProtocolError(msg)
        app_id = required_str_parameter(command.parameters, "app")
        progress = _ActionProgress(total_steps=len(batch_steps), last_destination=prepared.input_destination)
        mutated_window_ids: set[int | None] = set()
        edited_targets: set[tuple[str | None, int | None]] = set()
        initial_destination = prepared.input_destination
        follow_up_pinned_window_id = None if initial_destination is None else initial_destination.pinned_window_id
        if self._is_controller_interrupted(controller_key):
            return self._action_interrupted_response(command, progress, app_id=app_id)
        with self._active_control_scope(controller_key):
            for step in batch_steps:
                pre_error = self._batch_step_precheck_error(
                    command,
                    controller_key,
                    app_id=app_id,
                    step=step,
                )
                if pre_error is not None:
                    return self._batch_safe_failure(
                        command,
                        controller_key,
                        app_id=app_id,
                        progress=progress,
                        step_action=step.action,
                        error=pre_error,
                        input_refused=True,
                        pinned_window_id=follow_up_pinned_window_id,
                    )
                # Both components were validated against the caller's observation before step 0.
                destination = step.destination
                target = (
                    None if destination is None else destination.state_id,
                    cast("int | None", step.parameters.get("element_index")),
                )
                step_failure = await self._run_batch_step(
                    provider,
                    command,
                    controller_key,
                    app_id=app_id,
                    step=step,
                    progress=progress,
                    prior_mutated=destination is not None and destination.window_id in mutated_window_ids,
                    allow_value_change=target in edited_targets,
                    pinned_window_id=follow_up_pinned_window_id,
                    deadline_monotonic=self._poll_deadline_monotonic(command, mode=prepared.mode),
                )
                if step_failure is not None:
                    return step_failure
                progress.step_completed(mutating=destination is not None)
                if destination is not None:
                    progress.last_destination = destination
                    mutated_window_ids.add(destination.window_id)
                    follow_up_pinned_window_id = destination.pinned_window_id
                if target[1] is not None and step.action in {"set_value", "type_text", "paste"}:
                    edited_targets.add(target)
                if self._is_controller_interrupted(controller_key):
                    break
        # Include Esc arriving as the active scope disarms, without losing the batch's progress.
        if self._is_controller_interrupted(controller_key):
            return self._action_interrupted_response(command, progress, app_id=app_id)
        progress.outcome = "completed"
        return _Execution(
            self._with_chromium_browser_hint(progress.fields(command.action), app_id),
            follow_up_app=app_id,
            follow_up_destination=progress.last_destination,
            pinned_window_id=follow_up_pinned_window_id,
            previous_fingerprint=prepared.previous_fingerprint,
        )

    async def _sleep_for_batch_step(self, seconds: float) -> None:
        """Let the Esc monitor wake the serial batch's sleep without cancelling its executor."""
        with self._control_lock:
            if self._user_interrupted_event.is_set():
                raise UserInterruptedError(input_sent=False)
            sleeper = asyncio.ensure_future(self.sleep(seconds))
            self._batch_sleep_task = sleeper
        try:
            await sleeper
        except asyncio.CancelledError as exc:
            owner = asyncio.current_task()
            if self._user_interrupted_event.is_set() and owner is not None and not owner.cancelling():
                raise UserInterruptedError(input_sent=False) from exc
            raise
        finally:
            with self._control_lock:
                self._batch_sleep_task = None

    async def _run_batch_step(
        self,
        provider: DesktopProvider,
        command: DesktopCommand,
        controller_key: str,
        *,
        app_id: str,
        step: ResolvedBatchStep,
        progress: _ActionProgress,
        prior_mutated: bool,
        allow_value_change: bool,
        pinned_window_id: int | None,
        deadline_monotonic: float | None = None,
    ) -> _Execution | DesktopResponse | None:
        try:
            await execute_batch_step(
                provider,
                command,
                step_action=step.action,
                step_parameters=step.parameters,
                destination=step.destination,
                prior_mutated=prior_mutated,
                allow_value_change=allow_value_change,
                sleep=self._sleep_for_batch_step,
                is_interrupted=self._user_interrupted_event.is_set,
                monotonic_clock=self.monotonic_clock,
                deadline_monotonic=deadline_monotonic,
                wait_window_id=pinned_window_id,
                check_wait=lambda: self._wait_for_blocked_error(app_id, command, controller_key),
            )
        except (InputMonitorUnavailableError, UserTakeoverError, UserInterruptedError) as exc:
            return self._physical_interruption(command, controller_key, exc, progress, step_action=step.action)
        except (AccessibilityActionOutcomeUnknownError, DesktopInputOutcomeUnknownError) as exc:
            if isinstance(exc, BackgroundClickEffectUnverifiedError) and self._is_controller_interrupted(
                controller_key,
            ):
                progress.record_error(exc)
                return self._action_interrupted_response(command, progress, app_id=app_id)
            self._observations.invalidate_diff_bases(app_id)
            return self._unknown_control_response(command, reason=exc, progress=progress, step_action=step.action)
        except (DesktopGUIError, DesktopProtocolError) as exc:
            progress.record_error(exc)
            if isinstance(exc, AccessibilityError):
                self._observations.invalidate_diff_bases(app_id)
            if isinstance(exc, AccessibilityScrollPartialError) and step.destination is not None:
                pinned_window_id = step.destination.pinned_window_id
            return self._batch_safe_failure(
                command,
                controller_key,
                app_id=app_id,
                progress=progress,
                step_action=step.action,
                error=(exc.refusal if isinstance(exc, DesktopGUIError) else None) or str(exc),
                pinned_window_id=pinned_window_id,
                blocking_sheet=isinstance(exc, AccessibilityBlockingSheetError),
                input_refused=isinstance(exc, InputRefusedError),
            )
        except Exception:
            self._observations.invalidate_diff_bases(app_id)
            logger.exception(
                "desktop_command_execution_failed",
                request_id=command.request_id,
                action=command.action,
                step_index=progress.completed_steps,
                step_action=step.action,
            )
            return self._unknown_control_response(command, progress=progress, step_action=step.action)
        finally:
            if step.action not in {"wait", "wait_for"}:
                self._observations.invalidate_fingerprints(app_id)
        return None

    def _physical_interruption(
        self,
        command: DesktopCommand,
        controller_key: str,
        exc: InputMonitorUnavailableError | UserTakeoverError | UserInterruptedError,
        progress: _ActionProgress,
        *,
        step_action: str | None = None,
        live: bool = False,
    ) -> DesktopResponse:
        progress.record_error(exc)
        unavailable = isinstance(exc, InputMonitorUnavailableError)
        if isinstance(exc, UserInterruptedError) or self._is_controller_interrupted(controller_key, live=live):
            return self._action_interrupted_response(command, progress)
        self._observations.invalidate_inputs(controller_key)
        result = progress.fields(command.action)
        result.update(
            error_code="input_monitor_unavailable" if unavailable else "user_takeover",
            retryable=False,
            requires_requery=True,
        )
        if step_action is not None:
            result["failed_step"] = {"index": progress.completed_steps, "action": step_action}
        return self._error_response(command, str(exc), result=result)

    def _action_interrupted_response(
        self,
        command: DesktopCommand,
        progress: _ActionProgress,
        *,
        app_id: str | None = None,
    ) -> DesktopResponse:
        if progress.action_may_have_run:
            if app_id is not None:
                self._observations.invalidate_diff_bases(app_id)
            else:
                self._invalidate_app_diff_bases_for_command(command)
        return self._user_interrupted_response(command, extra=progress.fields(command.action, interrupted=True))

    def _batch_step_precheck_error(
        self,
        command: DesktopCommand,
        controller_key: str,
        *,
        app_id: str,
        step: ResolvedBatchStep,
    ) -> AppAccessRefusal | str | None:
        error = self._control_policy_error(controller_key)
        if error == USER_INTERRUPTED_ERROR:
            return error
        if blocked := self._app_access_refusal(app_id, controller_key) or error:
            return blocked
        now_ms = round(self.clock() * 1000)
        if now_ms >= command.expires_at_ms:
            return "Desktop command expired before local execution."
        step_delay_ms = (
            cast("int", step.parameters["ms"])
            if step.action == "wait"
            else (cast("int", step.parameters["duration_ms"]) if step.action == "drag" else 0)
        )
        if step_delay_ms > 0 and now_ms + step_delay_ms >= command.expires_at_ms:
            return f"Desktop command expired before batch {step.action} could complete."
        return None

    def _batch_safe_failure(
        self,
        command: DesktopCommand,
        controller_key: str,
        *,
        app_id: str,
        progress: _ActionProgress,
        step_action: str,
        error: AppAccessRefusal | str,
        pinned_window_id: int | None = None,
        blocking_sheet: bool = False,
        input_refused: bool = False,
    ) -> _Execution | DesktopResponse:
        if error == USER_INTERRUPTED_ERROR:
            return self._action_interrupted_response(command, progress, app_id=app_id)
        error_text = self._with_shell_hint(str(error))
        result: dict[str, object] = {"refusal_reason": "blocking_sheet"} if blocking_sheet else {}
        if not progress.action_may_have_run:
            if input_refused:
                result.update(progress.fields(command.action))
                result["failed_step"] = {"index": progress.completed_steps, "action": step_action}
            elif blocking_sheet:
                result["action_outcome"] = progress.outcome
            return self._error_response(command, error_text, result=result)
        self._observations.invalidate_diff_bases(app_id)
        if len(error_text) > _MAX_ERROR_CHARS:
            error_text = f"{error_text[: _MAX_ERROR_CHARS - 3]}..."
        failed_index = progress.completed_steps
        result.update(progress.fields(command.action))
        result["failed_step"] = {"index": failed_index, "action": step_action, "error": error_text}
        warning = (
            f"Desktop batch completed {progress.completed_steps} of {progress.total_steps} steps before step {failed_index} "
            f"({step_action}) failed: {error_text} Do not repeat the completed steps automatically; "
        )
        if isinstance(error, AppAccessRefusal) or self._app_access_refusal(app_id, controller_key):
            warning += "no follow-up observation was taken. Request get_app_state once access is safe before deciding the next step."
            return success_response(command, result={**result, "follow_up_state": "skipped", "warning": warning})
        return _Execution(
            {**result, "warning": warning + _BATCH_FOLLOW_UP_ADVICE},
            follow_up_app=app_id,
            follow_up_destination=progress.last_destination,
            pinned_window_id=pinned_window_id,
            allow_diff=False,
        )

    @staticmethod
    def _parse_wait_for_parameters(
        parameters: dict[str, object],
    ) -> tuple[str, str | None, str | None, bool, int]:
        reject_unexpected_parameters(
            parameters,
            allowed=frozenset({"app", "window_id", "text", "role", "state", "timeout_ms"}),
        )
        app_id = required_str_parameter(parameters, "app")
        if app_id == PRIMARY_SCREEN_APP_ID:
            msg = "wait_for requires an application with an accessibility tree; primary-screen is not supported."
            raise DesktopProtocolError(msg)
        text = optional_str_parameter(parameters, "text")
        role = optional_str_parameter(parameters, "role")
        if text is None and role is None:
            msg = "wait_for requires at least one of text or role."
            raise DesktopProtocolError(msg)
        absent = desktop_wait_state(parameters.get("state", "present")) == "absent"
        timeout_ms = desktop_wait_for_timeout_ms(
            parameters.get("timeout_ms"),
            supplied="timeout_ms" in parameters,
        )
        return app_id, text, role, absent, timeout_ms

    async def _execute_wait_for(
        self,
        provider: DesktopProvider,
        prepared: _PreparedCommand,
        controller_key: str,
    ) -> _Execution:
        command = prepared.command
        mode = prepared.mode
        pinned_window_id = prepared.pinned_window_id
        app_id, text, role, absent, timeout_ms = self._parse_wait_for_parameters(command.parameters)
        started_at = self.monotonic_clock()
        timeout_seconds = timeout_ms / 1000.0
        command_deadline = self._poll_deadline_monotonic(command, mode=mode)
        wait_deadline = min(started_at + timeout_seconds, command_deadline)
        backoff = BoundedBackoff(
            delays=_WAIT_FOR_BACKOFF_SECONDS,
            budget_seconds=min(timeout_seconds, max(0.0, command_deadline - started_at)),
            deadline=wait_deadline,
        )
        matched = False
        last_state: AccessibilityState | None = None
        while (blocked_error := self._wait_for_blocked_error(app_id, command, controller_key)) is None:
            poll_deadline = min(wait_deadline, self._poll_deadline_monotonic(command, mode=mode))
            if last_state is not None and self.monotonic_clock() >= poll_deadline:
                break
            try:
                polled = await asyncio.to_thread(
                    provider.get_app_state,
                    app_id,
                    include_elements=True,
                    window_id=pinned_window_id,
                    deadline_monotonic=poll_deadline,
                    replace_state_id=None if last_state is None else last_state.state_id,
                )
            except DesktopGUIError as exc:
                if exc.refusal is None:
                    raise
                blocked_error = exc.refusal
                break
            blocked_error = self._wait_for_blocked_error(app_id, command, controller_key)
            if blocked_error is not None:
                break
            last_state = polled
            if matches_wait_condition(last_state, text=text, role=role, absent=absent):
                matched = True
                break
            delay = backoff.next_delay(
                self.monotonic_clock(),
                hard_deadline=self._poll_deadline_monotonic(command, mode=mode),
            )
            if delay is None:
                break
            await self.sleep(delay)
        elapsed_ms = max(0, round((self.monotonic_clock() - started_at) * 1000))
        result: dict[str, object] = {"action": command.action, "matched": matched, "elapsed_ms": elapsed_ms}
        if blocked_error is not None or last_state is None:
            access_ended = isinstance(blocked_error, AppAccessRefusal) and blocked_error.reason in {
                "allowlist",
                "computer_control_ended",
            }
            result["warning"] = (
                "Access to this application ended before a new observation; none was taken."
                if access_ended or blocked_error is None
                else str(blocked_error)
            )
            return _Execution(result)
        if not matched and absent and last_state.truncated:
            result["warning"] = "Accessibility tree was truncated; absence could not be confirmed."
        return _Execution(
            self._with_chromium_browser_hint(result, last_state.app_id),
            observed_state=last_state,
            pinned_window_id=pinned_window_id,
        )

    def _wait_for_blocked_error(
        self,
        app_id: str,
        command: DesktopCommand,
        controller_key: str,
    ) -> AppAccessRefusal | str | None:
        if refusal := self._app_access_refusal(app_id, controller_key):
            return refusal
        if round(self.clock() * 1000) >= command.expires_at_ms:
            return "The desktop command expired before wait_for could finish; no observation was retained."
        return None

    def _agent_input(self) -> AbstractContextManager[None]:
        """Keep app input and a shell approval card or prompt from ever being live at the same time."""
        if self.approval_interlock is not None:
            return self.approval_interlock.agent_input()
        return self.shell.agent_input() if self.shell is not None else nullcontext()

    def _required_gui_provider(self) -> DesktopProvider:
        provider = self.provider
        if provider is None:
            msg = "Desktop GUI is unavailable."
            raise DesktopProtocolError(msg)
        return provider

    async def _status_execution(self, command: DesktopCommand, controller_key: str) -> _Execution:
        gui_available = self.provider is not None
        status: dict[str, object]
        if self.provider is not None:
            try:
                status = await asyncio.to_thread(self.provider.status)
            except (DesktopProviderError, AccessibilityError) as exc:
                gui_available = False
                status = {"gui_available": False, "gui_error": str(exc)}
        else:
            status = {"gui_available": False}
        folders = self.filesystem.list_folders()["folders"] if self.filesystem is not None else []
        return _Execution(
            self._fit_status(
                command,
                status,
                caller_shell_status(self.shell, command, controller_key=controller_key),
                cast("list[dict[str, str]]", folders),
                controller_key=controller_key,
                gui_available=gui_available,
            ),
        )

    def _fit_status(
        self,
        command: DesktopCommand,
        provider_status: dict[str, object],
        caller_shell: dict[str, object],
        folders: list[dict[str, str]],
        *,
        controller_key: str,
        gui_available: bool | None = None,
    ) -> dict[str, object]:
        """Keep the fitting prefix of ``folders`` in the remote reply's ``bridge.file_roots``.

        ``local_status()`` reports every folder unconditionally: only this remote, to-device reply
        is bounded by the inline budget.
        """
        total = len(folders)

        def reply(dropped: int) -> dict[str, object]:
            count = total - dropped
            return {
                **provider_status,
                "bridge": {
                    **self._bridge_status(controller_key, gui_available=gui_available),
                    "file_roots": folders[:count],
                    "file_roots_truncated": count < total,
                    "shell": caller_shell,
                },
            }

        dropped = leftmost_fitting(command, 0, total, reply)
        return reply(dropped)

    def _bridge_status(
        self,
        controller_key: str | None = None,
        *,
        gui_available: bool | None = None,
    ) -> dict[str, object]:
        """Build the shared status fields; callers attach ``file_roots`` themselves (trimmed or not).

        ``gui_mode`` describes only application control; folders and shell access are reported separately.
        """
        control_available = self._control_available(controller_key)
        resolved_gui_available = self.provider is not None if gui_available is None else gui_available
        status: dict[str, object] = {
            "gui_mode": "control" if control_available else "observe_only",
            "control_available": control_available,
            "control_scope": "computer" if self._app_scope(controller_key) == "computer" else "saved_apps",
            "allowed_app_count": len(self.policy.allowed_app_ids),
            "browser_enabled": self.policy.browser_enabled,
            "gui_available": resolved_gui_available,
            "gui_permissions_ready": resolved_gui_available and not missing_macos_desktop_permissions(),
            "version": _helper_version(),
            "observation_modes": ["tree", "screenshot", "both", "none"],
            "max_settle_ms": MAX_SETTLE_MS,
            "batch_max_steps": MAX_BATCH_STEPS,
            "durable_commands": True,
        }
        with self._control_lock:
            started = self._escape_kill_switch_armed
        status["escape_kill_switch_armed"] = started and (
            not isinstance(self._escape_monitor, macos_input_monitor.PhysicalInputMonitor) or self._escape_monitor.armed
        )
        if self._is_controller_interrupted(controller_key) if controller_key is not None else self._user_interrupted:
            status["interrupted_by_user"] = True
        if controller_key is not None:
            with self._control_lock:
                grant = self._control_grants.get(controller_key)
            expires_at_ms = grant.expires_at_ms if grant is not None else None
        else:
            _, expires_at_ms = self._top_level_lease_summary()
        if self.policy.browser_enabled and self.browser_provider is not None:
            browser_caps = browser_provider_capabilities(self.browser_provider)
            if browser_caps.get("stable_targeting") is True:
                browser_caps["hint"] = _CHROMIUM_BROWSER_HINT
            status["browser"] = browser_caps
        if expires_at_ms is not None:
            status["control_lease_expires_at_ms"] = expires_at_ms
        return status

    def _parallel_browser_enabled(self) -> bool:
        return (
            self.browser_provider is not None
            and browser_provider_capabilities(self.browser_provider).get(PARALLEL_EXPLICIT_TARGETS) is True
        )

    def _stable_browser_enabled(self) -> bool:
        return bool(
            self.policy.browser_enabled
            and self.browser_provider is not None
            and browser_provider_capabilities(self.browser_provider).get("stable_targeting") is True,
        )

    def _with_chromium_browser_hint(self, result: dict[str, object], app_id: str) -> dict[str, object]:
        if self._stable_browser_enabled() and app_id in CHROMIUM_APP_IDS:
            return {**result, "browser_hint": _CHROMIUM_BROWSER_HINT}
        return result

    def _with_first_access_app_hint(
        self,
        result: dict[str, object],
        *,
        command: DesktopCommand,
        controller_key: str,
        app_id: str,
    ) -> dict[str, object]:
        if command.action != "get_app_state":
            return result
        hint = per_app_guidance_hint(app_id)
        if hint is None:
            return result
        key = (controller_key, command.session_id, app_id)
        if key in self._hinted_app_sessions:
            return result
        self._hinted_app_sessions[key] = None
        while len(self._hinted_app_sessions) > _MAX_HINTED_APP_SESSIONS:
            self._hinted_app_sessions.popitem(last=False)
        return {**result, "app_hint": hint}

    def _controller_local_status(self, controller_key: str) -> dict[str, object]:
        with self._control_lock:
            grant = self._control_grants.get(controller_key)
        available = grant is not None and self._grant_active(grant)
        computer = grant is not None and available and grant.computer
        remaining = 0.0
        if available and grant is not None and grant.deadline != math.inf:
            remaining = max(0.0, grant.deadline - self.monotonic_clock())
        shell_entry = (
            self.shell.controller_status(controller_key)
            if self.shell is not None
            else {"auto_approve_remaining_seconds": 0, "auto_approve_until_revoked": False}
        )
        entry: dict[str, object] = {
            "gui_mode": ("control" if available else "observe_only") if self._accepting else "stopped",
            "control_available": available,
            "control_scope": "computer" if computer else "saved_apps",
            "lease_expires_at_ms": grant.expires_at_ms if grant is not None else None,
            "lease_remaining_seconds": remaining,
            "shell": shell_entry,
        }
        if self._is_controller_interrupted(controller_key):
            entry["interrupted_by_user"] = True
        return entry

    def _top_level_lease_summary(self) -> tuple[float, int | None]:
        with self._control_lock:
            items = list(self._control_grants.items())
        active = [grant for key, grant in items if key in self._controllers and self._grant_active(grant)]
        if not active:
            expired_ms = [
                grant.expires_at_ms
                for key, grant in items
                if key in self._controllers and grant.expires_at_ms is not None
            ]
            return 0.0, max(expired_ms) if expired_ms else None
        if any(grant.deadline == math.inf for grant in active):
            return 0.0, None
        longest = max(active, key=lambda grant: grant.deadline)
        return max(0.0, longest.deadline - self.monotonic_clock()), longest.expires_at_ms

    def _grant_active(self, grant: _ControlGrant) -> bool:
        return (
            grant.expires_at_ms is None or self.clock() * 1000 < grant.expires_at_ms
        ) and self.monotonic_clock() < grant.deadline

    def _control_available(self, controller_key: str | None = None) -> bool:
        """Report live control; only a local grant sets the deadline of control that has no expiry."""
        with self._control_lock:
            if controller_key is not None:
                grant = self._control_grants.get(controller_key)
                return grant is not None and self._grant_active(grant)
            items = list(self._control_grants.items())
        return any(self._grant_active(grant) for key, grant in items if key in self._controllers)

    def _app_scope(self, controller_key: str | None) -> DesktopAppScope:
        """Read the current app scope and distinguish HUD Stop from other returns to saved apps."""
        with self._control_lock:
            if controller_key is not None:
                grant = self._control_grants.get(controller_key)
                if grant is not None and grant.computer and self._grant_active(grant):
                    return "computer"
                return (
                    "computer_control_ended" if controller_key in self._revoked_computer_controllers else "saved_apps"
                )
            items = list(self._control_grants.items())
        any_computer = any(
            grant.computer and self._grant_active(grant) for key, grant in items if key in self._controllers
        )
        return "computer" if any_computer else "saved_apps"

    def _command_app_scope(self, command: DesktopCommand, key: str, pairing_id: str | None) -> DesktopAppScope:
        with self._control_lock:
            if not self._accepting:
                return "stopped"
            controller = self._controllers.get(key)
            if controller is None or controller.pairing_id != pairing_id or not controller._caller_allowed(command):
                return AppAccessRefusal(
                    "caller_not_allowed",
                    "Desktop command requester or agent is no longer allowed by local policy.",
                )
            return self._app_scope(key)

    def _app_access_refusal(
        self,
        app_id: str | None,
        controller_key: str | None = None,
        *,
        check_screen: bool = True,
    ) -> AppAccessRefusal | None:
        scope = command_app_scope()
        if scope is None:
            scope = "saved_apps" if controller_key is None else self._app_scope(controller_key)
        return app_access_refusal(
            app_id,
            allowed_app_ids=self.policy.allowed_app_ids,
            scope=scope,
            check_screen=check_screen,
        )

    def _app_input_refusal(self, app_id: str, controller_key: str) -> AppAccessRefusal | str | None:
        with self._control_lock:
            return self._app_access_refusal(app_id, controller_key, check_screen=False) or self._control_policy_error(
                controller_key,
                esc_interruptible=False,
            )

    def _observation_allowed(self, app_id: str, controller_key: str) -> bool:
        return self._app_access_refusal(app_id, controller_key, check_screen=False) is None

    def _scope_observation_reply(
        self,
        response: DesktopResponse,
        controller_key: str,
    ) -> tuple[DesktopResponse, str | None]:
        # request_status can carry a journaled response inside the current reply.
        result = response.result
        receipt = result.get("response")
        recorded = receipt.get("result") if isinstance(receipt, dict) else None
        nested = receipt if isinstance(receipt, dict) and isinstance(recorded, dict) else None
        payload = recorded if isinstance(recorded, dict) else result
        if isinstance(apps := payload.get("apps"), list):
            visible = self._scoped_inventory(apps, controller_key)
            scoped = _refresh_scoped_metrics({**payload, "apps": visible})
            wrapped = {**result, "response": {**nested, "result": scoped}} if nested is not None else scoped
            return replace(response, result=wrapped), None
        state = payload.get("state")
        app = state.get("app") if isinstance(state, dict) else None
        keep_screenshot = False
        if _JOURNAL_SCREENSHOT_APP_ID in payload:
            # The journal retains the actual capture target even after the state is omitted.
            app_id = payload[_JOURNAL_SCREENSHOT_APP_ID]
            keep_screenshot = (
                isinstance(app_id, str) and bool(app_id) and self._observation_allowed(app_id, controller_key)
            )
        elif isinstance(state, dict) and isinstance(app, dict) and isinstance(app_id := app.get("id"), str) and app_id:
            display_allowed = not state.get("requires_computer") or self._app_scope(controller_key) == "computer"
            if display_allowed and self._observation_allowed(app_id, controller_key):
                state_id = state.get("state_id")
                return response, state_id if isinstance(state_id, str) else None
        else:
            if (nested.get("screenshot") if nested is not None else response.screenshot) is None:
                return response, None
            request_id = nested.get("request_id") if nested is not None else response.request_id
            entry = self._journal.get(request_id, controller_key) if isinstance(request_id, str) else None
            # Browser images intentionally have no app state.
            if entry is not None and entry.command is not None and entry.command.action in DESKTOP_BROWSER_ACTIONS:
                return response, None
        scoped = _without_screenshot_scope(payload) if keep_screenshot else _without_app_observation(payload)
        if nested is None:
            return replace(response, result=scoped, screenshot=response.screenshot if keep_screenshot else None), None
        safe_receipt = {**nested, "result": scoped}
        if not keep_screenshot:
            safe_receipt.pop("screenshot", None)
        return replace(response, result={**result, "response": safe_receipt}), None

    def _scoped_inventory(self, apps: list[object], controller_key: str) -> list[object]:
        with self._control_lock:
            allowed_app_ids = self.policy.allowed_app_ids
            all_apps = self._app_scope(controller_key) == "computer"
        return [
            app
            for app in apps
            if isinstance(app, dict)
            and isinstance(app_id := app.get("id"), str)
            and app_targetable(app_id, allowed_app_ids, all_apps=all_apps)
        ]

    def _finalize_app_response(
        self,
        command: DesktopCommand,
        result: dict[str, object],
        *,
        observed_state: AccessibilityState | None,
        mode: DesktopObservationMode,
        controller_key: str,
        screenshot: EncryptedDesktopMedia | None = None,
        pinned_window_id: int | None = None,
        include_bounds: bool = False,
        allow_diff: bool = True,
    ) -> DesktopResponse:
        """Fit an app reply and retain only the state selected for delivery."""
        if observed_state is None:
            assert screenshot is None
            if fits_inline(command, result):
                return success_response(command, result=result)
            return self._bounded_fallback_response(command, result)

        raw_fp = (
            state_fingerprint(observed_state)
            if mode != "screenshot"
            and not observed_state.truncated
            and not observed_state.filtered
            and observed_state.app_id != PRIMARY_SCREEN_APP_ID
            else None
        )
        observed_state = redact_accessibility_state(observed_state)
        full_state = command.action == "get_app_state" and optional_bool_parameter(command.parameters, "full_state")
        previous = (
            None
            if not allow_diff or mode == "screenshot" or full_state or observed_state.filtered
            else self._observations.previous_state(
                observed_state.app_id,
                command=command,
                controller_key=controller_key,
                include_bounds=include_bounds,
                window_id=observed_state.window_id,
                pinned_window_id=pinned_window_id,
            )
        )

        fitted = self._fit_observed_state(
            command,
            result,
            observed_state=observed_state,
            mode=mode,
            screenshot=screenshot,
            previous=previous,
            include_bounds=include_bounds,
        )
        with self._control_lock:
            if refused := self._observation_refused(
                command,
                result,
                observed_state.app_id,
                controller_key,
                requires_computer=observed_state.requires_computer,
            ):
                return refused
            if fitted is None:
                return self._bounded_fallback_response(
                    command,
                    result,
                    # Never detach expanded display pixels from their replay and coordinate binding.
                    screenshot=None if observed_state.requires_computer else screenshot,
                    app_id=observed_state.app_id,
                )
            fitted_state, candidate, rendered_full = fitted
            self._observations.remember(
                fitted_state,
                command,
                controller_key=controller_key,
                screenshot_captured=screenshot is not None,
                tree_captured=mode != "screenshot",
                pinned_window_id=pinned_window_id,
                rendered_full=rendered_full,
                include_bounds=include_bounds,
                raw_fingerprint=None if fitted_state.truncated else raw_fp,
            )
        if command.action in _READ_STATE_PARAMETERS:
            with self._interruption_boundary():
                self._clear_interruption(controller_key, "native")
        return success_response(command, result=candidate, screenshot=screenshot)

    @staticmethod
    def _fit_observed_state(
        command: DesktopCommand,
        result: dict[str, object],
        *,
        observed_state: AccessibilityState,
        mode: DesktopObservationMode,
        screenshot: EncryptedDesktopMedia | None,
        previous: AccessibilityState | None = None,
        include_bounds: bool = False,
    ) -> tuple[AccessibilityState, dict[str, object], bool] | None:
        if mode == "screenshot":
            candidate = {**result, "state": observed_state.to_result(include_elements=False)}
            return (
                (replace(observed_state, elements=()), candidate, False)
                if fits_inline(command, candidate, screenshot=screenshot)
                else None
            )

        if previous is not None and not observed_state.truncated and not observed_state.filtered:
            diff_state = observed_state.to_result(previous=previous, include_bounds=include_bounds)
            diff_elements = diff_state.get("elements")
            if (
                "diff" in diff_state
                and isinstance(diff_elements, list)
                and len(diff_elements) < len(observed_state.elements)
            ):
                diff_candidate = {**result, "state": diff_state}
                if fits_inline(command, diff_candidate, screenshot=screenshot):
                    return observed_state, diff_candidate, False

        full_candidate = {**result, "state": observed_state.to_result(include_bounds=include_bounds)}
        if fits_inline(command, full_candidate, screenshot=screenshot):
            return observed_state, full_candidate, True

        elements = observed_state.elements
        total = len(elements)
        if total == 0:
            return None

        drop_order = _focus_preserving_drop_order(observed_state)

        def state_with_dropped(dropped: int) -> AccessibilityState:
            omitted = set(drop_order[:dropped])
            return replace(
                observed_state,
                elements=tuple(element for element in elements if element.index not in omitted),
                truncated=True,
                stability="truncated",
            )

        def build(dropped: int) -> dict[str, object]:
            return {**result, "state": state_with_dropped(dropped).to_result(include_bounds=include_bounds)}

        dropped = leftmost_fitting(command, 1, total, build, screenshot=screenshot)
        fitted_state = state_with_dropped(dropped)
        candidate = {**result, "state": fitted_state.to_result(include_bounds=include_bounds)}
        return (fitted_state, candidate, True) if fits_inline(command, candidate, screenshot=screenshot) else None

    @staticmethod
    def _bounded_fallback_response(
        command: DesktopCommand,
        result: dict[str, object],
        *,
        screenshot: EncryptedDesktopMedia | None = None,
        app_id: str | None = None,
    ) -> DesktopResponse:
        preserved: dict[str, object] = {
            key: result[key]
            for key in (
                "action",
                "action_completed",
                "action_outcome",
                "refusal_reason",
                "elapsed_ms",
                "completed_steps",
                "total_steps",
                "failed_step",
                "observation",
                "follow_up_screenshot",
                "follow_up_state",
            )
            if key in result
        }
        warning = _follow_up_warning(result, partial=_OMITTED_STATE_WARNING)
        if command.action == "batch" and result.get("action_outcome") == "partial":
            before, advice, after = warning.rpartition(_BATCH_FOLLOW_UP_ADVICE)
            if advice:
                warning = f"{before}request get_app_state before deciding the next step.{after}"
        if screenshot is not None:
            assert app_id is not None
            for candidate_warning in (warning, _OMITTED_STATE_WARNING):
                preserved["warning"] = candidate_warning
                if fits_inline(command, preserved, screenshot=screenshot):
                    preserved[_JOURNAL_SCREENSHOT_APP_ID] = app_id
                    return success_response(command, result=preserved, screenshot=screenshot)
        preserved["warning"] = warning
        if not fits_inline(command, preserved):
            preserved["warning"] = _OMITTED_STATE_WARNING
        return success_response(command, result=preserved)

    def _observation_refused(
        self,
        command: DesktopCommand,
        result: dict[str, object],
        app_id: str,
        controller_key: str,
        *,
        requires_computer: bool = False,
    ) -> DesktopResponse | None:
        """Return the receipt alone if shutdown or app scope bars fresh observation."""
        if self._observation_allowed(app_id, controller_key) and (
            not requires_computer or self._app_scope(controller_key) == "computer"
        ):
            return None
        return success_response(command, result=_without_app_observation(result))

    def _capture_error_response(
        self,
        command: DesktopCommand,
        *,
        result: dict[str, object],
        error: str,
        observed_state: AccessibilityState | None = None,
        mode: DesktopObservationMode = "both",
        controller_key: str = "",
        pinned_window_id: int | None = None,
        include_bounds: bool = False,
        allow_diff: bool = True,
    ) -> DesktopResponse:
        if command.action in {"get_app_state", "wait_for"}:
            warning = (
                f"Accessibility state was read, but its app-window screenshot failed: {error} "
                "The state may now be stale; "
                "request get_app_state again before acting "
                "(pass full_state=True on desktop_read(action='get_app_state') for a complete tree)."
            )
            return self._finalize_app_response(
                command,
                {**result, "warning": warning, "follow_up_screenshot": "failed"},
                observed_state=observed_state,
                mode=mode,
                controller_key=controller_key,
                pinned_window_id=pinned_window_id,
                include_bounds=include_bounds,
                allow_diff=allow_diff,
            )
        if command.action not in DESKTOP_CONTROL_ACTIONS:
            return self._error_response(command, error)
        warning = _follow_up_warning(
            result,
            partial=f"Fresh app state was read, but its follow-up screenshot failed: {error}",
            completed=(
                f"The desktop action completed and fresh app state was read, but its follow-up screenshot failed: "
                f"{error} do not repeat the action automatically. Request get_app_state before the next action."
            ),
        )
        logger.warning(
            "desktop_control_follow_up_screenshot_failed",
            request_id=command.request_id,
            action=command.action,
            requester_id=command.requester_id,
            agent_name=command.agent_name,
            error=error,
        )
        return self._finalize_app_response(
            command,
            {**result, "warning": warning, "follow_up_screenshot": "failed"},
            observed_state=observed_state,
            mode=mode,
            controller_key=controller_key,
            pinned_window_id=pinned_window_id,
            include_bounds=include_bounds,
            allow_diff=allow_diff,
        )

    def _blocking_sheet_response(
        self,
        command: DesktopCommand,
        exc: AccessibilityBlockingSheetError,
    ) -> DesktopResponse:
        result: dict[str, object] = {"refusal_reason": "blocking_sheet"}
        progress = _ActionProgress()
        progress.record_error(exc)
        if not progress.action_may_have_run:
            result["action_outcome"] = progress.outcome
            return self._error_response(command, str(exc), result=result)
        result.update(progress.fields(command.action), warning=str(exc))
        return success_response(command, result=result)

    def _unknown_control_response(
        self,
        command: DesktopCommand,
        *,
        reason: str | DesktopGUIError | None = None,
        progress: _ActionProgress | None = None,
        step_action: str | None = None,
    ) -> DesktopResponse:
        progress = progress if progress is not None else _ActionProgress()
        result = self._unknown_control_result(command, reason, progress=progress)
        if step_action is not None:
            result["failed_step"] = {"index": progress.completed_steps, "action": step_action}
        if fits_inline(command, result):
            return success_response(command, result=result)
        return self._bounded_fallback_response(command, result)

    @staticmethod
    def _unknown_control_result(
        command: DesktopCommand,
        reason: str | DesktopGUIError | None,
        *,
        progress: _ActionProgress,
    ) -> dict[str, object]:
        unverified_click = isinstance(reason, BackgroundClickEffectUnverifiedError)
        if unverified_click:
            warning = "Inspect any follow-up observation or request get_app_state. Do not repeat automatically."
        elif command.action in DESKTOP_SHELL_ACTIONS:
            warning = (
                "The shell command outcome is unknown and it may have completed; do not repeat it automatically. "
                "Inspect its effects before deciding the next step."
            )
        elif command.action in DESKTOP_BROWSER_ACTIONS:
            warning = BROWSER_OUTCOME_UNKNOWN_WARNING
        else:
            warning = (
                "The desktop action outcome is unknown and it may have completed; do not repeat the action automatically. "
                "Request get_app_state before deciding the next step."
            )
        if reason is not None:
            warning = f"{reason} {warning}"
        log = logger.info if unverified_click else logger.warning
        log(
            "desktop_control_outcome_unknown",
            request_id=command.request_id,
            action=command.action,
            requester_id=command.requester_id,
            agent_name=command.agent_name,
            error=None if reason is None else str(reason),
        )
        progress.outcome = "unknown"
        return {**progress.fields(command.action), "warning": warning}

    def _interrupted_response(self, command: DesktopCommand) -> DesktopResponse:
        if command.action in DESKTOP_CONTROL_ACTIONS | _EFFECTFUL_SHELL_ACTIONS:
            return self._unknown_control_response(command)
        return self._error_response(
            command,
            "Desktop observation was interrupted before its outcome was recorded; retry with a new request.",
        )

    async def _send_response(
        self,
        response: DesktopResponse,
        delivery_id: str,
        controller_key: str,
        entry: DesktopControllerPolicy,
        nonce: str,
    ) -> str | None:
        with self._control_lock:
            scoped, state_id = self._scope_observation_reply(response, controller_key)
            content = scoped.to_content()

        def authorize() -> bool:
            with self._control_lock:
                current = self._controllers.get(controller_key)
                return (
                    current is not None
                    and current.pairing_id == entry.pairing_id
                    and self._delivery_keys.get(controller_key, {}).get(delivery_id) == nonce
                    and self._journal.response_is_pending(delivery_id)
                    and self._scope_observation_reply(response, controller_key)[0].to_content() == content
                )

        await send_encrypted_to_device(
            self.client,
            entry.controller,
            event_type=DESKTOP_RESPONSE_EVENT_TYPE,
            content=content,
            authorize=authorize,
            delivery_key=nonce,
        )
        return state_id

    @staticmethod
    def _user_interrupted_response(
        command: DesktopCommand,
        *,
        extra: dict[str, object] | None = None,
    ) -> DesktopResponse:
        return DesktopResponse(
            request_id=command.request_id,
            session_id=command.session_id,
            ok=False,
            error=USER_INTERRUPTED_ERROR,
            result={"interrupted_by_user": True, "requires_requery": True, **(extra or {})},
        )

    def _pre_dispatch_error(self, command: DesktopCommand, error: str) -> DesktopResponse:
        # Policy can refuse the original lease before any step has started. Don't echo
        # user-supplied step actions from a potentially unvalidated command.
        result: dict[str, object] = {}
        if command.action in DESKTOP_APP_CONTROL_ACTIONS:
            result["action_outcome"] = "not_sent"
            steps = command.parameters.get("steps")
            if command.action == "batch" and isinstance(steps, list):
                result.update(completed_steps=0, total_steps=len(steps))
        return self._error_response(command, error, result=result)

    @staticmethod
    def _error_response(
        command: DesktopCommand,
        error: str,
        *,
        result: dict[str, object] | None = None,
    ) -> DesktopResponse:
        if error == USER_INTERRUPTED_ERROR:
            return DesktopBridge._user_interrupted_response(command)
        if len(error) > _MAX_ERROR_CHARS:
            error = f"{error[: _MAX_ERROR_CHARS - 3]}..."
        return DesktopResponse(
            request_id=command.request_id,
            session_id=command.session_id,
            ok=False,
            error=error,
            result=result or {},
        )


def _focus_preserving_drop_order(state: AccessibilityState) -> list[int]:
    elements = state.elements
    by_index = {element.index: element for element in elements}
    focus_path: set[int] = set()
    for element in elements:
        if not element.focused:
            continue
        index: int | None = element.index
        while index is not None and index in by_index and index not in focus_path:
            focus_path.add(index)
            index = by_index[index].parent_index
    # Parents precede their children, so reverse order removes breadth leaves first.
    # Keep the original indices: they address the provider's retained AX elements.
    drop_order = [el.index for el in reversed(elements) if el.index not in focus_path]
    drop_order.extend(el.index for el in reversed(elements) if el.index in focus_path)
    return drop_order


def _without_screenshot_scope(result: dict[str, object]) -> dict[str, object]:
    if _JOURNAL_SCREENSHOT_APP_ID not in result:
        return result
    return {key: value for key, value in result.items() if key != _JOURNAL_SCREENSHOT_APP_ID}


def _without_app_observation(result: dict[str, object]) -> dict[str, object]:
    observation_fields = {
        "state",
        "app_hint",
        "browser_hint",
        "screen",
        "capture",
        "image",
        "coordinates",
        _JOURNAL_SCREENSHOT_APP_ID,
    }
    receipt = {key: value for key, value in result.items() if key not in observation_fields}
    if "matched" in receipt:
        receipt["matched"] = False
    warning = _OBSERVATION_ACCESS_ENDED
    receipt["warning"] = _follow_up_warning(result, partial=warning, completed=warning)
    return _refresh_scoped_metrics(receipt)


def _refresh_scoped_metrics(result: dict[str, object]) -> dict[str, object]:
    """Update metrics on a delivery copy whose observation was filtered."""
    metrics = result.pop("metrics", None)
    if isinstance(metrics, dict) and isinstance(elapsed := metrics.get("elapsed_ms"), int):
        result["metrics"] = response_metrics(
            elapsed_ms=elapsed,
            structured_bytes=len(json.dumps(result, ensure_ascii=False).encode()),
            screenshot_bytes=0,
        )
    return result


def _follow_up_warning(result: dict[str, object], *, partial: str, completed: str | None = None) -> str:
    if result.get("action_outcome") in {"partial", "unknown"}:
        existing = result.get("warning")
        return f"{existing} {partial}" if isinstance(existing, str) and existing else partial
    return partial if completed is None else completed


def _command_fingerprint(command: DesktopCommand) -> str:
    encoded = json.dumps(
        command.to_content(),
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


__all__ = ["DesktopBridge", "DesktopBridgePolicy", "DesktopControllerPolicy"]
