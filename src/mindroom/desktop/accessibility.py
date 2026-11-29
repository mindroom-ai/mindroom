"""App-scoped accessibility state for the local desktop bridge."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, Protocol
from uuid import uuid4

from mindroom.desktop import macos_skylight
from mindroom.desktop.input import MINDROOM_APP_IDS

if TYPE_CHECKING:
    from collections.abc import Callable


class _RunningApplication(Protocol):
    def bundleIdentifier(self) -> str | None: ...  # noqa: N802

    def localizedName(self) -> str | None: ...  # noqa: N802

    def processIdentifier(self) -> int: ...  # noqa: N802

    def isActive(self) -> bool: ...  # noqa: N802

    def activationPolicy(self) -> int: ...  # noqa: N802


class _Workspace(Protocol):
    def runningApplications(self) -> list[_RunningApplication]: ...  # noqa: N802

    def URLForApplicationWithBundleIdentifier_(self, _bundle_identifier: str) -> object | None: ...  # noqa: N802

    def openApplicationAtURL_configuration_completionHandler_(  # noqa: N802
        self,
        url: object,
        configuration: object,
        completion_handler: Callable[[object, object], None],
    ) -> None: ...


PRIMARY_SCREEN_APP_ID = "primary-screen"
MAX_ACCESSIBILITY_ELEMENTS = 128
MAX_RETAINED_STATES = 128
STATE_TTL_SECONDS = 120.0
_MAX_ACCESSIBILITY_DEPTH = 12
_MAX_RAW_ACCESSIBILITY_DEPTH = 40
_MAX_VISITED_ELEMENTS = 512
_OPEN_APPLICATION_TIMEOUT_SECONDS = 5.0
_MAX_TEXT_LENGTH = 160
_STATE_STABILIZATION_ATTEMPTS = 12
_STATE_STABILIZATION_DELAY_SECONDS = 0.05
_STATE_STABILIZATION_MATCHES = 3
_VALUE_VERIFICATION_ATTEMPTS = 4
_LAUNCH_ATTEMPTS = 100
_FOCUS_BEFORE_SET_ROLES = frozenset({"AXComboBox", "AXSearchField", "AXTextField"})
_CHROMIUM_APP_IDS = frozenset(
    {
        "com.google.Chrome",
        "com.google.Chrome.canary",
        "com.brave.Browser",
        "com.microsoft.edgemac",
        "org.chromium.Chromium",
        "company.thebrowser.Browser",
        "com.vivaldi.Vivaldi",
        "com.operasoftware.Opera",
    },
)
_VISIBLE_ROW_CONTAINER_ROLES = frozenset({"AXOutline", "AXTable"})
_CONTAINER_ROLES = frozenset(
    {
        "AXApplication",
        "AXCell",
        "AXColumn",
        "AXGroup",
        "AXImage",
        "AXLayoutArea",
        "AXList",
        "AXOutline",
        "AXRow",
        "AXScrollArea",
        "AXSplitGroup",
        "AXTable",
        "AXUnknown",
        "AXWebArea",
        "AXWindow",
    },
)
_PRESENTATION_ONLY_ACTIONS = frozenset({"AXShowAlternateUI", "AXShowDefaultUI"})
_PASSIVE_VOLATILE_ROLES = frozenset({"AXStaticText", "AXProgressIndicator", "AXBusyIndicator"})
_MAX_LISTED_WINDOWS = 32
_SHEET_HOST_ROLES = frozenset({"AXWindow", "AXSheet"})
_XPC_PANEL_SUBROLES = frozenset({"AXDialog", "AXSystemDialog"})


class _UnsetType:
    """Sentinel distinguishing omitted optional arguments from ``None``."""


_UNSET = _UnsetType()


class AccessibilityError(RuntimeError):
    """An accessibility observation or validation failed safely."""


class AccessibilityWindowChangedError(AccessibilityError):
    """The observed accessibility target window identity, title, sheet, or geometry changed."""


class AccessibilityActionOutcomeUnknownError(AccessibilityError):
    """An accessibility action failed after it may have changed local state."""


@dataclass(frozen=True, slots=True)
class DesktopRect:
    """One rectangle in logical desktop coordinates."""

    x: int
    y: int
    width: int
    height: int

    def to_result(self) -> dict[str, int]:
        """Return a JSON-safe rectangle."""
        return {"x": self.x, "y": self.y, "width": self.width, "height": self.height}


@dataclass(frozen=True, slots=True)
class AccessibilityElement:
    """One state-scoped semantic UI element exposed to the cloud agent."""

    index: int
    depth: int
    parent_index: int | None
    role: str
    subrole: str | None
    name: str | None
    value: str | int | float | bool | None
    enabled: bool | None
    settable: bool
    bounds: DesktopRect | None
    actions: tuple[str, ...]

    def to_result(self) -> dict[str, object]:
        """Return the bounded semantic fields sent through Matrix."""
        result: dict[str, object] = {
            "index": self.index,
            "depth": self.depth,
            "role": self.role,
            "settable": self.settable,
            "actions": list(self.actions),
        }
        if self.parent_index is not None:
            result["parent_index"] = self.parent_index
        if self.subrole is not None:
            result["subrole"] = self.subrole
        if self.name is not None:
            result["name"] = self.name
        if self.value is not None:
            result["value"] = self.value
        if self.enabled is not None:
            result["enabled"] = self.enabled
        if self.bounds is not None:
            result["bounds"] = self.bounds.to_result()
        return result


@dataclass(frozen=True, slots=True)
class DesktopWindowInfo:
    """One live, non-minimized window owned by an allowlisted application."""

    window_id: int
    title: str | None
    focused: bool

    def to_result(self) -> dict[str, object]:
        """Return compact JSON-safe window metadata for multi-window selection."""
        return {
            "window_id": self.window_id,
            "title": self.title,
            "focused": self.focused,
        }


@dataclass(frozen=True, slots=True)
class AccessibilityState:
    """One retained observation with indexes and opaque refs scoped to its state ID."""

    state_id: str
    app_id: str
    app_name: str
    window: DesktopRect
    elements: tuple[AccessibilityElement, ...]
    truncated: bool
    stability: Literal["stable", "unstable", "truncated"] = "stable"
    window_id: int | None = None
    window_title: str | None = None
    windows: tuple[DesktopWindowInfo, ...] = ()
    has_attached_sheet: bool = False

    def element_ref(self, index: int) -> str:
        """Return the opaque reference for an element in this exact snapshot."""
        return hashlib.sha256(f"{self.state_id}:{index}".encode()).hexdigest()[:24]

    def to_result(self, *, include_elements: bool = True) -> dict[str, object]:
        """Return the app state sent to the model."""
        result: dict[str, object] = {
            "state_id": self.state_id,
            "app": {"id": self.app_id, "name": self.app_name},
            "window": self.window.to_result(),
        }
        if self.window_id is not None:
            result["window_id"] = self.window_id
        if self.window_title is not None:
            result["window_title"] = self.window_title
        if len(self.windows) > 1:
            result["windows"] = [window.to_result() for window in self.windows]
        if include_elements:
            result["elements"] = [
                {
                    **element.to_result(),
                    "ref": self.element_ref(element.index),
                }
                for element in self.elements
            ]
        result["truncated"] = self.truncated
        result["stability"] = "truncated" if self.truncated else self.stability
        return result


@dataclass(frozen=True, slots=True)
class AccessibilityCapture:
    """One revalidated capture or pointer target kept local to the desktop bridge."""

    state: AccessibilityState
    process_id: int | None
    window_id: int | None = None
    has_attached_sheet: bool = False
    allow_xpc_panel: bool = False


@dataclass(frozen=True, slots=True)
class KeyboardTarget:
    """One validated keyboard target and pre-input guard."""

    guard: Callable[[], None]
    process_id: int | None = None
    window_id: int | None = None
    window: DesktopRect | None = None
    allow_xpc_panel: bool = False

    def __call__(self) -> None:
        """Run the pre-input target guard."""
        self.guard()


@dataclass(frozen=True, slots=True)
class ElementActionTarget:
    """One validated semantic element plus its owning process and window geometry."""

    element: AccessibilityElement
    process_id: int | None
    window: DesktopRect
    window_id: int | None = None
    allow_xpc_panel: bool = False


@dataclass(frozen=True, slots=True)
class DesktopApp:
    """One locally allowed application and its current running state."""

    app_id: str
    name: str
    running: bool

    def to_result(self) -> dict[str, object]:
        """Return app metadata without exposing disallowed applications."""
        return {"id": self.app_id, "name": self.name, "running": self.running}


def app_targetable(app_id: str, allowed_app_ids: frozenset[str], *, all_apps: bool) -> bool:
    """Return whether an app may be targeted: a saved one, or with ``all_apps`` any but MindRoom's own."""
    return app_id in allowed_app_ids or (all_apps and app_id not in MINDROOM_APP_IDS)


class AccessibilityBackend(Protocol):
    """Platform accessibility operations used by the hybrid provider."""

    # Set while a live computer-scope grant extends the saved apps to every app and the primary screen.
    all_apps: bool

    def availability(self) -> dict[str, object]:
        """Describe the active semantic backend."""
        ...

    def list_apps(self) -> list[DesktopApp]:
        """List the applications named in the local allowlist, and with ``all_apps`` every running one."""
        ...

    def launch_app(self, app_id: str) -> None:
        """Launch or unhide one exact allowlisted application without stealing foreground focus."""
        ...

    def get_app_state(
        self,
        app_id: str,
        *,
        include_elements: bool = True,
        window_id: int | None = None,
    ) -> AccessibilityState:
        """Capture and cache one fresh semantic state."""
        ...

    def prepare_capture(self, app_id: str, state_id: str) -> AccessibilityCapture:
        """Revalidate state and bind capture to its exact local process."""
        ...

    def prepare_fallback(
        self,
        app_id: str,
        state_id: str,
        *,
        allow_window_fallback: bool = False,
    ) -> AccessibilityCapture:
        """Validate a fresh state, focus its app, and bind coordinate fallback to its process."""
        ...

    def prepare_keyboard(
        self,
        app_id: str,
        state_id: str,
        *,
        allow_window_fallback: bool = False,
    ) -> KeyboardTarget:
        """Validate a fresh state and return a background keyboard target and pre-input guard."""
        ...

    def element_for_action(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
    ) -> ElementActionTarget:
        """Validate a fresh state and return one indexed element plus its process and window target."""
        ...

    def click_element(self, app_id: str, state_id: str, element_index: int) -> None:
        """Invoke the semantic press action on one element."""
        ...

    def prepare_typing(self, app_id: str, state_id: str, element_index: int) -> KeyboardTarget:
        """Focus an exact editable element and return a background keyboard target and guard."""
        ...

    def set_value(self, app_id: str, state_id: str, element_index: int, value: str) -> None:
        """Set one accessibility value after verifying it is writable."""
        ...

    def perform_action(self, app_id: str, state_id: str, element_index: int, action: str) -> None:
        """Invoke one action explicitly advertised by the element."""
        ...


@dataclass(slots=True)
class _MacElementIdentity:
    ancestors: tuple[object, ...]
    content_fingerprint: str


@dataclass(frozen=True, slots=True)
class _AttachedSheet:
    element: object
    window_id: int | None
    rect: DesktopRect | None


@dataclass(frozen=True, slots=True)
class _ResolvedWindow:
    application: _RunningApplication
    window_element: object
    window: DesktopRect
    window_id: int | None
    window_title: str | None
    raw_window_title: str | None
    raw_title_attribute: object = None
    windows: tuple[DesktopWindowInfo, ...] = ()
    attached_sheets: tuple[_AttachedSheet, ...] = ()
    allow_xpc_panel: bool = False

    @property
    def has_attached_sheet(self) -> bool:
        return bool(self.attached_sheets)


@dataclass(slots=True)
class _StoredMacState:
    public: AccessibilityState
    fingerprint: str
    references: tuple[object, ...]
    application: _RunningApplication | None
    window_reference: object | None
    identities: tuple[_MacElementIdentity, ...] = ()
    created_at: float = field(default_factory=lambda: time.monotonic())
    tree_captured: bool = True
    window_id: int | None = None
    raw_window_title: str | None = None
    attached_sheets: tuple[_AttachedSheet, ...] = ()
    allow_xpc_panel: bool = False


class MacAccessibilityBackend:
    """macOS AXUIElement backend with exact app allowlisting and stale-state checks."""

    all_apps = False

    def __init__(self, allowed_app_ids: frozenset[str], screen_size: Callable[[], tuple[int, int]]) -> None:
        import AppKit  # noqa: PLC0415
        import ApplicationServices  # noqa: PLC0415

        self._allowed_app_ids = allowed_app_ids
        self._screen_size = screen_size
        self._services: Any = ApplicationServices
        self._workspace: _Workspace = AppKit.NSWorkspace.sharedWorkspace()  # ty: ignore[missing-attribute]
        self._states: OrderedDict[str, _StoredMacState] = OrderedDict()
        self._ax_enabled_pids: dict[int, object] = {}

    def availability(self) -> dict[str, object]:
        """Report whether macOS granted the process Accessibility permission."""
        return {
            "available": bool(self._services.AXIsProcessTrusted()),
            "backend": "macos_ax",
        }

    def list_apps(self) -> list[DesktopApp]:
        """List configured bundle identifiers, revealing other running apps only with ``all_apps``."""
        applications = [app for app in self._workspace.runningApplications() if app.bundleIdentifier() is not None]
        running = {
            str(app.bundleIdentifier()): str(app.localizedName() or app.bundleIdentifier()) for app in applications
        }
        apps: list[DesktopApp] = []
        listed = self._allowed_app_ids
        if self.all_apps:
            # Only apps with a Dock presence; background agents and XPC services stay reachable by bundle id.
            regular = {str(app.bundleIdentifier()) for app in applications if app.activationPolicy() == 0}
            listed = listed | (regular - MINDROOM_APP_IDS) | {PRIMARY_SCREEN_APP_ID}
        for app_id in sorted(listed):
            if app_id == PRIMARY_SCREEN_APP_ID:
                apps.append(DesktopApp(app_id, "Primary Screen", True))
                continue
            apps.append(DesktopApp(app_id, running.get(app_id, app_id), app_id in running))
        return apps

    def launch_app(self, app_id: str) -> None:
        """Launch or unhide one exact allowlisted application without stealing foreground focus."""
        self._require_allowed(app_id)
        if app_id == PRIMARY_SCREEN_APP_ID:
            msg = "The primary-screen fallback cannot be launched as an application."
            raise AccessibilityError(msg)
        try:
            application = self._running_application(app_id)
        except AccessibilityError:
            application_url = _resolve_application_url(self._workspace, app_id)
            try:
                _open_application_url(self._workspace, application_url, activates=False)
                application = self._wait_for_running_application(app_id)
            except AccessibilityActionOutcomeUnknownError:
                raise
            except AccessibilityError as exc:
                msg = "Application launch was requested, but its outcome is unknown; request list_apps before retrying."
                raise AccessibilityActionOutcomeUnknownError(msg) from exc
        is_hidden = getattr(application, "isHidden", None)
        unhide = getattr(application, "unhide", None)
        if callable(is_hidden) and callable(unhide) and bool(is_hidden()):
            unhide()
        for state_id, stored in list(self._states.items()):
            if stored.public.app_id == app_id:
                del self._states[state_id]

    def get_app_state(
        self,
        app_id: str,
        *,
        include_elements: bool = True,
        window_id: int | None = None,
    ) -> AccessibilityState:
        """Retain bounded observations for 120 monotonic seconds after collection."""
        self._require_allowed(app_id)
        if app_id == PRIMARY_SCREEN_APP_ID:
            if window_id is not None:
                msg = "The primary-screen fallback does not support window_id selection."
                raise AccessibilityError(msg)
            state = _primary_screen_state(self._screen_size(), state_id=uuid4().hex)
            self._remember_state(_StoredMacState(state, _state_fingerprint(state), (), None, None))
            return state
        state_id = uuid4().hex
        if not include_elements:
            resolved = self._resolve_window(app_id, window_id=window_id, include_windows=True)
            state = AccessibilityState(
                state_id=state_id,
                app_id=app_id,
                app_name=_application_name(resolved.application, app_id),
                window=resolved.window,
                elements=(),
                truncated=False,
                stability="stable",
                window_id=resolved.window_id,
                window_title=resolved.window_title,
                windows=resolved.windows,
                has_attached_sheet=resolved.has_attached_sheet,
            )
            self._remember_state(
                _StoredMacState(
                    state,
                    _state_fingerprint(state),
                    (),
                    resolved.application,
                    resolved.window_element,
                    tree_captured=False,
                    window_id=resolved.window_id,
                    raw_window_title=resolved.raw_window_title,
                    attached_sheets=resolved.attached_sheets,
                    allow_xpc_panel=resolved.allow_xpc_panel,
                ),
            )
            return state
        candidate = self._collect_app_state(app_id, state_id=state_id, window_id=window_id, include_windows=True)
        discovered_windows = candidate.public.windows
        if candidate.public.truncated:
            candidate.public = replace(candidate.public, stability="truncated")
            self._remember_state(candidate)
            return candidate.public
        matching_observations = 0
        for _ in range(_STATE_STABILIZATION_ATTEMPTS):
            time.sleep(_STATE_STABILIZATION_DELAY_SECONDS)
            application = candidate.application
            if application is None or candidate.window_reference is None:
                break
            current = self._collect_app_state(
                app_id,
                state_id=state_id,
                expected_pid=application.processIdentifier(),
                expected_window=candidate.window_reference,
                expected_window_id=candidate.window_id,
            )
            current.public = replace(current.public, windows=discovered_windows)
            if current.fingerprint == candidate.fingerprint:
                matching_observations += 1
            else:
                matching_observations = 0
            candidate = current
            if matching_observations >= _STATE_STABILIZATION_MATCHES:
                self._remember_state(current)
                return current.public
        candidate.public = replace(
            candidate.public,
            stability="truncated" if candidate.public.truncated else "unstable",
        )
        self._remember_state(candidate)
        return candidate.public

    def _remember_state(self, stored: _StoredMacState) -> None:
        self._prune_states()
        self._states[stored.public.state_id] = stored
        while len(self._states) > MAX_RETAINED_STATES:
            self._states.popitem(last=False)

    def _prune_states(self) -> None:
        now = time.monotonic()
        for state_id, stored in list(self._states.items()):
            if now - stored.created_at >= STATE_TTL_SECONDS:
                del self._states[state_id]

    def _stored_state(self, app_id: str, state_id: str) -> _StoredMacState:
        self._require_allowed(app_id)
        self._prune_states()
        stored = self._states.get(state_id)
        if stored is None or stored.public.app_id != app_id:
            msg = "Accessibility state is stale; request get_app_state again before acting."
            raise AccessibilityError(msg)
        return stored

    def prepare_fallback(
        self,
        app_id: str,
        state_id: str,
        *,
        allow_window_fallback: bool = False,
    ) -> AccessibilityCapture:
        """Revalidate exact state without activating and return the process/window target."""
        revalidate = self._current_window_state if allow_window_fallback else self._fresh_state
        stored = revalidate(app_id, state_id)
        process_id = None if stored.application is None else int(stored.application.processIdentifier())
        return AccessibilityCapture(
            stored.public,
            process_id,
            window_id=stored.window_id,
            has_attached_sheet=bool(stored.attached_sheets),
            allow_xpc_panel=stored.allow_xpc_panel,
        )

    def prepare_keyboard(
        self,
        app_id: str,
        state_id: str,
        *,
        allow_window_fallback: bool = False,
    ) -> KeyboardTarget:
        """Revalidate a target without activating and return a guard to run before each keyboard input."""
        revalidate = self._current_window_state if allow_window_fallback else self._fresh_state
        stored = revalidate(app_id, state_id)
        application = stored.application
        if application is None:
            return KeyboardTarget(_primary_screen_keyboard_guard)
        if stored.window_reference is None:
            msg = "Accessibility target window is missing; request get_app_state again before typing."
            raise AccessibilityError(msg)
        expected_pid = int(application.processIdentifier())
        expected_window = stored.window_reference
        expected_window_id = stored.window_id
        expected_rect = stored.public.window
        expected_title = stored.raw_window_title
        expected_sheets = _attached_sheet_signature(stored.attached_sheets)
        input_posted = False

        def guard() -> None:
            nonlocal input_posted
            try:
                resolved = self._resolve_window(
                    app_id,
                    expected_pid=expected_pid,
                    expected_window=expected_window,
                    expected_window_id=expected_window_id,
                )
            except AccessibilityError as exc:
                resolved = None
                cause: AccessibilityError | None = exc
            else:
                cause = None
            window_id_changed = (
                resolved is not None
                and expected_window_id is not None
                and resolved.window_id is not None
                and resolved.window_id != expected_window_id
            )
            title_changed = (
                not input_posted
                and resolved is not None
                and expected_title is not None
                and resolved.raw_window_title != expected_title
            )
            sheets_changed = (
                resolved is not None and _attached_sheet_signature(resolved.attached_sheets) != expected_sheets
            )
            if (
                resolved is None
                or resolved.window != expected_rect
                or window_id_changed
                or title_changed
                or sheets_changed
            ):
                if not input_posted:
                    msg = "The allowed application window changed before any input was sent; nothing was typed."
                    raise AccessibilityError(msg) from cause
                msg = "The allowed application window changed; input stopped and its outcome may be partial."
                raise AccessibilityActionOutcomeUnknownError(msg) from cause
            input_posted = True

        return KeyboardTarget(
            guard=guard,
            process_id=expected_pid,
            window_id=stored.window_id,
            window=expected_rect,
            allow_xpc_panel=stored.allow_xpc_panel,
        )

    def prepare_capture(self, app_id: str, state_id: str) -> AccessibilityCapture:
        """Revalidate app identity and window geometry without raising the app."""
        current = self._current_capture_state(app_id, state_id)
        process_id = None if current.application is None else int(current.application.processIdentifier())
        return AccessibilityCapture(
            current.public,
            process_id,
            window_id=current.window_id,
            has_attached_sheet=bool(current.attached_sheets),
            allow_xpc_panel=current.allow_xpc_panel,
        )

    def element_for_action(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
    ) -> ElementActionTarget:
        """Return one current element after structural revalidation without activating the app."""
        current, current_index = self._current_action_state(app_id, state_id, element_index)
        self._require_element_enabled(current, current_index)
        element = current.public.elements[current_index]
        if element.bounds is not None and not _element_inside_target_bounds(
            element.bounds,
            current.public.window,
            current.attached_sheets,
        ):
            msg = f"Accessibility element {element_index} is outside the allowed app window."
            raise AccessibilityError(msg)
        process_id = None if current.application is None else int(current.application.processIdentifier())
        return ElementActionTarget(
            element,
            process_id,
            window_id=current.window_id,
            window=current.public.window,
            allow_xpc_panel=current.allow_xpc_panel,
        )

    def click_element(self, app_id: str, state_id: str, element_index: int) -> None:
        """Perform AXPress only when the fresh element advertises it."""
        self.perform_action(app_id, state_id, element_index, self._services.kAXPressAction)

    def prepare_typing(self, app_id: str, state_id: str, element_index: int) -> KeyboardTarget:
        """Focus one exact nonsecure text field without raising the app and return a per-chunk guard."""
        current, index = self._current_action_state(app_id, state_id, element_index)
        reference = self._typing_target(current, index)
        content = self._element_content_fingerprint(reference, None)
        error = self._services.AXUIElementSetAttributeValue(reference, self._services.kAXFocusedAttribute, True)
        if error != self._services.kAXErrorSuccess:
            msg = "macOS did not confirm text-field focus; the action outcome is unknown."
            raise AccessibilityActionOutcomeUnknownError(msg)

        def guard() -> None:
            try:
                self._validate_typing_focus(app_id, state_id, element_index, reference, content)
            except AccessibilityError as exc:
                msg = "The exact text-field focus or target changed; typing stopped and its outcome may be partial."
                raise AccessibilityActionOutcomeUnknownError(msg) from exc

        guard()
        process_id = None if current.application is None else int(current.application.processIdentifier())
        return KeyboardTarget(
            guard=guard,
            process_id=process_id,
            window_id=current.window_id,
            window=current.public.window,
            allow_xpc_panel=current.allow_xpc_panel,
        )

    def _typing_target(self, stored: _StoredMacState, index: int) -> object:
        reference = self._writable_value_target(stored, index)
        if stored.public.elements[index].role not in {"AXTextField", "AXTextArea", "AXComboBox"}:
            msg = "Element-targeted typing requires an editable text field."
            raise AccessibilityError(msg)
        if not self._attribute_settable(reference, self._services.kAXFocusedAttribute):
            msg = "The selected text field cannot be focused exactly."
            raise AccessibilityError(msg)
        return reference

    def _validate_typing_focus(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
        reference: object,
        content: str,
    ) -> None:
        observed = self._stored_state(app_id, state_id)
        application = observed.application
        if application is None:
            msg = "The allowed application target is stale."
            raise AccessibilityError(msg)
        current = self._collect_app_state(
            app_id,
            state_id=state_id,
            expected_pid=application.processIdentifier(),
            expected_window=observed.window_reference,
            expected_window_id=observed.window_id,
        )
        indexes = [index for index, candidate in enumerate(current.references) if candidate == reference]
        if len(indexes) != 1:
            msg = "The focused text element was replaced."
            raise AccessibilityError(msg)
        index = indexes[0]
        previous = observed.public.elements[element_index]
        target = current.public.elements[index]
        app_reference = self._services.AXUIElementCreateApplication(application.processIdentifier())
        if (
            self._copy_attribute(app_reference, self._services.kAXFocusedUIElementAttribute) != reference
            or current.public.window != observed.public.window
            or replace(previous, index=index, parent_index=target.parent_index, value=target.value) != target
            or observed.identities[element_index].ancestors != current.identities[index].ancestors
            or self._element_content_fingerprint(reference, None) != content
        ):
            msg = "The exact text-field focus or identity changed."
            raise AccessibilityError(msg)
        self._typing_target(current, index)

    def set_value(self, app_id: str, state_id: str, element_index: int, value: str) -> None:
        """Set a writable AXValue after refreshing the element reference without raising the app."""
        current, current_index = self._current_action_state(app_id, state_id, element_index)
        reference = self._writable_value_target(current, current_index)
        element = current.public.elements[current_index]
        if element.role in _FOCUS_BEFORE_SET_ROLES and self._services.kAXPressAction in element.actions:
            focus_error = self._services.AXUIElementPerformAction(reference, self._services.kAXPressAction)
            if focus_error != self._services.kAXErrorSuccess:
                msg = f"macOS accessibility focus action returned error {focus_error}; the outcome is unknown."
                raise AccessibilityActionOutcomeUnknownError(msg)
        error = self._services.AXUIElementSetAttributeValue(
            reference,
            self._services.kAXValueAttribute,
            value,
        )
        if error != self._services.kAXErrorSuccess:
            msg = f"macOS accessibility value action returned error {error}; the outcome is unknown."
            raise AccessibilityActionOutcomeUnknownError(msg)
        self._verify_value_update(reference, value)

    def perform_action(self, app_id: str, state_id: str, element_index: int, action: str) -> None:
        """Perform only an action present in the fresh element's advertised action list without raising."""
        current, current_index = self._current_action_state(app_id, state_id, element_index)
        reference = self._advertised_action_target(current, current_index, action)
        error = self._services.AXUIElementPerformAction(reference, action)
        if error != self._services.kAXErrorSuccess:
            msg = f"macOS accessibility action returned error {error}; the outcome is unknown."
            raise AccessibilityActionOutcomeUnknownError(msg)

    def _fresh_state(self, app_id: str, state_id: str) -> _StoredMacState:
        stored = self._stored_state(app_id, state_id)
        if app_id == PRIMARY_SCREEN_APP_ID:
            current = _primary_screen_state(self._screen_size(), state_id=state_id)
            if _state_fingerprint(current) != stored.fingerprint:
                self._states.pop(state_id, None)
                msg = "Accessibility state changed; request get_app_state again before acting."
                raise AccessibilityError(msg)
            return stored
        if not stored.tree_captured or stored.public.stability != "stable" or stored.public.truncated:
            msg = "Accessibility fallback requires a stable complete observation; request get_app_state again."
            raise AccessibilityError(msg)
        application = stored.application
        if application is None or stored.window_reference is None:
            self._states.pop(state_id, None)
            msg = "Accessibility target is stale; request get_app_state again before acting."
            raise AccessibilityError(msg)
        try:
            current = self._collect_app_state(
                app_id,
                state_id=state_id,
                expected_pid=application.processIdentifier(),
                expected_window=stored.window_reference,
                expected_window_id=stored.window_id,
            )
        except AccessibilityError:
            self._states.pop(state_id, None)
            raise
        if current.fingerprint != stored.fingerprint or _fallback_identity(current) != _fallback_identity(stored):
            self._states.pop(state_id, None)
            msg = "Accessibility state changed; request get_app_state again before acting."
            raise AccessibilityError(msg)
        return replace(current, public=replace(current.public, windows=stored.public.windows))

    def _current_action_state(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
    ) -> tuple[_StoredMacState, int]:
        observed = self._stored_state(app_id, state_id)
        application = observed.application
        if application is None or observed.window_reference is None:
            msg = "Accessibility target is stale; request get_app_state again before acting."
            raise AccessibilityError(msg)
        try:
            current = self._collect_app_state(
                app_id,
                state_id=state_id,
                expected_pid=application.processIdentifier(),
                expected_window=observed.window_reference,
                expected_window_id=observed.window_id,
            )
        except AccessibilityError:
            self._states.pop(state_id, None)
            raise
        reference = self._validate_element_index(observed, element_index)
        matching_indexes = [index for index, candidate in enumerate(current.references) if candidate == reference]
        if len(matching_indexes) == 1:
            current_index = matching_indexes[0]
            previous = observed.public.elements[element_index]
            target = current.public.elements[current_index]
            # Enumeration offsets may shift, but the selected object and its ancestry cannot.
            same_target = replace(previous, index=target.index, parent_index=target.parent_index) == target
            same_identity = observed.identities[element_index] == current.identities[current_index]
            if same_target and same_identity and current.public.window == observed.public.window:
                return current, current_index
        self._states.pop(state_id, None)
        msg = "Accessibility target element changed; request get_app_state again before acting."
        raise AccessibilityError(msg)

    def _current_capture_state(self, app_id: str, state_id: str) -> _StoredMacState:
        return self._current_window_state(app_id, state_id, action="capture")

    def _current_window_state(self, app_id: str, state_id: str, *, action: str = "acting") -> _StoredMacState:
        observed = self._stored_state(app_id, state_id)
        if app_id == PRIMARY_SCREEN_APP_ID:
            return self._fresh_state(app_id, state_id)
        application = observed.application
        if application is None or observed.window_reference is None:
            msg = "Accessibility target is stale; request get_app_state again before acting."
            raise AccessibilityError(msg)
        try:
            resolved = self._resolve_window(
                app_id,
                expected_pid=application.processIdentifier(),
                expected_window=observed.window_reference,
                expected_window_id=observed.window_id,
            )
        except AccessibilityError:
            self._states.pop(state_id, None)
            raise
        if (
            observed.window_id is not None
            and resolved.window_id is not None
            and resolved.window_id != observed.window_id
        ):
            self._states.pop(state_id, None)
            msg = f"Accessibility target window changed; request get_app_state again before {action}."
            raise AccessibilityWindowChangedError(msg)
        if resolved.window != observed.public.window:
            self._states.pop(state_id, None)
            msg = f"Accessibility target window geometry changed; request get_app_state again before {action}."
            raise AccessibilityWindowChangedError(msg)
        if observed.raw_window_title is not None and resolved.raw_window_title != observed.raw_window_title:
            self._states.pop(state_id, None)
            msg = f"Accessibility target window title changed; request get_app_state again before {action}."
            raise AccessibilityWindowChangedError(msg)
        if _attached_sheet_signature(resolved.attached_sheets) != _attached_sheet_signature(observed.attached_sheets):
            self._states.pop(state_id, None)
            msg = f"Accessibility target window sheet changed; request get_app_state again before {action}."
            raise AccessibilityWindowChangedError(msg)
        resolved_window_id = resolved.window_id if resolved.window_id is not None else observed.window_id
        return replace(
            observed,
            application=resolved.application,
            window_id=resolved_window_id,
            attached_sheets=resolved.attached_sheets,
            allow_xpc_panel=resolved.allow_xpc_panel,
        )

    def _resolve_window(
        self,
        app_id: str,
        *,
        expected_pid: int | None = None,
        expected_window: object | None = None,
        expected_window_id: int | None = None,
        window_id: int | None = None,
        include_windows: bool = False,
    ) -> _ResolvedWindow:
        if not self._services.AXIsProcessTrusted():
            msg = "macOS Accessibility permission is required for semantic desktop state."
            raise AccessibilityError(msg)
        application = self._running_application(app_id, expected_pid=expected_pid)
        app_pid = int(application.processIdentifier())
        app_element = self._services.AXUIElementCreateApplication(app_pid)
        focused = self._copy_attribute(app_element, self._services.kAXFocusedWindowAttribute)
        raw_windows: object = _UNSET
        if expected_window is not None:
            window_element, raw_windows = self._pinned_window_element(
                app_element,
                expected_window=expected_window,
                focused=focused,
            )
        else:
            window_element, raw_windows = self._window_element(
                app_element,
                window_id=window_id,
                focused=focused,
            )
        window = self._element_rect(window_element)
        if window is None:
            msg = f"Allowed application {app_id!r} has no readable window bounds."
            raise AccessibilityError(msg)
        resolved_window_id = macos_skylight.ax_window_id(window_element)
        if (
            expected_window is not None
            and expected_window_id is not None
            and resolved_window_id is not None
            and resolved_window_id != expected_window_id
        ):
            msg = "Accessibility target window changed; request get_app_state again before acting."
            raise AccessibilityWindowChangedError(msg)
        raw_title_attribute = self._copy_attribute(window_element, self._services.kAXTitleAttribute)
        raw_window_title = _stripped_title(raw_title_attribute)
        window_title = _bounded_text(raw_window_title)
        attached_sheets = self._attached_sheet_info(window_element)
        windows = (
            self._enumerate_windows(
                app_element,
                focused=focused,
                raw_windows=raw_windows,
                known_window=window_element,
                known_window_id=resolved_window_id,
                known_window_title=window_title,
            )
            if include_windows
            else ()
        )
        allow_xpc_panel = self._allow_xpc_panel(
            window_element,
            app_pid=app_pid,
            window_id=resolved_window_id,
            has_attached_sheet=bool(attached_sheets),
        )
        return _ResolvedWindow(
            application=application,
            window_element=window_element,
            window=window,
            window_id=resolved_window_id,
            window_title=window_title,
            raw_window_title=raw_window_title,
            raw_title_attribute=raw_title_attribute,
            windows=windows,
            attached_sheets=attached_sheets,
            allow_xpc_panel=allow_xpc_panel,
        )

    def _ensure_app_ax_enabled(self, application: _RunningApplication, app_id: str) -> None:
        """Enable occluded AX trees once per (pid, launch_date) for Chromium/Electron apps."""
        pid = int(application.processIdentifier())
        launch_date_getter = getattr(application, "launchDate", None)
        launch_date = launch_date_getter() if callable(launch_date_getter) else None
        if pid in self._ax_enabled_pids and self._ax_enabled_pids[pid] == launch_date:
            return
        app_element = self._services.AXUIElementCreateApplication(pid)
        success = self._services.kAXErrorSuccess
        unsupported = getattr(self._services, "kAXErrorAttributeUnsupported", -25205)
        error = self._services.AXUIElementSetAttributeValue(app_element, "AXManualAccessibility", True)
        should_cache = error == success
        if error == unsupported:
            if app_id in _CHROMIUM_APP_IDS or app_id.startswith("com.electron."):
                fallback_error = self._services.AXUIElementSetAttributeValue(
                    app_element,
                    "AXEnhancedUserInterface",
                    True,
                )
                should_cache = fallback_error in {success, unsupported}
            else:
                should_cache = True
        if should_cache:
            if len(self._ax_enabled_pids) >= 256:
                self._ax_enabled_pids.pop(next(iter(self._ax_enabled_pids)))
            self._ax_enabled_pids[pid] = launch_date

    def _collect_app_state(
        self,
        app_id: str,
        *,
        state_id: str,
        expected_pid: int | None = None,
        expected_window: object | None = None,
        expected_window_id: int | None = None,
        window_id: int | None = None,
        include_windows: bool = False,
    ) -> _StoredMacState:
        resolved = self._resolve_window(
            app_id,
            expected_pid=expected_pid,
            expected_window=expected_window,
            expected_window_id=expected_window_id,
            window_id=window_id,
            include_windows=include_windows,
        )
        self._ensure_app_ax_enabled(resolved.application, app_id)
        elements, references, identities, truncated = self._flatten_tree(
            resolved.window_element,
            root_title=resolved.raw_title_attribute,
        )
        state = AccessibilityState(
            state_id=state_id,
            app_id=app_id,
            app_name=_application_name(resolved.application, app_id),
            window=resolved.window,
            elements=elements,
            truncated=truncated,
            window_id=resolved.window_id,
            window_title=resolved.window_title,
            windows=resolved.windows,
            has_attached_sheet=resolved.has_attached_sheet,
        )
        return _StoredMacState(
            state,
            _state_fingerprint(state),
            references,
            resolved.application,
            resolved.window_element,
            identities,
            window_id=resolved.window_id,
            raw_window_title=resolved.raw_window_title,
            attached_sheets=resolved.attached_sheets,
            allow_xpc_panel=resolved.allow_xpc_panel,
        )

    def _flatten_tree(
        self,
        root: object,
        *,
        root_title: object = _UNSET,
    ) -> tuple[tuple[AccessibilityElement, ...], tuple[object, ...], tuple[_MacElementIdentity, ...], bool]:
        sheet_queue: deque[tuple[object, int, int, int | None, tuple[object, ...]]] = deque()
        queue: deque[tuple[object, int, int, int | None, tuple[object, ...]]] = deque([(root, 0, 0, None, ())])
        seen: set[object] = {root}
        elements: list[AccessibilityElement] = []
        references: list[object] = []
        identities: list[_MacElementIdentity] = []
        visited = 0
        truncated = False
        while (sheet_queue or queue) and visited < _MAX_VISITED_ELEMENTS:
            from_sheet = bool(sheet_queue)
            reference, depth, raw_depth, parent_index, ancestors = (sheet_queue if from_sheet else queue).popleft()
            visited += 1
            role = _bounded_text(self._copy_attribute(reference, self._services.kAXRoleAttribute)) or "AXUnknown"
            subrole = _bounded_text(self._copy_attribute(reference, self._services.kAXSubroleAttribute))
            raw_actions = self._raw_action_names(reference)
            actions = _public_action_names(raw_actions)
            prefetched_title = root_title if raw_depth == 0 else _UNSET
            raw_labels = self._raw_labels(reference, title=prefetched_title)
            name = _first_bounded_text(raw_labels)
            secure = role == "AXSecureTextField" or subrole == "AXSecureTextField"
            raw_value = None if secure else self._copy_attribute(reference, self._services.kAXValueAttribute)
            value = _bounded_value(raw_value)
            include, settable = self._element_inclusion(
                reference,
                depth=depth,
                role=role,
                name=name,
                value=value,
                actions=actions,
                secure=secure,
            )
            current_parent = parent_index
            if include:
                if len(elements) >= MAX_ACCESSIBILITY_ELEMENTS:
                    truncated = True
                    break
                index = len(elements)
                if settable is None:
                    settable = not secure and self._attribute_settable(reference, self._services.kAXValueAttribute)
                enabled_value = self._copy_attribute(reference, self._services.kAXEnabledAttribute)
                enabled = enabled_value if isinstance(enabled_value, bool) else None
                elements.append(
                    AccessibilityElement(
                        index=index,
                        depth=depth,
                        parent_index=parent_index,
                        role=role,
                        subrole=subrole,
                        name=name,
                        value=value,
                        enabled=enabled,
                        settable=settable,
                        bounds=self._element_rect(reference),
                        actions=actions,
                    ),
                )
                references.append(reference)
                identities.append(
                    _MacElementIdentity(
                        ancestors,
                        self._element_content_fingerprint(
                            reference,
                            raw_value,
                            raw_labels=raw_labels,
                            raw_actions=raw_actions,
                        ),
                    ),
                )
                current_parent = index
            truncated |= _enqueue_descendants(
                sheet_queue=sheet_queue,
                queue=queue,
                seen=seen,
                sheets=self._attached_sheets(reference) if role in _SHEET_HOST_ROLES else (),
                children=self._children(reference, role=role),
                from_sheet=from_sheet,
                depth=depth + 1 if include else depth,
                raw_depth=raw_depth + 1,
                parent_index=current_parent,
                ancestors=(*ancestors, reference),
                budget=_MAX_VISITED_ELEMENTS - visited,
            )
        if sheet_queue or queue or visited >= _MAX_VISITED_ELEMENTS:
            truncated = True
        return tuple(elements), tuple(references), tuple(identities), truncated

    def _element_inclusion(
        self,
        reference: object,
        *,
        depth: int,
        role: str,
        name: str | None,
        value: object,
        actions: tuple[str, ...],
        secure: bool,
    ) -> tuple[bool, bool | None]:
        has_value = value is not None and (not isinstance(value, str) or bool(value.strip()))
        include = (
            depth == 0
            or role not in _CONTAINER_ROLES
            or name is not None
            or has_value
            or any(action not in _PRESENTATION_ONLY_ACTIONS for action in actions)
        )
        if not include and role == "AXCell" and not secure:
            settable = self._attribute_settable(reference, self._services.kAXValueAttribute)
            return settable, settable
        return include, None

    def _element_content_fingerprint(
        self,
        reference: object,
        raw_value: object,
        *,
        raw_labels: tuple[object, object, object, object] | None = None,
        raw_actions: list[str] | None | _UnsetType = _UNSET,
    ) -> str:
        # Hash full local text: truncation of the public tree must not hide a changed target.
        labels = self._raw_labels(reference) if raw_labels is None else raw_labels
        fetched_actions = self._raw_action_names(reference) if isinstance(raw_actions, _UnsetType) else raw_actions
        content: list[object] = [*labels, raw_value]
        if fetched_actions is not None:
            content.append(json.dumps(sorted(fetched_actions)))
        else:
            content.append(None)
        scalars = [value if isinstance(value, str) else _bounded_value(value) for value in content]
        return hashlib.sha256(json.dumps(scalars, ensure_ascii=True).encode()).hexdigest()

    def _running_application(self, app_id: str, *, expected_pid: int | None = None) -> _RunningApplication:
        matches = [
            application
            for application in self._workspace.runningApplications()
            if application.bundleIdentifier() == app_id
        ]
        if not matches:
            msg = f"Allowed application {app_id!r} is not running."
            raise AccessibilityError(msg)
        if expected_pid is not None:
            exact = [application for application in matches if application.processIdentifier() == expected_pid]
            if not exact:
                msg = "Accessibility target app process changed; request get_app_state again before acting."
                raise AccessibilityError(msg)
            return exact[0]
        active = [application for application in matches if application.isActive()]
        return active[0] if active else matches[0]

    def _wait_for_running_application(self, app_id: str) -> _RunningApplication:
        for _ in range(_LAUNCH_ATTEMPTS):
            try:
                return self._running_application(app_id)
            except AccessibilityError:
                time.sleep(_STATE_STABILIZATION_DELAY_SECONDS)
        msg = "Application launch was requested, but its outcome is unknown; request list_apps before trying again."
        raise AccessibilityActionOutcomeUnknownError(msg)

    def _require_not_minimized(self, window: object) -> None:
        if self._copy_attribute(window, self._services.kAXMinimizedAttribute) is True:
            msg = "Allowed application window is minimized; restore it locally before requesting state."
            raise AccessibilityError(msg)

    def _pinned_window_element(
        self,
        app_element: object,
        *,
        expected_window: object,
        focused: object | None,
    ) -> tuple[object, object]:
        if focused is not None and focused == expected_window:
            self._require_not_minimized(focused)
            return focused, _UNSET
        raw_windows = self._copy_attribute(app_element, self._services.kAXWindowsAttribute)
        if isinstance(raw_windows, Sequence) and not isinstance(raw_windows, str):
            for candidate in raw_windows:
                if candidate == expected_window:
                    self._require_not_minimized(candidate)
                    return candidate, raw_windows
        msg = "Accessibility target window changed; request get_app_state again before acting."
        raise AccessibilityWindowChangedError(msg)

    def _window_element(
        self,
        app_element: object,
        *,
        window_id: int | None = None,
        focused: object | None | _UnsetType = _UNSET,
    ) -> tuple[object, object]:
        resolved_focused = (
            self._copy_attribute(app_element, self._services.kAXFocusedWindowAttribute)
            if isinstance(focused, _UnsetType)
            else focused
        )
        raw_windows: object = _UNSET
        if window_id is not None:
            if isinstance(window_id, bool) or not isinstance(window_id, int) or window_id <= 0:
                msg = "Window ID must be a positive integer."
                raise AccessibilityError(msg)
            raw_windows = self._copy_attribute(app_element, self._services.kAXWindowsAttribute)
            candidates = _unique_window_candidates(raw_windows, resolved_focused)
            matches = [candidate for candidate in candidates if macos_skylight.ax_window_id(candidate) == window_id]
            if len(matches) != 1:
                msg = f"Allowed application has no accessible window with window_id {window_id}."
                raise AccessibilityError(msg)
            window = matches[0]
        elif resolved_focused is not None:
            window = resolved_focused
        else:
            raw_windows = self._copy_attribute(app_element, self._services.kAXWindowsAttribute)
            if not isinstance(raw_windows, Sequence) or isinstance(raw_windows, str) or not raw_windows:
                msg = "Allowed application has no accessible window."
                raise AccessibilityError(msg)
            window = raw_windows[0]
        self._require_not_minimized(window)
        return window, raw_windows

    def _enumerate_windows(
        self,
        app_element: object,
        *,
        focused: object | None,
        raw_windows: object = _UNSET,
        known_window: object | None = None,
        known_window_id: int | None = None,
        known_window_title: str | None = None,
    ) -> tuple[DesktopWindowInfo, ...]:
        windows_value = (
            self._copy_attribute(app_element, self._services.kAXWindowsAttribute)
            if isinstance(raw_windows, _UnsetType)
            else raw_windows
        )
        candidates = _unique_window_candidates(windows_value, focused)
        focused_window_id = (
            known_window_id
            if focused is not None and known_window is not None and focused == known_window
            else (macos_skylight.ax_window_id(focused) if focused is not None else None)
        )
        listed: list[DesktopWindowInfo] = []
        seen_ids: set[int] = set()
        for candidate in candidates:
            if len(listed) >= _MAX_LISTED_WINDOWS:
                break
            is_known = known_window is not None and candidate == known_window
            if not is_known and self._copy_attribute(candidate, self._services.kAXMinimizedAttribute) is True:
                continue
            candidate_id = known_window_id if is_known else macos_skylight.ax_window_id(candidate)
            if candidate_id is None or candidate_id in seen_ids:
                continue
            seen_ids.add(candidate_id)
            is_focused = focused is not None and (
                candidate == focused or (focused_window_id is not None and candidate_id == focused_window_id)
            )
            title = (
                known_window_title
                if is_known
                else _bounded_text(self._copy_attribute(candidate, self._services.kAXTitleAttribute))
            )
            listed.append(DesktopWindowInfo(window_id=candidate_id, title=title, focused=is_focused))
        return tuple(listed)

    def _attached_sheets(self, reference: object) -> tuple[object, ...]:
        sheets_attr = getattr(self._services, "kAXSheetsAttribute", "AXSheets")
        sheets = self._copy_attribute(reference, sheets_attr)
        if not isinstance(sheets, Sequence) or isinstance(sheets, str):
            return ()
        return tuple(sheets)

    def _attached_sheet_info(self, window_element: object) -> tuple[_AttachedSheet, ...]:
        return tuple(
            _AttachedSheet(
                element=sheet,
                window_id=macos_skylight.ax_window_id(sheet),
                rect=self._element_rect(sheet),
            )
            for sheet in self._attached_sheets(window_element)
        )

    def _element_pid(self, reference: object) -> int | None:
        get_pid = getattr(self._services, "AXUIElementGetPid", None)
        if not callable(get_pid):
            return None
        result = get_pid(reference, None)
        if not isinstance(result, tuple) or len(result) != 2:
            return None
        error, pid = result
        if error != self._services.kAXErrorSuccess or isinstance(pid, bool) or not isinstance(pid, int):
            return None
        return pid

    def _allow_xpc_panel(
        self,
        window_element: object,
        *,
        app_pid: int,
        window_id: int | None,
        has_attached_sheet: bool,
    ) -> bool:
        if window_id is None:
            return False
        if has_attached_sheet:
            return True
        role = _bounded_text(self._copy_attribute(window_element, self._services.kAXRoleAttribute))
        subrole = _bounded_text(self._copy_attribute(window_element, self._services.kAXSubroleAttribute))
        if role == "AXSheet" or subrole in _XPC_PANEL_SUBROLES:
            return True
        element_pid = self._element_pid(window_element)
        return element_pid is not None and element_pid != app_pid

    def _raw_labels(
        self,
        reference: object,
        *,
        title: object = _UNSET,
    ) -> tuple[object, object, object, object]:
        resolved_title = (
            self._copy_attribute(reference, self._services.kAXTitleAttribute)
            if isinstance(title, _UnsetType)
            else title
        )
        return (
            resolved_title,
            self._copy_attribute(reference, self._services.kAXDescriptionAttribute),
            self._copy_attribute(reference, self._services.kAXHelpAttribute),
            self._copy_attribute(reference, self._services.kAXIdentifierAttribute),
        )

    def _element_rect(self, reference: object) -> DesktopRect | None:
        position = self._copy_attribute(reference, self._services.kAXPositionAttribute)
        size = self._copy_attribute(reference, self._services.kAXSizeAttribute)
        if position is None or size is None:
            return None
        position_ok, point = self._services.AXValueGetValue(
            position,
            self._services.kAXValueCGPointType,
            None,
        )
        size_ok, dimensions = self._services.AXValueGetValue(
            size,
            self._services.kAXValueCGSizeType,
            None,
        )
        if not position_ok or not size_ok or point is None or dimensions is None:
            return None
        width = round(dimensions.width)
        height = round(dimensions.height)
        if width <= 0 or height <= 0:
            return None
        return DesktopRect(round(point.x), round(point.y), width, height)

    def _children(self, reference: object, *, role: str) -> tuple[object, ...]:
        children = None
        if role in _VISIBLE_ROW_CONTAINER_ROLES:
            children = self._copy_attribute(reference, "AXVisibleRows")
        if children is None:
            children = self._copy_attribute(reference, self._services.kAXChildrenAttribute)
        if children is None:
            children = self._copy_attribute(reference, "AXChildrenInNavigationOrder")
        if not isinstance(children, Sequence) or isinstance(children, str):
            return ()
        return tuple(children)

    def _raw_action_names(self, reference: object) -> list[str] | None:
        error, actions = self._services.AXUIElementCopyActionNames(reference, None)
        if error != self._services.kAXErrorSuccess or not isinstance(actions, Sequence) or isinstance(actions, str):
            return None
        return [action for action in actions if isinstance(action, str)]

    def _attribute_settable(self, reference: object, attribute: str) -> bool:
        error, settable = self._services.AXUIElementIsAttributeSettable(reference, attribute, None)
        return error == self._services.kAXErrorSuccess and settable is True

    def _copy_attribute(self, reference: object, attribute: str) -> object | None:
        error, value = self._services.AXUIElementCopyAttributeValue(reference, attribute, None)
        return value if error == self._services.kAXErrorSuccess else None

    @staticmethod
    def _validate_element_index(stored: _StoredMacState, element_index: int) -> object:
        if not 0 <= element_index < len(stored.references):
            msg = f"Accessibility element index {element_index} is outside the current state."
            raise AccessibilityError(msg)
        return stored.references[element_index]

    @staticmethod
    def _require_element_enabled(stored: _StoredMacState, element_index: int) -> None:
        MacAccessibilityBackend._validate_element_index(stored, element_index)
        if stored.public.elements[element_index].enabled is False:
            msg = f"Accessibility element {element_index} is disabled."
            raise AccessibilityError(msg)

    def _writable_value_target(self, stored: _StoredMacState, element_index: int) -> object:
        reference = self._validate_element_index(stored, element_index)
        self._require_element_enabled(stored, element_index)
        element = stored.public.elements[element_index]
        if element.role == "AXSecureTextField" or element.subrole == "AXSecureTextField":
            msg = "Secure text fields cannot be read or changed through the desktop bridge."
            raise AccessibilityError(msg)
        if not element.settable:
            msg = f"Accessibility element {element_index} does not expose a writable value."
            raise AccessibilityError(msg)
        return reference

    def _advertised_action_target(
        self,
        stored: _StoredMacState,
        element_index: int,
        action: str,
    ) -> object:
        reference = self._validate_element_index(stored, element_index)
        self._require_element_enabled(stored, element_index)
        if action not in stored.public.elements[element_index].actions:
            msg = f"Accessibility element {element_index} does not advertise action {action!r}."
            raise AccessibilityError(msg)
        return reference

    def _verify_value_update(self, reference: object, requested_value: str) -> None:
        for _ in range(_VALUE_VERIFICATION_ATTEMPTS):
            observed_value = self._copy_attribute(reference, self._services.kAXValueAttribute)
            if observed_value == requested_value:
                return
            time.sleep(_STATE_STABILIZATION_DELAY_SECONDS)
        msg = "macOS accepted the accessibility value action but did not expose the requested value; the outcome is unknown."
        raise AccessibilityActionOutcomeUnknownError(msg)

    def _require_allowed(self, app_id: str) -> None:
        if not app_targetable(app_id, self._allowed_app_ids, all_apps=self.all_apps):
            msg = f"Application {app_id!r} is not in the local desktop allowlist."
            raise AccessibilityError(msg)


class ScreenshotOnlyAccessibilityBackend:
    """Portable state binding for explicit primary-screen coordinate fallback."""

    all_apps = False

    def __init__(self, allowed_app_ids: frozenset[str], screen_size: Callable[[], tuple[int, int]]) -> None:
        self._allowed_app_ids = allowed_app_ids
        self._screen_size = screen_size
        self._state: AccessibilityState | None = None

    def availability(self) -> dict[str, object]:
        """Report that semantic elements are unavailable on this platform."""
        return {"available": False, "backend": "screenshot_only"}

    def list_apps(self) -> list[DesktopApp]:
        """Expose only the explicit primary-screen fallback target."""
        return [
            DesktopApp(
                app_id,
                "Primary Screen" if app_id == PRIMARY_SCREEN_APP_ID else app_id,
                app_id == PRIMARY_SCREEN_APP_ID,
            )
            for app_id in sorted(self._allowed_app_ids | ({PRIMARY_SCREEN_APP_ID} if self.all_apps else frozenset()))
        ]

    def launch_app(self, app_id: str) -> None:
        """Reject application launch when semantic app scoping is unavailable."""
        self._require_primary(app_id)
        msg = "Application launch is currently available only on macOS."
        raise AccessibilityError(msg)

    def get_app_state(
        self,
        app_id: str,
        *,
        include_elements: bool = True,
        window_id: int | None = None,
    ) -> AccessibilityState:
        """Create an empty state bound to the current primary-screen geometry."""
        del include_elements
        self._require_primary(app_id)
        if window_id is not None:
            msg = "The primary-screen fallback does not support window_id selection."
            raise AccessibilityError(msg)
        self._state = _primary_screen_state(self._screen_size(), state_id=uuid4().hex)
        return self._state

    def prepare_fallback(
        self,
        app_id: str,
        state_id: str,
        *,
        allow_window_fallback: bool = False,
    ) -> AccessibilityCapture:
        """Validate that coordinate fallback still targets the latest screen geometry."""
        del allow_window_fallback
        return self.prepare_capture(app_id, state_id)

    def prepare_keyboard(
        self,
        app_id: str,
        state_id: str,
        *,
        allow_window_fallback: bool = False,
    ) -> KeyboardTarget:
        """Validate that keyboard fallback still targets the latest screen geometry."""
        self.prepare_fallback(app_id, state_id, allow_window_fallback=allow_window_fallback)
        return KeyboardTarget(_primary_screen_keyboard_guard)

    def prepare_capture(self, app_id: str, state_id: str) -> AccessibilityCapture:
        """Validate that capture still targets the latest screen geometry."""
        self._require_primary(app_id)
        if self._state is None or self._state.state_id != state_id:
            msg = "Desktop state is stale; request get_app_state again before acting."
            raise AccessibilityError(msg)
        current = _primary_screen_state(self._screen_size(), state_id=state_id)
        if _state_fingerprint(current) != _state_fingerprint(self._state):
            self._state = None
            msg = "Desktop geometry changed; request get_app_state again before acting."
            raise AccessibilityWindowChangedError(msg)
        return AccessibilityCapture(self._state, None)

    def element_for_action(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
    ) -> ElementActionTarget:
        """Reject semantic element use when only pixels are available."""
        self.prepare_fallback(app_id, state_id)
        msg = f"Accessibility elements are unavailable; element index {element_index} cannot be used."
        raise AccessibilityError(msg)

    def click_element(self, app_id: str, state_id: str, element_index: int) -> None:
        """Reject semantic clicking on a screenshot-only backend."""
        self.element_for_action(app_id, state_id, element_index)

    def prepare_typing(self, app_id: str, state_id: str, element_index: int) -> KeyboardTarget:  # noqa: ARG002
        """Reject element typing when the platform cannot verify exact AX focus."""
        self._require_primary(app_id)
        msg = "Element-targeted typing requires macOS accessibility."
        raise AccessibilityError(msg)

    def set_value(self, app_id: str, state_id: str, element_index: int, value: str) -> None:
        """Reject semantic value changes on a screenshot-only backend."""
        del value
        self.element_for_action(app_id, state_id, element_index)

    def perform_action(self, app_id: str, state_id: str, element_index: int, action: str) -> None:
        """Reject semantic actions on a screenshot-only backend."""
        del action
        self.element_for_action(app_id, state_id, element_index)

    def _require_primary(self, app_id: str) -> None:
        if not app_targetable(app_id, self._allowed_app_ids, all_apps=self.all_apps):
            msg = f"Application {app_id!r} is not in the local desktop allowlist."
            raise AccessibilityError(msg)
        if app_id != PRIMARY_SCREEN_APP_ID:
            msg = "Semantic application accessibility is currently available only on macOS."
            raise AccessibilityError(msg)


def _primary_screen_keyboard_guard() -> None:
    """Accept any focused app: the primary-screen target already covers the whole screen."""


def _application_name(application: _RunningApplication, app_id: str) -> str:
    return _bounded_text(application.localizedName()) or _bounded_text(app_id) or app_id[:_MAX_TEXT_LENGTH]


def _require_valid_activation_app_id(app_id: str) -> None:
    """Reject bundle IDs that do not match the expected reverse-DNS character set."""
    if re.fullmatch(r"[A-Za-z0-9.-]+", app_id) is None:
        msg = "Allowed application has an invalid bundle identifier for activation."
        raise AccessibilityError(msg)


def _resolve_application_url(workspace: _Workspace, app_id: str) -> object:
    """Resolve the installed bundle URL for one exact allowlisted bundle ID."""
    _require_valid_activation_app_id(app_id)
    url = workspace.URLForApplicationWithBundleIdentifier_(app_id)
    if url is None:
        msg = f"Allowed application {app_id!r} is not installed."
        raise AccessibilityError(msg)
    return url


def _open_application_url(workspace: _Workspace, url: object, *, activates: bool = False) -> None:
    """Launch one resolved app bundle URL through NSWorkspace without AppleEvents."""
    import AppKit  # noqa: PLC0415

    config = AppKit.NSWorkspaceOpenConfiguration.configuration()  # ty: ignore[missing-attribute]
    config.setActivates_(activates)
    config.setHides_(False)
    config.setCreatesNewApplicationInstance_(False)
    done = threading.Event()
    open_error: list[object] = []

    def completion_handler(_running_app: object, error: object) -> None:
        if error is not None:
            open_error.append(error)
        done.set()

    workspace.openApplicationAtURL_configuration_completionHandler_(url, config, completion_handler)
    if not done.wait(timeout=_OPEN_APPLICATION_TIMEOUT_SECONDS):
        msg = "Allowed application activation request timed out."
        raise AccessibilityError(msg)
    if open_error:
        msg = "Allowed application activation request failed before input."
        raise AccessibilityError(msg)


def create_accessibility_backend(
    allowed_app_ids: frozenset[str],
    screen_size: Callable[[], tuple[int, int]],
) -> AccessibilityBackend:
    """Create the native semantic backend or a state-bound pixel fallback."""
    if sys.platform == "darwin":
        try:
            return MacAccessibilityBackend(allowed_app_ids, screen_size)
        except ImportError:
            return ScreenshotOnlyAccessibilityBackend(allowed_app_ids, screen_size)
    return ScreenshotOnlyAccessibilityBackend(allowed_app_ids, screen_size)


def _primary_screen_state(screen_size: tuple[int, int], *, state_id: str) -> AccessibilityState:
    width, height = screen_size
    return AccessibilityState(
        state_id=state_id,
        app_id=PRIMARY_SCREEN_APP_ID,
        app_name="Primary Screen",
        window=DesktopRect(0, 0, width, height),
        elements=(),
        truncated=False,
    )


def _fallback_identity(stored: _StoredMacState) -> tuple[tuple[object, tuple[object, ...], str], ...]:
    """Keep native object, ancestry and unabridged content checks for nonpassive targets."""
    return tuple(
        (stored.references[index], stored.identities[index].ancestors, stored.identities[index].content_fingerprint)
        for index, element in enumerate(stored.public.elements)
        if not _passive_volatile_element(element)
    )


def _passive_volatile_element(element: AccessibilityElement) -> bool:
    return (
        element.role in _PASSIVE_VOLATILE_ROLES
        and not element.settable
        and not any(action not in _PRESENTATION_ONLY_ACTIONS for action in element.actions)
    )


def _state_fingerprint(state: AccessibilityState) -> str:
    structural = {
        "app_id": state.app_id,
        "window": state.window.to_result(),
        "window_id": state.window_id,
        "window_title": state.window_title,
        "has_attached_sheet": state.has_attached_sheet,
        "elements": [
            {
                "depth": element.depth,
                "parent_index": element.parent_index,
                "role": element.role,
                "subrole": element.subrole,
                "name": None if _passive_volatile_element(element) else element.name,
                "value": None if _passive_volatile_element(element) else element.value,
                "enabled": element.enabled,
                "settable": element.settable,
                "bounds": (
                    element.bounds.to_result()
                    if element.bounds is not None
                    and (element.role != "AXImage" or element.settable or bool(element.actions))
                    else None
                ),
                "actions": element.actions,
            }
            for element in state.elements
        ],
        "truncated": state.truncated,
    }
    encoded = json.dumps(structural, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _enqueue_children(
    queue: deque[tuple[object, int, int, int | None, tuple[object, ...]]],
    seen: set[object],
    children: tuple[object, ...],
    *,
    depth: int,
    raw_depth: int,
    parent_index: int | None,
    ancestors: tuple[object, ...],
    remaining: int,
) -> bool:
    for child in children:
        if child in seen:
            continue
        if remaining <= 0:
            return True
        seen.add(child)
        queue.append((child, depth, raw_depth, parent_index, ancestors))
        remaining -= 1
    return False


def _enqueue_descendants(
    *,
    sheet_queue: deque[tuple[object, int, int, int | None, tuple[object, ...]]],
    queue: deque[tuple[object, int, int, int | None, tuple[object, ...]]],
    seen: set[object],
    sheets: tuple[object, ...],
    children: tuple[object, ...],
    from_sheet: bool,
    depth: int,
    raw_depth: int,
    parent_index: int | None,
    ancestors: tuple[object, ...],
    budget: int,
) -> bool:
    if depth > _MAX_ACCESSIBILITY_DEPTH or raw_depth > _MAX_RAW_ACCESSIBILITY_DEPTH:
        return bool(sheets) or bool(children)
    truncated = False
    if sheets:
        truncated |= _enqueue_priority_children(
            sheet_queue,
            queue,
            seen,
            sheets,
            depth=depth,
            raw_depth=raw_depth,
            parent_index=parent_index,
            ancestors=ancestors,
            budget=budget,
        )
    if from_sheet:
        return truncated | _enqueue_priority_children(
            sheet_queue,
            queue,
            seen,
            children,
            depth=depth,
            raw_depth=raw_depth,
            parent_index=parent_index,
            ancestors=ancestors,
            budget=budget,
        )
    return truncated | _enqueue_children(
        queue,
        seen,
        children,
        depth=depth,
        raw_depth=raw_depth,
        parent_index=parent_index,
        ancestors=ancestors,
        remaining=budget - len(sheet_queue) - len(queue),
    )


def _enqueue_priority_children(
    priority_queue: deque[tuple[object, int, int, int | None, tuple[object, ...]]],
    background_queue: deque[tuple[object, int, int, int | None, tuple[object, ...]]],
    seen: set[object],
    children: tuple[object, ...],
    *,
    depth: int,
    raw_depth: int,
    parent_index: int | None,
    ancestors: tuple[object, ...],
    budget: int,
) -> bool:
    truncated = False
    for child in children:
        if child in seen:
            continue
        while len(priority_queue) + len(background_queue) >= budget and background_queue:
            background_queue.pop()
            truncated = True
        if len(priority_queue) + len(background_queue) >= budget:
            return True
        seen.add(child)
        priority_queue.append((child, depth, raw_depth, parent_index, ancestors))
    return truncated


def _first_bounded_text(values: tuple[object, ...]) -> str | None:
    for value in values:
        text = _bounded_text(value)
        if text is not None:
            return text
    return None


def _public_action_names(raw_actions: list[str] | None) -> tuple[str, ...]:
    if raw_actions is None:
        return ()
    names = [
        name
        for action in raw_actions
        if (name := _bounded_text(action)) is not None and name.startswith("AX") and name.isalnum()
    ]
    return tuple(sorted(names))[:8]


def _stripped_title(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _bounded_text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if not stripped:
        return None
    return stripped[:_MAX_TEXT_LENGTH]


def _bounded_value(value: object) -> str | int | float | bool | None:
    if isinstance(value, str):
        return value[:_MAX_TEXT_LENGTH]
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    return None


def _rect_center_inside(rect: DesktopRect, container: DesktopRect) -> bool:
    center_x = rect.x + rect.width // 2
    center_y = rect.y + rect.height // 2
    return (
        container.x <= center_x < container.x + container.width
        and container.y <= center_y < container.y + container.height
    )


def _element_inside_target_bounds(
    rect: DesktopRect,
    window: DesktopRect,
    attached_sheets: tuple[_AttachedSheet, ...],
) -> bool:
    if _rect_center_inside(rect, window):
        return True
    return any(sheet.rect is not None and _rect_center_inside(rect, sheet.rect) for sheet in attached_sheets)


def _attached_sheet_signature(
    attached_sheets: tuple[_AttachedSheet, ...],
) -> tuple[tuple[object, int | None, DesktopRect | None], ...]:
    return tuple((sheet.element, sheet.window_id, sheet.rect) for sheet in attached_sheets)


def _unique_window_candidates(raw_windows: object, focused: object | None) -> list[object]:
    candidates: list[object] = []
    if isinstance(raw_windows, Sequence) and not isinstance(raw_windows, str):
        for candidate in raw_windows:
            if not any(existing == candidate for existing in candidates):
                candidates.append(candidate)
    if focused is not None and not any(existing == focused for existing in candidates):
        candidates.insert(0, focused)
    return candidates


__all__ = [
    "MAX_ACCESSIBILITY_ELEMENTS",
    "MAX_RETAINED_STATES",
    "PRIMARY_SCREEN_APP_ID",
    "STATE_TTL_SECONDS",
    "AccessibilityActionOutcomeUnknownError",
    "AccessibilityBackend",
    "AccessibilityCapture",
    "AccessibilityElement",
    "AccessibilityError",
    "AccessibilityState",
    "AccessibilityWindowChangedError",
    "DesktopApp",
    "DesktopRect",
    "DesktopWindowInfo",
    "ElementActionTarget",
    "KeyboardTarget",
    "MacAccessibilityBackend",
    "ScreenshotOnlyAccessibilityBackend",
    "app_targetable",
    "create_accessibility_backend",
]
