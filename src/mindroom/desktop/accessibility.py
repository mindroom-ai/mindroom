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
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, Protocol
from uuid import uuid4

from mindroom.desktop import macos_input_monitor, macos_skylight, os_safety
from mindroom.desktop.input import DESKTOP_SCROLL_DIRECTIONS, is_mindroom_app
from mindroom.desktop.macos_ax_activation import (
    SPARSE_TREE_INTERACTIVE_THRESHOLD,
    AXEnablementTracker,
)
from mindroom.desktop.macos_ax_helpers import (
    FLATTENABLE_ANCESTOR_ROLES,
    collect_focus_ancestor_chain,
    evict_tail_for_focus_path,
    merge_flattened_static_text,
    read_element_attributes,
    rect_coords_from_ax_values,
    resolve_title_ui_element_text,
)
from mindroom.desktop.os_safety import AppAccessRefusal, DesktopGUIError
from mindroom.desktop.state_diff import diff_result_fields

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


class _RunningApplication(Protocol):
    def bundleIdentifier(self) -> str | None: ...  # noqa: N802

    def localizedName(self) -> str | None: ...  # noqa: N802

    def processIdentifier(self) -> int: ...  # noqa: N802

    def activationPolicy(self) -> int: ...  # noqa: N802


class _Workspace(Protocol):
    def runningApplications(self) -> list[_RunningApplication]: ...  # noqa: N802

    def frontmostApplication(self) -> _RunningApplication | None: ...  # noqa: N802

    def URLForApplicationWithBundleIdentifier_(self, _bundle_identifier: str) -> object | None: ...  # noqa: N802

    def openApplicationAtURL_configuration_completionHandler_(  # noqa: N802
        self,
        url: object,
        configuration: object,
        completion_handler: Callable[[object, object], None],
    ) -> None: ...


PRIMARY_SCREEN_APP_ID = "primary-screen"
_MAX_ACCESSIBILITY_ELEMENTS = 350
MAX_RETAINED_STATES = 128
STATE_TTL_SECONDS = 120.0
_ELEMENT_REF_HEX_CHARS = 8
_MAX_ACCESSIBILITY_DEPTH = 12
_MAX_RAW_ACCESSIBILITY_DEPTH = 40
_MAX_VISITED_ELEMENTS = 2_000
_OPEN_APPLICATION_TIMEOUT_SECONDS = 5.0
_MAX_TEXT_LENGTH = 160
_STATE_STABILIZATION_DELAY_SECONDS = 0.05
_STATE_STABILIZATION_MATCHES = 2
_STABILIZATION_BACKOFF_SECONDS = (0.04, 0.08, 0.12, 0.2)
_DEFAULT_STABILIZATION_CEILING_SECONDS = 1.5
_MIN_POST_CHANGE_SETTLE_SECONDS = 0.5
_DEADLINE_EPSILON_SECONDS = 1e-6
_VALUE_VERIFICATION_ATTEMPTS = 4
_LAUNCH_ATTEMPTS = 100
_XPC_PASTE_TARGET_CHANGED = "The routed XPC window or editor changed; no keyboard input was sent."
_ELEMENT_FOCUS_BACKOFF_SECONDS = (0.015, 0.015, 0.02, 0.025, 0.025)
_ELEMENT_FOCUS_CONFIRM_TIMEOUT_SECONDS = 0.1
_LAUNCH_WINDOW_BACKOFF_SECONDS = (0.05, 0.1, 0.15, 0.2)
_LAUNCH_WINDOW_TIMEOUT_SECONDS = 3.0
_MAX_MENU_BAR_DEPTH = 5
_MAX_MENU_BAR_ITEMS = 400
_FOCUS_BEFORE_SET_ROLES = frozenset({"AXComboBox", "AXSearchField", "AXTextField"})
_TEXT_FIELD_ROLES = frozenset({"AXComboBox", "AXSearchField", "AXTextArea", "AXTextField"})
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
_MAX_WINDOW_ID = 0xFFFFFFFF
_SHEET_HOST_ROLES = frozenset({"AXWindow", "AXSheet"})
_PASSIVE_BOUNDS_ROLES = frozenset(
    {
        "AXApplication",
        "AXBusyIndicator",
        "AXColumn",
        "AXGroup",
        "AXHeading",
        "AXImage",
        "AXLayoutArea",
        "AXList",
        "AXOutline",
        "AXProgressIndicator",
        "AXScrollArea",
        "AXSplitGroup",
        "AXSplitter",
        "AXStaticText",
        "AXTable",
        "AXToolbar",
        "AXUnknown",
        "AXWebArea",
        "AXWindow",
    },
)
_CLICKABLE_ROLES = frozenset(
    {
        "AXButton",
        "AXCell",
        "AXCheckBox",
        "AXDisclosureTriangle",
        "AXLink",
        "AXMenuBarItem",
        "AXMenuButton",
        "AXMenuItem",
        "AXPopUpButton",
        "AXRadioButton",
        "AXRow",
        "AXSwitch",
        "AXTab",
    },
)
_INTERACTIVE_ROLES = _CLICKABLE_ROLES | frozenset(
    {
        "AXColorWell",
        "AXComboBox",
        "AXDateField",
        "AXIncrementor",
        "AXSearchField",
        "AXSecureTextField",
        "AXSegmentedControl",
        "AXSlider",
        "AXTextArea",
        "AXTextField",
    },
)
_PRESS_LIKE_ACTIONS = frozenset({"AXPress", "AXConfirm", "AXPick", "AXOpen"})

type _QueueNode = tuple[object, int, int, int | None, tuple[object, ...]]


class _UnsetType:
    """Sentinel distinguishing omitted optional arguments from ``None``."""


_UNSET = _UnsetType()


class AccessibilityError(DesktopGUIError):
    """An accessibility observation or validation failed safely."""


class AccessibilityWindowChangedError(AccessibilityError):
    """The observed accessibility target window identity, title, sheet, or geometry changed."""


class AccessibilityBlockingSheetError(AccessibilityWindowChangedError):
    """An attached sheet changed and is still present at the input boundary."""

    def __init__(self, *, input_sent: bool) -> None:
        self.input_sent = input_sent
        outcome = (
            "Input stopped and may be partial; do not repeat it automatically."
            if input_sent
            else "No input for this action was sent."
        )
        super().__init__(
            f"A blocking sheet is now attached to the target window. {outcome} Request get_app_state before acting.",
        )


class AccessibilityActionOutcomeUnknownError(AccessibilityError):
    """An accessibility action failed after it may have changed local state."""


class AccessibilityInputRefusedError(AccessibilityError):
    """The requested AX effect was definitely not delivered; earlier effects still count."""


class AccessibilityScrollPartialError(AccessibilityError):
    """Native scrolling succeeded, but unusable bounds prevented pointer fallback."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"AX scrolling succeeded, but no follow-up pointer input was sent. {reason}")


def check_delivery(
    is_interrupted: Callable[[], bool] | None,
    *,
    posted: bool = False,
    ax_scroll_sent: bool = False,
    focus_sent: bool = False,
) -> None:
    """Preserve native delivery progress if Esc or the display fence stops an action."""
    try:
        if is_interrupted is not None and is_interrupted():
            partial_effect = (focus_sent or ax_scroll_sent) and not posted
            raise os_safety.UserInterruptedError(input_sent=posted, partial=partial_effect)
    except DesktopGUIError as exc:
        if posted or focus_sent:
            raise AccessibilityActionOutcomeUnknownError(exc.refusal or str(exc)) from exc
        if ax_scroll_sent:
            raise AccessibilityScrollPartialError(str(exc)) from exc
        raise


class AccessibilityMenuShortcutDisabledError(AccessibilityInputRefusedError):
    """A matching menu binding was disabled; no shortcut was sent."""


@dataclass(frozen=True, slots=True)
class InputDestination:
    """An observed window (or primary screen) and the revalidation required before input."""

    app_id: str
    state_id: str
    window_id: int | None = None
    # Unlike window_id (the observed window), this is set only for explicitly pinned observations.
    pinned_window_id: int | None = None
    validation: Literal["fresh_state", "same_window"] = "fresh_state"

    display_id: str | None = None
    topology_id: str | None = None
    active_image_rect: tuple[int, int, int, int] | None = None
    requires_computer: bool = False

    @property
    def is_screen(self) -> bool:
        """Distinguish screen input from window input, even when the window ID is unavailable."""
        return self.app_id == PRIMARY_SCREEN_APP_ID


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
    description: str | None = None
    focused: bool = False
    selected: bool = False
    busy: bool = False
    placeholder: str | None = None

    def to_result(
        self,
        *,
        window: DesktopRect | None = None,
        include_bounds: bool = False,
    ) -> dict[str, object]:
        """Return the condensed semantic fields sent through Matrix."""
        result: dict[str, object] = {
            "index": self.index,
            "depth": self.depth,
            "role": self.role,
        }
        result.update(
            {
                key: field_value
                for key, field_value in (
                    ("parent_index", self.parent_index),
                    ("subrole", self.subrole),
                    ("name", self.name),
                    ("value", self.value),
                )
                if field_value is not None
            },
        )
        if self.enabled is False:
            result["enabled"] = False
        for flag_key, flag_value in (
            ("settable", self.settable),
            ("focused", self.focused),
            ("selected", self.selected),
            ("busy", self.busy),
        ):
            if flag_value:
                result[flag_key] = True
        if self.placeholder is not None and (self.value is None or self.value == ""):
            result["placeholder"] = self.placeholder
        if self.actions:
            result["actions"] = list(self.actions)
        if self.bounds is not None and (include_bounds or not _is_passive_bounds_node(self)):
            result["bounds"] = (
                _compact_bounds(self.bounds, window)
                if window is not None
                else [self.bounds.x, self.bounds.y, self.bounds.width, self.bounds.height]
            )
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
    filtered: bool = False
    display_id: str | None = None
    topology_id: str | None = None
    active_image_rect: tuple[int, int, int, int] | None = None
    requires_computer: bool = False
    _cached_refs: Mapping[int, str] | None = field(default=None, init=False, repr=False, compare=False)

    def element_refs(self) -> Mapping[int, str]:
        """Return unique 8-char state-bound opaque references for all elements in this snapshot."""
        if self._cached_refs is not None:
            return self._cached_refs
        refs: dict[int, str] = {}
        used: set[str] = set()
        for element in self.elements:
            token = _raw_element_ref(self.state_id, element.index)
            salt = 1
            while token in used:
                token = _raw_element_ref(self.state_id, element.index, salt=salt)
                salt += 1
            refs[element.index] = token
            used.add(token)
        cached: Mapping[int, str] = MappingProxyType(refs)
        object.__setattr__(self, "_cached_refs", cached)
        return cached

    @property
    def fingerprint(self) -> str:
        """Return the structural stability fingerprint excluding passive volatile elements."""
        return state_fingerprint(self)

    def element_ref(self, index: int) -> str:
        """Return the opaque reference for an element in this exact snapshot."""
        if self.elements:
            refs = self.element_refs()
            if index in refs:
                return refs[index]
        return _raw_element_ref(self.state_id, index)

    def _can_diff_from(self, previous: AccessibilityState) -> bool:
        return (
            previous.app_id == self.app_id
            and previous.window == self.window
            and previous.window_id == self.window_id
            and previous.window_title == self.window_title
            and previous.has_attached_sheet == self.has_attached_sheet
            and not previous.truncated
            and not previous.filtered
            and previous.stability == "stable"
            and not self.truncated
            and not self.filtered
        )

    def to_result(
        self,
        *,
        include_elements: bool = True,
        include_bounds: bool = False,
        previous: AccessibilityState | None = None,
    ) -> dict[str, object]:
        """Return the app state sent to the model.

        When ``include_elements`` is true and ``previous`` is a complete, unfiltered, stable
        observation of the same app, window identity, title, sheet state, and geometry (and this
        state is neither truncated nor filtered), ``elements`` contains only added and changed elements addressed by
        ``ref`` (omitting ``index`` and replacing ``parent_index`` with root-to-parent
        ``path``; ``[]`` for root elements), and ``removed`` descriptors carry each removed
        element's root-to-element ``path``.
        """
        result: dict[str, object] = {
            "state_id": self.state_id,
            "app": {"id": self.app_id, "name": self.app_name},
            "window": self.window.to_result(),
        }
        if self.requires_computer:
            # Retain scope in journaled state even on a tree-only response or request_status replay.
            result["requires_computer"] = True
            result["display_id"] = self.display_id
            if self.active_image_rect is not None:
                result["active_image_rect"] = list(self.active_image_rect)
        if self.window_id is not None:
            result["window_id"] = self.window_id
        if self.window_title is not None:
            result["window_title"] = self.window_title
        if len(self.windows) > 1:
            result["windows"] = [window.to_result() for window in self.windows]
        if include_elements:
            if previous is not None and self._can_diff_from(previous):
                result.update(diff_result_fields(previous, self, include_bounds=include_bounds))
            else:
                refs = self.element_refs()
                result["elements"] = [
                    {
                        **element.to_result(window=self.window, include_bounds=include_bounds),
                        "ref": refs[element.index],
                    }
                    for element in self.elements
                ]
        result["truncated"] = self.truncated
        result["stability"] = "truncated" if self.truncated else self.stability
        if self.filtered:
            result["filtered"] = True
        return result


@dataclass(frozen=True, slots=True)
class AttachedSheetCapture:
    """One verified attached sheet window bound to a parent capture."""

    window_id: int | None
    rect: DesktopRect


@dataclass(frozen=True, slots=True)
class AccessibilityCapture:
    """One revalidated capture or pointer target kept local to the desktop bridge."""

    state: AccessibilityState
    process_id: int | None
    window_id: int | None = None
    attached_sheets: tuple[AttachedSheetCapture, ...] = ()
    allow_xpc_panel: bool = False
    input_window_id: int | None = None


@dataclass(slots=True)
class _KeyboardInputProgress:
    started: bool = False
    focus_sent: bool = False


# None means AX could not supply a sample, not that focus was confirmed elsewhere.
type EditorValueSample = tuple[object, str] | Literal["focus_changed"] | None


@dataclass(frozen=True, slots=True)
class KeyboardTarget:
    """One validated keyboard target and pre-input guard."""

    guard: Callable[[], None]
    process_id: int | None = None
    window_id: int | None = None
    window: DesktopRect | None = None
    input_window_id: int | None = None
    allow_xpc_panel: bool = False
    element_reference: object | None = None
    recipient_focus_guard: Callable[[int], None] | None = None
    preflight_guard: Callable[[], None] | None = None
    read_editor_value: Callable[[object | None], EditorValueSample] | None = None
    read_recipient_editor_value: Callable[[int, int, object | None], EditorValueSample] | None = None
    is_interrupted: Callable[[], bool] | None = None
    _progress: _KeyboardInputProgress = field(default_factory=_KeyboardInputProgress, repr=False, compare=False)

    @property
    def input_started(self) -> bool:
        """Whether any keyboard input has reached the delivery boundary."""
        return self._progress.started

    def mark_input_started(self) -> None:
        """Record that input is about to be posted; never call this during preflight."""
        self._progress.started = True

    def mark_focus_sent(self) -> None:
        """A focus effect is not a keystroke but a later display failure cannot be called unsent."""
        self._progress.focus_sent = True

    def check_delivery(self) -> None:
        """Revalidate at the current stage of keyboard preparation or delivery."""
        check_delivery(self.is_interrupted, posted=self.input_started, focus_sent=self._progress.focus_sent)

    def preflight(self) -> None:
        """Verify the pinned target before changing focus, without inspecting the old window's focused field."""
        self.check_delivery()
        (self.preflight_guard or self.guard)()
        self.check_delivery()

    def for_recipient(self, pid: int, *, window_id: int | None = None) -> KeyboardTarget:
        """Guard a separate recipient and, for paste, pin and observe its exact editor."""
        if pid == self.process_id:
            return self
        check_focus = self.recipient_focus_guard
        reference = self.element_reference
        reader = None
        if window_id is not None:
            read_editor = self.read_recipient_editor_value
            if read_editor is None or not isinstance(editor := read_editor(pid, window_id, reference), tuple):
                raise AccessibilityError(_XPC_PASTE_TARGET_CHANGED)
            reference = editor[0]
            reader = partial(read_editor, pid, window_id)

        def guard() -> None:
            self.guard()
            if check_focus is not None:
                check_focus(pid)
            if reader is not None and not isinstance(reader(reference), tuple):
                raise AccessibilityError(_XPC_PASTE_TARGET_CHANGED)

        return replace(self, guard=guard, element_reference=reference, read_editor_value=reader)

    def __call__(self) -> None:
        """Check the input target without marking any input as sent."""
        self.check_delivery()
        self.guard()
        self.check_delivery()


@dataclass(frozen=True, slots=True)
class ElementActionTarget:
    """One validated semantic element plus its owning process and window geometry."""

    element: AccessibilityElement
    process_id: int | None
    window: DesktopRect
    window_id: int | None = None
    input_window_id: int | None = None
    allow_xpc_panel: bool = False
    ax_scroll_sent: bool = False


@dataclass(frozen=True, slots=True)
class DesktopApp:
    """One locally allowed application and its current running state."""

    app_id: str
    name: str
    running: bool

    def to_result(self) -> dict[str, object]:
        """Return app metadata without exposing disallowed applications."""
        return {"id": self.app_id, "name": self.name, "running": self.running}


type DesktopAppScope = Literal["saved_apps", "computer", "computer_control_ended", "stopped"] | AppAccessRefusal


@dataclass(frozen=True, slots=True)
class _CommandAppScope:
    query_scope: Callable[[], DesktopAppScope]
    input_refusal: Callable[[str], AppAccessRefusal | str | None] | None


_app_scope: ContextVar[_CommandAppScope | None] = ContextVar("desktop_app_scope", default=None)


@contextmanager
def desktop_app_scope(
    query_scope: Callable[[], DesktopAppScope],
    *,
    input_refusal: Callable[[str], AppAccessRefusal | str | None] | None = None,
) -> Iterator[None]:
    """Bind live observation and input policy to this command and its asyncio.to_thread workers."""
    token = _app_scope.set(_CommandAppScope(query_scope, input_refusal))
    try:
        yield
    finally:
        _app_scope.reset(token)


def command_app_scope() -> DesktopAppScope | None:
    """Read live scope for the current command, if one is bound."""
    scope = _app_scope.get()
    return scope.query_scope() if scope is not None else None


def _require_observation_scope() -> DesktopAppScope:
    scope = command_app_scope() or "saved_apps"
    if refusal := app_access_refusal(scope=scope, check_screen=False):
        raise AccessibilityError(refusal)
    return scope


def _computer_scope_active() -> bool:
    return _require_observation_scope() == "computer"


def app_access_refusal(
    app_id: str | None = None,
    *,
    allowed_app_ids: frozenset[str] | None = None,
    scope: DesktopAppScope = "saved_apps",
    check_screen: bool = True,
) -> AppAccessRefusal | None:
    """Check live access without performing input or observing app content.

    Admissions and app inventories only check the target and scope, not the live screen.
    OS-only guards omit the allowlist; a target of None there checks just the lock state.
    """
    if scope == "stopped":
        scope = AppAccessRefusal("desktop_stopped", os_safety.OBSERVATION_STOPPED_ERROR)
    if isinstance(scope, AppAccessRefusal):
        return scope
    if check_screen and os_safety.is_macos_screen_locked():
        return AppAccessRefusal("screen_locked", os_safety.SCREEN_LOCKED_ERROR)
    if app_id is not None and os_safety.is_protected_app(app_id):
        return AppAccessRefusal("protected_app", os_safety.protected_security_app_error(app_id))
    if allowed_app_ids is not None:
        valid_target = app_id is not None and not is_mindroom_app(app_id)
        if not valid_target or (scope != "computer" and app_id not in allowed_app_ids):
            if valid_target and scope == "computer_control_ended":
                return AppAccessRefusal(
                    "computer_control_ended",
                    "Whole-computer control is no longer active. Ask the user to resume control.",
                )
            return AppAccessRefusal("allowlist", "Desktop command must target an application in the local allowlist.")
    blocked = (
        os_safety.find_visible_protected_security_app() if check_screen and app_id == PRIMARY_SCREEN_APP_ID else None
    )
    return (
        AppAccessRefusal("protected_app", os_safety.protected_security_app_error(blocked, via_primary_screen=True))
        if blocked is not None
        else None
    )


def app_targetable(app_id: str, allowed_app_ids: frozenset[str], *, all_apps: bool) -> bool:
    """Return whether an app is a valid target under the supplied scope, without probing the screen."""
    scope: DesktopAppScope = "computer" if all_apps else "saved_apps"
    return app_access_refusal(app_id, allowed_app_ids=allowed_app_ids, scope=scope, check_screen=False) is None


class AccessibilityBackend(Protocol):
    """Platform accessibility operations used by the hybrid provider."""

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
        interactive_only: bool = False,
        query: str | None = None,
        root_state_id: str | None = None,
        root_element_index: int | None = None,
        previous_fingerprint: str | None = None,
        wait_budget_ms: int = 0,
        deadline_monotonic: float | None = None,
        replace_state_id: str | None = None,
        bind_display: Callable[[AccessibilityState], AccessibilityState] | None = None,
    ) -> AccessibilityState:
        """Capture and cache one fresh semantic state, optionally returning a filtered public view."""
        ...

    def prepare_capture(self, app_id: str, state_id: str) -> AccessibilityCapture:
        """Revalidate state and bind capture to its exact local process."""
        ...

    def prepare_fallback(self, destination: InputDestination) -> AccessibilityCapture:
        """Revalidate the destination and bind coordinate fallback to its observed process or screen."""
        ...

    def verify_screen_recipient(self, state_id: str, recipient: tuple[object, ...]) -> None:
        """Reject delayed keyboard input without the original screen observation's recipient."""
        ...

    def prepare_keyboard(self, destination: InputDestination) -> KeyboardTarget:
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

    def reset_ax_enablements(self) -> int:
        """Restore any flipped per-app AX enablement attributes on teardown."""
        ...

    def click_element(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
        *,
        require_fallback: bool = False,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> ElementActionTarget | None:
        """Invoke AXPress on one element, or return a validated target for safe center-click fallback."""
        ...

    def scroll_element(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
        direction: str,
        pages: int | None,
        *,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> ElementActionTarget:
        """Resolve visible wheel bounds; pages=None requests a pixel target without an AX reveal."""
        ...

    def scroll_to_visible(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
        *,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Invoke native ``AXScrollToVisible`` on one state-scoped element."""
        ...

    def select_text(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
        *,
        text: str | None = None,
        start: int | None = None,
        end: int | None = None,
        allow_value_change: bool = False,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Select a substring or character range inside a text element via ``AXSelectedTextRange``."""
        ...

    def prepare_typing(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
        *,
        allow_value_change: bool = False,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> KeyboardTarget:
        """Focus an exact editable element and return a background keyboard target and guard."""
        ...

    def prepare_element_keypress(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
        *,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> KeyboardTarget:
        """Focus one exact nonsecure element and return a background keyboard target and guard."""
        ...

    def paste_selected_text(
        self,
        app_id: str,
        state_id: str,
        text: str,
        *,
        target: KeyboardTarget,
        is_interrupted: Callable[[], bool] | None,
    ) -> bool:
        """Insert plain text into a guarded AX target, or report that native insertion is unavailable."""
        ...

    def perform_menu_shortcut(
        self,
        app_id: str,
        state_id: str,
        keys: Sequence[str],
        *,
        target: KeyboardTarget | None = None,
        is_xpc_panel: bool = False,
    ) -> bool:
        """Invoke a matching enabled macOS menu item for a Command chord, returning whether it ran."""
        ...

    def set_value(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
        value: str,
        *,
        allow_value_change: bool = False,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Set one accessibility value after verifying it is writable."""
        ...

    def perform_action(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
        action: str,
        *,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Invoke one action explicitly advertised by the element."""
        ...


@dataclass(slots=True)
class _MacElementIdentity:
    ancestors: tuple[object, ...]
    content_fingerprint: str
    metadata_fingerprint: str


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
    child_window_id: int | None | _UnsetType = _UNSET
    recipient: tuple[object, object, object] | None = field(default=None, repr=False)


@dataclass(frozen=True, slots=True)
class _GuardedAXEnablementServices:
    """Guard enablement writes without replacing the shared AX services object."""

    services: Any
    before_write: Callable[[], None]

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401
        return getattr(self.services, name)

    def AXUIElementSetAttributeValue(self, reference: object, attribute: str, value: object) -> int:  # noqa: N802
        self.before_write()
        return int(self.services.AXUIElementSetAttributeValue(reference, attribute, value))


class _MacAccessibilityBackend:
    """macOS AXUIElement backend with exact app allowlisting and stale-state checks."""

    def __init__(self, allowed_app_ids: frozenset[str], screen_size: Callable[[], tuple[int, int]]) -> None:
        import AppKit  # noqa: PLC0415
        import ApplicationServices  # noqa: PLC0415

        self._allowed_app_ids = allowed_app_ids
        self._screen_size = screen_size
        self._services: Any = ApplicationServices
        self._workspace: _Workspace = AppKit.NSWorkspace.sharedWorkspace()  # ty: ignore[missing-attribute]
        self._states: OrderedDict[str, _StoredMacState] = OrderedDict()
        self._ax_tracker = AXEnablementTracker.create()
        self._ax_enabled_pids: dict[int, object] = self._ax_tracker.enabled_pids

    def _get_ax_tracker(self) -> AXEnablementTracker:
        tracker = getattr(self, "_ax_tracker", None)
        if tracker is None:
            tracker = AXEnablementTracker.create()
            existing = getattr(self, "_ax_enabled_pids", None)
            if isinstance(existing, dict):
                tracker.enabled_pids = existing
            self._ax_tracker = tracker
            self._ax_enabled_pids = tracker.enabled_pids
        return tracker

    def reset_ax_enablements(self) -> int:
        """Reset every ``AXManualAccessibility``/``AXEnhancedUserInterface`` flag flipped by this backend."""
        return self._get_ax_tracker().reset_all(self._services, workspace=self._workspace)

    def availability(self) -> dict[str, object]:
        """Report whether macOS granted the process Accessibility permission."""
        return {
            "available": bool(self._services.AXIsProcessTrusted()),
            "backend": "macos_ax",
        }

    def list_apps(self) -> list[DesktopApp]:
        """List configured bundle identifiers, revealing other running apps only with ``all_apps``."""
        _require_observation_scope()
        running_apps = self._workspace.runningApplications()
        all_apps = _computer_scope_active()
        applications = [app for app in running_apps if app.bundleIdentifier() is not None]
        running = {
            str(app.bundleIdentifier()): str(app.localizedName() or app.bundleIdentifier()) for app in applications
        }
        apps: list[DesktopApp] = []
        listed = set(self._allowed_app_ids)
        if all_apps:
            # Only apps with a Dock presence; background agents and XPC services stay reachable by bundle id.
            listed.update(str(app.bundleIdentifier()) for app in applications if app.activationPolicy() == 0)
            listed.add(PRIMARY_SCREEN_APP_ID)
        for app_id in sorted(listed):
            if not app_targetable(app_id, self._allowed_app_ids, all_apps=all_apps):
                continue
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
        launched_or_unhidden = False
        before_mutation = partial(self._require_launch_access, app_id)
        try:
            try:
                application = self._running_application(app_id)
            except AccessibilityError:
                application_url = _resolve_application_url(self._workspace, app_id)
                _open_application_url(self._workspace, application_url, before_open=before_mutation)
                launched_or_unhidden = True
                application = self._wait_for_running_application(app_id)
            is_hidden = getattr(application, "isHidden", None)
            unhide = getattr(application, "unhide", None)
            if callable(is_hidden) and callable(unhide) and bool(is_hidden()):
                self._require_launch_access(app_id, input_posted=launched_or_unhidden)
                unhide()
                launched_or_unhidden = True
            if launched_or_unhidden:
                self._wait_for_accessible_window(app_id, application)
        except AccessibilityError as exc:
            # NSWorkspace already completed the launch (or the app was unhidden). Readiness is best effort.
            if not launched_or_unhidden or exc.refusal is None:
                raise
        for state_id, stored in list(self._states.items()):
            if stored.public.app_id == app_id:
                del self._states[state_id]

    def _require_launch_access(self, app_id: str, *, input_posted: bool = False) -> None:
        self._require_allowed(app_id)
        require_safe_app_access(app_id, input_posted=input_posted)
        require_app_input_access(app_id, input_posted=input_posted)
        os_safety.before_input_delivery()

    def _has_accessible_window(self, app_element: object) -> bool:
        try:
            window_element, _ = self._window_element(app_element)
        except AccessibilityError:
            return False
        return self._element_rect(window_element) is not None

    def _wait_for_accessible_window(self, app_id: str, application: _RunningApplication) -> None:
        self._require_allowed(app_id)
        is_trusted = getattr(self._services, "AXIsProcessTrusted", None)
        if not callable(is_trusted) or not is_trusted():
            return
        app_element = self._services.AXUIElementCreateApplication(int(application.processIdentifier()))

        def window_ready() -> bool:
            self._require_allowed(app_id)
            return self._has_accessible_window(app_element)

        _poll_until(
            window_ready,
            delays=_LAUNCH_WINDOW_BACKOFF_SECONDS,
            timeout_seconds=_LAUNCH_WINDOW_TIMEOUT_SECONDS,
        )

    def get_app_state(
        self,
        app_id: str,
        *,
        include_elements: bool = True,
        window_id: int | None = None,
        interactive_only: bool = False,
        query: str | None = None,
        root_state_id: str | None = None,
        root_element_index: int | None = None,
        previous_fingerprint: str | None = None,
        wait_budget_ms: int = 0,
        deadline_monotonic: float | None = None,
        replace_state_id: str | None = None,
        bind_display: Callable[[AccessibilityState], AccessibilityState] | None = None,
    ) -> AccessibilityState:
        """Retain bounded observations for 120 monotonic seconds after collection."""
        self._require_allowed(app_id)
        has_root = root_state_id is not None or root_element_index is not None
        is_filtered = interactive_only or query is not None or has_root
        if app_id == PRIMARY_SCREEN_APP_ID:
            if window_id is not None:
                msg = "The primary-screen fallback does not support window_id selection."
                raise AccessibilityError(msg)
            if has_root:
                self._resolve_root_target(
                    app_id,
                    root_state_id=root_state_id,
                    root_element_index=root_element_index,
                )
            state = replace(_primary_screen_state(self._screen_size(), state_id=uuid4().hex), filtered=is_filtered)
            if bind_display is not None:
                state = bind_display(state)
            self._remember_state(
                _StoredMacState(
                    state,
                    state_fingerprint(state),
                    (),
                    None,
                    None,
                    recipient=macos_input_monitor.foreground_recipient(self._services),
                ),
                replace_state_id=replace_state_id,
            )
            return state
        root_target = (
            self._resolve_root_target(
                app_id,
                root_state_id=root_state_id,
                root_element_index=root_element_index,
            )
            if has_root
            else None
        )
        state_id = uuid4().hex
        if not include_elements:
            return self._collect_window_only_state(
                app_id,
                state_id=state_id,
                window_id=window_id,
                is_filtered=is_filtered,
                replace_state_id=replace_state_id,
                bind_display=bind_display,
            )
        stored = self._collect_stabilized_state(
            app_id,
            state_id=state_id,
            window_id=window_id,
            previous_fingerprint=previous_fingerprint,
            wait_budget_ms=wait_budget_ms,
            deadline_monotonic=deadline_monotonic,
        )
        if is_filtered:
            stored.public = replace(stored.public, filtered=True)
        fresh_root_index: int | None = None
        if root_target is not None:
            source_reference, source_ancestors, source_window, source_window_id = root_target
            matching_indexes = [
                index
                for index, candidate_ref in enumerate(stored.references)
                if candidate_ref == source_reference and stored.identities[index].ancestors == source_ancestors
            ]
            window_id_mismatch = (
                source_window_id is not None and stored.window_id is not None and stored.window_id != source_window_id
            )
            if stored.window_reference != source_window or window_id_mismatch or len(matching_indexes) != 1:
                msg = "Accessibility root_ref is stale or no longer present; request get_app_state again."
                raise AccessibilityError(msg)
            fresh_root_index = matching_indexes[0]
        if bind_display is not None:
            stored.public = bind_display(stored.public)
        self._remember_state(stored, replace_state_id=replace_state_id)
        return _filter_accessibility_state(
            stored.public,
            interactive_only=interactive_only,
            query=query,
            root_index=fresh_root_index,
        )

    def _collect_window_only_state(
        self,
        app_id: str,
        *,
        state_id: str,
        window_id: int | None = None,
        is_filtered: bool = False,
        replace_state_id: str | None = None,
        bind_display: Callable[[AccessibilityState], AccessibilityState] | None = None,
    ) -> AccessibilityState:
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
            filtered=is_filtered,
        )
        if bind_display is not None:
            state = bind_display(state)
        self._remember_state(
            _StoredMacState(
                state,
                state_fingerprint(state),
                (),
                resolved.application,
                resolved.window_element,
                tree_captured=False,
                window_id=resolved.window_id,
                raw_window_title=resolved.raw_window_title,
                attached_sheets=resolved.attached_sheets,
                allow_xpc_panel=resolved.allow_xpc_panel,
            ),
            replace_state_id=replace_state_id,
        )
        return state

    def _collect_stabilized_state(
        self,
        app_id: str,
        *,
        state_id: str,
        window_id: int | None = None,
        previous_fingerprint: str | None = None,
        wait_budget_ms: int = 0,
        deadline_monotonic: float | None = None,
    ) -> _StoredMacState:
        start = time.monotonic()
        wait_budget_seconds = max(0.0, wait_budget_ms / 1000.0) if previous_fingerprint is not None else 0.0
        total_window_seconds = (
            max(_DEFAULT_STABILIZATION_CEILING_SECONDS, wait_budget_seconds + _MIN_POST_CHANGE_SETTLE_SECONDS)
            if wait_budget_seconds > 0.0
            else _DEFAULT_STABILIZATION_CEILING_SECONDS
        )
        stabilization_deadline = start + total_window_seconds
        initial = self._collect_app_state(app_id, state_id=state_id, window_id=window_id, include_windows=True)
        discovered_windows = initial.public.windows
        if initial.public.truncated:
            initial.public = replace(initial.public, stability="truncated")
            return initial
        candidate = initial
        consecutive_matches = 1
        phase1_slept = 0.0
        if (
            previous_fingerprint is not None
            and wait_budget_seconds > 0.0
            and candidate.fingerprint == previous_fingerprint
        ):
            phase1_backoff = BoundedBackoff(
                delays=_STABILIZATION_BACKOFF_SECONDS,
                budget_seconds=wait_budget_seconds,
                deadline=start + wait_budget_seconds,
            )
            candidate, consecutive_matches = self._wait_for_state_change(
                app_id,
                state_id=state_id,
                candidate=candidate,
                previous_fingerprint=previous_fingerprint,
                backoff=phase1_backoff,
                deadline_monotonic=deadline_monotonic,
                window_id=window_id,
            )
            phase1_slept = phase1_backoff.slept
        phase2_backoff = BoundedBackoff(
            delays=_STABILIZATION_BACKOFF_SECONDS,
            budget_seconds=max(0.0, total_window_seconds - phase1_slept),
            deadline=stabilization_deadline,
        )
        final = self._stabilize_app_state(
            app_id,
            state_id=state_id,
            initial=initial,
            candidate=candidate,
            consecutive_matches=consecutive_matches,
            backoff=phase2_backoff,
            deadline_monotonic=deadline_monotonic,
            window_id=window_id,
        )
        if not final.public.windows:
            final.public = replace(final.public, windows=discovered_windows)
        return final

    def _wait_for_state_change(
        self,
        app_id: str,
        *,
        state_id: str,
        candidate: _StoredMacState,
        previous_fingerprint: str,
        backoff: BoundedBackoff,
        deadline_monotonic: float | None,
        window_id: int | None = None,
    ) -> tuple[_StoredMacState, int]:
        consecutive_matches = 1
        while (delay := backoff.next_delay(time.monotonic(), hard_deadline=deadline_monotonic)) is not None:
            time.sleep(delay)
            # When unpinned, stabilization re-walks follow window/process transitions within app_id.
            current = self._collect_app_state(app_id, state_id=state_id, window_id=window_id)
            if current.public.truncated:
                return current, 1
            if current.fingerprint != previous_fingerprint or not _same_window_target(candidate, current):
                return current, 1
            consecutive_matches += 1
            candidate = current
        return candidate, consecutive_matches

    def _stabilize_app_state(
        self,
        app_id: str,
        *,
        state_id: str,
        initial: _StoredMacState,
        candidate: _StoredMacState,
        consecutive_matches: int,
        backoff: BoundedBackoff,
        deadline_monotonic: float | None,
        window_id: int | None = None,
    ) -> _StoredMacState:
        if candidate.public.truncated:
            candidate.public = replace(candidate.public, stability="truncated")
            return candidate
        if consecutive_matches >= _STATE_STABILIZATION_MATCHES:
            return candidate
        while (delay := backoff.next_delay(time.monotonic(), hard_deadline=deadline_monotonic)) is not None:
            time.sleep(delay)
            # When unpinned, stabilization re-walks follow window/process transitions within app_id.
            current = self._collect_app_state(
                app_id,
                state_id=state_id,
                window_id=window_id,
                include_windows=not _same_window_target(initial, candidate),
            )
            if current.public.truncated:
                current.public = replace(current.public, stability="truncated")
                return current
            if current.fingerprint == candidate.fingerprint and _same_window_target(candidate, current):
                consecutive_matches += 1
            else:
                consecutive_matches = 1
            candidate = current
            if consecutive_matches >= _STATE_STABILIZATION_MATCHES:
                return current
        candidate.public = replace(
            candidate.public,
            stability="truncated" if candidate.public.truncated else "unstable",
        )
        return candidate

    def _resolve_root_target(
        self,
        app_id: str,
        *,
        root_state_id: str | None,
        root_element_index: int | None,
    ) -> tuple[object, tuple[object, ...], object | None, int | None]:
        if root_state_id is None or root_element_index is None:
            msg = "Accessibility root target requires both root_state_id and root_element_index."
            raise AccessibilityError(msg)
        observed = self._stored_state(app_id, root_state_id)
        reference = self._validate_element_index(observed, root_element_index)
        return (
            reference,
            observed.identities[root_element_index].ancestors,
            observed.window_reference,
            observed.window_id,
        )

    def _remember_state(self, stored: _StoredMacState, *, replace_state_id: str | None = None) -> None:
        self._require_allowed(stored.public.app_id)
        if replace_state_id is not None:
            self._states.pop(replace_state_id, None)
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

    def _revalidate_input(self, destination: InputDestination) -> _StoredMacState:
        revalidate = (
            self._current_window_state
            if destination.validation == "same_window" and not destination.is_screen
            else self._fresh_state
        )
        return revalidate(destination.app_id, destination.state_id)

    def prepare_fallback(self, destination: InputDestination) -> AccessibilityCapture:
        """Revalidate exact state without activating and return the process/window target."""
        stored = self._revalidate_input(destination)
        if stored.application is None:
            require_safe_app_access(PRIMARY_SCREEN_APP_ID)
        process_id = None if stored.application is None else int(stored.application.processIdentifier())
        return AccessibilityCapture(
            stored.public,
            process_id,
            window_id=stored.window_id,
            allow_xpc_panel=stored.allow_xpc_panel,
            input_window_id=self._discover_child_window_id(stored),
        )

    def verify_screen_recipient(self, state_id: str, recipient: tuple[object, ...]) -> None:
        """Do not adopt a field selected by the user between observation and tap startup."""
        observed = self._stored_state(PRIMARY_SCREEN_APP_ID, state_id).recipient
        if observed is None or recipient != observed:
            raise os_safety.UserTakeoverError

    def prepare_keyboard(self, destination: InputDestination) -> KeyboardTarget:
        """Revalidate a target without activating and return a guard to run before each keyboard input."""
        stored = self._revalidate_input(destination)
        progress = _KeyboardInputProgress()
        application = stored.application
        if application is None:
            require_safe_app_access(PRIMARY_SCREEN_APP_ID)
            return KeyboardTarget(
                lambda: self._primary_screen_keyboard_guard(input_posted=progress.started),
                _progress=progress,
            )
        if stored.window_reference is None:
            msg = "Accessibility target window is missing; request get_app_state again before typing."
            raise AccessibilityError(msg)
        expected_pid = int(application.processIdentifier())
        expected_window = stored.window_reference
        expected_window_id = stored.window_id
        expected_rect = stored.public.window
        expected_title = stored.raw_window_title
        app_reference = self._services.AXUIElementCreateApplication(expected_pid)
        input_window_id = self._keyboard_input_window_id(app_reference, stored)

        def check_window() -> None:
            try:
                resolved = self._resolve_window(
                    destination.app_id,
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
                not progress.started
                and resolved is not None
                and expected_title is not None
                and resolved.raw_window_title != expected_title
            )
            if resolved is not None and resolved.attached_sheets:
                self._require_same_attached_sheets(stored, resolved.attached_sheets, input_sent=progress.started)
            if (
                resolved is None
                or resolved.window != expected_rect
                or window_id_changed
                or title_changed
                or (stored.attached_sheets and not resolved.attached_sheets)
            ):
                if not progress.started:
                    msg = "The allowed application window changed before any input was sent; nothing was typed."
                    raise AccessibilityError(msg) from cause
                msg = "The allowed application window changed; input stopped and its outcome may be partial."
                raise AccessibilityActionOutcomeUnknownError(msg) from cause

        def guard() -> None:
            check_window()
            self._require_nonsecure_keyboard_focus(app_reference, input_posted=progress.started)

        return KeyboardTarget(
            guard=guard,
            process_id=expected_pid,
            window_id=stored.window_id,
            window=expected_rect,
            input_window_id=input_window_id,
            allow_xpc_panel=stored.allow_xpc_panel,
            recipient_focus_guard=partial(self._require_nonsecure_recipient_focus, progress),
            preflight_guard=check_window,
            read_editor_value=partial(self._editor_value, app_reference, window=expected_window),
            read_recipient_editor_value=self._recipient_editor_value,
            _progress=progress,
        )

    def prepare_capture(self, app_id: str, state_id: str) -> AccessibilityCapture:
        """Revalidate app identity and window geometry without raising the app."""
        current = self._current_capture_state(app_id, state_id)
        if current.application is None:
            require_safe_app_access(PRIMARY_SCREEN_APP_ID)
        process_id = None if current.application is None else int(current.application.processIdentifier())
        attached_sheets = (
            tuple(
                AttachedSheetCapture(window_id=sheet.window_id, rect=sheet.rect)
                for sheet in current.attached_sheets
                if sheet.rect is not None
            )
            if current.attached_sheets and all(sheet.rect is not None for sheet in current.attached_sheets)
            else ()
        )
        return AccessibilityCapture(
            current.public,
            process_id,
            window_id=current.window_id,
            attached_sheets=attached_sheets,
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
            window=current.public.window,
            window_id=current.window_id,
            input_window_id=macos_skylight.ax_window_id(current.references[current_index]),
            allow_xpc_panel=current.allow_xpc_panel,
        )

    def _deliver_ax(
        self,
        reference: object,
        name: str,
        value: object = _UNSET,
        *,
        allow_fallback: bool = False,
    ) -> bool:
        """Guard one action or attribute write. Only explicit non-delivery permits fallback."""
        ax = self._services
        os_safety.before_input_delivery(posting=False)
        if value is _UNSET:
            error = ax.AXUIElementPerformAction(reference, name)
        else:
            error = ax.AXUIElementSetAttributeValue(reference, name, value)
        if error == ax.kAXErrorSuccess:
            os_safety.record_input_delivery()
            return True
        unsupported = (
            getattr(ax, "kAXErrorActionUnsupported", -25206)
            if value is _UNSET
            else getattr(ax, "kAXErrorAttributeUnsupported", -25205)
        )
        if error in (unsupported, getattr(ax, "kAXErrorNotImplemented", -25208)):
            if allow_fallback:
                return False
            msg = f"macOS accessibility does not support {name}."
            raise AccessibilityInputRefusedError(msg)
        msg = f"macOS accessibility {name} returned error {error}; the outcome is unknown."
        raise AccessibilityActionOutcomeUnknownError(msg)

    def _try_scroll_to_visible(
        self,
        current: _StoredMacState,
        reference: object,
        element: AccessibilityElement,
        is_interrupted: Callable[[], bool] | None,
    ) -> tuple[AccessibilityElement, bool]:
        self._check_ax_dispatch(current, is_interrupted=is_interrupted)
        if not self._deliver_ax(reference, "AXScrollToVisible", allow_fallback=True):
            return element, False
        return replace(element, bounds=self._element_rect(reference)), True

    def click_element(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
        *,
        require_fallback: bool = False,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> ElementActionTarget | None:
        """Perform AXPress when supported, else scroll into view and return a validated center-click target."""
        observed = self._stored_state(app_id, state_id)
        current, current_index = self._current_action_state(app_id, state_id, element_index, allow_dismissed_sheet=True)
        reference = self._validate_element_index(current, current_index)
        self._require_element_enabled(current, current_index)
        element = current.public.elements[current_index]
        press_action = self._services.kAXPressAction
        if not require_fallback and press_action in element.actions:
            self._check_ax_dispatch(current, is_interrupted=is_interrupted)
            if self._deliver_ax(reference, press_action, allow_fallback=True):
                return None
        if observed.raw_window_title is not None and current.raw_window_title != observed.raw_window_title:
            self._states.pop(observed.public.state_id, None)
            msg = "Accessibility target window title changed; request get_app_state again before acting."
            raise AccessibilityWindowChangedError(msg)
        self._require_same_attached_sheets(observed, current.attached_sheets)
        if _is_secure_role(element.role, element.subrole):
            msg = "Secure text fields cannot be clicked through fallback coordinates."
            raise AccessibilityError(msg)
        clickable = _is_clickable_fallback_element(element) or (require_fallback and element.role in _TEXT_FIELD_ROLES)
        if not clickable:
            msg = f"Accessibility element {element_index} does not advertise action {press_action!r}."
            raise AccessibilityError(msg)
        needs_scroll = (
            "AXScrollToVisible" in element.actions
            or element.bounds is None
            or not rect_inside(element.bounds, current.public.window)
        )
        ax_scroll_sent = False
        if needs_scroll:
            element, ax_scroll_sent = self._try_scroll_to_visible(current, reference, element, is_interrupted)
        self._check_ax_dispatch(current, ax_scroll_sent=ax_scroll_sent, is_interrupted=is_interrupted)
        if element.bounds is None or not rect_inside(element.bounds, current.public.window):
            msg = f"Accessibility element {element_index} has no clickable bounds inside the allowed app window."
            error = AccessibilityScrollPartialError if ax_scroll_sent else AccessibilityInputRefusedError
            raise error(msg)
        process_id = None if current.application is None else int(current.application.processIdentifier())
        return ElementActionTarget(
            element,
            process_id,
            window=current.public.window,
            window_id=current.window_id,
            input_window_id=macos_skylight.ax_window_id(reference),
            allow_xpc_panel=current.allow_xpc_panel,
            ax_scroll_sent=ax_scroll_sent,
        )

    def _check_ax_dispatch(
        self,
        current: _StoredMacState,
        *,
        input_sent: bool = False,
        ax_scroll_sent: bool = False,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        assert current.window_reference is not None
        sheets = self._attached_sheet_info(current.window_reference)
        self._require_same_attached_sheets(current, sheets, input_sent=input_sent or ax_scroll_sent)
        check_delivery(is_interrupted, focus_sent=input_sent, ax_scroll_sent=ax_scroll_sent)

    def _require_same_attached_sheets(
        self,
        observed: _StoredMacState,
        sheets: tuple[_AttachedSheet, ...],
        *,
        input_sent: bool = False,
    ) -> None:
        if _attached_sheet_signature(sheets) != _attached_sheet_signature(observed.attached_sheets):
            self._states.pop(observed.public.state_id, None)
            if sheets:
                raise AccessibilityBlockingSheetError(input_sent=input_sent)
            msg = "Accessibility target window sheet changed; request get_app_state again before acting."
            error = AccessibilityActionOutcomeUnknownError if input_sent else AccessibilityWindowChangedError
            raise error(msg)

    def _scroll_bounds(
        self,
        current: _StoredMacState,
        current_index: int,
        element: AccessibilityElement,
    ) -> DesktopRect | None:
        container = _scroll_container_rect(current, current_index)
        bounds = element.bounds
        is_scroll_area = element.role == "AXScrollArea"
        scroll_rects = [
            rect
            for ancestor in current.identities[current_index].ancestors
            if self._copy_attribute(ancestor, self._services.kAXRoleAttribute) == "AXScrollArea"
            and (rect := self._element_rect(ancestor)) is not None
        ]
        if not scroll_rects:
            if is_scroll_area and bounds is not None:
                return _intersect_rects(bounds, container) or bounds
            return bounds

        viewport = scroll_rects[0]
        for rect in (*scroll_rects[1:], container):
            overlap = _intersect_rects(viewport, rect)
            if overlap is None:
                return None
            viewport = overlap
        if bounds is not None and (clipped := _intersect_rects(bounds, viewport)) is not None:
            return clipped
        # An offscreen document can use its viewport, but a hidden scroll area cannot use its parent's.
        return None if is_scroll_area else viewport

    def scroll_element(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
        direction: str,
        pages: int | None,
        *,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> ElementActionTarget:
        """Validate wheel bounds without invoking AppKit page actions, which can move the view and still fail."""
        if direction not in DESKTOP_SCROLL_DIRECTIONS:
            msg = "direction must be up, down, left, or right."
            raise AccessibilityError(msg)
        if pages is not None and (type(pages) is not int or not 1 <= pages <= 10):
            msg = "pages must be between 1 and 10."
            raise AccessibilityError(msg)
        current, current_index = self._current_action_state(app_id, state_id, element_index)
        reference = self._validate_element_index(current, current_index)
        self._require_element_enabled(current, current_index)
        element = current.public.elements[current_index]
        scroll_bounds = self._scroll_bounds(current, current_index, element)
        window, sheets = current.public.window, current.attached_sheets
        ax_scroll_sent = False
        # Only a page request may move the viewport to reveal the target before the wheel event.
        needs_reveal = (
            pages is not None
            and "AXScrollToVisible" in element.actions
            and (scroll_bounds is None or not _element_inside_target_bounds(scroll_bounds, window, sheets))
        )
        if needs_reveal:
            element, ax_scroll_sent = self._try_scroll_to_visible(current, reference, element, is_interrupted)
            if ax_scroll_sent:
                scroll_bounds = self._scroll_bounds(current, current_index, element)
        self._check_ax_dispatch(current, ax_scroll_sent=ax_scroll_sent, is_interrupted=is_interrupted)
        if needs_reveal and not ax_scroll_sent and scroll_bounds is None:
            msg = f"Accessibility element {element_index} has no scrollable screen bounds."
            raise AccessibilityInputRefusedError(msg)
        if scroll_bounds is not None and not _element_inside_target_bounds(scroll_bounds, window, sheets):
            msg = f"Accessibility element {element_index} is outside the allowed app window."
            error = AccessibilityScrollPartialError if ax_scroll_sent else AccessibilityInputRefusedError
            raise error(msg)
        process_id = None if current.application is None else int(current.application.processIdentifier())
        return ElementActionTarget(
            replace(element, bounds=scroll_bounds) if scroll_bounds != element.bounds else element,
            process_id,
            window=window,
            window_id=current.window_id,
            input_window_id=macos_skylight.ax_window_id(reference),
            allow_xpc_panel=current.allow_xpc_panel,
            ax_scroll_sent=ax_scroll_sent,
        )

    def scroll_to_visible(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
        *,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Invoke native ``AXScrollToVisible`` on one validated element."""
        current, current_index = self._current_action_state(app_id, state_id, element_index, allow_dismissed_sheet=True)
        reference = self._validate_element_index(current, current_index)
        self._require_element_enabled(current, current_index)
        raw_actions = self._raw_action_names(reference)
        unsupported_msg = f"Accessibility element {element_index} does not support AXScrollToVisible."
        if raw_actions is None or "AXScrollToVisible" not in raw_actions:
            raise AccessibilityError(unsupported_msg)
        self._check_ax_dispatch(current, is_interrupted=is_interrupted)
        self._deliver_ax(reference, "AXScrollToVisible")

    def _resolve_selection_range(
        self,
        reference: object,
        element_index: int,
        *,
        text: str | None,
        start: int | None,
        end: int | None,
    ) -> tuple[int, int]:
        has_range = start is not None or end is not None
        if (text is None) == (not has_range):
            msg = "select_text requires either text or both start and end."
            raise AccessibilityError(msg)
        if text is not None:
            if not text:
                msg = "select_text text must be a non-empty string."
                raise AccessibilityError(msg)
            raw_value = self._copy_attribute(reference, self._services.kAXValueAttribute)
            if not isinstance(raw_value, str):
                msg = f"Accessibility element {element_index} has no readable text value."
                raise AccessibilityError(msg)
            # A redaction marker does not map to selectable source characters.
            location = -1 if _contains_redacted_sensitive_text(raw_value) else raw_value.find(text)
            if location < 0:
                msg = "Requested text was not found in the target element."
                raise AccessibilityError(msg)
            utf16_location = len(raw_value[:location].encode("utf-16-le")) // 2
            utf16_length = len(text.encode("utf-16-le")) // 2
            return utf16_location, utf16_length
        return self._resolve_numeric_selection_range(reference, start=start, end=end)

    def _resolve_numeric_selection_range(
        self,
        reference: object,
        *,
        start: int | None,
        end: int | None,
    ) -> tuple[int, int]:
        if type(start) is not int or type(end) is not int or start < 0 or end < start:
            msg = "select_text start and end must be non-negative integers with start <= end."
            raise AccessibilityError(msg)
        raw_value = self._copy_attribute(reference, self._services.kAXValueAttribute)
        if isinstance(raw_value, str):
            if _contains_redacted_sensitive_text(raw_value):
                msg = "select_text numeric offsets cannot be applied to a field containing redacted sensitive content."
                raise AccessibilityError(msg)
            if end > len(raw_value):
                msg = "select_text range exceeds the target element's text length."
                raise AccessibilityError(msg)
            utf16_start = len(raw_value[:start].encode("utf-16-le")) // 2
            utf16_end = len(raw_value[:end].encode("utf-16-le")) // 2
            return utf16_start, utf16_end - utf16_start
        char_count = self._element_text_length(reference)
        if char_count is not None and end > char_count:
            msg = "select_text range exceeds the target element's text length."
            raise AccessibilityError(msg)
        return start, end - start

    def select_text(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
        *,
        text: str | None = None,
        start: int | None = None,
        end: int | None = None,
        allow_value_change: bool = False,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Select text inside one nonsecure text element via ``AXSelectedTextRange``."""
        current, current_index = self._current_action_state(
            app_id,
            state_id,
            element_index,
            allow_value_change=allow_value_change,
        )
        reference = self._validate_element_index(current, current_index)
        self._require_element_enabled(current, current_index)
        element = current.public.elements[current_index]
        if _is_secure_role(element.role, element.subrole):
            msg = "Secure text fields cannot be read or changed through the desktop bridge."
            raise AccessibilityError(msg)
        selected_range_attr = getattr(self._services, "kAXSelectedTextRangeAttribute", "AXSelectedTextRange")
        if not self._attribute_settable(reference, selected_range_attr):
            msg = f"Accessibility element {element_index} does not support AXSelectedTextRange selection."
            raise AccessibilityError(msg)
        location, length = self._resolve_selection_range(reference, element_index, text=text, start=start, end=end)
        ax_range = self._create_cf_range_ax_value(location, length)
        if ax_range is None:
            msg = "macOS CFRange AXValue creation is unavailable for text selection."
            raise AccessibilityError(msg)
        check_dispatch = partial(self._check_ax_dispatch, current, is_interrupted=is_interrupted)
        focus_sent = self._attribute_settable(reference, self._services.kAXFocusedAttribute)
        if focus_sent:
            _, main_sent = self._ensure_window_main_for_focus(current, is_interrupted=is_interrupted)
            check_dispatch(input_sent=main_sent)
            self._deliver_ax(reference, self._services.kAXFocusedAttribute, True)
        check_dispatch(input_sent=focus_sent)
        self._deliver_ax(reference, selected_range_attr, ax_range)

    def _element_text_length(self, reference: object) -> int | None:
        num_chars_attr = getattr(self._services, "kAXNumberOfCharactersAttribute", "AXNumberOfCharacters")
        num_chars = self._copy_attribute(reference, num_chars_attr)
        if isinstance(num_chars, int) and not isinstance(num_chars, bool) and num_chars >= 0:
            return num_chars
        raw_value = self._copy_attribute(reference, self._services.kAXValueAttribute)
        return len(raw_value.encode("utf-16-le")) // 2 if isinstance(raw_value, str) else None

    def prepare_typing(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
        *,
        allow_value_change: bool = False,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> KeyboardTarget:
        """Focus one exact nonsecure text field without raising the app and return a per-chunk guard."""
        return self._prepare_focused_element_keyboard(
            app_id,
            state_id,
            element_index,
            typing=True,
            is_interrupted=is_interrupted,
            allow_value_change=allow_value_change,
        )

    def prepare_element_keypress(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
        *,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> KeyboardTarget:
        """Focus one exact nonsecure element without raising the app, tolerating an updated value."""
        return self._prepare_focused_element_keyboard(
            app_id,
            state_id,
            element_index,
            typing=False,
            is_interrupted=is_interrupted,
            allow_value_change=True,
        )

    def _prepare_focused_element_keyboard(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
        *,
        typing: bool,
        allow_value_change: bool,
        is_interrupted: Callable[[], bool] | None,
    ) -> KeyboardTarget:
        current, index = self._current_action_state(
            app_id,
            state_id,
            element_index,
            allow_value_change=allow_value_change,
        )
        reference = self._focusable_keyboard_target(current, index, typing=typing)
        expected_metadata = current.identities[index].metadata_fingerprint
        app_reference, main_sent = self._ensure_window_main_for_focus(current, is_interrupted=is_interrupted)
        self._check_ax_dispatch(current, input_sent=main_sent, is_interrupted=is_interrupted)
        self._deliver_ax(reference, self._services.kAXFocusedAttribute, True)
        self._wait_for_element_focus(app_reference, reference)
        check_delivery(is_interrupted, focus_sent=True)
        progress = _KeyboardInputProgress(focus_sent=True)

        def guard() -> None:
            try:
                self._validate_element_focus(
                    app_id,
                    state_id,
                    element_index,
                    reference,
                    expected_metadata,
                    typing=typing,
                    input_sent=progress.started,
                )
            except AccessibilityBlockingSheetError:
                raise
            except AccessibilityError as exc:
                if exc.refusal is not None:
                    if not progress.started:
                        raise
                    raise AccessibilityActionOutcomeUnknownError(exc.refusal) from exc
                msg = (
                    "The exact text-field focus or target changed; typing stopped and its outcome may be partial."
                    if typing
                    else "The exact element focus or target changed; keypress stopped and its outcome is unknown."
                )
                raise AccessibilityActionOutcomeUnknownError(msg) from exc

        guard()
        check_delivery(is_interrupted, focus_sent=True)
        process_id = None if current.application is None else int(current.application.processIdentifier())
        input_window_id = macos_skylight.ax_window_id(reference)
        return KeyboardTarget(
            guard=guard,
            process_id=process_id,
            window_id=current.window_id,
            window=current.public.window,
            input_window_id=input_window_id,
            allow_xpc_panel=current.allow_xpc_panel,
            element_reference=reference,
            read_editor_value=None if app_reference is None else partial(self._editor_value, app_reference),
            recipient_focus_guard=partial(self._require_nonsecure_recipient_focus, progress),
            read_recipient_editor_value=self._recipient_editor_value,
            _progress=progress,
        )

    def _ensure_window_main_for_focus(
        self,
        current: _StoredMacState,
        *,
        target: KeyboardTarget | None = None,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> tuple[object | None, bool]:
        if current.application is None:
            return None, False
        pid = int(current.application.processIdentifier())
        app_reference = self._services.AXUIElementCreateApplication(pid)
        window = current.window_reference
        if window is None or current.allow_xpc_panel:
            return app_reference, False
        focused_attr = self._services.kAXFocusedWindowAttribute
        needs_main = self._copy_attribute(app_reference, focused_attr) != window
        if needs_main:
            if target is not None:
                target.preflight()
            self._check_ax_dispatch(current, is_interrupted=is_interrupted)
            # Give the app its local responder before asking AppKit to make the pinned window main.
            if current.window_id is not None:
                os_safety.before_input_delivery(posting=False)
                activated = macos_skylight.activate_without_raise(pid, current.window_id)
                if activated:
                    os_safety.record_input_delivery()
                self._check_ax_dispatch(current, input_sent=activated, is_interrupted=is_interrupted)
            main_attr = getattr(self._services, "kAXMainAttribute", "AXMain")
            self._deliver_ax(window, main_attr, True)
            if target is not None:
                target.mark_focus_sent()

            def window_is_focused() -> bool:
                check_delivery(is_interrupted, focus_sent=True)
                return self._copy_attribute(app_reference, focused_attr) == window

            _poll_until(
                window_is_focused,
                delays=_ELEMENT_FOCUS_BACKOFF_SECONDS,
                timeout_seconds=_ELEMENT_FOCUS_CONFIRM_TIMEOUT_SECONDS,
            )
        return app_reference, needs_main

    def _wait_for_element_focus(self, app_reference: object | None, reference: object) -> None:
        if app_reference is None:
            return
        _poll_until(
            lambda: self._copy_attribute(app_reference, self._services.kAXFocusedUIElementAttribute) == reference,
            delays=_ELEMENT_FOCUS_BACKOFF_SECONDS,
            timeout_seconds=_ELEMENT_FOCUS_CONFIRM_TIMEOUT_SECONDS,
        )

    def _recipient_editor_value(self, pid: int, window_id: int, reference: object | None) -> EditorValueSample:
        app_reference = self._services.AXUIElementCreateApplication(pid)
        editor = self._editor_value(app_reference, reference)
        if not isinstance(editor, tuple):
            return editor
        window = self._copy_attribute(app_reference, self._services.kAXFocusedWindowAttribute)
        if window is None:
            return None
        window_ids = (macos_skylight.ax_window_id(window), macos_skylight.ax_window_id(editor[0]))
        if any(wid is not None and wid != window_id for wid in window_ids):
            return "focus_changed"
        if None in window_ids:
            return None
        focused = self._copy_attribute(app_reference, self._services.kAXFocusedUIElementAttribute)
        if focused is None:
            return None
        return editor if focused == editor[0] else "focus_changed"

    def _editor_value(
        self,
        app_reference: object,
        reference: object | None,
        *,
        window: object | None = None,
    ) -> EditorValueSample:
        if window is not None:
            focused_window = self._copy_attribute(app_reference, self._services.kAXFocusedWindowAttribute)
            if focused_window is None:
                return None
            if focused_window != window:
                return "focus_changed"
        focused = self._copy_attribute(app_reference, self._services.kAXFocusedUIElementAttribute)
        if focused is None:
            return None
        if reference is not None and focused != reference:
            return "focus_changed"
        role = self._copy_attribute(focused, self._services.kAXRoleAttribute)
        subrole = self._copy_attribute(focused, self._services.kAXSubroleAttribute)
        if role not in _TEXT_FIELD_ROLES or subrole == "AXSecureTextField":
            return None
        value = self._copy_attribute(focused, self._services.kAXValueAttribute)
        return (focused, value) if isinstance(value, str) else None

    def _native_paste_target(
        self,
        stored: _StoredMacState,
        target: KeyboardTarget,
    ) -> tuple[object, Callable[[], bool] | None] | None:
        if target.process_id is None or stored.window_reference is None or stored.application is None:
            return None
        reference = target.element_reference
        if target.process_id != stored.application.processIdentifier():
            reader = target.read_editor_value
            if (
                not target.allow_xpc_panel
                or reference is None
                or reader is None
                or not isinstance(reader(reference), tuple)
            ):
                raise AccessibilityError(_XPC_PASTE_TARGET_CHANGED)
        elif target.allow_xpc_panel:
            return None
        if reference is not None:
            return reference, None  # The bound target guard checks exact focus at delivery.

        app_reference = self._services.AXUIElementCreateApplication(target.process_id)
        focused_attr = self._services.kAXFocusedUIElementAttribute
        window_attr = self._services.kAXFocusedWindowAttribute
        if self._copy_attribute(app_reference, window_attr) != stored.window_reference:
            return None
        focused = self._copy_attribute(app_reference, focused_attr)
        if focused is None:
            return None
        return (
            focused,
            lambda: (
                self._copy_attribute(app_reference, window_attr) == stored.window_reference
                and self._copy_attribute(app_reference, focused_attr) == focused
            ),
        )

    def paste_selected_text(
        self,
        app_id: str,
        state_id: str,
        text: str,
        *,
        target: KeyboardTarget,
        is_interrupted: Callable[[], bool] | None,
    ) -> bool:
        """Replace the selection (or insert at the caret) without using the clipboard or activating."""
        if (native_target := self._native_paste_target(self._stored_state(app_id, state_id), target)) is None:
            return False
        reference, still_focused = native_target
        role = self._copy_attribute(reference, self._services.kAXRoleAttribute)
        subrole = self._copy_attribute(reference, self._services.kAXSubroleAttribute)
        if "AXSecureTextField" in (role, subrole):
            msg = "Secure text fields cannot be read or changed through the desktop bridge."
            raise AccessibilityError(msg)
        if self._copy_attribute(reference, self._services.kAXEnabledAttribute) is False:
            msg = "The focused accessibility target is disabled."
            raise AccessibilityError(msg)
        selected_text_attr = getattr(self._services, "kAXSelectedTextAttribute", "AXSelectedText")
        success = self._services.kAXErrorSuccess
        unsupported = {
            getattr(self._services, "kAXErrorAttributeUnsupported", -25205),
            getattr(self._services, "kAXErrorNotImplemented", -25208),
        }
        error, settable = self._services.AXUIElementIsAttributeSettable(reference, selected_text_attr, None)
        if target.allow_xpc_panel and error != success and error not in unsupported:
            msg = f"Could not confirm native paste support (AX error {error}); nothing was pasted."
            raise AccessibilityError(msg)
        if error != success or not settable:
            return False
        target()
        if still_focused is not None and not still_focused():
            msg = "The focused accessibility target changed before paste; nothing was pasted."
            raise AccessibilityError(msg)
        check_delivery(is_interrupted, focus_sent=target._progress.focus_sent)
        return self._deliver_ax(reference, selected_text_attr, text, allow_fallback=True)

    def perform_menu_shortcut(
        self,
        app_id: str,
        state_id: str,
        keys: Sequence[str],
        *,
        target: KeyboardTarget | None = None,
        is_xpc_panel: bool = False,
    ) -> bool:
        """Invoke an enabled AX menu equivalent on the pinned app-local responder."""
        shortcut = _expected_menu_shortcut(keys)
        if shortcut is None or app_id == PRIMARY_SCREEN_APP_ID or is_xpc_panel:
            return False
        stored = self._stored_state(app_id, state_id)
        application, window = stored.application, stored.window_reference
        if application is None or window is None:
            return False
        app_reference = self._services.AXUIElementCreateApplication(int(application.processIdentifier()))
        skip_host_menu = stored.allow_xpc_panel or (target is not None and target.allow_xpc_panel)
        focused_attr = self._services.kAXFocusedWindowAttribute
        select_all = shortcut == ("A", 0)
        if not skip_host_menu:
            item, matched = self._find_menu_shortcut_item(app_reference, shortcut)
            if matched and self._copy_attribute(app_reference, focused_attr) != window:
                self._ensure_window_main_for_focus(
                    stored,
                    target=target,
                    is_interrupted=None if target is None else target.is_interrupted,
                )
                self._require_shortcut_window(app_reference, window)
                item, matched = self._find_menu_shortcut_item(app_reference, shortcut)
            if matched:
                return self._invoke_pinned_menu_shortcut(
                    item,
                    app_reference,
                    window,
                    target=target,
                    shortcut=shortcut,
                    select_all=select_all,
                )
        # Only a missing binding can fall back to guarded PID input.
        return (
            select_all
            and (skip_host_menu or self._copy_attribute(app_reference, focused_attr) == window)
            and self._select_all_focused_text_via_ax(
                app_reference,
                target=target,
                window=window if skip_host_menu else None,
            )
        )

    def _invoke_pinned_menu_shortcut(
        self,
        item: object | None,
        app_reference: object,
        window: object,
        *,
        target: KeyboardTarget | None,
        shortcut: tuple[str, int],
        select_all: bool,
    ) -> bool:
        if target is not None:
            target()
        self._require_shortcut_window(app_reference, window)
        if item is None or not self._menu_item_enabled(item):
            if select_all and self._select_all_focused_text_via_ax(app_reference, target=target):
                return True
            msg = "No enabled accessibility menu item matches the shortcut; no shortcut was invoked."
            key, modifier_mask = shortcut
            if key in {"S", "Z"}:
                chord = f"Cmd+Shift+{key}" if modifier_mask else f"Cmd+{key}"
                msg = (
                    f"The app's {chord} menu item is disabled; no shortcut was sent. "
                    "This can happen if the app hasn't been activated yet. "
                    "Re-observe first. If the app is inactive and the shortcut is still needed, "
                    "ask the user to bring it to the front, then re-observe before retrying."
                )
            raise AccessibilityMenuShortcutDisabledError(msg)
        if refusal := app_access_refusal():
            raise AccessibilityError(refusal)
        if target is not None:
            target.check_delivery()
        return self._deliver_ax(item, self._services.kAXPressAction)

    def _frontmost_pid(self) -> int | None:
        # Both AppKit and the app's AXFrontmost can report local activation after PID-targeted input.
        create_system_wide = getattr(self._services, "AXUIElementCreateSystemWide", None)
        if callable(create_system_wide) and callable(getattr(self._services, "AXUIElementGetPid", None)):
            attribute = getattr(self._services, "kAXFocusedApplicationAttribute", "AXFocusedApplication")
            focused_app = self._copy_attribute(create_system_wide(), attribute)
            return self._element_pid(focused_app) if focused_app is not None else None
        frontmost = self._workspace.frontmostApplication()
        return frontmost.processIdentifier() if frontmost is not None else None

    def _require_shortcut_window(self, app_reference: object, window: object) -> None:
        if self._copy_attribute(app_reference, self._services.kAXFocusedWindowAttribute) != window:
            msg = "The pinned window is not the accessibility shortcut responder; no shortcut was invoked."
            raise AccessibilityError(msg)

    def _create_cf_range_ax_value(self, location: int, length: int) -> object | None:
        ax_value_create = getattr(self._services, "AXValueCreate", None)
        if not callable(ax_value_create):
            return None
        cf_range_type = getattr(self._services, "kAXValueCFRangeType", 4)
        cf_range_ctor = getattr(self._services, "CFRange", None)
        if not callable(cf_range_ctor):
            try:
                import Quartz  # noqa: PLC0415

                cf_range_ctor = getattr(Quartz, "CFRange", None)
            except ImportError:
                cf_range_ctor = None
        if not callable(cf_range_ctor):
            return None
        return ax_value_create(cf_range_type, cf_range_ctor(location, length))

    def _select_all_focused_text_via_ax(
        self,
        app_reference: object,
        *,
        target: KeyboardTarget | None,
        window: object | None = None,
    ) -> bool:
        focused = self._copy_attribute(app_reference, self._services.kAXFocusedUIElementAttribute)
        if focused is None:
            return False
        role = self._copy_attribute(focused, self._services.kAXRoleAttribute)
        subrole = self._copy_attribute(focused, self._services.kAXSubroleAttribute)
        if (
            "AXSecureTextField" in (role, subrole)
            or self._copy_attribute(focused, self._services.kAXEnabledAttribute) is False
        ):
            return False
        selected_range_attr = getattr(self._services, "kAXSelectedTextRangeAttribute", "AXSelectedTextRange")
        if not self._attribute_settable(focused, selected_range_attr):
            return False
        num_chars_attr = getattr(self._services, "kAXNumberOfCharactersAttribute", "AXNumberOfCharacters")
        num_chars = self._copy_attribute(focused, num_chars_attr)
        if (
            isinstance(num_chars, bool)
            or not isinstance(num_chars, int)
            or num_chars < 0
            or (ax_range := self._create_cf_range_ax_value(0, num_chars)) is None
        ):
            return False
        if target is not None:
            target()
        if window is not None:
            window_attr = getattr(self._services, "kAXWindowAttribute", "AXWindow")
            if self._copy_attribute(focused, window_attr) not in (window, *self._attached_sheets(window)):
                return False
        if self._copy_attribute(app_reference, self._services.kAXFocusedUIElementAttribute) != focused:
            msg = "The focused accessibility target changed before Select All; no shortcut was invoked."
            raise AccessibilityError(msg)
        if target is not None:
            target.check_delivery()
        return self._deliver_ax(focused, selected_range_attr, ax_range, allow_fallback=True)

    def _menu_item_matches_shortcut(self, node: object, expected_char: str, expected_mask: int) -> bool:
        cmd_char_attr = getattr(self._services, "kAXMenuItemCmdCharAttribute", "AXMenuItemCmdChar")
        cmd_char = self._copy_attribute(node, cmd_char_attr)
        if not isinstance(cmd_char, str) or len(cmd_char) != 1 or cmd_char.upper() != expected_char:
            return False
        # Match the key equivalent by character (independent of keyboard layout).
        # A virtual-key attribute can coexist with a valid character equivalent.
        cmd_modifiers_attr = getattr(self._services, "kAXMenuItemCmdModifiersAttribute", "AXMenuItemCmdModifiers")
        raw_modifiers = self._copy_attribute(node, cmd_modifiers_attr)
        if raw_modifiers is None:
            modifiers_mask = 0
        elif isinstance(raw_modifiers, bool) or not isinstance(raw_modifiers, int):
            return False
        else:
            modifiers_mask = raw_modifiers
        return modifiers_mask == expected_mask

    def _ordered_menu_bar_roots(self, menu_bar: object) -> list[object]:
        top_children = self._copy_attribute(menu_bar, self._services.kAXChildrenAttribute)
        if not isinstance(top_children, Sequence) or isinstance(top_children, str):
            return []
        edit_menus: list[object] = []
        other_menus: list[object] = []
        seen: set[object] = {menu_bar}
        for child in top_children:
            if child in seen:
                continue
            seen.add(child)
            if self._copy_attribute(child, self._services.kAXTitleAttribute) == "Edit":
                edit_menus.append(child)
            else:
                other_menus.append(child)
        return [*edit_menus, *other_menus]

    def _menu_item_enabled(self, item: object) -> bool:
        error, value = self._services.AXUIElementCopyAttributeValue(item, self._services.kAXEnabledAttribute, None)
        if error == self._services.kAXErrorSuccess:
            return value == 1
        if error in (
            getattr(self._services, "kAXErrorAttributeUnsupported", -25205),
            getattr(self._services, "kAXErrorNoValue", -25212),
        ):
            return True
        msg = f"Could not read accessibility menu enablement (error {error}); no shortcut was invoked."
        raise AccessibilityError(msg)

    def _find_menu_shortcut_item(
        self,
        app_reference: object,
        shortcut: tuple[str, int],
    ) -> tuple[object | None, bool]:
        """Return an enabled match and distinguish absence from a blocked binding."""
        menu_bar = self._copy_attribute(app_reference, getattr(self._services, "kAXMenuBarAttribute", "AXMenuBar"))
        if menu_bar is None:
            return None, False
        roots = self._ordered_menu_bar_roots(menu_bar)
        seen: set[object] = {menu_bar, *roots}
        stack = [(root, 1, True) for root in reversed(roots)]
        visited = 0
        matched = False
        while stack and visited < _MAX_MENU_BAR_ITEMS:
            node, depth, path_enabled = stack.pop()
            visited += 1
            role = self._copy_attribute(node, self._services.kAXRoleAttribute)
            if role in {"AXMenuItem", "AXMenuBarItem"}:
                path_enabled = path_enabled and self._menu_item_enabled(node)
                if role == "AXMenuItem" and self._menu_item_matches_shortcut(node, *shortcut):
                    matched = True
                    if path_enabled:
                        return node, True
            if (
                depth < _MAX_MENU_BAR_DEPTH
                and isinstance(children := self._copy_attribute(node, self._services.kAXChildrenAttribute), Sequence)
                and not isinstance(children, str)
            ):
                for child in reversed(children):
                    if child not in seen:
                        seen.add(child)
                        stack.append((child, depth + 1, path_enabled))
        return None, matched

    def _focusable_keyboard_target(self, stored: _StoredMacState, index: int, *, typing: bool) -> object:
        if typing:
            reference = self._writable_value_target(stored, index)
            if stored.public.elements[index].role not in _TEXT_FIELD_ROLES:
                msg = "Element-targeted typing requires an editable text field."
                raise AccessibilityError(msg)
        else:
            reference = self._validate_element_index(stored, index)
            self._require_element_enabled(stored, index)
            element = stored.public.elements[index]
            if _is_secure_role(element.role, element.subrole):
                msg = "Secure text fields cannot be read or changed through the desktop bridge."
                raise AccessibilityError(msg)
        if not self._attribute_settable(reference, self._services.kAXFocusedAttribute):
            kind = "text field" if typing else "element"
            msg = f"The selected {kind} cannot be focused exactly."
            raise AccessibilityError(msg)
        return reference

    def _validate_element_focus(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
        reference: object,
        expected_metadata: str,
        *,
        typing: bool,
        input_sent: bool,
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
        focused = self._copy_attribute(
            self._services.AXUIElementCreateApplication(application.processIdentifier()),
            self._services.kAXFocusedUIElementAttribute,
        )
        self._check_ax_dispatch(observed, input_sent=input_sent)
        indexes = [index for index, candidate in enumerate(current.references) if candidate == reference]
        if len(indexes) != 1:
            msg = "The focused target element was replaced."
            raise AccessibilityError(msg)
        index = indexes[0]
        previous = observed.public.elements[element_index]
        target = current.public.elements[index]
        if (
            focused != reference
            or current.public.window != observed.public.window
            or replace(
                previous,
                index=index,
                parent_index=target.parent_index,
                value=target.value,
                focused=target.focused,
            )
            != target
            or observed.identities[element_index].ancestors != current.identities[index].ancestors
            or current.identities[index].metadata_fingerprint != expected_metadata
        ):
            msg = "The exact element focus or identity changed."
            raise AccessibilityError(msg)
        self._focusable_keyboard_target(current, index, typing=typing)

    def set_value(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
        value: str,
        *,
        allow_value_change: bool = False,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Set a writable AXValue after refreshing the element reference without raising the app."""
        current, current_index = self._current_action_state(
            app_id,
            state_id,
            element_index,
            allow_value_change=allow_value_change,
            allow_dismissed_sheet=True,
        )
        reference = self._writable_value_target(current, current_index)
        element = current.public.elements[current_index]
        focus_sent = element.role in _FOCUS_BEFORE_SET_ROLES and self._services.kAXPressAction in element.actions
        if focus_sent:
            self._check_ax_dispatch(current, is_interrupted=is_interrupted)
            self._deliver_ax(reference, self._services.kAXPressAction)
        self._check_ax_dispatch(current, input_sent=focus_sent, is_interrupted=is_interrupted)
        self._deliver_ax(reference, self._services.kAXValueAttribute, value)
        self._verify_value_update(reference, value, is_interrupted=is_interrupted)

    def perform_action(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
        action: str,
        *,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Perform only an action present in the fresh element's advertised action list without raising."""
        current, current_index = self._current_action_state(app_id, state_id, element_index, allow_dismissed_sheet=True)
        reference = self._advertised_action_target(current, current_index, action)
        self._check_ax_dispatch(current, is_interrupted=is_interrupted)
        self._deliver_ax(reference, action)

    def _fresh_state(self, app_id: str, state_id: str) -> _StoredMacState:
        stored = self._stored_state(app_id, state_id)
        if app_id == PRIMARY_SCREEN_APP_ID:
            if stored.public.topology_id is not None:
                # The provider verifies the complete topology at capture and input delivery. Comparing a
                # selected display with the current *primary* size would reject valid negative origins.
                return stored
            screen_state = _primary_screen_state(self._screen_size(), state_id=state_id)
            if state_fingerprint(screen_state) != stored.fingerprint:
                self._states.pop(state_id, None)
                msg = "Accessibility state changed; request get_app_state again before acting."
                raise AccessibilityError(msg)
            return stored
        if (
            not stored.tree_captured
            or stored.public.stability != "stable"
            or stored.public.truncated
            or stored.public.filtered
        ):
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
        return replace(
            current,
            public=replace(
                current.public,
                windows=stored.public.windows,
                display_id=stored.public.display_id,
                topology_id=stored.public.topology_id,
            ),
        )

    def _current_action_state(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
        *,
        allow_value_change: bool = False,
        allow_dismissed_sheet: bool = False,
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
        if not allow_dismissed_sheet or current.attached_sheets:
            self._require_same_attached_sheets(observed, current.attached_sheets)
        reference = self._validate_element_index(observed, element_index)
        matching_indexes = [index for index, candidate in enumerate(current.references) if candidate == reference]
        if len(matching_indexes) == 1:
            current_index = matching_indexes[0]
            previous = observed.public.elements[element_index]
            target = current.public.elements[current_index]
            # Enumeration offsets may shift, but the selected object and its ancestry cannot.
            same_target = (
                replace(
                    previous,
                    index=target.index,
                    parent_index=target.parent_index,
                    focused=target.focused,
                    value=target.value if allow_value_change else previous.value,
                )
                == target
            )
            before, after = observed.identities[element_index], current.identities[current_index]
            same_identity = (
                before.ancestors == after.ancestors and before.metadata_fingerprint == after.metadata_fingerprint
                if allow_value_change
                else before == after
            )
            if same_target and same_identity and current.public.window == observed.public.window:
                return current, current_index
        self._states.pop(state_id, None)
        msg = "Accessibility target element changed; request get_app_state again before acting."
        raise AccessibilityError(msg)

    def _current_capture_state(self, app_id: str, state_id: str) -> _StoredMacState:
        return self._current_window_state(app_id, state_id, action="capture", check_title=False)

    def _current_window_state(
        self,
        app_id: str,
        state_id: str,
        *,
        action: str = "acting",
        check_title: bool = True,
    ) -> _StoredMacState:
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
                read_title=check_title,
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
        if (
            check_title
            and observed.raw_window_title is not None
            and resolved.raw_window_title != observed.raw_window_title
        ):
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
        read_title: bool = True,
    ) -> _ResolvedWindow:
        if not self._services.AXIsProcessTrusted():
            msg = "macOS Accessibility permission is required for semantic desktop state."
            raise AccessibilityError(msg)
        application = self._running_application(app_id, expected_pid=expected_pid)
        app_pid = int(application.processIdentifier())
        app_element = self._services.AXUIElementCreateApplication(app_pid)
        focused = self._copy_attribute(app_element, self._services.kAXFocusedWindowAttribute)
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
        raw_window_title = (
            _stripped_title(self._copy_attribute(window_element, self._services.kAXTitleAttribute))
            if read_title
            else None
        )
        attached_sheets = self._attached_sheet_info(window_element)
        windows = (
            self._enumerate_windows(app_element, focused=focused, raw_windows=raw_windows) if include_windows else ()
        )
        return _ResolvedWindow(
            application=application,
            window_element=window_element,
            window=window,
            window_id=resolved_window_id,
            window_title=_bounded_public_label(raw_window_title),
            raw_window_title=raw_window_title,
            windows=windows,
            attached_sheets=attached_sheets,
            allow_xpc_panel=self._allow_xpc_panel(
                window_element,
                app_pid=app_pid,
                window_id=resolved_window_id,
                has_attached_sheet=bool(attached_sheets),
            ),
        )

    def _ensure_app_ax_enabled(
        self,
        application: _RunningApplication,
        app_id: str,
        *,
        allow_unlisted_probe: bool = False,
    ) -> bool:
        """Enable AX for Chromium/Electron apps (and sparse unlisted apps), tracking flips for teardown."""
        self._require_allowed(app_id)
        return self._get_ax_tracker().ensure_enabled(
            _GuardedAXEnablementServices(self._services, partial(self._require_allowed, app_id)),
            application,
            app_id,
            allow_unlisted_probe=allow_unlisted_probe,
        )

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
        self._require_allowed(app_id)
        resolved = self._resolve_window(
            app_id,
            expected_pid=expected_pid,
            expected_window=expected_window,
            expected_window_id=expected_window_id,
            window_id=window_id,
            include_windows=include_windows,
            read_title=False,
        )
        app_element = self._services.AXUIElementCreateApplication(int(resolved.application.processIdentifier()))
        self._ensure_app_ax_enabled(resolved.application, app_id, allow_unlisted_probe=False)
        self._require_allowed(app_id)
        elements, references, identities, truncated, raw_window_title = self._flatten_tree(
            resolved.window_element,
            app_element=app_element,
        )
        if (
            not truncated
            and sum(1 for el in elements if _is_interactive_element(el)) <= SPARSE_TREE_INTERACTIVE_THRESHOLD
            and self._ensure_app_ax_enabled(resolved.application, app_id, allow_unlisted_probe=True)
        ):
            self._require_allowed(app_id)
            elements, references, identities, truncated, raw_window_title = self._flatten_tree(
                resolved.window_element,
                app_element=app_element,
            )
        state = AccessibilityState(
            state_id=state_id,
            app_id=app_id,
            app_name=_application_name(resolved.application, app_id),
            window=resolved.window,
            elements=elements,
            truncated=truncated,
            window_id=resolved.window_id,
            window_title=_bounded_public_label(raw_window_title),
            windows=resolved.windows,
            has_attached_sheet=resolved.has_attached_sheet,
        )
        return _StoredMacState(
            state,
            state_fingerprint(state),
            references,
            resolved.application,
            resolved.window_element,
            identities,
            window_id=resolved.window_id,
            raw_window_title=raw_window_title,
            attached_sheets=resolved.attached_sheets,
            allow_xpc_panel=resolved.allow_xpc_panel,
        )

    def _build_node_snapshot(
        self,
        reference: object,
        *,
        depth: int,
        parent_index: int | None,
        ancestors: tuple[object, ...],
        attrs: dict[str, object],
        raw_actions: list[str] | None,
        actions: tuple[str, ...],
        raw_labels: tuple[object, object, object, object],
        linked_title: str | None,
        role: str,
        subrole: str | None,
        name: str | None,
        raw_value: object,
        value: str | float | bool | None,
        secure: bool,
        settable: bool | None,
        index: int,
    ) -> tuple[AccessibilityElement, _MacElementIdentity]:
        resolved_settable = (
            (not secure and self._attribute_settable(reference, self._services.kAXValueAttribute))
            if settable is None
            else settable
        )
        enabled_value = attrs.get("enabled")
        enabled = enabled_value if isinstance(enabled_value, bool) else None
        rect_coords = rect_coords_from_ax_values(self._services, attrs.get("position"), attrs.get("size"))
        bounds = DesktopRect(*rect_coords) if rect_coords is not None else None
        placeholder = None if secure else _bounded_public_label(attrs.get("placeholder"))
        element = AccessibilityElement(
            index=index,
            depth=depth,
            parent_index=parent_index,
            role=role,
            subrole=subrole,
            name=name,
            value=value,
            enabled=enabled,
            settable=resolved_settable,
            bounds=bounds,
            actions=actions,
            description=_bounded_public_label(raw_labels[1]),
            focused=attrs.get("focused") is True,
            selected=attrs.get("selected") is True,
            busy=attrs.get("busy") is True,
            placeholder=placeholder,
        )
        identity = _MacElementIdentity(
            ancestors,
            self._element_content_fingerprint(
                reference,
                raw_value,
                raw_labels=raw_labels,
                raw_actions=raw_actions,
                linked_title=linked_title,
            ),
            self._element_content_fingerprint(
                reference,
                None,
                raw_labels=raw_labels,
                raw_actions=raw_actions,
                linked_title=linked_title,
            ),
        )
        return element, identity

    def _read_node_metadata(
        self,
        reference: object,
    ) -> tuple[
        dict[str, object],
        str,
        str | None,
        list[str] | None,
        tuple[str, ...],
        tuple[object, object, object, object],
        str | None,
        str | None,
        bool,
        object,
        str | float | bool | None,
    ]:
        attrs = read_element_attributes(self._services, reference)
        role = _bounded_text(attrs.get("role")) or "AXUnknown"
        subrole = _bounded_text(attrs.get("subrole"))
        raw_actions = self._raw_action_names(reference)
        actions = _public_action_names(raw_actions)
        raw_labels = (attrs.get("title"), attrs.get("description"), attrs.get("help"), attrs.get("identifier"))
        linked_title: str | None = None
        if _stripped_title(raw_labels[0]) is None and _stripped_title(raw_labels[1]) is None:
            linked_title = resolve_title_ui_element_text(self._services, reference, attrs.get("title_ui_element"))
        name = _bounded_public_label(linked_title) if linked_title is not None else _first_public_label(raw_labels)
        secure = _is_secure_role(role, subrole)
        raw_value = None if secure else attrs.get("value")
        value = _bounded_value(raw_value)
        return attrs, role, subrole, raw_actions, actions, raw_labels, linked_title, name, secure, raw_value, value

    def _flatten_tree(
        self,
        root: object,
        *,
        app_element: object | None = None,
    ) -> tuple[
        tuple[AccessibilityElement, ...],
        tuple[object, ...],
        tuple[_MacElementIdentity, ...],
        bool,
        str | None,
    ]:
        sheet_queue: deque[_QueueNode] = deque()
        queue: deque[_QueueNode] = deque([(root, 0, 0, None, ())])
        seen: set[object] = {root}
        elements: list[AccessibilityElement] = []
        references: list[object] = []
        identities: list[_MacElementIdentity] = []
        visited = 0
        truncated = False
        root_title: str | None = None
        while (sheet_queue or queue) and visited < _MAX_VISITED_ELEMENTS:
            from_sheet = bool(sheet_queue)
            reference, depth, raw_depth, parent_index, ancestors = (sheet_queue if from_sheet else queue).popleft()
            visited += 1
            (
                attrs,
                role,
                subrole,
                raw_actions,
                actions,
                raw_labels,
                linked_title,
                name,
                secure,
                raw_value,
                value,
            ) = self._read_node_metadata(reference)
            if raw_depth == 0:
                root_title = _stripped_title(raw_labels[0])
            children = self._children(reference, role=role)
            if (
                role == "AXStaticText"
                and parent_index is not None
                and elements[parent_index].role in FLATTENABLE_ANCESTOR_ROLES
                and not _has_interactive_action(actions)
                and attrs.get("focused") is not True
                and not secure
                and not children
                and not self._attribute_settable(reference, self._services.kAXValueAttribute)
            ):
                child_text = _first_public_label((value, name))
                merged = merge_flattened_static_text(
                    elements[parent_index].name,
                    child_text,
                    max_length=_MAX_TEXT_LENGTH,
                )
                if merged is not None:
                    merged = _bounded_public_text(merged)
                if merged != elements[parent_index].name:
                    elements[parent_index] = replace(elements[parent_index], name=merged)
                continue
            include, settable = self._element_inclusion(
                reference,
                depth=depth,
                role=role,
                name=name,
                value=value,
                actions=actions,
                secure=secure,
                focused=attrs.get("focused") is True,
                selected=attrs.get("selected") is True,
                busy=attrs.get("busy") is True,
                placeholder=None if secure else _bounded_public_label(attrs.get("placeholder")),
            )
            current_parent = parent_index
            if include:
                if len(elements) >= _MAX_ACCESSIBILITY_ELEMENTS:
                    truncated = True
                    break
                index = len(elements)
                element, identity = self._build_node_snapshot(
                    reference,
                    depth=depth,
                    parent_index=parent_index,
                    ancestors=ancestors,
                    attrs=attrs,
                    raw_actions=raw_actions,
                    actions=actions,
                    raw_labels=raw_labels,
                    linked_title=linked_title,
                    role=role,
                    subrole=subrole,
                    name=name,
                    raw_value=raw_value,
                    value=value,
                    secure=secure,
                    settable=settable,
                    index=index,
                )
                elements.append(element)
                references.append(reference)
                identities.append(identity)
                current_parent = index
            truncated |= _enqueue_level(
                sheet_queue,
                queue,
                seen,
                self._attached_sheets(reference) if role in _SHEET_HOST_ROLES else (),
                children,
                (depth + 1 if include else depth, raw_depth + 1, current_parent, (*ancestors, reference)),
                _MAX_VISITED_ELEMENTS - visited,
                from_sheet=from_sheet,
            )
        if sheet_queue or queue or visited >= _MAX_VISITED_ELEMENTS:
            truncated = True
        if app_element is not None and elements:
            elements, references, identities = self._preserve_focus_tree(
                app_element,
                root,
                elements,
                references,
                identities,
                graft=truncated,
            )
        return tuple(elements), tuple(references), tuple(identities), truncated, root_title

    def _preserve_focus_tree(
        self,
        app_element: object,
        root: object,
        elements: list[AccessibilityElement],
        references: list[object],
        identities: list[_MacElementIdentity],
        *,
        graft: bool,
    ) -> tuple[list[AccessibilityElement], list[object], list[_MacElementIdentity]]:
        chain_result = collect_focus_ancestor_chain(
            self._services,
            app_element,
            root,
            set(references),
            max_depth=_MAX_RAW_ACCESSIBILITY_DEPTH,
        )
        if chain_result is None:
            return elements, references, identities
        anchor_ref, missing_chain = chain_result
        try:
            anchor_index = references.index(anchor_ref)
        except ValueError:
            return elements, references, identities

        if not missing_chain or not graft:
            if not missing_chain and not elements[anchor_index].focused:
                elements[anchor_index] = replace(elements[anchor_index], focused=True)
            return elements, references, identities

        pending_nodes: list[tuple[object, tuple[object, ...], int, tuple[Any, ...], bool | None]] = []
        running_ancestors = (*identities[anchor_index].ancestors, anchor_ref)
        current_depth = elements[anchor_index].depth + 1
        for position, ref in enumerate(missing_chain):
            is_leaf = position == len(missing_chain) - 1
            meta = self._read_node_metadata(ref)
            attrs, role, _, _, actions, _, _, name, secure, _, value = meta
            if is_leaf:
                include, settable = True, None
            else:
                include, settable = self._element_inclusion(
                    ref,
                    depth=current_depth,
                    role=role,
                    name=name,
                    value=value,
                    actions=actions,
                    secure=secure,
                    focused=attrs.get("focused") is True,
                    selected=attrs.get("selected") is True,
                    busy=attrs.get("busy") is True,
                    placeholder=None if secure else _bounded_public_label(attrs.get("placeholder")),
                )
            if include:
                pending_nodes.append((ref, running_ancestors, current_depth, meta, settable))
                current_depth += 1
            running_ancestors = (*running_ancestors, ref)

        if not pending_nodes:
            return elements, references, identities

        elements, references, identities, parent_index = evict_tail_for_focus_path(
            elements,
            references,
            identities,
            parent_of=lambda el: el.parent_index,
            reindex=lambda el, new_index, new_parent: replace(el, index=new_index, parent_index=new_parent),
            anchor_index=anchor_index,
            needed_slots=len(pending_nodes),
            max_elements=_MAX_ACCESSIBILITY_ELEMENTS,
        )
        for ref, node_ancestors, node_depth, meta, settable in pending_nodes:
            (
                attrs,
                role,
                subrole,
                raw_actions,
                actions,
                raw_labels,
                linked_title,
                name,
                secure,
                raw_value,
                value,
            ) = meta
            index = len(elements)
            element, identity = self._build_node_snapshot(
                ref,
                depth=node_depth,
                parent_index=parent_index,
                ancestors=node_ancestors,
                attrs=attrs,
                raw_actions=raw_actions,
                actions=actions,
                raw_labels=raw_labels,
                linked_title=linked_title,
                role=role,
                subrole=subrole,
                name=name,
                raw_value=raw_value,
                value=value,
                secure=secure,
                settable=settable,
                index=index,
            )
            elements.append(replace(element, focused=True) if ref == missing_chain[-1] else element)
            references.append(ref)
            identities.append(identity)
            parent_index = index
        return elements, references, identities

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
        focused: bool = False,
        selected: bool = False,
        busy: bool = False,
        placeholder: str | None = None,
    ) -> tuple[bool, bool | None]:
        has_value = value is not None and (not isinstance(value, str) or bool(value.strip()))
        include = (
            depth == 0
            or role not in _CONTAINER_ROLES
            or name is not None
            or has_value
            or focused
            or selected
            or busy
            or placeholder is not None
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
        linked_title: str | None = None,
    ) -> str:
        # Hash full local text: truncation of the public tree must not hide a changed target.
        labels = self._raw_labels(reference) if raw_labels is None else raw_labels
        fetched_actions = self._raw_action_names(reference) if isinstance(raw_actions, _UnsetType) else raw_actions
        content: list[object] = [*labels, raw_value]
        if fetched_actions is not None:
            content.append(json.dumps(sorted(fetched_actions)))
        else:
            content.append(None)
        if linked_title is not None:
            content.append(linked_title)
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
        if len(matches) > 1:
            frontmost_pid = self._frontmost_pid()
            return next((app for app in matches if app.processIdentifier() == frontmost_pid), matches[0])
        return matches[0]

    def _wait_for_running_application(self, app_id: str) -> _RunningApplication:
        for _ in range(_LAUNCH_ATTEMPTS):
            self._require_allowed(app_id)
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
            if isinstance(window_id, bool) or not isinstance(window_id, int) or not 1 <= window_id <= _MAX_WINDOW_ID:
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
    ) -> tuple[DesktopWindowInfo, ...]:
        windows_value = (
            self._copy_attribute(app_element, self._services.kAXWindowsAttribute)
            if isinstance(raw_windows, _UnsetType)
            else raw_windows
        )
        focused_window_id = macos_skylight.ax_window_id(focused) if focused is not None else None
        listed: list[DesktopWindowInfo] = []
        seen_ids: set[int] = set()
        for candidate in _unique_window_candidates(windows_value, focused):
            if len(listed) >= _MAX_LISTED_WINDOWS:
                break
            if self._copy_attribute(candidate, self._services.kAXMinimizedAttribute) is True:
                continue
            candidate_id = macos_skylight.ax_window_id(candidate)
            if candidate_id is None or candidate_id in seen_ids:
                continue
            seen_ids.add(candidate_id)
            is_focused = focused is not None and (
                candidate == focused or (focused_window_id is not None and candidate_id == focused_window_id)
            )
            title = _bounded_public_label(self._copy_attribute(candidate, self._services.kAXTitleAttribute))
            listed.append(DesktopWindowInfo(window_id=candidate_id, title=title, focused=is_focused))
        return tuple(listed)

    def _attached_sheets(self, reference: object) -> tuple[object, ...]:
        sheets_attr = getattr(self._services, "kAXSheetsAttribute", "AXSheets")
        raw_sheets = self._copy_attribute(reference, sheets_attr)
        discovered: list[object] = []
        seen: set[object] = set()
        if isinstance(raw_sheets, Sequence) and not isinstance(raw_sheets, str):
            for sheet in raw_sheets:
                if sheet not in seen:
                    seen.add(sheet)
                    discovered.append(sheet)
        raw_children = self._copy_attribute(reference, self._services.kAXChildrenAttribute)
        if isinstance(raw_children, Sequence) and not isinstance(raw_children, str):
            for child in raw_children:
                if child not in seen and self._copy_attribute(child, self._services.kAXRoleAttribute) == "AXSheet":
                    seen.add(child)
                    discovered.append(child)
        return tuple(discovered)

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

    def _primary_screen_keyboard_guard(self, *, input_posted: bool) -> None:
        require_safe_app_access(PRIMARY_SCREEN_APP_ID, input_posted=input_posted)
        if callable(create_system_wide := getattr(self._services, "AXUIElementCreateSystemWide", None)):
            self._require_nonsecure_keyboard_focus(create_system_wide(), input_posted=input_posted)

    def _require_nonsecure_recipient_focus(self, progress: _KeyboardInputProgress, pid: int) -> None:
        self._require_nonsecure_keyboard_focus(
            self._services.AXUIElementCreateApplication(pid),
            input_posted=progress.started,
        )

    def _require_nonsecure_keyboard_focus(self, focus_root: object, *, input_posted: bool) -> None:
        read = partial(self._keyboard_focus_attribute, input_posted=input_posted)
        focused = read(focus_root, self._services.kAXFocusedUIElementAttribute, optional=True)
        if focused is None:
            return
        role = read(focused, self._services.kAXRoleAttribute, optional=False)
        subrole = read(focused, self._services.kAXSubroleAttribute, optional=True)
        if "AXSecureTextField" in (role, subrole):
            reason = "A secure text field took focus"
            raise self._keyboard_focus_error(reason, input_posted=input_posted)

    def _keyboard_focus_attribute(
        self,
        reference: object,
        attribute: str,
        *,
        optional: bool,
        input_posted: bool,
    ) -> object | None:
        error, value = self._services.AXUIElementCopyAttributeValue(reference, attribute, None)
        if error == self._services.kAXErrorSuccess:
            return value
        if optional:
            if error == getattr(self._services, "kAXErrorNoValue", -25212):
                return None
            if attribute == self._services.kAXSubroleAttribute and error in (
                getattr(self._services, "kAXErrorAttributeUnsupported", -25205),
                getattr(self._services, "kAXErrorNotImplemented", -25208),
            ):
                return None
        reason = f"Could not verify keyboard focus through macOS accessibility ({attribute}, error {error})"
        raise self._keyboard_focus_error(reason, input_posted=input_posted)

    @staticmethod
    def _keyboard_focus_error(reason: str, *, input_posted: bool) -> AccessibilityError:
        if input_posted:
            msg = f"{reason}; input stopped and its outcome may be partial."
            return AccessibilityActionOutcomeUnknownError(msg)
        msg = f"{reason}; no keyboard input was sent."
        return AccessibilityError(msg)

    def _keyboard_input_window_id(self, app_element: object, stored: _StoredMacState) -> int | None:
        """Resolve the target window's own focused or embedded child window ID without leaking sibling host windows."""
        focused = self._copy_attribute(app_element, self._services.kAXFocusedUIElementAttribute)
        if focused is not None:
            focused_window = self._copy_attribute(focused, getattr(self._services, "kAXWindowAttribute", "AXWindow"))
            in_attached_sheet = focused_window is not None and any(
                sheet.element == focused_window for sheet in stored.attached_sheets
            )
            if (
                focused_window == stored.window_reference
                or in_attached_sheet
                or (focused_window is None and stored.allow_xpc_panel)
            ):
                input_window_id = macos_skylight.ax_window_id(focused)
                if input_window_id is not None:
                    return input_window_id
        return self._discover_child_window_id(stored)

    def _child_window_candidates(self, stored: _StoredMacState) -> list[tuple[object, DesktopRect | None]]:
        if len(stored.references) > 1:
            return [(ref, el.bounds) for ref, el in zip(stored.references[1:], stored.public.elements[1:])]
        if stored.window_reference is None:
            return []
        raw_children = self._copy_attribute(stored.window_reference, self._services.kAXChildrenAttribute)
        if not isinstance(raw_children, Sequence) or isinstance(raw_children, str):
            return []
        return [(child, self._element_rect(child)) for child in raw_children]

    def _discover_child_window_id(self, stored: _StoredMacState) -> int | None:
        """Discover and cache one unique embedded child window ID strictly from an XPC-eligible panel's AX tree."""
        base_window_id = stored.window_id
        if not stored.allow_xpc_panel or base_window_id is None or stored.attached_sheets:
            return None
        cached = self._states.get(stored.public.state_id)
        cache_state = cached if cached is not None and cached.window_id == base_window_id else stored
        if not isinstance(cache_state.child_window_id, _UnsetType):
            return cache_state.child_window_id
        child_window_ids: set[int] = set()
        for reference, bounds in self._child_window_candidates(stored):
            if bounds is not None and not rect_inside(bounds, stored.public.window):
                continue
            wid = macos_skylight.ax_window_id(reference)
            if wid is not None and wid != base_window_id:
                child_window_ids.add(wid)
                if len(child_window_ids) > 1:
                    break
        result = next(iter(child_window_ids)) if len(child_window_ids) == 1 else None
        cache_state.child_window_id = result
        return result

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
        if has_attached_sheet or self._copy_attribute(window_element, self._services.kAXRoleAttribute) == "AXSheet":
            return True
        element_pid = self._element_pid(window_element)
        return element_pid is not None and element_pid != app_pid

    def _raw_labels(self, reference: object) -> tuple[object, object, object, object]:
        return (
            self._copy_attribute(reference, self._services.kAXTitleAttribute),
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
        _MacAccessibilityBackend._validate_element_index(stored, element_index)
        if stored.public.elements[element_index].enabled is False:
            msg = f"Accessibility element {element_index} is disabled."
            raise AccessibilityError(msg)

    def _writable_value_target(self, stored: _StoredMacState, element_index: int) -> object:
        reference = self._validate_element_index(stored, element_index)
        self._require_element_enabled(stored, element_index)
        element = stored.public.elements[element_index]
        if _is_secure_role(element.role, element.subrole):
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

    def _verify_value_update(
        self,
        reference: object,
        requested_value: str,
        *,
        is_interrupted: Callable[[], bool] | None,
    ) -> None:
        for _ in range(_VALUE_VERIFICATION_ATTEMPTS):
            check_delivery(is_interrupted, posted=True)
            observed_value = self._copy_attribute(reference, self._services.kAXValueAttribute)
            if observed_value == requested_value:
                return
            time.sleep(_STATE_STABILIZATION_DELAY_SECONDS)
        check_delivery(is_interrupted, posted=True)
        msg = "macOS accepted the accessibility value action but did not expose the requested value; the outcome is unknown."
        raise AccessibilityActionOutcomeUnknownError(msg)

    def _require_allowed(self, app_id: str) -> None:
        require_app_observation_access(app_id, self._allowed_app_ids)


class _ScreenshotOnlyAccessibilityBackend:
    """Portable state binding for explicit primary-screen coordinate fallback."""

    def __init__(self, allowed_app_ids: frozenset[str], screen_size: Callable[[], tuple[int, int]]) -> None:
        self._allowed_app_ids = allowed_app_ids
        self._screen_size = screen_size
        self._state: AccessibilityState | None = None

    def availability(self) -> dict[str, object]:
        """Report that semantic elements are unavailable on this platform."""
        return {"available": False, "backend": "screenshot_only"}

    def list_apps(self) -> list[DesktopApp]:
        """Expose only the explicit primary-screen fallback target."""
        all_apps = _computer_scope_active()
        return [
            DesktopApp(
                app_id,
                "Primary Screen" if app_id == PRIMARY_SCREEN_APP_ID else app_id,
                app_id == PRIMARY_SCREEN_APP_ID,
            )
            for app_id in sorted(self._allowed_app_ids | ({PRIMARY_SCREEN_APP_ID} if all_apps else frozenset()))
            if app_targetable(app_id, self._allowed_app_ids, all_apps=all_apps)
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
        interactive_only: bool = False,
        query: str | None = None,
        root_state_id: str | None = None,
        root_element_index: int | None = None,
        previous_fingerprint: str | None = None,
        wait_budget_ms: int = 0,
        deadline_monotonic: float | None = None,
        replace_state_id: str | None = None,
        bind_display: Callable[[AccessibilityState], AccessibilityState] | None = None,
    ) -> AccessibilityState:
        """Create an empty state bound to the current primary-screen geometry."""
        del include_elements, previous_fingerprint, wait_budget_ms, deadline_monotonic, replace_state_id
        self._require_primary(app_id)
        if window_id is not None:
            msg = "The primary-screen fallback does not support window_id selection."
            raise AccessibilityError(msg)
        if root_state_id is not None or root_element_index is not None:
            msg = "Accessibility elements are unavailable; root_ref cannot be used."
            raise AccessibilityError(msg)
        is_filtered = interactive_only or query is not None
        state = replace(_primary_screen_state(self._screen_size(), state_id=uuid4().hex), filtered=is_filtered)
        self._state = bind_display(state) if bind_display is not None else state
        return self._state

    def prepare_fallback(self, destination: InputDestination) -> AccessibilityCapture:
        """Validate that coordinate fallback still targets the latest screen geometry."""
        return self.prepare_capture(destination.app_id, destination.state_id)

    def verify_screen_recipient(self, state_id: str, recipient: tuple[object, ...]) -> None:
        """Pixels alone cannot verify the keyboard recipient after a yield."""
        del state_id, recipient
        raise os_safety.UserTakeoverError

    def prepare_keyboard(self, destination: InputDestination) -> KeyboardTarget:
        """Validate that keyboard fallback still targets the latest screen geometry."""
        self.prepare_fallback(destination)
        progress = _KeyboardInputProgress()
        return KeyboardTarget(
            lambda: require_safe_app_access(PRIMARY_SCREEN_APP_ID, input_posted=progress.started),
            _progress=progress,
        )

    def prepare_capture(self, app_id: str, state_id: str) -> AccessibilityCapture:
        """Validate that capture still targets the latest screen geometry."""
        self._require_primary(app_id)
        require_safe_app_access(PRIMARY_SCREEN_APP_ID)
        if self._state is None or self._state.state_id != state_id:
            msg = "Desktop state is stale; request get_app_state again before acting."
            raise AccessibilityError(msg)
        if self._state.topology_id is not None:
            return AccessibilityCapture(self._state, None)
        current = _primary_screen_state(self._screen_size(), state_id=state_id)
        if state_fingerprint(current) != state_fingerprint(self._state):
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
        self.prepare_capture(app_id, state_id)
        msg = f"Accessibility elements are unavailable; element index {element_index} cannot be used."
        raise AccessibilityError(msg)

    def reset_ax_enablements(self) -> int:
        """No-op teardown cleanup for screenshot-only backends."""
        return 0

    def click_element(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
        *,
        require_fallback: bool = False,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> ElementActionTarget | None:
        """Reject semantic clicking on a screenshot-only backend."""
        del require_fallback, is_interrupted
        self.element_for_action(app_id, state_id, element_index)
        return None

    def scroll_element(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
        direction: str,
        pages: int | None,
        *,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> ElementActionTarget:
        """Reject semantic scrolling on a screenshot-only backend."""
        del direction, pages, is_interrupted
        return self.element_for_action(app_id, state_id, element_index)

    def scroll_to_visible(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
        *,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Reject AXScrollToVisible on a screenshot-only backend."""
        del is_interrupted
        self.element_for_action(app_id, state_id, element_index)

    def select_text(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
        *,
        text: str | None = None,
        start: int | None = None,
        end: int | None = None,
        allow_value_change: bool = False,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Reject text selection on a screenshot-only backend."""
        del text, start, end, allow_value_change, is_interrupted
        self.element_for_action(app_id, state_id, element_index)

    def prepare_typing(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
        *,
        allow_value_change: bool = False,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> KeyboardTarget:
        """Reject element typing when the platform cannot verify exact AX focus."""
        del state_id, element_index, allow_value_change, is_interrupted
        self._require_primary(app_id)
        msg = "Element-targeted typing requires macOS accessibility."
        raise AccessibilityError(msg)

    def prepare_element_keypress(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
        *,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> KeyboardTarget:
        """Reject element keypress when the platform cannot verify exact AX focus."""
        del state_id, element_index, is_interrupted
        self._require_primary(app_id)
        msg = "Element-targeted keypress requires macOS accessibility."
        raise AccessibilityError(msg)

    def paste_selected_text(
        self,
        app_id: str,
        state_id: str,
        text: str,
        *,
        target: KeyboardTarget,
        is_interrupted: Callable[[], bool] | None,
    ) -> bool:
        """Report no native selected-text insertion on screenshot-only backends."""
        del app_id, state_id, text, target, is_interrupted
        return False

    def perform_menu_shortcut(
        self,
        app_id: str,
        state_id: str,
        keys: Sequence[str],
        *,
        target: KeyboardTarget | None = None,
        is_xpc_panel: bool = False,
    ) -> bool:
        """Report no native menu bar shortcut on screenshot-only backends."""
        del app_id, state_id, keys, target, is_xpc_panel
        return False

    def set_value(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
        value: str,
        *,
        allow_value_change: bool = False,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Reject semantic value changes on a screenshot-only backend."""
        del value, allow_value_change, is_interrupted
        self.element_for_action(app_id, state_id, element_index)

    def perform_action(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
        action: str,
        *,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Reject semantic actions on a screenshot-only backend."""
        del action, is_interrupted
        self.element_for_action(app_id, state_id, element_index)

    def _require_primary(self, app_id: str) -> None:
        require_app_observation_access(app_id, self._allowed_app_ids)
        if app_id != PRIMARY_SCREEN_APP_ID:
            msg = "Semantic application accessibility is currently available only on macOS."
            raise AccessibilityError(msg)


def require_app_observation_access(app_id: str, allowed_app_ids: frozenset[str], *, check_screen: bool = False) -> None:
    """Require live app scope and optionally check screen safety at an observation boundary."""
    if refusal := app_access_refusal(
        app_id,
        allowed_app_ids=allowed_app_ids,
        scope=command_app_scope() or "saved_apps",
        check_screen=check_screen,
    ):
        raise AccessibilityError(refusal)


def require_safe_app_access(app_id: str | None = None, *, input_posted: bool = False) -> None:
    """Enforce OS safety without treating input that may already have landed as unsent."""
    if refusal := app_access_refusal(app_id):
        error_type = AccessibilityActionOutcomeUnknownError if input_posted else AccessibilityError
        raise error_type(refusal)


def require_app_input_access(app_id: str, *, input_posted: bool) -> None:
    """Require the command's live grant and target scope, independently of observation permission."""
    scope = _app_scope.get()
    if scope is not None and scope.input_refusal is not None and (refusal := scope.input_refusal(app_id)):
        error_type = AccessibilityActionOutcomeUnknownError if input_posted else AccessibilityError
        raise error_type(refusal)


def _application_name(application: _RunningApplication, app_id: str) -> str:
    return (
        _bounded_public_label(application.localizedName()) or _bounded_public_label(app_id) or app_id[:_MAX_TEXT_LENGTH]
    )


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


def _open_application_url(workspace: _Workspace, url: object, *, before_open: Callable[[], None]) -> None:
    """Launch one resolved app bundle URL through NSWorkspace without AppleEvents."""
    import AppKit  # noqa: PLC0415

    config = AppKit.NSWorkspaceOpenConfiguration.configuration()  # ty: ignore[missing-attribute]
    config.setActivates_(False)
    config.setHides_(False)
    config.setCreatesNewApplicationInstance_(False)
    done = threading.Event()
    open_error: list[object] = []

    def completion_handler(_running_app: object, error: object) -> None:
        if error is not None:
            open_error.append(error)
        done.set()

    before_open()
    workspace.openApplicationAtURL_configuration_completionHandler_(url, config, completion_handler)
    if not done.wait(timeout=_OPEN_APPLICATION_TIMEOUT_SECONDS) or open_error:
        msg = "Application launch was requested, but its outcome is unknown; request list_apps before retrying."
        raise AccessibilityActionOutcomeUnknownError(msg)


def create_accessibility_backend(
    allowed_app_ids: frozenset[str],
    screen_size: Callable[[], tuple[int, int]],
) -> AccessibilityBackend:
    """Create the native semantic backend or a state-bound pixel fallback."""
    if sys.platform == "darwin":
        try:
            return _MacAccessibilityBackend(allowed_app_ids, screen_size)
        except ImportError:
            return _ScreenshotOnlyAccessibilityBackend(allowed_app_ids, screen_size)
    return _ScreenshotOnlyAccessibilityBackend(allowed_app_ids, screen_size)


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


def _has_interactive_action(actions: tuple[str, ...]) -> bool:
    return any(action not in _PRESENTATION_ONLY_ACTIONS for action in actions)


def _is_interactive_element(element: AccessibilityElement) -> bool:
    return element.settable or _has_interactive_action(element.actions) or element.role in _INTERACTIVE_ROLES


def _element_matches_query(element: AccessibilityElement, query_lower: str) -> bool:
    if any(query_lower in label.lower() for label in (element.role, element.subrole) if label is not None):
        return True
    return any(
        query_lower in os_safety.redact_sensitive_text(candidate).lower()
        if isinstance(candidate, str)
        else candidate is not None and query_lower in str(candidate).lower()
        for candidate in (element.name, element.description, element.placeholder, element.value)
    )


def _subtree_elements(
    elements: tuple[AccessibilityElement, ...],
    root_index: int,
) -> tuple[AccessibilityElement, ...]:
    if not any(element.index == root_index for element in elements):
        msg = "Accessibility root_ref is stale or no longer present; request get_app_state again."
        raise AccessibilityError(msg)
    children_by_parent: dict[int | None, list[int]] = {}
    for element in elements:
        children_by_parent.setdefault(element.parent_index, []).append(element.index)
    included: set[int] = {root_index}
    queue: deque[int] = deque([root_index])
    while queue:
        current = queue.popleft()
        for child_index in children_by_parent.get(current, ()):
            if child_index not in included:
                included.add(child_index)
                queue.append(child_index)
    return tuple(element for element in elements if element.index in included)


def _filter_accessibility_state(
    state: AccessibilityState,
    *,
    interactive_only: bool = False,
    query: str | None = None,
    root_index: int | None = None,
) -> AccessibilityState:
    """Return a filtered public view of ``state`` while preserving original element indices."""
    if not interactive_only and query is None and root_index is None:
        return state
    elements = state.elements
    if root_index is not None:
        elements = _subtree_elements(elements, root_index)
    if interactive_only:
        elements = tuple(element for element in elements if _is_interactive_element(element))
    if query is not None:
        query_lower = query.lower()
        elements = tuple(element for element in elements if _element_matches_query(element, query_lower))
    return replace(state, elements=elements, filtered=True)


def _is_passive_bounds_node(element: AccessibilityElement) -> bool:
    return (
        not element.settable and not _has_interactive_action(element.actions) and element.role in _PASSIVE_BOUNDS_ROLES
    )


def _clamp_normalized(value: int) -> int:
    return max(0, min(1000, value))


def _compact_bounds(bounds: DesktopRect, window: DesktopRect) -> list[int]:
    """Return ``[x, y, w, h]`` normalized to ``0..1000`` relative to ``window``."""
    if window.width <= 0 or window.height <= 0:
        return [0, 0, 0, 0]
    left = _clamp_normalized(round((bounds.x - window.x) * 1000 / window.width))
    top = _clamp_normalized(round((bounds.y - window.y) * 1000 / window.height))
    right = _clamp_normalized(round((bounds.x + bounds.width - window.x) * 1000 / window.width))
    bottom = _clamp_normalized(round((bounds.y + bounds.height - window.y) * 1000 / window.height))
    return [left, top, max(0, right - left), max(0, bottom - top)]


def _raw_element_ref(state_id: str, index: int, *, salt: int = 0) -> str:
    seed = f"{state_id}:{index}" if salt == 0 else f"{state_id}:{index}:{salt}"
    return hashlib.sha256(seed.encode()).hexdigest()[:_ELEMENT_REF_HEX_CHARS]


def _passive_volatile_element(element: AccessibilityElement) -> bool:
    return (
        element.role in _PASSIVE_VOLATILE_ROLES
        and not element.settable
        and not _has_interactive_action(element.actions)
    )


@dataclass(slots=True)
class BoundedBackoff:
    """Adaptive polling schedule bounded by monotonic deadlines and cumulative sleep budget."""

    delays: tuple[float, ...]
    budget_seconds: float
    deadline: float
    slept: float = 0.0
    step: int = 0

    def next_delay(self, now: float, *, hard_deadline: float | None = None) -> float | None:
        """Return the next bounded sleep duration, or ``None`` once any budget or deadline expires."""
        effective_deadline = self.deadline if hard_deadline is None else min(self.deadline, hard_deadline)
        remaining = min(self.budget_seconds - self.slept, effective_deadline - now)
        if remaining <= _DEADLINE_EPSILON_SECONDS:
            return None
        delay = min(self.delays[min(self.step, len(self.delays) - 1)], remaining)
        self.slept += delay
        self.step += 1
        return delay


def _same_window_target(left: _StoredMacState, right: _StoredMacState) -> bool:
    left_pid = None if left.application is None else left.application.processIdentifier()
    right_pid = None if right.application is None else right.application.processIdentifier()
    return (
        left_pid == right_pid
        and left.window_reference == right.window_reference
        and left.window_id == right.window_id
        and _attached_sheet_signature(left.attached_sheets) == _attached_sheet_signature(right.attached_sheets)
    )


def _element_signature(element: AccessibilityElement) -> dict[str, object]:
    """Return the stability-fingerprint structural signature of one element."""
    return {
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
            if element.bounds is not None and (element.role != "AXImage" or element.settable or bool(element.actions))
            else None
        ),
        "actions": element.actions,
        "focused": element.focused,
        "selected": element.selected,
        "busy": element.busy,
        "placeholder": None if _passive_volatile_element(element) else element.placeholder,
    }


def state_fingerprint(state: AccessibilityState) -> str:
    """Return the structural stability fingerprint of an observation, ignoring passive volatile updates."""
    structural = {
        "app_id": state.app_id,
        "window": state.window.to_result(),
        "window_id": state.window_id,
        "window_title": state.window_title,
        "has_attached_sheet": state.has_attached_sheet,
        "elements": [_element_signature(element) for element in state.elements],
        "truncated": state.truncated,
    }
    encoded = json.dumps(structural, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def matches_wait_condition(
    state: AccessibilityState,
    *,
    text: str | None = None,
    role: str | None = None,
    absent: bool = False,
) -> bool:
    """Evaluate whether an accessibility state satisfies a declarative wait condition."""
    if text is None and role is None:
        msg = "wait_for requires at least one of text or role."
        raise ValueError(msg)
    if absent and state.truncated:
        return False
    needle = text.casefold() if text is not None else None
    found = any(_element_matches_wait_condition(element, needle=needle, role=role) for element in state.elements)
    return (not found) if absent else found


def _element_matches_wait_condition(
    element: AccessibilityElement,
    *,
    needle: str | None,
    role: str | None,
) -> bool:
    if role is not None and element.role != role:
        return False
    if needle is None:
        return True
    return any(
        needle in os_safety.redact_sensitive_text(candidate).casefold()
        for candidate in (element.name, element.value)
        if isinstance(candidate, str)
    )


def _enqueue_level(
    sheet_queue: deque[_QueueNode],
    queue: deque[_QueueNode],
    seen: set[object],
    sheets: tuple[object, ...],
    children: tuple[object, ...],
    item_meta: tuple[int, int, int | None, tuple[object, ...]],
    budget: int,
    *,
    from_sheet: bool,
) -> bool:
    if item_meta[0] > _MAX_ACCESSIBILITY_DEPTH or item_meta[1] > _MAX_RAW_ACCESSIBILITY_DEPTH:
        return bool(sheets) or bool(children)
    remaining = budget - len(sheet_queue) - len(queue)
    truncated = (
        _enqueue_children(sheet_queue, seen, sheets, item_meta, remaining, evict_from=queue) if sheets else False
    )
    remaining = budget - len(sheet_queue) - len(queue)
    target, evict_from = (sheet_queue, queue) if from_sheet else (queue, None)
    return truncated | _enqueue_children(target, seen, children, item_meta, remaining, evict_from=evict_from)


def _enqueue_children(
    queue: deque[_QueueNode],
    seen: set[object],
    children: tuple[object, ...],
    item_meta: tuple[int, int, int | None, tuple[object, ...]],
    remaining: int,
    *,
    evict_from: deque[_QueueNode] | None = None,
) -> bool:
    truncated = False
    for child in children:
        if child in seen:
            continue
        if remaining <= 0:
            if not evict_from:
                return True
            evict_from.pop()
            truncated = True
        else:
            remaining -= 1
        seen.add(child)
        queue.append((child, *item_meta))
    return truncated


def _first_public_label(values: tuple[object, ...]) -> str | None:
    for value in values:
        text = _bounded_public_label(value)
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


def _bounded_public_text(text: str) -> str:
    redacted = os_safety.redact_sensitive_text(text)
    if len(redacted) <= _MAX_TEXT_LENGTH:
        return redacted
    # The new end of the clipped string can also form a token boundary.
    return os_safety.redact_sensitive_text(redacted[:_MAX_TEXT_LENGTH])[:_MAX_TEXT_LENGTH]


def _bounded_public_label(value: object) -> str | None:
    text = _stripped_title(value)
    return None if text is None else _bounded_public_text(text)


def _bounded_value(value: object) -> str | int | float | bool | None:
    if isinstance(value, str):
        return _bounded_public_text(value)
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    return None


def _contains_redacted_sensitive_text(raw_value: str) -> bool:
    if os_safety.redact_sensitive_text(raw_value) != raw_value:
        return True
    return _bounded_public_text(raw_value) != raw_value[:_MAX_TEXT_LENGTH]


def _is_secure_role(role: str, subrole: str | None) -> bool:
    return role == "AXSecureTextField" or subrole == "AXSecureTextField"


def _is_clickable_fallback_element(element: AccessibilityElement) -> bool:
    return not _is_secure_role(element.role, element.subrole) and (
        element.role in _CLICKABLE_ROLES or any(action in _PRESS_LIKE_ACTIONS for action in element.actions)
    )


def rect_inside(rect: DesktopRect, container: DesktopRect) -> bool:
    """Return whether non-empty ``rect`` fits completely within ``container``."""
    return (
        rect.width > 0
        and rect.height > 0
        and rect.x >= container.x
        and rect.y >= container.y
        and rect.x + rect.width <= container.x + container.width
        and rect.y + rect.height <= container.y + container.height
    )


def _intersect_rects(a: DesktopRect, b: DesktopRect) -> DesktopRect | None:
    x, y = max(a.x, b.x), max(a.y, b.y)
    width = min(a.x + a.width, b.x + b.width) - x
    height = min(a.y + a.height, b.y + b.height) - y
    return DesktopRect(x, y, width, height) if width > 0 and height > 0 else None


def _scroll_container_rect(current: _StoredMacState, current_index: int) -> DesktopRect:
    for ancestor in reversed(current.identities[current_index].ancestors):
        for sheet in current.attached_sheets:
            if sheet.rect is not None and ancestor == sheet.element:
                return sheet.rect
    return current.public.window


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


def _poll_until(
    predicate: Callable[[], bool],
    *,
    delays: tuple[float, ...],
    timeout_seconds: float,
) -> bool:
    if predicate():
        return True
    backoff = BoundedBackoff(delays=delays, budget_seconds=timeout_seconds, deadline=time.monotonic() + timeout_seconds)
    while (delay := backoff.next_delay(time.monotonic())) is not None:
        time.sleep(delay)
        if predicate():
            return True
    return False


def _expected_menu_shortcut(keys: Sequence[str]) -> tuple[str, int] | None:
    if len(keys) < 2 or "command" not in keys[:-1]:
        return None
    key = keys[-1]
    if len(key) != 1 or not key.isalpha():
        return None
    modifiers = set(keys[:-1])
    if not modifiers <= {"command", "shift"}:
        return None
    return key.upper(), 1 if "shift" in modifiers else 0


__all__ = [
    "MAX_RETAINED_STATES",
    "PRIMARY_SCREEN_APP_ID",
    "STATE_TTL_SECONDS",
    "AccessibilityActionOutcomeUnknownError",
    "AccessibilityBackend",
    "AccessibilityBlockingSheetError",
    "AccessibilityCapture",
    "AccessibilityElement",
    "AccessibilityError",
    "AccessibilityInputRefusedError",
    "AccessibilityMenuShortcutDisabledError",
    "AccessibilityScrollPartialError",
    "AccessibilityState",
    "AccessibilityWindowChangedError",
    "AttachedSheetCapture",
    "BoundedBackoff",
    "DesktopApp",
    "DesktopAppScope",
    "DesktopRect",
    "DesktopWindowInfo",
    "EditorValueSample",
    "ElementActionTarget",
    "InputDestination",
    "KeyboardTarget",
    "app_access_refusal",
    "app_targetable",
    "check_delivery",
    "command_app_scope",
    "create_accessibility_backend",
    "desktop_app_scope",
    "matches_wait_condition",
    "rect_inside",
    "require_app_input_access",
    "require_app_observation_access",
    "require_safe_app_access",
    "state_fingerprint",
]
