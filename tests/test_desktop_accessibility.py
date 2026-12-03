"""Tests for portable accessibility state and stale-state safety."""

# ruff: noqa: D102, N802, N815

from __future__ import annotations

import sys
from collections import OrderedDict, UserList
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Callable

from mindroom.desktop.accessibility import (
    MAX_ACCESSIBILITY_ELEMENTS,
    PRIMARY_SCREEN_APP_ID,
    AccessibilityActionOutcomeUnknownError,
    AccessibilityCapture,
    AccessibilityElement,
    AccessibilityError,
    AccessibilityState,
    AccessibilityWindowChangedError,
    AttachedSheetCapture,
    DesktopRect,
    DesktopWindowInfo,
    ElementActionTarget,
    KeyboardTarget,
    MacAccessibilityBackend,
    ScreenshotOnlyAccessibilityBackend,
    _element_signature,
    diff_accessibility_states,
    matches_wait_condition,
    state_fingerprint,
)
from mindroom.desktop.os_safety import UserInterruptedError
from mindroom.desktop.provider import PyAutoGuiDesktopProvider


class FakeOpenConfiguration:
    """Minimal NSWorkspaceOpenConfiguration test double."""

    def __init__(self) -> None:
        self.activates: bool | None = None
        self.hides: bool | None = None
        self.creates_new_instance: bool | None = None

    @classmethod
    def configuration(cls) -> FakeOpenConfiguration:
        return cls()

    def setActivates_(self, value: bool) -> None:
        self.activates = value

    def setHides_(self, value: bool) -> None:
        self.hides = value

    def setCreatesNewApplicationInstance_(self, value: bool) -> None:
        self.creates_new_instance = value


def _install_fake_appkit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        sys.modules,
        "AppKit",
        SimpleNamespace(NSWorkspaceOpenConfiguration=FakeOpenConfiguration),
    )


class FakeRunningApplication:
    """Small NSRunningApplication-compatible test object."""

    def __init__(
        self,
        pid: int = 42,
        *,
        active: bool = True,
        hidden: bool = False,
        bundle_id: str = "com.example.Editor",
        bundle_url: object | None = "file:///Applications/Editor.app",
        launch_date: object = 1.0,
    ) -> None:
        self.pid = pid
        self.bundle_id = bundle_id
        self.active = active
        self.hidden = hidden
        self.bundle_url = bundle_url
        self.launch_date = launch_date
        self.unhide_calls = 0
        self.activation_hook: Callable[[], None] | None = None
        self.activation_options: list[int] = []
        self.activate_returns = True

    def bundleIdentifier(self) -> str:
        return self.bundle_id

    def localizedName(self) -> str:
        return "Editor"

    def processIdentifier(self) -> int:
        return self.pid

    def launchDate(self) -> object:
        return self.launch_date

    def isActive(self) -> bool:
        return self.active

    def isHidden(self) -> bool:
        return self.hidden

    def unhide(self) -> bool:
        self.unhide_calls += 1
        self.hidden = False
        return True

    def bundleURL(self) -> object | None:
        return self.bundle_url

    def activationPolicy(self) -> int:
        return 0  # Regular: has a Dock icon.

    def activateWithOptions_(self, options: int) -> bool:
        self.activation_options.append(options)
        if self.activation_hook is not None:
            self.activation_hook()
        return self.activate_returns


class FakeWorkspace:
    """Mutable app list and NSWorkspace launch surface for deterministic activation tests."""

    def __init__(self, application: FakeRunningApplication) -> None:
        self.applications = [application]
        self.installed_urls: dict[str, object | None] = {"com.example.Editor": "file:///Applications/Editor.app"}
        self.url_queries: list[str] = []
        self.open_calls: list[tuple[object, FakeOpenConfiguration]] = []
        self.open_hook: Callable[[object, FakeOpenConfiguration, Callable[[object, object], None]], None] | None = None

    def runningApplications(self) -> list[FakeRunningApplication]:
        return self.applications

    def frontmostApplication(self) -> FakeRunningApplication | None:
        return next((app for app in self.applications if app.isActive()), None)

    def URLForApplicationWithBundleIdentifier_(self, bundle_identifier: str) -> object | None:
        self.url_queries.append(bundle_identifier)
        return self.installed_urls.get(bundle_identifier)

    def openApplicationAtURL_configuration_completionHandler_(
        self,
        url: object,
        configuration: FakeOpenConfiguration,
        completion_handler: Callable[[object, object], None],
    ) -> None:
        self.open_calls.append((url, configuration))
        if self.open_hook is not None:
            self.open_hook(url, configuration, completion_handler)
            return
        completion_handler(None, None)


class FakeMacServices:
    """Small AXUIElement surface for deterministic tree and pinning tests."""

    kAXErrorSuccess = 0
    kAXFocusedWindowAttribute = "focused_window"
    kAXFocusedAttribute = "focused"
    kAXFocusedUIElementAttribute = "focused_element"
    kAXFrontmostAttribute = "frontmost"
    kAXWindowsAttribute = "windows"
    kAXMinimizedAttribute = "minimized"
    kAXPositionAttribute = "position"
    kAXSizeAttribute = "size"
    kAXRoleAttribute = "role"
    kAXSubroleAttribute = "subrole"
    kAXTitleAttribute = "title"
    kAXDescriptionAttribute = "description"
    kAXHelpAttribute = "help"
    kAXIdentifierAttribute = "identifier"
    kAXValueAttribute = "value"
    kAXEnabledAttribute = "enabled"
    kAXChildrenAttribute = "children"
    kAXSheetsAttribute = "sheets"
    kAXValueCGPointType = "point"
    kAXValueCGSizeType = "size_value"
    kAXPressAction = "AXPress"

    def __init__(self) -> None:
        self.window = "window-1"
        self.windows: list[object] | None = None
        self.focused_element = None
        self.collection_count = 0
        self.collection_hook: Callable[[int], None] | None = None
        self.attributes: dict[object, dict[str, object]] = {
            "window-1": {
                "role": "AXWindow",
                "title": "Editor",
                "position": SimpleNamespace(x=10, y=20),
                "size": SimpleNamespace(width=800, height=600),
                "children": UserList(["button", "password"]),
            },
            "window-2": {
                "role": "AXWindow",
                "title": "Editor",
                "position": SimpleNamespace(x=10, y=20),
                "size": SimpleNamespace(width=800, height=600),
                "children": UserList(["button", "password"]),
            },
            "button": {
                "role": "AXButton",
                "title": "Save",
                "value": "draft",
                "enabled": True,
            },
            "password": {
                "role": "AXTextField",
                "subrole": "AXSecureTextField",
                "title": "Password",
                "value": "must-not-leave-machine",
                "enabled": True,
                "settable": True,
            },
        }
        self.actions = {"button": UserList(["AXPress", "Name:Unsafe\nTarget:0x0"])}
        self.apply_value_updates = True
        self.performed_actions: list[tuple[object, str]] = []
        self.app_attribute_calls: list[tuple[tuple[str, int], str, object]] = []
        self.app_attribute_errors: dict[str, int] = {}
        self.frontmost_calls: list[tuple[str, int]] = []
        self.frontmost_error = 0
        self.frontmost_hook: Callable[[], None] | None = None

    @staticmethod
    def AXIsProcessTrusted() -> bool:
        return True

    @staticmethod
    def AXUIElementCreateApplication(pid: int) -> tuple[str, int]:
        return "app", pid

    def AXUIElementCopyAttributeValue(
        self,
        reference: object,
        attribute: str,
        _unused: object,
    ) -> tuple[int, object | None]:
        if isinstance(reference, tuple) and reference[0] == "app":
            if attribute == self.kAXFocusedWindowAttribute:
                self.collection_count += 1
                if self.collection_hook is not None:
                    self.collection_hook(self.collection_count)
                return 0, self.window
            if attribute == self.kAXWindowsAttribute:
                windows = [self.window] if self.windows is None else self.windows
                return 0, UserList(windows)
            if attribute == self.kAXFocusedUIElementAttribute:
                return 0, self.attributes.get(reference, {}).get(attribute, self.focused_element)
        value = self.attributes.get(reference, {}).get(attribute)
        return (0, value) if value is not None else (-25212, None)

    @staticmethod
    def AXValueGetValue(value: object, _kind: str, _unused: object) -> tuple[bool, object]:
        return True, value

    def AXUIElementCopyActionNames(self, reference: object, _unused: object) -> tuple[int, object]:
        return 0, self.actions.get(reference, UserList())

    def AXUIElementIsAttributeSettable(
        self,
        reference: object,
        attribute: str,
        _unused: object,
    ) -> tuple[int, bool]:
        settable = self.attributes.get(reference, {}).get("settable") is True
        return 0, settable and attribute in {self.kAXValueAttribute, self.kAXFocusedAttribute}

    def AXUIElementPerformAction(self, reference: object, action: str) -> int:
        self.performed_actions.append((reference, action))
        return 0

    def AXUIElementSetAttributeValue(self, reference: object, attribute: str, value: object) -> int:
        if isinstance(reference, tuple) and reference[0] == "app":
            self.app_attribute_calls.append((reference, attribute, value))
            if attribute == self.kAXFrontmostAttribute:
                self.frontmost_calls.append(reference)
                if self.frontmost_hook is not None:
                    self.frontmost_hook()
                return self.frontmost_error
            return self.app_attribute_errors.get(attribute, 0)
        if self.apply_value_updates:
            self.attributes[reference][attribute] = value
            if attribute == self.kAXFocusedAttribute and value is True:
                self.focused_element = reference
        return 0


def _fake_mac_backend() -> tuple[MacAccessibilityBackend, FakeMacServices, FakeWorkspace]:
    application = FakeRunningApplication()
    services = FakeMacServices()
    workspace = FakeWorkspace(application)
    backend = object.__new__(MacAccessibilityBackend)
    backend._allowed_app_ids = frozenset({"com.example.Editor"})
    backend._screen_size = lambda: (1920, 1080)
    backend._services = services
    backend._workspace = workspace
    backend._states = OrderedDict()
    backend._ax_enabled_pids = {}
    return backend, services, workspace


def test_accessibility_state_serializes_bounded_semantic_fields() -> None:
    """The cloud sees stable indexes, hierarchy, actions, and app-window geometry."""
    element = AccessibilityElement(
        index=3,
        depth=2,
        parent_index=1,
        role="AXButton",
        subrole=None,
        name="Save",
        value=None,
        enabled=True,
        settable=False,
        bounds=DesktopRect(10, 20, 30, 40),
        actions=("AXPress",),
    )
    state = AccessibilityState(
        "state-1",
        "com.example.Editor",
        "Editor",
        DesktopRect(0, 0, 800, 600),
        (element,),
        False,
    )

    result = state.to_result()
    element_ref = result["elements"][0].pop("ref")
    assert isinstance(element_ref, str)
    assert len(element_ref) == 8
    assert all(ch in "0123456789abcdef" for ch in element_ref)
    assert element_ref == state.to_result()["elements"][0]["ref"]
    assert element_ref != replace(state, state_id="state-2").to_result()["elements"][0]["ref"]
    assert result == {
        "state_id": "state-1",
        "app": {"id": "com.example.Editor", "name": "Editor"},
        "window": {"x": 0, "y": 0, "width": 800, "height": 600},
        "elements": [
            {
                "index": 3,
                "depth": 2,
                "parent_index": 1,
                "role": "AXButton",
                "name": "Save",
                "bounds": [12, 33, 38, 67],
                "actions": ["AXPress"],
            },
        ],
        "truncated": False,
        "stability": "stable",
    }


def test_accessibility_state_condenses_defaults_bounds_and_disambiguates_refs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default fields and passive bounds are omitted unless requested, bounds normalize 0-1000, and refs never collide."""
    window = DesktopRect(100, 50, 800, 600)
    elements = (
        AccessibilityElement(0, 0, None, "AXWindow", None, "Editor", None, True, False, window, ()),
        AccessibilityElement(
            1,
            1,
            0,
            "AXStaticText",
            None,
            "Ready",
            None,
            True,
            False,
            DesktopRect(180, 110, 80, 60),
            (),
        ),
        AccessibilityElement(
            2,
            1,
            0,
            "AXGroup",
            None,
            "Sidebar",
            None,
            True,
            False,
            DesktopRect(100, 50, 200, 600),
            (),
        ),
        AccessibilityElement(
            3,
            1,
            0,
            "AXButton",
            None,
            "Disabled",
            None,
            False,
            False,
            DesktopRect(60, 50, 120, 60),
            (),
        ),
        AccessibilityElement(
            4,
            1,
            0,
            "AXTextField",
            None,
            "Title",
            "hello",
            True,
            True,
            DesktopRect(500, 350, 100, 30),
            (),
        ),
        AccessibilityElement(
            5,
            1,
            0,
            "AXGroup",
            None,
            "Clickable Card",
            None,
            True,
            False,
            DesktopRect(180, 110, 80, 60),
            ("AXPress",),
        ),
    )
    state = AccessibilityState("state-1", "com.example.Editor", "Editor", window, elements, False)

    condensed = state.to_result()
    by_index = {item["index"]: item for item in condensed["elements"]}
    assert condensed["window"] == {"x": 100, "y": 50, "width": 800, "height": 600}
    assert "bounds" not in by_index[0]
    assert "bounds" not in by_index[1]
    assert "bounds" not in by_index[2]
    assert "enabled" not in by_index[1]
    assert "settable" not in by_index[1]
    assert "actions" not in by_index[1]
    assert by_index[3]["enabled"] is False
    assert by_index[3]["bounds"] == [0, 0, 100, 100]
    assert by_index[4]["settable"] is True
    assert by_index[4]["bounds"] == [500, 500, 125, 50]
    assert by_index[5]["bounds"] == [100, 100, 100, 100]
    assert by_index[5]["actions"] == ["AXPress"]

    with_bounds = state.to_result(include_bounds=True)
    with_bounds_by_index = {item["index"]: item for item in with_bounds["elements"]}
    assert with_bounds_by_index[0]["bounds"] == [0, 0, 1000, 1000]
    assert with_bounds_by_index[1]["bounds"] == [100, 100, 100, 100]
    assert with_bounds_by_index[2]["bounds"] == [0, 0, 250, 1000]

    def colliding_ref(_state_id: str, index: int, *, salt: int = 0) -> str:
        if salt == 0 and index in {0, 1}:
            return "deadbeef"
        return f"{salt:04x}{index:04x}"

    assert state.element_refs() is state.element_refs()
    monkeypatch.setattr("mindroom.desktop.accessibility._raw_element_ref", colliding_ref)
    colliding_state = replace(state)
    refs = colliding_state.element_refs()
    assert len(set(refs.values())) == len(elements)
    assert all(len(ref) == 8 for ref in refs.values())
    assert refs[0] == "deadbeef"
    assert refs[1] != "deadbeef"
    assert colliding_state.element_ref(1) == refs[1]


def test_mac_tree_accepts_native_sequences_and_hides_secure_values() -> None:
    """PyObjC arrays are traversed while unsafe actions and secure values stay local."""
    backend, _, _ = _fake_mac_backend()

    state = backend.get_app_state("com.example.Editor")

    button = next(element for element in state.elements if element.name == "Save")
    password = next(element for element in state.elements if element.name == "Password")
    assert button.actions == ("AXPress",)
    assert password.role == "AXTextField"
    assert password.subrole == "AXSecureTextField"
    assert password.value is None
    assert not password.settable

    with pytest.raises(AccessibilityError, match="Secure text fields"):
        backend.set_value(state.app_id, state.state_id, password.index, "secret")


def test_mac_tree_skips_empty_table_wrappers_but_keeps_descendants() -> None:
    """Presentation-only Finder-style rows and cells cannot consume the bounded tree."""
    backend, services, _ = _fake_mac_backend()
    services.attributes["window-1"]["children"] = UserList(["row"])
    services.attributes["row"] = {"role": "AXRow", "children": UserList(["cell"])}
    services.attributes["cell"] = {"role": "AXCell", "children": UserList(["button"])}
    services.actions["row"] = UserList(["AXShowAlternateUI", "AXShowDefaultUI"])

    state = backend.get_app_state("com.example.Editor")

    assert [element.role for element in state.elements] == ["AXWindow", "AXButton"]
    assert state.elements[1].name == "Save"
    assert state.elements[1].parent_index == 0


def test_mac_tree_uses_visible_rows_for_outline() -> None:
    """Off-screen Finder rows cannot crowd visible file controls out of bounded state."""
    backend, services, _ = _fake_mac_backend()
    services.attributes["window-1"]["children"] = UserList(["outline"])
    services.attributes["outline"] = {
        "role": "AXOutline",
        "children": UserList(["offscreen-row"]),
        "AXVisibleRows": UserList(["visible-row"]),
    }
    services.attributes["offscreen-row"] = {"role": "AXRow", "title": "private.txt"}
    services.attributes["visible-row"] = {"role": "AXRow", "title": "test-note.txt"}

    state = backend.get_app_state("com.example.Editor")

    assert [element.name for element in state.elements if element.role == "AXRow"] == ["test-note.txt"]


def test_mac_truncated_state_skips_costly_stabilization() -> None:
    """A bounded partial tree remains usable without repeatedly walking a very large app."""
    backend, services, _ = _fake_mac_backend()
    children = UserList([f"button-{index}" for index in range(MAX_ACCESSIBILITY_ELEMENTS)])
    services.attributes["window-1"]["children"] = children
    for child in children:
        services.attributes[child] = {"role": "AXButton", "title": child}

    state = backend.get_app_state("com.example.Editor")

    assert state.truncated
    assert state.to_result()["stability"] == "truncated"
    assert len(state.elements) == MAX_ACCESSIBILITY_ELEMENTS
    assert services.collection_count == 1
    target = next(element for element in state.elements if element.name == "button-0")
    services.attributes["button-0"]["title"] = "changed"
    with pytest.raises(AccessibilityError, match="target element changed"):
        backend.click_element(state.app_id, state.state_id, target.index)


def test_mac_state_ignores_non_actionable_image_animation() -> None:
    """Decorative icon jitter cannot prevent an otherwise stable application state."""
    backend, services, _ = _fake_mac_backend()
    services.attributes["window-1"]["children"] = UserList(["image", "button"])
    services.attributes["image"] = {
        "role": "AXImage",
        "title": "trash",
        "position": SimpleNamespace(x=10, y=10),
        "size": SimpleNamespace(width=16, height=16),
    }

    def move_decorative_image(collection_count: int) -> None:
        services.attributes["image"]["position"] = SimpleNamespace(x=10 + collection_count, y=10)

    services.collection_hook = move_decorative_image

    state = backend.get_app_state("com.example.Editor")

    assert next(element for element in state.elements if element.role == "AXImage").name == "trash"
    assert services.collection_count == 2


def test_mac_semantic_action_rejects_disabled_element_before_invocation() -> None:
    """Disabled controls fail safely instead of producing an unknown action outcome."""
    backend, services, _ = _fake_mac_backend()
    services.attributes["button"]["enabled"] = False
    state = backend.get_app_state("com.example.Editor")
    button = next(element for element in state.elements if element.name == "Save")

    with pytest.raises(AccessibilityError, match="disabled"):
        backend.click_element(state.app_id, state.state_id, button.index)


def test_mac_state_waits_for_stable_observations(monkeypatch: pytest.MonkeyPatch) -> None:
    """A one-time asynchronous UI update settles before a state ID is exposed."""
    backend, services, _ = _fake_mac_backend()
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)

    def update_after_initial_matching_observation(collection_count: int) -> None:
        if collection_count == 2:
            services.attributes["button"]["title"] = "Publish"

    services.collection_hook = update_after_initial_matching_observation

    state = backend.get_app_state("com.example.Editor")

    assert next(element for element in state.elements if element.role == "AXButton").name == "Publish"
    assert services.collection_count == 3


def test_mac_semantic_action_rejects_changed_target_value() -> None:
    """Any changed semantic value invalidates the state before an action can run."""
    backend, services, _ = _fake_mac_backend()
    state = backend.get_app_state("com.example.Editor")
    button = next(element for element in state.elements if element.name == "Save")
    services.attributes["button"]["value"] = "published"

    with pytest.raises(AccessibilityError, match="target element changed"):
        backend.click_element(state.app_id, state.state_id, button.index)


def test_mac_semantic_action_allows_unrelated_dynamic_content() -> None:
    """A stable target remains actionable while an unrelated status element updates."""
    backend, services, _ = _fake_mac_backend()
    state = backend.get_app_state("com.example.Editor")
    button = next(element for element in state.elements if element.name == "Save")
    services.attributes["window-1"]["title"] = "Editor — synced"

    backend.click_element(state.app_id, state.state_id, button.index)

    assert services.performed_actions == [("button", "AXPress")]


def test_mac_set_value_focuses_text_field_and_verifies_result() -> None:
    """Writable web-style text fields are focused and must expose the requested value."""
    backend, services, _ = _fake_mac_backend()
    services.attributes["button"].update(role="AXTextField", settable=True)
    state = backend.get_app_state("com.example.Editor")
    field = next(element for element in state.elements if element.name == "Save")

    backend.set_value(state.app_id, state.state_id, field.index, "published")
    with pytest.raises(AccessibilityError, match="target element changed"):
        backend.set_value(state.app_id, state.state_id, field.index, "stale write")

    assert services.performed_actions == [("button", "AXPress")]
    assert services.attributes["button"]["value"] == "published"


def test_mac_set_value_rejects_unconfirmed_os_success(monkeypatch: pytest.MonkeyPatch) -> None:
    """A no-op AX success becomes an unknown outcome instead of a false completion."""
    backend, services, _ = _fake_mac_backend()
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    services.attributes["button"].update(role="AXTextField", settable=True)
    services.apply_value_updates = False
    state = backend.get_app_state("com.example.Editor")
    field = next(element for element in state.elements if element.name == "Save")

    with pytest.raises(AccessibilityActionOutcomeUnknownError, match="did not expose"):
        backend.set_value(state.app_id, state.state_id, field.index, "published")


def test_mac_capture_allows_dynamic_content_without_activating_app(monkeypatch: pytest.MonkeyPatch) -> None:
    """An inactive app window can be captured with its AX window ID without foregrounding."""
    backend, services, workspace = _fake_mac_backend()
    workspace.applications[0].active = False
    monkeypatch.setattr("mindroom.desktop.accessibility.macos_skylight.ax_window_id", lambda _win: 77)
    state = backend.get_app_state("com.example.Editor")
    services.attributes["button"].update(value="published")

    captured = backend.prepare_capture(state.app_id, state.state_id)

    assert captured == AccessibilityCapture(state, 42, window_id=77)
    assert workspace.applications[0].activation_options == []
    assert services.frontmost_calls == []


def test_mac_fallback_rejects_dynamic_content_without_activating_app() -> None:
    """Pixel input still requires exact visual state without raising the app."""
    backend, services, workspace = _fake_mac_backend()
    workspace.applications[0].active = False
    state = backend.get_app_state("com.example.Editor")
    services.attributes["button"].update(value="published")

    with pytest.raises(AccessibilityError, match="state changed"):
        backend.prepare_fallback(state.app_id, state.state_id)
    assert workspace.applications[0].activation_options == []


def test_mac_routine_operations_never_activate_background_app(monkeypatch: pytest.MonkeyPatch) -> None:
    """All capture, semantic, fallback, keyboard, typing, and launch operations stay background-only."""
    backend, services, workspace = _fake_mac_backend()
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    monkeypatch.setattr("mindroom.desktop.accessibility.macos_skylight.ax_window_id", lambda _win: 321)
    application = workspace.applications[0]
    application.active = False
    application.hidden = True
    services.attributes["button"].update(role="AXTextField", settable=True)
    state = backend.get_app_state("com.example.Editor")

    assert backend.prepare_capture(state.app_id, state.state_id) == AccessibilityCapture(state, 42, window_id=321)
    assert backend.prepare_fallback(state.app_id, state.state_id) == AccessibilityCapture(state, 42, window_id=321)
    kb = backend.prepare_keyboard(state.app_id, state.state_id)
    assert isinstance(kb, KeyboardTarget)
    assert (kb.process_id, kb.window_id, kb.window) == (42, 321, state.window)
    kb()
    typing = backend.prepare_typing(state.app_id, state.state_id, 1)
    assert (typing.process_id, typing.window_id, typing.window) == (42, 321, state.window)
    typing()
    action_target = backend.element_for_action(state.app_id, state.state_id, 1)
    assert action_target == ElementActionTarget(
        replace(state.elements[1], focused=True),
        42,
        window_id=321,
        window=state.window,
        input_window_id=321,
    )
    backend.click_element(state.app_id, state.state_id, 1)
    backend.perform_action(state.app_id, state.state_id, 1, "AXPress")
    backend.set_value(state.app_id, state.state_id, 1, "updated")
    backend.launch_app(state.app_id)

    assert application.unhide_calls == 1
    assert application.activation_options == []
    assert services.frontmost_calls == []
    assert workspace.open_calls == []


def test_mac_launches_only_the_exact_allowlisted_bundle_id_in_background(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stopped allowlisted app launches via NSWorkspace openApplication with activates=False."""
    backend, _, workspace = _fake_mac_backend()
    _install_fake_appkit(monkeypatch)
    workspace.applications = []
    launched = FakeRunningApplication(active=False)

    def launch(_url: object, _config: FakeOpenConfiguration, handler: Callable[[object, object], None]) -> None:
        workspace.applications.append(launched)
        handler(launched, None)

    workspace.open_hook = launch

    backend.launch_app("com.example.Editor")

    assert workspace.url_queries == ["com.example.Editor"]
    assert len(workspace.open_calls) == 1
    url, config = workspace.open_calls[0]
    assert url == "file:///Applications/Editor.app"
    assert (config.activates, config.hides, config.creates_new_instance) == (False, False, False)
    assert launched.activation_options == []


def test_mac_launch_rejects_invalid_and_uninstalled_bundle_id_before_request() -> None:
    """Invalid or uninstalled bundle IDs fail definitively before any NSWorkspace launch side effect."""
    backend, _, workspace = _fake_mac_backend()
    backend._allowed_app_ids = frozenset({"invalid_app", "com.example.Missing"})
    workspace.applications = []

    with pytest.raises(AccessibilityError, match="invalid bundle identifier") as exc_info:
        backend.launch_app("invalid_app")
    assert type(exc_info.value) is AccessibilityError

    with pytest.raises(AccessibilityError, match="not installed") as missing_exc:
        backend.launch_app("com.example.Missing")
    assert type(missing_exc.value) is AccessibilityError
    assert workspace.open_calls == []


def test_mac_launch_timeout_and_open_error_have_unknown_outcome(monkeypatch: pytest.MonkeyPatch) -> None:
    """An accepted NSWorkspace launch that never finishes, errors, or never appears reports unknown outcome."""
    backend, _, workspace = _fake_mac_backend()
    _install_fake_appkit(monkeypatch)
    workspace.applications = []
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)

    with pytest.raises(AccessibilityActionOutcomeUnknownError, match="outcome is unknown"):
        backend.launch_app("com.example.Editor")

    monkeypatch.setattr("mindroom.desktop.accessibility._OPEN_APPLICATION_TIMEOUT_SECONDS", 0.01)
    workspace.open_hook = lambda _url, _cfg, _handler: None
    with pytest.raises(AccessibilityActionOutcomeUnknownError, match="outcome is unknown"):
        backend.launch_app("com.example.Editor")

    workspace.open_hook = lambda _url, _cfg, handler: handler(None, RuntimeError("launch services error"))
    with pytest.raises(AccessibilityActionOutcomeUnknownError, match="outcome is unknown"):
        backend.launch_app("com.example.Editor")


def test_mac_chromium_ax_enablement_caches_by_pid_and_launch_date(monkeypatch: pytest.MonkeyPatch) -> None:
    """Native apps skip AXEnhancedUserInterface; Chromium/Electron fall back; transient errors retry."""
    backend, services, workspace = _fake_mac_backend()
    backend._allowed_app_ids = frozenset({"com.example.Editor", "com.google.Chrome", "com.electron.Demo"})
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)

    # (a) Native app returning kAXErrorAttributeUnsupported caches without enabling AXEnhancedUserInterface.
    services.app_attribute_errors["AXManualAccessibility"] = -25205
    backend.get_app_state("com.example.Editor")
    backend.get_app_state("com.example.Editor")
    assert services.app_attribute_calls == [(("app", 42), "AXManualAccessibility", True)]

    # (b) Chromium/Electron apps returning kAXErrorAttributeUnsupported fall back to AXEnhancedUserInterface.
    for app_id, pid in (("com.google.Chrome", 50), ("com.electron.Demo", 51)):
        services.app_attribute_calls.clear()
        workspace.applications = [FakeRunningApplication(bundle_id=app_id, pid=pid, launch_date=1.0)]
        backend.get_app_state(app_id)
        backend.get_app_state(app_id)
        assert services.app_attribute_calls == [
            (("app", pid), "AXManualAccessibility", True),
            (("app", pid), "AXEnhancedUserInterface", True),
        ]

    # (c) Transient error (e.g. kAXErrorCannotComplete) is NOT cached and retries on next call.
    services.app_attribute_calls.clear()
    services.app_attribute_errors["AXManualAccessibility"] = -25204
    workspace.applications = [FakeRunningApplication(pid=42, launch_date=2.0)]
    backend.get_app_state("com.example.Editor")
    assert backend._ax_enabled_pids.get(42) != 2.0
    assert services.app_attribute_calls
    services.app_attribute_calls.clear()
    services.app_attribute_errors.clear()
    backend.get_app_state("com.example.Editor")
    backend.get_app_state("com.example.Editor")
    assert services.app_attribute_calls == [(("app", 42), "AXManualAccessibility", True)]

    # Fake app lacking launchDate still caches safely per PID.
    services.app_attribute_calls.clear()
    app_no_date = SimpleNamespace(
        bundleIdentifier=lambda: "com.example.Editor",
        localizedName=lambda: "Editor",
        processIdentifier=lambda: 99,
        isActive=lambda: False,
        activationPolicy=lambda: 0,
    )
    workspace.applications = [app_no_date]  # type: ignore[list-item]
    backend.get_app_state("com.example.Editor")
    backend.get_app_state("com.example.Editor")
    assert services.app_attribute_calls == [(("app", 99), "AXManualAccessibility", True)]


def test_mac_element_scroll_rejects_bounds_outside_allowed_window() -> None:
    """Element-scoped pixel scrolling cannot land on a different visible application."""
    backend, services, _ = _fake_mac_backend()
    services.attributes["button"].update(
        position=SimpleNamespace(x=1500, y=800),
        size=SimpleNamespace(width=100, height=40),
    )
    state = backend.get_app_state("com.example.Editor")
    button = next(element for element in state.elements if element.name == "Save")

    with pytest.raises(AccessibilityError, match="outside the allowed app window"):
        backend.element_for_action(state.app_id, state.state_id, button.index)


@pytest.mark.parametrize("replacement", ["process", "window"])
def test_mac_state_pins_exact_process_and_window(replacement: str) -> None:
    """A matching bundle ID cannot redirect an old state to another process or window."""
    backend, services, workspace = _fake_mac_backend()
    state = backend.get_app_state("com.example.Editor")
    if replacement == "process":
        workspace.applications = [FakeRunningApplication(pid=99)]
    elif replacement == "window":
        services.window = "window-2"
    with pytest.raises(AccessibilityError, match=r"process changed|window changed"):
        backend.prepare_capture(state.app_id, state.state_id)
    with pytest.raises(AccessibilityError, match="stale"):
        backend.prepare_capture(state.app_id, state.state_id)


@pytest.mark.parametrize("operation", ["click", "capture", "fallback"])
def test_mac_retains_interleaved_observations(operation: str) -> None:
    """A second read cannot revoke an unchanged first observation."""
    backend, services, _ = _fake_mac_backend()
    first = backend.get_app_state("com.example.Editor")
    backend.get_app_state(first.app_id)

    if operation == "click":
        backend.click_element(first.app_id, first.state_id, 1)
        assert services.performed_actions == [("button", "AXPress")]
    elif operation == "capture":
        assert backend.prepare_capture(first.app_id, first.state_id).process_id == 42
    else:
        fallback = backend.prepare_fallback(first.app_id, first.state_id)
        assert (fallback.state.state_id, fallback.process_id) == (first.state_id, 42)


@pytest.mark.parametrize("operation", ["click", "capture", "fallback"])
def test_mac_retained_observation_expires(monkeypatch: pytest.MonkeyPatch, operation: str) -> None:
    """Every action path rejects observations after the monotonic lifetime."""
    backend, services, _ = _fake_mac_backend()
    clock = [10.0]
    monkeypatch.setattr("mindroom.desktop.accessibility.time.monotonic", lambda: clock[0])
    state = backend.get_app_state("com.example.Editor")
    clock[0] = 130.0

    if operation == "click":
        with pytest.raises(AccessibilityError, match="stale"):
            backend.click_element(state.app_id, state.state_id, 1)
    elif operation == "capture":
        with pytest.raises(AccessibilityError, match="stale"):
            backend.prepare_capture(state.app_id, state.state_id)
    else:
        with pytest.raises(AccessibilityError, match="stale"):
            backend.prepare_fallback(state.app_id, state.state_id)
    assert services.performed_actions == []


def test_mac_retained_observations_evict_oldest(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cache pressure revokes the oldest snapshot while preserving newer ones."""
    backend, services, _ = _fake_mac_backend()
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    first = backend.get_app_state("com.example.Editor")
    second = backend.get_app_state(first.app_id)
    for _ in range(127):
        backend.get_app_state(first.app_id)

    with pytest.raises(AccessibilityError, match="stale"):
        backend.click_element(first.app_id, first.state_id, 1)
    backend.click_element(second.app_id, second.state_id, 1)
    assert services.performed_actions == [("button", "AXPress")]


@pytest.mark.parametrize("role", ["AXStaticText", "AXProgressIndicator"])
def test_mac_passive_updates_allow_observation_and_fallback(monkeypatch: pytest.MonkeyPatch, role: str) -> None:
    """Continuously changing passive text must not starve observations or pixel input."""
    backend, services, _ = _fake_mac_backend()
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    services.attributes["window-1"]["children"] = UserList(["button", "status"])
    services.attributes["status"] = {"role": role}

    def update_status(count: int) -> None:
        services.attributes["status"].update(title=f"Progress {count}", value=count)

    services.collection_hook = update_status
    state = backend.get_app_state("com.example.Editor")

    assert state.to_result()["stability"] == "stable"
    assert backend.prepare_fallback(state.app_id, state.state_id).state.state_id == state.state_id


def test_mac_unstable_observation_rejects_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """A changing actionable label remains readable but cannot authorize pixel input."""
    backend, services, _ = _fake_mac_backend()
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    services.collection_hook = lambda count: services.attributes["button"].update(title=f"Save {count}")

    state = backend.get_app_state("com.example.Editor")

    assert state.to_result()["stability"] == "unstable"
    services.collection_hook = None
    with pytest.raises(AccessibilityError, match="stable"):
        backend.prepare_fallback(state.app_id, state.state_id)


def test_mac_semantic_action_rejects_replaced_target() -> None:
    """Identical visible fields cannot authorize a different OS element."""
    backend, services, _ = _fake_mac_backend()
    state = backend.get_app_state("com.example.Editor")

    services.attributes["replacement"] = dict(services.attributes["button"])
    services.actions["replacement"] = services.actions["button"]
    services.attributes["window-1"]["children"] = UserList(["replacement", "password"])
    with pytest.raises(AccessibilityError, match="target element changed"):
        backend.click_element(state.app_id, state.state_id, 1)
    assert services.performed_actions == []


@pytest.mark.parametrize("operation", ["click", "value", "element"])
def test_mac_semantic_target_survives_unrelated_insertion(operation: str) -> None:
    """Index remapping must still select the original OS target without raising."""
    backend, services, _ = _fake_mac_backend()
    services.attributes["button"].update(settable=True)
    state = backend.get_app_state("com.example.Editor")

    services.attributes["status"] = {"role": "AXStaticText", "title": "Synced"}
    services.attributes["window-1"]["children"] = UserList(["status", "button", "password"])
    if operation == "click":
        backend.click_element(state.app_id, state.state_id, 1)
        assert services.performed_actions == [("button", "AXPress")]
    elif operation == "value":
        backend.set_value(state.app_id, state.state_id, 1, "published")
        assert services.attributes["button"]["value"] == "published"
    else:
        target = backend.element_for_action(state.app_id, state.state_id, 1)
        assert (target.element.name, target.process_id, target.window) == ("Save", 42, state.window)


@pytest.mark.parametrize("change", ["title", "value", "geometry", "parent"])
def test_mac_semantic_target_rejects_changed_identity_fields(change: str) -> None:
    """Clipped text and omitted wrappers must not hide a change to the exact target."""
    backend, services, _ = _fake_mac_backend()
    services.attributes["button"].update(title="x" * 160 + "old", value="y" * 160 + "old")
    services.attributes["window-1"]["children"] = UserList(["wrapper"])
    services.attributes["wrapper"] = {"role": "AXGroup", "children": UserList(["button"])}
    state = backend.get_app_state("com.example.Editor")

    if change == "title":
        services.attributes["button"]["title"] = "x" * 160 + "new"
    elif change == "value":
        services.attributes["button"]["value"] = "y" * 160 + "new"
    elif change == "geometry":
        services.attributes["window-1"]["position"] = SimpleNamespace(x=20, y=30)
    else:
        services.attributes["replacement-wrapper"] = dict(services.attributes["wrapper"])
        services.attributes["window-1"]["children"] = UserList(["replacement-wrapper"])

    with pytest.raises(AccessibilityError, match="target element changed"):
        backend.click_element(state.app_id, state.state_id, 1)
    assert services.performed_actions == []


def test_mac_launch_invalidates_all_retained_app_observations() -> None:
    """Launching or foregrounding an app revokes every snapshot for that app."""
    backend, services, _ = _fake_mac_backend()
    first = backend.get_app_state("com.example.Editor")
    second = backend.get_app_state(first.app_id)

    backend.launch_app(first.app_id)

    for state in (first, second):
        with pytest.raises(AccessibilityError, match="stale"):
            backend.click_element(state.app_id, state.state_id, 1)
    assert services.performed_actions == []


class NamedRunningApplication(FakeRunningApplication):
    """A running app with its own bundle identifier."""

    def __init__(self, bundle_id: str, *, policy: int = 0) -> None:
        super().__init__()
        self.bundle_id = bundle_id
        self.policy = policy

    def bundleIdentifier(self) -> str:
        return self.bundle_id

    def localizedName(self) -> str:
        return self.bundle_id

    def activationPolicy(self) -> int:
        return self.policy


def test_all_apps_backend_lists_and_admits_every_running_app_but_mindroom() -> None:
    """Computer scope reaches any app and the primary screen, never MindRoom's own windows, and ends with the flag."""
    backend, _, workspace = _fake_mac_backend()
    workspace.applications = [
        NamedRunningApplication("com.example.Terminal"),
        NamedRunningApplication("chat.mindroom.menubar"),
        NamedRunningApplication("com.example.BackgroundAgent", policy=2),  # Reachable by id, not listed.
    ]

    assert [app.app_id for app in backend.list_apps()] == ["com.example.Editor"]  # Saved apps only.
    with pytest.raises(AccessibilityError, match="allowlist"):
        backend.get_app_state(PRIMARY_SCREEN_APP_ID)
    backend.all_apps = True

    assert [app.to_result() for app in backend.list_apps()] == [
        {"id": "com.example.Editor", "name": "com.example.Editor", "running": False},
        {"id": "com.example.Terminal", "name": "com.example.Terminal", "running": True},
        {"id": PRIMARY_SCREEN_APP_ID, "name": "Primary Screen", "running": True},
    ]
    state = backend.get_app_state(PRIMARY_SCREEN_APP_ID)
    backend._require_allowed("com.example.NotRunning")
    backend._require_allowed("com.example.BackgroundAgent")
    with pytest.raises(AccessibilityError, match="allowlist"):
        backend._require_allowed("chat.mindroom.menubar")
    backend.all_apps = False

    with pytest.raises(AccessibilityError, match="allowlist"):
        backend.prepare_capture(PRIMARY_SCREEN_APP_ID, state.state_id)


def test_screenshot_only_backend_reaches_the_primary_screen_only_while_all_apps_is_set() -> None:
    """Portable pixel mode gains the primary screen, and no semantic app, from computer scope."""
    backend = ScreenshotOnlyAccessibilityBackend(frozenset({"com.example.Editor"}), lambda: (1920, 1080))

    with pytest.raises(AccessibilityError, match="allowlist"):
        backend.get_app_state(PRIMARY_SCREEN_APP_ID)
    backend.all_apps = True

    assert [app.app_id for app in backend.list_apps()] == ["com.example.Editor", PRIMARY_SCREEN_APP_ID]
    assert backend.get_app_state(PRIMARY_SCREEN_APP_ID).app_id == PRIMARY_SCREEN_APP_ID
    with pytest.raises(AccessibilityError, match="only on macOS"):
        backend.get_app_state("com.example.Terminal")


def test_screenshot_only_backend_requires_explicit_primary_screen_allowlist() -> None:
    """Portable pixel mode cannot pretend to provide semantic access to an arbitrary app."""
    backend = ScreenshotOnlyAccessibilityBackend(
        frozenset({PRIMARY_SCREEN_APP_ID, "com.example.Editor"}),
        lambda: (1920, 1080),
    )

    assert [app.to_result() for app in backend.list_apps()] == [
        {"id": "com.example.Editor", "name": "com.example.Editor", "running": False},
        {"id": PRIMARY_SCREEN_APP_ID, "name": "Primary Screen", "running": True},
    ]
    with pytest.raises(AccessibilityError, match="only on macOS"):
        backend.get_app_state("com.example.Editor")
    with pytest.raises(AccessibilityError, match="only on macOS"):
        backend.launch_app("com.example.Editor")
    with pytest.raises(AccessibilityError, match="allowlist"):
        backend.get_app_state("not-allowed")


def test_fallback_state_id_expires_when_replaced() -> None:
    """Each fresh observation invalidates all older pixel coordinates."""
    backend = ScreenshotOnlyAccessibilityBackend(
        frozenset({PRIMARY_SCREEN_APP_ID}),
        lambda: (1920, 1080),
    )
    old = backend.get_app_state(PRIMARY_SCREEN_APP_ID)
    current = backend.get_app_state(PRIMARY_SCREEN_APP_ID)

    with pytest.raises(AccessibilityError, match="stale"):
        backend.prepare_fallback(PRIMARY_SCREEN_APP_ID, old.state_id)
    assert backend.prepare_fallback(PRIMARY_SCREEN_APP_ID, current.state_id) == AccessibilityCapture(current, None)


def test_fallback_state_expires_when_screen_geometry_changes() -> None:
    """Coordinates cannot be reused after monitor or resolution changes."""
    geometry = [(1920, 1080)]
    backend = ScreenshotOnlyAccessibilityBackend(
        frozenset({PRIMARY_SCREEN_APP_ID}),
        lambda: geometry[0],
    )
    state = backend.get_app_state(PRIMARY_SCREEN_APP_ID)
    geometry[0] = (1280, 720)

    with pytest.raises(AccessibilityError, match="geometry changed"):
        backend.prepare_fallback(PRIMARY_SCREEN_APP_ID, state.state_id)


def test_screenshot_only_backend_rejects_semantic_actions() -> None:
    """The agent must consciously choose pixel fallback where elements are unavailable."""
    backend = ScreenshotOnlyAccessibilityBackend(
        frozenset({PRIMARY_SCREEN_APP_ID}),
        lambda: (1920, 1080),
    )
    state = backend.get_app_state(PRIMARY_SCREEN_APP_ID)

    with pytest.raises(AccessibilityError, match="unavailable"):
        backend.click_element(PRIMARY_SCREEN_APP_ID, state.state_id, 0)


def test_element_typing_guard_tracks_exact_focus_after_each_chunk() -> None:
    """Typing can continue after its own value edit, but never after focus moves."""
    backend, services, _ = _fake_mac_backend()
    services.attributes["button"].update(role="AXTextField", settable=True)
    state = backend.get_app_state("com.example.Editor")
    guard = backend.prepare_typing(state.app_id, state.state_id, 1)
    assert services.focused_element == "button"
    services.attributes["button"]["value"] = "typed chunk"
    guard()
    services.focused_element = "password"
    with pytest.raises(AccessibilityActionOutcomeUnknownError, match="focus"):
        guard()


def test_element_typing_rejects_secure_target_before_focus() -> None:
    """Secure field input is denied before focus or keyboard emission."""
    backend, services, _ = _fake_mac_backend()
    state = backend.get_app_state("com.example.Editor")
    with pytest.raises(AccessibilityError, match="Secure"):
        backend.prepare_typing(state.app_id, state.state_id, 2)
    assert services.focused_element is None


def test_element_typing_revalidates_target_after_focus(monkeypatch: pytest.MonkeyPatch) -> None:
    """An AX focus operation cannot replace the originally selected field."""
    backend, services, _ = _fake_mac_backend()
    services.attributes["button"].update(role="AXTextField", settable=True)
    state = backend.get_app_state("com.example.Editor")
    original = services.AXUIElementSetAttributeValue

    def focus_replaces_target(reference: object, attribute: str, value: object) -> int:
        result = original(reference, attribute, value)
        services.attributes["replacement"] = dict(services.attributes["button"])
        services.attributes["window-1"]["children"] = ["replacement", "password"]
        return result

    monkeypatch.setattr(services, "AXUIElementSetAttributeValue", focus_replaces_target)
    with pytest.raises(AccessibilityActionOutcomeUnknownError):
        backend.prepare_typing(state.app_id, state.state_id, 1)


@pytest.mark.parametrize("change", ["identifier", "title", "value", "reference", "ancestor", "actions"])
def test_fallback_rejects_hidden_actionable_identity_changes(change: str) -> None:
    """Coordinate/key fallback must reject target changes hidden by the public tree."""
    backend, services, _ = _fake_mac_backend()
    services.attributes["button"].update(identifier="record-A", title="x" * 160 + "old", value="y" * 160 + "old")
    services.attributes["wrapper"] = {"role": "AXGroup", "children": ["button"]}
    services.attributes["window-1"]["children"] = ["wrapper"]
    services.actions["button"] = [*(f"AXAction{index}" for index in range(8)), "AXZOld"]
    state = backend.get_app_state("com.example.Editor")

    if change == "identifier":
        services.attributes["button"]["identifier"] = "record-B"
    elif change == "title":
        services.attributes["button"]["title"] = "x" * 160 + "new"
    elif change == "value":
        services.attributes["button"]["value"] = "y" * 160 + "new"
    elif change == "reference":
        services.attributes["replacement"] = dict(services.attributes["button"])
        services.actions["replacement"] = services.actions["button"]
        services.attributes["wrapper"]["children"] = ["replacement"]
    elif change == "ancestor":
        services.attributes["replacement-wrapper"] = dict(services.attributes["wrapper"])
        services.attributes["window-1"]["children"] = ["replacement-wrapper"]
    else:
        services.actions["button"][-1] = "AXZNew"

    with pytest.raises(AccessibilityError, match="state changed"):
        backend.prepare_fallback(state.app_id, state.state_id)


def test_untargeted_keyboard_guard_works_in_background_and_tracks_window_validity() -> None:
    """Background keyboard guard does not require foreground activation, but stops if the window drifts mid-typing."""
    backend, services, workspace = _fake_mac_backend()
    workspace.applications[0].active = False
    state = backend.get_app_state("com.example.Editor")
    target = backend.prepare_keyboard(state.app_id, state.state_id)
    assert workspace.applications[0].activation_options == []
    assert target.process_id == 42
    target()
    target.mark_input_started()
    services.attributes["window-1"]["size"] = SimpleNamespace(width=900, height=600)
    with pytest.raises(AccessibilityActionOutcomeUnknownError, match="outcome may be partial"):
        target()


def test_untargeted_keyboard_guard_reports_nothing_typed_when_window_changes_before_any_input() -> None:
    """The first check runs before any key is posted, so its failure is a definite refusal, not an unknown outcome."""
    backend, services, workspace = _fake_mac_backend()
    workspace.applications[0].active = False
    state = backend.get_app_state("com.example.Editor")
    target = backend.prepare_keyboard(state.app_id, state.state_id)
    services.attributes["window-1"]["minimized"] = True
    with pytest.raises(AccessibilityError, match="nothing was typed") as refused:
        target()
    assert type(refused.value) is AccessibilityError


@pytest.mark.parametrize("primary_screen", [False, True])
def test_untargeted_keyboard_rechecks_secure_focus(monkeypatch: pytest.MonkeyPatch, *, primary_screen: bool) -> None:
    """A focus change after target preparation must not let an untargeted shortcut reach a password field."""
    backend, services, _workspace = _fake_mac_backend()
    app_id = PRIMARY_SCREEN_APP_ID if primary_screen else "com.example.Editor"
    if primary_screen:
        backend._allowed_app_ids = frozenset({PRIMARY_SCREEN_APP_ID})
        monkeypatch.setattr("mindroom.desktop.os_safety.find_visible_protected_security_app", lambda: None)
        monkeypatch.setattr(services, "AXUIElementCreateSystemWide", lambda: "system-wide", raising=False)
    state = backend.get_app_state(app_id)
    target = backend.prepare_keyboard(app_id, state.state_id)
    services.focused_element = "password"
    services.attributes["system-wide"] = {services.kAXFocusedUIElementAttribute: "password"}
    if primary_screen:
        services.attributes["password"].update(role="AXSecureTextField", subrole=None)
    with pytest.raises(AccessibilityError, match="no keyboard input was sent"):
        target()


@pytest.mark.parametrize(
    ("attribute", "ax_error"),
    [("focused_element", -25212), ("subrole", -25212), ("subrole", -25205), ("subrole", -25208)],
)
def test_macos_keyboard_allows_missing_optional_focus_attributes(
    monkeypatch: pytest.MonkeyPatch,
    attribute: str,
    ax_error: int,
) -> None:
    """An app without focus or an ordinary text field without a subrole can still receive keys."""
    backend, services, _ = _fake_mac_backend()
    services.focused_element = "field"
    services.attributes["field"] = {"role": "AXTextField"}
    copy_attribute = services.AXUIElementCopyAttributeValue

    def read(ref: object, attr: str, out: object) -> tuple[int, object | None]:
        return (ax_error, None) if attr == attribute else copy_attribute(ref, attr, out)

    monkeypatch.setattr(services, "AXUIElementCopyAttributeValue", read)
    state = backend.get_app_state("com.example.Editor")
    backend.prepare_keyboard(state.app_id, state.state_id)()


@pytest.mark.parametrize(
    ("attribute", "ax_error"),
    [
        ("focused_element", -25204),
        ("focused_element", -25205),
        ("focused_element", -25208),
        ("role", -25204),
        ("role", -25205),
        ("subrole", -25204),
    ],
)
@pytest.mark.parametrize("sent_first_chunk", [False, True], ids=["before-input", "partial-input"])
def test_macos_type_text_fails_closed_on_ax_focus_errors(
    monkeypatch: pytest.MonkeyPatch,
    attribute: str,
    ax_error: int,
    *,
    sent_first_chunk: bool,
) -> None:
    """Only verified key deliveries count toward a partial outcome; AX read errors stop further typing."""
    backend, services, _ = _fake_mac_backend()
    services.focused_element = "field"
    services.attributes["field"] = {"role": "AXTextField"}
    copy_attribute = services.AXUIElementCopyAttributeValue
    posts: list[str] = []

    def read(ref: object, attr: str, out: object) -> tuple[int, object | None]:
        if attr == attribute and ref in {("app", 42), "field"} and (posts or not sent_first_chunk):
            return ax_error, None
        return copy_attribute(ref, attr, out)

    def post_key(
        _pid: int,
        _keycode: int,
        *,
        before_deliver: Callable[[], None],
        unicode_chunk: str,
        **_kw: object,
    ) -> None:
        before_deliver()
        posts.append(unicode_chunk)

    monkeypatch.setattr(services, "AXUIElementCopyAttributeValue", read)
    monkeypatch.setattr("mindroom.desktop.provider.sys.platform", "darwin")
    monkeypatch.setattr("mindroom.desktop.provider._macos_window_id", lambda *_args, **_kw: 101)
    monkeypatch.setattr("mindroom.desktop.macos_input._post_pid_key", post_key)
    provider = object.__new__(PyAutoGuiDesktopProvider)
    provider._accessibility = backend
    state = backend.get_app_state("com.example.Editor")
    error = AccessibilityActionOutcomeUnknownError if sent_first_chunk else AccessibilityError
    message = "outcome may be partial" if sent_first_chunk else "no keyboard input was sent"
    with pytest.raises(error, match=message) as refused:
        provider.type_text(app_id=state.app_id, state_id=state.state_id, text="a" * 32)
    assert type(refused.value) is error
    assert f"error {ax_error}" in str(refused.value)
    assert posts == ["a" * 16] * sent_first_chunk


def test_macos_type_text_reports_partial_if_secure_focus_changes_between_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The provider marks input as started only at first delivery and refuses all later chunks on secure focus."""
    backend, services, _ = _fake_mac_backend()
    monkeypatch.setattr("mindroom.desktop.provider.sys.platform", "darwin")
    monkeypatch.setattr("mindroom.desktop.provider._macos_window_id", lambda *_args, **_kwargs: 101)
    chunks: list[str] = []

    def post_key(
        _pid: int,
        _keycode: int,
        *,
        before_deliver: Callable[[], None],
        unicode_chunk: str,
        **_kw: object,
    ) -> None:
        before_deliver()
        chunks.append(unicode_chunk)
        services.focused_element = "password"

    monkeypatch.setattr("mindroom.desktop.macos_input._post_pid_key", post_key)
    provider = object.__new__(PyAutoGuiDesktopProvider)
    provider._accessibility = backend
    state = backend.get_app_state("com.example.Editor")
    with pytest.raises(AccessibilityActionOutcomeUnknownError, match=r"secure text field took focus.*may be partial"):
        provider.type_text(app_id=state.app_id, state_id=state.state_id, text="a" * 32)
    assert chunks == ["a" * 16]


@pytest.mark.parametrize(
    ("action", "parameters", "allowed_chunks"),
    [
        ("type_text", {"text": "a" * 32}, 0),
        ("type_text", {"text": "a" * 32}, 1),
        ("keypress", {"keys": ["enter"]}, 0),
        ("paste", {"text": "a"}, 0),
    ],
    ids=["typing-blocked", "typing-partial", "keypress-blocked", "paste-blocked"],
)
def test_macos_keyboard_checks_secure_focus_of_xpc_recipient(
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    parameters: dict[str, object],
    allowed_chunks: int,
) -> None:
    """Check the actual XPC recipient at delivery, even when the host still has non-secure focus."""
    backend, services, _ = _fake_mac_backend()
    window_ids = {"window-1": 81440, "button": 81441}
    monkeypatch.setattr("mindroom.desktop.accessibility.macos_skylight.ax_window_id", lambda ref: window_ids.get(ref))
    services.attributes["window-1"]["role"] = "AXSheet"
    services.focused_element = "button"
    state = backend.get_app_state("com.example.Editor")
    assert backend.prepare_keyboard(state.app_id, state.state_id).allow_xpc_panel
    monkeypatch.setattr("mindroom.desktop.provider.sys.platform", "darwin")

    def resolve(pid: int, rect: DesktopRect, *, allow_xpc_panel: bool, **_kw: object) -> tuple[int, int, DesktopRect]:
        assert pid == 42
        assert allow_xpc_panel
        return 778, 81441, rect

    posts: list[str | None] = []

    def post_key(
        pid: int,
        _keycode: int,
        *,
        before_deliver: Callable[[], None],
        unicode_chunk: str | None = None,
        **_kw: object,
    ) -> None:
        assert pid == 778
        if len(posts) == allowed_chunks:
            services.attributes[("app", pid)] = {services.kAXFocusedUIElementAttribute: "password"}
        before_deliver()
        posts.append(unicode_chunk)

    monkeypatch.setattr("mindroom.desktop.provider._macos_input_target", resolve)
    monkeypatch.setattr("mindroom.desktop.macos_input._post_pid_key", post_key)
    monkeypatch.setattr(
        "mindroom.desktop.macos_paste.paste_with_clipboard",
        lambda *, send_paste, **_kw: send_paste(),
    )
    provider = object.__new__(PyAutoGuiDesktopProvider)
    provider._accessibility = backend
    error = AccessibilityActionOutcomeUnknownError if allowed_chunks else AccessibilityError
    message = "outcome may be partial" if allowed_chunks else "no keyboard input was sent"
    with pytest.raises(error, match=message) as refused:
        getattr(provider, action)(app_id=state.app_id, state_id=state.state_id, **parameters)
    assert type(refused.value) is error
    assert posts == ["a" * 16] * allowed_chunks


def test_prepare_keyboard_rejects_app_state_without_window_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    """An app-backed snapshot missing window_reference must fail rather than falling back to primary-screen."""
    backend, _services, _workspace = _fake_mac_backend()
    state = backend.get_app_state("com.example.Editor")
    broken = replace(backend._states[state.state_id], window_reference=None)
    backend._states[state.state_id] = broken
    with pytest.raises(AccessibilityError, match="stale"):
        backend.prepare_keyboard(state.app_id, state.state_id)
    monkeypatch.setattr(backend, "_fresh_state", lambda _app_id, _state_id: broken)
    with pytest.raises(AccessibilityError, match="target window is missing"):
        backend.prepare_keyboard(state.app_id, state.state_id)


def test_primary_screen_keyboard_input_needs_no_app_focus_guard() -> None:
    """The primary-screen target already covers whichever app has keyboard focus."""
    backend = ScreenshotOnlyAccessibilityBackend(frozenset({PRIMARY_SCREEN_APP_ID}), lambda: (1920, 1080))
    state = backend.get_app_state(PRIMARY_SCREEN_APP_ID)
    backend.prepare_keyboard(PRIMARY_SCREEN_APP_ID, state.state_id)()
    with pytest.raises(AccessibilityError, match="stale"):
        backend.prepare_keyboard(PRIMARY_SCREEN_APP_ID, "old-state")


def test_mac_flatten_skips_empty_string_containers_and_keeps_empty_textfields() -> None:
    """Blank Chromium groups and read-only cells are skipped while writable cells, text fields, and descendants stay."""
    backend, services, _ = _fake_mac_backend()
    services.attributes["window-1"]["children"] = UserList(
        ["empty-group", "space-group", "writable-cell", "readonly-cell", "text-field"],
    )
    services.attributes["empty-group"] = {
        "role": "AXGroup",
        "value": "",
        "settable": True,
        "children": UserList(["nested-button"]),
    }
    services.attributes["space-group"] = {
        "role": "AXGroup",
        "value": "   \t\n",
        "children": UserList([]),
    }
    services.attributes["writable-cell"] = {"role": "AXCell", "value": "", "settable": True}
    services.attributes["readonly-cell"] = {"role": "AXCell", "value": "", "settable": False}
    services.attributes["nested-button"] = {"role": "AXButton", "title": "Nested"}
    services.attributes["text-field"] = {"role": "AXTextField", "value": ""}

    settable_calls: dict[object, int] = {}
    orig_settable = services.AXUIElementIsAttributeSettable

    def counting_settable(reference: object, attribute: str, unused: object) -> tuple[int, bool]:
        settable_calls[reference] = settable_calls.get(reference, 0) + 1
        return orig_settable(reference, attribute, unused)

    services.AXUIElementIsAttributeSettable = counting_settable  # type: ignore[method-assign]

    stored = backend._collect_app_state("com.example.Editor", state_id="s1")

    roles_and_names = [(el.role, el.name, el.value, el.settable, el.parent_index) for el in stored.public.elements]
    assert roles_and_names == [
        ("AXWindow", "Editor", None, False, None),
        ("AXCell", None, "", True, 0),
        ("AXTextField", None, "", False, 0),
        ("AXButton", "Nested", None, False, 0),
    ]
    assert settable_calls["writable-cell"] == 1
    nested_idx = next(el.index for el in stored.public.elements if el.name == "Nested")
    assert stored.identities[nested_idx].ancestors == ("window-1", "empty-group")


def test_mac_flatten_avoids_duplicate_label_and_action_ipcs() -> None:
    """Flattening fetches each label attribute and action list at most once per node."""
    backend, services, _ = _fake_mac_backend()
    attr_calls: dict[tuple[object, str], int] = {}
    action_calls: dict[object, int] = {}
    orig_attr = services.AXUIElementCopyAttributeValue
    orig_actions = services.AXUIElementCopyActionNames

    def counting_attr(reference: object, attribute: str, unused: object) -> tuple[int, object | None]:
        attr_calls[(reference, attribute)] = attr_calls.get((reference, attribute), 0) + 1
        return orig_attr(reference, attribute, unused)

    def counting_actions(reference: object, unused: object) -> tuple[int, object]:
        action_calls[reference] = action_calls.get(reference, 0) + 1
        return orig_actions(reference, unused)

    services.app_attribute_errors["AXManualAccessibility"] = -25205
    services.AXUIElementCopyAttributeValue = counting_attr  # type: ignore[method-assign]
    services.AXUIElementCopyActionNames = counting_actions  # type: ignore[method-assign]

    stored = backend._collect_app_state("com.example.Editor", state_id="s1")

    for ref in ("window-1", "button"):
        assert action_calls[ref] == 1
        for attr in ("title", "description", "help", "identifier"):
            assert attr_calls[(ref, attr)] == 1
    button_idx = next(el.index for el in stored.public.elements if el.name == "Save")
    assert stored.identities[button_idx].content_fingerprint == backend._element_content_fingerprint("button", "draft")


def test_mac_flatten_caps_queued_children_bounds_app_name_and_formats_refs() -> None:
    """Excess children are capped to the remaining visit budget, app_name is bounded, and refs are 8 hex chars."""
    backend, services, workspace = _fake_mac_backend()
    workspace.applications[0].localizedName = lambda: "X" * 300  # type: ignore[method-assign]
    services.attributes["window-1"]["children"] = UserList([f"child-{i}" for i in range(2_100)])
    for i in range(2_100):
        services.attributes[f"child-{i}"] = {"role": "AXGroup", "value": ""}

    stored = backend._collect_app_state("com.example.Editor", state_id="s1")

    assert stored.public.truncated is True
    assert len(stored.public.app_name) == 160
    ref = stored.public.element_ref(0)
    assert len(ref) == 8
    assert all(ch in "0123456789abcdef" for ch in ref)
    without_elements = stored.public.to_result(include_elements=False)
    assert "elements" not in without_elements
    assert without_elements["state_id"] == "s1"


def test_mac_prepare_capture_revalidates_window_without_walking_ax_tree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """prepare_capture revalidates window identity and geometry without calling _flatten_tree."""
    backend, services, _ = _fake_mac_backend()
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    state = backend.get_app_state("com.example.Editor")

    flatten_calls = 0
    orig_flatten = backend._flatten_tree

    def spy_flatten(root: object) -> object:
        nonlocal flatten_calls
        flatten_calls += 1
        return orig_flatten(root)

    monkeypatch.setattr(backend, "_flatten_tree", spy_flatten)
    capture = backend.prepare_capture("com.example.Editor", state.state_id)
    assert capture == AccessibilityCapture(state, 42)
    assert flatten_calls == 0

    # Window geometry change is caught and invalidates the retained state.
    services.attributes["window-1"]["size"] = SimpleNamespace(width=900, height=600)
    with pytest.raises(AccessibilityError, match="window geometry changed"):
        backend.prepare_capture("com.example.Editor", state.state_id)
    assert state.state_id not in backend._states
    assert flatten_calls == 0


def test_mac_flatten_deduplicates_shared_table_cells_on_enqueue() -> None:
    """Shared cell references across table rows and columns do not consume the visit budget or truncate later controls."""
    backend, services, _ = _fake_mac_backend()
    rows = [f"row-{r}" for r in range(16)]
    cols = [f"col-{c}" for c in range(16)]
    services.attributes["window-1"]["children"] = UserList(["table", "footer"])
    services.attributes["table"] = {"role": "AXTable", "children": UserList([*rows, *cols])}
    services.attributes["footer"] = {"role": "AXGroup", "children": UserList(["footer-inner"])}
    services.attributes["footer-inner"] = {"role": "AXGroup", "children": UserList(["save-btn"])}
    services.attributes["save-btn"] = {"role": "AXButton", "title": "Save"}
    for r in range(16):
        services.attributes[f"row-{r}"] = {
            "role": "AXRow",
            "children": UserList([f"cell-{r}-{c}" for c in range(16)]),
        }
    for c in range(16):
        services.attributes[f"col-{c}"] = {
            "role": "AXColumn",
            "children": UserList([f"cell-{r}-{c}" for r in range(16)]),
        }
    for r in range(16):
        for c in range(16):
            services.attributes[f"cell-{r}-{c}"] = {"role": "AXCell", "value": ""}

    stored = backend._collect_app_state("com.example.Editor", state_id="s1")

    assert stored.public.truncated is False
    assert [el.name for el in stored.public.elements] == ["Editor", "Save"]


def test_mac_get_app_state_without_elements_skips_tree_walk_and_stabilization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """include_elements=False resolves only the running window without walking AX or sleeping."""
    backend, services, _ = _fake_mac_backend()
    sleeps: list[float] = []
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", sleeps.append)
    monkeypatch.setattr(
        backend,
        "_flatten_tree",
        lambda _root: pytest.fail("_flatten_tree must not run when include_elements=False"),
    )

    state = backend.get_app_state("com.example.Editor", include_elements=False)

    assert state.elements == ()
    assert state.truncated is False
    assert state.stability == "stable"
    assert state.window == DesktopRect(10, 20, 800, 600)
    assert services.collection_count == 1
    assert sleeps == []
    assert backend._states[state.state_id].tree_captured is False
    # Window-bound screenshot capture still works on that state_id.
    capture = backend.prepare_capture(state.app_id, state.state_id)
    assert (capture.state.state_id, capture.process_id) == (state.state_id, 42)


@pytest.mark.parametrize("kind", ["screenshot_only", "truncated", "unstable"])
def test_mac_window_fallback_revalidates_window_without_activating(
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    """Screenshot-backed fallback uses window revalidation without activating and still rejects window drift."""
    backend, services, workspace = _fake_mac_backend()
    workspace.applications[0].active = False
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)

    if kind == "screenshot_only":
        state = backend.get_app_state("com.example.Editor", include_elements=False)
    elif kind == "truncated":
        children = UserList([f"button-{index}" for index in range(MAX_ACCESSIBILITY_ELEMENTS)])
        services.attributes["window-1"]["children"] = children
        for child in children:
            services.attributes[child] = {"role": "AXButton", "title": child}
        state = backend.get_app_state("com.example.Editor")
        assert state.truncated is True
    else:
        services.collection_hook = lambda count: services.attributes["button"].update(title=f"Save {count}")
        state = backend.get_app_state("com.example.Editor")
        assert state.stability == "unstable"
        services.collection_hook = None

    # Without allow_window_fallback, fallback stays strictly rejected.
    with pytest.raises(AccessibilityError, match="stable complete observation"):
        backend.prepare_fallback(state.app_id, state.state_id)
    with pytest.raises(AccessibilityError, match="stable complete observation"):
        backend.prepare_keyboard(state.app_id, state.state_id)

    # With allow_window_fallback=True, dynamic AX content changes do not block fallback or walk the tree.
    services.attributes["button"].update(value="changed")
    monkeypatch.setattr(
        backend,
        "_flatten_tree",
        lambda _root: pytest.fail("window-level fallback must not walk AX"),
    )
    capture = backend.prepare_fallback(state.app_id, state.state_id, allow_window_fallback=True)
    assert (capture.state.state_id, capture.process_id) == (state.state_id, 42)
    guard = backend.prepare_keyboard(state.app_id, state.state_id, allow_window_fallback=True)
    guard()
    assert workspace.applications[0].activation_options == []

    # Window geometry change is caught without activating.
    services.attributes["window-1"]["size"] = SimpleNamespace(width=900, height=600)
    with pytest.raises(AccessibilityError, match="window geometry changed"):
        backend.prepare_fallback(state.app_id, state.state_id, allow_window_fallback=True)

    # Minimized window is rejected cleanly.
    services.attributes["window-1"]["size"] = SimpleNamespace(width=800, height=600)
    fresh = backend.get_app_state("com.example.Editor", include_elements=False)
    services.attributes["window-1"]["minimized"] = True
    with pytest.raises(AccessibilityError, match="minimized"):
        backend.prepare_fallback(fresh.app_id, fresh.state_id, allow_window_fallback=True)
    assert workspace.applications[0].activation_options == []

    # PRIMARY_SCREEN_APP_ID keeps strict screen-size fingerprint checks even with allow_window_fallback=True.
    backend._allowed_app_ids = frozenset({"com.example.Editor", PRIMARY_SCREEN_APP_ID})
    screen_state = backend.get_app_state(PRIMARY_SCREEN_APP_ID)
    backend._screen_size = lambda: (1280, 720)
    with pytest.raises(AccessibilityError, match="Accessibility state changed"):
        backend.prepare_fallback(PRIMARY_SCREEN_APP_ID, screen_state.state_id, allow_window_fallback=True)


def test_mac_flatten_discounts_unnamed_wrappers_up_to_raw_depth_cap() -> None:
    """Unnamed Chromium-style AXGroup wrappers do not burn semantic depth, while raw depth stays hard-capped."""
    backend, services, _ = _fake_mac_backend()

    # 20 unnamed AXGroup wrappers -> button still reached at semantic depth 1 without truncation.
    parent = "window-1"
    for index in range(20):
        node = f"wrapper-{index}"
        services.attributes[parent]["children"] = UserList([node])
        services.attributes[node] = {"role": "AXGroup"}
        parent = node
    services.attributes[parent]["children"] = UserList(["button"])

    state = backend.get_app_state("com.example.Editor")
    assert state.truncated is False
    assert [(el.role, el.depth, el.parent_index) for el in state.elements] == [
        ("AXWindow", 0, None),
        ("AXButton", 1, 0),
    ]

    # 45 unnamed wrappers exceed _MAX_RAW_ACCESSIBILITY_DEPTH (40) -> bounded and marked truncated.
    parent = "window-1"
    for index in range(45):
        node = f"deep-{index}"
        services.attributes[parent]["children"] = UserList([node])
        services.attributes[node] = {"role": "AXGroup"}
        parent = node
    services.attributes[parent]["children"] = UserList(["button"])

    deep_state = backend.get_app_state("com.example.Editor")
    assert deep_state.truncated is True
    assert [el.role for el in deep_state.elements] == ["AXWindow"]

    # Named semantic containers still cap at _MAX_ACCESSIBILITY_DEPTH (12).
    parent = "window-1"
    for index in range(13):
        node = f"named-{index}"
        services.attributes[parent]["children"] = UserList([node])
        services.attributes[node] = {"role": "AXGroup", "title": f"Level {index}"}
        parent = node
    services.attributes[parent]["children"] = UserList(["button"])

    semantic_state = backend.get_app_state("com.example.Editor")
    assert semantic_state.truncated is True
    assert max(el.depth for el in semantic_state.elements) == 12


def test_mac_idle_fast_path_uses_two_walks_and_adaptive_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """Idle reads finish in 2 AX walks (40ms), while active transitions back off 40 -> 80 -> 120 -> 200ms."""
    now = [100.0]
    sleeps: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(round(seconds, 4))
        now[0] += seconds

    monkeypatch.setattr("mindroom.desktop.accessibility.time.monotonic", lambda: now[0])
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", fake_sleep)

    backend, services, _ = _fake_mac_backend()
    idle = backend.get_app_state("com.example.Editor")
    assert idle.stability == "stable"
    assert idle.fingerprint == state_fingerprint(idle)
    assert services.collection_count == 2
    assert sleeps == [0.04]

    sleeps.clear()
    services.collection_count = 0
    services.collection_hook = lambda count: services.attributes["button"].update(title=f"Tick {count}")
    unstable = backend.get_app_state("com.example.Editor")
    assert unstable.stability == "unstable"
    assert sleeps[:4] == [0.04, 0.08, 0.12, 0.2]
    assert round(sum(sleeps), 4) == 1.5


def test_mac_post_action_two_phase_wait_detects_early_delayed_and_window_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Phase 1 exits immediately on change (sync, delayed, or window switch) and settles via Phase 2."""
    now = [10.0]
    sleeps: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(round(seconds, 4))
        now[0] += seconds

    monkeypatch.setattr("mindroom.desktop.accessibility.time.monotonic", lambda: now[0])
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", fake_sleep)

    backend, services, _ = _fake_mac_backend()
    before = backend.get_app_state("com.example.Editor")
    previous_fp = before.fingerprint

    # 1) Immediate sync change on walk 1: zero Phase 1 wait, single 40ms Phase 2 confirmation walk.
    sleeps.clear()
    services.collection_count = 0
    services.attributes["button"]["title"] = "Saved"
    immediate = backend.get_app_state("com.example.Editor", previous_fingerprint=previous_fp, wait_budget_ms=1500)
    assert immediate.stability == "stable"
    assert next(el for el in immediate.elements if el.role == "AXButton").name == "Saved"
    assert services.collection_count == 2
    assert sleeps == [0.04]

    # 2) Delayed dialog opening after ~120ms: Phase 1 catches it on walk 3, exits early, Phase 2 confirms.
    sleeps.clear()
    services.collection_count = 0
    services.attributes["button"]["title"] = "Save"
    services.attributes["dialog"] = {"role": "AXSheet", "title": "Confirm"}

    def open_dialog_later(count: int) -> None:
        if count == 3:
            services.attributes["window-1"]["children"] = UserList(["button", "password", "dialog"])

    services.collection_hook = open_dialog_later
    delayed = backend.get_app_state("com.example.Editor", previous_fingerprint=previous_fp, wait_budget_ms=1500)
    assert delayed.stability == "stable"
    assert any(el.role == "AXSheet" and el.name == "Confirm" for el in delayed.elements)
    assert services.collection_count == 4
    assert sleeps == [0.04, 0.08, 0.04]

    # 3) Window switch during Phase 1 (even with identical tree/bounds): switches cleanly to window-2.
    sleeps.clear()
    services.collection_count = 0
    services.attributes["window-1"]["children"] = UserList(["button", "password"])
    services.attributes["window-2"]["children"] = UserList(["button", "password"])

    def switch_window(count: int) -> None:
        if count == 2:
            services.window = "window-2"

    services.collection_hook = switch_window
    switched = backend.get_app_state("com.example.Editor", previous_fingerprint=previous_fp, wait_budget_ms=450)
    assert switched.stability == "stable"
    assert backend._states[switched.state_id].window_reference == "window-2"
    assert services.collection_count == 3
    assert sleeps == [0.04, 0.04]


def test_mac_post_action_noop_wait_and_passive_volatile_roles_never_stall(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No-op clicks exit cleanly at wait_budget_ms as stable; passive animations neither trigger nor stall."""
    now = [50.0]
    sleeps: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(round(seconds, 4))
        now[0] += seconds

    monkeypatch.setattr("mindroom.desktop.accessibility.time.monotonic", lambda: now[0])
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", fake_sleep)

    backend, services, _ = _fake_mac_backend()
    services.attributes["window-1"]["children"] = UserList(["button", "clock", "spinner"])
    services.attributes["clock"] = {"role": "AXStaticText", "title": "10:00:00"}
    services.attributes["spinner"] = {"role": "AXBusyIndicator", "value": 1}
    before = backend.get_app_state("com.example.Editor")
    previous_fp = before.fingerprint

    sleeps.clear()
    services.collection_count = 0

    def tick_passive(count: int) -> None:
        services.attributes["clock"]["title"] = f"10:00:0{count}"
        services.attributes["spinner"]["value"] = count

    services.collection_hook = tick_passive
    after = backend.get_app_state("com.example.Editor", previous_fingerprint=previous_fp, wait_budget_ms=450)
    assert after.stability == "stable"
    assert round(sum(sleeps), 4) == 0.45


def test_mac_get_app_state_obeys_monotonic_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Polling never sleeps past deadline_monotonic (and skips sleeps entirely when already expired)."""
    now = [200.0]
    sleeps: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(round(seconds, 4))
        now[0] += seconds

    monkeypatch.setattr("mindroom.desktop.accessibility.time.monotonic", lambda: now[0])
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", fake_sleep)

    backend, services, _ = _fake_mac_backend()
    services.collection_hook = lambda count: services.attributes["button"].update(title=f"Step {count}")

    bounded = backend.get_app_state("com.example.Editor", deadline_monotonic=now[0] + 0.15)
    assert bounded.stability == "unstable"
    assert now[0] <= 200.15 + 1e-9
    assert sleeps == [0.04, 0.08, 0.03]

    sleeps.clear()
    services.collection_count = 0
    expired = backend.get_app_state("com.example.Editor", deadline_monotonic=now[0] - 0.01)
    assert expired.stability == "unstable"
    assert sleeps == []
    assert services.collection_count == 1


def test_matches_wait_condition_pure_semantics() -> None:
    """matches_wait_condition evaluates case-insensitive text on name/value, exact role, conjunction, and absent."""
    window = DesktopRect(0, 0, 800, 600)
    state = AccessibilityState(
        state_id="s1",
        app_id="com.example.Editor",
        app_name="Editor",
        window=window,
        elements=(
            AccessibilityElement(0, 0, None, "AXWindow", None, "Editor", None, True, False, window, ()),
            AccessibilityElement(1, 1, 0, "AXButton", None, "Save Changes", None, True, False, None, ("AXPress",)),
            AccessibilityElement(2, 1, 0, "AXTextField", None, "Title", "Quarterly Report", True, True, None, ()),
            AccessibilityElement(3, 1, 0, "AXCheckBox", None, "Auto-save", False, True, True, None, ("AXPress",)),
            AccessibilityElement(4, 1, 0, "AXProgressIndicator", None, None, 50, True, False, None, ()),
        ),
        truncated=False,
    )

    assert matches_wait_condition(state, text="save changes") is True
    assert matches_wait_condition(state, text="QUARTERLY") is True
    assert matches_wait_condition(state, text="false") is False  # non-string bool value is not substring-matched
    assert matches_wait_condition(state, text="50") is False  # non-string int value is not substring-matched
    assert matches_wait_condition(state, role="AXProgressIndicator") is True
    assert matches_wait_condition(state, role="AXSheet") is False
    assert matches_wait_condition(state, text="Save", role="AXButton") is True
    assert matches_wait_condition(state, text="Quarterly", role="AXButton") is False  # must match same element
    assert matches_wait_condition(state, role="AXProgressIndicator", absent=True) is False
    assert matches_wait_condition(state, role="AXSheet", absent=True) is True
    assert matches_wait_condition(state, text="Loading...", absent=True) is True
    assert matches_wait_condition(state, text="Save", absent=True) is False

    # Truncated trees can still confirm presence in the visible prefix, but can never prove absence.
    truncated = replace(state, truncated=True, stability="truncated")
    assert matches_wait_condition(truncated, text="Save Changes", absent=False) is True
    assert matches_wait_condition(truncated, role="AXSheet", absent=True) is False
    assert matches_wait_condition(truncated, text="Never Present", absent=True) is False

    with pytest.raises(ValueError, match="at least one of text or role"):
        matches_wait_condition(state)


def test_mac_get_app_state_replace_state_id_avoids_evicting_retained_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replacing intermediate poll state_ids keeps the retained state cache from evicting live refs."""
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    backend, _, _ = _fake_mac_backend()
    preserved = [backend.get_app_state("com.example.Editor").state_id for _ in range(127)]
    assert len(backend._states) == 127

    poll_state_id: str | None = None
    for _ in range(10):
        poll_state_id = backend.get_app_state("com.example.Editor", replace_state_id=poll_state_id).state_id

    assert len(backend._states) == 128
    assert all(state_id in backend._states for state_id in preserved)
    assert poll_state_id in backend._states


def test_mac_window_title_exposure_and_fallback_drift_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Window title is exposed, fallback fails closed on tab/title drift, untitled windows stay usable, and semantic actions survive noise."""
    backend, services, _ = _fake_mac_backend()
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    services.attributes["window-1"]["title"] = "GCP Console - Brave"

    state = backend.get_app_state("com.example.Editor", include_elements=False)
    assert state.window_title == "GCP Console - Brave"
    assert state.to_result(include_elements=False)["window_title"] == "GCP Console - Brave"

    # Tab switch keeps PID, window ref, CGWindowID, and rect identical, but changes title -> fail closed!
    services.attributes["window-1"]["title"] = "Inbox - Mail - Brave"
    with pytest.raises(
        AccessibilityWindowChangedError,
        match=r"Accessibility target window title changed; request get_app_state again before acting\.",
    ):
        backend.prepare_fallback(state.app_id, state.state_id, allow_window_fallback=True)
    assert state.state_id not in backend._states

    # Plain screenshot capture allows dynamic titles (timers, unread counts, Terminal) without failing.
    state_cap = backend.get_app_state("com.example.Editor", include_elements=False)
    services.attributes["window-1"]["title"] = "Billing (2) - Brave"
    assert backend.prepare_capture(state_cap.app_id, state_cap.state_id).state == state_cap

    state_kb = backend.get_app_state("com.example.Editor", include_elements=False)
    kb = backend.prepare_keyboard(state_kb.app_id, state_kb.state_id, allow_window_fallback=True)
    services.attributes["window-1"]["title"] = "Other Tab - Brave"
    with pytest.raises(AccessibilityError, match="nothing was typed") as refused:
        kb()
    assert type(refused.value) is AccessibilityError

    # After chunk 1 has been typed, an editor dirty-title suffix does not abort mid-typing.
    services.attributes["window-1"]["title"] = "Draft.txt"
    state_edit = backend.get_app_state("com.example.Editor", include_elements=False)
    kb_edit = backend.prepare_keyboard(state_edit.app_id, state_edit.state_id, allow_window_fallback=True)
    kb_edit()
    kb_edit.mark_input_started()
    services.attributes["window-1"]["title"] = "Draft.txt — Edited"
    kb_edit()

    # Semantic element actions verify exact element identity and do not falsely break on minor window title noise.
    services.attributes["window-1"]["title"] = "Inbox (3) - Mail"
    semantic_state = backend.get_app_state("com.example.Editor")
    save_button = next(el for el in semantic_state.elements if el.name == "Save")
    services.attributes["window-1"]["title"] = "Inbox (4) - Mail"
    backend.click_element(semantic_state.app_id, semantic_state.state_id, save_button.index)
    assert services.performed_actions[-1] == ("button", "AXPress")

    # Untitled windows omit window_title and skip title drift checks.
    services.attributes["window-1"].pop("title", None)
    untitled = backend.get_app_state("com.example.Editor", include_elements=False)
    assert untitled.window_title is None
    assert "window_title" not in untitled.to_result(include_elements=False)
    services.attributes["window-1"]["title"] = "Loaded"
    assert backend.prepare_fallback(untitled.app_id, untitled.state_id, allow_window_fallback=True).state == untitled


def test_mac_attached_sheets_discovered_prioritized_actionable_and_tracked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Attached sheet subtrees are traversed first, deduplicated, actionable, and sheet transitions invalidate stale capture/fallback states."""
    backend, services, _ = _fake_mac_backend()
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    window_ids = {"window-1": 101, "save-sheet": 202}
    monkeypatch.setattr(
        "mindroom.desktop.accessibility.macos_skylight.ax_window_id",
        lambda ref: window_ids.get(ref),
    )

    # Large parent window (>MAX_ACCESSIBILITY_ELEMENTS background buttons) plus attached Save sheet (also listed in children to test dedup).
    bg_buttons = [f"bg-{i}" for i in range(MAX_ACCESSIBILITY_ELEMENTS + 10)]
    for name in bg_buttons:
        services.attributes[name] = {"role": "AXButton", "title": name}
    services.attributes["window-1"]["children"] = UserList(["save-sheet", *bg_buttons])
    services.attributes["window-1"]["sheets"] = UserList(["save-sheet"])
    services.attributes["save-sheet"] = {
        "role": "AXSheet",
        "title": "Save",
        "position": SimpleNamespace(x=10, y=20),
        "size": SimpleNamespace(width=900, height=650),
        "children": UserList(["filename-field", "confirm-save"]),
    }
    services.attributes["filename-field"] = {
        "role": "AXTextField",
        "title": "Save As:",
        "value": "untitled.txt",
        "enabled": True,
        "settable": True,
    }
    services.attributes["confirm-save"] = {
        "role": "AXButton",
        "title": "Confirm Save",
        "enabled": True,
        "position": SimpleNamespace(x=830, y=610),
        "size": SimpleNamespace(width=60, height=30),
    }
    services.actions["confirm-save"] = UserList(["AXPress"])

    state = backend.get_app_state("com.example.Editor")
    assert state.has_attached_sheet is True
    sheet_elements = [el for el in state.elements if el.role == "AXSheet"]
    assert len(sheet_elements) == 1  # Deduplicated across kAXSheetsAttribute and kAXChildrenAttribute.
    confirm_el = next(el for el in state.elements if el.name == "Confirm Save")
    filename_el = next(el for el in state.elements if el.name == "Save As:")

    # Capture reports attached sheet descriptors + XPC panel eligibility; element_for_action accepts sheet controls.
    capture = backend.prepare_capture(state.app_id, state.state_id)
    assert capture.window_id == 101
    assert capture.attached_sheets == (AttachedSheetCapture(window_id=202, rect=DesktopRect(10, 20, 900, 650)),)
    assert capture.allow_xpc_panel is True
    assert backend.element_for_action(state.app_id, state.state_id, confirm_el.index).element.name == "Confirm Save"

    backend.set_value(state.app_id, state.state_id, filename_el.index, "report.pdf")
    assert services.attributes["filename-field"]["value"] == "report.pdf"
    backend.click_element(state.app_id, state.state_id, confirm_el.index)
    assert services.performed_actions[-1] == ("confirm-save", "AXPress")

    # Dismissing the attached sheet invalidates capture/fallback with AccessibilityWindowChangedError.
    services.attributes["window-1"]["sheets"] = UserList([])
    services.attributes["window-1"]["children"] = UserList(bg_buttons)
    with pytest.raises(AccessibilityWindowChangedError, match="window sheet changed"):
        backend.prepare_capture(state.app_id, state.state_id)

    # Plain AXDialog owned by the app PID does NOT enable allow_xpc_panel; out-of-process AX PID does.
    services.attributes["window-1"]["subrole"] = "AXDialog"
    dialog_state = backend.get_app_state("com.example.Editor", include_elements=False)
    dialog_capture = backend.prepare_capture(dialog_state.app_id, dialog_state.state_id)
    assert (dialog_capture.attached_sheets, dialog_capture.allow_xpc_panel) == ((), False)

    services.AXUIElementGetPid = lambda _ref, _unused: (0, 777)
    xpc_state = backend.get_app_state("com.example.Editor", include_elements=False)
    xpc_capture = backend.prepare_capture(xpc_state.app_id, xpc_state.state_id)
    assert (xpc_capture.attached_sheets, xpc_capture.allow_xpc_panel) == ((), True)


def test_mac_multi_window_listing_selection_and_pinning(monkeypatch: pytest.MonkeyPatch) -> None:
    """Multi-window apps expose state.windows when >1 non-minimized window exists, allow window_id selection, and keep states pinned."""
    backend, services, _ = _fake_mac_backend()
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    window_ids = {"window-1": 101, "window-2": 202, "window-3": 303}
    monkeypatch.setattr(
        "mindroom.desktop.accessibility.macos_skylight.ax_window_id",
        lambda ref: window_ids.get(ref),
    )

    services.attributes["window-1"]["title"] = "Main Window"
    services.attributes["window-2"]["title"] = "Preferences"
    services.attributes["window-2"]["position"] = SimpleNamespace(x=100, y=100)
    services.attributes["window-2"]["size"] = SimpleNamespace(width=500, height=400)
    services.attributes["window-2"]["children"] = UserList(["pref-button"])
    services.attributes["pref-button"] = {"role": "AXButton", "title": "Apply", "enabled": True}
    services.actions["pref-button"] = UserList(["AXPress"])
    services.attributes["window-3"] = {
        "role": "AXWindow",
        "title": "Hidden Window",
        "minimized": True,
        "position": SimpleNamespace(x=0, y=0),
        "size": SimpleNamespace(width=400, height=300),
    }

    # Single non-minimized window omits "windows" from serialized result (minimized windows excluded).
    services.window = "window-1"
    services.windows = ["window-1", "window-3"]
    single = backend.get_app_state("com.example.Editor")
    single_result = single.to_result()
    assert single_result["window_id"] == 101
    assert "windows" not in single_result

    # Two non-minimized windows expose compact "windows" list with focused marker.
    services.windows = ["window-1", "window-2", "window-3"]
    multi = backend.get_app_state("com.example.Editor")
    assert multi.windows == (
        DesktopWindowInfo(101, "Main Window", True),
        DesktopWindowInfo(202, "Preferences", False),
    )
    assert multi.to_result()["windows"] == [
        {"window_id": 101, "title": "Main Window", "focused": True},
        {"window_id": 202, "title": "Preferences", "focused": False},
    ]

    # Explicit window_id selects secondary non-minimized window even while window-1 stays focused.
    for include_elements in (False, True):
        pinned = backend.get_app_state("com.example.Editor", include_elements=include_elements, window_id=202)
        assert (pinned.window_id, pinned.window_title, pinned.window) == (
            202,
            "Preferences",
            DesktopRect(100, 100, 500, 400),
        )
        assert backend.prepare_capture(pinned.app_id, pinned.state_id).window_id == 202

    # Pinned state stays targeting window-2 across capture, fallback, keyboard, and semantic actions even if user focuses window-1.
    pinned_state = backend.get_app_state("com.example.Editor", window_id=202)
    apply_button = next(el for el in pinned_state.elements if el.name == "Apply")
    services.window = "window-1"
    assert backend.prepare_capture(pinned_state.app_id, pinned_state.state_id).window_id == 202
    assert backend.prepare_fallback(pinned_state.app_id, pinned_state.state_id).window_id == 202
    kb = backend.prepare_keyboard(pinned_state.app_id, pinned_state.state_id)
    assert kb.window_id == 202
    kb()
    backend.click_element(pinned_state.app_id, pinned_state.state_id, apply_button.index)
    assert services.performed_actions[-1] == ("pref-button", "AXPress")

    # Closing the pinned window fails closed with AccessibilityWindowChangedError.
    services.windows = ["window-1"]
    with pytest.raises(AccessibilityWindowChangedError, match="window changed"):
        backend.prepare_capture(pinned_state.app_id, pinned_state.state_id)

    # Unknown/foreign, minimized, invalid, and primary-screen window_id requests fail closed.
    services.windows = ["window-1", "window-2", "window-3"]
    for bad_id, pattern in ((999, "window_id 999"), (303, "minimized"), (0, "positive integer")):
        with pytest.raises(AccessibilityError, match=pattern):
            backend.get_app_state("com.example.Editor", window_id=bad_id)
    backend._allowed_app_ids = frozenset({"com.example.Editor", PRIMARY_SCREEN_APP_ID})
    for target_backend in (
        backend,
        ScreenshotOnlyAccessibilityBackend(frozenset({PRIMARY_SCREEN_APP_ID}), lambda: (1920, 1080)),
    ):
        with pytest.raises(AccessibilityError, match="does not support window_id"):
            target_backend.get_app_state(PRIMARY_SCREEN_APP_ID, window_id=101)


def test_mac_get_app_state_interactive_only_and_query_filtering(monkeypatch: pytest.MonkeyPatch) -> None:
    """interactive_only keeps clickable no-action rows/cells and preserves full local indices while blocking secrets."""
    backend, services, _ = _fake_mac_backend()
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    services.attributes["window-1"]["children"] = UserList(
        ["status", "card", "list-row", "grid-cell", "button", "password"],
    )
    services.attributes["status"] = {"role": "AXStaticText", "title": "Ready", "description": "Current status"}
    services.attributes["card"] = {
        "role": "AXGroup",
        "title": "Project Card",
        "description": "Open deployment logs",
    }
    services.actions["card"] = UserList(["AXPress"])
    services.attributes["list-row"] = {
        "role": "AXRow",
        "title": "Inbox Thread",
        "enabled": True,
        "position": SimpleNamespace(x=20, y=100),
        "size": SimpleNamespace(width=200, height=32),
    }
    services.attributes["grid-cell"] = {
        "role": "AXCell",
        "title": "Status Cell",
        "enabled": True,
        "position": SimpleNamespace(x=240, y=100),
        "size": SimpleNamespace(width=120, height=32),
    }

    interactive = backend.get_app_state("com.example.Editor", interactive_only=True)
    assert interactive.filtered is True
    assert interactive.to_result()["filtered"] is True
    assert [element.name for element in interactive.elements] == [
        "Project Card",
        "Inbox Thread",
        "Status Cell",
        "Save",
        "Password",
    ]
    # Retained original indices from full window tree (window=0, status=1, card=2, list-row=3, grid-cell=4, button=5, password=6).
    assert [element.index for element in interactive.elements] == [2, 3, 4, 5, 6]
    # Both no-action AXRow and AXCell returned by interactive_only can be center-clicked via click_element.
    assert backend.click_element(interactive.app_id, interactive.state_id, 3) is not None
    assert backend.click_element(interactive.app_id, interactive.state_id, 4) is not None
    backend.click_element(interactive.app_id, interactive.state_id, 5)
    assert services.performed_actions == [("button", "AXPress")]

    # Filtered reads reject untargeted fallback while still allowing screenshot capture.
    assert backend.prepare_capture(interactive.app_id, interactive.state_id).state.state_id == interactive.state_id
    with pytest.raises(AccessibilityError, match="stable complete observation"):
        backend.prepare_fallback(interactive.app_id, interactive.state_id)

    # Case-insensitive query matches description, role, subrole, value, and name, never secure field values.
    by_desc = backend.get_app_state("com.example.Editor", query="DEPLOYMENT")
    assert [element.name for element in by_desc.elements] == ["Project Card"]
    by_value = backend.get_app_state("com.example.Editor", query="DRAFT")
    assert [element.name for element in by_value.elements] == ["Save"]
    by_subrole = backend.get_app_state("com.example.Editor", query="securetextfield")
    assert [element.name for element in by_subrole.elements] == ["Password"]
    secret_query = backend.get_app_state("com.example.Editor", query="must-not-leave-machine")
    assert secret_query.elements == ()


def test_mac_get_app_state_root_ref_scopes_subtree_and_preserves_fresh_indices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """root_ref tracks the native AX node across sibling shifts and keeps fresh indices actionable."""
    backend, services, _ = _fake_mac_backend()
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    services.attributes["window-1"]["children"] = UserList(["toolbar", "sidebar"])
    services.attributes["toolbar"] = {"role": "AXGroup", "title": "Toolbar", "children": UserList(["button"])}
    services.attributes["sidebar"] = {
        "role": "AXGroup",
        "title": "Sidebar",
        "children": UserList(["nav-label", "nav-btn"]),
    }
    services.attributes["nav-label"] = {"role": "AXStaticText", "title": "Channels"}
    services.attributes["nav-btn"] = {"role": "AXButton", "title": "General", "enabled": True}
    services.actions["nav-btn"] = UserList(["AXPress"])

    first = backend.get_app_state("com.example.Editor")
    sidebar = next(el for el in first.elements if el.name == "Sidebar")

    # Insert an unrelated banner before toolbar/sidebar to shift indices in the fresh snapshot.
    services.attributes["banner"] = {"role": "AXStaticText", "title": "Notice"}
    services.attributes["window-1"]["children"] = UserList(["banner", "toolbar", "sidebar"])

    scoped = backend.get_app_state(
        "com.example.Editor",
        root_state_id=first.state_id,
        root_element_index=sidebar.index,
    )
    assert scoped.state_id != first.state_id
    assert scoped.filtered is True
    assert [element.name for element in scoped.elements] == ["Sidebar", "Channels", "General"]
    nav_btn = next(el for el in scoped.elements if el.name == "General")
    assert nav_btn.index > sidebar.index
    backend.click_element(scoped.app_id, scoped.state_id, nav_btn.index)
    assert services.performed_actions == [("nav-btn", "AXPress")]

    # Composition with interactive_only works too.
    scoped_interactive = backend.get_app_state(
        "com.example.Editor",
        root_state_id=first.state_id,
        root_element_index=sidebar.index,
        interactive_only=True,
    )
    assert [element.name for element in scoped_interactive.elements] == ["General"]

    # Removing the referenced subtree fails closed cleanly.
    services.attributes["window-1"]["children"] = UserList(["banner", "toolbar"])
    with pytest.raises(AccessibilityError, match="root_ref is stale"):
        backend.get_app_state(
            "com.example.Editor",
            root_state_id=first.state_id,
            root_element_index=sidebar.index,
        )


@pytest.mark.parametrize(
    ("role", "actions"),
    [
        ("AXButton", ()),
        ("AXLink", ()),
        ("AXMenuItem", ()),
        ("AXTab", ()),
        ("AXCell", ()),
        ("AXRow", ()),
        ("AXGroup", ("AXConfirm",)),
    ],
)
def test_mac_click_element_returns_center_click_fallback_when_axpress_absent(
    monkeypatch: pytest.MonkeyPatch,
    role: str,
    actions: tuple[str, ...],
) -> None:
    """Enabled clickable elements inside the window return a validated fallback target when AXPress is absent."""
    backend, services, _ = _fake_mac_backend()
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    monkeypatch.setattr("mindroom.desktop.macos_skylight.ax_window_id", lambda _ref: 321)
    services.attributes["window-1"]["children"] = UserList(["web-target"])
    services.attributes["web-target"] = {
        "role": role,
        "title": "Submit",
        "enabled": True,
        "position": SimpleNamespace(x=100, y=120),
        "size": SimpleNamespace(width=80, height=40),
    }
    services.actions["web-target"] = UserList(actions)
    state = backend.get_app_state("com.example.Editor")
    target_el = next(el for el in state.elements if el.name == "Submit")

    fallback = backend.click_element(state.app_id, state.state_id, target_el.index)

    assert fallback == ElementActionTarget(
        target_el,
        42,
        window=state.window,
        window_id=321,
        input_window_id=321,
    )
    assert services.performed_actions == []


def test_mac_click_element_handles_pre_action_unsupported_vs_indeterminate_axpress_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only pre-action unsupported AXPress errors fall back; indeterminate errors still raise unknown outcome."""
    backend, services, _ = _fake_mac_backend()
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    monkeypatch.setattr("mindroom.desktop.macos_skylight.ax_window_id", lambda _ref: 321)
    services.attributes["button"].update(
        position=SimpleNamespace(x=100, y=120),
        size=SimpleNamespace(width=80, height=40),
    )
    state = backend.get_app_state("com.example.Editor")
    button = next(el for el in state.elements if el.name == "Save")

    # Successful AXPress returns None without fallback.
    assert backend.click_element(state.app_id, state.state_id, button.index) is None

    # Pre-action kAXErrorActionUnsupported (-25206) and kAXErrorNotImplemented (-25208) return fallback target.
    for code in (-25206, -25208):
        monkeypatch.setattr(services, "AXUIElementPerformAction", lambda _ref, _action, c=code: c)
        fallback = backend.click_element(state.app_id, state.state_id, button.index)
        assert fallback == ElementActionTarget(
            button,
            42,
            window=state.window,
            window_id=321,
            input_window_id=321,
        )

    # Indeterminate AX error (e.g. kAXErrorCannotComplete = -25204) must NOT fall back.
    monkeypatch.setattr(services, "AXUIElementPerformAction", lambda _ref, _action: -25204)
    with pytest.raises(AccessibilityActionOutcomeUnknownError, match="outcome is unknown"):
        backend.click_element(state.app_id, state.state_id, button.index)


def test_mac_click_element_fallback_rejects_disabled_secure_slider_passive_out_of_bounds_and_stale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fallback blocks secure fields, sliders, passive nodes, out-of-bounds, and stale targets while keeping AXPress."""
    backend, services, _ = _fake_mac_backend()
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    services.attributes["window-1"]["children"] = UserList(
        [
            "disabled-btn",
            "password",
            "password-no-press",
            "volume-slider",
            "passive-text",
            "no-bounds-btn",
            "clipped-btn",
            "stale-btn",
        ],
    )
    services.attributes["disabled-btn"] = {
        "role": "AXButton",
        "title": "Disabled",
        "enabled": False,
        "position": SimpleNamespace(x=100, y=100),
        "size": SimpleNamespace(width=60, height=30),
    }
    services.attributes["password"].update(
        position=SimpleNamespace(x=100, y=150),
        size=SimpleNamespace(width=120, height=30),
    )
    services.actions["password"] = UserList(["AXPress"])
    services.attributes["password-no-press"] = {
        "role": "AXTextField",
        "subrole": "AXSecureTextField",
        "title": "Pin",
        "enabled": True,
        "position": SimpleNamespace(x=100, y=185),
        "size": SimpleNamespace(width=120, height=30),
    }
    services.attributes["volume-slider"] = {
        "role": "AXSlider",
        "title": "Volume",
        "enabled": True,
        "position": SimpleNamespace(x=100, y=220),
        "size": SimpleNamespace(width=200, height=20),
    }
    services.actions["volume-slider"] = UserList(["AXIncrement", "AXDecrement"])
    services.attributes["passive-text"] = {
        "role": "AXStaticText",
        "title": "Heading",
        "enabled": True,
        "position": SimpleNamespace(x=100, y=200),
        "size": SimpleNamespace(width=120, height=20),
    }
    services.actions["passive-text"] = UserList(["AXShowAlternateUI"])
    services.attributes["no-bounds-btn"] = {"role": "AXButton", "title": "NoBounds", "enabled": True}
    services.attributes["clipped-btn"] = {
        "role": "AXButton",
        "title": "Clipped",
        "enabled": True,
        "position": SimpleNamespace(x=780, y=100),
        "size": SimpleNamespace(width=80, height=30),
    }
    services.attributes["stale-btn"] = {
        "role": "AXButton",
        "title": "Stale",
        "enabled": True,
        "position": SimpleNamespace(x=100, y=260),
        "size": SimpleNamespace(width=80, height=30),
    }
    state = backend.get_app_state("com.example.Editor")
    by_name = {el.name: el for el in state.elements}

    # AXSecureTextField advertising AXPress still focuses via AXPress (never coordinates).
    assert backend.click_element(state.app_id, state.state_id, by_name["Password"].index) is None
    assert services.performed_actions == [("password", "AXPress")]

    # AXSecureTextField without AXPress (or with unsupported AXPress) is blocked from center-click fallback.
    with pytest.raises(AccessibilityError, match="Secure text fields"):
        backend.click_element(state.app_id, state.state_id, by_name["Pin"].index)
    with pytest.raises(AccessibilityError, match="disabled"):
        backend.click_element(state.app_id, state.state_id, by_name["Disabled"].index)
    with pytest.raises(AccessibilityError, match="does not advertise action"):
        backend.click_element(state.app_id, state.state_id, by_name["Volume"].index)
    with pytest.raises(AccessibilityError, match="does not advertise action"):
        backend.click_element(state.app_id, state.state_id, by_name["Heading"].index)
    with pytest.raises(AccessibilityError, match="no clickable bounds"):
        backend.click_element(state.app_id, state.state_id, by_name["NoBounds"].index)
    with pytest.raises(AccessibilityError, match="no clickable bounds"):
        backend.click_element(state.app_id, state.state_id, by_name["Clipped"].index)

    services.attributes["stale-btn"]["title"] = "Changed"
    with pytest.raises(AccessibilityError, match="target element changed"):
        backend.click_element(state.app_id, state.state_id, by_name["Stale"].index)


_DEFAULT_ELEMENT_BOUNDS = DesktopRect(0, 0, 100, 30)
_DEFAULT_WINDOW_BOUNDS = DesktopRect(0, 0, 800, 600)


def _el(
    index: int,
    *,
    depth: int,
    parent_index: int | None,
    role: str,
    name: str | None = None,
    value: str | float | bool | None = None,
    enabled: bool | None = True,
    settable: bool = False,
    bounds: DesktopRect | None = _DEFAULT_ELEMENT_BOUNDS,
    actions: tuple[str, ...] = (),
) -> AccessibilityElement:
    return AccessibilityElement(
        index=index,
        depth=depth,
        parent_index=parent_index,
        role=role,
        subrole=None,
        name=name,
        value=value,
        enabled=enabled,
        settable=settable,
        bounds=bounds,
        actions=actions,
    )


def _state(
    state_id: str,
    elements: tuple[AccessibilityElement, ...],
    *,
    app_id: str = "com.example.Editor",
    window: DesktopRect = _DEFAULT_WINDOW_BOUNDS,
    truncated: bool = False,
    stability: str = "stable",
) -> AccessibilityState:
    return AccessibilityState(
        state_id=state_id,
        app_id=app_id,
        app_name="Editor",
        window=window,
        elements=elements,
        truncated=truncated,
        stability=stability,  # type: ignore[arg-type]
    )


def test_accessibility_diff_classification_duplicates_moves_and_identical() -> None:
    """Pure diff classifies added/changed/removed/unchanged, duplicate paths in order, moves, and identical states."""
    prev = _state(
        "s1",
        (
            _el(0, depth=0, parent_index=None, role="AXWindow", name="Editor"),
            _el(1, depth=1, parent_index=0, role="AXGroup", name="Toolbar"),
            _el(2, depth=2, parent_index=1, role="AXButton", name="Save", actions=("AXPress",)),
            _el(3, depth=2, parent_index=1, role="AXTextField", name="Search", value="old", settable=True),
            _el(4, depth=1, parent_index=0, role="AXGroup", name="Footer"),
            _el(5, depth=1, parent_index=0, role="AXRow", name=None, value="row-0"),
            _el(6, depth=1, parent_index=0, role="AXRow", name=None, value="row-1"),
            _el(7, depth=1, parent_index=0, role="AXRow", name=None, value="row-2"),
            _el(8, depth=2, parent_index=1, role="AXButton", name="Obsolete", actions=("AXPress",)),
        ),
    )
    curr = _state(
        "s2",
        (
            _el(0, depth=0, parent_index=None, role="AXWindow", name="Editor"),
            _el(1, depth=1, parent_index=0, role="AXGroup", name="Toolbar"),
            _el(2, depth=2, parent_index=1, role="AXTextField", name="Search", value="new", settable=True),
            _el(3, depth=1, parent_index=0, role="AXGroup", name="Footer"),
            # Save moved from Toolbar -> Footer (path changed => removed + added).
            _el(4, depth=2, parent_index=3, role="AXButton", name="Save", actions=("AXPress",)),
            # Duplicate path keys matched pairwise in order: row-0 unchanged, row-1 changed, row-2 removed.
            _el(5, depth=1, parent_index=0, role="AXRow", name=None, value="row-0"),
            _el(6, depth=1, parent_index=0, role="AXRow", name=None, value="row-1-edited"),
            # Brand new element.
            _el(7, depth=2, parent_index=1, role="AXButton", name="Share", actions=("AXPress",)),
        ),
    )

    diff = diff_accessibility_states(prev, curr)
    assert diff.base_state_id == "s1"
    assert [(el.role, el.name) for el in diff.added] == [("AXButton", "Save"), ("AXButton", "Share")]
    assert [(el.role, el.name, el.value) for el in diff.changed] == [
        ("AXTextField", "Search", "new"),
        ("AXRow", None, "row-1-edited"),
    ]
    assert [(el.role, el.name) for el in diff.removed] == [
        ("AXButton", "Save"),
        ("AXRow", None),
        ("AXButton", "Obsolete"),
    ]
    assert diff.unchanged_count == 4

    serialized = curr.to_result(previous=prev)
    assert serialized["state_id"] == "s2"
    assert serialized["diff"] == {
        "base_state_id": "s1",
        "added": 2,
        "changed": 2,
        "removed": 3,
        "unchanged": 4,
    }
    assert serialized["removed"] == [
        {
            "role": "AXButton",
            "name": "Save",
            "path": [["AXWindow", "Editor"], ["AXGroup", "Toolbar"], ["AXButton", "Save"]],
        },
        {
            "role": "AXRow",
            "path": [["AXWindow", "Editor"], ["AXRow", None]],
        },
        {
            "role": "AXButton",
            "name": "Obsolete",
            "path": [["AXWindow", "Editor"], ["AXGroup", "Toolbar"], ["AXButton", "Obsolete"]],
        },
    ]
    assert all("ref" not in item and "index" not in item for item in serialized["removed"])  # type: ignore[union-attr]
    elements = serialized["elements"]
    assert isinstance(elements, list)
    assert [el["ref"] for el in elements] == [curr.element_ref(i) for i in (2, 4, 6, 7)]
    for el in elements:
        assert "index" not in el
        assert "parent_index" not in el
    assert elements[0]["path"] == [["AXWindow", "Editor"], ["AXGroup", "Toolbar"]]
    assert elements[1]["path"] == [["AXWindow", "Editor"], ["AXGroup", "Footer"]]

    # Identical trees yield empty elements/removed and full unchanged count.
    same = replace(prev, state_id="s-same")
    identical = same.to_result(previous=prev)
    assert identical["elements"] == []
    assert identical["removed"] == []
    assert identical["diff"] == {
        "base_state_id": "s1",
        "added": 0,
        "changed": 0,
        "removed": 0,
        "unchanged": len(prev.elements),
    }

    # Factored _element_signature matches fingerprint inputs (passive-volatile text normalized).
    passive_a = _el(1, depth=1, parent_index=0, role="AXStaticText", name="12:00", value="12:00")
    passive_b = _el(1, depth=1, parent_index=0, role="AXStaticText", name="12:01", value="12:01")
    assert _element_signature(passive_a) == _element_signature(passive_b)
    assert state_fingerprint(_state("f1", (passive_a,))) == state_fingerprint(_state("f2", (passive_b,)))


def test_accessibility_to_result_diff_guards_and_window_change() -> None:
    """to_result falls back to full serialization when guards fail, including on window geometry change."""
    prev = _state(
        "s1",
        (
            _el(0, depth=0, parent_index=None, role="AXWindow", name="Editor"),
            _el(1, depth=1, parent_index=0, role="AXButton", name="Save", actions=("AXPress",)),
        ),
    )
    curr = _state(
        "s2",
        (
            _el(0, depth=0, parent_index=None, role="AXWindow", name="Editor"),
            _el(1, depth=1, parent_index=0, role="AXButton", name="Save", actions=("AXPress",)),
        ),
    )

    full = curr.to_result(previous=None)
    assert "diff" not in full
    assert "removed" not in full
    assert len(full["elements"]) == 2  # type: ignore[arg-type]

    no_elements = curr.to_result(include_elements=False, previous=prev)
    assert "elements" not in no_elements
    assert "diff" not in no_elements

    for bad_prev, bad_curr in (
        (prev, replace(curr, truncated=True, stability="truncated")),
        (replace(prev, truncated=True, stability="truncated"), curr),
        (replace(prev, stability="unstable"), curr),
        (replace(prev, app_id="com.example.Other"), curr),
    ):
        rendered = bad_curr.to_result(previous=bad_prev)
        assert "diff" not in rendered
        assert "removed" not in rendered
        assert len(rendered["elements"]) == 2  # type: ignore[arg-type]

    # Window resize/move invalidates base refs in the backend, so to_result must emit a full render.
    moved_window = _state(
        "s3",
        (
            _el(0, depth=0, parent_index=None, role="AXWindow", name="Editor", bounds=DesktopRect(50, 50, 900, 600)),
            _el(1, depth=1, parent_index=0, role="AXButton", name="Save", actions=("AXPress",)),
        ),
        window=DesktopRect(50, 50, 900, 600),
    )
    full_after_move = moved_window.to_result(previous=prev)
    assert "diff" not in full_after_move
    assert "removed" not in full_after_move
    assert len(full_after_move["elements"]) == 2  # type: ignore[arg-type]
    assert [el["ref"] for el in full_after_move["elements"]] == [  # type: ignore[union-attr]
        moved_window.element_ref(0),
        moved_window.element_ref(1),
    ]


def test_accessibility_diff_locatability_survives_parent_index_shift() -> None:
    """Inserting a sibling before an unchanged subtree shifts indexes without corrupting paths or marking siblings changed."""
    prev = _state(
        "s1",
        (
            _el(0, depth=0, parent_index=None, role="AXWindow", name="Main"),
            _el(1, depth=1, parent_index=0, role="AXGroup", name="Sidebar"),
            _el(2, depth=2, parent_index=1, role="AXButton", name="Home", actions=("AXPress",)),
            _el(3, depth=2, parent_index=1, role="AXTextField", name="Filter", value="alpha", settable=True),
        ),
    )
    curr = _state(
        "s2",
        (
            _el(0, depth=0, parent_index=None, role="AXWindow", name="Main"),
            _el(1, depth=1, parent_index=0, role="AXButton", name="Dismiss Banner", actions=("AXPress",)),
            _el(2, depth=1, parent_index=0, role="AXGroup", name="Sidebar"),
            # parent_index shifted 1 -> 2, but Home is unchanged and must stay unchanged.
            _el(3, depth=2, parent_index=2, role="AXButton", name="Home", actions=("AXPress",)),
            # parent_index shifted 1 -> 2 and value changed; path must still match Sidebar under Main.
            _el(4, depth=2, parent_index=2, role="AXTextField", name="Filter", value="beta", settable=True),
        ),
    )

    rendered = curr.to_result(previous=prev)
    assert rendered["diff"] == {"base_state_id": "s1", "added": 1, "changed": 1, "removed": 0, "unchanged": 3}
    elements = rendered["elements"]
    assert isinstance(elements, list)
    assert [(el["name"], el["ref"], el["path"]) for el in elements] == [
        ("Dismiss Banner", curr.element_ref(1), [["AXWindow", "Main"]]),
        ("Filter", curr.element_ref(4), [["AXWindow", "Main"], ["AXGroup", "Sidebar"]]),
    ]
    assert all("index" not in el and "parent_index" not in el for el in elements)


def test_accessibility_diff_reports_visible_passive_and_image_changes_and_disambiguates_removed() -> None:
    """Diff reports static-text/progress/image updates (unlike stability fingerprint) and removed element paths."""
    prev = _state(
        "s1",
        (
            _el(0, depth=0, parent_index=None, role="AXWindow", name="Calc"),
            _el(1, depth=1, parent_index=0, role="AXStaticText", name="Display", value="12"),
            _el(2, depth=1, parent_index=0, role="AXProgressIndicator", name="Sync", value=0),
            _el(3, depth=1, parent_index=0, role="AXImage", name="Icon", bounds=DesktopRect(0, 0, 16, 16)),
            _el(4, depth=1, parent_index=0, role="AXGroup", name="Pane 1"),
            _el(5, depth=2, parent_index=4, role="AXButton", name="Delete", actions=("AXPress",)),
            _el(6, depth=1, parent_index=0, role="AXGroup", name="Pane 2"),
            _el(7, depth=2, parent_index=6, role="AXButton", name="Delete", actions=("AXPress",)),
        ),
    )
    curr = _state(
        "s2",
        (
            _el(0, depth=0, parent_index=None, role="AXWindow", name="Calc"),
            _el(1, depth=1, parent_index=0, role="AXStaticText", name="Display", value="42"),
            _el(2, depth=1, parent_index=0, role="AXProgressIndicator", name="Sync", value=100),
            _el(3, depth=1, parent_index=0, role="AXImage", name="Icon", bounds=DesktopRect(10, 0, 24, 24)),
            _el(4, depth=1, parent_index=0, role="AXGroup", name="Pane 1"),
            _el(5, depth=1, parent_index=0, role="AXGroup", name="Pane 2"),
            _el(6, depth=2, parent_index=5, role="AXButton", name="Delete", actions=("AXPress",)),
        ),
    )

    rendered = curr.to_result(previous=prev)
    assert rendered["diff"] == {"base_state_id": "s1", "added": 0, "changed": 3, "removed": 1, "unchanged": 4}
    elements = rendered["elements"]
    assert isinstance(elements, list)
    assert [(el["role"], el["name"], el.get("value")) for el in elements] == [
        ("AXStaticText", "Display", "42"),
        ("AXProgressIndicator", "Sync", 100),
        ("AXImage", "Icon", None),
    ]
    assert rendered["removed"] == [
        {
            "role": "AXButton",
            "name": "Delete",
            "path": [["AXWindow", "Calc"], ["AXGroup", "Pane 1"], ["AXButton", "Delete"]],
        },
    ]


def test_accessibility_diff_uses_condensed_fields_include_bounds_and_rejects_filtered_states() -> None:
    """Delta replies use condensed 0-1000 bounds/8-char refs, honor include_bounds, and skip filtered states."""
    prev = _state(
        "s1",
        (
            _el(0, depth=0, parent_index=None, role="AXWindow", name="Editor", bounds=_DEFAULT_WINDOW_BOUNDS),
            _el(
                1,
                depth=1,
                parent_index=0,
                role="AXStaticText",
                name="Status",
                value="Idle",
                bounds=DesktopRect(80, 60, 160, 30),
            ),
            _el(
                2,
                depth=1,
                parent_index=0,
                role="AXButton",
                name="Save",
                bounds=DesktopRect(400, 300, 80, 60),
                actions=("AXPress",),
            ),
        ),
    )
    curr = _state(
        "s2",
        (
            _el(0, depth=0, parent_index=None, role="AXWindow", name="Editor", bounds=_DEFAULT_WINDOW_BOUNDS),
            _el(
                1,
                depth=1,
                parent_index=0,
                role="AXStaticText",
                name="Status",
                value="Ready",
                bounds=DesktopRect(80, 60, 160, 30),
            ),
            _el(
                2,
                depth=1,
                parent_index=0,
                role="AXButton",
                name="Save",
                enabled=False,
                bounds=DesktopRect(400, 300, 80, 60),
                actions=("AXPress",),
            ),
        ),
    )

    condensed_delta = curr.to_result(previous=prev)
    assert condensed_delta["diff"] == {"base_state_id": "s1", "added": 0, "changed": 2, "removed": 0, "unchanged": 1}
    delta_elements = condensed_delta["elements"]
    assert isinstance(delta_elements, list)
    status_delta, button_delta = delta_elements
    assert len(status_delta["ref"]) == 8
    assert "bounds" not in status_delta
    assert "enabled" not in status_delta
    assert "settable" not in status_delta
    assert "actions" not in status_delta
    assert button_delta["enabled"] is False
    assert button_delta["bounds"] == [500, 500, 100, 100]

    bounded_delta = curr.to_result(previous=prev, include_bounds=True)
    bounded_elements = bounded_delta["elements"]
    assert isinstance(bounded_elements, list)
    assert bounded_elements[0]["bounds"] == [100, 100, 200, 50]

    for filtered_prev, filtered_curr in (
        (replace(prev, filtered=True), curr),
        (prev, replace(curr, filtered=True)),
    ):
        rendered = filtered_curr.to_result(previous=filtered_prev)
        assert "diff" not in rendered
        assert "removed" not in rendered
        assert len(rendered["elements"]) == 3  # type: ignore[arg-type]
        if filtered_curr.filtered:
            assert rendered["filtered"] is True


def test_state_to_result_refuses_diff_on_window_id_title_or_sheet_change() -> None:
    """Identical window geometry and elements still refuse diffing across window_id, title, or sheet transitions."""
    window = DesktopRect(0, 0, 800, 600)
    elements = (
        AccessibilityElement(0, 0, None, "AXWindow", None, "Doc", None, True, False, window, ()),
        AccessibilityElement(
            1,
            1,
            0,
            "AXButton",
            None,
            "Save",
            None,
            True,
            False,
            DesktopRect(20, 20, 80, 30),
            ("AXPress",),
        ),
    )
    windows = (DesktopWindowInfo(101, "Doc A", True), DesktopWindowInfo(202, "Doc B", False))
    base = AccessibilityState(
        state_id="s-base",
        app_id="com.example.Editor",
        app_name="Editor",
        window=window,
        elements=elements,
        truncated=False,
        window_id=101,
        window_title="Doc A",
        windows=windows,
        has_attached_sheet=False,
    )

    for variant in (
        replace(base, state_id="s-other-wid", window_id=202),
        replace(base, state_id="s-none-wid", window_id=None),
        replace(base, state_id="s-other-title", window_title="Doc B"),
        replace(base, state_id="s-sheet", has_attached_sheet=True),
    ):
        rendered = variant.to_result(previous=base)
        assert "diff" not in rendered
        assert len(rendered["elements"]) == 2  # type: ignore[arg-type]

    same_window = replace(base, state_id="s-same")
    delta = same_window.to_result(previous=base)
    assert delta["diff"] == {"base_state_id": "s-base", "added": 0, "changed": 0, "removed": 0, "unchanged": 2}
    assert delta["window_id"] == 101
    assert delta["window_title"] == "Doc A"
    assert len(delta["windows"]) == 2  # type: ignore[arg-type]


def test_mac_click_element_coordinate_fallback_guards_window_title_and_sheet_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """click_element coordinate fallback fails closed on window title or sheet drift while screenshots still skip title checks."""
    backend, services, _ = _fake_mac_backend()
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    services.attributes["window-1"]["title"] = "Dashboard - Browser"
    services.attributes["window-1"]["children"] = UserList(["row-item"])
    services.attributes["row-item"] = {
        "role": "AXRow",
        "title": "Project Alpha",
        "enabled": True,
        "position": SimpleNamespace(x=40, y=80),
        "size": SimpleNamespace(width=200, height=32),
    }

    # Unchanged title + sheet returns a valid center-click fallback target.
    state = backend.get_app_state("com.example.Editor")
    row = next(el for el in state.elements if el.name == "Project Alpha")
    target = backend.click_element(state.app_id, state.state_id, row.index)
    assert target is not None
    assert target.element.name == "Project Alpha"

    # Title drift blocks click_element coordinate fallback and evicts the stale state.
    services.attributes["window-1"]["title"] = "Inbox - Browser"
    with pytest.raises(AccessibilityWindowChangedError, match="window title changed"):
        backend.click_element(state.app_id, state.state_id, row.index)
    assert state.state_id not in backend._states

    # Opening an attached sheet also blocks click_element coordinate fallback (even if AXPress returned unsupported).
    services.attributes["window-1"]["title"] = "Dashboard - Browser"
    services.actions["row-item"] = UserList(["AXPress"])
    monkeypatch.setattr(services, "AXUIElementPerformAction", lambda _ref, _action: -25206)
    state_press_unsupported = backend.get_app_state("com.example.Editor")
    row_el = next(el for el in state_press_unsupported.elements if el.name == "Project Alpha")
    services.attributes["window-1"]["sheets"] = UserList(["modal-sheet"])
    services.attributes["modal-sheet"] = {
        "role": "AXSheet",
        "title": "Confirm",
        "position": SimpleNamespace(x=50, y=50),
        "size": SimpleNamespace(width=300, height=200),
    }
    with pytest.raises(AccessibilityWindowChangedError, match="window sheet changed"):
        backend.click_element(state_press_unsupported.app_id, state_press_unsupported.state_id, row_el.index)
    assert state_press_unsupported.state_id not in backend._states

    # Untitled windows keep fallback clickable, and plain screenshots still ignore title drift.
    services.attributes["window-1"]["sheets"] = UserList([])
    services.attributes["window-1"].pop("title", None)
    untitled = backend.get_app_state("com.example.Editor")
    untitled_row = next(el for el in untitled.elements if el.name == "Project Alpha")
    services.attributes["window-1"]["title"] = "Loaded"
    assert backend.click_element(untitled.app_id, untitled.state_id, untitled_row.index) is not None
    assert backend.prepare_capture(untitled.app_id, untitled.state_id).state == untitled


def test_mac_attached_sheet_filters_and_multi_window_root_ref_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Filtered reads preserve sheet-priority controls above the 350 cap and isolate root_ref across windows."""
    backend, services, _ = _fake_mac_backend()
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    window_ids = {"window-1": 101, "window-2": 202, "save-sheet": 303}
    monkeypatch.setattr(
        "mindroom.desktop.accessibility.macos_skylight.ax_window_id",
        lambda ref: window_ids.get(ref),
    )

    bg_buttons = [f"bg-{i}" for i in range(MAX_ACCESSIBILITY_ELEMENTS + 10)]
    for name in bg_buttons:
        services.attributes[name] = {"role": "AXButton", "title": name}
    services.attributes["window-1"]["title"] = "Main Window"
    services.attributes["window-1"]["children"] = UserList(bg_buttons)
    services.attributes["window-1"]["sheets"] = UserList(["save-sheet"])
    services.attributes["save-sheet"] = {
        "role": "AXSheet",
        "title": "Save",
        "position": SimpleNamespace(x=20, y=40),
        "size": SimpleNamespace(width=500, height=300),
        "children": UserList(["sheet-label", "confirm-save"]),
    }
    services.attributes["sheet-label"] = {"role": "AXStaticText", "title": "Export PDF"}
    services.attributes["confirm-save"] = {
        "role": "AXButton",
        "title": "Confirm Save",
        "enabled": True,
        "position": SimpleNamespace(x=420, y=280),
        "size": SimpleNamespace(width=80, height=30),
    }
    services.actions["confirm-save"] = UserList(["AXPress"])

    services.attributes["window-2"] = {
        "role": "AXWindow",
        "title": "Preferences",
        "position": SimpleNamespace(x=100, y=100),
        "size": SimpleNamespace(width=500, height=400),
        "children": UserList(["pref-panel"]),
    }
    services.attributes["pref-panel"] = {
        "role": "AXGroup",
        "title": "Network",
        "children": UserList(["apply-btn"]),
    }
    services.attributes["apply-btn"] = {"role": "AXButton", "title": "Apply", "enabled": True}
    services.actions["apply-btn"] = UserList(["AXPress"])
    services.windows = ["window-1", "window-2"]

    filtered_sheet = backend.get_app_state("com.example.Editor", interactive_only=True, query="Confirm Save")
    assert filtered_sheet.has_attached_sheet is True
    assert filtered_sheet.filtered is True
    assert [el.name for el in filtered_sheet.elements] == ["Confirm Save"]
    rendered = filtered_sheet.to_result()
    assert rendered["filtered"] is True
    assert rendered["window_id"] == 101
    assert "enabled" not in rendered["elements"][0]  # type: ignore[index]

    win2 = backend.get_app_state("com.example.Editor", window_id=202)
    panel = next(el for el in win2.elements if el.name == "Network")
    scoped = backend.get_app_state(
        "com.example.Editor",
        window_id=202,
        root_state_id=win2.state_id,
        root_element_index=panel.index,
    )
    assert [el.name for el in scoped.elements] == ["Network", "Apply"]
    with pytest.raises(AccessibilityError, match="root_ref is stale"):
        backend.get_app_state(
            "com.example.Editor",
            window_id=101,
            root_state_id=win2.state_id,
            root_element_index=panel.index,
        )


def test_prepare_element_keypress_tolerates_value_update_and_pins_exact_element_identity() -> None:
    """Element-targeted keypress works after set_value updates AXValue while pinning reference, focus, and metadata."""
    backend, services, workspace = _fake_mac_backend()
    services.attributes["button"].update(role="AXSearchField", settable=True, value="")
    state = backend.get_app_state("com.example.Editor")

    # Earlier set_value mutates AXValue (and would break _fresh_state), yet prepare_element_keypress still binds exact target.
    backend.set_value(state.app_id, state.state_id, 1, "mindroom query")
    target = backend.prepare_element_keypress(state.app_id, state.state_id, 1)
    assert services.focused_element == "button"
    assert (target.process_id, target.window) == (42, state.window)
    assert workspace.applications[0].activation_options == []
    target()

    # Focus drift after focusing raises AccessibilityActionOutcomeUnknownError.
    services.focused_element = "password"
    with pytest.raises(AccessibilityActionOutcomeUnknownError, match="focus"):
        target()


@pytest.mark.parametrize("change", ["identifier", "title", "reference", "ancestor", "actions", "disabled", "secure"])
def test_prepare_element_keypress_rejects_identity_disabled_and_secure_changes(change: str) -> None:
    """Element-targeted keypress rejects replaced, relabeled, disabled, secure, or unfocusable targets before focus."""
    backend, services, _ = _fake_mac_backend()
    services.attributes["button"].update(
        role="AXTextField",
        settable=True,
        identifier="field-A",
        title="x" * 160 + "old",
        value="before",
    )
    services.attributes["wrapper"] = {"role": "AXGroup", "children": ["button"]}
    services.attributes["window-1"]["children"] = ["wrapper", "password"]
    services.actions["button"] = [*(f"AXAction{index}" for index in range(8)), "AXZOld"]
    state = backend.get_app_state("com.example.Editor")
    button_index = next(
        el.index for el in state.elements if el.role == "AXTextField" and el.subrole != "AXSecureTextField"
    )
    secure_index = next(el.index for el in state.elements if el.subrole == "AXSecureTextField")

    if change == "secure":
        with pytest.raises(AccessibilityError, match="Secure"):
            backend.prepare_element_keypress(state.app_id, state.state_id, secure_index)
        assert services.focused_element is None
        return

    if change == "identifier":
        services.attributes["button"]["identifier"] = "field-B"
    elif change == "title":
        services.attributes["button"]["title"] = "x" * 160 + "new"
    elif change == "reference":
        services.attributes["replacement"] = dict(services.attributes["button"])
        services.actions["replacement"] = services.actions["button"]
        services.attributes["wrapper"]["children"] = ["replacement"]
    elif change == "ancestor":
        services.attributes["replacement-wrapper"] = dict(services.attributes["wrapper"])
        services.attributes["window-1"]["children"] = ["replacement-wrapper", "password"]
    elif change == "actions":
        services.actions["button"][-1] = "AXZNew"
    else:
        services.attributes["button"]["enabled"] = False

    with pytest.raises(AccessibilityError):
        backend.prepare_element_keypress(state.app_id, state.state_id, button_index)
    assert services.focused_element is None


def test_prepare_element_keypress_revalidates_after_focus_and_rejects_on_screenshot_only_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Post-focus target replacement is indeterminate; screenshot-only backend rejects element keypress cleanly."""
    backend, services, _ = _fake_mac_backend()
    services.attributes["button"].update(role="AXTextField", settable=True)
    state = backend.get_app_state("com.example.Editor")
    original = services.AXUIElementSetAttributeValue

    def focus_replaces_target(reference: object, attribute: str, value: object) -> int:
        result = original(reference, attribute, value)
        services.attributes["replacement"] = dict(services.attributes["button"])
        services.attributes["window-1"]["children"] = ["replacement", "password"]
        return result

    monkeypatch.setattr(services, "AXUIElementSetAttributeValue", focus_replaces_target)
    with pytest.raises(AccessibilityActionOutcomeUnknownError):
        backend.prepare_element_keypress(state.app_id, state.state_id, 1)

    shot_backend = ScreenshotOnlyAccessibilityBackend(frozenset({PRIMARY_SCREEN_APP_ID}), lambda: (1920, 1080))
    shot_state = shot_backend.get_app_state(PRIMARY_SCREEN_APP_ID)
    with pytest.raises(AccessibilityError, match="Element-targeted keypress requires macOS accessibility"):
        shot_backend.prepare_element_keypress(PRIMARY_SCREEN_APP_ID, shot_state.state_id, 0)


def test_prepare_element_keypress_with_condensed_filtered_sheets_and_window_pinning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Element-targeted keypress works on condensed/filtered sheet elements and pinned windows, and fails closed on sheet/window drift."""
    backend, services, _ = _fake_mac_backend()
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    window_ids = {"window-1": 101, "window-2": 202, "save-sheet": 303}
    monkeypatch.setattr(
        "mindroom.desktop.accessibility.macos_skylight.ax_window_id",
        lambda ref: window_ids.get(ref),
    )

    bg_buttons = [f"bg-{i}" for i in range(MAX_ACCESSIBILITY_ELEMENTS + 10)]
    for name in bg_buttons:
        services.attributes[name] = {"role": "AXButton", "title": name}
    services.attributes["window-1"]["title"] = "Main Window"
    services.attributes["window-1"]["children"] = UserList(bg_buttons)
    services.attributes["window-1"]["sheets"] = UserList(["save-sheet"])
    services.attributes["save-sheet"] = {
        "role": "AXSheet",
        "title": "Save",
        "position": SimpleNamespace(x=10, y=20),
        "size": SimpleNamespace(width=900, height=650),
        "children": UserList(["filename-field"]),
    }
    services.attributes["filename-field"] = {
        "role": "AXTextField",
        "title": "Save As:",
        "value": "draft.txt",
        "enabled": True,
        "settable": True,
        "position": SimpleNamespace(x=820, y=610),
        "size": SimpleNamespace(width=70, height=28),
    }
    services.attributes["window-2"] = {
        "role": "AXWindow",
        "title": "Preferences",
        "position": SimpleNamespace(x=100, y=100),
        "size": SimpleNamespace(width=500, height=400),
        "children": UserList(["pref-search"]),
    }
    services.attributes["pref-search"] = {
        "role": "AXSearchField",
        "title": "Filter Settings",
        "value": "",
        "enabled": True,
        "settable": True,
        "position": SimpleNamespace(x=120, y=130),
        "size": SimpleNamespace(width=200, height=28),
    }
    services.windows = ["window-1", "window-2"]

    # 1. Filtered condensed read of an overhanging attached AXSheet element supports set_value -> prepare_element_keypress.
    filtered_sheet = backend.get_app_state("com.example.Editor", interactive_only=True, query="Save As:")
    assert filtered_sheet.has_attached_sheet is True
    assert filtered_sheet.filtered is True
    assert [el.name for el in filtered_sheet.elements] == ["Save As:"]
    rendered = filtered_sheet.to_result()
    assert "enabled" not in rendered["elements"][0]  # type: ignore[index]
    field_index = filtered_sheet.elements[0].index

    backend.set_value("com.example.Editor", filtered_sheet.state_id, field_index, "final.pdf")
    target = backend.prepare_element_keypress("com.example.Editor", filtered_sheet.state_id, field_index)
    assert (target.window_id, services.focused_element) == (101, "filename-field")
    target()

    # 2. Sheet closing mid-focus fails the post-focus guard cleanly.
    services.attributes["window-1"]["sheets"] = UserList([])
    with pytest.raises(AccessibilityActionOutcomeUnknownError, match="keypress stopped"):
        target()

    # 3. Sheet opening before focus evicts stale state and raises AccessibilityWindowChangedError without setting focus.
    services.focused_element = None
    services.attributes["window-1"]["children"] = UserList(["button"])
    services.attributes["button"].update(role="AXSearchField", settable=True, value="")
    no_sheet_state = backend.get_app_state("com.example.Editor")
    search_index = next(el.index for el in no_sheet_state.elements if el.role == "AXSearchField")
    services.attributes["window-1"]["sheets"] = UserList(["save-sheet"])
    with pytest.raises(AccessibilityWindowChangedError, match="window sheet changed"):
        backend.prepare_element_keypress("com.example.Editor", no_sheet_state.state_id, search_index)
    assert services.focused_element is None
    assert no_sheet_state.state_id not in backend._states

    # 4. Pinned background window (window-2) stays pinned during prepare_element_keypress even while window-1 is focused.
    services.attributes["window-1"]["sheets"] = UserList([])
    services.window = "window-1"
    win2_state = backend.get_app_state("com.example.Editor", window_id=202)
    pref_index = next(el.index for el in win2_state.elements if el.name == "Filter Settings")
    backend.set_value("com.example.Editor", win2_state.state_id, pref_index, "proxy")
    win2_target = backend.prepare_element_keypress("com.example.Editor", win2_state.state_id, pref_index)
    assert (win2_target.window_id, win2_target.window, services.focused_element) == (
        202,
        DesktopRect(100, 100, 500, 400),
        "pref-search",
    )
    win2_target()

    # 5. Closing the pinned window fails closed with AccessibilityWindowChangedError.
    services.windows = ["window-1"]
    with pytest.raises(AccessibilityWindowChangedError, match="target window changed"):
        backend.prepare_element_keypress("com.example.Editor", win2_state.state_id, pref_index)


def test_mac_change_aware_wait_pins_window_and_detects_delayed_attached_sheet_transition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Change-aware Phase 1 stays pinned to window_id, exits early on attached AXSheet transitions, and fails closed if closed."""
    now = [100.0]
    sleeps: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(round(seconds, 4))
        now[0] += seconds

    monkeypatch.setattr("mindroom.desktop.accessibility.time.monotonic", lambda: now[0])
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", fake_sleep)

    backend, services, _ = _fake_mac_backend()
    window_ids = {"window-1": 101, "window-2": 202, "sheet-a": 301, "sheet-b": 302}
    monkeypatch.setattr(
        "mindroom.desktop.accessibility.macos_skylight.ax_window_id",
        lambda ref: window_ids.get(ref),
    )
    services.attributes["window-1"]["title"] = "Main"
    services.attributes.update(
        {
            "window-2": {
                "role": "AXWindow",
                "title": "Preferences",
                "position": SimpleNamespace(x=100, y=100),
                "size": SimpleNamespace(width=500, height=400),
                "children": UserList(["pref-btn"]),
            },
            "pref-btn": {"role": "AXButton", "title": "Export", "enabled": True},
            "sheet-a": {
                "role": "AXSheet",
                "title": "Export Sheet",
                "position": SimpleNamespace(x=120, y=120),
                "size": SimpleNamespace(width=300, height=180),
                "children": UserList(["sheet-ok"]),
            },
            "sheet-ok": {"role": "AXButton", "title": "Confirm Export", "enabled": True},
            "sheet-b": {
                "role": "AXSheet",
                "title": "Export Sheet",
                "position": SimpleNamespace(x=140, y=130),
                "size": SimpleNamespace(width=320, height=200),
                "children": UserList(["sheet-ok"]),
            },
        },
    )
    services.actions.update({"pref-btn": UserList(["AXPress"]), "sheet-ok": UserList(["AXPress"])})
    services.window, services.windows = "window-1", ["window-1", "window-2"]

    before = backend.get_app_state("com.example.Editor", window_id=202)
    assert (before.window_id, before.has_attached_sheet) == (202, False)

    # 1) Delayed AXSheet attaches on pinned window 202 at walk 3 while window-1 remains focused -> exits early at 120ms.
    sleeps.clear()
    services.collection_count = 0

    def attach_sheet_later(count: int) -> None:
        if count == 3:
            services.attributes["window-2"]["sheets"] = UserList(["sheet-a"])

    services.collection_hook = attach_sheet_later
    with_sheet = backend.get_app_state(
        "com.example.Editor",
        window_id=202,
        previous_fingerprint=before.fingerprint,
        wait_budget_ms=1500,
    )
    assert (with_sheet.stability, with_sheet.window_id, with_sheet.has_attached_sheet) == ("stable", 202, True)
    assert any(el.role == "AXSheet" and el.name == "Export Sheet" for el in with_sheet.elements)
    assert [w.window_id for w in with_sheet.windows] == [101, 202]
    assert sleeps == [0.04, 0.08, 0.04]

    # 2) Replacing sheet-a with sheet-b (different rect/window_id, same visible text) still triggers Phase 1 exit via sheet signature.
    sleeps.clear()
    services.collection_count = 0

    def swap_sheet(count: int) -> None:
        if count == 2:
            services.attributes["window-2"]["sheets"] = UserList(["sheet-b"])

    services.collection_hook = swap_sheet
    swapped = backend.get_app_state(
        "com.example.Editor",
        window_id=202,
        previous_fingerprint=with_sheet.fingerprint,
        wait_budget_ms=1500,
    )
    assert (swapped.stability, swapped.window_id, swapped.has_attached_sheet) == ("stable", 202, True)
    assert sleeps == [0.04, 0.04]

    # 3) Closing pinned window 202 during Phase 1 fails closed instead of silently drifting to window-1.
    sleeps.clear()
    services.collection_count = 0

    def close_pinned(count: int) -> None:
        if count == 2:
            services.windows = ["window-1"]

    services.collection_hook = close_pinned
    with pytest.raises(AccessibilityError, match="window_id 202"):
        backend.get_app_state(
            "com.example.Editor",
            window_id=202,
            previous_fingerprint=swapped.fingerprint,
            wait_budget_ms=1500,
        )


def _fake_clock(monkeypatch: pytest.MonkeyPatch, start: float) -> list[float]:
    now = [start]
    sleeps: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(round(seconds, 4))
        now[0] += seconds

    monkeypatch.setattr("mindroom.desktop.accessibility.time.monotonic", lambda: now[0])
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", fake_sleep)
    return sleeps


def test_prepare_focused_element_keyboard_makes_non_main_window_main_and_polls_focus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Focusing an element in a non-main background window sets AXMain, activates without raise, and polls focus."""
    sleeps = _fake_clock(monkeypatch, 10.0)

    backend, services, _ = _fake_mac_backend()
    monkeypatch.setattr(
        "mindroom.desktop.accessibility.macos_skylight.ax_window_id",
        lambda ref: {"window-1": 101, "window-2": 202}.get(ref),
    )
    activations: list[tuple[int, int]] = []
    monkeypatch.setattr(
        "mindroom.desktop.accessibility.macos_skylight.activate_without_raise",
        lambda pid, wid: activations.append((pid, wid)) or True,
    )
    services.attributes["window-2"]["children"] = UserList(["editor-2"])
    services.attributes["editor-2"] = {
        "role": "AXTextArea",
        "title": "Doc A",
        "value": "hello",
        "enabled": True,
        "settable": True,
    }
    services.windows, services.window = ["window-1", "window-2"], "window-1"
    services.attributes[("app", 42)] = {"AXMainWindow": "window-1"}

    # Simulate AppKit: AXFocused only lands on editor-2 after AXMain=True on window-2 plus two runloop ticks.
    main_set: list[object] = []
    focus_state: dict[str, object] = {"pending": None, "reads": 0, "blocked": False}
    orig_copy, orig_set = services.AXUIElementCopyAttributeValue, services.AXUIElementSetAttributeValue

    def set_attr(reference: object, attribute: str, value: object) -> int:
        if attribute == "AXMain" and value is True:
            main_set.append(reference)
            services.attributes[("app", 42)]["AXMainWindow"] = reference
            return 0
        if attribute == services.kAXFocusedAttribute and value is True:
            if not focus_state["blocked"] and services.attributes[("app", 42)]["AXMainWindow"] == "window-2":
                focus_state["pending"], focus_state["reads"] = reference, 0
            return 0
        return orig_set(reference, attribute, value)

    def copy_attr(reference: object, attribute: str, unused: object) -> tuple[int, object | None]:
        if (
            isinstance(reference, tuple)
            and reference[0] == "app"
            and attribute == services.kAXFocusedUIElementAttribute
        ):
            if focus_state["pending"] is not None:
                focus_state["reads"] = int(focus_state["reads"]) + 1  # type: ignore[arg-type]
                if focus_state["reads"] >= 3:  # type: ignore[operator]
                    services.focused_element = focus_state["pending"]
            return 0, services.focused_element
        return orig_copy(reference, attribute, unused)

    monkeypatch.setattr(services, "AXUIElementSetAttributeValue", set_attr)
    monkeypatch.setattr(services, "AXUIElementCopyAttributeValue", copy_attr)

    state = backend.get_app_state("com.example.Editor", window_id=202)
    editor_index = next(el.index for el in state.elements if el.name == "Doc A")
    sleeps.clear()

    target = backend.prepare_typing("com.example.Editor", state.state_id, editor_index)
    assert (main_set, activations, sleeps, target.window_id) == (["window-2"], [(42, 202)], [0.015, 0.015], 202)
    target()

    # Already-main window does not re-set AXMain or call activate_without_raise.
    main_set.clear()
    activations.clear()
    backend.prepare_element_keypress("com.example.Editor", state.state_id, editor_index)
    assert (main_set, activations) == ([], [])

    # When focus genuinely never lands on the element, bounded poll times out and guard fails closed.
    focus_state["blocked"], focus_state["pending"], services.focused_element = True, None, "other-field"
    sleeps.clear()
    with pytest.raises(AccessibilityActionOutcomeUnknownError, match="focus"):
        backend.prepare_element_keypress("com.example.Editor", state.state_id, editor_index)
    assert round(sum(sleeps), 4) == 0.1


def test_mac_perform_menu_shortcut_matches_modifiers_skips_disabled_guards_and_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AXMenuBar dispatch matches exact character/modifiers, skips disabled items, guards, and falls back."""
    backend, services, _ = _fake_mac_backend()
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    services.attributes[("app", 42)] = {"AXMenuBar": "menubar"}
    services.attributes.update(
        {
            "menubar": {"role": "AXMenuBar", "children": UserList(["file-bar", "edit-bar"])},
            "edit-bar": {"role": "AXMenuBarItem", "title": "Edit", "children": UserList(["edit-menu"])},
            "edit-menu": {
                "role": "AXMenu",
                "children": UserList(
                    ["undo-item", "redo-item", "opt-z-item", "cut-disabled", "virtual-delete", "find-sub"],
                ),
            },
            "file-bar": {"role": "AXMenuBarItem", "title": "File", "children": UserList(["file-menu"])},
            "file-menu": {"role": "AXMenu", "children": UserList(["save-item"])},
            "save-item": {
                "role": "AXMenuItem",
                "AXMenuItemCmdChar": "S",
                "AXMenuItemCmdModifiers": 0,
                "AXMenuItemCmdVirtualKey": 1,
                "enabled": True,
            },
            "undo-item": {"role": "AXMenuItem", "title": "Undo", "AXMenuItemCmdChar": "z", "enabled": True},
            "redo-item": {
                "role": "AXMenuItem",
                "title": "Redo",
                "AXMenuItemCmdChar": "Z",
                "AXMenuItemCmdModifiers": 1,
                "enabled": True,
            },
            "opt-z-item": {
                "role": "AXMenuItem",
                "title": "Special Z",
                "AXMenuItemCmdChar": "Z",
                "AXMenuItemCmdModifiers": 2,
                "enabled": True,
            },
            "cut-disabled": {"role": "AXMenuItem", "title": "Cut", "AXMenuItemCmdChar": "X", "enabled": False},
            "virtual-delete": {
                "role": "AXMenuItem",
                "title": "Virtual Delete",
                "AXMenuItemCmdVirtualKey": 51,
                "enabled": True,
            },
            "find-sub": {"role": "AXMenuItem", "title": "Find", "children": UserList(["find-menu"])},
            "find-menu": {"role": "AXMenu", "children": UserList(["find-item"])},
            "find-item": {"role": "AXMenuItem", "title": "Find...", "AXMenuItemCmdChar": "F"},
        },
    )
    state = backend.get_app_state("com.example.Editor")
    guarded: list[str] = []
    target = KeyboardTarget(guard=lambda: guarded.append("ok"), process_id=42, window_id=1, window=state.window)

    assert backend.perform_menu_shortcut("com.example.Editor", state.state_id, ("command", "z"), target=target) is True
    assert (
        backend.perform_menu_shortcut("com.example.Editor", state.state_id, ("command", "shift", "z"), target=target)
        is True
    )
    assert backend.perform_menu_shortcut("com.example.Editor", state.state_id, ("command", "f"), target=target) is True
    assert backend.perform_menu_shortcut("com.example.Editor", state.state_id, ("command", "s"), target=target) is True
    assert services.performed_actions == [
        ("undo-item", "AXPress"),
        ("redo-item", "AXPress"),
        ("find-item", "AXPress"),
        ("save-item", "AXPress"),
    ]
    assert len(guarded) == 4

    # Disabled item, virtual-key item, missing item, and non-command chords return False for fallback.
    services.performed_actions.clear()
    for chord in (("command", "x"), ("command", "a"), ("command", "c"), ("enter",), ("shift", "left")):
        assert backend.perform_menu_shortcut("com.example.Editor", state.state_id, chord, target=target) is False
    assert services.performed_actions == []

    # Failing guard before AXPress propagates and never presses the menu item.
    def fail_guard() -> None:
        msg = "focus drifted"
        raise AccessibilityActionOutcomeUnknownError(msg)

    failing_target = KeyboardTarget(guard=fail_guard, process_id=42, window_id=1, window=state.window)
    with pytest.raises(AccessibilityActionOutcomeUnknownError, match="focus drifted"):
        backend.perform_menu_shortcut("com.example.Editor", state.state_id, ("command", "z"), target=failing_target)
    assert services.performed_actions == []

    # Active XPC panel skips host AXMenuBar dispatch completely so input falls back to keypress_background.
    backend._states[state.state_id].allow_xpc_panel = True
    assert backend.perform_menu_shortcut("com.example.Editor", state.state_id, ("command", "z"), target=target) is False
    assert services.performed_actions == []
    backend._states[state.state_id].allow_xpc_panel = False

    # Unsupported/not-implemented AXPress falls back (False); uncertain errors (e.g. kAXErrorCannotComplete) raise.
    monkeypatch.setattr(services, "AXUIElementPerformAction", lambda _ref, _action: -25206)
    assert backend.perform_menu_shortcut("com.example.Editor", state.state_id, ("command", "z"), target=target) is False
    monkeypatch.setattr(services, "AXUIElementPerformAction", lambda _ref, _action: -25204)
    with pytest.raises(AccessibilityActionOutcomeUnknownError, match="outcome is unknown"):
        backend.perform_menu_shortcut("com.example.Editor", state.state_id, ("command", "z"), target=target)
    services.attributes[("app", 42)] = {}
    assert backend.perform_menu_shortcut("com.example.Editor", state.state_id, ("command", "z"), target=target) is False


@pytest.mark.parametrize(
    ("mode", "expected_activations", "expected_press"),
    [
        ("enabled-after-activation", [42, 7], True),
        ("still-disabled", [42, 7], True),
        ("already-active", [], False),
        ("no-matching-item", [], False),
        ("select-all", [], False),
        ("xpc", [], False),
        ("activation-opt-out", [], False),
        ("interrupted-before", [], False),
        ("interrupted-after", [42, 7], False),
        ("user-switched", [42], True),
    ],
)
def test_mac_menu_shortcut_activates_only_for_disabled_match_and_restores_foreground(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    expected_activations: list[int],
    expected_press: bool,
) -> None:
    """Model an inactive native menu whose enabled state is not validated until activation."""
    monkeypatch.setattr("mindroom.desktop.os_safety.is_macos_screen_locked", lambda: False)
    backend, services, workspace = _fake_mac_backend()
    application = workspace.applications[0]
    application.active = mode == "already-active"
    previous = FakeRunningApplication(pid=7, active=not application.active, bundle_id="com.example.Previous")
    other = FakeRunningApplication(pid=8, active=False, bundle_id="com.example.Other")
    workspace.applications.extend([previous, other])
    services.attributes.update(
        {
            ("app", 42): {"AXMenuBar": "menubar"},
            "menubar": {"role": "AXMenuBar", "children": ["file-bar"]},
            "file-bar": {"role": "AXMenuBarItem", "enabled": False, "children": ["file-menu"]},
            "file-menu": {"role": "AXMenu", "children": ["menu-item"]},
            "menu-item": {
                "role": "AXMenuItem",
                "AXMenuItemCmdChar": "A" if mode == "select-all" else "S",
                "enabled": False,
            },
        },
    )
    activations: list[int] = []

    def activate(app: FakeRunningApplication) -> None:
        activations.append(app.pid)
        for running in workspace.applications:
            running.active = running is app
        if app is application and mode != "still-disabled":
            services.attributes["file-bar"]["enabled"] = True
            services.attributes["menu-item"]["enabled"] = True

    application.activation_hook = lambda: activate(application)
    previous.activation_hook = lambda: activate(previous)
    state = backend.get_app_state("com.example.Editor")

    def check() -> None:
        if mode == "interrupted-before" or (mode == "interrupted-after" and application.isActive()):
            raise UserInterruptedError(input_sent=False)

    def on_settle(_delay: float) -> None:
        assert application.isActive()
        assert services.performed_actions == [("menu-item", "AXPress")]
        if mode == "user-switched":
            other.active, application.active = True, False

    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", on_settle)
    target = KeyboardTarget(guard=check, process_id=42, window=state.window)
    key = {"no-matching-item": "f", "select-all": "a"}.get(mode, "s")

    def press() -> bool:
        return backend.perform_menu_shortcut(
            state.app_id,
            state.state_id,
            ("command", key),
            target=target,
            is_xpc_panel=mode == "xpc",
            allow_activation=mode != "activation-opt-out",
        )

    if mode.startswith("interrupted-"):
        with pytest.raises(UserInterruptedError) as error:
            press()
        assert not error.value.input_sent
    else:
        assert press() is expected_press
    assert activations == expected_activations
    assert bool(services.performed_actions) is expected_press
    expected_frontmost = {"user-switched": other, "already-active": application}.get(mode, previous)
    assert workspace.frontmostApplication() is expected_frontmost


@pytest.fixture
def stale_appkit_menu() -> tuple[MacAccessibilityBackend, FakeMacServices, FakeWorkspace]:
    """Menu and AppKit apps whose cached state stays unchanged through live focus transitions."""
    backend, services, workspace = _fake_mac_backend()
    application = workspace.applications[0]
    application.active = False
    previous = FakeRunningApplication(pid=7, bundle_id="com.example.Previous")
    protected = FakeRunningApplication(pid=8, active=False, bundle_id="com.apple.SecurityAgent")
    other = FakeRunningApplication(pid=9, active=False, bundle_id="com.example.Other")
    workspace.applications.extend([previous, protected, other])
    services.attributes.update(
        {
            ("app", 42): {"AXMenuBar": "menubar"},
            "menubar": {"role": "AXMenuBar", "children": ["file-bar"]},
            "file-bar": {"role": "AXMenuBarItem", "enabled": False, "children": ["file-menu"]},
            "file-menu": {"role": "AXMenu", "children": ["save"]},
            "save": {"role": "AXMenuItem", "AXMenuItemCmdChar": "S", "enabled": False},
            "save-enabled": {"role": "AXMenuItem", "AXMenuItemCmdChar": "S", "enabled": True},
        },
    )
    return backend, services, workspace


def _check_live_menu_press(
    monkeypatch: pytest.MonkeyPatch,
    services: FakeMacServices,
    guarded: list[int | None],
) -> None:
    record_action = services.AXUIElementPerformAction

    def press_item(item: object, action: str) -> int:
        assert services.attributes[("app", 42)]["frontmost"] == 1
        assert services.window == "window-1"
        assert guarded == [7, 42]
        return record_action(item, action)

    monkeypatch.setattr(services, "AXUIElementPerformAction", press_item)


@pytest.mark.parametrize(
    ("mode", "expected_activations", "expected_item"),
    [
        ("lazy-save", [42, 7], "save"),
        ("enabled-paste", [42, 7], "save"),
        ("dynamic-undo", [42, 7], "save"),
        ("prefer-enabled", [42, 7], "save-enabled"),
        ("user-switched", [42], "save"),
        ("ax-fallback", [42, 7], "save"),
        ("already-frontmost", [], None),
        ("target-pid", [], None),
        ("protected", [], None),
        ("unresolved", [], None),
        ("missing-live-focus", [], None),
        ("locked", [], None),
        ("wrong-window", [42, 7], None),
    ],
)
def test_mac_menu_shortcut_uses_live_focus_with_stale_appkit(  # noqa: C901, PLR0915
    monkeypatch: pytest.MonkeyPatch,
    stale_appkit_menu: tuple[MacAccessibilityBackend, FakeMacServices, FakeWorkspace],
    mode: str,
    expected_activations: list[int],
    expected_item: str | None,
) -> None:
    """Activation and lazy menu validation must work without pumping the AppKit RunLoop."""
    backend, services, workspace = stale_appkit_menu
    application, previous, _, other = workspace.applications
    live_pid: int | None = None

    def move_focus(pid: int | None) -> None:
        nonlocal live_pid
        live_pid = pid
        services.attributes["system-wide"] = {"AXFocusedApplication": ("app", pid)} if pid is not None else {}
        services.attributes[("app", 42)]["frontmost"] = int(pid == 42 and mode != "target-pid")

    initial_pid = {
        "already-frontmost": 42,
        "target-pid": 42,
        "protected": 8,
        "unresolved": 99,
        "missing-live-focus": None,
    }.get(mode, 7)
    move_focus(initial_pid)
    if mode in {"enabled-paste", "dynamic-undo"}:
        # Simulate stale local AXFrontmost after typing into a background app.
        services.attributes[("app", 42)]["frontmost"] = 1
        services.attributes["file-bar"]["enabled"] = True
        services.attributes["save"].update(
            AXMenuItemCmdChar="V" if mode == "enabled-paste" else "Z",
            title="Paste" if mode == "enabled-paste" else "Undo Typing",
            enabled=mode == "enabled-paste",
        )
    monkeypatch.setattr(services, "AXUIElementCreateSystemWide", lambda: "system-wide", raising=False)
    monkeypatch.setattr(services, "AXUIElementGetPid", lambda ref, _: (0, ref[1]), raising=False)
    monkeypatch.setattr("mindroom.desktop.os_safety.is_macos_screen_locked", lambda: mode == "locked")
    activations: list[int] = []

    def activate(pid: int) -> None:
        activations.append(pid)
        if mode != "ax-fallback":
            move_focus(pid)
        if pid == 42 and mode == "wrong-window":
            services.window = "window-2"
        if pid == 42 and mode == "prefer-enabled":
            services.attributes["file-bar"]["enabled"] = True
            services.attributes["file-menu"]["children"] = ["save", "save-enabled"]

    application.activation_hook = lambda: activate(42)
    application.activate_returns = mode != "ax-fallback"
    previous.activation_hook = lambda: activate(7)
    services.frontmost_hook = lambda: move_focus(services.frontmost_calls[-1][1])
    state = backend.get_app_state("com.example.Editor")
    guarded: list[int | None] = []
    target = KeyboardTarget(guard=lambda: guarded.append(live_pid), process_id=42, window=state.window)
    _check_live_menu_press(monkeypatch, services, guarded)

    def on_settle(_delay: float) -> None:
        assert services.performed_actions == [(expected_item, "AXPress")]
        assert live_pid == 42
        if mode == "user-switched":
            move_focus(other.pid)

    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", on_settle)

    def press() -> bool:
        key = {"enabled-paste": "v", "dynamic-undo": "z"}.get(mode, "s")
        return backend.perform_menu_shortcut(state.app_id, state.state_id, ("command", key), target=target)

    if mode == "wrong-window":
        with pytest.raises(AccessibilityWindowChangedError, match="target window changed"):
            press()
    else:
        assert press() is (expected_item is not None)
    assert activations == expected_activations
    assert services.performed_actions == ([] if expected_item is None else [(expected_item, "AXPress")])
    assert services.frontmost_calls == ([("app", 42), ("app", 7)] if mode == "ax-fallback" else [])
    assert live_pid == (other.pid if mode == "user-switched" else initial_pid)
    assert not application.isActive()
    assert workspace.frontmostApplication() is previous


@pytest.mark.parametrize("key", ["f", "v"], ids=["find-skips-activation", "paste-allows-late-lookup"])
def test_mac_missing_menu_shortcut_falls_back_to_pinned_sibling(
    monkeypatch: pytest.MonkeyPatch,
    stale_appkit_menu: tuple[MacAccessibilityBackend, FakeMacServices, FakeWorkspace],
    key: str,
) -> None:
    """Without a menu match, PID-targeted input still works when AXRaise cannot focus the pinned window."""
    backend, services, workspace = stale_appkit_menu
    app, previous, *_ = workspace.applications
    services.windows = ["window-1", "window-2"]
    window_ids = {"window-1": 101, "window-2": 202}

    def activate(application: FakeRunningApplication) -> None:
        app.active = application is app
        previous.active = application is previous

    app.activation_hook = lambda: activate(app)
    previous.activation_hook = lambda: activate(previous)
    monkeypatch.setattr("mindroom.desktop.os_safety.is_macos_screen_locked", lambda: False)
    monkeypatch.setattr("mindroom.desktop.accessibility._MENU_ACTIVATION_TIMEOUT_SECONDS", 0)
    monkeypatch.setattr("mindroom.desktop.accessibility.macos_skylight.ax_window_id", lambda ref: window_ids.get(ref))
    monkeypatch.setattr("mindroom.desktop.provider.sys.platform", "darwin")
    monkeypatch.setattr(
        "mindroom.desktop.provider._macos_window_id",
        lambda _pid, _rect, *, expected_window_id: expected_window_id,
    )
    sent: list[tuple[int, int, tuple[str, ...]]] = []

    def send_key(pid: int, window_id: int, keys: tuple[str, ...], *, before_deliver: Callable[[], None]) -> None:
        if sent:
            services.focused_element = "password"  # The pinned window takes focus before delivery.
        before_deliver()
        sent.append((pid, window_id, tuple(keys)))

    monkeypatch.setattr("mindroom.desktop.macos_input.keypress_background", send_key)
    provider = object.__new__(PyAutoGuiDesktopProvider)
    provider._accessibility = backend
    pinned = backend.get_app_state("com.example.Editor", window_id=202)

    provider.keypress(app_id=pinned.app_id, state_id=pinned.state_id, keys=["command", key])

    assert sent == [(42, 202, ("command", key))]
    assert app.activation_options == previous.activation_options == ([0] if key == "v" else [])
    assert services.frontmost_calls == []
    assert services.performed_actions == ([("window-2", "AXRaise")] if key == "v" else [])
    assert services.window == "window-1"
    assert workspace.frontmostApplication() is previous

    with pytest.raises(AccessibilityError, match="no keyboard input was sent") as refused:
        provider.keypress(app_id=pinned.app_id, state_id=pinned.state_id, keys=["command", key])
    assert type(refused.value) is AccessibilityError
    assert sent == [(42, 202, ("command", key))]


def test_mac_menu_shortcut_prioritizes_edit_menu_depth_first_past_large_menus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Depth-first per-menu walk prioritizes Edit so large Bookmarks/History menus cannot starve Cmd+F."""
    backend, services, _ = _fake_mac_backend()
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    bookmarks = [f"bm-{i}" for i in range(450)]
    for bm in bookmarks:
        services.attributes[bm] = {"role": "AXMenuItem", "title": bm}
    services.attributes[("app", 42)] = {"AXMenuBar": "menubar"}
    services.attributes.update(
        {
            "menubar": {"role": "AXMenuBar", "children": UserList(["bookmarks-bar", "edit-bar"])},
            "bookmarks-bar": {"role": "AXMenuBarItem", "title": "Bookmarks", "children": UserList(["bookmarks-menu"])},
            "bookmarks-menu": {"role": "AXMenu", "children": UserList(bookmarks)},
            "edit-bar": {"role": "AXMenuBarItem", "title": "Edit", "children": UserList(["edit-menu"])},
            "edit-menu": {"role": "AXMenu", "children": UserList(["find-sub"])},
            "find-sub": {"role": "AXMenuItem", "title": "Find", "children": UserList(["find-menu"])},
            "find-menu": {"role": "AXMenu", "children": UserList(["find-item"])},
            "find-item": {"role": "AXMenuItem", "title": "Find...", "AXMenuItemCmdChar": "F"},
        },
    )
    state = backend.get_app_state("com.example.Editor")
    assert backend.perform_menu_shortcut("com.example.Editor", state.state_id, ("command", "f")) is True
    assert services.performed_actions == [("find-item", "AXPress")]


def test_mac_cold_launch_waits_for_initial_window_and_bounds_windowless_apps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """launch_app waits for a window on cold launch or unhide, skips wait when already visible, and bounds windowless apps."""
    sleeps = _fake_clock(monkeypatch, 50.0)

    backend, services, workspace = _fake_mac_backend()
    _install_fake_appkit(monkeypatch)
    workspace.applications = []
    launched = FakeRunningApplication(active=False)

    def open_app(_url: object, _cfg: FakeOpenConfiguration, handler: Callable[[object, object], None]) -> None:
        workspace.applications.append(launched)
        handler(launched, None)

    workspace.open_hook = open_app

    # 1. Cold launch: window appears on check #3 (50ms + 100ms) -> follow-up get_app_state succeeds cleanly.
    services.window, services.windows = None, []

    def create_window_on_third_check(count: int) -> None:
        if count >= 3:
            services.window, services.windows = "window-1", ["window-1"]

    services.collection_hook = create_window_on_third_check
    backend.launch_app("com.example.Editor")
    assert sleeps == [0.05, 0.1]
    services.collection_hook = None
    assert backend.get_app_state("com.example.Editor").app_id == "com.example.Editor"

    # 2. Already-running, non-hidden app with no accessible window skips the 3s wait completely.
    services.window, services.windows = None, []
    sleeps.clear()
    backend.launch_app("com.example.Editor")
    assert sleeps == []

    # 3. Already-running hidden app calls unhide() and waits for its window to appear on retry #2.
    launched.hidden = True
    services.collection_count = 0

    def restore_window_on_second_check(count: int) -> None:
        if count >= 2:
            services.window, services.windows = "window-1", ["window-1"]

    services.collection_hook = restore_window_on_second_check
    backend.launch_app("com.example.Editor")
    assert launched.unhide_calls == 1
    assert sleeps == [0.05]
    services.collection_hook = None

    # 4. Cold launch of a genuinely windowless app times out boundedly at 3.0s without raising.
    workspace.applications = []
    services.window, services.windows = None, []
    sleeps.clear()
    backend.launch_app("com.example.Editor")
    assert sleeps[:4] == [0.05, 0.1, 0.15, 0.2]
    assert round(sum(sleeps), 4) == 3.0


def test_mac_attached_sheets_discovers_axsheet_from_children_and_deduplicates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real macOS windows exposing AXSheet only via AXChildren (with AXSheets=None) are discovered and deduplicated."""
    backend, services, _ = _fake_mac_backend()
    window_ids = {"window-1": 101, "save-sheet": 36477}
    monkeypatch.setattr(
        "mindroom.desktop.accessibility.macos_skylight.ax_window_id",
        lambda ref: window_ids.get(ref),
    )
    services.attributes["window-1"]["children"] = UserList(["button", "save-sheet"])
    services.attributes["save-sheet"] = {
        "role": "AXSheet",
        "title": "Save",
        "position": SimpleNamespace(x=20, y=40),
        "size": SimpleNamespace(width=500, height=300),
        "children": UserList(["save-ok"]),
    }
    services.attributes["save-ok"] = {"role": "AXButton", "title": "Save", "enabled": True}

    # 1. AXSheets attribute absent (returns None) -> AXSheet still discovered from AXWindow.AXChildren.
    state = backend.get_app_state("com.example.Editor")
    assert state.has_attached_sheet is True
    assert len([el for el in state.elements if el.role == "AXSheet"]) == 1
    capture = backend.prepare_capture(state.app_id, state.state_id)
    assert capture.attached_sheets == (AttachedSheetCapture(window_id=36477, rect=DesktopRect(20, 40, 500, 300)),)

    # 2. AXSheet present in BOTH AXSheets and AXChildren -> deduplicated cleanly.
    services.attributes["window-1"]["sheets"] = UserList(["save-sheet"])
    both_state = backend.get_app_state("com.example.Editor")
    both_capture = backend.prepare_capture(both_state.app_id, both_state.state_id)
    assert both_capture.attached_sheets == (AttachedSheetCapture(window_id=36477, rect=DesktopRect(20, 40, 500, 300)),)


def test_mac_cmd_a_selects_all_via_ax_selected_text_range_when_background_or_xpc_panel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cmd+A falls back to AXSelectedTextRange(0, AXNumberOfCharacters) when menu items are disabled or on XPC panels."""
    backend, services, _ = _fake_mac_backend()
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    services.attributes[("app", 42)] = {"AXMenuBar": "menubar"}
    services.attributes.update(
        {
            "menubar": {"role": "AXMenuBar", "children": UserList(["edit-bar"])},
            "edit-bar": {"role": "AXMenuBarItem", "title": "Edit", "children": UserList(["edit-menu"])},
            "edit-menu": {"role": "AXMenu", "children": UserList(["select-all-disabled"])},
            "select-all-disabled": {
                "role": "AXMenuItem",
                "title": "Select All",
                "AXMenuItemCmdChar": "A",
                "enabled": False,
            },
            "text-area": {
                "role": "AXTextArea",
                "title": "Body",
                "AXNumberOfCharacters": 27,
                "settable": True,
            },
        },
    )
    services.focused_element = "text-area"

    settable_range = [True]
    orig_is_settable = services.AXUIElementIsAttributeSettable
    monkeypatch.setattr(
        services,
        "AXUIElementIsAttributeSettable",
        lambda ref, attr, unused: (
            (0, settable_range[0]) if attr == "AXSelectedTextRange" else orig_is_settable(ref, attr, unused)
        ),
    )
    services.AXValueCreate = lambda kind, rng: ("ax-range", kind, rng)  # type: ignore[attr-defined]
    services.kAXValueCFRangeType = 4  # type: ignore[attr-defined]
    services.CFRange = lambda loc, length: (loc, length)  # type: ignore[attr-defined]

    events: list[tuple[str, object]] = []
    orig_set = services.AXUIElementSetAttributeValue

    def record_set(ref: object, attr: str, value: object) -> int:
        events.append(("set", (ref, attr, value)))
        return orig_set(ref, attr, value)

    monkeypatch.setattr(services, "AXUIElementSetAttributeValue", record_set)

    state = backend.get_app_state("com.example.Editor")
    events.clear()
    target = KeyboardTarget(
        guard=lambda: events.append(("guard", None)),
        process_id=42,
        window_id=1,
        window=state.window,
    )

    # 1. Background AppKit app (AXMenuItem disabled) selects all via AXSelectedTextRange after running target() guard.
    assert backend.perform_menu_shortcut("com.example.Editor", state.state_id, ("command", "a"), target=target) is True
    assert events == [("guard", None), ("set", ("text-area", "AXSelectedTextRange", ("ax-range", 4, (0, 27))))]

    # 2. XPC Open/Save panel (allow_xpc_panel=True) also selects all via AXSelectedTextRange without pressing host menus.
    events.clear()
    backend._states[state.state_id].allow_xpc_panel = True
    assert backend.perform_menu_shortcut("com.example.Editor", state.state_id, ("command", "a"), target=target) is True
    assert events == [("guard", None), ("set", ("text-area", "AXSelectedTextRange", ("ax-range", 4, (0, 27))))]
    assert services.performed_actions == []

    # 3. Guard failure stops before AXUIElementSetAttributeValue; unsettable AXSelectedTextRange returns False.
    events.clear()

    def fail_guard() -> None:
        msg = "focus drifted"
        raise AccessibilityActionOutcomeUnknownError(msg)

    failing_target = KeyboardTarget(guard=fail_guard, process_id=42, window_id=1, window=state.window)
    with pytest.raises(AccessibilityActionOutcomeUnknownError, match="focus drifted"):
        backend.perform_menu_shortcut("com.example.Editor", state.state_id, ("command", "a"), target=failing_target)
    assert events == []

    settable_range[0] = False
    assert backend.perform_menu_shortcut("com.example.Editor", state.state_id, ("command", "a"), target=target) is False


def test_mac_axsheet_enables_xpc_panel_and_skips_host_menubar_for_shortcuts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AXSheet enables allow_xpc_panel even under host PID and skips host menus while keeping host-PID Cmd+A."""
    backend, services, _ = _fake_mac_backend()
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    window_ids = {"window-1": 81440, "filename": 81441}
    monkeypatch.setattr("mindroom.desktop.accessibility.macos_skylight.ax_window_id", lambda ref: window_ids.get(ref))
    services.AXUIElementGetPid = lambda _ref, _unused: (0, 42)  # type: ignore[attr-defined]
    services.attributes["window-1"].update(role="AXSheet", children=UserList(["filename"]))
    services.attributes["filename"] = {
        "role": "AXTextField",
        "title": "Save As:",
        "value": "report.pdf",
        "enabled": True,
        "settable": True,
        "AXNumberOfCharacters": 10,
    }
    services.attributes[("app", 42)] = {"AXMenuBar": "menubar"}
    services.attributes.update(
        {
            "menubar": {"role": "AXMenuBar", "children": UserList(["file-bar", "edit-bar"])},
            "file-bar": {"role": "AXMenuBarItem", "title": "File", "children": UserList(["file-menu"])},
            "file-menu": {"role": "AXMenu", "children": UserList(["save-item"])},
            "save-item": {"role": "AXMenuItem", "title": "Save", "AXMenuItemCmdChar": "S", "enabled": True},
            "edit-bar": {"role": "AXMenuBarItem", "title": "Edit", "children": UserList(["edit-menu"])},
            "edit-menu": {"role": "AXMenu", "children": UserList(["select-all-item"])},
            "select-all-item": {"role": "AXMenuItem", "title": "Select All", "AXMenuItemCmdChar": "A", "enabled": True},
        },
    )
    services.focused_element = "filename"
    orig_is_settable = services.AXUIElementIsAttributeSettable
    monkeypatch.setattr(
        services,
        "AXUIElementIsAttributeSettable",
        lambda ref, attr, unused: (0, True) if attr == "AXSelectedTextRange" else orig_is_settable(ref, attr, unused),
    )
    services.AXValueCreate = lambda kind, rng: ("ax-range", kind, rng)  # type: ignore[attr-defined]
    services.kAXValueCFRangeType = 4  # type: ignore[attr-defined]
    services.CFRange = lambda loc, length: (loc, length)  # type: ignore[attr-defined]

    created_app_pids: list[int] = []
    orig_create_app = services.AXUIElementCreateApplication
    monkeypatch.setattr(
        services,
        "AXUIElementCreateApplication",
        lambda pid: created_app_pids.append(pid) or orig_create_app(pid),
    )
    set_calls: list[tuple[object, str, object]] = []
    orig_set = services.AXUIElementSetAttributeValue
    monkeypatch.setattr(
        services,
        "AXUIElementSetAttributeValue",
        lambda ref, attr, value: set_calls.append((ref, attr, value)) or orig_set(ref, attr, value),
    )

    state = backend.get_app_state("com.example.Editor")
    assert backend.prepare_capture(state.app_id, state.state_id).allow_xpc_panel is True
    fallback = backend.prepare_fallback(state.app_id, state.state_id)
    assert (fallback.window_id, fallback.input_window_id, fallback.allow_xpc_panel) == (81440, 81441, True)
    kb = backend.prepare_keyboard(state.app_id, state.state_id)
    assert (kb.window_id, kb.input_window_id, kb.allow_xpc_panel) == (81440, 81441, True)

    def assert_skips_host_menus(sid: str, target_kb: KeyboardTarget, *, is_xpc: bool) -> None:
        created_app_pids.clear()
        set_calls.clear()
        assert (
            backend.perform_menu_shortcut(state.app_id, sid, ("command", "s"), target=target_kb, is_xpc_panel=is_xpc)
            is False
        )
        assert (
            backend.perform_menu_shortcut(state.app_id, sid, ("command", "a"), target=target_kb, is_xpc_panel=is_xpc)
            is True
        )
        assert services.performed_actions == []
        assert set(created_app_pids) == {42}
        assert set_calls == [("filename", "AXSelectedTextRange", ("ax-range", 4, (0, 10)))]

    # 1. AXSheet skips host menus even when is_xpc_panel=False (additive), keeping host-PID Cmd+A selection.
    assert_skips_host_menus(state.state_id, kb, is_xpc=False)

    # 2. Standalone non-sheet AXWindow (allow_xpc_panel=False) skips host menus when is_xpc_panel=True.
    backend._states[state.state_id] = replace(backend._states[state.state_id], allow_xpc_panel=False)
    xpc_target = KeyboardTarget(
        guard=lambda: None,
        process_id=42,
        window_id=81440,
        window=state.window,
        input_window_id=81441,
        allow_xpc_panel=False,
    )
    assert_skips_host_menus(state.state_id, xpc_target, is_xpc=True)

    # 3. Parent AXWindow with an attached sheet (allow_xpc_panel=True) still skips host menus even when routed to host.
    window_ids.update({"window-1": 100, "attached-sheet": 200})
    services.attributes["window-1"].update(
        role="AXWindow",
        children=UserList(["attached-sheet"]),
        sheets=UserList(["attached-sheet"]),
    )
    services.attributes["attached-sheet"] = {
        "role": "AXSheet",
        "title": "Save",
        "position": SimpleNamespace(x=100, y=100),
        "size": SimpleNamespace(width=500, height=350),
        "children": UserList(["filename"]),
    }
    parent_state = backend.get_app_state("com.example.Editor")
    parent_kb = backend.prepare_keyboard(parent_state.app_id, parent_state.state_id)
    assert parent_kb.allow_xpc_panel is True
    assert_skips_host_menus(parent_state.state_id, parent_kb, is_xpc=False)


def test_mac_xpc_sheet_propagates_input_window_id_and_allow_xpc_panel_across_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All keyboard, fallback, scroll_element, and click_element targets propagate input_window_id and allow_xpc_panel."""
    backend, services, _ = _fake_mac_backend()
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    window_ids = {"window-1": 81440, "filename": 81441, "xpc-btn": 81441}
    monkeypatch.setattr("mindroom.desktop.accessibility.macos_skylight.ax_window_id", lambda ref: window_ids.get(ref))
    services.AXUIElementGetPid = lambda _ref, _unused: (0, 42)  # type: ignore[attr-defined]
    services.attributes["window-1"].update(role="AXSheet", children=UserList(["filename", "xpc-btn"]))
    services.attributes["filename"] = {
        "role": "AXTextField",
        "title": "Save As:",
        "value": "draft.txt",
        "enabled": True,
        "settable": True,
        "position": SimpleNamespace(x=100, y=100),
        "size": SimpleNamespace(width=200, height=30),
    }
    services.attributes["xpc-btn"] = {
        "role": "AXButton",
        "title": "New Folder",
        "enabled": True,
        "position": SimpleNamespace(x=100, y=200),
        "size": SimpleNamespace(width=120, height=30),
    }
    services.actions["xpc-btn"] = UserList()
    services.focused_element = "filename"

    state = backend.get_app_state("com.example.Editor")
    field_el = next(el for el in state.elements if el.name == "Save As:")
    btn_el = next(el for el in state.elements if el.name == "New Folder")

    fallback = backend.prepare_fallback(state.app_id, state.state_id)
    assert (fallback.window_id, fallback.input_window_id, fallback.allow_xpc_panel) == (81440, 81441, True)

    kb = backend.prepare_keyboard(state.app_id, state.state_id)
    assert (kb.window_id, kb.input_window_id, kb.allow_xpc_panel) == (81440, 81441, True)

    typing = backend.prepare_typing(state.app_id, state.state_id, field_el.index)
    assert (typing.window_id, typing.input_window_id, typing.allow_xpc_panel) == (81440, 81441, True)

    el_key = backend.prepare_element_keypress(state.app_id, state.state_id, field_el.index)
    assert (el_key.window_id, el_key.input_window_id, el_key.allow_xpc_panel) == (81440, 81441, True)

    action_target = backend.element_for_action(state.app_id, state.state_id, btn_el.index)
    assert (action_target.window_id, action_target.input_window_id, action_target.allow_xpc_panel) == (
        81440,
        81441,
        True,
    )

    scroll_fallback = backend.scroll_element(state.app_id, state.state_id, btn_el.index, "down", 1)
    assert scroll_fallback is not None
    assert (scroll_fallback.window_id, scroll_fallback.input_window_id, scroll_fallback.allow_xpc_panel) == (
        81440,
        81441,
        True,
    )

    click_fallback = backend.click_element(state.app_id, state.state_id, btn_el.index)
    assert click_fallback is not None
    assert (click_fallback.window_id, click_fallback.input_window_id, click_fallback.allow_xpc_panel) == (
        81440,
        81441,
        True,
    )


def _assert_menu_checks_secure_focus_after_raising_sibling(
    monkeypatch: pytest.MonkeyPatch,
    backend: MacAccessibilityBackend,
    services: FakeMacServices,
    workspace: FakeWorkspace,
) -> None:
    services.attributes["password"]["AXWindow"] = "window-1"
    services.attributes["field-2"] = {"role": "AXTextField", "AXWindow": "window-2"}
    next_window_focus = "field-2"
    services.focused_element = "password"

    # Non-focused sibling window-2 must not inherit window-1's input_window_id or skip host AXMenuBar shortcuts.
    state_2 = backend.get_app_state("com.example.Editor", window_id=202)
    kb_2 = backend.prepare_keyboard(state_2.app_id, state_2.state_id)
    assert (kb_2.window_id, kb_2.input_window_id, kb_2.allow_xpc_panel) == (202, None, False)
    perform_action = services.AXUIElementPerformAction

    def press_save_on_key_window(ref: object, action: str) -> int:
        if action == "AXRaise":
            assert isinstance(ref, str)
            services.window = ref
            services.focused_element = next_window_focus if ref == "window-2" else "password"
        if action == "AXPress":
            assert workspace.frontmostApplication() is workspace.applications[0]
            assert services.window == "window-2"
        return perform_action(ref, action)

    monkeypatch.setattr(services, "AXUIElementPerformAction", press_save_on_key_window)
    assert backend.perform_menu_shortcut(state_2.app_id, state_2.state_id, ("command", "s"), target=kb_2) is True
    assert services.performed_actions == [("window-2", "AXRaise"), ("save-item", "AXPress"), ("window-1", "AXRaise")]

    # A previously focused sibling password field must not block the shortcut, but one in window-2 must.
    next_window_focus = "password"
    services.performed_actions.clear()
    with pytest.raises(AccessibilityError, match="no keyboard input was sent"):
        backend.perform_menu_shortcut(state_2.app_id, state_2.state_id, ("command", "s"), target=kb_2)
    assert services.performed_actions == [("window-2", "AXRaise"), ("window-1", "AXRaise")]


@pytest.mark.parametrize("active", [True, False])
def test_mac_prepare_keyboard_ignores_sibling_window_focus_and_keeps_attached_sheet_focus(
    monkeypatch: pytest.MonkeyPatch,
    active: bool,
) -> None:
    """prepare_keyboard does not leak a sibling host window's focused element window_id, while keeping attached sheet focus."""
    monkeypatch.setattr("mindroom.desktop.os_safety.is_macos_screen_locked", lambda: False)
    backend, services, workspace = _fake_mac_backend()
    app = workspace.applications[0]
    app.active = active
    previous = FakeRunningApplication(pid=7, active=not active, bundle_id="com.example.Previous")
    workspace.applications.append(previous)
    app.activation_hook = lambda: (setattr(app, "active", True), setattr(previous, "active", False))
    previous.activation_hook = lambda: (setattr(app, "active", False), setattr(previous, "active", True))
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    window_ids = {"window-1": 101, "window-2": 202, "field-1": 101, "save-sheet": 81440, "filename": 81441}
    monkeypatch.setattr("mindroom.desktop.accessibility.macos_skylight.ax_window_id", lambda ref: window_ids.get(ref))
    services.windows = ["window-1", "window-2"]
    services.attributes["window-1"]["children"] = UserList(["field-1"])
    services.attributes["field-1"] = {
        "role": "AXTextField",
        "title": "Doc 1",
        "enabled": True,
        "settable": True,
        "AXWindow": "window-1",
    }
    services.attributes[("app", 42)] = {"AXMenuBar": "menubar"}
    services.attributes.update(
        {
            "menubar": {"role": "AXMenuBar", "children": UserList(["file-bar"])},
            "file-bar": {"role": "AXMenuBarItem", "title": "File", "children": UserList(["file-menu"])},
            "file-menu": {"role": "AXMenu", "children": UserList(["save-item"])},
            "save-item": {"role": "AXMenuItem", "title": "Save", "AXMenuItemCmdChar": "S", "enabled": True},
        },
    )
    with monkeypatch.context() as patch:
        _assert_menu_checks_secure_focus_after_raising_sibling(patch, backend, services, workspace)
    assert workspace.frontmostApplication() is (app if active else previous)

    # Same-window focus keeps input_window_id.
    services.focused_element = "field-1"
    state_1 = backend.get_app_state("com.example.Editor", window_id=101)
    kb_1 = backend.prepare_keyboard(state_1.app_id, state_1.state_id)
    assert (kb_1.window_id, kb_1.input_window_id, kb_1.allow_xpc_panel) == (101, 101, False)

    # Attached sheet whose focused control reports AXWindow=save-sheet still resolves input_window_id on parent window-1.
    services.attributes["window-1"]["sheets"] = UserList(["save-sheet"])
    services.attributes["save-sheet"] = {
        "role": "AXSheet",
        "title": "Save",
        "position": SimpleNamespace(x=200, y=120),
        "size": SimpleNamespace(width=500, height=350),
        "children": UserList(["filename"]),
    }
    services.attributes["filename"] = {
        "role": "AXTextField",
        "title": "Save As:",
        "enabled": True,
        "settable": True,
        "AXWindow": "save-sheet",
    }
    services.focused_element = "filename"
    state_with_sheet = backend.get_app_state("com.example.Editor", window_id=101)
    kb_sheet = backend.prepare_keyboard(state_with_sheet.app_id, state_with_sheet.state_id)
    assert (kb_sheet.window_id, kb_sheet.input_window_id, kb_sheet.allow_xpc_panel) == (101, 81441, True)


def test_mac_ax_derived_child_window_id_on_sheet_full_screenshot_and_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AXSheet derives and caches input_window_id strictly from its own AX tree without leaking onto parent windows."""
    backend, services, _ = _fake_mac_backend()
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    window_ids: dict[object, int] = {"window-1": 81440, "filename": 81441}
    child_wid_lookups = [0]

    def fake_ax_window_id(ref: object) -> int | None:
        if ref == "filename":
            child_wid_lookups[0] += 1
        return window_ids.get(ref)

    monkeypatch.setattr("mindroom.desktop.accessibility.macos_skylight.ax_window_id", fake_ax_window_id)
    services.AXUIElementGetPid = lambda _ref, _unused: (0, 42)  # type: ignore[attr-defined]
    services.attributes["window-1"].update(role="AXSheet", children=UserList(["filename"]))
    services.attributes["filename"] = {
        "role": "AXTextField",
        "title": "Save As:",
        "enabled": True,
        "settable": True,
        "position": SimpleNamespace(x=100, y=100),
        "size": SimpleNamespace(width=200, height=30),
    }
    services.focused_element = None

    # 1. Full-tree AXSheet without AXFocusedUIElement derives input_window_id once and caches it across repeated calls.
    full_state = backend.get_app_state("com.example.Editor")
    assert child_wid_lookups[0] == 0
    full_fb = backend.prepare_fallback(full_state.app_id, full_state.state_id)
    assert (full_fb.window_id, full_fb.input_window_id, full_fb.allow_xpc_panel) == (81440, 81441, True)
    assert child_wid_lookups[0] == 1
    full_kb = backend.prepare_keyboard(full_state.app_id, full_state.state_id)
    assert (full_kb.window_id, full_kb.input_window_id, full_kb.allow_xpc_panel) == (81440, 81441, True)
    assert child_wid_lookups[0] == 1

    # 1b. A confirmed host-owned focused accessory control (ax_window_id == base wid 81440) is NOT overridden to XPC 81441.
    window_ids["accessory"] = 81440
    services.attributes["accessory"] = {"role": "AXTextField", "title": "Format", "AXWindow": "window-1"}
    services.focused_element = "accessory"
    accessory_kb = backend.prepare_keyboard(full_state.app_id, full_state.state_id)
    assert (accessory_kb.window_id, accessory_kb.input_window_id) == (81440, 81440)
    services.focused_element = None

    # 2. Screenshot-only (tree_captured=False) AXSheet derives input_window_id from direct AXChildren without _flatten_tree.
    child_wid_lookups[0] = 0
    shot_state = backend.get_app_state("com.example.Editor", include_elements=False)
    orig_flatten = backend._flatten_tree
    monkeypatch.setattr(
        backend,
        "_flatten_tree",
        lambda _root: pytest.fail("screenshot-only fallback must not walk _flatten_tree"),
    )
    shot_fb = backend.prepare_fallback(shot_state.app_id, shot_state.state_id, allow_window_fallback=True)
    shot_kb = backend.prepare_keyboard(shot_state.app_id, shot_state.state_id, allow_window_fallback=True)
    assert (shot_fb.window_id, shot_fb.input_window_id, shot_fb.allow_xpc_panel) == (81440, 81441, True)
    assert (shot_kb.window_id, shot_kb.input_window_id, shot_kb.allow_xpc_panel) == (81440, 81441, True)
    assert child_wid_lookups[0] == 1
    monkeypatch.setattr(backend, "_flatten_tree", orig_flatten)

    # 3. Ordinary in-process AXSheet (all children share sheet wid=81440) yields input_window_id=None.
    window_ids["filename"] = 81440
    inproc_state = backend.get_app_state("com.example.Editor")
    inproc_fb = backend.prepare_fallback(inproc_state.app_id, inproc_state.state_id)
    inproc_kb = backend.prepare_keyboard(inproc_state.app_id, inproc_state.state_id)
    assert (inproc_fb.window_id, inproc_fb.input_window_id) == (81440, None)
    assert (inproc_kb.window_id, inproc_kb.input_window_id) == (81440, None)


def test_mac_non_panel_and_parent_windows_skip_child_window_id_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ordinary AXWindows pay zero child-window IPCs and parent windows with sheets do not leak sheet IDs to fallback."""
    backend, services, _ = _fake_mac_backend()
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    window_ids: dict[object, int] = {"window-1": 100, "save-sheet": 81440, "filename": 81441}
    child_wid_lookups = [0]

    def fake_ax_window_id(ref: object) -> int | None:
        if ref == "filename":
            child_wid_lookups[0] += 1
        return window_ids.get(ref)

    monkeypatch.setattr("mindroom.desktop.accessibility.macos_skylight.ax_window_id", fake_ax_window_id)
    services.AXUIElementGetPid = lambda _ref, _unused: (0, 42)  # type: ignore[attr-defined]
    services.attributes["filename"] = {
        "role": "AXTextField",
        "title": "Save As:",
        "enabled": True,
        "settable": True,
        "position": SimpleNamespace(x=100, y=100),
        "size": SimpleNamespace(width=200, height=30),
    }
    services.focused_element = None

    # 1. Ordinary non-panel AXWindow (allow_xpc_panel=False) skips child window ID scanning completely (0 child IPCs).
    services.attributes["window-1"].update(role="AXWindow", children=UserList(["filename"]), sheets=UserList())
    normal_state = backend.get_app_state("com.example.Editor")
    normal_fb = backend.prepare_fallback(normal_state.app_id, normal_state.state_id)
    normal_kb = backend.prepare_keyboard(normal_state.app_id, normal_state.state_id)
    assert (normal_fb.window_id, normal_fb.input_window_id, normal_fb.allow_xpc_panel) == (100, None, False)
    assert (normal_kb.window_id, normal_kb.input_window_id, normal_kb.allow_xpc_panel) == (100, None, False)
    assert child_wid_lookups[0] == 0

    # 2. Parent AXWindow with an attached sheet does NOT leak the sheet's window_id onto prepare_fallback.
    services.attributes["window-1"].update(children=UserList(["save-sheet"]), sheets=UserList(["save-sheet"]))
    services.attributes["save-sheet"] = {
        "role": "AXSheet",
        "title": "Save",
        "position": SimpleNamespace(x=100, y=100),
        "size": SimpleNamespace(width=500, height=350),
        "children": UserList(["filename"]),
    }
    parent_state = backend.get_app_state("com.example.Editor")
    parent_fb = backend.prepare_fallback(parent_state.app_id, parent_state.state_id)
    assert (parent_fb.window_id, parent_fb.input_window_id, parent_fb.allow_xpc_panel) == (100, None, True)
    assert child_wid_lookups[0] == 0
