"""Cross-platform unit tests for macOS AX v2: Electron detection/teardown, batched IPC, rich input, and ImageIO."""

# ruff: noqa: N802, N815

from __future__ import annotations

import io
import sys
import time
from collections import OrderedDict, UserList
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import pytest
from PIL import Image

from mindroom.custom_tools.desktop import _action_parameters, _AppArguments
from mindroom.desktop import macos_imageio, macos_input, macos_paste, macos_secure_input, macos_skylight
from mindroom.desktop import provider as desktop_provider
from mindroom.desktop.accessibility import (
    _MAX_ACCESSIBILITY_ELEMENTS,
    _VALUE_VERIFICATION_ATTEMPTS,
    AccessibilityActionOutcomeUnknownError,
    AccessibilityBlockingSheetError,
    AccessibilityElement,
    AccessibilityError,
    AccessibilityState,
    AccessibilityWindowChangedError,
    DesktopRect,
    InputDestination,
    KeyboardTarget,
    _bounded_public_text,
    _MacAccessibilityBackend,
    desktop_app_scope,
    matches_wait_condition,
)
from mindroom.desktop.bridge import DesktopBridge, DesktopBridgePolicy, DesktopControllerPolicy
from mindroom.desktop.command_journal import controller_journal_key
from mindroom.desktop.displays import DisplayGeometry
from mindroom.desktop.gui_actions import execute_batch_step, execute_fallback_control, execute_semantic_control
from mindroom.desktop.input import normalize_click_modifiers, normalize_key_chord
from mindroom.desktop.macos_ax_activation import AXEnablementTracker
from mindroom.desktop.macos_ax_helpers import read_element_attributes
from mindroom.desktop.os_safety import DesktopGUIError, DisplaySleepAssertion, UserInterruptedError
from mindroom.desktop.protocol import (
    _MAX_BATCH_TOTAL_WAIT_MS,
    DesktopProtocolError,
    DesktopResponse,
    batch_duration_ms,
    validate_batch_steps,
)
from mindroom.desktop.provider import (
    DesktopProviderError,
    LocalDesktopProvider,
    _capture_macos_window,
)
from mindroom.matrix.device_identity import PinnedMatrixDevice
from tests.desktop_helpers import APP_ID, FakeProvider, SyntheticDesktopBridge, _command, virtual_ax_clock
from tests.desktop_helpers import synthetic_macos_input as synthetic_macos_input  # noqa: PLC0414
from tests.test_desktop_accessibility import (
    FakeMacServices,
    FakeRunningApplication,
    FakeWorkspace,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from mindroom.desktop.accessibility import DesktopAppScope, EditorValueSample


class _BatchedMacServices(FakeMacServices):
    """FakeMacServices subclass exposing AXUIElementCopyMultipleAttributeValues, AXValueCreate, and AXParent."""

    kAXParentAttribute = "parent"
    kAXSelectedAttribute = "selected"
    kAXBusyAttribute = "busy"
    kAXPlaceholderValueAttribute = "placeholder"
    kAXTitleUIElementAttribute = "title_ui_element"
    kAXSelectedTextRangeAttribute = "AXSelectedTextRange"
    kAXNumberOfCharactersAttribute = "AXNumberOfCharacters"
    kAXValueCFRangeType = 4
    kAXValueAXErrorType = 5
    _AX_VALUE_TYPE_ID = 42

    class _AXErrorSentinel:
        pass

    class _NonAXValueCFObject:
        """Simulates a non-AXValue CF/ObjC object (e.g. NSDate/NSURL/AXUIElementRef) that crashes AXValueGetType."""

    def __init__(self) -> None:
        super().__init__()
        self.multi_calls: list[tuple[object, list[str]]] = []
        self.single_attr_calls: list[tuple[object, str]] = []
        self.set_attribute_calls: list[tuple[object, str, object]] = []
        self.settable_attributes: dict[object, set[str]] = {}
        self.action_errors: dict[tuple[object, str], int] = {}
        self.action_hooks: dict[tuple[object, str], Any] = {}
        self.enable_multi = True
        self.multi_error = 0

    @classmethod
    def AXValueGetTypeID(cls) -> int:
        return cls._AX_VALUE_TYPE_ID

    @classmethod
    def CFGetTypeID(cls, value: object) -> int:
        if isinstance(value, cls._AXErrorSentinel):
            return cls._AX_VALUE_TYPE_ID
        if isinstance(value, SimpleNamespace) and hasattr(value, "kind"):
            return cls._AX_VALUE_TYPE_ID
        return 99

    @classmethod
    def AXValueGetType(cls, value: object) -> int:
        if cls.CFGetTypeID(value) != cls._AX_VALUE_TYPE_ID:
            msg = "AXValueGetType must never be called on non-AXValue CoreFoundation objects!"
            raise AssertionError(msg)
        if isinstance(value, cls._AXErrorSentinel):
            return cls.kAXValueAXErrorType
        return 0

    @staticmethod
    def CFRange(location: int, length: int) -> SimpleNamespace:
        return SimpleNamespace(location=location, length=length)

    @staticmethod
    def AXValueCreate(kind: int, value: object) -> SimpleNamespace:
        return SimpleNamespace(kind=kind, value=value)

    def AXUIElementCopyMultipleAttributeValues(
        self,
        reference: object,
        attributes: list[str],
        _options: int,
        _unused: object,
    ) -> tuple[int, list[object]]:
        self.multi_calls.append((reference, list(attributes)))
        if not self.enable_multi:
            return -25204, []
        if self.multi_error != 0:
            return self.multi_error, []
        node = self.attributes.get(reference, {})
        values: list[object] = []
        for attr in attributes:
            if attr in node:
                values.append(node[attr])
            else:
                values.append(self._AXErrorSentinel())
        return 0, values

    def AXUIElementCopyAttributeValue(
        self,
        reference: object,
        attribute: str,
        _unused: object,
    ) -> tuple[int, object | None]:
        self.single_attr_calls.append((reference, attribute))
        return super().AXUIElementCopyAttributeValue(reference, attribute, _unused)

    def AXUIElementIsAttributeSettable(
        self,
        reference: object,
        attribute: str,
        _unused: object,
    ) -> tuple[int, bool]:
        if reference in self.settable_attributes:
            return 0, attribute in self.settable_attributes[reference]
        return super().AXUIElementIsAttributeSettable(reference, attribute, _unused)

    def AXUIElementSetAttributeValue(self, reference: object, attribute: str, value: object) -> int:
        self.set_attribute_calls.append((reference, attribute, value))
        if attribute == "AXSelectedText" and self.apply_value_updates:
            self.attributes[reference]["value"] = value
        return super().AXUIElementSetAttributeValue(reference, attribute, value)

    def AXUIElementPerformAction(self, reference: object, action: str) -> int:
        self.performed_actions.append((reference, action))
        hook = self.action_hooks.get((reference, action))
        if callable(hook):
            hook()
        return self.action_errors.get((reference, action), 0)


def _batched_backend() -> tuple[_MacAccessibilityBackend, _BatchedMacServices, FakeWorkspace]:
    application = FakeRunningApplication()
    services = _BatchedMacServices()
    workspace = FakeWorkspace(application)
    backend = object.__new__(_MacAccessibilityBackend)
    backend._allowed_app_ids = frozenset({"com.example.Editor"})
    backend._screen_size = lambda: (1920, 1080)
    backend._services = services
    backend._workspace = workspace
    backend._states = OrderedDict()
    backend._ax_tracker = AXEnablementTracker.create()
    backend._ax_enabled_pids = backend._ax_tracker.enabled_pids
    return backend, services, workspace


# ---------------------------------------------------------------------------
# 1. Electron / Chromium AX activation & teardown cleanup
# ---------------------------------------------------------------------------


def test_electron_and_cef_framework_detection_enables_ax_and_resets_on_teardown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Apps embedding Electron or CEF frameworks are detected by bundle path, cached, and reset cleanly."""
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    electron_bundle = tmp_path / "ChatClient.app"
    (electron_bundle / "Contents" / "Frameworks" / "Electron Framework.framework").mkdir(parents=True)
    cef_bundle = tmp_path / "MusicPlayer.app"
    (cef_bundle / "Contents" / "Frameworks" / "Chromium Embedded Framework.framework").mkdir(parents=True)

    backend, services, workspace = _batched_backend()
    backend._allowed_app_ids = frozenset({"com.example.ChatClient", "com.example.MusicPlayer", "com.example.NativeApp"})

    # Electron app: bundle URL exposed via NSURL.path(), AXManualAccessibility succeeds.
    electron_app = FakeRunningApplication(
        pid=101,
        bundle_id="com.example.ChatClient",
        bundle_url=SimpleNamespace(path=lambda: str(electron_bundle)),
        launch_date=10.0,
    )
    # CEF app: bundle URL exposed as file:// URL, AXManualAccessibility unsupported -> AXEnhancedUserInterface fallback.
    cef_app = FakeRunningApplication(
        pid=202,
        bundle_id="com.example.MusicPlayer",
        bundle_url=f"file://{cef_bundle}",
        launch_date=20.0,
    )
    # Already-enabled Electron app (e.g. VoiceOver active): must NOT be reset on teardown.
    already_enabled_app = FakeRunningApplication(
        pid=303,
        bundle_id="com.example.ChatClient",
        bundle_url=str(electron_bundle),
        launch_date=30.0,
    )
    # Rich native app (> 2 interactive nodes, no Electron/CEF framework): never touched.
    native_app = FakeRunningApplication(
        pid=404,
        bundle_id="com.example.NativeApp",
        bundle_url=str(tmp_path / "Native.app"),
        launch_date=40.0,
    )

    workspace.applications = [electron_app, cef_app, native_app]
    backend.get_app_state("com.example.ChatClient")
    backend.get_app_state("com.example.ChatClient")
    assert services.app_attribute_calls == [(("app", 101), "AXManualAccessibility", True)]

    services.app_attribute_calls.clear()
    services.app_attribute_errors["AXManualAccessibility"] = -25205
    backend.get_app_state("com.example.MusicPlayer")
    assert services.app_attribute_calls == [
        (("app", 202), "AXManualAccessibility", True),
        (("app", 202), "AXEnhancedUserInterface", True),
    ]

    # Rich native app with 3 interactive buttons skips AXManualAccessibility / AXEnhancedUserInterface entirely.
    services.app_attribute_calls.clear()
    services.app_attribute_errors.clear()
    services.attributes["window-1"]["children"] = UserList(["b1", "b2", "b3"])
    for key in ("b1", "b2", "b3"):
        services.attributes[key] = {"role": "AXButton", "title": key, "enabled": True}
    backend.get_app_state("com.example.NativeApp")
    assert services.app_attribute_calls == []

    # Pre-enabled app (prior AXManualAccessibility == True) is neither written nor reset.
    services.attributes[("app", 303)] = {"AXManualAccessibility": True}
    workspace.applications = [already_enabled_app]
    backend.get_app_state("com.example.ChatClient")
    assert services.app_attribute_calls == []

    # Teardown resets ONLY pids we flipped that are still running with matching launchDate.
    services.app_attribute_calls.clear()
    workspace.applications = [electron_app, cef_app, already_enabled_app]
    reset_count = backend.reset_ax_enablements()
    assert reset_count == 2
    assert services.app_attribute_calls == [
        (("app", 101), "AXManualAccessibility", False),
        (("app", 202), "AXEnhancedUserInterface", False),
    ]

    # Calling reset_ax_enablements() again is a safe no-op.
    services.app_attribute_calls.clear()
    assert backend.reset_ax_enablements() == 0
    assert services.app_attribute_calls == []


def test_sparse_tree_probe_enables_unlisted_app_and_rewalks_immediately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unlisted app returning <= 2 interactive nodes probes AXManualAccessibility and re-walks once."""
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    backend, services, workspace = _batched_backend()
    backend._allowed_app_ids = frozenset({"com.example.UnlistedWebApp"})
    workspace.applications = [
        FakeRunningApplication(pid=77, bundle_id="com.example.UnlistedWebApp", bundle_url=None, launch_date=5.0),
    ]
    services.attributes["window-1"]["children"] = UserList(["web-area"])
    services.attributes["web-area"] = {"role": "AXWebArea", "children": UserList([])}

    orig_set = services.AXUIElementSetAttributeValue

    def populate_on_manual_ax(reference: object, attribute: str, value: object) -> int:
        res = orig_set(reference, attribute, value)
        if reference == ("app", 77) and attribute == "AXManualAccessibility" and value is True:
            services.attributes["web-area"]["children"] = UserList(["compose", "send", "attach"])
            for btn in ("compose", "send", "attach"):
                services.attributes[btn] = {"role": "AXButton", "title": btn.title(), "enabled": True}
        return res

    services.AXUIElementSetAttributeValue = populate_on_manual_ax  # type: ignore[method-assign]

    state = backend.get_app_state("com.example.UnlistedWebApp")
    assert [el.name for el in state.elements if el.role == "AXButton"] == ["Compose", "Send", "Attach"]
    assert services.app_attribute_calls == [(("app", 77), "AXManualAccessibility", True)]

    # PID reuse (different launch_date) prevents stale reset on teardown.
    services.app_attribute_calls.clear()
    workspace.applications = [
        FakeRunningApplication(pid=77, bundle_id="com.example.OtherApp", bundle_url=None, launch_date=99.0),
    ]
    assert backend.reset_ax_enablements() == 0
    assert services.app_attribute_calls == []


def test_bridge_close_resets_provider_ax_enablements(tmp_path: Path) -> None:
    """DesktopBridge.close() triggers provider.close() so tracked AX enablements are cleaned up."""
    closed: list[str] = []

    class _TrackingProvider(FakeProvider):
        def close(self) -> None:
            closed.append("closed")

    controller = PinnedMatrixDevice("@controller:example.org", "CTRL", "ed25519key")
    policy = DesktopBridgePolicy(
        controller=controller,
        controllers=(
            DesktopControllerPolicy(
                controller=controller,
                allowed_requester_ids=frozenset({"@alice:example.org"}),
                allowed_agent_names=frozenset({"assistant"}),
            ),
        ),
        allowed_requester_ids=frozenset({"@alice:example.org"}),
        allowed_agent_names=frozenset({"assistant"}),
        allowed_app_ids=frozenset({APP_ID}),
    )
    bridge = DesktopBridge(
        client=SimpleNamespace(),  # type: ignore[arg-type]
        policy=policy,
        provider=_TrackingProvider(),
        journal_path=tmp_path / "journal.sqlite",
    )
    bridge.close()
    assert closed == ["closed"]

    # Even if provider.close() raises, DesktopBridge.close() still closes _journal via try/finally.
    class _ExplodingCloseProvider(FakeProvider):
        def close(self) -> None:
            msg = "AX teardown boom"
            raise RuntimeError(msg)

    journal_closed = False
    bridge2 = DesktopBridge(
        client=SimpleNamespace(),  # type: ignore[arg-type]
        policy=policy,
        provider=_ExplodingCloseProvider(),
        journal_path=tmp_path / "journal-2.sqlite",
    )
    orig_journal_close = bridge2._journal.close

    def _track_close() -> None:
        nonlocal journal_closed
        journal_closed = True
        orig_journal_close()

    bridge2._journal.close = _track_close  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="AX teardown boom"):
        bridge2.close()
    assert journal_closed is True

    # Tool layer rejects scroll(element_ref=..., pages=2) without direction (matching batch validation).
    with pytest.raises(ValueError, match="scroll pages requires direction"):
        _action_parameters(
            "scroll",
            _AppArguments(app=APP_ID, state_id="s1", element_ref="abcd1234", pages=2),
        )
    assert _action_parameters(
        "scroll",
        _AppArguments(app=APP_ID, state_id="s1", element_ref="abcd1234"),
    ) == {"app": APP_ID, "state_id": "s1", "element_ref": "abcd1234"}


# ---------------------------------------------------------------------------
# 2. Batched Mach IPC & Semantic Condensation
# ---------------------------------------------------------------------------


def test_batched_mach_ipc_reads_core_attributes_in_one_call_and_hides_secure_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AXUIElementCopyMultipleAttributeValues reads all 15 attributes per node in 1 IPC and scrubs secure fields."""
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    backend, services, _ = _batched_backend()
    services.app_attribute_errors["AXManualAccessibility"] = -25205
    services.attributes["window-1"]["children"] = UserList(["search", "tab", "spinner", "password"])
    services.attributes["search"] = {
        "role": "AXTextField",
        "title": "Search",
        "value": "",
        "placeholder": "Filter messages...",
        "focused": True,
        "enabled": True,
        "position": SimpleNamespace(x=20, y=40),
        "size": SimpleNamespace(width=200, height=28),
    }
    services.attributes["tab"] = {
        "role": "AXTab",
        "title": "General",
        "selected": True,
        "enabled": True,
    }
    services.attributes["spinner"] = {
        "role": "AXButton",
        "title": "Syncing",
        "busy": True,
        "value": "in progress",
        "placeholder": "ignored-when-value-present",
        "enabled": True,
    }
    services.attributes["password"]["placeholder"] = "secret-placeholder"

    stored = backend._collect_app_state("com.example.Editor", state_id="s-batch")

    # One batched IPC call per element, zero single-attribute reads for core properties on those nodes.
    multi_refs = [ref for ref, _attrs in services.multi_calls]
    assert multi_refs.count("search") == 1
    assert multi_refs.count("tab") == 1
    assert multi_refs.count("spinner") == 1
    assert multi_refs.count("password") == 1
    assert all(len(attrs) == 15 for _ref, attrs in services.multi_calls)
    single_on_search = [attr for ref, attr in services.single_attr_calls if ref == "search"]
    assert not (
        set(single_on_search)
        & {
            "title",
            "description",
            "help",
            "identifier",
            "value",
            "enabled",
            "focused",
            "selected",
            "placeholder",
            "position",
            "size",
            "busy",
        }
    )
    # Also verify graceful fallback when AXUIElementCopyMultipleAttributeValues fails.
    services.enable_multi = False
    fallback_stored = backend._collect_app_state("com.example.Editor", state_id="s-fallback")
    assert any(
        el.name == "Search" and el.focused and el.placeholder == "Filter messages..."
        for el in fallback_stored.public.elements
    )

    serialized = {item["name"]: item for item in stored.public.to_result()["elements"]}  # type: ignore[index]
    assert serialized["Search"]["focused"] is True
    assert serialized["Search"]["placeholder"] == "Filter messages..."
    assert "selected" not in serialized["Search"]
    assert "busy" not in serialized["Search"]
    assert serialized["General"]["selected"] is True
    assert serialized["Syncing"]["busy"] is True
    assert "placeholder" not in serialized["Syncing"]
    assert "value" not in serialized["Password"]
    assert "placeholder" not in serialized["Password"]

    # Query matches placeholder text too.
    filtered = backend.get_app_state("com.example.Editor", query="filter messages")
    assert [el.name for el in filtered.elements] == ["Search"]


def test_title_ui_element_linking_and_flatten_into_selectable_ancestor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AXTitleUIElement populates unnamed controls, and passive child AXStaticText flattens into selectable ancestors."""
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    backend, services, _ = _batched_backend()
    services.app_attribute_errors["AXManualAccessibility"] = -25205
    services.attributes["window-1"]["children"] = UserList(
        ["label-el", "email-input", "row-item", "dup-btn", "actionable-text-btn", "standalone-text"],
    )
    services.attributes["label-el"] = {"role": "AXStaticText", "value": "Work Email"}
    services.attributes["email-input"] = {
        "role": "AXTextField",
        "title_ui_element": "label-el",
        "help": "Fallback help",
        "enabled": True,
    }
    # Unnamed AXRow with AXPress + nested group -> two AXStaticText children: flattened into AXRow name!
    services.attributes["row-item"] = {
        "role": "AXRow",
        "children": UserList(["row-group"]),
        "enabled": True,
    }
    services.actions["row-item"] = UserList(["AXPress"])
    services.attributes["row-group"] = {
        "role": "AXGroup",
        "children": UserList(["row-title", "row-meta"]),
    }
    services.attributes["row-title"] = {"role": "AXStaticText", "value": "Design Review"}
    services.attributes["row-meta"] = {"role": "AXStaticText", "value": "3 unread"}
    # Button whose AXStaticText repeats its own title: deduplicated and omitted!
    services.attributes["dup-btn"] = {
        "role": "AXButton",
        "title": "Submit",
        "children": UserList(["dup-label"]),
    }
    services.attributes["dup-label"] = {"role": "AXStaticText", "value": "Submit"}
    # Button whose AXStaticText HAS an interactive action: kept as its own child!
    services.attributes["actionable-text-btn"] = {
        "role": "AXButton",
        "title": "Card",
        "children": UserList(["inner-action-text"]),
    }
    services.attributes["inner-action-text"] = {"role": "AXStaticText", "value": "Details"}
    services.actions["inner-action-text"] = UserList(["AXPress"])
    # Standalone AXStaticText directly under AXWindow: NOT flattened into AXWindow!
    services.attributes["standalone-text"] = {"role": "AXStaticText", "value": "Status OK"}

    stored = backend._collect_app_state("com.example.Editor", state_id="s-condense")
    by_role_name = [(el.role, el.name, el.value) for el in stored.public.elements]
    assert ("AXTextField", "Work Email", None) in by_role_name
    assert ("AXRow", "Design Review 3 unread", None) in by_role_name
    assert ("AXButton", "Submit", None) in by_role_name
    assert not any(
        el.role == "AXStaticText" and el.value in {"Design Review", "3 unread", "Submit"}
        for el in stored.public.elements
    )
    assert any(el.role == "AXStaticText" and el.value == "Details" for el in stored.public.elements)
    assert any(el.role == "AXStaticText" and el.value == "Status OK" for el in stored.public.elements)


@pytest.mark.parametrize("grafted", [False, True])
def test_focus_tree_preserved_under_truncation_and_ignores_foreign_window_focus(
    monkeypatch: pytest.MonkeyPatch,
    grafted: bool,
) -> None:
    """Fitting keeps AXFocusedUIElement whether collected in breadth order or grafted."""
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    backend, services, _ = _batched_backend()
    services.app_attribute_errors["AXManualAccessibility"] = -25205

    breadth = _MAX_ACCESSIBILITY_ELEMENTS + 20 if grafted else _MAX_ACCESSIBILITY_ELEMENTS // 2
    many_children = [f"item-{i}" for i in range(breadth)]
    many_children.append("deep-container")
    services.attributes["window-1"]["children"] = UserList(many_children)
    for i in range(breadth):
        services.attributes[f"item-{i}"] = {
            "role": "AXButton",
            "title": f"Item {i} " + "🌿" * 140,
            "parent": "window-1",
        }
    services.attributes["deep-container"] = {
        "role": "AXGroup",
        "title": "Composer",
        "parent": "window-1",
        "children": UserList(["focused-editor"]),
    }
    services.attributes["focused-editor"] = {
        "role": "AXTextArea",
        "title": "Message Body",
        "settable": True,
        "parent": "deep-container",
    }
    services.focused_element = "focused-editor"

    stored = backend._collect_app_state("com.example.Editor", state_id="s-trunc")
    assert stored.public.truncated is grafted
    assert len(stored.public.elements) == min(breadth + 3, _MAX_ACCESSIBILITY_ELEMENTS)
    # Referential integrity: every index matches its position and every parent_index < index.
    for position, el in enumerate(stored.public.elements):
        assert el.index == position
        if el.parent_index is not None:
            assert 0 <= el.parent_index < position

    composer = next(el for el in stored.public.elements if el.name == "Composer")
    focused_el = next(el for el in stored.public.elements if el.name == "Message Body")
    fitted = DesktopBridge._fit_observed_state(
        _command("get_app_state", parameters={"app": APP_ID}),
        {},
        observed_state=stored.public,
        mode="tree",
        screenshot=None,
    )
    assert fitted is not None
    assert len(fitted[0].elements) < len(stored.public.elements)
    assert any(el.index == focused_el.index and el.focused for el in fitted[0].elements)
    assert composer in fitted[0].elements
    assert focused_el.parent_index == composer.index
    assert composer.parent_index == 0
    assert stored.references[focused_el.index] == "focused-editor"
    assert stored.identities[focused_el.index].ancestors == ("window-1", "deep-container")

    # Foreign window focused element must NOT be spliced into window-1.
    services.attributes["other-win"] = {"role": "AXWindow", "title": "Other"}
    services.attributes["foreign-field"] = {"role": "AXTextField", "title": "Foreign", "parent": "other-win"}
    services.focused_element = "foreign-field"
    stored_foreign = backend._collect_app_state("com.example.Editor", state_id="s-trunc-2")
    assert not any(el.name == "Foreign" for el in stored_foreign.public.elements)


def test_snapshot_never_exposes_pressable_menu_bar_refs_and_guards_ax_value_type_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Snapshots never query AXMenuBar or emit pressable menu refs, and CFGetTypeID guards AXValueGetType."""
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    backend, services, _ = _batched_backend()
    services.app_attribute_errors["AXManualAccessibility"] = -25205
    services.attributes[("app", 42)] = {"AXMenuBar": "menubar"}
    services.attributes["menubar"] = {"role": "AXMenuBar", "children": UserList(["menu-apple", "menu-edit"])}
    services.attributes["menu-apple"] = {"role": "AXMenuBarItem", "title": "Apple"}
    services.attributes["menu-edit"] = {"role": "AXMenuBarItem", "title": "Edit"}
    # Include a non-AXValue CF object (e.g. NSDate/NSURL/AXUIElementRef) in batched attributes.
    non_ax_cf = _BatchedMacServices._NonAXValueCFObject()
    services.attributes["field-cf"] = {
        "role": "AXTextField",
        "value": non_ax_cf,
        "title_ui_element": non_ax_cf,
    }
    services.attributes["window-1"]["children"] = UserList(["field-cf"])

    state = backend.get_app_state("com.example.Editor")
    payload = state.to_result()
    assert "menu_bar" not in payload
    queried_attrs = [attr for _, attr in services.single_attr_calls]
    assert "AXMenuBar" not in queried_attrs

    # Batched read kept non-AXValue CF objects intact without ever invoking AXValueGetType on them.
    attrs = read_element_attributes(services, "field-cf")
    assert attrs["value"] is non_ax_cf
    assert attrs["title_ui_element"] is non_ax_cf
    assert attrs["placeholder"] is None


# ---------------------------------------------------------------------------
# 3. Click count, modifiers, AXScrollToVisible, wheel scrolling, select_text
# ---------------------------------------------------------------------------


def test_triple_click_and_modifier_clicks_on_macos_input_and_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """click_count=3 and modifiers=[cmd, shift, alt, ctrl] stamp Quartz flags and click_state 1..3."""
    events: list[dict[str, object]] = []

    class _FakeQuartz:
        kCGEventLeftMouseDown = 1
        kCGEventLeftMouseUp = 2
        kCGEventRightMouseDown = 3
        kCGEventRightMouseUp = 4
        kCGEventOtherMouseDown = 5
        kCGEventOtherMouseUp = 6
        kCGEventMouseMoved = 7
        kCGMouseButtonLeft = 0
        kCGMouseButtonRight = 1
        kCGMouseButtonCenter = 2
        kCGMouseEventClickState = 1
        kCGHIDEventTap = 0
        kCGEventFlagMaskCommand = 0x00100000
        kCGEventFlagMaskAlternate = 0x00080000
        kCGEventFlagMaskControl = 0x00040000
        kCGEventFlagMaskShift = 0x00020000

        @staticmethod
        def CGEventCreateMouseEvent(_src: object, kind: int, point: tuple[int, int], button: int) -> dict[str, object]:
            return {"kind": kind, "point": point, "button": button, "fields": {}, "flags": 0}

        @staticmethod
        def CGEventSetIntegerValueField(event: dict[str, object], field: int, value: int) -> None:
            fields = event["fields"]
            assert isinstance(fields, dict)
            fields[field] = value

        @staticmethod
        def CGEventSetFlags(event: dict[str, object], flags: int) -> None:
            event["flags"] = flags

        @staticmethod
        def CGEventPost(_tap: int, event: dict[str, object]) -> None:
            events.append(event)

        @staticmethod
        def CGEventPostToPid(pid: int, event: dict[str, object]) -> None:
            events.append({"pid": pid, **event})

    monkeypatch.setattr(macos_input, "_quartz", lambda: _FakeQuartz)
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    monkeypatch.setattr(macos_skylight, "set_integer_field", lambda *_a: False)
    monkeypatch.setattr(macos_skylight, "set_window_location", lambda *_a: False)
    monkeypatch.setattr(macos_skylight, "post_to_pid", lambda *_a, **_kw: False)
    monkeypatch.setattr(macos_skylight, "activate_without_raise", lambda *_a: False)

    # Background triple-click with cmd + shift.
    macos_input.click_background(
        42,
        150,
        220,
        button="left",
        count=3,
        modifiers=("cmd", "shift"),
        window_id=7,
        window_rect=DesktopRect(10, 20, 800, 600),
        check=lambda _pt: None,
    )
    expected_flags = (0x00100000 | 0x00000008) | (0x00020000 | 0x00000002)
    target_clicks = [ev for ev in events if ev.get("point") == (150, 220) and ev.get("kind") in (1, 2)]
    assert len(target_clicks) == 6
    assert [ev["fields"][1] for ev in target_clicks] == [1, 1, 2, 2, 3, 3]  # type: ignore[index]
    assert all(ev["flags"] == expected_flags for ev in target_clicks)

    # Global HID click with alt + ctrl.
    events.clear()
    macos_input.click(50, 60, button="left", count=2, modifiers=("alt", "ctrl"))
    hid_expected = (0x00080000 | 0x00000020) | (0x00040000 | 0x00000001)
    assert len(events) == 4
    assert all(ev["flags"] == hid_expected for ev in events)

    assert normalize_click_modifiers(["Command", "Option", "Control", "Shift"]) == ("cmd", "alt", "ctrl", "shift")
    with pytest.raises(ValueError, match="Unsupported or duplicate"):
        normalize_click_modifiers(["cmd", "command"])
    with pytest.raises(ValueError, match="Unsupported or duplicate"):
        normalize_click_modifiers(["super"])


def test_click_element_calls_ax_scroll_to_visible_before_center_click_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offscreen clickable elements call AXScrollToVisible and re-read bounds before center-click fallback."""
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    monkeypatch.setattr("mindroom.desktop.accessibility.macos_skylight.ax_window_id", lambda _ref: 88)
    backend, services, _ = _batched_backend()
    services.app_attribute_errors["AXManualAccessibility"] = -25205
    services.attributes["window-1"]["children"] = UserList(["offscreen-row"])
    services.attributes["offscreen-row"] = {
        "role": "AXRow",
        "title": "Bottom Row",
        "enabled": True,
        "position": SimpleNamespace(x=100, y=900),  # outside window (10, 20, 800, 600)
        "size": SimpleNamespace(width=200, height=30),
    }
    services.actions["offscreen-row"] = UserList(["AXScrollToVisible"])

    def bring_into_view() -> None:
        services.attributes["offscreen-row"]["position"] = SimpleNamespace(x=100, y=500)

    services.action_hooks[("offscreen-row", "AXScrollToVisible")] = bring_into_view

    state = backend.get_app_state("com.example.Editor")
    row_el = next(el for el in state.elements if el.name == "Bottom Row")
    target = backend.click_element("com.example.Editor", state.state_id, row_el.index)

    assert ("offscreen-row", "AXScrollToVisible") in services.performed_actions
    assert target is not None
    assert target.element.bounds == DesktopRect(100, 500, 200, 30)


@pytest.fixture
def ax_receipt_bridge(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[DesktopBridge, _MacAccessibilityBackend, _BatchedMacServices]]:
    """Run bridge actions against fake AX and inert OS guards."""
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(macos_skylight, "activate_without_raise", Mock(return_value=False))
    monkeypatch.setattr("mindroom.desktop.bridge.missing_macos_desktop_permissions", lambda: ())
    monkeypatch.setattr("mindroom.desktop.os_safety.is_macos_screen_locked", lambda: False)
    backend, services, _ = _batched_backend()
    provider = LocalDesktopProvider(allowed_app_ids=frozenset({APP_ID}), accessibility_backend=backend)
    display = DisplayGeometry("primary", DesktopRect(0, 0, 1280, 800), 1280, 800)
    provider._display_geometry = lambda: (display,)
    controller = PinnedMatrixDevice("@controller:example.org", "CTRL", "ed25519key")
    command = _command()
    policy = DesktopBridgePolicy(
        controller,
        frozenset({command.requester_id}),
        frozenset({command.agent_name}),
        frozenset({APP_ID}),
        allow_control=True,
        control_lease_expires_at_ms=70_000,
    )
    bridge = DesktopBridge(
        client=Mock(),
        provider=provider,
        policy=policy,
        clock=lambda: 10.0,
        monotonic_clock=virtual_ax_clock(monkeypatch),
        escape_monitor_factory=Mock(return_value=Mock(start=Mock(return_value=False))),
        display_sleep_assertion=DisplaySleepAssertion(create_assertion=lambda _: None),
    )
    try:
        yield bridge, backend, services
    finally:
        bridge.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "interrupt_at", "outcome"),
    [
        ("click_element", "traversal", "not_sent"),
        ("click_element", "scrolled", "partial"),
        ("scroll_element", "scrolled", "partial"),
        ("click_element", "bounds", "partial"),
        ("scroll_element", "bounds", "partial"),
        ("click_element", "activation", "partial"),
        ("click_element", "move", "unknown"),
    ],
)
async def test_escape_after_scroll_to_visible_reports_receipt(
    ax_receipt_bridge: tuple[DesktopBridge, _MacAccessibilityBackend, _BatchedMacServices],
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    interrupt_at: str,
    outcome: str,
) -> None:
    """Report partial delivery after AX scrolling until the first pointer event is actually posted."""
    bridge, backend, services = ax_receipt_bridge
    row = services.attributes["button"]
    width = 1800 if interrupt_at == "bounds" else 200
    row.update(role="AXRow", position=SimpleNamespace(x=100, y=900), size=SimpleNamespace(width=width, height=30))
    services.actions["button"] = UserList(["AXScrollToVisible"])
    state = backend.get_app_state(APP_ID)
    args = {"direction": "down", "pages": 1} if action == "scroll_element" else {}
    command = _command(action, parameters={"app": APP_ID, "state_id": state.state_id, "element_index": 1, **args})
    post = Mock()
    if interrupt_at in {"activation", "move"}:
        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.setattr(LocalDesktopProvider, "_mapped_display", Mock())
        monkeypatch.setattr("mindroom.desktop.provider._macos_input_target", Mock(return_value=(42, 88, state.window)))
        monkeypatch.setattr(macos_input, "_quartz", Mock())
        monkeypatch.setattr(macos_input, "_post_pid_mouse", post)

        def sleep(delay: float) -> None:
            if delay == (0.05 if interrupt_at == "activation" else 0.015):
                bridge._user_interrupted_event.set()

        monkeypatch.setattr(time, "sleep", sleep)
    else:
        post.side_effect = pytest.fail.Exception("Esc should prevent pointer dispatch")
        pointer_method = "_scroll_input" if action == "scroll_element" else "_click_point"
        monkeypatch.setattr(LocalDesktopProvider, pointer_method, post)

    def scroll_to_visible() -> None:
        row["position"] = SimpleNamespace(x=100, y=500)
        if interrupt_at in {"bounds", "scrolled"}:
            bridge._user_interrupted_event.set()

    services.action_hooks["button", "AXScrollToVisible"] = scroll_to_visible
    if interrupt_at == "traversal":
        read = services.AXUIElementCopyMultipleAttributeValues

        def read_and_interrupt(*args: Any) -> tuple[int, list[object]]:  # noqa: ANN401
            bridge._user_interrupted_event.set()
            return read(*args)

        monkeypatch.setattr(services, "AXUIElementCopyMultipleAttributeValues", read_and_interrupt)
    key = controller_journal_key(bridge.policy.controller)
    bridge._observations.remember(state, _command("get_app_state"), controller_key=key)
    receipt = await bridge._execute_safely(bridge._prepare_command(command, key), key)
    assert isinstance(receipt, DesktopResponse)
    assert not receipt.ok
    assert receipt.result.get("interrupted_by_user") is True, receipt
    assert receipt.result["action_outcome"] == outcome
    assert services.performed_actions == ([] if interrupt_at == "traversal" else [("button", "AXScrollToVisible")])
    assert post.call_count == (1 if interrupt_at == "move" else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["click_element", "scroll_element", "batch"])
@pytest.mark.parametrize("off_display", [False, True], ids=["invalid-bounds", "off-display"])
async def test_scroll_to_visible_reports_partial_when_fresh_bounds_are_unusable(
    ax_receipt_bridge: tuple[DesktopBridge, _MacAccessibilityBackend, _BatchedMacServices],
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    off_display: bool,
) -> None:
    """Re-observe after a native scroll, without using stale bounds or completing the pointer step."""
    bridge, backend, services = ax_receipt_bridge
    bridge.grant_local_control(60)
    if off_display:
        services.attributes["window-1"]["position"] = SimpleNamespace(x=600, y=20)
    row = services.attributes["button"]
    x = 1190 if off_display else 100
    y = 100 if action == "click_element" and not off_display else 900
    row.update(role="AXRow", position=SimpleNamespace(x=x, y=y), size=SimpleNamespace(width=200, height=30))
    services.actions["button"] = UserList(["AXScrollToVisible"])
    state = backend.get_app_state(APP_ID)

    def scroll_to_visible() -> None:
        if off_display:
            row["position"] = SimpleNamespace(x=x, y=500)
        elif action == "scroll_element":
            row["position"] = SimpleNamespace(x=100, y=950)
        else:
            row.pop("size")

    services.action_hooks["button", "AXScrollToVisible"] = scroll_to_visible
    pointer = Mock(side_effect=pytest.fail.Exception("Unusable bounds must prevent pointer dispatch"))
    pointer_method = "_click_point" if action == "click_element" else "_scroll_input"
    monkeypatch.setattr(LocalDesktopProvider, pointer_method, pointer)
    parameters: dict[str, object] = {"app": APP_ID, "state_id": state.state_id}
    scroll_args = {"element_index": 1, "direction": "down", "pages": 1}
    if action == "batch":
        parameters["steps"] = [{"action": "scroll_element", **scroll_args}]
    else:
        parameters.update({"element_index": 1} if action == "click_element" else scroll_args)
    command = _command(action, parameters=parameters)
    key = controller_journal_key(bridge.policy.controller)
    bridge._observations.remember(state, _command("get_app_state"), controller_key=key)
    prepared = replace(bridge._prepare_command(command, key), mode="tree")
    execution = await bridge._execute_safely(prepared, key)
    receipt = await bridge._execution_response(command, execution, prepared.mode, key)

    assert receipt.ok, receipt
    assert receipt.result["action_outcome"] == "partial"
    assert receipt.result["action_completed"] is False
    warning = str(receipt.result["warning"])
    assert "AX scrolling succeeded" in warning
    if off_display:
        assert "inside one display" in warning
        assert receipt.result["follow_up_state"] == "failed"
        assert "state" not in receipt.result
    else:
        assert receipt.result["state"]["state_id"] != state.state_id
    if action == "batch":
        assert receipt.result["completed_steps"] == 0
    pointer.assert_not_called()
    assert services.performed_actions == [("button", "AXScrollToVisible")]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "scroll_error", "outcome"),
    [
        ("click_element", -25206, "not_sent"),
        ("batch", -25208, "not_sent"),
        ("scroll", -25206, "not_sent"),
        ("scroll", 0, "completed"),
        ("click_element", -25204, "unknown"),
    ],
)
async def test_ax_delivery_receipt_distinguishes_unsupported_from_uncertain_scroll(
    ax_receipt_bridge: tuple[DesktopBridge, _MacAccessibilityBackend, _BatchedMacServices],
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    scroll_error: int,
    outcome: str,
) -> None:
    """Only definite non-delivery permits fallback; an uncertain scroll can have moved the target."""
    bridge, backend, services = ax_receipt_bridge
    bridge.grant_local_control(60)
    services.actions["button"] = UserList(["AXPress", "AXScrollToVisible"])
    services.action_errors["button", "AXPress"] = -25206
    services.action_errors["button", "AXScrollToVisible"] = scroll_error
    if outcome == "unknown":
        services.attributes["button"].update(
            position=SimpleNamespace(x=90, y=90),
            size=SimpleNamespace(width=20, height=20),
        )
    pointer = Mock()
    monkeypatch.setattr(LocalDesktopProvider, "_click_point", pointer)
    state = backend.get_app_state(APP_ID)
    args = {"steps": [{"action": "click_element", "element_index": 1}]} if action == "batch" else {"element_index": 1}
    command = _command(action, parameters={"app": APP_ID, "state_id": state.state_id, **args})
    key = controller_journal_key(bridge.policy.controller)
    bridge._observations.remember(state, _command("get_app_state"), controller_key=key)
    execution = await bridge._execute_safely(bridge._prepare_command(command, key), key)
    receipt = await bridge._execution_response(command, execution, "none", key)
    pointer.assert_not_called()
    attempted = [] if action == "scroll" else [("button", "AXPress")]
    assert services.performed_actions == [*attempted, ("button", "AXScrollToVisible")]
    assert receipt.ok is (outcome != "not_sent"), receipt
    if outcome == "completed":
        assert receipt.result["action_completed"] is True
    else:
        assert receipt.result["action_outcome"] == outcome
    if action == "batch":
        assert receipt.result["completed_steps"] == 0
        assert receipt.result["failed_step"] == {"index": 0, "action": "click_element"}


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["unsupported", "disabled-after-focus"])
async def test_menu_refusal_counts_only_successful_ax_effects(
    ax_receipt_bridge: tuple[DesktopBridge, _MacAccessibilityBackend, _BatchedMacServices],
    monkeypatch: pytest.MonkeyPatch,
    stop: str,
) -> None:
    """A menu denial is unsent unless an earlier operation already changed responder focus."""
    bridge, backend, services = ax_receipt_bridge
    bridge.grant_local_control(60)
    services.attributes[("app", 42)] = {"AXMenuBar": "menu"}
    services.attributes["menu"] = {"children": ["undo"]}
    services.attributes["undo"] = {"role": "AXMenuItem", "AXMenuItemCmdChar": "Z", "enabled": True}
    services.action_errors["undo", "AXPress"] = -25206
    services.windows = ["window-1", "window-2"]
    state = backend.get_app_state(APP_ID)
    monkeypatch.setattr(desktop_provider, "_macos_window_id", lambda *_a, **_kw: 7)
    monkeypatch.setattr("mindroom.desktop.macos_keycodes._current_layout_letters", lambda **_: None)
    monkeypatch.setattr(macos_input, "keypress_background", lambda *_a, **_kw: pytest.fail("Unexpected fallback"))
    if stop == "disabled-after-focus":
        services.window = "window-2"

        def focus(window: object, attribute: str, value: object) -> int:
            assert (window, attribute, value) == ("window-1", "AXMain", True)
            services.window = "window-1"
            services.attributes["undo"]["enabled"] = False
            return 0

        monkeypatch.setattr(services, "AXUIElementSetAttributeValue", focus)
    command = _command("keypress", parameters={"app": APP_ID, "state_id": state.state_id, "keys": ["cmd", "z"]})
    key = controller_journal_key(bridge.policy.controller)
    bridge._observations.remember(state, _command("get_app_state"), controller_key=key)
    receipt = await bridge._execute_safely(bridge._prepare_command(command, key), key)
    assert isinstance(receipt, DesktopResponse)
    assert services.performed_actions == ([("undo", "AXPress")] if stop == "unsupported" else [])
    assert receipt.result["action_outcome"] == ("not_sent" if stop == "unsupported" else "unknown")


@pytest.mark.asyncio
async def test_blocking_sheet_after_ax_focus_preserves_partial_receipt(
    ax_receipt_bridge: tuple[DesktopBridge, _MacAccessibilityBackend, _BatchedMacServices],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A successful focus write counts even when a sheet prevents the first chunk."""
    bridge, backend, services = ax_receipt_bridge
    bridge.grant_local_control(60)
    services.attributes["button"].update(role="AXTextArea", settable=True)
    services.settable_attributes["button"] = {"value", "focused"}
    state = backend.get_app_state(APP_ID)
    write = services.AXUIElementSetAttributeValue

    def focus(reference: object, attribute: str, value: object) -> int:
        assert (reference, attribute, value) == ("button", "focused", True)
        result = write(reference, attribute, value)
        services.attributes["window-1"]["sheets"] = ["sheet"]
        services.attributes["sheet"] = {"role": "AXSheet"}
        return result

    monkeypatch.setattr(services, "AXUIElementSetAttributeValue", focus)
    monkeypatch.setattr(macos_input, "type_text_background", lambda *_a, **_kw: pytest.fail("Unexpected typing"))
    params = {"app": APP_ID, "state_id": state.state_id, "element_index": 1, "text": "update"}
    command = _command("type_text", parameters=params)
    key = controller_journal_key(bridge.policy.controller)
    bridge._observations.remember(state, _command("get_app_state"), controller_key=key)
    receipt = await bridge._execute_safely(bridge._prepare_command(command, key), key)
    assert isinstance(receipt, DesktopResponse)
    assert services.focused_element == "button"
    assert receipt.result["refusal_reason"] == "blocking_sheet"
    assert receipt.result["action_outcome"] == "partial"
    assert receipt.ok
    assert receipt.result["action_completed"] is False
    assert "may be partial" in receipt.result["warning"]


@pytest.mark.asyncio
async def test_disabled_paste_in_focused_window_reports_unsent_first_step(
    ax_receipt_bridge: tuple[DesktopBridge, _MacAccessibilityBackend, _BatchedMacServices],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Paste's format-specific recovery advice must not erase a definite menu refusal."""
    bridge, backend, services = ax_receipt_bridge
    bridge.grant_local_control(60)
    services.attributes[("app", 42)] = {"AXMenuBar": "menu"}
    services.attributes["menu"] = {"children": ["paste"]}
    services.attributes["paste"] = {"role": "AXMenuItem", "AXMenuItemCmdChar": "V", "enabled": False}
    services.focused_element = "button"
    state = backend.get_app_state(APP_ID)
    _install_fake_pasteboard(monkeypatch, _FakePasteboard([]))
    monkeypatch.setattr(desktop_provider, "_macos_window_id", lambda *_a, **_kw: 7)
    monkeypatch.setattr(macos_input, "keypress_background", lambda *_a, **_kw: pytest.fail("Unexpected fallback"))
    steps = [{"action": "paste", "text": "draft", "format": "md"}]
    command = _command("batch", parameters={"app": APP_ID, "state_id": state.state_id, "steps": steps})
    key = controller_journal_key(bridge.policy.controller)
    bridge._observations.remember(state, _command("get_app_state"), controller_key=key)
    receipt = await bridge._execute_safely(bridge._prepare_command(command, key), key)
    assert isinstance(receipt, DesktopResponse)
    assert not receipt.ok
    assert "no Markdown paste was sent" in str(receipt.error)
    assert services.performed_actions == []
    assert receipt.result["action_outcome"] == "not_sent"
    assert receipt.result["completed_steps"] == 0
    assert receipt.result["total_steps"] == 1
    assert receipt.result["failed_step"] == {"index": 0, "action": "paste"}


@pytest.mark.asyncio
@pytest.mark.parametrize("focus", [False, True])
async def test_unsupported_ax_value_write_preserves_prior_focus(
    ax_receipt_bridge: tuple[DesktopBridge, _MacAccessibilityBackend, _BatchedMacServices],
    monkeypatch: pytest.MonkeyPatch,
    *,
    focus: bool,
) -> None:
    """An unsupported attribute write neither manufactures nor erases a preceding AXPress effect."""
    bridge, backend, services = ax_receipt_bridge
    bridge.grant_local_control(60)
    services.attributes["button"].update(role="AXTextField", settable=True)
    services.actions["button"] = UserList(["AXPress"] if focus else [])
    state = backend.get_app_state(APP_ID)
    write = Mock(return_value=-25205)
    monkeypatch.setattr(services, "AXUIElementSetAttributeValue", write)
    parameters = {"app": APP_ID, "state_id": state.state_id, "element_index": 1, "value": "updated"}
    command = _command("set_value", parameters=parameters)
    key = controller_journal_key(bridge.policy.controller)
    bridge._observations.remember(state, _command("get_app_state"), controller_key=key)
    receipt = await bridge._execute_safely(bridge._prepare_command(command, key), key)
    assert isinstance(receipt, DesktopResponse)
    assert services.performed_actions == ([("button", "AXPress")] if focus else [])
    write.assert_called_once_with("button", "value", "updated")
    assert receipt.ok is focus
    assert receipt.result["action_outcome"] == ("unknown" if focus else "not_sent")


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["click", "drag"])
@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("stage", ["before", "activated", "not-activated"])
async def test_pid_pointer_topology_fence_preserves_activation_progress(
    ax_receipt_bridge: tuple[DesktopBridge, _MacAccessibilityBackend, _BatchedMacServices],
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    stage: str,
    *,
    batch: bool,
) -> None:
    """A focus change, but not an attempted activation, prevents a clean unsent refusal."""
    bridge, _, _ = ax_receipt_bridge
    bridge.grant_local_control(60)
    provider = bridge.provider
    assert isinstance(provider, LocalDesktopProvider)
    state = provider.get_app_state(APP_ID)
    activation = Mock(return_value=stage == "activated")
    post = Mock(side_effect=pytest.fail.Exception("Pointer dispatch after a topology change"))
    monkeypatch.setattr(macos_input, "_quartz", Mock())
    monkeypatch.setattr(macos_input, "_post_pid_mouse", post)
    monkeypatch.setattr(macos_skylight, "activate_without_raise", activation)
    original = provider._display_geometry()[0]
    scaled = replace(original, pixel_width=2560, pixel_height=1600)

    def resolve(*_args: object, **_kwargs: object) -> tuple[int, int, DesktopRect]:
        if stage == "before":
            provider._display_geometry = lambda: (scaled,)
        return 42, 88, state.window

    def settle(delay: float) -> None:
        assert delay == 0.05
        provider._display_geometry = lambda: (scaled,)

    monkeypatch.setattr(desktop_provider, "_macos_input_target", resolve)
    monkeypatch.setattr(macos_input, "time", SimpleNamespace(sleep=settle))
    point = {"x": 200, "y": 500} if action == "click" else {"start_x": 5, "start_y": 5, "end_x": 50, "end_y": 50}
    params = {"steps": [{"action": action, **point}]} if batch else point
    command = _command("batch" if batch else action, parameters={"app": APP_ID, "state_id": state.state_id, **params})
    key = controller_journal_key(bridge.policy.controller)
    bridge._observations.remember(state, _command("get_app_state"), controller_key=key, screenshot_captured=True)
    receipt = await bridge._execute_safely(bridge._prepare_command(command, key), key)
    assert isinstance(receipt, DesktopResponse)
    assert activation.call_count == int(stage != "before")
    post.assert_not_called()
    if stage == "activated":
        assert receipt.ok
        assert receipt.result["action_outcome"] == "unknown"
        assert "topology" in receipt.result["warning"]
        assert "do not repeat" in receipt.result["warning"]
        if batch:
            assert receipt.result["completed_steps"] == 0
            assert receipt.result["failed_step"]["action"] == action
    else:
        assert not receipt.ok
        assert "topology" in str(receipt.error)


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["set_value", "paste", "scroll_element"])
@pytest.mark.parametrize("batch", [False, True])
async def test_topology_change_after_ax_effect_preserves_receipt(
    ax_receipt_bridge: tuple[DesktopBridge, _MacAccessibilityBackend, _BatchedMacServices],
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    *,
    batch: bool,
) -> None:
    """A new display scale during an AX effect must not turn it into a retryable refusal."""
    bridge, _, services = ax_receipt_bridge
    bridge.grant_local_control(60)
    provider = bridge.provider
    assert isinstance(provider, LocalDesktopProvider)
    original = provider._display_geometry()[0]
    scaled = replace(original, pixel_width=2560, pixel_height=1600)
    services.attributes["button"].update(role="AXTextArea", settable=True)
    services.settable_attributes["button"] = {"value", "AXSelectedText"}
    services.focused_element = "button"
    args: dict[str, object] = {"element_index": 1, "value": "updated"}
    if action == "scroll_element":
        args = {"element_index": 1, "direction": "down", "pages": 1}
        services.attributes["button"].update(role="AXRow", position=SimpleNamespace(x=100, y=900))
        services.actions["button"] = UserList(["AXScrollToVisible"])
        monkeypatch.setattr(provider, "_scroll_input", lambda *_a, **_kw: pytest.fail("Stale wheel post"))
    elif action == "paste":
        args = {"text": "updated"}
        monkeypatch.setattr(macos_paste, "paste_with_clipboard", lambda **_kw: pytest.fail("Unexpected paste"))
    state = provider.get_app_state(APP_ID)
    services.set_attribute_calls.clear()
    provider._display_geometry = lambda: (
        scaled if services.set_attribute_calls or services.performed_actions else original,
    )
    params = {"steps": [{"action": action, **args}]} if batch else args
    command = _command("batch" if batch else action, parameters={"app": APP_ID, "state_id": state.state_id, **params})
    key = controller_journal_key(bridge.policy.controller)
    bridge._observations.remember(state, _command("get_app_state"), controller_key=key)
    prepared = replace(bridge._prepare_command(command, key), mode="tree")
    execution = await bridge._execute_safely(prepared, key)
    receipt = await bridge._execution_response(command, execution, prepared.mode, key)
    assert receipt.ok, receipt
    assert "topology" in receipt.result["warning"]
    if action == "scroll_element":
        assert services.performed_actions == [("button", "AXScrollToVisible")]
        assert receipt.result["action_outcome"] == "partial"
        assert "AX scrolling succeeded" in receipt.result["warning"]
    else:
        attr = "value" if action == "set_value" else "AXSelectedText"
        assert services.set_attribute_calls == [("button", attr, "updated")]
        assert receipt.result["action_outcome"] == "unknown"
        assert "do not repeat" in receipt.result["warning"]
    if batch:
        assert receipt.result["completed_steps"] == 0
        assert receipt.result["failed_step"]["action"] == action


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["scroll_element", "perform_action"])
async def test_standalone_ax_dispatch_honors_escape_during_traversal(
    ax_receipt_bridge: tuple[DesktopBridge, _MacAccessibilityBackend, _BatchedMacServices],
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    """Esc during traversal leaves the action unsent and the observation usable."""
    bridge, backend, services = ax_receipt_bridge
    state = backend.get_app_state(APP_ID)
    read = services.AXUIElementCopyMultipleAttributeValues

    def read_and_interrupt(ref: object, attrs: list[str], options: int, unused: object) -> tuple[int, list[object]]:
        bridge._user_interrupted_event.set()
        return read(ref, attrs, options, unused)

    monkeypatch.setattr(services, "AXUIElementCopyMultipleAttributeValues", read_and_interrupt)
    args = {"direction": "down", "pages": 2} if action == "scroll_element" else {"action_name": "AXPress"}
    command = _command(action, parameters={"app": APP_ID, "state_id": state.state_id, "element_index": 1, **args})
    key = controller_journal_key(bridge.policy.controller)
    bridge._observations.remember(state, _command("get_app_state"), controller_key=key)
    bridge._observations.mark_delivered(state.state_id, controller_key=key)
    assert bridge._observations.previous_state(APP_ID, window_id=state.window_id) is not None
    receipt = await bridge._execute_safely(bridge._prepare_command(command, key), key)
    assert isinstance(receipt, DesktopResponse)
    assert not receipt.ok
    assert receipt.result["interrupted_by_user"] is True
    assert receipt.result["action_outcome"] == "not_sent"
    assert not services.performed_actions
    assert bridge._observations.previous_state(APP_ID, window_id=state.window_id) is not None


@pytest.mark.parametrize("phase", ["traversal_sheet", "traversal_popover", "press_opens_sheet"])
def test_native_press_checks_current_sheet_before_dispatch(monkeypatch: pytest.MonkeyPatch, phase: str) -> None:
    """A late sheet blocks a press; a popover or a sheet opened by the press itself does not."""
    backend, services, _ = _batched_backend()
    state = backend.get_app_state(APP_ID)
    window = services.attributes["window-1"]
    services.attributes["modal"] = {"role": "AXPopover" if phase == "traversal_popover" else "AXSheet"}
    read = services.AXUIElementCopyMultipleAttributeValues

    def show_overlay() -> None:
        window["children"] = UserList(["button", "modal"])

    def read_during_walk(ref: object, attrs: list[str], options: int, unused: object) -> tuple[int, list[object]]:
        if ref == "button" and phase != "press_opens_sheet":
            show_overlay()
        return read(ref, attrs, options, unused)

    monkeypatch.setattr(services, "AXUIElementCopyMultipleAttributeValues", read_during_walk)
    services.action_hooks["button", "AXPress"] = show_overlay
    if phase == "traversal_sheet":
        with pytest.raises(AccessibilityError, match=r"blocking sheet.*No input"):
            backend.click_element(APP_ID, state.state_id, 1)
        assert not services.performed_actions
    else:
        assert backend.click_element(APP_ID, state.state_id, 1) is None
        assert services.performed_actions == [("button", "AXPress")]


@pytest.mark.parametrize("fallback", ["click", "wheel"])
def test_sheet_dismissal_allows_native_press_but_not_coordinate_fallback(fallback: str) -> None:
    """Native AXPress may use the old state, but a coordinate fallback must refuse."""
    backend, services, _ = _batched_backend()
    window = services.attributes["window-1"]
    services.attributes["button"].update(
        role="AXRow",
        position=SimpleNamespace(x=100, y=120),
        size=SimpleNamespace(width=200, height=30),
    )
    services.attributes["modal"] = {"role": "AXSheet"}
    window["children"] = UserList(["button", "modal"])
    state = backend.get_app_state(APP_ID)
    assert state.has_attached_sheet
    button = next(element for element in state.elements if element.name == "Save")

    window["children"] = UserList(["button"])
    assert backend.click_element(APP_ID, state.state_id, button.index) is None
    if fallback == "click":
        with pytest.raises(AccessibilityWindowChangedError, match="window sheet changed"):
            backend.click_element(APP_ID, state.state_id, button.index, require_fallback=True)
    else:
        with pytest.raises(AccessibilityWindowChangedError, match="window sheet changed"):
            backend.scroll_element(APP_ID, state.state_id, button.index, "down", 1)
    assert services.performed_actions == [("button", "AXPress")]


@pytest.mark.parametrize("action", ["select_text", "prepare_typing", "prepare_element_keypress"])
def test_sheet_dismissal_refuses_text_actions_before_focus_changes(action: str) -> None:
    """Do not make the window main or focus the target before refusing a stale sheet observation."""
    backend, services, _ = _batched_backend()
    window = services.attributes["window-1"]
    window["children"] = UserList(["editor", "modal"])
    services.attributes["modal"] = {"role": "AXSheet"}
    services.attributes["editor"] = {"role": "AXTextArea", "title": "Notes", "value": "draft", "enabled": True}
    services.settable_attributes["editor"] = {"value", "focused", "AXSelectedTextRange"}
    state = backend.get_app_state(APP_ID)
    editor = next(element for element in state.elements if element.name == "Notes")
    assert state.has_attached_sheet

    window["children"] = UserList(["editor"])
    services.set_attribute_calls.clear()
    args = {"start": 0, "end": 1} if action == "select_text" else {}
    with pytest.raises(AccessibilityWindowChangedError, match="window sheet changed"):
        getattr(backend, action)(APP_ID, state.state_id, editor.index, **args)
    assert not services.set_attribute_calls
    assert services.focused_element is None


def test_scroll_element_refuses_sheet_appearing_during_traversal(monkeypatch: pytest.MonkeyPatch) -> None:
    """A sheet appearing after window validation prevents returning a wheel target."""
    backend, services, _ = _batched_backend()
    services.actions["button"] = UserList(["AXScrollDownByPage"])
    state = backend.get_app_state(APP_ID)
    read = services.AXUIElementCopyMultipleAttributeValues

    def read_during_walk(ref: object, attrs: list[str], options: int, unused: object) -> tuple[int, list[object]]:
        if ref == "button":
            services.attributes["window-1"]["sheets"] = ["modal"]
        return read(ref, attrs, options, unused)

    monkeypatch.setattr(services, "AXUIElementCopyMultipleAttributeValues", read_during_walk)
    with pytest.raises(AccessibilityBlockingSheetError, match=r"blocking sheet.*No input"):
        backend.scroll_element(APP_ID, state.state_id, 1, "down", 2)
    assert not services.performed_actions


@pytest.mark.parametrize(
    ("name", "scroll_x", "child_y", "child_height", "wheel_bounds"),
    [
        pytest.param("Feed", 20, 80, 40, DesktopRect(20, 40, 600, 400), id="scroll-area"),
        pytest.param("Feed", -400, 80, 40, DesktopRect(10, 40, 190, 400), id="scroll-area-overhang"),
        pytest.param("Notes", 20, 80, 40, DesktopRect(40, 80, 500, 40), id="visible-child"),
        pytest.param("Notes", 20, 80, 900, DesktopRect(40, 80, 500, 360), id="center-in-window"),
        pytest.param("Notes", 20, 80, 1600, DesktopRect(40, 80, 500, 360), id="center-outside-window"),
        pytest.param("Notes", 20, 900, 40, DesktopRect(20, 40, 600, 400), id="offscreen-child"),
    ],
)
def test_scroll_element_wheel_bounds(
    name: str,
    scroll_x: int,
    child_y: int,
    child_height: int,
    wheel_bounds: DesktopRect,
) -> None:
    """Target the visible scroll viewport, regardless of advertised AX page actions."""
    backend, services, _ = _batched_backend()
    services.attributes["window-1"]["children"] = UserList(["scroller"])
    services.attributes["scroller"] = {
        "role": "AXScrollArea",
        "title": "Feed",
        "enabled": True,
        "position": SimpleNamespace(x=scroll_x, y=40),
        "size": SimpleNamespace(width=600, height=400),
        "children": UserList(["child-item"]),
    }
    services.actions["scroller"] = UserList(["AXScrollDownByPage", "AXScrollUpByPage"])
    services.attributes["child-item"] = {
        "role": "AXTextArea",
        "title": "Notes",
        "enabled": True,
        "position": SimpleNamespace(x=40, y=child_y),
        "size": SimpleNamespace(width=500, height=child_height),
    }
    state = backend.get_app_state(APP_ID)
    element = next(el for el in state.elements if el.name == name)
    for direction in ("down", "up"):
        target = backend.scroll_element(APP_ID, state.state_id, element.index, direction, 2)
        assert target is not None
        assert target.element == replace(element, bounds=wheel_bounds)
        assert target.process_id == 42
        assert target.window == state.window
        assert not target.ax_scroll_sent
    assert not services.performed_actions


@pytest.fixture
def nested_scroll_backend() -> tuple[_MacAccessibilityBackend, _BatchedMacServices]:
    """Build an inner viewport extending below its enclosing viewport."""
    backend, services, _ = _batched_backend()
    services.attributes["window-1"]["children"] = ["outer"]
    services.attributes.update(
        outer={
            "role": "AXScrollArea",
            "position": SimpleNamespace(x=20, y=100),
            "size": SimpleNamespace(width=600, height=350),
            "children": ["inner"],
        },
        inner={
            "role": "AXScrollArea",
            "title": "Inner",
            "position": SimpleNamespace(x=40, y=400),
            "size": SimpleNamespace(width=200, height=200),
            "children": ["document"],
        },
        document={"role": "AXTextArea", "title": "Document"},
    )
    return backend, services


@pytest.mark.parametrize(
    ("name", "inner_y", "document_y", "document_height", "wheel_bounds"),
    [
        pytest.param("Inner", 400, 400, 50, DesktopRect(40, 400, 200, 50), id="inner"),
        pytest.param("Document", 400, 400, 50, DesktopRect(40, 400, 200, 50), id="visible-child"),
        pytest.param("Document", 400, 400, 1600, DesktopRect(40, 400, 200, 50), id="tall-child"),
        pytest.param("Document", 400, 475, 40, DesktopRect(40, 400, 200, 50), id="offscreen-child"),
        pytest.param("Inner", 450, 450, 50, None, id="hidden-inner"),
        pytest.param("Document", 450, 450, 50, None, id="hidden-inner-child"),
    ],
)
def test_scroll_element_clips_nested_viewports(
    nested_scroll_backend: tuple[_MacAccessibilityBackend, _BatchedMacServices],
    name: str,
    inner_y: int,
    document_y: int,
    document_height: int,
    wheel_bounds: DesktopRect | None,
) -> None:
    """Keep the wheel point inside every ancestor viewport or leave it unset."""
    backend, services = nested_scroll_backend
    services.attributes["inner"]["position"] = SimpleNamespace(x=40, y=inner_y)
    services.attributes["document"].update(
        position=SimpleNamespace(x=40, y=document_y),
        size=SimpleNamespace(width=200, height=document_height),
    )
    state = backend.get_app_state(APP_ID)
    element = next(el for el in state.elements if el.name == name)
    target = backend.scroll_element(APP_ID, state.state_id, element.index, "down", 1)
    assert target.element.bounds == wheel_bounds
    assert not services.performed_actions


@pytest.mark.parametrize(("name", "inner_y"), [("Inner", 400), ("Document", 400), ("Inner", 450), ("Document", 450)])
def test_pixel_scroll_uses_visible_intersection_without_ax_reveal(
    nested_scroll_backend: tuple[_MacAccessibilityBackend, _BatchedMacServices],
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    inner_y: int,
) -> None:
    """Target the exposed strip of a nested area or tall document; never scroll a hidden area into view."""
    backend, services = nested_scroll_backend
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr("mindroom.desktop.os_safety.is_macos_screen_locked", lambda: False)
    services.attributes["inner"]["position"] = SimpleNamespace(x=40, y=inner_y)
    services.attributes["document"].update(
        position=SimpleNamespace(x=40, y=inner_y),
        size=SimpleNamespace(width=200, height=1600),
    )
    services.actions[name.lower()] = UserList(["AXScrollToVisible"])
    state = backend.get_app_state(APP_ID)
    element = next(el for el in state.elements if el.name == name)
    provider = LocalDesktopProvider(allowed_app_ids=frozenset({APP_ID}), accessibility_backend=backend)
    provider._display_geometry = lambda: (DisplayGeometry("main", DesktopRect(0, 0, 1920, 1080), 1920, 1080),)
    wheel = Mock()
    monkeypatch.setattr(provider, "_scroll_input", wheel)

    def scroll() -> None:
        provider.scroll(
            destination=InputDestination(APP_ID, state.state_id),
            element_index=element.index,
            direction="down",
            pixels=7,
        )

    if inner_y == 450:
        with pytest.raises(DesktopProviderError, match="no scrollable"):
            scroll()
        wheel.assert_not_called()
    else:
        scroll()
        assert wheel.call_args.args == ("down", -7, 140, 425)
        assert wheel.call_args.kwargs["unit"] == "pixel"
    assert not services.performed_actions


@pytest.mark.parametrize(("name", "inner_width"), [("Inner", 75), ("Document", 100)])
def test_scroll_element_clips_to_overhanging_sheet(
    nested_scroll_backend: tuple[_MacAccessibilityBackend, _BatchedMacServices],
    name: str,
    inner_width: int,
) -> None:
    """Keep the portion of a nested viewport visible in the sheet beyond its host window."""
    backend, services = nested_scroll_backend
    services.attributes["window-1"].update(
        position=SimpleNamespace(x=200, y=20),
        size=SimpleNamespace(width=400, height=600),
        children=["sheet"],
    )
    services.attributes["sheet"] = {
        "role": "AXSheet",
        "position": SimpleNamespace(x=100, y=40),
        "size": SimpleNamespace(width=600, height=385),
        "children": ["outer"],
    }
    services.attributes["outer"].update(
        position=SimpleNamespace(x=110, y=100),
        size=SimpleNamespace(width=580, height=350),
    )
    for reference, width in (("inner", inner_width), ("document", 75)):
        services.attributes[reference].update(
            position=SimpleNamespace(x=115, y=400),
            size=SimpleNamespace(width=width, height=200),
        )
    state = backend.get_app_state(APP_ID)
    assert state.has_attached_sheet
    element = next(el for el in state.elements if el.name == name)
    target = backend.scroll_element(APP_ID, state.state_id, element.index, "down", 1)
    assert target.element.bounds == DesktopRect(115, 400, 75, 25)


def test_scroll_element_reclips_after_ax_scroll_to_visible(
    nested_scroll_backend: tuple[_MacAccessibilityBackend, _BatchedMacServices],
) -> None:
    """Re-read the viewport and the document after AX reveals a nested scroll area."""
    backend, services = nested_scroll_backend
    inner, document = services.attributes["inner"], services.attributes["document"]
    inner["position"] = SimpleNamespace(x=40, y=500)
    document.update(position=SimpleNamespace(x=40, y=500), size=SimpleNamespace(width=200, height=200))
    services.actions["document"] = UserList(["AXScrollToVisible"])

    def reveal() -> None:
        inner["position"] = SimpleNamespace(x=40, y=420)
        document["position"] = SimpleNamespace(x=40, y=430)

    services.action_hooks["document", "AXScrollToVisible"] = reveal
    state = backend.get_app_state(APP_ID)
    element = next(el for el in state.elements if el.name == "Document")
    target = backend.scroll_element(APP_ID, state.state_id, element.index, "down", 1)
    assert target.ax_scroll_sent
    assert target.element.bounds == DesktopRect(40, 430, 200, 20)
    assert services.performed_actions == [("document", "AXScrollToVisible")]


@pytest.mark.parametrize("advertised", [True, False])
def test_scroll_to_visible_checks_raw_action_names(advertised: bool) -> None:
    """Only send AXScrollToVisible when advertised, even beyond the public action cap."""
    backend, services, _ = _batched_backend()
    action = ("button", "AXScrollToVisible")
    services.actions["button"] = UserList(f"AXCustom{i}" for i in range(8))
    if advertised:
        services.actions["button"].append(action[1])
    else:
        services.action_errors[action] = -25205  # kAXErrorAttributeUnsupported
    state = backend.get_app_state(APP_ID)
    assert action[1] not in state.elements[1].actions
    if advertised:
        backend.scroll_to_visible(APP_ID, state.state_id, 1)
        assert services.performed_actions == [action]
    else:
        with pytest.raises(AccessibilityError, match="does not support AXScrollToVisible") as exc:
            backend.scroll_to_visible(APP_ID, state.state_id, 1)
        assert type(exc.value) is AccessibilityError
        assert not services.performed_actions


@pytest.mark.asyncio
async def test_escape_stops_batch_scroll_before_wheel_dispatch(
    ax_receipt_bridge: tuple[DesktopBridge, _MacAccessibilityBackend, _BatchedMacServices],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An interrupted batch scroll sends neither AX page actions nor wheel input."""
    bridge, backend, services = ax_receipt_bridge
    services.attributes["button"].update(
        role="AXScrollArea",
        position=SimpleNamespace(x=100, y=100),
        size=SimpleNamespace(width=200, height=100),
    )
    services.actions["button"] = UserList(["AXScrollDownByPage"])
    state = backend.get_app_state(APP_ID)
    monkeypatch.setattr(LocalDesktopProvider, "_mapped_display", Mock())
    wheel = Mock()
    monkeypatch.setattr(LocalDesktopProvider, "_scroll_input", wheel)
    with pytest.raises(UserInterruptedError) as exc:
        await execute_batch_step(
            bridge.provider,
            _command("batch"),
            destination=InputDestination(APP_ID, state.state_id),
            step_action="scroll_element",
            step_parameters={"element_index": 1, "direction": "down", "pages": 3},
            is_interrupted=lambda: True,
        )
    assert exc.value.action_outcome == "not_sent"
    assert not services.performed_actions
    wheel.assert_not_called()


def test_ax_display_redacts_multiline_quoted_secret_before_clipping() -> None:
    """The newline at the display cap must not hide the assignment's closing quote from redaction."""
    prefix = "x" * 131 + " "
    text = prefix + 'secret="sample-prefix Bearer\nsample-token-1234"'
    assert _bounded_public_text(text) == prefix + 'secret="[REDACTED_SECRET]"'


def test_ax_text_is_redacted_before_clipping_and_matching() -> None:
    """AX replies and predicates must not disclose a clipped prefix of a recognized secret."""
    backend, services, _ = _batched_backend()
    services.app_attribute_errors["AXManualAccessibility"] = -25205
    # A synthetic, Luhn-valid number starts inside the field cap and ends beyond it.
    card = "4532015112830366"
    prefix = "Draft " + "x" * 140 + " "
    raw = prefix + card
    services.attributes["window-1"]["title"] = raw
    services.attributes["window-1"]["children"] = UserList(["editor"])
    services.attributes["editor"] = {
        "role": "AXTextArea",
        "title": "Notes",
        "value": raw,
        "description": raw,
        "placeholder": raw,
        "enabled": True,
    }
    services.settable_attributes["editor"] = {"value", "AXSelectedTextRange"}
    state = backend.get_app_state(APP_ID)
    editor = next(element for element in state.elements if element.name == "Notes")
    for public in (state.window_title, editor.value, editor.description, editor.placeholder):
        assert isinstance(public, str)
        assert public.startswith(prefix + "[REDACTED")
        assert len(public) == 160
    assert not backend.get_app_state(APP_ID, query=card[:6]).elements
    assert backend.get_app_state(APP_ID, query="[redacted").elements
    assert not matches_wait_condition(state, text=card[:6])
    assert matches_wait_condition(state, text="[redacted")
    services.set_attribute_calls.clear()
    with pytest.raises(AccessibilityError, match="not found"):
        backend.select_text(APP_ID, state.state_id, editor.index, text=card[:6])
    assert not services.set_attribute_calls


def test_select_text_via_ax_selected_text_range_and_security_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """select_text sets CFRange via AXSelectedTextRange for substring or range, blocking secure/invalid targets."""
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _seconds: None)
    backend, services, _ = _batched_backend()
    services.app_attribute_errors["AXManualAccessibility"] = -25205
    services.attributes["window-1"]["children"] = UserList(["editor", "password"])
    services.attributes["editor"] = {
        "role": "AXTextArea",
        "title": "Notes",
        "value": "Hello brave world!",
        "AXNumberOfCharacters": 18,
        "enabled": True,
        "settable": True,
    }
    services.settable_attributes["editor"] = {"value", "focused", "AXSelectedTextRange"}
    services.settable_attributes["password"] = {"value", "focused", "AXSelectedTextRange"}

    state = backend.get_app_state("com.example.Editor")
    editor = next(el for el in state.elements if el.name == "Notes")
    password = next(el for el in state.elements if el.name == "Password")

    # Substring match -> CFRange(6, 5)
    backend.select_text("com.example.Editor", state.state_id, editor.index, text="brave")
    range_calls = [
        val for ref, attr, val in services.set_attribute_calls if ref == "editor" and attr == "AXSelectedTextRange"
    ]
    assert len(range_calls) == 1
    assert range_calls[0].kind == services.kAXValueCFRangeType  # type: ignore[attr-defined]
    assert (range_calls[0].value.location, range_calls[0].value.length) == (6, 5)  # type: ignore[attr-defined]

    # Explicit start/end range -> CFRange(0, 5)
    services.set_attribute_calls.clear()
    backend.select_text("com.example.Editor", state.state_id, editor.index, start=0, end=5)
    range_calls = [
        val for ref, attr, val in services.set_attribute_calls if ref == "editor" and attr == "AXSelectedTextRange"
    ]
    assert (range_calls[0].value.location, range_calls[0].value.length) == (0, 5)  # type: ignore[attr-defined]

    # Error cases: missing substring, out-of-bounds range, secure text field, ambiguous params.
    with pytest.raises(AccessibilityError, match="not found"):
        backend.select_text("com.example.Editor", state.state_id, editor.index, text="missing")
    with pytest.raises(AccessibilityError, match="exceeds"):
        backend.select_text("com.example.Editor", state.state_id, editor.index, start=10, end=25)
    with pytest.raises(AccessibilityError, match="Secure text fields"):
        backend.select_text("com.example.Editor", state.state_id, password.index, start=0, end=2)
    with pytest.raises(AccessibilityError, match="either text or both start and end"):
        backend.select_text("com.example.Editor", state.state_id, editor.index, text="Hello", start=0, end=5)

    # A batch can select from its updated AXValue, with the same UTF-16 semantics.
    backend.set_value("com.example.Editor", state.state_id, editor.index, "👋 hello world")
    services.set_attribute_calls.clear()
    backend.select_text("com.example.Editor", state.state_id, editor.index, text="world", allow_value_change=True)
    emoji_calls = [
        val for ref, attr, val in services.set_attribute_calls if ref == "editor" and attr == "AXSelectedTextRange"
    ]
    assert (emoji_calls[0].value.location, emoji_calls[0].value.length) == (9, 5)  # type: ignore[attr-defined]

    emoji_state = backend.get_app_state("com.example.Editor")
    emoji_editor = next(el for el in emoji_state.elements if el.name == "Notes")
    # Python character slices [8:13] ("world") and [0:1] ("👋") convert to UTF-16 ranges (9, 5) and (0, 2).
    services.set_attribute_calls.clear()
    backend.select_text("com.example.Editor", emoji_state.state_id, emoji_editor.index, start=8, end=13)
    backend.select_text("com.example.Editor", emoji_state.state_id, emoji_editor.index, start=0, end=1)
    range_emoji_calls = [
        val for ref, attr, val in services.set_attribute_calls if ref == "editor" and attr == "AXSelectedTextRange"
    ]
    assert (range_emoji_calls[0].value.location, range_emoji_calls[0].value.length) == (9, 5)  # type: ignore[attr-defined]
    assert (range_emoji_calls[1].value.location, range_emoji_calls[1].value.length) == (0, 2)  # type: ignore[attr-defined]

    # The display cap is not a selection limit for a non-sensitive draft.
    backend.set_value(APP_ID, emoji_state.state_id, emoji_editor.index, "👋" + "x" * 160 + " final sentence")
    long_state = backend.get_app_state(APP_ID)
    assert not matches_wait_condition(long_state, text="final sentence")
    backend.select_text(APP_ID, long_state.state_id, emoji_editor.index, text="final sentence")
    _, attr, selected_range = services.set_attribute_calls[-1]
    assert attr == "AXSelectedTextRange"
    assert (selected_range.value.location, selected_range.value.length) == (163, 14)  # type: ignore[attr-defined]


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["select_text", "set_value"])
@pytest.mark.parametrize("after_focus", [False, True], ids=["during-targeting", "after-focus"])
async def test_ax_text_action_honors_escape_before_writing(
    ax_receipt_bridge: tuple[DesktopBridge, _MacAccessibilityBackend, _BatchedMacServices],
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    after_focus: bool,
) -> None:
    """Esc skips text writes and distinguishes no input from a focus-only partial action."""
    bridge, backend, services = ax_receipt_bridge
    monkeypatch.setattr(bridge._escape_monitor, "start", lambda: True)
    services.attributes["button"].update(role="AXTextField", settable=True)
    services.settable_attributes["button"] = {"value", "focused", "AXSelectedTextRange"}
    state = backend.get_app_state(APP_ID)
    services.set_attribute_calls.clear()
    if not after_focus:
        services.collection_hook = lambda _count: bridge._on_physical_escape()
    elif action == "set_value":
        services.action_hooks["button", "AXPress"] = bridge._on_physical_escape
    else:
        write = services.AXUIElementSetAttributeValue

        def write_then_escape(reference: object, attribute: str, value: object) -> int:
            result = write(reference, attribute, value)
            if attribute == services.kAXFocusedAttribute:
                bridge._on_physical_escape()
            return result

        monkeypatch.setattr(services, "AXUIElementSetAttributeValue", write_then_escape)

    args = {"text": "draft"} if action == "select_text" else {"value": "updated"}
    command = _command(action, parameters={"app": APP_ID, "state_id": state.state_id, "element_index": 1, **args})
    key = controller_journal_key(bridge.policy.controller)
    bridge._observations.remember(state, _command("get_app_state"), controller_key=key)
    receipt = await bridge._execute_safely(bridge._prepare_command(command, key), key)

    assert isinstance(receipt, DesktopResponse)
    assert not receipt.ok
    assert receipt.result == {
        "interrupted_by_user": True,
        "requires_requery": True,
        "action": action,
        "action_outcome": "partial" if after_focus else "not_sent",
    }
    assert services.performed_actions == ([("button", "AXPress")] if after_focus and action == "set_value" else [])
    expected_writes = [("button", "focused", True)] if after_focus and action == "select_text" else []
    assert services.set_attribute_calls == expected_writes


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["activated", "not-activated", "main-error"])
async def test_ax_window_activation_progress_before_element_focus(
    ax_receipt_bridge: tuple[DesktopBridge, _MacAccessibilityBackend, _BatchedMacServices],
    monkeypatch: pytest.MonkeyPatch,
    stop: str,
) -> None:
    """Count only successful PID activation and never continue after an uncertain AXMain write."""
    bridge, backend, services = ax_receipt_bridge
    bridge.grant_local_control(60)
    monkeypatch.setattr(macos_skylight, "ax_window_id", lambda ref: {"window-1": 88, "window-2": 99}.get(ref))
    services.attributes["button"]["role"] = "AXTextArea"
    services.settable_attributes["button"] = {"focused", "AXSelectedTextRange"}
    services.windows = ["window-1", "window-2"]
    state = backend.get_app_state(APP_ID)
    services.window = "window-2"

    def activate(pid: int, window_id: int) -> bool:
        assert (pid, window_id) == (42, 88)
        if stop != "main-error":
            bridge.revoke_local_control()
        return stop == "activated"

    activation = Mock(side_effect=activate)
    write = Mock(return_value=-25204)
    monkeypatch.setattr(macos_skylight, "activate_without_raise", activation)
    monkeypatch.setattr(services, "AXUIElementSetAttributeValue", write)
    parameters = {"app": APP_ID, "state_id": state.state_id, "element_index": 1, "text": "draft"}
    command = _command("select_text", parameters=parameters)
    key = controller_journal_key(bridge.policy.controller)
    bridge._observations.remember(state, _command("get_app_state"), controller_key=key)
    receipt = await bridge._execute_safely(bridge._prepare_command(command, key), key)
    assert isinstance(receipt, DesktopResponse)
    activation.assert_called_once()
    if stop == "main-error":
        write.assert_called_once_with("window-1", "AXMain", True)
    else:
        write.assert_not_called()
    assert receipt.result["action_outcome"] == ("not_sent" if stop == "not-activated" else "unknown")


@pytest.mark.asyncio
async def test_select_text_honors_escape_while_waiting_for_window_focus(
    ax_receipt_bridge: tuple[DesktopBridge, _MacAccessibilityBackend, _BatchedMacServices],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Esc after AXMain stops the focus poll before any element focus or selection write."""
    bridge, backend, services = ax_receipt_bridge
    bridge.grant_local_control(60)
    monkeypatch.setattr(bridge._escape_monitor, "start", lambda: True)
    ax_time = SimpleNamespace(monotonic=lambda: 0.0, sleep=lambda _delay: None)
    monkeypatch.setattr("mindroom.desktop.accessibility.time", ax_time)
    services.attributes["button"]["role"] = "AXTextArea"
    services.settable_attributes["button"] = {"focused", "AXSelectedTextRange"}
    services.windows = ["window-1", "window-2"]
    state = backend.get_app_state(APP_ID)
    services.set_attribute_calls.clear()
    services.window = "window-2"
    ax_time.sleep = Mock(side_effect=lambda _delay: bridge._on_physical_escape())

    parameters = {"app": APP_ID, "state_id": state.state_id, "element_index": 1, "text": "draft"}
    command = _command("select_text", parameters=parameters)
    key = controller_journal_key(bridge.policy.controller)
    bridge._observations.remember(state, _command("get_app_state"), controller_key=key)
    receipt = await bridge._execute_safely(bridge._prepare_command(command, key), key)

    ax_time.sleep.assert_called_once()
    assert services.set_attribute_calls == [("window-1", "AXMain", True)]
    assert isinstance(receipt, DesktopResponse)
    assert not receipt.ok
    assert receipt.result["action_outcome"] == "partial"
    assert (receipt.result["interrupted_by_user"], receipt.result["requires_requery"]) == (True, True)


@pytest.mark.asyncio
async def test_set_value_honors_escape_during_final_verification_wait(
    ax_receipt_bridge: tuple[DesktopBridge, _MacAccessibilityBackend, _BatchedMacServices],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Esc on the last verification wait reports an interruption after the AX write was sent."""
    bridge, backend, services = ax_receipt_bridge
    bridge.grant_local_control(60)
    monkeypatch.setattr(bridge._escape_monitor, "start", lambda: True)
    services.attributes["button"].update(role="AXTextArea", settable=True)
    state = backend.get_app_state(APP_ID)
    services.set_attribute_calls.clear()
    services.apply_value_updates = False
    waits = 0

    def sleep(_seconds: float) -> None:
        nonlocal waits
        waits += 1
        if waits == _VALUE_VERIFICATION_ATTEMPTS:
            bridge._on_physical_escape()

    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", sleep)
    command = _command(
        "set_value",
        parameters={"app": APP_ID, "state_id": state.state_id, "element_index": 1, "value": "updated"},
    )
    key = controller_journal_key(bridge.policy.controller)
    bridge._observations.remember(state, _command("get_app_state"), controller_key=key)
    receipt = await bridge._execute_safely(bridge._prepare_command(command, key), key)

    assert waits == _VALUE_VERIFICATION_ATTEMPTS
    assert services.set_attribute_calls == [("button", "value", "updated")]
    assert isinstance(receipt, DesktopResponse)
    assert not receipt.ok
    assert receipt.result == {
        "interrupted_by_user": True,
        "requires_requery": True,
        "action": "set_value",
        "action_outcome": "unknown",
    }


@pytest.mark.parametrize("drift", ["value", "identifier", "replacement", "disabled", "secure", "window"])
def test_selection_after_edit_rejects_stale_or_replaced_target(drift: str) -> None:
    """Only a same-target batch edit can opt into ignoring the old value fingerprint."""
    backend, services, _ = _batched_backend()
    services.attributes["button"].update(role="AXTextArea", identifier="body", settable=True)
    services.settable_attributes["button"] = {"value", "focused", "AXSelectedTextRange"}
    state = backend.get_app_state(APP_ID)
    backend.set_value(APP_ID, state.state_id, 1, "updated")
    if drift == "identifier":
        services.attributes["button"]["identifier"] = "other-body"
    elif drift == "replacement":
        services.attributes["replacement"] = services.attributes["button"].copy()
        services.attributes["window-1"]["children"] = UserList(["replacement", "password"])
    elif drift == "disabled":
        services.attributes["button"]["enabled"] = False
    elif drift == "secure":
        services.attributes["button"]["subrole"] = "AXSecureTextField"
    elif drift == "window":
        services.window = "window-2"
    with pytest.raises(AccessibilityError):
        backend.select_text(APP_ID, state.state_id, 1, text="updated", allow_value_change=drift != "value")
    assert not any(attr == "AXSelectedTextRange" for _, attr, _ in services.set_attribute_calls)


# ---------------------------------------------------------------------------
# 4. Rich paste (text/md/html) + NSPasteboard save/restore + changeCount safety
# ---------------------------------------------------------------------------


class _FakePasteboardItem:
    def __init__(self, data: dict[str, bytes] | None = None) -> None:
        self._data: dict[str, bytes] = dict(data or {})

    @classmethod
    def alloc(cls) -> _FakePasteboardItem:
        return cls()

    def init(self) -> _FakePasteboardItem:
        return self

    def types(self) -> list[str]:
        return list(self._data)

    def dataForType_(self, pb_type: str) -> bytes | None:
        return self._data.get(pb_type)

    def setString_forType_(self, value: str, pb_type: str) -> bool:
        self._data[pb_type] = value.encode("utf-8")
        return True

    def setData_forType_(self, value: bytes, pb_type: str) -> bool:
        self._data[pb_type] = bytes(value)
        return True


class _FakePasteboard:
    def __init__(self, initial_items: list[_FakePasteboardItem] | None = None) -> None:
        self.items: list[_FakePasteboardItem] = list(initial_items or [])
        self._change_count = 10

    def pasteboardItems(self) -> list[_FakePasteboardItem]:
        return list(self.items)

    def clearContents(self) -> int:
        self.items.clear()
        self._change_count += 1
        return self._change_count

    def writeObjects_(self, objects: list[_FakePasteboardItem]) -> bool:
        self.items = list(objects)
        self._change_count += 1
        return True

    def changeCount(self) -> int:
        return self._change_count


def _install_fake_pasteboard(monkeypatch: pytest.MonkeyPatch, pb: _FakePasteboard) -> None:
    appkit = SimpleNamespace(
        NSPasteboard=SimpleNamespace(generalPasteboard=lambda: pb),
        NSPasteboardItem=_FakePasteboardItem,
        NSPasteboardTypeString="public.utf8-plain-text",
        NSPasteboardTypeHTML="public.html",
        NSData=SimpleNamespace(dataWithBytes_length_=lambda b, _n: bytes(b)),
    )
    monkeypatch.setitem(sys.modules, "AppKit", appkit)


def test_rich_paste_markdown_html_text_and_clipboard_save_restore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rich paste converts md/html, writes both HTML and plain text, sends Cmd+V, and restores prior clipboard."""
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)

    prior_item = _FakePasteboardItem({"public.utf8-plain-text": b"user clipboard", "public.png": b"\x89PNG"})
    pb = _FakePasteboard([prior_item])
    _install_fake_pasteboard(monkeypatch, pb)

    seen_during_paste: list[dict[str, bytes]] = []
    guard_calls = 0

    def guard() -> None:
        nonlocal guard_calls
        guard_calls += 1

    def send_paste(check_clipboard: Callable[[], None]) -> None:
        check_clipboard()
        seen_during_paste.append(dict(pb.items[0]._data))

    md_text = "# Title\n\ncafé — “x” **bold** & <script>alert(1)</script> [docs](https://example.org) [bad](javascript:x)\n\n- item 1\n- `code`"
    macos_paste.paste_with_clipboard(text=md_text, fmt="md", before_paste=guard, send_paste=send_paste)

    assert guard_calls == 1
    assert sleeps == [macos_paste._DEFAULT_RESTORE_DELAY_SECONDS]
    assert len(seen_during_paste) == 1
    pasted = seen_during_paste[0]
    assert list(pasted) == [
        "public.html",
        "public.utf8-plain-text",
        "org.nspasteboard.TransientType",
        "org.nspasteboard.AutoGeneratedType",
    ]
    assert pasted["org.nspasteboard.TransientType"] == pasted["org.nspasteboard.AutoGeneratedType"] == b""
    assert pasted["public.utf8-plain-text"].decode() == md_text
    rendered_html = pasted["public.html"].decode()
    assert rendered_html.startswith('<meta charset="utf-8">')
    assert "café — “x”" in rendered_html
    assert "<h1>Title</h1>" in rendered_html
    assert "<strong>bold</strong>" in rendered_html
    assert "&lt;script&gt;" in rendered_html
    assert '<a href="https://example.org">docs</a>' in rendered_html
    assert "javascript:" not in rendered_html
    assert "<ul><li>item 1</li><li><code>code</code></li></ul>" in rendered_html

    # Original clipboard (both plain text AND binary PNG) was restored verbatim!
    assert len(pb.items) == 1
    assert pb.items[0]._data == {"public.utf8-plain-text": b"user clipboard", "public.png": b"\x89PNG"}

    # HTML format produces clean plain fallback with <script> stripped.
    seen_during_paste.clear()
    html_text = "<p>Line 1<br>café — “x”</p><script>evil()</script>"
    macos_paste.paste_with_clipboard(
        text=html_text,
        fmt="html",
        before_paste=guard,
        send_paste=send_paste,
    )
    assert seen_during_paste[0]["public.utf8-plain-text"].decode() == "Line 1\ncafé — “x”"
    assert seen_during_paste[0]["public.html"].decode() == f'<meta charset="utf-8">{html_text}'

    # User-modified changeCount safety: if user copies something new during wait, we do NOT overwrite it!
    def user_copies_during_paste(check_clipboard: Callable[[], None]) -> None:
        check_clipboard()
        pb.clearContents()
        pb.writeObjects_([_FakePasteboardItem({"public.utf8-plain-text": b"new user copy"})])

    with pytest.raises(macos_paste.ClipboardChangedError, match="clipboard changed during paste") as raised:
        macos_paste.paste_with_clipboard(
            text="line1\nline2",
            fmt="text",
            before_paste=guard,
            send_paste=user_copies_during_paste,
        )
    assert raised.value.input_sent
    assert pb.items[0]._data == {"public.utf8-plain-text": b"new user copy"}


def test_rich_paste_concealed_items_write_exception_and_single_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Paste skips concealed/transient restores, restores after write failure, and runs the pre-send guard once."""
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    monkeypatch.setattr("mindroom.desktop.accessibility.time.sleep", lambda _s: None)

    # Concealed/transient password-manager clipboard items must NEVER be restored after paste.
    for marker_type in ("org.nspasteboard.ConcealedType", "org.nspasteboard.TransientType"):
        secret_item = _FakePasteboardItem({"public.utf8-plain-text": b"super-secret-pw", marker_type: b""})
        secret_pb = _FakePasteboard([secret_item])
        _install_fake_pasteboard(monkeypatch, secret_pb)
        macos_paste.paste_with_clipboard(
            text="hello",
            fmt="text",
            before_paste=lambda: None,
            send_paste=lambda _check: None,
        )
        assert secret_pb.items == []

    # An Objective-C exception during writeObjects_ after clearContents() still restores the prior clipboard.
    class _FailingWritePasteboard(_FakePasteboard):
        def writeObjects_(self, objects: list[_FakePasteboardItem]) -> bool:
            if len(objects) == 1 and objects[0]._data.get("public.utf8-plain-text") == b"boom":
                msg = "Simulated NSPasteboard write failure"
                raise RuntimeError(msg)
            return super().writeObjects_(objects)

    failing_pb = _FailingWritePasteboard([_FakePasteboardItem({"public.utf8-plain-text": b"survive-error"})])
    _install_fake_pasteboard(monkeypatch, failing_pb)
    with pytest.raises(RuntimeError, match="Simulated NSPasteboard write failure"):
        macos_paste.paste_with_clipboard(
            text="boom",
            fmt="text",
            before_paste=lambda: None,
            send_paste=lambda _check: None,
        )
    assert len(failing_pb.items) == 1
    assert failing_pb.items[0]._data == {"public.utf8-plain-text": b"survive-error"}

    # Pre-send window change via prepare_keyboard raises AccessibilityError (NOT OutcomeUnknown) because guard runs once.
    backend, services, _ = _batched_backend()
    services.app_attribute_errors["AXManualAccessibility"] = -25205
    state = backend.get_app_state("com.example.Editor")
    target = backend.prepare_keyboard(InputDestination("com.example.Editor", state.state_id))
    window_pb = _FakePasteboard([_FakePasteboardItem({"public.utf8-plain-text": b"before-change"})])
    _install_fake_pasteboard(monkeypatch, window_pb)
    services.attributes["window-1"]["position"] = SimpleNamespace(x=999, y=999)
    with pytest.raises(AccessibilityError, match="before any input was sent") as exc_info:
        macos_paste.paste_with_clipboard(
            text="never-sent",
            fmt="text",
            before_paste=target,
            send_paste=lambda _check: pytest.fail("send_paste must not run after guard failure"),
        )
    assert not isinstance(exc_info.value, AccessibilityActionOutcomeUnknownError)
    assert window_pb.items[0]._data == {"public.utf8-plain-text": b"before-change"}


def test_expanded_safe_shortcuts() -> None:
    """Normalize the expanded app-local shortcuts but still reject OS-level chords."""
    for raw, expected in (
        (["space"], ("space",)),
        (["cmd", "s"], ("command", "s")),
        (["cmd", "l"], ("command", "l")),
        (["cmd", "k"], ("command", "k")),
        (["cmd", "enter"], ("command", "enter")),
        (["shift", "return"], ("shift", "return")),
        (["cmd", "shift", "f"], ("command", "shift", "f")),
    ):
        assert normalize_key_chord(raw) == expected

    for forbidden in (
        ["cmd", "q"],
        ["command", "q"],
        ["cmd", "space"],
        ["cmd", "tab"],
        ["cmd", "option", "esc"],
        ["cmd", "w"],
        ["command", "w"],
    ):
        with pytest.raises(ValueError, match="allowed"):
            normalize_key_chord(forbidden)


# ---------------------------------------------------------------------------
# 5. wait_for, paste, select_text inside batch & gui_actions
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_batch_supports_wait_for_paste_select_text_and_prevalidates_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """wait_for, paste, and select_text are pre-validated in protocol and execute cleanly inside batch steps."""
    monkeypatch.setattr("mindroom.desktop.os_safety.is_macos_screen_locked", lambda: False)
    steps = validate_batch_steps(
        [
            {"action": "click_element", "element_index": 0, "click_count": 3, "modifiers": ["cmd"]},
            {"action": "wait_for", "text": "Ready", "timeout_ms": 1_500},
            {"action": "select_text", "element_index": 0, "text": "Save"},
            {"action": "paste", "text": "Line 1\n**Line 2**", "format": "md", "element_index": 0},
        ],
        settle_ms=500,
    )
    assert batch_duration_ms(steps, settle_ms=500) == 2_000
    assert steps[1] == {"action": "wait_for", "text": "Ready", "state": "present", "timeout_ms": 1_500}

    with pytest.raises(DesktopProtocolError, match=f"exceed {_MAX_BATCH_TOTAL_WAIT_MS}ms"):
        validate_batch_steps(
            [
                {"action": "wait_for", "text": "Step 1", "timeout_ms": 2_000},
                {"action": "wait_for", "text": "Step 2", "timeout_ms": 1_500},
            ],
        )

    # Execute wait_for inside execute_batch_step: polls until matching element appears.
    poll_count = 0
    now = [100.0]

    class _PollingProvider(FakeProvider):
        def get_app_state(self, app_id: str, **_kwargs: object) -> AccessibilityState:
            nonlocal poll_count
            poll_count += 1
            label = "Loading" if poll_count == 1 else "Ready"
            el = AccessibilityElement(0, 0, None, "AXStaticText", None, label, None, True, False, None, ())
            return AccessibilityState(f"st-{poll_count}", app_id, "Editor", DesktopRect(0, 0, 800, 600), (el,), False)

    provider = _PollingProvider()

    async def fake_sleep(seconds: float) -> None:
        now[0] += seconds

    cmd = _command("batch", parameters={"app": APP_ID, "state_id": "state-1"})
    await execute_batch_step(
        provider,
        cmd,
        step_action="wait_for",
        step_parameters={"text": "Ready", "state": "present", "timeout_ms": 1_000},
        sleep=fake_sleep,
        monotonic_clock=lambda: now[0],
    )
    assert poll_count == 2

    # Timeout raises AccessibilityError cleanly.
    with pytest.raises(AccessibilityError, match="timed out"):
        await execute_batch_step(
            provider,
            cmd,
            step_action="wait_for",
            step_parameters={"text": "NeverAppears", "state": "present", "timeout_ms": 200},
            sleep=fake_sleep,
            monotonic_clock=lambda: now[0],
        )

    # Semantic select_text and fallback paste / click_count / modifiers dispatch through gui_actions.
    await execute_semantic_control(
        provider,
        _command(
            "click_element",
            parameters={
                "app": APP_ID,
                "state_id": "state-1",
                "element_index": 0,
                "click_count": 3,
                "modifiers": ["shift"],
            },
        ),
        destination=InputDestination(APP_ID, "state-1"),
    )
    await execute_semantic_control(
        provider,
        _command(
            "select_text",
            parameters={"app": APP_ID, "state_id": "state-1", "element_index": 0, "start": 1, "end": 4},
        ),
        destination=InputDestination(APP_ID, "state-1"),
    )
    await execute_fallback_control(
        provider,
        _command("paste", parameters={"app": APP_ID, "state_id": "state-1", "text": "hi\nthere", "format": "md"}),
        destination=InputDestination(APP_ID, "state-1"),
    )
    await execute_fallback_control(
        provider,
        _command(
            "click",
            parameters={
                "app": APP_ID,
                "state_id": "state-1",
                "x": 100,
                "y": 200,
                "click_count": 3,
                "modifiers": ["cmd"],
            },
        ),
        destination=InputDestination(APP_ID, "state-1"),
    )
    assert ("click_element", (APP_ID, "state-1", 0, 3, ["shift"])) in provider.calls
    assert ("select_text", (APP_ID, "state-1", 0, None, 1, 4)) in provider.calls
    assert ("paste", (APP_ID, "state-1", "hi\nthere", "md", None)) in provider.calls
    assert ("click", (APP_ID, "state-1", 100, 200, "left", 3, ["cmd"])) in provider.calls


# ---------------------------------------------------------------------------
# 6. Native macOS ImageIO thumbnail + JPEG fast-path & Pillow fallback
# ---------------------------------------------------------------------------


def test_imageio_jpeg_fast_path_handles_landscape_portrait_and_pillow_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ImageIO encodes CGImage directly to resized JPEG without PNG/Pillow, falling back cleanly when unavailable."""
    recorded_props: list[dict[object, object]] = []
    finalize_result = [True]

    class _FakeMutableData:
        def __init__(self) -> None:
            self.payload = bytearray()

        def __bytes__(self) -> bytes:
            return bytes(self.payload)

    def create_dest(buffer: _FakeMutableData, uti: str, count: int, _opts: object) -> tuple[_FakeMutableData, str, int]:
        assert uti == "public.jpeg"
        assert count == 1
        return buffer, uti, count

    encoded_dimensions = iter([(320, 178), (319, 573), (800, 600), (800, 600)])

    def add_image(dest: tuple[_FakeMutableData, str, int], _cg: object, props: dict[object, object]) -> None:
        recorded_props.append(dict(props))
        buffer = io.BytesIO()
        Image.new("RGB", next(encoded_dimensions)).save(buffer, format="JPEG")
        dest[0].payload.extend(buffer.getvalue())

    fake_imageio = SimpleNamespace(
        CGImageDestinationCreateWithData=create_dest,
        CGImageDestinationAddImage=add_image,
        CGImageDestinationFinalize=lambda _dest: finalize_result[0],
        kCGImageDestinationLossyCompressionQuality="quality",
        kCGImageDestinationImageMaxPixelSize="max_pixel_size",
    )
    fake_quartz = SimpleNamespace(
        CGImageGetWidth=lambda img: img["w"],
        CGImageGetHeight=lambda img: img["h"],
    )
    fake_foundation = SimpleNamespace(NSMutableData=SimpleNamespace(data=_FakeMutableData))

    monkeypatch.setitem(sys.modules, "ImageIO", fake_imageio)
    monkeypatch.setitem(sys.modules, "Quartz", fake_quartz)
    monkeypatch.setitem(sys.modules, "Foundation", fake_foundation)

    # ImageIO can produce a dimension one pixel smaller than predicted on either axis.
    for source, longest_edge, actual in [((901, 503), 320, (320, 178)), ((503, 901), 573, (319, 573))]:
        capture = macos_imageio.encode_cgimage_to_jpeg({"w": source[0], "h": source[1]}, max_width=320, jpeg_quality=20)
        assert capture is not None
        assert (capture.source_width, capture.source_height) == source
        with Image.open(io.BytesIO(capture.content)) as jpeg:
            assert (capture.image_width, capture.image_height) == jpeg.size == actual
        assert recorded_props[-1] == {"quality": 0.2, "max_pixel_size": longest_edge}

    # Already within max_width -> omits max_pixel_size so no upscaling/resampling happens.
    small = macos_imageio.encode_cgimage_to_jpeg({"w": 800, "h": 600}, max_width=1600, jpeg_quality=85)
    assert small is not None
    assert (small.image_width, small.image_height) == (800, 600)
    assert recorded_props[-1] == {"quality": 0.85}

    # Finalize failure returns None -> signals clean Pillow fallback.
    finalize_result[0] = False
    assert macos_imageio.encode_cgimage_to_jpeg({"w": 800, "h": 600}, max_width=1600, jpeg_quality=80) is None


def test_provider_screenshot_uses_imageio_fast_path_and_falls_back_to_pillow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LocalDesktopProvider.screenshot() skips Pillow when ImageIO succeeds and falls back cleanly otherwise."""
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr("mindroom.desktop.macos_input.screen_size", lambda: (1920, 1080))

    region = DesktopRect(100, 50, 800, 600)
    state = AccessibilityState("s1", APP_ID, "Editor", region, (), False)
    fake_ax = SimpleNamespace(
        prepare_capture=lambda _app, _sid: SimpleNamespace(
            state=state,
            process_id=42,
            window_id=7,
            attached_sheets=(),
            allow_xpc_panel=False,
        ),
    )
    provider = LocalDesktopProvider(
        allowed_app_ids=frozenset({APP_ID}),
        max_screenshot_width=1000,
        jpeg_quality=80,
        accessibility_backend=fake_ax,  # type: ignore[arg-type]
    )
    provider._display_geometry = provider._primary_display_geometry
    assert provider._capture_app_window is _capture_macos_window

    monkeypatch.setattr("mindroom.desktop.provider._capture_macos_window_cgimage", lambda *_a, **_kw: "raw-cgimage")
    pillow_decode_called = Mock()
    monkeypatch.setattr("mindroom.desktop.provider._pillow_image_from_macos_capture", pillow_decode_called)

    # (a) Fast-path succeeds -> Pillow decode is NEVER invoked.
    monkeypatch.setattr(
        macos_imageio,
        "encode_cgimage_to_jpeg",
        lambda _cg, *, max_width, **_kw: macos_imageio.EncodedCapture(
            content=b"\xff\xd8\xffdirect-imageio",
            source_width=1600,
            source_height=1200,
            image_width=max_width,
            image_height=750,
        ),
    )
    capture = provider.screenshot(app_id=APP_ID, state_id="s1")
    assert capture.content == b"\xff\xd8\xffdirect-imageio"
    assert (capture.image_width, capture.image_height) == (1000, 750)
    assert capture.coordinates is not None
    assert capture.coordinates["capture_scale"] == 2.0
    pillow_decode_called.assert_not_called()

    # (b) ImageIO unavailable (returns None) -> falls back cleanly to Pillow encoding.
    monkeypatch.setattr(macos_imageio, "encode_cgimage_to_jpeg", lambda *_a, **_kw: None)
    pillow_img = Image.new("RGB", (1600, 1200), color=(10, 20, 30))
    monkeypatch.setattr("mindroom.desktop.provider._pillow_image_from_macos_capture", lambda _cg: pillow_img)
    fallback_capture = provider.screenshot(app_id=APP_ID, state_id="s1")
    assert fallback_capture.mime_type == "image/jpeg"
    assert (fallback_capture.image_width, fallback_capture.image_height) == (1000, 750)
    with Image.open(io.BytesIO(fallback_capture.content)) as decoded:
        assert decoded.size == (1000, 750)


@pytest.mark.parametrize("sent_chunks", [0, 1])
def test_blocking_sheet_refusal_tracks_keyboard_delivery(monkeypatch: pytest.MonkeyPatch, sent_chunks: int) -> None:
    """Report dry vs partial when a sheet steals focus at the text delivery boundary."""
    backend, services, _ = _batched_backend()
    services.attributes["button"].update(role="AXTextArea", settable=True)
    services.settable_attributes["button"] = {"value", "focused"}
    services.focused_element = "button"
    state = backend.get_app_state(APP_ID)

    def type_chunks(
        _pid: int,
        _wid: int,
        _text: str,
        *,
        before_chunk: Callable[[], None],
        before_focus: Callable[[], None],
        on_focus: Callable[[], None],
    ) -> None:
        before_focus()
        on_focus()
        if sent_chunks:
            before_chunk()
            services.attributes["button"]["value"] = "first chunk"
        services.attributes["window-1"]["sheets"] = ["sheet"]
        services.attributes["sheet"] = {"role": "AXSheet"}
        services.focused_element = "sheet"
        before_chunk()
        pytest.fail("A chunk would be sent to the blocking sheet")

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr("mindroom.desktop.os_safety.is_macos_screen_locked", lambda: False)
    monkeypatch.setattr("mindroom.desktop.provider._macos_window_id", lambda *_args, **_kwargs: 7)
    monkeypatch.setattr(macos_input, "type_text_background", type_chunks)
    provider = LocalDesktopProvider(allowed_app_ids=frozenset({APP_ID}), accessibility_backend=backend)
    expected_outcome = "may be partial" if sent_chunks else "No input for this action was sent"
    with pytest.raises(AccessibilityBlockingSheetError, match=f"blocking sheet.*{expected_outcome}") as exc:
        provider.type_text(
            destination=InputDestination(APP_ID, state.state_id),
            element_index=1,
            text="first chunk, then second",
        )
    assert exc.value.input_sent is bool(sent_chunks)
    assert services.attributes["button"]["value"] == ("first chunk" if sent_chunks else "draft")


class _PasteClock:
    def __init__(self) -> None:
        self.now = 100.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        """Return the current fake monotonic time."""
        return self.now

    def sleep(self, delay: float) -> None:
        """Advance time and record the requested delay."""
        self.sleeps.append(delay)
        self.now += delay


@pytest.fixture
def paste_clock(monkeypatch: pytest.MonkeyPatch) -> _PasteClock:
    """Advance paste verification time without real sleeps or changes to the AX and clipboard clocks."""
    clock = _PasteClock()
    monkeypatch.setattr(desktop_provider, "time", clock)
    return clock


@pytest.mark.parametrize(("element_targeted", "applies_change"), [(True, True), (False, True), (True, False)])
def test_plain_paste_edits_native_selection_in_background_without_clipboard(
    monkeypatch: pytest.MonkeyPatch,
    paste_clock: _PasteClock,
    element_targeted: bool,
    applies_change: bool,
) -> None:
    """Native selected-text writes use the exact editor after earlier batch value changes."""
    backend, services, workspace = _batched_backend()
    workspace.applications[0].active = False
    services.attributes["button"].update(role="AXTextArea", settable=True)
    services.settable_attributes["button"] = {"value", "focused", "AXSelectedText"}
    services.focused_element = "button"
    state = backend.get_app_state(APP_ID)
    backend.set_value(APP_ID, state.state_id, 1, "earlier edit")
    if element_targeted:
        # Inactive apps need not expose an app-level focused window; the exact AX element is pinned.
        services.windows, services.window = ["window-1"], None
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr("mindroom.desktop.os_safety.is_macos_screen_locked", lambda: False)
    monkeypatch.setattr(macos_paste, "paste_with_clipboard", lambda **_kwargs: pytest.fail("No clipboard access"))
    monkeypatch.setattr(
        LocalDesktopProvider,
        "_check_macos_keyboard_safety",
        lambda *_a, **_kw: pytest.fail("Native selected-text insertion is not keyboard input"),
    )
    provider = LocalDesktopProvider(allowed_app_ids=frozenset({APP_ID}), accessibility_backend=backend)

    services.apply_value_updates = applies_change

    def paste() -> None:
        provider.paste(
            destination=InputDestination(
                APP_ID,
                state.state_id,
                validation="same_window" if not element_targeted else "fresh_state",
            ),
            text="first line\nsecond line",
            element_index=1 if element_targeted else None,
            allow_value_change=element_targeted,
        )

    if applies_change:
        paste()
        assert services.attributes["button"]["value"] == "first line\nsecond line"
    else:
        with pytest.raises(AccessibilityActionOutcomeUnknownError, match="Could not verify"):
            paste()
        assert services.attributes["button"]["value"] == "earlier edit"
        assert sum(paste_clock.sleeps) == pytest.approx(3.0)
    assert services.set_attribute_calls.count(("button", "AXSelectedText", "first line\nsecond line")) == 1
    assert services.performed_actions == []
    assert not workspace.applications[0].active
    assert workspace.applications[0].activation_options == []


@pytest.mark.parametrize("ax_error", [-25205, -25208, -25204])
def test_plain_paste_falls_back_only_for_unsupported_ax_write(monkeypatch: pytest.MonkeyPatch, ax_error: int) -> None:
    """An unsupported native write can use the clipboard; an uncertain outcome cannot be retried."""
    backend, services, _ = _batched_backend()
    services.attributes["button"].update(role="AXTextArea", settable=True)
    services.settable_attributes["button"] = {"value", "focused", "AXSelectedText"}
    services.focused_element = "button"
    state = backend.get_app_state(APP_ID)
    native_write = Mock(return_value=ax_error)
    clipboard_paste = Mock()
    monkeypatch.setattr(services, "AXUIElementSetAttributeValue", native_write)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr("mindroom.desktop.provider._macos_window_id", lambda *_args, **_kwargs: 7)
    monkeypatch.setattr(macos_paste, "paste_with_clipboard", clipboard_paste)
    provider = LocalDesktopProvider(allowed_app_ids=frozenset({APP_ID}), accessibility_backend=backend)

    if ax_error == -25204:  # kAXErrorCannotComplete
        with pytest.raises(AccessibilityActionOutcomeUnknownError, match="outcome is unknown"):
            provider.paste(destination=InputDestination(APP_ID, state.state_id), text="payload")
        clipboard_paste.assert_not_called()
    else:
        with pytest.raises(AccessibilityActionOutcomeUnknownError, match="Could not verify"):
            provider.paste(destination=InputDestination(APP_ID, state.state_id), text="payload")
        clipboard_paste.assert_called_once()
    native_write.assert_called_once_with("button", "AXSelectedText", "payload")


def test_plain_paste_stops_if_escape_arrives_during_final_ax_focus_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """An Escape during native paste revalidation must not write the selection or fall back to the clipboard."""
    backend, services, _ = _batched_backend()
    services.attributes["button"].update(role="AXTextArea", settable=True)
    services.settable_attributes["button"] = {"value", "focused", "AXSelectedText"}
    services.focused_element = "button"
    state = backend.get_app_state(APP_ID)
    checked_selected_text = False
    interrupted = False
    is_settable = services.AXUIElementIsAttributeSettable
    copy_attribute = services.AXUIElementCopyAttributeValue

    def record_settable(reference: object, attribute: str, unused: object) -> tuple[int, bool]:
        nonlocal checked_selected_text
        if attribute == "AXSelectedText":
            checked_selected_text = True
        return is_settable(reference, attribute, unused)

    def copy_attribute_with_escape(reference: object, attribute: str, unused: object) -> tuple[int, object | None]:
        nonlocal interrupted
        result = copy_attribute(reference, attribute, unused)
        if checked_selected_text and attribute == services.kAXFocusedUIElementAttribute:
            interrupted = True
        return result

    monkeypatch.setattr(services, "AXUIElementIsAttributeSettable", record_settable)
    monkeypatch.setattr(services, "AXUIElementCopyAttributeValue", copy_attribute_with_escape)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(macos_paste, "paste_with_clipboard", lambda **_kwargs: pytest.fail("No clipboard access"))
    provider = LocalDesktopProvider(allowed_app_ids=frozenset({APP_ID}), accessibility_backend=backend)

    with pytest.raises(UserInterruptedError) as error:
        provider.paste(
            destination=InputDestination(APP_ID, state.state_id),
            text="do not insert",
            is_interrupted=lambda: interrupted,
        )
    assert interrupted
    assert not error.value.input_sent
    assert not any(attribute == "AXSelectedText" for _, attribute, _ in services.set_attribute_calls)


@pytest.fixture
def inactive_editor(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[_MacAccessibilityBackend, _BatchedMacServices, FakeWorkspace, _FakePasteboard]:
    """Expose an inactive editor with Paste and Undo menu items and an owned fake pasteboard."""
    backend, services, workspace = _batched_backend()
    app = workspace.applications[0]
    previous = FakeRunningApplication(pid=7, bundle_id="com.example.Previous")
    app.active = False
    workspace.applications.append(previous)
    editor = services.attributes["button"]
    editor.update(role="AXTextArea", settable=True, value="")
    services.focused_element = "button"
    services.attributes.update(
        {
            ("app", 42): {"AXMenuBar": "menubar"},
            "menubar": {"role": "AXMenuBar", "children": ["edit"]},
            "edit": {"role": "AXMenuBarItem", "children": ["menu"]},
            "menu": {"role": "AXMenu", "children": ["paste", "undo"]},
            "paste": {"role": "AXMenuItem", "AXMenuItemCmdChar": "V", "enabled": True},
            "undo": {"role": "AXMenuItem", "AXMenuItemCmdChar": "Z", "enabled": True},
        },
    )
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr("mindroom.desktop.os_safety.is_macos_screen_locked", lambda: False)
    monkeypatch.setattr("mindroom.desktop.provider._macos_window_id", lambda *_a, **_kw: 7)
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    saved = {"public.utf8-plain-text": b"original clipboard"}
    pb = _FakePasteboard([_FakePasteboardItem(saved)])
    _install_fake_pasteboard(monkeypatch, pb)

    monkeypatch.setattr(macos_input, "keypress_background", lambda *_a, **_kw: pytest.fail("No raw paste fallback"))
    return backend, services, workspace, pb


def _paste_into_inactive_editor(backend: _MacAccessibilityBackend) -> None:
    state = backend.get_app_state(APP_ID)
    provider = LocalDesktopProvider(allowed_app_ids=frozenset({APP_ID}), accessibility_backend=backend)
    provider.paste(destination=InputDestination(APP_ID, state.state_id), text="**body**", fmt="md", element_index=1)


@pytest.mark.parametrize("owner_pid", [42, 7, None])
def test_cmd_v_checks_secure_input_before_enabled_menu_press(
    monkeypatch: pytest.MonkeyPatch,
    inactive_editor: tuple[_MacAccessibilityBackend, _BatchedMacServices, FakeWorkspace, _FakePasteboard],
    owner_pid: int | None,
) -> None:
    """Cmd+V must not use an enabled AX menu to bypass Secure Input for its owner."""
    backend, services, _, _ = inactive_editor  # Also installs a tripwire for raw key injection.
    secure = macos_secure_input.SecureInputState(enabled=True, owner_pid=owner_pid)
    monkeypatch.setattr(macos_secure_input, "secure_input_state", lambda: secure)
    state = backend.get_app_state(APP_ID)
    provider = LocalDesktopProvider(allowed_app_ids=frozenset({APP_ID}), accessibility_backend=backend)
    destination = InputDestination(APP_ID, state.state_id)
    assert services.attributes["paste"]["enabled"]
    if owner_pid == 42:
        with pytest.raises(DesktopGUIError, match=r"Secure Event Input.*PID 42"):
            provider.keypress(destination=destination, keys=["cmd", "v"], element_index=1)
        assert services.performed_actions == []
    else:
        provider.keypress(destination=destination, keys=["cmd", "v"], element_index=1)
        assert services.performed_actions == [("paste", "AXPress")]


@pytest.mark.usefixtures("paste_clock")
@pytest.mark.parametrize(
    "result",
    ["inserted", "no-edit", "disabled", "focus-drift", "secure-input", "late-secure-input"],
)
def test_inactive_editor_markdown_paste_and_undo(
    monkeypatch: pytest.MonkeyPatch,
    inactive_editor: tuple[_MacAccessibilityBackend, _BatchedMacServices, FakeWorkspace, _FakePasteboard],
    result: str,
) -> None:
    """A pinned inactive editor is changed only by enabled menu items, and paste must prove an edit."""
    backend, services, workspace, pb = inactive_editor
    editor = services.attributes["button"]
    previous = workspace.frontmostApplication()
    saved = pb.items[0]._data.copy()
    services.attributes["paste"]["enabled"] = result != "disabled"
    initial_count = pb.changeCount()

    def secure_input_state() -> macos_secure_input.SecureInputState:
        blocked = result == "secure-input" or (result == "late-secure-input" and pb.changeCount() != initial_count)
        return macos_secure_input.SecureInputState(enabled=True, owner_pid=42 if blocked else 7)

    monkeypatch.setattr(macos_secure_input, "secure_input_state", secure_input_state)
    open_pasteboard = Mock(return_value=pb)
    monkeypatch.setattr(sys.modules["AppKit"].NSPasteboard, "generalPasteboard", open_pasteboard)

    def press_paste() -> None:
        assert workspace.frontmostApplication() is previous
        assert pb.items[0]._data["public.html"] == b'<meta charset="utf-8"><p><strong>body</strong></p>'
        if result == "inserted":
            editor["value"] = "body\n"

    services.action_hooks[("paste", "AXPress")] = press_paste
    if result == "focus-drift":
        editor_value = backend._editor_value

        def move_focus_during_sample(
            app_reference: object,
            reference: object | None,
            *,
            window: object | None = None,
        ) -> EditorValueSample:
            services.focused_element = "password"
            return editor_value(app_reference, reference, window=window)

        monkeypatch.setattr(backend, "_editor_value", move_focus_during_sample)

    if result != "inserted":
        error_type, message = {
            "disabled": (
                AccessibilityError,
                r"no Markdown paste was sent.*format='text' only if formatting is optional and the target supports native text insertion",
            ),
            "focus-drift": (AccessibilityActionOutcomeUnknownError, "exact text-field focus or target changed"),
            "no-edit": (AccessibilityActionOutcomeUnknownError, "Could not verify"),
            "secure-input": (DesktopGUIError, r"Secure Event Input.*PID 42"),
            "late-secure-input": (DesktopGUIError, r"Secure Event Input.*PID 42"),
        }[result]
        with pytest.raises(error_type, match=message) as raised:
            _paste_into_inactive_editor(backend)
        assert type(raised.value) is error_type
        assert services.performed_actions == ([("paste", "AXPress")] if result == "no-edit" else [])
        if result == "secure-input":
            open_pasteboard.assert_not_called()
            assert pb.changeCount() == initial_count
        elif result == "late-secure-input":
            open_pasteboard.assert_called_once_with()
    else:
        _paste_into_inactive_editor(backend)
        assert editor["value"] == "body\n"
        editor["value"] = "body\na"  # The editor's native typing transaction precedes Undo.
        services.action_hooks[("undo", "AXPress")] = lambda: editor.update(value="body\n")
        monkeypatch.setattr(
            macos_secure_input,
            "secure_input_state",
            lambda: macos_secure_input.SecureInputState(
                enabled=True,
                owner_pid=42,
            ),
        )
        state = backend.get_app_state(APP_ID)
        provider = LocalDesktopProvider(allowed_app_ids=frozenset({APP_ID}), accessibility_backend=backend)
        provider.keypress(destination=InputDestination(APP_ID, state.state_id), keys=["cmd", "z"], element_index=1)
        assert editor["value"] == "body\n"
        assert services.performed_actions == [("paste", "AXPress"), ("undo", "AXPress")]
    assert pb.items[0]._data == saved
    assert workspace.frontmostApplication() is previous
    assert all(not app.activation_options for app in workspace.applications)
    assert services.frontmost_calls == []


@pytest.mark.parametrize("first_read", ["ax-timeout", "unchanged", "different-editor"])
@pytest.mark.parametrize("element_index", [None, 1], ids=["untargeted", "pinned-element"])
def test_markdown_paste_polls_the_original_editor(
    monkeypatch: pytest.MonkeyPatch,
    inactive_editor: tuple[_MacAccessibilityBackend, _BatchedMacServices, FakeWorkspace, _FakePasteboard],
    paste_clock: _PasteClock,
    first_read: str,
    element_index: int | None,
) -> None:
    """Transient AX errors and old values can recover, but a different editor cannot verify the paste."""
    backend, services, _, _ = inactive_editor
    copy_attribute = services.AXUIElementCopyAttributeValue
    focus_attr = services.kAXFocusedWindowAttribute if element_index is None else services.kAXFocusedUIElementAttribute
    post_paste_reads = 0

    def read_with_delayed_edit(ref: object, attr: str, unused: object) -> tuple[int, object | None]:
        nonlocal post_paste_reads
        if services.performed_actions and attr == focus_attr:
            post_paste_reads += 1
            if post_paste_reads == 1 and first_read == "ax-timeout":
                return -25204, None  # AppKit cannot answer while it imports the HTML.
            if post_paste_reads == 2:
                services.attributes["button"]["value"] = "body\n"
        return copy_attribute(ref, attr, unused)

    monkeypatch.setattr(services, "AXUIElementCopyAttributeValue", read_with_delayed_edit)
    if first_read == "different-editor":
        services.attributes["other-editor"] = {"role": "AXTextArea", "value": "other text"}
        services.action_hooks[("paste", "AXPress")] = lambda: setattr(services, "focused_element", "other-editor")
    state = backend.get_app_state(APP_ID)
    provider = LocalDesktopProvider(allowed_app_ids=frozenset({APP_ID}), accessibility_backend=backend)
    destination = InputDestination(APP_ID, state.state_id)
    if first_read == "different-editor":
        with pytest.raises(AccessibilityActionOutcomeUnknownError, match="Could not verify"):
            provider.paste(destination=destination, text="**body**", fmt="md", element_index=element_index)
        assert post_paste_reads == 1
        assert paste_clock.sleeps == []
        assert ("other-editor", services.kAXValueAttribute) not in services.single_attr_calls
    else:
        provider.paste(destination=destination, text="**body**", fmt="md", element_index=element_index)
        assert services.attributes["button"]["value"] == "body\n"
        assert post_paste_reads == 2
        assert paste_clock.sleeps == [0.05]
    assert services.performed_actions == [("paste", "AXPress")]


@pytest.mark.parametrize("refusal_reason", ["computer_control_ended", "screen_locked"])
@pytest.mark.parametrize("block_during", ["sleep", "read"])
def test_markdown_paste_verification_obeys_live_observation_access(
    monkeypatch: pytest.MonkeyPatch,
    inactive_editor: tuple[_MacAccessibilityBackend, _BatchedMacServices, FakeWorkspace, _FakePasteboard],
    paste_clock: _PasteClock,
    refusal_reason: str,
    block_during: str,
) -> None:
    """Revoking control or locking the screen blocks new AX reads and invalidates in-flight results."""
    backend, services, _, _ = inactive_editor
    allowed_app_ids = frozenset({"com.example.Previous"})
    backend._allowed_app_ids = allowed_app_ids
    provider = LocalDesktopProvider(allowed_app_ids=allowed_app_ids, accessibility_backend=backend)
    blocked = False
    value_reads = 0
    copy_attribute = services.AXUIElementCopyAttributeValue
    sleep = paste_clock.sleep

    def scope() -> DesktopAppScope:
        return "computer_control_ended" if blocked and refusal_reason == "computer_control_ended" else "computer"

    def block_observation() -> None:
        nonlocal blocked
        blocked = True
        services.attributes["button"]["value"] = "body\n"

    def read_value(ref: object, attr: str, unused: object) -> tuple[int, object | None]:
        nonlocal value_reads
        if services.performed_actions:
            assert not blocked, "Verification must not start an AX read after observation is blocked"
            if (ref, attr) == ("button", services.kAXValueAttribute):
                value_reads += 1
                if block_during == "read":
                    block_observation()
        return copy_attribute(ref, attr, unused)

    def block_while_waiting(delay: float) -> None:
        sleep(delay)
        block_observation()

    monkeypatch.setattr(
        "mindroom.desktop.os_safety.is_macos_screen_locked",
        lambda: blocked and refusal_reason == "screen_locked",
    )
    monkeypatch.setattr(services, "AXUIElementCopyAttributeValue", read_value)
    if block_during == "sleep":
        monkeypatch.setattr(paste_clock, "sleep", block_while_waiting)
    with desktop_app_scope(scope):
        state = backend.get_app_state(APP_ID)
        with pytest.raises(AccessibilityActionOutcomeUnknownError) as raised:
            provider.paste(destination=InputDestination(APP_ID, state.state_id), text="**body**", fmt="md")
    assert raised.value.refusal is not None
    assert raised.value.refusal.reason == refusal_reason
    assert value_reads == 1
    assert paste_clock.sleeps == ([0.05] if block_during == "sleep" else [])
    assert services.performed_actions == [("paste", "AXPress")]


@pytest.mark.parametrize("during_read", [False, True])
def test_markdown_paste_reports_escape_during_verification_as_input_sent(
    monkeypatch: pytest.MonkeyPatch,
    inactive_editor: tuple[_MacAccessibilityBackend, _BatchedMacServices, FakeWorkspace, _FakePasteboard],
    paste_clock: _PasteClock,
    during_read: bool,
) -> None:
    """Escape after delivery skips the AX read or takes priority over the edit it verifies."""
    backend, services, _, _ = inactive_editor
    interrupted = False
    copy_attribute = services.AXUIElementCopyAttributeValue

    def read_with_escape(ref: object, attr: str, unused: object) -> tuple[int, object | None]:
        nonlocal interrupted
        if services.performed_actions and (ref, attr) == ("button", services.kAXValueAttribute):
            interrupted = True
        return copy_attribute(ref, attr, unused)

    monkeypatch.setattr(services, "AXUIElementCopyAttributeValue", read_with_escape)
    services.action_hooks[("paste", "AXPress")] = lambda: services.attributes["button"].update(value="body\n")
    state = backend.get_app_state(APP_ID)
    provider = LocalDesktopProvider(allowed_app_ids=frozenset({APP_ID}), accessibility_backend=backend)
    with pytest.raises(UserInterruptedError) as raised:
        provider.paste(
            destination=InputDestination(APP_ID, state.state_id),
            text="**body**",
            fmt="md",
            is_interrupted=lambda: interrupted if during_read else bool(services.performed_actions),
        )
    assert raised.value.input_sent
    assert interrupted is during_read
    assert paste_clock.sleeps == []
    assert services.performed_actions == [("paste", "AXPress")]


@pytest.mark.parametrize(
    ("slow_read", "editor_value", "expected_sleeps"),
    [
        pytest.param(False, "", [0.05, 0.025], id="clipped-sleep"),
        pytest.param(True, "", [], id="late-unchanged"),
        pytest.param(True, "body\n", [], id="late-changed"),
    ],
)
def test_markdown_paste_respects_verification_deadline(
    monkeypatch: pytest.MonkeyPatch,
    inactive_editor: tuple[_MacAccessibilityBackend, _BatchedMacServices, FakeWorkspace, _FakePasteboard],
    paste_clock: _PasteClock,
    slow_read: bool,
    editor_value: str,
    expected_sleeps: list[float],
) -> None:
    """Accept a late edit from an in-flight read, but do not sleep or retry past the deadline."""
    backend, services, _, _ = inactive_editor
    copy_attribute = services.AXUIElementCopyAttributeValue
    post_paste_reads = 0

    def read_editor(ref: object, attr: str, unused: object) -> tuple[int, object | None]:
        nonlocal post_paste_reads
        if services.performed_actions and (ref, attr) == ("button", services.kAXValueAttribute):
            post_paste_reads += 1
            if slow_read:
                paste_clock.now += 0.1
            services.attributes["button"]["value"] = editor_value
        return copy_attribute(ref, attr, unused)

    monkeypatch.setattr(services, "AXUIElementCopyAttributeValue", read_editor)
    state = backend.get_app_state(APP_ID)
    provider = LocalDesktopProvider(allowed_app_ids=frozenset({APP_ID}), accessibility_backend=backend)
    with (
        nullcontext()
        if editor_value
        else pytest.raises(AccessibilityActionOutcomeUnknownError, match="Could not verify")
    ):
        provider.paste(
            destination=InputDestination(APP_ID, state.state_id),
            text="**body**",
            fmt="md",
            deadline_monotonic=paste_clock.now + 0.075,
        )
    assert paste_clock.sleeps == pytest.approx(expected_sleeps)
    assert post_paste_reads == (1 if slow_read else 2)
    assert services.performed_actions == [("paste", "AXPress")]


def test_plain_text_paste_without_native_insertion_explains_disabled_menu(
    inactive_editor: tuple[_MacAccessibilityBackend, _BatchedMacServices, FakeWorkspace, _FakePasteboard],
) -> None:
    """A disabled Paste item also explains recovery after native plain-text insertion is unavailable."""
    backend, services, _, pb = inactive_editor
    services.attributes["paste"]["enabled"] = False
    state = backend.get_app_state(APP_ID)
    provider = LocalDesktopProvider(allowed_app_ids=frozenset({APP_ID}), accessibility_backend=backend)

    with pytest.raises(
        AccessibilityError,
        match=r"no plain-text paste was sent.*bring the app to the front.*re-observe",
    ):
        provider.paste(destination=InputDestination(APP_ID, state.state_id), text="body", fmt="text", element_index=1)

    assert services.performed_actions == []
    assert pb.items[0]._data == {"public.utf8-plain-text": b"original clipboard"}


def test_disabled_undo_in_frontmost_app_suggests_observation_first(
    inactive_editor: tuple[_MacAccessibilityBackend, _BatchedMacServices, FakeWorkspace, _FakePasteboard],
) -> None:
    """Disabled Undo never falls through to a raw keystroke or activates the editor."""
    backend, services, workspace, _ = inactive_editor
    workspace.applications[0].active = True
    workspace.applications[1].active = False
    services.attributes["undo"]["enabled"] = False
    previous = workspace.frontmostApplication()
    state = backend.get_app_state(APP_ID)
    provider = LocalDesktopProvider(allowed_app_ids=frozenset({APP_ID}), accessibility_backend=backend)

    with pytest.raises(
        AccessibilityError,
        match=r"Cmd\+Z menu item is disabled.*Re-observe first.*If the app is inactive and the shortcut is still needed",
    ):
        provider.keypress(destination=InputDestination(APP_ID, state.state_id), keys=["cmd", "z"], element_index=1)

    assert services.performed_actions == []
    assert workspace.frontmostApplication() is previous
    assert all(not app.activation_options for app in workspace.applications)
    assert services.frontmost_calls == []


@pytest.mark.parametrize("during_delivery", [False, True])
def test_clipboard_copy_during_menu_paste(
    monkeypatch: pytest.MonkeyPatch,
    inactive_editor: tuple[_MacAccessibilityBackend, _BatchedMacServices, FakeWorkspace, _FakePasteboard],
    during_delivery: bool,
) -> None:
    """A copy during menu lookup prevents delivery; an in-flight copy makes the outcome unknown."""
    backend, services, _, pb = inactive_editor
    copied = {"public.utf8-plain-text": b"new user copy"}

    def user_copy() -> None:
        pb.clearContents()
        pb.writeObjects_([_FakePasteboardItem(copied)])

    if during_delivery:

        def press_paste() -> None:
            user_copy()
            services.attributes["button"]["value"] = "new user copy"

        services.action_hooks[("paste", "AXPress")] = press_paste
    else:
        read_ax = services.AXUIElementCopyAttributeValue

        def copy_during_menu_checks(ref: object, attribute: str, unused: object) -> tuple[int, object | None]:
            if ref == "paste" and attribute == services.kAXEnabledAttribute:
                user_copy()
            return read_ax(ref, attribute, unused)

        monkeypatch.setattr(services, "AXUIElementCopyAttributeValue", copy_during_menu_checks)

    error = AccessibilityActionOutcomeUnknownError if during_delivery else AccessibilityError
    message = "clipboard changed during paste" if during_delivery else "clipboard changed before delivery"
    with pytest.raises(error, match=message) as raised:
        _paste_into_inactive_editor(backend)
    assert type(raised.value) is error
    assert services.performed_actions == ([("paste", "AXPress")] if during_delivery else [])
    assert pb.items[0]._data == copied


@pytest.fixture
def xpc_paste_editor(monkeypatch: pytest.MonkeyPatch) -> tuple[LocalDesktopProvider, _BatchedMacServices, str]:
    """Expose a pinned XPC filename field and a second editable field in the same routed window."""
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr("mindroom.desktop.os_safety.is_macos_screen_locked", lambda: False)
    backend, services, _ = _batched_backend()
    services.attributes["window-1"]["sheets"] = ["save-sheet"]
    services.attributes["save-sheet"] = {"role": "AXSheet", "children": ["filename"]}
    services.attributes["button"].update(role="AXTextArea", value="old host text")
    services.focused_element = "button"
    services.attributes[("app", 778)] = {services.kAXFocusedUIElementAttribute: "filename"}
    services.attributes["filename"] = {"role": "AXTextField", "value": "old name"}
    services.attributes["other-field"] = {"role": "AXTextField", "value": "other text"}
    read_ax = services.AXUIElementCopyAttributeValue

    def read_panel_window(ref: object, attr: str, unused: object) -> tuple[int, object | None]:
        if (ref, attr) == (("app", 778), services.kAXFocusedWindowAttribute):
            return 0, services.attributes[("app", 778)].get(attr, "save-sheet")
        return read_ax(ref, attr, unused)

    monkeypatch.setattr(services, "AXUIElementCopyAttributeValue", read_panel_window)
    window_ids = dict.fromkeys(("save-sheet", "filename", "other-field"), 81441) | {"window-1": 81440}
    monkeypatch.setattr("mindroom.desktop.accessibility.macos_skylight.ax_window_id", window_ids.get)
    state = backend.get_app_state(APP_ID)
    assert backend.prepare_keyboard(InputDestination(APP_ID, state.state_id)).allow_xpc_panel

    def resolve_panel(
        pid: int,
        rect: DesktopRect,
        *,
        allow_xpc_panel: bool,
        **_kw: object,
    ) -> tuple[int, int, DesktopRect]:
        assert pid == 42
        assert allow_xpc_panel
        return 778, 81441, rect

    monkeypatch.setattr(
        "mindroom.desktop.provider._macos_input_target",
        resolve_panel,
    )
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    _install_fake_pasteboard(monkeypatch, _FakePasteboard([]))

    provider = object.__new__(LocalDesktopProvider)
    provider._accessibility = backend
    provider._allowed_app_ids = frozenset({APP_ID})
    return provider, services, state.state_id


@pytest.mark.usefixtures("paste_clock")
@pytest.mark.parametrize("owner_pid", [778, 42, None], ids=["recipient", "host", "unknown"])
def test_xpc_clipboard_paste_preflights_resolved_secure_input_owner(
    monkeypatch: pytest.MonkeyPatch,
    xpc_paste_editor: tuple[LocalDesktopProvider, _BatchedMacServices, str],
    owner_pid: int | None,
) -> None:
    """Refuse before opening a concealed clipboard only when Secure Input belongs to the resolved recipient."""
    provider, services, state_id = xpc_paste_editor
    saved = {"public.utf8-plain-text": b"original"}
    if owner_pid == 778:
        saved["org.nspasteboard.ConcealedType"] = b""
    item = _FakePasteboardItem(saved)
    pb = _FakePasteboard([item])
    _install_fake_pasteboard(monkeypatch, pb)
    open_pasteboard = Mock(return_value=pb)
    monkeypatch.setattr(sys.modules["AppKit"].NSPasteboard, "generalPasteboard", open_pasteboard)
    secure = macos_secure_input.SecureInputState(enabled=True, owner_pid=owner_pid)
    monkeypatch.setattr(macos_secure_input, "secure_input_state", lambda: secure)

    def paste_key(
        pid: int,
        wid: int,
        keys: tuple[str, ...],
        *,
        before_focus: Callable[[], None],
        on_focus: Callable[[], None],
        before_deliver: Callable[[], None],
    ) -> None:
        before_focus()
        on_focus()
        assert (pid, wid, keys) == (778, 81441, ("command", "v"))
        before_deliver()
        services.attributes["filename"]["value"] = "new name"

    monkeypatch.setattr(macos_input, "keypress_background", paste_key)
    destination = InputDestination(APP_ID, state_id)
    if owner_pid == 778:
        with pytest.raises(DesktopGUIError, match=r"Secure Event Input.*PID 778"):
            provider.paste(destination=destination, text="new name")
        open_pasteboard.assert_not_called()
        assert pb.items == [item]
    else:
        provider.paste(destination=destination, text="new name")
        open_pasteboard.assert_called_once_with()
        assert services.attributes["filename"]["value"] == "new name"
        assert pb.items[0]._data == saved


@pytest.mark.usefixtures("paste_clock")
@pytest.mark.parametrize("delivery", ["clipboard", "no-edit", "native"])
def test_xpc_paste_verifies_only_the_recipient_editor(
    monkeypatch: pytest.MonkeyPatch,
    xpc_paste_editor: tuple[LocalDesktopProvider, _BatchedMacServices, str],
    delivery: str,
) -> None:
    """A changed host editor is not evidence that the routed XPC paste reached its filename field."""
    provider, services, state_id = xpc_paste_editor
    if delivery == "native":
        services.settable_attributes["filename"] = {"AXSelectedText"}
        secure = macos_secure_input.SecureInputState(enabled=True, owner_pid=778)
        monkeypatch.setattr(macos_secure_input, "secure_input_state", lambda: secure)

    def paste_key(
        pid: int,
        wid: int,
        keys: tuple[str, ...],
        *,
        before_focus: Callable[[], None],
        on_focus: Callable[[], None],
        before_deliver: Callable[[], None],
    ) -> None:
        before_focus()
        on_focus()
        assert (pid, wid, keys) == (778, 81441, ("command", "v"))
        before_deliver()
        services.attributes["button"]["value"] = "changed host text"
        if delivery == "clipboard":
            services.attributes["filename"]["value"] = "new name"

    monkeypatch.setattr(macos_input, "keypress_background", paste_key)
    if delivery != "no-edit":
        provider.paste(destination=InputDestination(APP_ID, state_id), text="new name")
        assert services.attributes["filename"]["value"] == "new name"
        if delivery == "native":
            assert services.attributes["button"]["value"] == "old host text"
            assert ("filename", "AXSelectedText", "new name") in services.set_attribute_calls
    else:
        with pytest.raises(AccessibilityActionOutcomeUnknownError, match="Could not verify"):
            provider.paste(destination=InputDestination(APP_ID, state_id), text="new name")


@pytest.mark.parametrize(
    "drift",
    ["wrong-window", "native-field", "native-read-error", "clipboard-field", "after-delivery"],
)
def test_xpc_paste_does_not_retarget_to_another_field(
    monkeypatch: pytest.MonkeyPatch,
    xpc_paste_editor: tuple[LocalDesktopProvider, _BatchedMacServices, str],
    paste_clock: _PasteClock,
    drift: str,
) -> None:
    """Wrong-window and pre-delivery field drift send no input; drift after delivery is not verified."""
    provider, services, state_id = xpc_paste_editor
    focus = services.attributes[("app", 778)]
    delivered = []
    if drift == "wrong-window":
        focus[services.kAXFocusedWindowAttribute] = "window-1"
    if drift == "native-field":
        native_paste = provider._accessibility.paste_selected_text

        def move_before_native(
            app_id: str,
            state_id: str,
            text: str,
            *,
            target: KeyboardTarget,
            is_interrupted: Callable[[], bool] | None,
        ) -> bool:
            focus[services.kAXFocusedUIElementAttribute] = "other-field"
            return native_paste(app_id, state_id, text, target=target, is_interrupted=is_interrupted)

        monkeypatch.setattr(provider._accessibility, "paste_selected_text", move_before_native)
    if drift == "native-read-error":
        monkeypatch.setattr(services, "AXUIElementIsAttributeSettable", lambda *_args: (-25204, False))
    if drift in {"wrong-window", "native-field", "native-read-error"}:
        monkeypatch.setattr(macos_paste, "paste_with_clipboard", lambda **_kw: pytest.fail("No clipboard fallback"))

    def paste_key(
        _pid: int,
        _wid: int,
        _keys: tuple[str, ...],
        *,
        before_focus: Callable[[], None],
        on_focus: Callable[[], None],
        before_deliver: Callable[[], None],
    ) -> None:
        before_focus()
        on_focus()
        if drift == "clipboard-field":
            focus[services.kAXFocusedUIElementAttribute] = "other-field"
        before_deliver()
        field = focus[services.kAXFocusedUIElementAttribute]
        delivered.append(field)
        services.attributes[field]["value"] = "new name"
        focus[services.kAXFocusedUIElementAttribute] = "other-field"

    monkeypatch.setattr(macos_input, "keypress_background", paste_key)
    error = AccessibilityActionOutcomeUnknownError if drift == "after-delivery" else AccessibilityError
    message = {
        "after-delivery": "Could not verify",
        "native-read-error": "Could not confirm native paste support",
    }.get(drift, "no keyboard input was sent")
    with pytest.raises(error, match=message) as raised:
        provider.paste(destination=InputDestination(APP_ID, state_id), text="new name")
    assert type(raised.value) is error
    assert delivered == (["filename"] if drift == "after-delivery" else [])
    assert paste_clock.sleeps == []
    assert ("other-field", services.kAXValueAttribute) not in services.single_attr_calls
    assert services.attributes["other-field"]["value"] == "other text"


@pytest.mark.parametrize(("disabled_binding", "range_settable"), [(False, True), (True, True), (True, False)])
def test_cmd_a_uses_native_selection_without_an_enabled_menu_binding(
    monkeypatch: pytest.MonkeyPatch,
    disabled_binding: bool,
    range_settable: bool,
) -> None:
    """Use the native range without pressing a disabled item or posting keys for it."""
    backend, services, workspace = _batched_backend()
    workspace.applications[0].active = False
    if disabled_binding:
        services.attributes[("app", 42)] = {"AXMenuBar": "menu"}
        services.attributes["menu"] = {"children": ["select-all"]}
        services.attributes["select-all"] = {"role": "AXMenuItem", "AXMenuItemCmdChar": "A", "enabled": False}
    services.attributes["button"].update(role="AXTextArea", AXNumberOfCharacters=5)
    services.settable_attributes["button"] = {"AXSelectedTextRange"} if range_settable else set()
    services.focused_element = "button"
    state = backend.get_app_state(APP_ID)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr("mindroom.desktop.provider._macos_window_id", lambda *_a, **_kw: 7)
    monkeypatch.setattr(macos_input, "keypress_background", lambda *_a, **_kw: pytest.fail("Select All should use AX"))
    provider = LocalDesktopProvider(allowed_app_ids=frozenset({APP_ID}), accessibility_backend=backend)

    if range_settable:
        provider.keypress(destination=InputDestination(APP_ID, state.state_id), keys=["cmd", "a"])
    else:
        with pytest.raises(AccessibilityError, match="No enabled accessibility menu item"):
            provider.keypress(destination=InputDestination(APP_ID, state.state_id), keys=["cmd", "a"])

    ax_range = services.AXValueCreate(4, services.CFRange(0, 5))
    assert [call for call in services.set_attribute_calls if call[0] == "button"] == (
        [("button", "AXSelectedTextRange", ax_range)] if range_settable else []
    )
    assert services.performed_actions == []


def test_clipboard_paste_rejects_invalid_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bad formats and control characters never reach Accessibility or the clipboard."""
    monkeypatch.setattr(sys, "platform", "darwin")
    backend, _, _ = _batched_backend()
    provider = LocalDesktopProvider(allowed_app_ids=frozenset({APP_ID}), accessibility_backend=backend)
    with pytest.raises(DesktopProviderError, match="control characters"):
        provider.paste(destination=InputDestination(APP_ID, "s1"), text="bad\x00char", fmt="text")
    with pytest.raises(DesktopProviderError, match="format"):
        provider.paste(destination=InputDestination(APP_ID, "s1"), text="ok", fmt="rtf")
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(DesktopProviderError, match="macOS"):
        provider.paste(destination=InputDestination(APP_ID, "s1"), text="ok", fmt="text")


@pytest.mark.asyncio
async def test_bridge_executes_batch_with_wait_for_paste_and_select_text_and_reports_partial_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DesktopBridge runs click_element + wait_for + select_text + paste in one batch and reports partial wait_for timeouts."""
    monkeypatch.setattr("mindroom.desktop.os_safety.is_macos_screen_locked", lambda: False)
    monkeypatch.setattr("mindroom.desktop.bridge.missing_macos_desktop_permissions", lambda: ())
    poll_calls = 0
    elapsed = [0.0]

    class _BatchWaitProvider(FakeProvider):
        def get_app_state(self, app_id: str, **_kwargs: object) -> AccessibilityState:
            nonlocal poll_calls
            poll_calls += 1
            label = "Loading" if poll_calls == 2 else "Composer Ready"
            el = AccessibilityElement(
                index=0,
                depth=0,
                parent_index=None,
                role="AXTextArea",
                subrole=None,
                name=label,
                value="draft body",
                enabled=True,
                settable=True,
                bounds=DesktopRect(120, 80, 300, 120),
                actions=("AXPress",),
            )
            return AccessibilityState(
                f"st-{poll_calls}",
                app_id,
                "Editor",
                DesktopRect(100, 50, 800, 600),
                (el,),
                False,
            )

    provider = _BatchWaitProvider()
    controller = PinnedMatrixDevice("@controller:example.org", "CTRL", "ed25519key")
    policy = DesktopBridgePolicy(
        controller=controller,
        controllers=(
            DesktopControllerPolicy(
                controller=controller,
                allowed_requester_ids=frozenset({"@alice:example.org"}),
                allowed_agent_names=frozenset({"assistant"}),
            ),
        ),
        allowed_requester_ids=frozenset({"@alice:example.org"}),
        allowed_agent_names=frozenset({"assistant"}),
        allowed_app_ids=frozenset({APP_ID}),
    )

    async def fake_sleep(seconds: float) -> None:
        elapsed[0] += seconds

    bridge = SyntheticDesktopBridge(
        client=SimpleNamespace(),  # type: ignore[arg-type]
        policy=policy,
        provider=provider,
        journal_path=tmp_path / "batch-journal.sqlite",
        clock=lambda: 10.0 + elapsed[0],
        monotonic_clock=lambda: 100.0 + elapsed[0],
        sleep=fake_sleep,
    )
    try:
        ctrl_key = controller_journal_key(controller)
        bridge.grant_local_control(60, controller_key=ctrl_key)
        initial_state = provider.get_app_state(APP_ID)
        read_cmd = _command("get_app_state", parameters={"app": APP_ID})
        bridge._observations.remember(initial_state, read_cmd, controller_key=ctrl_key)
        el_ref = initial_state.element_ref(0)

        paste_cmd = _command("paste", parameters={"app": APP_ID, "state_id": initial_state.state_id, "text": "Hello"})
        paste_execution = await bridge._execute_desktop(bridge._prepare_command(paste_cmd, ctrl_key), ctrl_key)
        assert paste_execution.result["action_completed"] is True  # type: ignore[union-attr]
        assert provider.paste_deadlines == [100.75]  # 1s remaining, with reply headroom capped at 25%.

        # (a) Full batch: click_element -> wait_for -> select_text -> paste succeeds end-to-end.
        batch_cmd = replace(
            _command(
                "batch",
                parameters={
                    "app": APP_ID,
                    "state_id": initial_state.state_id,
                    "observation": "none",
                    "steps": [
                        {"action": "click_element", "element_ref": el_ref},
                        {"action": "wait_for", "text": "Composer Ready", "timeout_ms": 1_000},
                        {"action": "select_text", "element_ref": el_ref, "text": "draft"},
                        {"action": "paste", "text": "Hello\n**world**", "format": "md"},
                    ],
                },
            ),
            expires_at_ms=20_000,
        )
        prepared = bridge._prepare_command(batch_cmd, ctrl_key)
        execution = await bridge._execute_desktop(prepared, ctrl_key)
        assert execution.result["action_completed"] is True  # type: ignore[union-attr]
        assert execution.result["completed_steps"] == 4  # type: ignore[union-attr]
        assert ("click_element", (APP_ID, initial_state.state_id, 0)) in provider.calls
        assert ("select_text", (APP_ID, initial_state.state_id, 0, "draft", None, None)) in provider.calls
        assert ("paste", (APP_ID, initial_state.state_id, "Hello\n**world**", "md", None)) in provider.calls
        assert elapsed[0] == pytest.approx(0.05)  # Batch paste follows a 50ms wait.
        assert provider.paste_deadlines == pytest.approx([100.75, 109.0])
        # Untargeted paste after an earlier mutating step uses same-window validation.
        assert ("paste", True) in provider.window_fallback_calls

        # (b) Batch whose wait_for step times out after step 0 reports partial completion cleanly.
        timeout_cmd = replace(
            _command(
                "batch",
                parameters={
                    "app": APP_ID,
                    "state_id": initial_state.state_id,
                    "observation": "tree",
                    "steps": [
                        {"action": "click_element", "element_ref": el_ref},
                        {"action": "wait_for", "text": "NeverAppears", "timeout_ms": 200},
                    ],
                },
            ),
            expires_at_ms=20_000,
        )
        prepared_timeout = bridge._prepare_command(timeout_cmd, ctrl_key)
        partial = await bridge._execute_desktop(prepared_timeout, ctrl_key)
        assert partial.result["action_completed"] is False  # type: ignore[union-attr]
        assert partial.result["action_outcome"] == "partial"  # type: ignore[union-attr]
        assert partial.result["completed_steps"] == 1  # type: ignore[union-attr]
        assert partial.result["failed_step"]["action"] == "wait_for"  # type: ignore[index, union-attr]
    finally:
        bridge.close()
