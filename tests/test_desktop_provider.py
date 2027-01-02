"""Tests for app-scoped screenshot geometry and pixel fallback input."""

from __future__ import annotations

import io
import sys
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
from PIL import Image

from mindroom.desktop import macos_input, macos_secure_input, macos_skylight
from mindroom.desktop.accessibility import (
    PRIMARY_SCREEN_APP_ID,
    AccessibilityActionOutcomeUnknownError,
    AccessibilityCapture,
    AccessibilityElement,
    AccessibilityError,
    AccessibilityState,
    AttachedSheetCapture,
    DesktopRect,
    ElementActionTarget,
    InputDestination,
    KeyboardTarget,
    desktop_app_scope,
)
from mindroom.desktop.displays import DisplayGeometry, DisplayMappingError
from mindroom.desktop.gui_actions import execute_batch_step, execute_fallback_control
from mindroom.desktop.macos_event_source import PhysicalInputConflict
from mindroom.desktop.macos_secure_input import SecureInputState
from mindroom.desktop.os_safety import MINDROOM_SYNTHETIC_EVENT_USER_DATA, DesktopGUIError, UserInterruptedError
from mindroom.desktop.protocol import DesktopCommand, DesktopProtocolError
from mindroom.desktop.provider import (
    BackgroundClickEffectUnverifiedError,
    DesktopProviderError,
    LocalDesktopProvider,
    _capture_macos_primary_screen,
    _capture_macos_window_cgimage,
    _pillow_image_from_macos_capture,
    _type_macos_unicode,
    normalized_point,
    request_macos_desktop_permissions,
)
from tests.desktop_helpers import APP_ID, _command
from tests.desktop_helpers import synthetic_macos_input as synthetic_macos_input  # noqa: PLC0414

if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.fixture(autouse=True)
def _default_to_fake_pointer_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default to a fake pointer backend and isolated macOS OS guards for simulated tests."""
    monkeypatch.setattr("mindroom.desktop.provider.sys.platform", "linux")
    monkeypatch.setattr("mindroom.desktop.os_safety.is_macos_screen_locked", lambda: False)
    monkeypatch.setattr(macos_skylight, "set_integer_field", lambda *_: False)
    monkeypatch.setattr(
        "mindroom.desktop.provider.detect_physical_input_conflict",
        lambda *_args, **_kwargs: None,
    )


class FakeImage:
    """Minimal Pillow-like image exposing crop and resize geometry."""

    def __init__(self, size: tuple[int, int]) -> None:
        self.size = size

    def crop(self, box: tuple[int, int, int, int]) -> FakeImage:
        """Return the selected fake image region."""
        left, top, right, bottom = box
        return FakeImage((right - left, bottom - top))

    def resize(self, size: tuple[int, int]) -> FakeImage:
        """Return one resized fake image."""
        return FakeImage(size)

    def convert(self, _mode: str) -> FakeImage:
        """Return an RGB-compatible fake image."""
        return self

    def save(self, output: io.BytesIO, **_kwargs: object) -> None:
        """Write deterministic fake JPEG bytes."""
        output.write(b"jpeg")


class FakeLocalInput:
    """Expose logical screen points separately from Retina capture pixels."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []
        self.cursor = (10, 20)

    @staticmethod
    def screen_size() -> tuple[int, int]:
        """Return logical coordinates accepted by click and scroll."""
        return 1512, 982

    def cursor_position(self) -> tuple[int, int]:
        """Return a coarse cursor position."""
        return self.cursor

    @staticmethod
    def capture() -> FakeImage:
        """Return a two-times-density capture."""
        return FakeImage((3024, 1964))

    def click(
        self,
        x: int,
        y: int,
        *,
        button: str,
        count: int,
        modifiers: tuple[str, ...],
        check: Callable[[tuple[int, int]], None] | None = None,
    ) -> None:
        """Record a logical click."""
        if modifiers:
            self.calls.append(("modifiers", modifiers))
        for _ in range(count):
            if check is not None:
                check((x, y))
            self.calls.append(("click", (x, y, button)))

    def move(self, x: int, y: int) -> None:
        """Record a logical move."""
        self.calls.append(("move", (x, y)))

    def drag(
        self,
        start: tuple[int, int],
        end: tuple[int, int],
        *,
        duration: float,
        before_press: Callable[[], object],
    ) -> None:
        """Record movement only after the provider's press guard."""
        self.move(*start)
        before_press()
        self.calls.append(("drag", (end, duration)))

    def scroll(self, x: int, y: int, *, clicks: int, horizontal: bool) -> None:
        """Record a logical scroll."""
        self.calls.append(("hscroll" if horizontal else "scroll", (clicks, x, y)))

    def type_text(self, text: str, *, before_chunk: Callable[[], None]) -> None:
        """Record text fallback."""
        before_chunk()
        self.calls.append(("type_text", text))

    def keypress(self, keys: tuple[str, ...], *, before_deliver: Callable[[], None]) -> None:
        """Record a key chord."""
        before_deliver()
        self.calls.append(("keypress", keys))


_DESTINATION = InputDestination("com.example.Editor", "state-1")
_WINDOW_FALLBACK_DESTINATION = replace(_DESTINATION, validation="same_window")


@dataclass
class FakeAccessibilityBackend:
    """Return one state-bound app window for provider fallback tests."""

    window: DesktopRect = field(default_factory=lambda: DesktopRect(100, 50, 800, 600))
    process_id: int | None = 42
    window_id: int | None = 3
    input_window_id: int | None = None
    attached_sheets: tuple[AttachedSheetCapture, ...] = ()
    allow_xpc_panel: bool = False
    menu_shortcut_result: bool = False
    menu_shortcut_xpc_flags: list[bool] = field(default_factory=list)
    element_bounds: DesktopRect | None = None
    click_fallback: ElementActionTarget | None = None
    calls: list[tuple[str, object]] = field(default_factory=list)
    keyboard_focus_checks_left: int | None = None
    editor_values: dict[int | None, str] = field(default_factory=dict)
    fallback_window_flags: list[tuple[str, bool]] = field(default_factory=list)
    include_elements_calls: list[bool] = field(default_factory=list)
    get_app_state_kwargs: list[dict[str, object]] = field(default_factory=list)
    window_id_calls: list[int | None] = field(default_factory=list)

    def launch_app(self, app_id: str) -> None:
        """Record one allowlisted application launch."""
        self.calls.append(("launch_app", app_id))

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
        """Record state capture, window_id, and adaptive wait keyword arguments."""
        del interactive_only, query, root_state_id, root_element_index
        self.calls.append(("get_app_state", app_id))
        self.include_elements_calls.append(include_elements)
        self.window_id_calls.append(window_id)
        self.get_app_state_kwargs.append(
            {
                "include_elements": include_elements,
                "window_id": window_id,
                "previous_fingerprint": previous_fingerprint,
                "wait_budget_ms": wait_budget_ms,
                "deadline_monotonic": deadline_monotonic,
                "replace_state_id": replace_state_id,
            },
        )
        state = AccessibilityState("state-1", app_id, "Editor", self.window, (), False, window_id=window_id)
        return bind_display(state) if bind_display is not None else state

    def prepare_capture(self, app_id: str, state_id: str) -> AccessibilityCapture:
        """Record capture validation and return the current app window."""
        self.calls.append(("prepare_capture", (app_id, state_id)))
        state = AccessibilityState(
            state_id,
            app_id,
            "Editor",
            self.window,
            (),
            False,
            window_id=self.window_id,
            has_attached_sheet=bool(self.attached_sheets),
        )
        return AccessibilityCapture(
            state,
            self.process_id,
            window_id=self.window_id,
            attached_sheets=self.attached_sheets,
            allow_xpc_panel=self.allow_xpc_panel,
        )

    def prepare_fallback(
        self,
        destination: InputDestination,
    ) -> AccessibilityCapture:
        """Record validation and return the current app window and its process."""
        self.calls.append(("prepare_fallback", (destination.app_id, destination.state_id)))
        self.fallback_window_flags.append(("fallback", destination.validation == "same_window"))
        state = AccessibilityState(destination.state_id, destination.app_id, "Editor", self.window, (), False)
        return AccessibilityCapture(
            state,
            self.process_id,
            window_id=self.window_id,
            allow_xpc_panel=self.allow_xpc_panel,
            input_window_id=self.input_window_id,
        )

    def element_for_action(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
    ) -> ElementActionTarget:
        """Record validation and return one element at the configured bounds and its process."""
        self.calls.append(("element_for_action", (app_id, state_id, element_index)))
        element = AccessibilityElement(
            index=element_index,
            depth=0,
            parent_index=None,
            role="AXScrollArea",
            subrole=None,
            name=None,
            value=None,
            enabled=True,
            settable=False,
            bounds=self.element_bounds,
            actions=(),
        )
        return ElementActionTarget(
            element,
            self.process_id,
            window_id=self.window_id,
            window=self.window,
            input_window_id=self.input_window_id,
            allow_xpc_panel=self.allow_xpc_panel,
        )

    def click_element(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
        *,
        require_fallback: bool = False,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> ElementActionTarget | None:
        """Record semantic click and return the configured fallback, if any."""
        del require_fallback, is_interrupted
        self.calls.append(("click_element", (app_id, state_id, element_index)))
        return self.click_fallback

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
        """Use the wheel fallback in provider tests."""
        del direction, pages, is_interrupted
        return self.element_for_action(app_id, state_id, element_index)

    def prepare_keyboard(
        self,
        destination: InputDestination,
    ) -> KeyboardTarget:
        """Record validation and return a target guard that fails once its allowed checks run out."""
        self.calls.append(("prepare_keyboard", (destination.app_id, destination.state_id)))
        self.fallback_window_flags.append(("keyboard", destination.validation == "same_window"))

        def guard() -> None:
            self.calls.append(("keyboard_focus", destination.app_id))
            if self.keyboard_focus_checks_left is not None:
                if not self.keyboard_focus_checks_left:
                    msg = "The allowed application lost keyboard focus."
                    raise AccessibilityActionOutcomeUnknownError(msg)
                self.keyboard_focus_checks_left -= 1

        def read_editor(pid: int | None) -> tuple[object, str] | None:
            return None if pid not in self.editor_values else ((pid, "editor"), self.editor_values[pid])

        return KeyboardTarget(
            guard=guard,
            process_id=self.process_id,
            window_id=self.window_id,
            window=self.window,
            input_window_id=self.input_window_id,
            allow_xpc_panel=self.allow_xpc_panel,
            read_editor_value=lambda _reference: read_editor(self.process_id),
            read_recipient_editor_value=lambda pid, _wid, _reference: read_editor(pid),
        )

    def prepare_typing(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
        *,
        allow_value_change: bool = False,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> KeyboardTarget:
        """Record element-targeted typing preparation and return a focus-checked KeyboardTarget."""
        del allow_value_change, is_interrupted
        self.calls.append(("prepare_typing", (app_id, state_id, element_index)))

        def guard() -> None:
            self.calls.append(("element_typing_focus", (app_id, element_index)))

        return KeyboardTarget(
            guard=guard,
            process_id=self.process_id,
            window_id=self.window_id,
            window=self.window,
            input_window_id=self.input_window_id,
            allow_xpc_panel=self.allow_xpc_panel,
        )

    def prepare_element_keypress(
        self,
        app_id: str,
        state_id: str,
        element_index: int,
        *,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> KeyboardTarget:
        """Record element-targeted keypress preparation and return a focus-checked KeyboardTarget."""
        del is_interrupted
        self.calls.append(("prepare_element_keypress", (app_id, state_id, element_index)))

        def guard() -> None:
            self.calls.append(("element_keypress_focus", (app_id, element_index)))

        return KeyboardTarget(
            guard=guard,
            process_id=self.process_id,
            window_id=self.window_id,
            window=self.window,
            input_window_id=self.input_window_id,
            allow_xpc_panel=self.allow_xpc_panel,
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
        """Report that the test backend must use clipboard paste."""
        del app_id, state_id, text, target, is_interrupted
        return False

    def perform_menu_shortcut(
        self,
        app_id: str,
        state_id: str,
        keys: tuple[str, ...],
        *,
        target: KeyboardTarget | None = None,
        is_xpc_panel: bool = False,
    ) -> bool:
        """Record menu shortcut dispatch and optionally run the target guard."""
        self.calls.append(("perform_menu_shortcut", (app_id, state_id, tuple(keys))))
        self.menu_shortcut_xpc_flags.append(is_xpc_panel)
        if self.menu_shortcut_result and target is not None:
            target()
        return self.menu_shortcut_result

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
        """Record semantic values, including the empty string used to clear a field."""
        del is_interrupted
        self.calls.append(("set_value", (app_id, state_id, element_index, value, allow_value_change)))


def _provider() -> tuple[LocalDesktopProvider, FakeLocalInput, FakeAccessibilityBackend]:
    local_input = FakeLocalInput()
    accessibility = FakeAccessibilityBackend()
    provider = object.__new__(LocalDesktopProvider)
    provider.set_excluded_window_ids(frozenset())
    provider._allowed_app_ids = frozenset({"com.example.Editor", PRIMARY_SCREEN_APP_ID})
    provider._local_input = local_input
    provider._capture_screen = local_input.capture
    provider._max_screenshot_width = 1600
    provider._jpeg_quality = 80
    provider._accessibility = accessibility
    provider._display_geometry = lambda: (DisplayGeometry("primary", DesktopRect(0, 0, 1512, 982), 1512, 982),)
    return provider, local_input, accessibility


def test_overlay_target_uses_fallback_binding_without_posting_input() -> None:
    """Use the provider's verified window without touching the pointer or taking a picture."""
    provider, pointer, accessibility = _provider()
    target = provider.annotation_target(_DESTINATION)
    assert target.window == accessibility.window
    assert target.state_id == _DESTINATION.state_id
    assert not pointer.calls
    accessibility.window = DesktopRect(0, 0, 4000, 4000)
    with pytest.raises(DesktopProviderError):
        provider.annotation_target(_DESTINATION)


@pytest.fixture
def macos_window_pixels(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Fake the OS window lookup and capture, without bypassing the provider's guards."""
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(macos_input, "screen_size", FakeLocalInput().screen_size)
    monkeypatch.setitem(sys.modules, "Quartz", SimpleNamespace(CGPreflightScreenCaptureAccess=lambda: True))
    monkeypatch.setattr(
        "mindroom.desktop.provider._macos_window_id",
        lambda _pid, _region, *, expected_window_id, **_kwargs: expected_window_id,
    )
    capture = Mock(
        side_effect=lambda _window_id, _pid, region, **_kwargs: FakeImage((region.width * 2, region.height * 2)),
    )
    monkeypatch.setattr("mindroom.desktop.provider.macos_capture.capture_window", capture)
    monkeypatch.setattr("mindroom.desktop.provider.macos_imageio.encode_cgimage_to_jpeg", lambda *_a, **_kw: None)
    monkeypatch.setattr("mindroom.desktop.provider._pillow_image_from_macos_capture", lambda image: image)
    return capture


def test_app_capture_uses_window_bound_pixels(macos_window_pixels: Mock) -> None:
    """A semantic app capture uses pixels from its exact process/window binding."""
    provider, _, _ = _provider()

    capture = provider.screenshot(app_id="com.example.Editor", state_id="state-1")

    macos_window_pixels.assert_called_once()
    assert macos_window_pixels.call_args.args == (3, 42, DesktopRect(100, 50, 800, 600))
    assert (capture.screen_width, capture.screen_height) == (1512, 982)
    assert (capture.capture_x, capture.capture_y) == (100, 50)
    assert (capture.capture_width, capture.capture_height) == (800, 600)
    assert (capture.image_width, capture.image_height) == (1600, 1200)


def test_launch_app_uses_accessibility_backend_without_pixel_input() -> None:
    """A normal allowlisted app launch does not synthesize pixel input."""
    provider, local_input, accessibility = _provider()

    provider.launch_app("com.example.Editor")

    assert local_input.calls == []
    assert accessibility.calls == [("launch_app", "com.example.Editor")]


def test_pointer_in_screen_corner_does_not_stop_input() -> None:
    """The upper-left corner is an ordinary point; Revoke and Stop Access end control instead."""
    provider, local_input, accessibility = _provider()
    local_input.cursor = (0, 0)

    provider.launch_app("com.example.Editor")
    provider.set_value(destination=_DESTINATION, element_index=3, value="draft")

    assert accessibility.calls == [
        ("launch_app", "com.example.Editor"),
        ("set_value", ("com.example.Editor", "state-1", 3, "draft", False)),
    ]


def test_capture_rejects_window_outside_primary_screen() -> None:
    """The provider does not silently expose a different monitor or crop."""
    provider, _, accessibility = _provider()
    accessibility.window = DesktopRect(-1, 0, 800, 600)

    with pytest.raises(DesktopProviderError, match="one display"):
        provider.screenshot(app_id="com.example.Editor", state_id="state-1")


def test_fallback_click_uses_normalized_app_coordinates_after_state_validation() -> None:
    """Pixel coordinates are app-relative, normalized, and bound to fresh state."""
    provider, local_input, accessibility = _provider()

    provider.click(destination=_DESTINATION, x=500, y=1000, button="left")

    assert accessibility.calls == [("prepare_fallback", ("com.example.Editor", "state-1"))]
    assert local_input.calls == [("click", (500, 649, "left"))]


def test_fallback_rejects_unnormalized_coordinates_before_input() -> None:
    """Raw or out-of-range screen coordinates cannot reach native input."""
    provider, local_input, _ = _provider()

    with pytest.raises(DesktopProviderError, match="normalized"):
        provider.click(destination=_DESTINATION, x=1001, y=20, button="left")

    assert local_input.calls == []


def test_scroll_without_coordinates_uses_allowed_window_center() -> None:
    """A default scroll cannot act wherever the user's pointer happens to be."""
    provider, local_input, _ = _provider()

    provider.scroll(
        destination=_DESTINATION,
        direction="down",
        pages=2,
        x=None,
        y=None,
    )

    assert local_input.calls == [("scroll", (-6, 500, 350))]


def test_keypress_exposes_only_safe_single_navigation_keys() -> None:
    """Global shortcut chords cannot switch away from the allowlisted application."""
    provider, local_input, _ = _provider()

    provider.keypress(destination=_DESTINATION, keys=["Enter"])

    assert local_input.calls == [("keypress", ("enter",))]
    with pytest.raises(DesktopProviderError, match="not allowed"):
        provider.keypress(destination=_DESTINATION, keys=["command", "q"])
    assert local_input.calls == [("keypress", ("enter",))]


def test_set_value_accepts_empty_string_to_clear_semantic_field() -> None:
    """Semantic fields can be cleared without unsafe select-all keyboard shortcuts."""
    provider, _, accessibility = _provider()

    provider.set_value(
        destination=_DESTINATION,
        element_index=3,
        value="",
        allow_value_change=True,
    )

    assert accessibility.calls == [("set_value", ("com.example.Editor", "state-1", 3, "", True))]


def test_macos_type_text_routes_apps_to_background_and_primary_screen_to_hid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """App typing routes via background PID/window delivery; primary-screen keeps global HID Unicode."""
    provider, local_input, accessibility = _provider()
    bg_typed: list[tuple[int, int | None, str]] = []
    hid_typed: list[str] = []

    def type_bg(
        pid: int,
        wid: int | None,
        text: str,
        *,
        before_chunk: Callable[[], None],
        before_focus: Callable[[], None],
        on_focus: Callable[[], None],
    ) -> None:
        before_focus()
        on_focus()
        before_chunk()
        bg_typed.append((pid, wid, text))

    def type_unicode(text: str, *, before_chunk: Callable[[], None]) -> None:
        before_chunk()
        hid_typed.append(text)

    monkeypatch.setattr("mindroom.desktop.provider.sys.platform", "darwin")
    monkeypatch.setattr(
        "mindroom.desktop.provider._macos_window_id",
        lambda _pid, _region, *, expected_window_id=None: 3 if expected_window_id is None else expected_window_id,
    )
    monkeypatch.setattr("mindroom.desktop.macos_input.type_text_background", type_bg)
    monkeypatch.setattr("mindroom.desktop.provider._type_macos_unicode", type_unicode)

    provider.type_text(destination=_DESTINATION, text="café — 漢字 🙂")
    assert bg_typed == [(42, 3, "café — 漢字 🙂")]
    assert hid_typed == []
    assert accessibility.calls[-1] == ("keyboard_focus", "com.example.Editor")

    accessibility.process_id = None
    accessibility.window_id = None
    provider.type_text(destination=InputDestination("primary-screen", "state-1"), text="hid")
    assert hid_typed == ["hid"]
    assert local_input.calls == []


@pytest.mark.parametrize("focus_changes", [False, True])
def test_macos_unicode_events_use_utf16_lengths(monkeypatch: pytest.MonkeyPatch, *, focus_changes: bool) -> None:
    """Emoji are posted intact, and a focus change prevents the next event pair."""
    configured: list[tuple[bool, int, str]] = []
    posted: list[str | tuple[bool, str]] = []

    @dataclass
    class KeyEvent:
        key_down: bool
        text: str = ""

    def set_unicode(event: KeyEvent, length: int, text: str) -> None:
        event.text = text
        configured.append((event.key_down, length, text))

    def post_event(_tap: object, event: KeyEvent) -> None:
        posted.append((event.key_down, event.text))

    quartz = SimpleNamespace(
        CGEventCreateKeyboardEvent=lambda _source, _keycode, key_down: KeyEvent(key_down),
        CGEventKeyboardSetUnicodeString=set_unicode,
        CGEventPost=post_event,
        kCGHIDEventTap="hid",
    )
    monkeypatch.setitem(sys.modules, "Quartz", quartz)

    def guard() -> None:
        posted.append("guard")
        if focus_changes and len(posted) > 1:
            msg = "focus changed"
            raise DesktopProviderError(msg)

    first_chunk = "a" * 15
    with pytest.raises(DesktopProviderError, match="focus changed") if focus_changes else nullcontext():
        _type_macos_unicode(first_chunk + "🙂b", before_chunk=guard)

    expected_post_order: list[str | tuple[bool, str]] = ["guard", (True, first_chunk), (False, first_chunk), "guard"]
    if not focus_changes:
        expected_post_order += [(True, "🙂b"), (False, "🙂b")]
    assert configured == [(True, 15, first_chunk), (False, 15, first_chunk), (True, 3, "🙂b"), (False, 3, "🙂b")]
    assert posted == expected_post_order


def test_macos_capture_requires_screen_recording_permission(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wallpaper-only macOS captures are rejected before pixels can reach the agent."""
    quartz = SimpleNamespace(CGPreflightScreenCaptureAccess=lambda: False)
    monkeypatch.setitem(sys.modules, "Quartz", quartz)

    with pytest.raises(DesktopProviderError, match="Screen Recording permission"):
        _capture_macos_primary_screen()


def test_macos_desktop_permissions_are_requested_when_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Starting the bridge asks macOS for both required privacy grants."""
    accessibility_requests: list[dict[str, bool]] = []
    screen_recording_requests: list[bool] = []
    application_services = SimpleNamespace(
        AXIsProcessTrusted=lambda: False,
        AXIsProcessTrustedWithOptions=lambda options: accessibility_requests.append(options) or False,
        kAXTrustedCheckOptionPrompt="prompt",
    )
    quartz = SimpleNamespace(
        CGPreflightScreenCaptureAccess=lambda: False,
        CGRequestScreenCaptureAccess=lambda: screen_recording_requests.append(True) or False,
    )
    monkeypatch.setattr("mindroom.desktop.provider.sys.platform", "darwin")
    monkeypatch.setitem(sys.modules, "ApplicationServices", application_services)
    monkeypatch.setitem(sys.modules, "Quartz", quartz)

    assert request_macos_desktop_permissions() == ("Accessibility", "Screen Recording")
    assert accessibility_requests == [{"prompt": True}]
    assert screen_recording_requests == [True]


def test_macos_window_capture_binds_process_and_exact_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Another process or another window from the app cannot enter an app-scoped capture."""
    captured_window_ids: list[int] = []

    def bounds(rect: DesktopRect) -> SimpleNamespace:
        return SimpleNamespace(
            origin=SimpleNamespace(x=rect.x, y=rect.y),
            size=SimpleNamespace(width=rect.width, height=rect.height),
        )

    infos = [
        {"pid": 99, "layer": 0, "bounds": DesktopRect(100, 50, 800, 600), "number": 1},
        {"pid": 42, "layer": 0, "bounds": DesktopRect(0, 0, 50, 50), "number": 2},
        {"pid": 42, "layer": 0, "bounds": DesktopRect(100, 50, 800, 600), "number": 3},
    ]
    seen_options: list[int] = []
    quartz = SimpleNamespace(
        CGPreflightScreenCaptureAccess=lambda: True,
        CGWindowListCopyWindowInfo=lambda options, _window_id: seen_options.append(options) or infos,
        CGRectMakeWithDictionaryRepresentation=lambda value, _result: (True, bounds(value)),
        kCGWindowListOptionAll=0,
        kCGWindowListExcludeDesktopElements=2,
        kCGNullWindowID=0,
        kCGWindowOwnerPID="pid",
        kCGWindowLayer="layer",
        kCGWindowBounds="bounds",
        kCGWindowNumber="number",
    )
    monkeypatch.setattr(
        "mindroom.desktop.provider.macos_capture.capture_window",
        lambda window_id, _pid, _region, **_kwargs: captured_window_ids.append(window_id) or "cg-image",
    )
    monkeypatch.setitem(sys.modules, "Quartz", quartz)

    assert _capture_macos_window_cgimage(42, DesktopRect(100, 50, 800, 600)) == "cg-image"
    assert captured_window_ids == [3]
    assert seen_options == [2, 2]  # kCGWindowListOptionAll | kCGWindowListExcludeDesktopElements

    # Ambiguous without expected_window_id, but exact window_id disambiguates same-bounds windows (e.g. across Spaces).
    infos.append({"pid": 42, "layer": 0, "bounds": DesktopRect(100, 50, 800, 600), "number": 4})
    with pytest.raises(DesktopProviderError, match="one exact"):
        _capture_macos_window_cgimage(42, DesktopRect(100, 50, 800, 600))
    assert _capture_macos_window_cgimage(42, DesktopRect(100, 50, 800, 600), window_id=4) == "cg-image"
    assert captured_window_ids == [3, 4]

    # Nonzero layer (e.g. floating panel/sheet) is ignored in bounds-only fallback but allowed with exact window_id.
    panel_rect = DesktopRect(200, 120, 400, 300)
    infos.append({"pid": 42, "layer": 3, "bounds": panel_rect, "number": 7})
    with pytest.raises(DesktopProviderError, match="one exact"):
        _capture_macos_window_cgimage(42, panel_rect)
    assert _capture_macos_window_cgimage(42, panel_rect, window_id=7) == "cg-image"
    assert captured_window_ids == [3, 4, 7]


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        ("hover", [("move", (100, 649))]),
        ("double_click", [("click", (100, 649, "left"))] * 2),
    ],
)
def test_extended_pointer_primitives_stay_in_validated_app(action: str, expected: list[object]) -> None:
    """Hover and double click preserve the app-normalized state boundary."""
    provider, pointer, accessibility = _provider()
    getattr(provider, action)(destination=_DESTINATION, x=0, y=1000)
    assert pointer.calls == expected
    assert accessibility.calls == [("prepare_fallback", ("com.example.Editor", "state-1"))]


def test_drag_validates_both_endpoints_before_moving() -> None:
    """Only a drag entirely inside one observed window can reach native input."""
    provider, pointer, _ = _provider()
    provider.drag(
        destination=_DESTINATION,
        start_x=0,
        start_y=0,
        end_x=1000,
        end_y=1000,
    )
    assert pointer.calls == [("move", (100, 50)), ("drag", ((899, 649), 0.5))]
    pointer.calls.clear()
    with pytest.raises(DesktopProviderError, match="normalized"):
        provider.drag(
            destination=_DESTINATION,
            start_x=0,
            start_y=0,
            end_x=1001,
            end_y=0,
        )
    assert pointer.calls == []


@pytest.mark.parametrize(("direction", "clicks"), [("left", -6), ("right", 6)])
def test_horizontal_scroll_preserves_axis_and_app_point(direction: str, clicks: int) -> None:
    """Horizontal scrolling must not silently become vertical input."""
    provider, pointer, _ = _provider()
    provider.scroll(
        destination=_DESTINATION,
        direction=direction,
        pages=2,
        x=None,
        y=None,
    )
    assert pointer.calls == [("hscroll", (clicks, 500, 350))]


def test_keypress_accepts_explicit_edit_chord_after_focus() -> None:
    """A safe app-local chord gets the same state/focus validation as single keys."""
    provider, pointer, accessibility = _provider()
    provider.keypress(destination=_DESTINATION, keys=["ctrl", "a"])
    assert pointer.calls == [("keypress", ("ctrl", "a"))]
    assert accessibility.calls == [
        ("prepare_keyboard", ("com.example.Editor", "state-1")),
        ("keyboard_focus", "com.example.Editor"),
    ]


def test_secondary_retina_capture_emits_negative_logical_origin_and_scale(macos_window_pixels: Mock) -> None:
    """Secondary capture keeps logical bounds separate from source pixels."""
    provider, _, accessibility = _provider()
    accessibility.window = DesktopRect(-1800, 100, 800, 600)
    provider._display_geometry = lambda: (DisplayGeometry("2", DesktopRect(-1920, 0, 1920, 1080), 3840, 2160),)
    capture = provider.screenshot(app_id="com.example.Editor", state_id="state-1")
    macos_window_pixels.assert_called_once()
    assert (capture.capture_x, capture.capture_y, capture.image_width, capture.image_height) == (-1800, 100, 1600, 1200)
    assert capture.coordinates == {
        "display": {"id": "2", "bounds": {"x": -1920, "y": 0, "width": 1920, "height": 1080}, "scale": 2.0},
        "logical_bounds": {"x": -1800, "y": 100, "width": 800, "height": 600},
        "source_pixels": {"width": 1600, "height": 1200},
        "capture_scale": 2.0,
    }


def test_secondary_macos_click_routes_background_and_primary_screen_hid(monkeypatch: pytest.MonkeyPatch) -> None:
    """Negative global app coordinates use background PID routing; primary-screen keeps global HID."""
    provider, pointer, accessibility = _provider()
    accessibility.window = DesktopRect(-1800, 100, 800, 600)
    provider._display_geometry = lambda: (DisplayGeometry("2", DesktopRect(-1920, 0, 1920, 1080), 3840, 2160),)
    bg_emitted: list[object] = []
    hid_emitted: list[object] = []
    monkeypatch.setattr("mindroom.desktop.provider.sys.platform", "darwin")
    monkeypatch.setattr(
        "mindroom.desktop.provider._macos_window_id",
        lambda _pid, _region, *, expected_window_id=None: 3 if expected_window_id is None else expected_window_id,
    )
    monkeypatch.setattr(
        "mindroom.desktop.macos_input.click_background",
        lambda pid, x, y, **kwargs: bg_emitted.append((pid, x, y, kwargs["count"], kwargs["window_id"])),
    )
    monkeypatch.setattr(
        "mindroom.desktop.macos_input.click",
        lambda x, y, **kwargs: hid_emitted.append((x, y, kwargs["count"])),
    )
    provider.click(destination=_DESTINATION, x=0, y=0, button="left")
    assert bg_emitted == [(42, -1800, 100, 1, 3)]
    assert hid_emitted == []

    accessibility.process_id = None
    accessibility.window_id = None
    provider.click(destination=InputDestination("primary-screen", "state-1"), x=0, y=0, button="left")
    assert hid_emitted == [(-1800, 100, 1)]
    assert pointer.calls == []


def _install_occluded_background_quartz(
    monkeypatch: pytest.MonkeyPatch,
    window: DesktopRect,
) -> SimpleNamespace:
    monkeypatch.setattr("mindroom.desktop.provider.sys.platform", "darwin")
    monkeypatch.setattr("mindroom.desktop.macos_input.time.sleep", lambda _delay: None)
    monkeypatch.setattr("mindroom.desktop.macos_input.macos_skylight.activate_without_raise", lambda _pid, _wid: True)
    monkeypatch.setattr("mindroom.desktop.macos_input.macos_skylight.set_window_location", lambda *_args: True)
    monkeypatch.setattr("mindroom.desktop.macos_input.macos_skylight.post_to_pid", lambda *_args, **_kw: False)

    def bounds(rect: DesktopRect) -> SimpleNamespace:
        return SimpleNamespace(
            origin=SimpleNamespace(x=rect.x, y=rect.y),
            size=SimpleNamespace(width=rect.width, height=rect.height),
        )

    # Foreign app (pid 7) completely covers the allowed app (pid 42, wid 3).
    windows = [
        {"pid": 7, "layer": 0, "number": 9, "bounds": DesktopRect(0, 0, 1500, 900)},
        {"pid": 42, "layer": 0, "number": 3, "bounds": window},
    ]
    state = SimpleNamespace(hid_posted=[], pid_posted=[], checks=0, drop_after=None)

    def copy_windows(_options: int, _relative: int) -> list[dict[str, object]]:
        state.checks += 1
        return [windows[0]] if state.drop_after is not None and state.checks >= state.drop_after else windows

    quartz = SimpleNamespace(
        kCGEventLeftMouseDown=1,
        kCGEventLeftMouseUp=2,
        kCGEventLeftMouseDragged=3,
        kCGEventRightMouseDown=4,
        kCGEventRightMouseUp=5,
        kCGEventOtherMouseDown=6,
        kCGEventOtherMouseUp=7,
        kCGEventMouseMoved=8,
        kCGMouseEventClickState=1,
        kCGHIDEventTap="hid",
        kCGMouseButtonLeft=0,
        kCGMouseButtonRight=1,
        kCGMouseButtonCenter=2,
        kCGScrollEventUnitLine=1,
        kCGWindowListOptionAll=0,
        kCGWindowListExcludeDesktopElements=2,
        kCGNullWindowID=0,
        kCGWindowLayer="layer",
        kCGWindowOwnerPID="pid",
        kCGWindowBounds="bounds",
        kCGWindowNumber="number",
        CGRectMakeWithDictionaryRepresentation=lambda value, _res: (True, bounds(value)),
        CGEventCreateMouseEvent=lambda _source, kind, point, _button: {"kind": kind, "point": point},
        CGEventSetIntegerValueField=lambda _event, _field, _value: None,
        CGEventSetFlags=lambda _event, _flags: None,
        CGEventSetLocation=lambda event, point: event.update(point=point),
        CGEventCreateScrollWheelEvent=lambda _source, _unit, _axes, wheel1, wheel2: {
            "kind": "wheel",
            "wheel": (wheel1, wheel2),
        },
        CGEventPost=lambda _tap, event: state.hid_posted.append(event),
        CGEventPostToPid=lambda pid, event: state.pid_posted.append((pid, dict(event))),
        CGWindowListCopyWindowInfo=copy_windows,
        state=state,
    )
    monkeypatch.setitem(sys.modules, "Quartz", quartz)
    return quartz


@pytest.mark.parametrize(
    ("direction", "expected_wheel"),
    [("up", (6, 0)), ("down", (-6, 0)), ("left", (0, 6)), ("right", (0, -6))],
)
def test_macos_background_scroll_maps_directions_to_quartz(
    monkeypatch: pytest.MonkeyPatch,
    direction: str,
    expected_wheel: tuple[int, int],
) -> None:
    """The app-scoped scroll preserves direction from the provider through the Quartz wheel event."""
    provider, _, accessibility = _provider()
    quartz = _install_occluded_background_quartz(monkeypatch, accessibility.window)

    provider.scroll(destination=InputDestination(APP_ID, "state-1"), direction=direction, pages=2)

    assert [event["wheel"] for _, event in quartz.state.pid_posted if "wheel" in event] == [expected_wheel]


@pytest.mark.asyncio
@pytest.mark.parametrize("background", [False, True])
async def test_waypoints_and_pixel_scroll_reach_only_bound_route(
    monkeypatch: pytest.MonkeyPatch,
    *,
    background: bool,
) -> None:
    """Exercise wire normalization, provider geometry, dispatch, and both native event loops."""
    provider, _, accessibility = _provider()
    window = accessibility.window = DesktopRect(-800, 50, 800, 600)
    provider._display_geometry = lambda: (DisplayGeometry("left", DesktopRect(-1000, 0, 1000, 900), 2000, 1800),)
    destination = _DESTINATION if background else InputDestination(PRIMARY_SCREEN_APP_ID, "state-1")
    if not background:
        accessibility.process_id = accessibility.window_id = None
    quartz = _install_occluded_background_quartz(monkeypatch, window)
    quartz.kCGScrollEventUnitPixel = 0
    quartz.CGEventCreateScrollWheelEvent2 = lambda _src, unit, axes, dy, dx, dz: {"pixel": (unit, axes, dy, dx, dz)}
    monkeypatch.setattr(macos_skylight, "window_location_is_window_local", lambda: True)
    monkeypatch.setattr(macos_skylight, "set_window_location", lambda e, x, y: e.update(local=(x, y)))
    await execute_fallback_control(
        provider,
        _command(
            "drag",
            parameters={
                "start_x": 0,
                "start_y": 0,
                "waypoints": [{"x": 1000, "y": 0}, {"x": 1000, "y": 500}],
                "end_x": 0,
                "end_y": 500,
                "duration_ms": 100,
            },
        ),
        destination=destination,
    )
    for direction in ("down", "left"):
        await execute_fallback_control(
            provider,
            _command("scroll", parameters={"x": 1000, "y": 1000, "direction": direction, "pixels": 43}),
            destination=destination,
        )
    provider.scroll(destination=destination, direction="up")
    assert bool(quartz.state.pid_posted) == background
    assert bool(quartz.state.hid_posted) != background
    assert all(pid == 42 for pid, _ in quartz.state.pid_posted)
    events = [event for _, event in quartz.state.pid_posted] if background else quartz.state.hid_posted
    dragged = [event["point"] for event in events if event.get("kind") == 3]
    assert dragged.index((-1, 50)) < dragged.index((-1, 350))
    assert dragged[-1] == (-800, 350)
    wheels = [event for event in events if "pixel" in event]
    assert [event["pixel"] for event in wheels] == [
        *((0, 2, -delta, 0, 0) for delta in (11, 11, 11, 10)),
        *((0, 2, 0, delta, 0) for delta in (11, 11, 11, 10)),
    ]
    assert all(event["point"] == (-1, 649) for event in wheels)
    if background:
        assert all(event["local"] == (799, 599) for event in wheels)
    assert events[-1]["wheel"] == (3, 0)


def test_non_mac_never_approximates_pixel_or_path_requests() -> None:
    """Unsupported input fails before preparing a target or sending any events."""
    provider, pointer, accessibility = _provider()
    with pytest.raises(DesktopProviderError, match="macOS"):
        provider.scroll(destination=_DESTINATION, direction="down", pixels=12)
    with pytest.raises(DesktopProviderError, match="macOS"):
        provider.drag(destination=_DESTINATION, start_x=0, start_y=0, end_x=10, end_y=10, waypoints=[(0, 10)])
    assert not pointer.calls
    assert not accessibility.calls


def test_pixel_scroll_at_element_does_not_first_scroll_it_into_view(monkeypatch: pytest.MonkeyPatch) -> None:
    """Target a visible element without invoking the potentially mutating AX page fallback."""
    provider, _, accessibility = _provider()
    accessibility.element_bounds = DesktopRect(200, 100, 40, 30)
    quartz = _install_occluded_background_quartz(monkeypatch, accessibility.window)
    provider.scroll(destination=_DESTINATION, element_index=1, direction="up", pixels=7)
    assert quartz.state.pid_posted[-1] == (42, {"kind": "wheel", "wheel": (7, 0), "point": (220, 115)})
    assert not quartz.state.hid_posted


@pytest.mark.asyncio
async def test_symbolic_hotkey_needs_live_whole_computer_scope_and_screen(monkeypatch: pytest.MonkeyPatch) -> None:
    """Neither a saved screen grant nor a PID destination can invoke an OS shortcut."""
    provider, _, accessibility = _provider()
    quartz = _install_occluded_background_quartz(monkeypatch, accessibility.window)
    quartz.kCGEventFlagsChanged = 12
    quartz.CGEventCreateKeyboardEvent = lambda _source, keycode, down: {"key": keycode, "down": down}
    quartz.CGEventSetType = lambda event, kind: event.update(kind=kind)
    quartz.CGEventSetFlags = lambda event, flags: event.update(flags=flags)
    screen = InputDestination(PRIMARY_SCREEN_APP_ID, "state-1")
    command = _command("keypress", parameters={"symbolic_hotkey": "spotlight"})
    prefs = {"64": {"enabled": True, "value": {"type": "standard", "parameters": [32, 49, 0x80000]}}}
    cf = SimpleNamespace(CFPreferencesCopyAppValue=lambda *_: prefs)
    monkeypatch.setitem(sys.modules, "CoreFoundation", cf)
    with pytest.raises(DesktopProtocolError, match="computer"):
        await execute_fallback_control(provider, command, destination=screen)
    with desktop_app_scope(lambda: "saved_apps"), pytest.raises(DesktopProtocolError, match="computer"):
        await execute_fallback_control(provider, command, destination=screen)
    with desktop_app_scope(lambda: "computer"), pytest.raises(DesktopProtocolError, match="primary-screen"):
        await execute_fallback_control(provider, command, destination=_DESTINATION)
    assert not accessibility.calls
    accessibility.process_id = accessibility.window_id = None
    with desktop_app_scope(lambda: "computer"):
        await execute_fallback_control(provider, command, destination=screen)
    assert [(e["key"], e["down"]) for e in quartz.state.hid_posted] == [
        (58, True),
        (49, True),
        (49, False),
        (58, False),
    ]
    assert [e["flags"] for e in quartz.state.hid_posted] == [0x80020] * 3 + [0]
    assert not quartz.state.pid_posted
    quartz.state.hid_posted.clear()
    # Lose computer scope after the target check, during preference lookup.
    active = True

    def revoke(*_: object) -> object:
        nonlocal active
        active = False
        return prefs

    cf.CFPreferencesCopyAppValue = revoke
    with (
        desktop_app_scope(lambda: "computer" if active else "saved_apps"),
        pytest.raises(DesktopGUIError, match="computer"),
    ):
        await execute_fallback_control(provider, command, destination=screen)
    assert not quartz.state.hid_posted


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "stop_after", "expected_kinds"),
    [
        ("double_click", 2, [8, 4, 5]),  # Esc after the first right-button down still allows its up.
        ("scroll", 1, [8]),  # A move may have posted, but no wheel event should follow Esc.
        ("hover", 0, []),
    ],
)
async def test_escape_stops_background_pointer_input_at_safe_boundaries(
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    stop_after: int,
    expected_kinds: list[int],
) -> None:
    """Stop between pointer operations without leaving a button down or touching global HID."""
    provider, _, accessibility = _provider()
    quartz = _install_occluded_background_quartz(monkeypatch, accessibility.window)
    options = {"double_click": {"button": "right"}, "scroll": {"direction": "down"}, "hover": {}}[action]
    command = _command(action, parameters={"x": 500, "y": 500, **options})
    with pytest.raises(UserInterruptedError) as exc:
        await execute_fallback_control(
            provider,
            command,
            destination=InputDestination(APP_ID, "state-1"),
            is_interrupted=lambda: len(quartz.state.pid_posted) >= stop_after,
        )
    assert exc.value.input_sent == bool(expected_kinds)
    assert [event["kind"] for _, event in quartz.state.pid_posted] == expected_kinds
    assert not quartz.state.hid_posted


@pytest.mark.asyncio
async def test_escape_interrupts_portable_multi_click_after_first_click() -> None:
    """The provider forwards modifiers and a guard that prevents the next click after Escape."""
    provider, mouse, _ = _provider()
    command = _command("click", parameters={"x": 0, "y": 0, "click_count": 2, "modifiers": ["shift"]})
    with pytest.raises(UserInterruptedError) as exc:
        await execute_fallback_control(
            provider,
            command,
            destination=InputDestination(APP_ID, "state-1"),
            is_interrupted=lambda: any(action == "click" for action, _ in mouse.calls),
        )
    assert exc.value.input_sent
    assert mouse.calls == [("modifiers", ("shift",)), ("click", (100, 50, "left"))]


@pytest.mark.parametrize(
    "action",
    ["click", "shift_click", "multi_click", "double_click", "hover", "scroll", "scroll_element", "drag"],
)
def test_macos_background_pointer_input_succeeds_when_occluded_and_stops_when_window_disappears(
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    """Occluded app windows still receive PID-routed background events, but a missing/moved window stops safely."""
    provider, _, accessibility = _provider()
    quartz = _install_occluded_background_quartz(monkeypatch, accessibility.window)
    state = quartz.state

    def act() -> None:
        destination = _DESTINATION
        if action == "drag":
            provider.drag(destination=destination, start_x=0, start_y=0, end_x=1000, end_y=0)
        elif action == "scroll":
            provider.scroll(destination=destination, direction="down", pages=1, x=1000, y=0)
        elif action == "scroll_element":
            accessibility.element_bounds = DesktopRect(*normalized_point(accessibility.window, x=1000, y=0), 1, 1)
            provider.scroll_element(destination=destination, element_index=0, direction="down", pages=1)
        elif action in {"click", "shift_click", "multi_click"}:
            provider.click(
                destination=destination,
                x=1000,
                y=0,
                button="left",
                click_count=2 if action == "multi_click" else 1,
                modifiers=("shift",) if action == "shift_click" else (),
            )
        elif action == "double_click":
            provider.double_click(destination=destination, x=1000, y=0)
        else:
            provider.hover(destination=destination, x=1000, y=0)

    # Events are posted to the occluded app, but multi-click and modifier-click effects are unverified.
    if action in {"shift_click", "multi_click", "double_click"}:
        with pytest.raises(BackgroundClickEffectUnverifiedError, match="effect is unverified"):
            act()
    else:
        act()
    assert state.hid_posted == []
    assert state.pid_posted
    assert all(pid == 42 for pid, _ in state.pid_posted)

    # Unresolvable window before posting refuses with DesktopProviderError and posts nothing.
    state.pid_posted.clear()
    state.checks, state.drop_after = 0, 1
    with pytest.raises(DesktopProviderError, match="one exact"):
        act()
    assert state.pid_posted == []

    # Disappearing window right before first event sends nothing and raises definite AccessibilityError.
    state.pid_posted.clear()
    state.checks, state.drop_after = 0, 2
    with pytest.raises(AccessibilityError, match="nothing was sent") as caught:
        act()
    assert type(caught.value) is AccessibilityError
    assert state.pid_posted == []

    # Disappearing mid-drag raises AccessibilityActionOutcomeUnknownError and releases LeftMouseUp.
    if action == "drag":
        state.pid_posted.clear()
        state.checks, state.drop_after = 0, 6
        with pytest.raises(AccessibilityActionOutcomeUnknownError, match="outcome may be partial"):
            act()
        assert [event["kind"] for _, event in state.pid_posted[-2:]] == [
            quartz.kCGEventLeftMouseDown,
            quartz.kCGEventLeftMouseUp,
        ]
        assert state.pid_posted[-1][1]["point"] == normalized_point(accessibility.window, x=0, y=0)

    if action == "double_click":
        # The warning is specific to background input, not the same chord on the global HID route.
        accessibility.process_id = accessibility.window_id = None
        assert provider.double_click(destination=InputDestination("primary-screen", "state-1"), x=500, y=500) is None
        assert len(state.hid_posted) == 4
        assert state.pid_posted == []


def test_macos_keypress_routes_app_to_background_and_primary_screen_to_hid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """App keypress uses background PID delivery on macOS; primary-screen uses Quartz HID."""
    provider, local_input, accessibility = _provider()
    hid_keys: list[tuple[str, ...]] = []
    bg_keys: list[tuple[int, int | None, tuple[str, ...]]] = []
    monkeypatch.setattr("mindroom.desktop.provider.sys.platform", "darwin")
    monkeypatch.setattr(
        "mindroom.desktop.provider._macos_window_id",
        lambda _pid, _region, *, expected_window_id=None: 3 if expected_window_id is None else expected_window_id,
    )
    monkeypatch.setattr(
        "mindroom.desktop.macos_input.keypress_background",
        lambda pid, wid, keys, *, before_deliver, **_kw: before_deliver() or bg_keys.append((pid, wid, tuple(keys))),
    )

    monkeypatch.setattr(
        macos_input,
        "keypress",
        lambda keys, *, before_deliver: before_deliver() or hid_keys.append(tuple(keys)),
    )

    provider.keypress(destination=_DESTINATION, keys=["command", "a"])
    assert bg_keys == [(42, 3, ("command", "a"))]
    assert local_input.calls == []

    accessibility.process_id = None
    accessibility.window_id = None
    provider.keypress(destination=InputDestination("primary-screen", "state-1"), keys=["enter"])
    assert hid_keys == [("enter",)]
    assert local_input.calls == []
    assert accessibility.calls[-2:] == [
        ("prepare_keyboard", ("primary-screen", "state-1")),
        ("keyboard_focus", "primary-screen"),
    ]


def test_macos_background_input_resolves_missing_window_id_and_refuses_unresolvable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When AX supplies window_id=None, provider resolves CGWindowID once, stamps it, and refuses if missing."""
    provider, _, accessibility = _provider()
    accessibility.window_id = None
    quartz = _install_occluded_background_quartz(monkeypatch, accessibility.window)
    state = quartz.state
    activations: list[tuple[int, int]] = []
    stamped: list[tuple[int, int]] = []
    monkeypatch.setattr(
        "mindroom.desktop.macos_input.macos_skylight.activate_without_raise",
        lambda pid, wid: activations.append((pid, wid)) or True,
    )
    monkeypatch.setattr(
        "mindroom.desktop.macos_input.macos_skylight.set_integer_field",
        lambda _event, field, value: stamped.append((field, value)) or True,
    )
    quartz.kCGEventFlagsChanged = 12
    quartz.CGEventSetType = lambda event, kind: event.update(kind=kind)
    quartz.CGEventCreateKeyboardEvent = lambda _source, keycode, down: {"keycode": keycode, "down": down}
    quartz.CGEventKeyboardSetUnicodeString = lambda event, _length, text: event.update(text=text)

    provider.click(destination=_DESTINATION, x=500, y=500, button="left")
    assert activations == [(42, 3)]
    assert {(51, 3), (91, 3), (92, 3)} <= set(stamped)

    activations.clear()
    provider.type_text(destination=_DESTINATION, text="hi")
    provider.keypress(destination=_DESTINATION, keys=["command", "a"])
    assert activations == [(42, 3), (42, 3)]

    # Unresolvable window refuses pointer and keyboard actions with DesktopProviderError before posting.
    state.pid_posted.clear()
    activations.clear()
    state.checks, state.drop_after = 0, 1
    with pytest.raises(DesktopProviderError, match="one exact"):
        provider.click(destination=_DESTINATION, x=500, y=500, button="left")
    with pytest.raises(DesktopProviderError, match="one exact"):
        provider.type_text(destination=_DESTINATION, text="hi")
    with pytest.raises(DesktopProviderError, match="one exact"):
        provider.keypress(destination=_DESTINATION, keys=["enter"])
    assert state.pid_posted == []
    assert activations == []


def test_drag_revalidates_after_move_before_press() -> None:
    """The provider checks the exact fallback target again before a portable drag presses the button."""
    provider, pointer, accessibility = _provider()
    provider.drag(destination=_DESTINATION, start_x=0, start_y=0, end_x=1000, end_y=1000)
    assert pointer.calls[0] == ("move", normalized_point(accessibility.window, x=0, y=0))
    assert pointer.calls[1][0] == "drag"
    assert [name for name, _ in accessibility.calls] == ["prepare_fallback", "prepare_fallback"]


def test_element_targeted_typing_checks_focus_before_keyboard_input(monkeypatch: pytest.MonkeyPatch) -> None:
    """The chosen field guard must run before text is emitted."""
    provider, pointer, accessibility = _provider()
    guarded = []

    def prepare(
        app: str,
        state: str,
        index: int,
        *,
        allow_value_change: bool,
        is_interrupted: Callable[[], bool] | None,
    ) -> KeyboardTarget:
        assert is_interrupted is None
        assert not allow_value_change
        assert (app, state, index) == ("com.example.Editor", "state-1", 4)
        return KeyboardTarget(lambda: guarded.append("focus"))

    monkeypatch.setattr(accessibility, "prepare_typing", prepare, raising=False)
    provider.type_text(destination=_DESTINATION, text="hello", element_index=4)
    assert guarded == ["focus"]
    assert pointer.calls == [("type_text", "hello")]
    assert accessibility.calls == []


def test_untargeted_macos_typing_stops_once_the_allowed_app_loses_keyboard_focus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Text without an element target stops before the next chunk if the target guard fails mid-typing."""
    provider, local_input, accessibility = _provider()
    posted: list[dict[str, object]] = []
    quartz = SimpleNamespace(
        CGEventCreateKeyboardEvent=lambda _source, _code, down: {"down": down},
        CGEventSetFlags=lambda _event, _flags: None,
        CGEventSetIntegerValueField=lambda *_args: None,
        CGEventKeyboardSetUnicodeString=lambda event, _length, text: event.update(text=text),
        CGEventPostToPid=lambda _pid, event: posted.append(event),
    )
    monkeypatch.setitem(sys.modules, "Quartz", quartz)
    monkeypatch.setattr("mindroom.desktop.provider.sys.platform", "darwin")
    monkeypatch.setattr(
        "mindroom.desktop.provider._macos_window_id",
        lambda _pid, _region, *, expected_window_id=None: 3 if expected_window_id is None else expected_window_id,
    )
    monkeypatch.setattr("mindroom.desktop.macos_input.time.sleep", lambda _delay: None)
    monkeypatch.setattr("mindroom.desktop.macos_input.macos_skylight.activate_without_raise", lambda *_args: True)
    monkeypatch.setattr("mindroom.desktop.macos_input.macos_skylight.post_to_pid", lambda *_args, **_kw: False)
    accessibility.keyboard_focus_checks_left = 1

    with pytest.raises(AccessibilityActionOutcomeUnknownError, match="lost keyboard focus"):
        provider.type_text(destination=_DESTINATION, text="a" * 41)

    assert [event["text"] for event in posted] == ["a" * 16, "a" * 16]
    assert accessibility.calls[0] == ("prepare_keyboard", ("com.example.Editor", "state-1"))
    assert local_input.calls == []


def test_untargeted_typing_checks_keyboard_focus_before_writing() -> None:
    """The portable typing path checks the same app focus right before its input."""
    provider, local_input, accessibility = _provider()
    accessibility.keyboard_focus_checks_left = 0

    with pytest.raises(AccessibilityActionOutcomeUnknownError, match="lost keyboard focus"):
        provider.type_text(destination=_DESTINATION, text="rm -rf ~")

    assert local_input.calls == []


@pytest.mark.parametrize("control", ["\n", "\r", "\t", "\x1b", "\x7f"])
def test_untargeted_typing_refuses_control_characters_before_any_input(control: str) -> None:
    """Without an exact text field, a line break could submit or run the text in whatever has focus."""
    provider, local_input, accessibility = _provider()

    with pytest.raises(DesktopProviderError, match="control characters; send Enter or Tab with keypress"):
        provider.type_text(destination=_DESTINATION, text=f"rm -rf ~{control}")

    assert accessibility.calls == []
    assert local_input.calls == []


def test_element_targeted_typing_may_contain_line_breaks(monkeypatch: pytest.MonkeyPatch) -> None:
    """An exact, focus-checked text field can take multi-line text."""
    provider, local_input, accessibility = _provider()
    monkeypatch.setattr(
        accessibility,
        "prepare_typing",
        lambda _app, _state, _index, **_kw: KeyboardTarget(lambda: None),
        raising=False,
    )

    provider.type_text(destination=_DESTINATION, text="one\ntwo", element_index=4)

    assert local_input.calls == [("type_text", "one\ntwo")]


def test_keypress_is_not_sent_after_the_allowed_app_loses_keyboard_focus() -> None:
    """A chord such as Enter reaches only the allowlisted app that was checked."""
    provider, local_input, accessibility = _provider()
    accessibility.keyboard_focus_checks_left = 0

    with pytest.raises(AccessibilityActionOutcomeUnknownError, match="lost keyboard focus"):
        provider.keypress(destination=_DESTINATION, keys=["enter"])

    assert local_input.calls == []


@pytest.mark.parametrize("app_id", ["com.example.Editor", PRIMARY_SCREEN_APP_ID])
def test_capture_does_not_read_pixels_when_access_stops_during_display_lookup(
    app_id: str,
    macos_window_pixels: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A valid prepared capture cannot start after its display preflight ends desktop access."""
    provider, _, backend = _provider()
    if app_id == PRIMARY_SCREEN_APP_ID:
        monkeypatch.setattr(sys, "platform", "linux")
        backend.process_id = None
    stopped = False
    display_geometry = provider._display_geometry

    def stop_during_display_lookup() -> tuple[DisplayGeometry, ...]:
        nonlocal stopped
        stopped = True
        return display_geometry()

    provider._display_geometry = stop_during_display_lookup
    provider._capture_screen = lambda: pytest.fail("Read screen pixels after Stop Access")
    with (
        desktop_app_scope(lambda: "stopped" if stopped else "saved_apps"),
        pytest.raises(AccessibilityError, match="Desktop access stopped") as exc,
    ):
        provider.screenshot(app_id=app_id, state_id="state-1")
    assert exc.value.refusal is not None
    assert exc.value.refusal.reason == "desktop_stopped"
    macos_window_pixels.assert_not_called()


def test_capture_rejects_display_replacement_during_capture(macos_window_pixels: Mock) -> None:
    """Metadata cannot bind pixels to an OS display that changed during capture."""
    provider, _, _ = _provider()
    display = DisplayGeometry("before", DesktopRect(0, 0, 1512, 982), 1512, 982)
    provider._display_geometry = lambda: (display,)

    def capture(_window_id: int, _process_id: int, region: DesktopRect, **_kw: object) -> FakeImage:
        nonlocal display
        display = DisplayGeometry("after", DesktopRect(0, 0, 1512, 982), 1512, 982)
        return FakeImage((region.width, region.height))

    macos_window_pixels.side_effect = capture
    with pytest.raises(DesktopProviderError, match="display changed"):
        provider.screenshot(app_id="com.example.Editor", state_id="state-1")


def test_macos_primary_screen_mapping_error_is_a_provider_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unverified screen geometry stops state and capture before proceeding to pixels."""
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr("mindroom.desktop.os_safety.find_visible_protected_security_app", lambda: None)
    monkeypatch.setitem(sys.modules, "AppKit", SimpleNamespace(NSWorkspace=SimpleNamespace(sharedWorkspace=object)))
    monkeypatch.setitem(sys.modules, "ApplicationServices", SimpleNamespace())
    bounds = SimpleNamespace(origin=SimpleNamespace(x=0, y=0), size=SimpleNamespace(width=320, height=240))
    quartz = SimpleNamespace(
        CGDisplayBounds=lambda _: bounds,
        CGDisplayRotation=lambda _: 0.0,
        CGMainDisplayID=lambda: 1,
        CGGetActiveDisplayList=lambda *_args: (0, (1,), 1),
        CGDisplayCopyDisplayMode=lambda display: display,
        CGDisplayModeGetPixelWidth=lambda _: 320,
        CGDisplayModeGetPixelHeight=lambda _: 240,
    )
    monkeypatch.setitem(sys.modules, "Quartz", quartz)
    provider = LocalDesktopProvider(allowed_app_ids=frozenset({PRIMARY_SCREEN_APP_ID}))
    state = provider.get_app_state(PRIMARY_SCREEN_APP_ID)
    bounds.size.width = 319.5

    for operation in (
        provider._screen_size,
        lambda: provider.screenshot(app_id=state.app_id, state_id=state.state_id),
        lambda: provider.get_app_state(state.app_id),
    ):
        with pytest.raises(DesktopProviderError, match="uncertain logical bounds") as error:
            operation()
        assert isinstance(error.value.__cause__, DisplayMappingError)


def test_primary_capture_uses_screencapturekit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Current macOS capture works when deprecated Core Graphics symbols are absent."""
    quartz = SimpleNamespace(CGPreflightScreenCaptureAccess=lambda: True, CGMainDisplayID=lambda: 7)
    monkeypatch.setitem(sys.modules, "Quartz", quartz)
    captured = []
    monkeypatch.setattr(
        "mindroom.desktop.provider.macos_capture.capture_display",
        lambda display_id, **_kwargs: captured.append(display_id) or "image",
    )
    expected = FakeImage((800, 600))
    monkeypatch.setattr("mindroom.desktop.provider._pillow_image_from_macos_capture", lambda _image: expected)
    assert _capture_macos_primary_screen() is expected
    assert captured == [7]


def test_macos_image_conversion_preserves_color_without_raw_layout_assumptions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CGImage byte order and padding do not dictate the decoded pixel colors."""
    output = io.BytesIO()
    Image.new("RGBA", (2, 1), (120, 30, 210, 255)).save(output, format="PNG")
    representation = SimpleNamespace(representationUsingType_properties_=lambda _format, _props: output.getvalue())
    bitmap = SimpleNamespace(initWithCGImage_=lambda _image: representation)
    appkit = SimpleNamespace(NSBitmapImageRep=SimpleNamespace(alloc=lambda: bitmap), NSBitmapImageFileTypePNG=4)
    monkeypatch.setitem(sys.modules, "AppKit", appkit)
    monkeypatch.setitem(sys.modules, "Quartz", SimpleNamespace())
    image = _pillow_image_from_macos_capture("any-layout")
    assert image.size == (2, 1)
    assert image.getpixel((0, 0)) == (120, 30, 210, 255)


def test_window_replacement_during_screenshot_discards_pixels(monkeypatch: pytest.MonkeyPatch) -> None:
    """A window replaced while the asynchronous capture runs cannot keep its old binding."""
    monkeypatch.setitem(sys.modules, "Quartz", SimpleNamespace(CGPreflightScreenCaptureAccess=lambda: True))
    ids = iter((3, 4))
    monkeypatch.setattr("mindroom.desktop.provider._macos_window_id", lambda _pid, _region, **_kw: next(ids))
    monkeypatch.setattr(
        "mindroom.desktop.provider.macos_capture.capture_window",
        lambda *_args, **_kwargs: "image",
    )
    with pytest.raises(DesktopProviderError, match="window changed"):
        _capture_macos_window_cgimage(42, DesktopRect(100, 50, 800, 600))


def test_status_preserves_actionable_display_mapping_error() -> None:
    """Display enumeration failures reach the bridge's public provider-error boundary."""
    provider, _, _ = _provider()
    provider._accessibility = SimpleNamespace(availability=dict)

    def unavailable() -> tuple[DisplayGeometry, ...]:
        msg = "macOS display mapping is unavailable; reconnect displays and request fresh app state."
        raise DisplayMappingError(msg)

    called: list[str] = []
    provider._local_input = SimpleNamespace(
        screen_size=lambda: called.append("size") or (1920, 1080),
        cursor_position=lambda: called.append("position") or (0, 0),
    )
    provider._display_geometry = unavailable
    with pytest.raises(DesktopProviderError, match="reconnect displays and request fresh app state"):
        provider.status()
    assert called == []

    # Screen/cursor probe errors are also wrapped in DesktopProviderError.
    provider._display_geometry = lambda: ()
    provider._local_input = SimpleNamespace(
        screen_size=lambda: (_ for _ in ()).throw(RuntimeError("no screen available")),
    )
    with pytest.raises(DesktopProviderError, match="no screen available"):
        provider.status()


def test_provider_accepts_jpeg_quality_20_to_95() -> None:
    """LocalDesktopProvider honors the same 20..95 jpeg_quality bounds as native_config."""
    for quality in (20, 95):
        provider = LocalDesktopProvider(
            allowed_app_ids=frozenset({"com.example.Editor"}),
            jpeg_quality=quality,
            accessibility_backend=FakeAccessibilityBackend(),
        )
        assert provider._jpeg_quality == quality
    for invalid in (19, 96):
        with pytest.raises(ValueError, match="between 20 and 95"):
            LocalDesktopProvider(
                allowed_app_ids=frozenset({"com.example.Editor"}),
                jpeg_quality=invalid,
                accessibility_backend=FakeAccessibilityBackend(),
            )


def test_macos_drag_does_not_call_duplicate_prepare_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Drag on macOS validates once up front and once in before_press via background delivery."""
    provider, _, accessibility = _provider()
    monkeypatch.setattr("mindroom.desktop.provider.sys.platform", "darwin")
    monkeypatch.setattr(
        "mindroom.desktop.provider._macos_window_id",
        lambda _pid, _region, *, expected_window_id=None: 3 if expected_window_id is None else expected_window_id,
    )
    drag_calls: list[object] = []

    def fake_drag_bg(
        pid: int,
        start: tuple[int, int],
        end: tuple[int, int],
        *,
        duration: float,
        waypoints: list[tuple[int, int]],
        window_id: int | None,
        window_rect: DesktopRect | None,
        check: object,
        before_press: object,
        on_post: object,
    ) -> None:
        del duration, window_rect, check, on_post
        assert waypoints == []
        assert callable(before_press)
        before_press()
        drag_calls.append((pid, window_id, start, end))

    monkeypatch.setattr("mindroom.desktop.provider.macos_input.drag_background", fake_drag_bg)
    provider.drag(
        destination=_DESTINATION,
        start_x=0,
        start_y=0,
        end_x=500,
        end_y=500,
    )
    assert len(drag_calls) == 1
    assert drag_calls[0][:2] == (42, 3)
    assert [call for call in accessibility.calls if call[0] == "prepare_fallback"] == [
        ("prepare_fallback", ("com.example.Editor", "state-1")),
        ("prepare_fallback", ("com.example.Editor", "state-1")),
    ]


def test_provider_forwards_include_elements_and_window_fallback_destination() -> None:
    """Screenshot-mode state reads and screenshot-backed fallback inputs thread flags to the accessibility backend."""
    provider, _, accessibility = _provider()

    provider.get_app_state("com.example.Editor", include_elements=False)
    provider.click(
        destination=_WINDOW_FALLBACK_DESTINATION,
        x=500,
        y=500,
        button="left",
    )
    provider.double_click(
        destination=_WINDOW_FALLBACK_DESTINATION,
        x=500,
        y=500,
    )
    provider.hover(
        destination=_WINDOW_FALLBACK_DESTINATION,
        x=500,
        y=500,
    )
    provider.scroll(
        destination=_WINDOW_FALLBACK_DESTINATION,
        direction="down",
        pages=1,
        x=None,
        y=None,
    )
    provider.drag(
        destination=_WINDOW_FALLBACK_DESTINATION,
        start_x=100,
        start_y=100,
        end_x=400,
        end_y=400,
    )
    provider.type_text(
        destination=_WINDOW_FALLBACK_DESTINATION,
        text="hi",
    )
    provider.keypress(
        destination=_WINDOW_FALLBACK_DESTINATION,
        keys=["enter"],
    )

    assert accessibility.include_elements_calls == [False]
    assert accessibility.fallback_window_flags == [
        ("fallback", True),
        ("fallback", True),
        ("fallback", True),
        ("fallback", True),
        ("fallback", True),
        ("fallback", True),
        ("keyboard", True),
        ("keyboard", True),
    ]


def test_provider_forwards_change_aware_wait_kwargs_to_accessibility_backend() -> None:
    """LocalDesktopProvider passes window_id, previous_fingerprint, wait_budget_ms, and deadline_monotonic through."""
    provider, _, accessibility = _provider()
    provider.get_app_state(
        "com.example.Editor",
        include_elements=True,
        window_id=202,
        previous_fingerprint="abc123",
        wait_budget_ms=450,
        deadline_monotonic=123.5,
        replace_state_id="prev-1",
    )
    assert accessibility.get_app_state_kwargs == [
        {
            "include_elements": True,
            "window_id": 202,
            "previous_fingerprint": "abc123",
            "wait_budget_ms": 450,
            "deadline_monotonic": 123.5,
            "replace_state_id": "prev-1",
        },
    ]


def test_provider_forwards_window_id_and_attached_sheet_capture_flags(macos_window_pixels: Mock) -> None:
    """Provider forwards optional window_id to accessibility and sheet/XPC flags to window capture."""
    provider, _, accessibility = _provider()
    state = provider.get_app_state("com.example.Editor", include_elements=False, window_id=202)
    assert state.window_id == 202
    assert accessibility.window_id_calls == [202]

    sheet = AttachedSheetCapture(window_id=77, rect=DesktopRect(150, 80, 500, 400))
    accessibility.attached_sheets = (sheet,)
    accessibility.allow_xpc_panel = True
    provider.screenshot(app_id="com.example.Editor", state_id="state-1")
    macos_window_pixels.assert_called_once()
    args, kwargs = macos_window_pixels.call_args
    assert args == (3, 42, DesktopRect(100, 50, 800, 600))
    assert kwargs["attached_sheets"] == (sheet,)
    assert kwargs["allow_xpc_panel"] is True


def test_macos_window_capture_handles_xpc_save_panel_safely(monkeypatch: pytest.MonkeyPatch) -> None:
    """XPC openAndSavePanelService windows require exact window_id + bundleIdentifier match; spoofed owner names fail."""
    panel_rect = DesktopRect(200, 120, 500, 350)

    def bounds(rect: DesktopRect) -> SimpleNamespace:
        return SimpleNamespace(
            origin=SimpleNamespace(x=rect.x, y=rect.y),
            size=SimpleNamespace(width=rect.width, height=rect.height),
        )

    infos = [
        {"pid": 778, "layer": 3, "bounds": panel_rect, "number": 78},
        {
            "pid": 999,
            "layer": 3,
            "bounds": panel_rect,
            "number": 99,
            "owner_name": "com.apple.appkit.xpc.openAndSavePanelService",
        },
    ]
    quartz = SimpleNamespace(
        CGPreflightScreenCaptureAccess=lambda: True,
        CGWindowListCopyWindowInfo=lambda _options, _window_id: infos,
        CGRectMakeWithDictionaryRepresentation=lambda value, _result: (True, bounds(value)),
        kCGWindowListOptionAll=0,
        kCGWindowListExcludeDesktopElements=2,
        kCGNullWindowID=0,
        kCGWindowOwnerPID="pid",
        kCGWindowOwnerName="owner_name",
        kCGWindowLayer="layer",
        kCGWindowBounds="bounds",
        kCGWindowNumber="number",
    )
    appkit = SimpleNamespace(
        NSRunningApplication=SimpleNamespace(
            runningApplicationWithProcessIdentifier_=lambda pid: (
                SimpleNamespace(bundleIdentifier=lambda: "com.apple.appkit.xpc.openAndSavePanelService")
                if pid == 778
                else SimpleNamespace(bundleIdentifier=lambda: "com.evil.ForeignApp")
            ),
        ),
    )
    captured_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    monkeypatch.setitem(sys.modules, "Quartz", quartz)
    monkeypatch.setitem(sys.modules, "AppKit", appkit)
    monkeypatch.setattr(
        "mindroom.desktop.provider.macos_capture.capture_window",
        lambda *args, **kwargs: captured_calls.append((args, kwargs)) or "cg-image",
    )

    # Without expected window_id or without allow_xpc_panel, XPC panels fail closed.
    with pytest.raises(DesktopProviderError, match="one exact"):
        _capture_macos_window_cgimage(42, panel_rect, allow_xpc_panel=True)
    with pytest.raises(DesktopProviderError, match="one exact"):
        _capture_macos_window_cgimage(42, panel_rect, window_id=78)

    # Exact AX-derived window_id + allow_xpc_panel + verified NSRunningApplication bundleIdentifier succeeds.
    panel_sheet = AttachedSheetCapture(window_id=78, rect=panel_rect)
    assert (
        _capture_macos_window_cgimage(
            42,
            panel_rect,
            window_id=78,
            attached_sheets=(panel_sheet,),
            allow_xpc_panel=True,
        )
        == "cg-image"
    )
    assert captured_calls == [
        ((78, 42, panel_rect), {"attached_sheets": (panel_sheet,), "allow_xpc_panel": True, "before_capture": None}),
    ]

    # Foreign PID with spoofed owner_name but non-XPC bundleIdentifier is rejected even with allow_xpc_panel=True.
    with pytest.raises(DesktopProviderError, match="one exact"):
        _capture_macos_window_cgimage(42, panel_rect, window_id=99, allow_xpc_panel=True)


def test_click_element_center_click_fallback_uses_background_pid_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When AXPress is absent, click_element clicks the validated element center via background PID events."""
    provider, _, accessibility = _provider()
    quartz = _install_occluded_background_quartz(monkeypatch, accessibility.window)
    state = quartz.state

    button = AccessibilityElement(
        index=1,
        depth=1,
        parent_index=0,
        role="AXButton",
        subrole=None,
        name="Submit",
        value=None,
        enabled=True,
        settable=False,
        bounds=DesktopRect(150, 120, 80, 40),
        actions=(),
    )
    fallback = ElementActionTarget(button, 42, window=accessibility.window, window_id=3)
    accessibility.click_fallback = fallback

    bg_calls: list[tuple[int, int, int, str, int, int, tuple[str, ...]]] = []
    real_click_bg = macos_input.click_background

    def spy_click_bg(pid: int, x: int, y: int, *, modifiers: tuple[str, ...] = (), **kwargs: object) -> None:
        bg_calls.append((pid, x, y, str(kwargs["button"]), int(kwargs["count"]), int(kwargs["window_id"]), modifiers))
        real_click_bg(pid, x, y, modifiers=modifiers, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("mindroom.desktop.macos_input.click_background", spy_click_bg)

    def click_element(*, modifiers: tuple[str, ...] = ()) -> None:
        provider.click_element(
            destination=_DESTINATION,
            element_index=1,
            modifiers=modifiers,
        )

    click_element()

    assert bg_calls == [(42, 190, 140, "left", 1, 3, ())]
    assert state.hid_posted == []
    assert state.pid_posted != []

    bg_calls.clear()
    state.pid_posted.clear()
    with pytest.raises(BackgroundClickEffectUnverifiedError, match="effect is unverified"):
        click_element(modifiers=("shift",))
    assert bg_calls == [(42, 190, 140, "left", 1, 3, ("shift",))]
    assert state.hid_posted == []
    assert state.pid_posted != []

    # When AXPress succeeds (backend returns None), zero pointer clicks are posted.
    bg_calls.clear()
    state.pid_posted.clear()
    accessibility.click_fallback = None
    provider.click_element(destination=_DESTINATION, element_index=1)
    assert bg_calls == []
    assert state.pid_posted == []

    # Bounds outside the validated window are rejected safely before posting input.
    accessibility.click_fallback = replace(fallback, element=replace(button, bounds=DesktopRect(850, 120, 80, 40)))
    with pytest.raises(DesktopProviderError, match="no clickable bounds"):
        provider.click_element(destination=_DESTINATION, element_index=1)
    assert bg_calls == []

    # Missing process_id is rejected explicitly so fallback never reaches a foreground screen click.
    accessibility.click_fallback = replace(fallback, process_id=None)
    with pytest.raises(DesktopProviderError, match="without an application process"):
        provider.click_element(destination=_DESTINATION, element_index=1)
    assert bg_calls == []
    assert state.hid_posted == []


def test_provider_element_targeted_keypress_uses_element_preparation_and_validates_before_focus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Element-targeted keypress validates chord/index before focusing and routes through prepare_element_keypress."""
    provider, local_input, accessibility = _provider()
    monkeypatch.setattr("mindroom.desktop.provider.sys.platform", "linux")

    provider.keypress(destination=_DESTINATION, keys=["Return"], element_index=2)
    assert accessibility.calls == [
        ("prepare_element_keypress", ("com.example.Editor", "state-1", 2)),
        ("element_keypress_focus", ("com.example.Editor", 2)),
    ]
    assert local_input.calls == [("keypress", ("return",))]

    accessibility.calls.clear()
    with pytest.raises(DesktopProviderError, match="not allowed"):
        provider.keypress(
            destination=_DESTINATION,
            keys=["command", "q"],
            element_index=2,
        )
    with pytest.raises(DesktopProviderError, match="nonnegative integer"):
        provider.keypress(
            destination=_DESTINATION,
            keys=["return"],
            element_index=-1,
        )
    with pytest.raises(DesktopProviderError, match="nonnegative integer"):
        provider.keypress(
            destination=_DESTINATION,
            keys=["return"],
            element_index=True,
        )
    assert accessibility.calls == []


@pytest.mark.asyncio
async def test_execute_batch_step_relaxes_only_untargeted_keyboard_after_prior_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only untargeted keypress/type_text relax _fresh_state when prior_mutated=True; coordinate steps never relax."""
    provider, _, accessibility = _provider()
    monkeypatch.setattr("mindroom.desktop.provider.sys.platform", "linux")
    command = DesktopCommand(
        request_id="req-1",
        session_id="sess-1",
        sequence=1,
        issued_at_ms=1_000,
        expires_at_ms=31_000,
        action="batch",
        requester_id="@alice:example.org",
        agent_name="computer",
        parameters={},
    )
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    # wait sleeps and does not touch provider.
    await execute_batch_step(
        provider,
        command,
        step_action="wait",
        step_parameters={"ms": 250},
        sleep=fake_sleep,
    )
    assert slept == [0.25]

    # Without prior mutation, untargeted keypress keeps fresh-state validation.
    await execute_batch_step(
        provider,
        command,
        destination=_DESTINATION,
        step_action="keypress",
        step_parameters={"keys": ["return"]},
        prior_mutated=False,
    )
    # With prior mutation, untargeted keypress and untargeted type_text use same-window validation.
    await execute_batch_step(
        provider,
        command,
        destination=_DESTINATION,
        step_action="keypress",
        step_parameters={"keys": ["return"]},
        prior_mutated=True,
    )
    await execute_batch_step(
        provider,
        command,
        destination=_DESTINATION,
        step_action="type_text",
        step_parameters={"text": "hello"},
        prior_mutated=True,
    )
    # Element-targeted keypress uses prepare_element_keypress (no window fallback).
    await execute_batch_step(
        provider,
        command,
        destination=_DESTINATION,
        step_action="keypress",
        step_parameters={"keys": ["return"], "element_index": 1},
        prior_mutated=True,
    )
    # Coordinate steps never relax fresh-state validation even when prior_mutated=True.
    for action, params in (
        ("click", {"x": 100, "y": 100, "button": "left"}),
        ("double_click", {"x": 100, "y": 100, "button": "left"}),
        ("hover", {"x": 100, "y": 100}),
        ("scroll", {"direction": "down", "pages": 1}),
        ("drag", {"start_x": 10, "start_y": 20, "end_x": 30, "end_y": 40, "duration_ms": 500}),
    ):
        await execute_batch_step(
            provider,
            command,
            destination=_DESTINATION,
            step_action=action,
            step_parameters=params,
            prior_mutated=True,
        )

    assert accessibility.fallback_window_flags == [
        ("keyboard", False),
        ("keyboard", True),
        ("keyboard", True),
        ("fallback", False),
        ("fallback", False),
        ("fallback", False),
        ("fallback", False),
        ("fallback", False),
        ("fallback", False),
    ]
    assert ("prepare_element_keypress", ("com.example.Editor", "state-1", 1)) in accessibility.calls


def test_macos_keypress_dispatches_command_shortcuts_via_menu_bar_and_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Command chords on macOS try AXMenuBar first, fall back to keypress_background, and non-Command chords bypass menus."""
    provider, _, accessibility = _provider()
    bg_keys: list[tuple[int, int | None, tuple[str, ...]]] = []
    monkeypatch.setattr("mindroom.desktop.provider.sys.platform", "darwin")
    monkeypatch.setattr(
        "mindroom.desktop.provider._macos_window_id",
        lambda _pid, _region, *, expected_window_id=None: 3 if expected_window_id is None else expected_window_id,
    )
    monkeypatch.setattr(
        "mindroom.desktop.macos_input.keypress_background",
        lambda pid, wid, keys, *, before_deliver, **_kw: before_deliver() or bg_keys.append((pid, wid, tuple(keys))),
    )

    accessibility.menu_shortcut_result = True
    provider.keypress(destination=_DESTINATION, keys=["command", "shift", "z"])
    assert bg_keys == []
    assert (
        "perform_menu_shortcut",
        ("com.example.Editor", "state-1", ("command", "shift", "z")),
    ) in accessibility.calls

    # When AXMenuBar dispatch returns False for a Command chord, provider falls back to keypress_background.
    accessibility.calls.clear()
    accessibility.menu_shortcut_result = False
    provider.keypress(destination=_DESTINATION, keys=["command", "a"])
    assert ("perform_menu_shortcut", ("com.example.Editor", "state-1", ("command", "a"))) in accessibility.calls
    assert bg_keys == [(42, 3, ("command", "a"))]

    # Non-command chords go straight to keypress_background without touching AXMenuBar.
    accessibility.calls.clear()
    bg_keys.clear()
    for chord in (["enter"], ["backspace"], ["shift", "left"], ["ctrl", "a"]):
        provider.keypress(destination=_DESTINATION, keys=chord)
    assert not any(call[0] == "perform_menu_shortcut" for call in accessibility.calls)
    assert [keys for _, _, keys in bg_keys] == [("enter",), ("backspace",), ("shift", "left"), ("ctrl", "a")]


def _install_xpc_panel_quartz_and_appkit(
    monkeypatch: pytest.MonkeyPatch,
    windows: list[dict[str, object]],
    bundle_ids: dict[int, str],
) -> None:
    def bounds(rect: DesktopRect) -> SimpleNamespace:
        return SimpleNamespace(
            origin=SimpleNamespace(x=rect.x, y=rect.y),
            size=SimpleNamespace(width=rect.width, height=rect.height),
        )

    quartz = SimpleNamespace(
        CGWindowListCopyWindowInfo=lambda _options, _window_id: list(windows),
        CGRectMakeWithDictionaryRepresentation=lambda value, _result: (True, bounds(value)),
        kCGWindowListOptionAll=0,
        kCGWindowListExcludeDesktopElements=2,
        kCGNullWindowID=0,
        kCGWindowOwnerPID="pid",
        kCGWindowLayer="layer",
        kCGWindowBounds="bounds",
        kCGWindowNumber="number",
    )
    appkit = SimpleNamespace(
        NSRunningApplication=SimpleNamespace(
            runningApplicationWithProcessIdentifier_=lambda pid: (
                SimpleNamespace(bundleIdentifier=lambda b=bundle_ids[pid]: b) if pid in bundle_ids else None
            ),
        ),
    )
    monkeypatch.setattr("mindroom.desktop.provider.sys.platform", "darwin")
    monkeypatch.setitem(sys.modules, "Quartz", quartz)
    monkeypatch.setitem(sys.modules, "AppKit", appkit)


def _install_recording_macos_background_inputs(
    monkeypatch: pytest.MonkeyPatch,
    *,
    editor_values: dict[int | None, str] | None = None,
) -> tuple[
    list[tuple[str, int, int | None]],
    list[tuple[str, DesktopRect | None]],
    list[Callable[[tuple[int, int]], None]],
]:
    events: list[tuple[str, int, int | None]] = []
    pointer_rects: list[tuple[str, DesktopRect | None]] = []
    checks: list[Callable[[tuple[int, int]], None]] = []

    def record_pointer(kind: str) -> Callable[..., None]:
        def _handler(pid: int, *_args: object, **kwargs: object) -> None:
            events.append((kind, pid, kwargs.get("window_id")))  # type: ignore[arg-type]
            pointer_rects.append((kind, kwargs.get("window_rect")))  # type: ignore[arg-type]
            check = kwargs.get("check")
            assert callable(check)
            check((0, 0))
            on_post = kwargs.get("on_post")
            if callable(on_post):
                on_post()
            checks.append(check)

        return _handler

    monkeypatch.setattr(
        "mindroom.desktop.macos_input.type_text_background",
        lambda pid, wid, _text, *, before_chunk, before_focus, on_focus: (
            before_focus() or on_focus() or before_chunk() or events.append(("type", pid, wid))
        ),
    )

    def keypress(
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
        before_deliver()
        events.append(("key", pid, wid))
        if keys == ("command", "v") and editor_values is not None:
            editor_values[pid] = "pasted text"

    monkeypatch.setattr("mindroom.desktop.macos_input.keypress_background", keypress)
    monkeypatch.setattr("mindroom.desktop.macos_input.click_background", record_pointer("click"))
    monkeypatch.setattr("mindroom.desktop.macos_input.move_background", record_pointer("hover"))
    monkeypatch.setattr("mindroom.desktop.macos_input.drag_background", record_pointer("drag"))
    monkeypatch.setattr("mindroom.desktop.macos_input.scroll_background", record_pointer("scroll"))
    return events, pointer_rects, checks


def test_macos_xpc_panel_routes_keyboard_paste_and_pointer_input_to_service_pid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """XPC Save/Open panel keyboard, paste, and pointer actions route to the openAndSavePanelService PID and window ID."""
    provider, _, accessibility = _provider()
    sheet_rect = DesktopRect(200, 120, 500, 350)
    accessibility.window = sheet_rect
    accessibility.window_id = 81440
    accessibility.input_window_id = 81441
    accessibility.allow_xpc_panel = True

    windows: list[dict[str, object]] = [
        {"pid": 42, "layer": 3, "bounds": sheet_rect, "number": 81440},
        {"pid": 778, "layer": 3, "bounds": sheet_rect, "number": 81441},
    ]
    _install_xpc_panel_quartz_and_appkit(
        monkeypatch,
        windows,
        {778: "com.apple.appkit.xpc.openAndSavePanelService"},
    )
    accessibility.editor_values[778] = "before paste"
    events, pointer_rects, checks = _install_recording_macos_background_inputs(
        monkeypatch,
        editor_values=accessibility.editor_values,
    )
    monkeypatch.setattr(
        "mindroom.desktop.provider.macos_paste.paste_with_clipboard",
        lambda *, send_paste, **_kw: send_paste(lambda: None),
    )

    provider.type_text(destination=_DESTINATION, text="report.pdf")
    provider.keypress(destination=_DESTINATION, keys=["command", "a"])
    provider.paste(destination=_DESTINATION, text="report.pdf")
    assert accessibility.editor_values[778] == "pasted text"
    provider.click(destination=_DESTINATION, x=500, y=500, button="left")
    provider.hover(destination=_DESTINATION, x=500, y=500)
    provider.drag(
        destination=_DESTINATION,
        start_x=100,
        start_y=100,
        end_x=500,
        end_y=500,
    )
    provider.scroll(
        destination=_DESTINATION,
        direction="down",
        pages=1,
        x=500,
        y=500,
    )
    assert accessibility.menu_shortcut_xpc_flags == [True, True]
    assert events == [
        ("type", 778, 81441),
        ("key", 778, 81441),
        ("key", 778, 81441),
        ("click", 778, 81441),
        ("hover", 778, 81441),
        ("drag", 778, 81441),
        ("scroll", 778, 81441),
    ]
    assert pointer_rects == [
        ("click", sheet_rect),
        ("hover", sheet_rect),
        ("drag", sheet_rect),
        ("scroll", sheet_rect),
    ]

    # Disappearing XPC window mid-pointer-action fails the pinned check with AccessibilityActionOutcomeUnknownError.
    windows.pop()
    with pytest.raises(AccessibilityActionOutcomeUnknownError, match="outcome may be partial"):
        checks[-1]((0, 0))


def test_macos_embedded_xpc_sheet_uses_sheet_bounds_and_catches_bounds_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Embedded XPC sheets inside a parent window route via input_window_id, pass sheet bounds, and guard sheet movement."""
    provider, _, accessibility = _provider()
    sheet_rect = DesktopRect(200, 120, 500, 350)
    parent_rect = DesktopRect(100, 50, 800, 600)
    windows: list[dict[str, object]] = [
        {"pid": 42, "layer": 0, "bounds": parent_rect, "number": 100},
        {"pid": 778, "layer": 3, "bounds": sheet_rect, "number": 81441},
    ]
    _install_xpc_panel_quartz_and_appkit(
        monkeypatch,
        windows,
        {778: "com.apple.appkit.xpc.openAndSavePanelService"},
    )
    events, pointer_rects, checks = _install_recording_macos_background_inputs(monkeypatch)

    accessibility.window = parent_rect
    accessibility.window_id = 100
    accessibility.input_window_id = 81441
    accessibility.allow_xpc_panel = True
    accessibility.element_bounds = DesktopRect(260, 180, 120, 40)
    button = AccessibilityElement(
        index=1,
        depth=2,
        parent_index=0,
        role="AXButton",
        subrole=None,
        name="New Folder",
        value=None,
        enabled=True,
        settable=False,
        bounds=DesktopRect(260, 180, 120, 40),
        actions=(),
    )
    accessibility.click_fallback = ElementActionTarget(
        button,
        42,
        window=parent_rect,
        window_id=100,
        input_window_id=81441,
        allow_xpc_panel=True,
    )

    provider.type_text(
        destination=_DESTINATION,
        text="report.pdf",
        element_index=1,
    )
    provider.keypress(destination=_DESTINATION, keys=["return"], element_index=1)
    provider.click_element(destination=_DESTINATION, element_index=1)
    provider.scroll_element(
        destination=_DESTINATION,
        element_index=1,
        direction="down",
        pages=1,
    )
    assert events == [
        ("type", 778, 81441),
        ("key", 778, 81441),
        ("click", 778, 81441),
        ("scroll", 778, 81441),
    ]
    assert pointer_rects == [
        ("click", sheet_rect),
        ("scroll", sheet_rect),
    ]

    # Moving the embedded XPC sheet within parent_rect mid-action is caught by the pinned bounds guard.
    windows[1]["bounds"] = DesktopRect(220, 140, 500, 350)
    with pytest.raises(AccessibilityActionOutcomeUnknownError, match="outcome may be partial"):
        checks[-1]((0, 0))


def test_macos_xpc_panel_fallback_and_fail_closed_invariants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Coincident unrelated XPC panels are never hijacked by bounds alone; stale, foreign, and out-of-bounds XPC IDs fail closed."""
    provider, _, accessibility = _provider()
    sheet_rect = DesktopRect(200, 120, 500, 350)
    accessibility.window = sheet_rect
    accessibility.window_id = 81440
    accessibility.allow_xpc_panel = True

    # Ordinary in-process AXSheet of allowlisted host (wid=81440, input_window_id=None) while an unrelated
    # app's openAndSavePanelService window sits at the exact same bounds R -> MUST stay on host (42, 81440, R)!
    windows: list[dict[str, object]] = [
        {"pid": 42, "layer": 3, "bounds": sheet_rect, "number": 81440},
        {"pid": 778, "layer": 3, "bounds": sheet_rect, "number": 81441},
    ]
    bundle_ids = {
        778: "com.apple.appkit.xpc.openAndSavePanelService",
        999: "com.evil.ForeignApp",
    }
    _install_xpc_panel_quartz_and_appkit(monkeypatch, windows, bundle_ids)
    events, pointer_rects, _ = _install_recording_macos_background_inputs(monkeypatch)

    provider.type_text(destination=_DESTINATION, text="ok")
    provider.keypress(destination=_DESTINATION, keys=["command", "a"])
    provider.click(destination=_DESTINATION, x=500, y=500, button="left")
    provider.hover(destination=_DESTINATION, x=500, y=500)
    provider.drag(
        destination=_DESTINATION,
        start_x=100,
        start_y=100,
        end_x=500,
        end_y=500,
    )
    provider.scroll(
        destination=_DESTINATION,
        direction="down",
        pages=1,
        x=500,
        y=500,
    )
    assert accessibility.menu_shortcut_xpc_flags == [False]
    assert events == [
        ("type", 42, 81440),
        ("key", 42, 81440),
        ("click", 42, 81440),
        ("hover", 42, 81440),
        ("drag", 42, 81440),
        ("scroll", 42, 81440),
    ]
    assert pointer_rects == [
        ("click", sheet_rect),
        ("hover", sheet_rect),
        ("drag", sheet_rect),
        ("scroll", sheet_rect),
    ]

    # The same contained cross-PID child must not be accepted for an ordinary host window.
    accessibility.input_window_id = 81441
    accessibility.allow_xpc_panel = False
    with pytest.raises(DesktopProviderError, match="one exact"):
        provider.keypress(destination=_DESTINATION, keys=["enter"])
    accessibility.allow_xpc_panel = True
    accessibility.input_window_id = None

    # Standalone out-of-process XPC dialog whose base window is already owned by xpc_pid routes to (xpc_pid, xpc_wid).
    events.clear()
    windows[:] = [{"pid": 778, "layer": 3, "bounds": sheet_rect, "number": 81441}]
    accessibility.window_id = 81441
    provider.type_text(destination=_DESTINATION, text="ok")
    assert events == [("type", 778, 81441)]

    # Fail-closed checks: stale wid, non-XPC foreign PID, out-of-bounds XPC wid, and ambiguous duplicate matches.
    events.clear()
    windows[:] = [
        {"pid": 42, "layer": 3, "bounds": sheet_rect, "number": 81440},
        {"pid": 999, "layer": 3, "bounds": sheet_rect, "number": 81442},
        {"pid": 778, "layer": 3, "bounds": DesktopRect(190, 120, 520, 350), "number": 81444},
        {"pid": 778, "layer": 3, "bounds": sheet_rect, "number": 81445},
        {"pid": 778, "layer": 3, "bounds": sheet_rect, "number": 81445},
    ]
    accessibility.window_id = 81440
    for bad_wid in (99999, 81442, 81444, 81445):
        accessibility.input_window_id = bad_wid
        with pytest.raises(DesktopProviderError, match="one exact"):
            provider.type_text(destination=_DESTINATION, text="nope")
    assert events == []


def test_macos_in_process_host_sheet_including_overhang_routes_to_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In-process host-owned sheets (contained or overhanging) keep routing to the host window and host menus."""
    provider, _, accessibility = _provider()
    parent_rect = DesktopRect(100, 50, 800, 600)
    sheet_rect = DesktopRect(200, 120, 500, 350)
    overhanging_sheet_rect = DesktopRect(50, 80, 900, 420)
    windows: list[dict[str, object]] = [
        {"pid": 42, "layer": 0, "bounds": parent_rect, "number": 100},
        {"pid": 42, "layer": 3, "bounds": sheet_rect, "number": 200},
        {"pid": 42, "layer": 3, "bounds": overhanging_sheet_rect, "number": 201},
    ]
    _install_xpc_panel_quartz_and_appkit(monkeypatch, windows, {})
    accessibility.editor_values[42] = "before paste"
    events, pointer_rects, _ = _install_recording_macos_background_inputs(
        monkeypatch,
        editor_values=accessibility.editor_values,
    )
    monkeypatch.setattr(
        "mindroom.desktop.provider.macos_paste.paste_with_clipboard",
        lambda *, send_paste, **_kw: send_paste(lambda: None),
    )

    accessibility.window = parent_rect
    accessibility.window_id = 100
    accessibility.input_window_id = 200
    accessibility.allow_xpc_panel = False
    accessibility.element_bounds = DesktopRect(260, 180, 120, 40)
    button = AccessibilityElement(
        index=1,
        depth=2,
        parent_index=0,
        role="AXButton",
        subrole=None,
        name="Confirm",
        value=None,
        enabled=True,
        settable=False,
        bounds=DesktopRect(260, 180, 120, 40),
        actions=(),
    )
    accessibility.click_fallback = ElementActionTarget(
        button,
        42,
        window=parent_rect,
        window_id=100,
        input_window_id=200,
        allow_xpc_panel=False,
    )

    provider.type_text(destination=_DESTINATION, text="hi")
    provider.keypress(destination=_DESTINATION, keys=["command", "a"])
    provider.paste(destination=_DESTINATION, text="hi")
    assert accessibility.editor_values[42] == "pasted text"
    provider.type_text(destination=_DESTINATION, text="hi", element_index=1)
    provider.keypress(destination=_DESTINATION, keys=["return"], element_index=1)
    provider.click_element(destination=_DESTINATION, element_index=1)
    provider.scroll_element(
        destination=_DESTINATION,
        element_index=1,
        direction="down",
        pages=1,
    )
    assert accessibility.menu_shortcut_xpc_flags == [False, False]
    assert events == [
        ("type", 42, 100),
        ("key", 42, 100),
        ("key", 42, 100),
        ("type", 42, 100),
        ("key", 42, 100),
        ("click", 42, 100),
        ("scroll", 42, 100),
    ]
    assert pointer_rects == [("click", parent_rect), ("scroll", parent_rect)]

    # Overhanging host-owned attached sheet still maps cleanly to (host_pid, base_window_id, parent_rect).
    events.clear()
    accessibility.input_window_id = 201
    provider.type_text(destination=_DESTINATION, text="overhang")
    provider.keypress(destination=_DESTINATION, keys=["return"])
    assert events == [("type", 42, 100), ("key", 42, 100)]

    # If the base window itself is XPC-owned (base_owner_pid=778), a host-owned input_window_id preserves (778, 81441)
    # rather than pairing host_pid=42 with the XPC base_window_id.
    events.clear()
    windows[:] = [
        {"pid": 778, "layer": 3, "bounds": sheet_rect, "number": 81441},
        {"pid": 42, "layer": 3, "bounds": sheet_rect, "number": 81440},
    ]
    _install_xpc_panel_quartz_and_appkit(
        monkeypatch,
        windows,
        {778: "com.apple.appkit.xpc.openAndSavePanelService"},
    )
    accessibility.window = sheet_rect
    accessibility.window_id = 81441
    accessibility.input_window_id = 81440
    accessibility.allow_xpc_panel = True
    provider.type_text(destination=_DESTINATION, text="xpc-base")
    assert events == [("type", 778, 81441)]


def test_macos_multichunk_xpc_type_text_guards_each_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-chunk XPC typing refuses before chunk 1 if the XPC panel vanishes and reports unknown outcome mid-typing."""
    provider, _, accessibility = _provider()
    sheet_rect = DesktopRect(200, 120, 500, 350)
    accessibility.window = sheet_rect
    accessibility.window_id = 81440
    accessibility.input_window_id = 81441
    accessibility.allow_xpc_panel = True

    windows: list[dict[str, object]] = [
        {"pid": 42, "layer": 3, "bounds": sheet_rect, "number": 81440},
        {"pid": 778, "layer": 3, "bounds": sheet_rect, "number": 81441},
    ]
    _install_xpc_panel_quartz_and_appkit(
        monkeypatch,
        windows,
        {778: "com.apple.appkit.xpc.openAndSavePanelService"},
    )

    chunks_posted: list[tuple[int, int | None, str]] = []
    drop_on_chunk = [0]

    def fake_type_bg(
        pid: int,
        wid: int | None,
        text: str,
        *,
        before_chunk: Callable[[], None],
        before_focus: Callable[[], None],
        on_focus: Callable[[], None],
    ) -> None:
        before_focus()
        on_focus()
        for index, offset in enumerate(range(0, len(text), 16), start=1):
            if drop_on_chunk[0] == index and len(windows) > 1:
                windows.pop()
            before_chunk()
            chunks_posted.append((pid, wid, text[offset : offset + 16]))

    monkeypatch.setattr("mindroom.desktop.macos_input.type_text_background", fake_type_bg)

    # 1. XPC panel disappears before chunk 1 -> definite AccessibilityError, zero chunks posted.
    drop_on_chunk[0] = 1
    with pytest.raises(AccessibilityError, match="nothing was typed") as refused:
        provider.type_text(destination=_DESTINATION, text="a" * 35)
    assert type(refused.value) is AccessibilityError
    assert chunks_posted == []

    # 2. XPC panel disappears after chunk 1 (before chunk 2) -> AccessibilityActionOutcomeUnknownError after chunk 1.
    windows.append({"pid": 778, "layer": 3, "bounds": sheet_rect, "number": 81441})
    drop_on_chunk[0] = 2
    with pytest.raises(AccessibilityActionOutcomeUnknownError, match="outcome may be partial"):
        provider.type_text(destination=_DESTINATION, text="a" * 35)
    assert chunks_posted == [(778, 81441, "a" * 16)]


def test_macos_status_reads_native_geometry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Status reports logical screen size and the global Quartz cursor, not local-backend geometry."""
    provider, _, _ = _provider()
    provider._local_input = None
    provider._accessibility = SimpleNamespace(availability=dict)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(macos_input, "screen_size", lambda: (1920, 1080))
    monkeypatch.setattr(macos_input, "cursor_position", lambda: (-5, 42))
    status = provider.status()
    assert status["screen"] == {"width": 1920, "height": 1080}
    assert status["cursor"] == {"x": -5, "y": 42}


def test_primary_paste_guards_clipboard_and_target_before_hid_cmd_v(monkeypatch: pytest.MonkeyPatch) -> None:
    """Primary-screen paste uses guarded Quartz delivery, never a PID or portable backend."""
    provider, _, _ = _provider()
    calls = []

    def keypress(keys: tuple[str, ...], *, before_deliver: Callable[[], None]) -> None:
        before_deliver()
        calls.append(keys)

    monkeypatch.setattr(macos_input, "keypress", keypress)
    send = provider._paste_callback(
        destination=InputDestination(PRIMARY_SCREEN_APP_ID, "state-1"),
        target=KeyboardTarget(lambda: calls.append("target")),
        is_xpc_panel=False,
    )
    send(lambda: calls.append("clipboard"))
    assert calls == ["target", "clipboard", ("command", "v")]


def test_macos_secure_input_blocks_foreground_and_matching_background_pid(monkeypatch: pytest.MonkeyPatch) -> None:
    """Secure Event Input blocks foreground typing and matching background PID, but allows unrelated background PIDs."""
    provider, _, accessibility = _provider()
    monkeypatch.setattr("mindroom.desktop.provider.sys.platform", "darwin")
    state = SecureInputState(enabled=True, owner_pid=42)
    monkeypatch.setattr(macos_secure_input, "secure_input_state", lambda: state)
    monkeypatch.setattr(
        "mindroom.desktop.provider._macos_window_id",
        lambda _pid, _region, *, expected_window_id=None: 3 if expected_window_id is None else expected_window_id,
    )
    typed: list[tuple[int, str]] = []
    monkeypatch.setattr(
        "mindroom.desktop.macos_input.type_text_background",
        lambda pid, _wid, text, *, before_chunk, before_focus, on_focus: (
            before_focus(),
            on_focus(),
            before_chunk(),
            typed.append((pid, text)),
        ),
    )

    # Matching background PID (42) is blocked before typing.
    accessibility.process_id = 42
    with pytest.raises(DesktopGUIError, match=r"Secure Event Input.*PID 42"):
        provider.type_text(destination=_DESTINATION, text="secret")
    assert typed == []

    # Unrelated background PID (99) is allowed to continue.
    accessibility.process_id = 99
    provider.type_text(destination=_DESTINATION, text="ok")
    assert typed == [(99, "ok")]

    state = SecureInputState(enabled=True)
    accessibility.process_id = 42
    provider.type_text(destination=_DESTINATION, text="unknown owner")
    assert typed[-1] == (42, "unknown owner")

    # Foreground typing is always blocked while Secure Event Input is active.
    accessibility.process_id = None
    accessibility.window_id = None
    with pytest.raises(DesktopGUIError, match="Secure Event Input"):
        provider.type_text(destination=InputDestination(PRIMARY_SCREEN_APP_ID, "state-1"), text="blocked")


@pytest.mark.parametrize(
    ("action", "event", "kwargs"),
    [
        ("click", "click", {"x": 100, "y": 100, "button": "left"}),
        ("hover", "move", {"x": 100, "y": 100}),
        ("scroll", "scroll", {"direction": "down"}),
    ],
)
def test_macos_physical_input_conflict_blocks_foreground_but_not_background(
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    event: str,
    kwargs: dict[str, object],
) -> None:
    """Physically held modifiers/buttons block foreground HID actions while allowing background PID-routed input."""
    provider, _, accessibility = _provider()
    monkeypatch.setattr("mindroom.desktop.provider.sys.platform", "darwin")
    monkeypatch.setattr(
        "mindroom.desktop.provider._macos_window_id",
        lambda _pid, _region, *, expected_window_id=None: 3 if expected_window_id is None else expected_window_id,
    )
    monkeypatch.setattr(
        "mindroom.desktop.provider.detect_physical_input_conflict",
        lambda *, check_mouse_buttons=False: PhysicalInputConflict(
            modifiers=("command",),
            mouse_buttons=("left",) if check_mouse_buttons else (),
        ),
    )
    posted: list[str] = []
    monkeypatch.setattr(
        "mindroom.desktop.macos_input.type_text_background",
        lambda *_args, **_kwargs: posted.append("bg_type"),
    )
    monkeypatch.setattr(
        f"mindroom.desktop.macos_input.{event}_background",
        lambda *_args, **_kwargs: posted.append("bg_pointer"),
    )
    monkeypatch.setattr(macos_input, event, lambda *_args, **_kwargs: posted.append("foreground_pointer"))
    pointer_action = getattr(provider, action)

    # Background typing and pointer input proceed even when physical keys/buttons are held.
    accessibility.process_id = 42
    provider.type_text(destination=_DESTINATION, text="ok")
    pointer_action(destination=_DESTINATION, **kwargs)
    assert posted == ["bg_type", "bg_pointer"]

    # Foreground keyboard & pointer actions fail cleanly before posting any HID events.
    accessibility.process_id = None
    accessibility.window_id = None
    with pytest.raises(DesktopProviderError, match=r"foreground keyboard input.*physical Command"):
        provider.type_text(destination=InputDestination(PRIMARY_SCREEN_APP_ID, "state-1"), text="ok")
    with pytest.raises(DesktopProviderError, match=r"foreground keyboard input.*physical Command"):
        provider.keypress(destination=InputDestination(PRIMARY_SCREEN_APP_ID, "state-1"), keys=["enter"])
    with pytest.raises(DesktopProviderError, match=r"foreground pointer input.*physical Command.*left mouse button"):
        pointer_action(destination=InputDestination(PRIMARY_SCREEN_APP_ID, "state-1"), **kwargs)
    assert posted == ["bg_type", "bg_pointer"]


def test_type_macos_unicode_passes_synthetic_event_source(monkeypatch: pytest.MonkeyPatch) -> None:
    """Foreground Unicode typing stamps a zero-suppression synthetic CGEventSource when Quartz supports it."""
    created_sources: list[dict[str, object]] = []
    event_sources: list[object] = []

    def create_source(state_id: int) -> dict[str, object]:
        src: dict[str, object] = {"state_id": state_id}
        created_sources.append(src)
        return src

    def create_key(source: object, _keycode: int, _down: bool) -> dict[str, object]:
        event_sources.append(source)
        return {"source": source}

    quartz = SimpleNamespace(
        kCGEventSourceStateHIDSystemState=1,
        CGEventSourceCreate=create_source,
        CGEventSourceSetLocalEventsSuppressionInterval=lambda src, interval: src.__setitem__("suppression", interval),
        CGEventSourceSetUserData=lambda src, data: src.__setitem__("user_data", data),
        CGEventCreateKeyboardEvent=create_key,
        CGEventKeyboardSetUnicodeString=lambda _ev, _len, _txt: None,
        CGEventPost=lambda _tap, _ev: None,
        kCGHIDEventTap=0,
    )
    monkeypatch.setitem(sys.modules, "Quartz", quartz)
    _type_macos_unicode("hi", before_chunk=lambda: None)
    assert created_sources == [{"state_id": 1, "suppression": 0.0, "user_data": MINDROOM_SYNTHETIC_EVENT_USER_DATA}]
    assert event_sources == [created_sources[0], created_sources[0]]
