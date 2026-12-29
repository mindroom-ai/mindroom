"""Hybrid accessibility and pixel provider for the local desktop bridge."""

from __future__ import annotations

import io
import math
import sys
import time
import unicodedata
from collections.abc import Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, Protocol

from mindroom.desktop import macos_capture, macos_imageio, macos_input, macos_paste, macos_secure_input
from mindroom.desktop.accessibility import (
    PRIMARY_SCREEN_APP_ID,
    AccessibilityActionOutcomeUnknownError,
    AccessibilityBackend,
    AccessibilityCapture,
    AccessibilityError,
    AccessibilityMenuShortcutDisabledError,
    AccessibilityScrollPartialError,
    AccessibilityState,
    AttachedSheetCapture,
    BoundedBackoff,
    DesktopApp,
    DesktopRect,
    InputDestination,
    KeyboardTarget,
    app_access_refusal,
    check_delivery,
    command_app_scope,
    create_accessibility_backend,
    rect_inside,
    require_app_input_access,
    require_app_observation_access,
    require_safe_app_access,
)
from mindroom.desktop.displays import (
    DisplayGeometry,
    DisplayMappingError,
    compute_overview_layout,
    display_containing_point,
    display_for_region,
    display_topology_id,
    macos_displays,
    resolve_display,
)
from mindroom.desktop.input import (
    DESKTOP_SCROLL_DIRECTIONS,
    MAX_DRAG_WAYPOINTS,
    MAX_SCROLL_PIXELS,
    PASTE_FORMATS,
    normalize_click_modifiers,
    normalize_key_chord,
)
from mindroom.desktop.macos_event_source import create_synthetic_event_source, detect_physical_input_conflict
from mindroom.desktop.native_config import MAX_JPEG_QUALITY, MIN_JPEG_QUALITY
from mindroom.desktop.os_safety import (
    AppAccessRefusal,
    DesktopGUIError,
    UserInterruptedError,
    before_input_delivery,
    tag_macos_synthetic_event,
)
from mindroom.desktop.protocol import DEFAULT_WAIT_FOR_TIMEOUT_MS

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from PIL.Image import Image as PillowImage

    from mindroom.desktop.accessibility import EditorValueSample, ElementActionTarget

_live_window: ContextVar[Callable[[AccessibilityCapture], None] | None] = ContextVar("live_window", default=None)
_WINDOW_BINDING_ERROR = "macOS could not bind the accessibility target to one exact application window."
_PASTE_KEYS = ("command", "v")
_PASTE_VERIFY_BACKOFF_SECONDS = (0.05, 0.1, 0.15, 0.2)


class BackgroundClickEffectUnverifiedError(AccessibilityActionOutcomeUnknownError):
    """Background click events were posted, but their effect could not be verified."""


class DesktopProviderError(DesktopGUIError):
    """One local desktop operation was rejected or failed."""


def missing_macos_desktop_permissions() -> tuple[str, ...]:
    """Return missing macOS GUI permissions without prompting."""
    if sys.platform != "darwin":
        return ()
    try:
        import ApplicationServices  # noqa: PLC0415
        import Quartz  # noqa: PLC0415

        accessibility_allowed = bool(ApplicationServices.AXIsProcessTrusted())  # ty: ignore[missing-attribute]
        screen_recording_allowed = bool(Quartz.CGPreflightScreenCaptureAccess())  # ty: ignore[missing-attribute]
    except (ImportError, AttributeError):
        return ()
    missing: list[str] = []
    if not accessibility_allowed:
        missing.append("Accessibility")
    if not screen_recording_allowed:
        missing.append("Screen Recording")
    return tuple(missing)


def request_macos_desktop_permissions() -> tuple[str, ...]:
    """Request the macOS permissions needed by the Desktop bridge."""
    if sys.platform != "darwin":
        return ()

    import ApplicationServices  # noqa: PLC0415
    import Quartz  # noqa: PLC0415

    accessibility_allowed = bool(ApplicationServices.AXIsProcessTrusted())  # ty: ignore[missing-attribute]
    if not accessibility_allowed:
        accessibility_allowed = bool(
            ApplicationServices.AXIsProcessTrustedWithOptions(  # ty: ignore[missing-attribute]
                {ApplicationServices.kAXTrustedCheckOptionPrompt: True},  # ty: ignore[missing-attribute]
            ),
        )

    screen_recording_allowed = bool(Quartz.CGPreflightScreenCaptureAccess())  # ty: ignore[missing-attribute]
    if not screen_recording_allowed:
        screen_recording_allowed = bool(Quartz.CGRequestScreenCaptureAccess())  # ty: ignore[missing-attribute]

    missing: list[str] = []
    if not accessibility_allowed:
        missing.append("Accessibility")
    if not screen_recording_allowed:
        missing.append("Screen Recording")
    return tuple(missing)


@dataclass(frozen=True, slots=True)
class _HudWindows:
    excluded: frozenset[int] = frozenset()
    interactive: frozenset[int] = frozenset()


@dataclass(frozen=True, slots=True)
class _BackgroundPointerTarget:
    """Resolved macOS background pointer destination and its pinned pre-event guard."""

    pid: int
    window_id: int
    window_rect: DesktopRect
    check: Callable[[tuple[int, int]], None]
    mark_posted: Callable[[], None]


@dataclass(frozen=True, slots=True)
class ScreenCapture:
    """Encoded screenshot plus its logical desktop and capture geometry."""

    content: bytes
    mime_type: str
    screen_width: int
    screen_height: int
    image_width: int
    image_height: int
    capture_x: int
    capture_y: int
    capture_width: int
    capture_height: int
    coordinates: dict[str, object] | None = None


class DesktopProvider(Protocol):
    """Machine-local semantic UI and bounded pixel fallback surface."""

    def status(self) -> dict[str, object]:
        """Return coarse screen, cursor, and accessibility status."""
        ...

    def list_apps(self) -> list[DesktopApp]:
        """List only applications explicitly allowed by local policy."""
        ...

    def verify_screen_recipient(self, state_id: str, recipient: tuple[object, ...]) -> None:
        """Refuse a new or unverified recipient after yielding foreground keyboard input."""
        ...

    def verify_input_display(self, destination: InputDestination) -> None:
        """Reject changes to a bound display or its authority before posting input."""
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
        display_id: str | None = None,
        primary_only: bool = False,
    ) -> AccessibilityState:
        """Return one fresh app-scoped accessibility state, optionally filtered."""
        ...

    def screenshot(self, *, app_id: str, state_id: str) -> ScreenCapture:
        """Revalidate and capture one app's logical desktop region."""
        ...

    def click_element(
        self,
        *,
        destination: InputDestination,
        element_index: int,
        click_count: int = 1,
        modifiers: Sequence[str] = (),
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Press a semantic element; raise if its effect is unverified."""
        ...

    def set_value(
        self,
        *,
        destination: InputDestination,
        element_index: int,
        value: str,
        allow_value_change: bool = False,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Set one writable state-scoped semantic element."""
        ...

    def scroll_element(
        self,
        *,
        destination: InputDestination,
        element_index: int,
        direction: str,
        pages: int,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Scroll at one state-scoped semantic element."""
        ...

    def perform_action(
        self,
        *,
        destination: InputDestination,
        element_index: int,
        action_name: str,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Perform one action advertised by a state-scoped element."""
        ...

    def click(
        self,
        *,
        destination: InputDestination,
        x: int,
        y: int,
        button: str,
        click_count: int = 1,
        modifiers: Sequence[str] = (),
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Click normalized app coordinates; raise if the effect is unverified."""
        ...

    def hover(
        self,
        *,
        destination: InputDestination,
        x: int,
        y: int,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Move inside the revalidated allowed window without pressing a button."""
        ...

    def double_click(
        self,
        *,
        destination: InputDestination,
        x: int,
        y: int,
        button: str,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Perform a bounded double click; raise if the effect is unverified."""
        ...

    def drag(
        self,
        *,
        destination: InputDestination,
        start_x: int,
        start_y: int,
        end_x: int,
        end_y: int,
        duration_ms: int = 500,
        waypoints: Sequence[tuple[int, int]] = (),
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Drag within one observed window and release even if movement fails."""
        ...

    def type_text(
        self,
        *,
        destination: InputDestination,
        text: str,
        element_index: int | None = None,
        allow_value_change: bool = False,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Type bounded text after revalidating and focusing the app."""
        ...

    def scroll(
        self,
        *,
        destination: InputDestination,
        direction: str | None = None,
        pages: int | None = None,
        pixels: int | None = None,
        x: int | None = None,
        y: int | None = None,
        element_index: int | None = None,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Wheel-scroll at an element or app coordinates; use AXScrollToVisible for an element without a direction."""
        ...

    def select_text(
        self,
        *,
        destination: InputDestination,
        element_index: int,
        text: str | None = None,
        start: int | None = None,
        end: int | None = None,
        allow_value_change: bool = False,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Select text inside a state-scoped text element via ``AXSelectedTextRange``."""
        ...

    def paste(
        self,
        *,
        destination: InputDestination,
        text: str,
        fmt: str = "text",
        element_index: int | None = None,
        allow_value_change: bool = False,
        is_interrupted: Callable[[], bool] | None = None,
        deadline_monotonic: float | None = None,
    ) -> None:
        """Paste plain, Markdown, or HTML content into a validated app or focused text element."""
        ...

    def keypress(
        self,
        *,
        destination: InputDestination,
        keys: list[str] | None = None,
        symbolic_hotkey: str | None = None,
        element_index: int | None = None,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Press an app-local key chord or an explicitly authorized whole-computer shortcut."""
        ...


class _LocalInput(Protocol):
    """Primary-screen input and capture on X11 or Windows."""

    def capture(self) -> PillowImage: ...
    def screen_size(self) -> tuple[int, int]: ...
    def cursor_position(self) -> tuple[int, int]: ...
    def move(self, x: int, y: int) -> None: ...
    def click(
        self,
        x: int,
        y: int,
        *,
        button: str,
        count: int,
        modifiers: Sequence[str] = (),
        check: Callable[[tuple[int, int]], None] | None = None,
    ) -> None: ...
    def drag(
        self,
        start: tuple[int, int],
        end: tuple[int, int],
        *,
        duration: float,
        before_press: Callable[[], object],
    ) -> None: ...
    def scroll(self, x: int, y: int, *, clicks: int, horizontal: bool) -> None: ...
    def keypress(self, keys: Sequence[str], *, before_deliver: Callable[[], None] | None = None) -> None: ...
    def type_text(self, text: str, *, before_chunk: Callable[[], None] | None = None) -> None: ...


def _platform_local_input() -> _LocalInput | None:
    if sys.platform == "linux":
        from mindroom.desktop.x11_input import X11Input  # noqa: PLC0415

        return X11Input()
    if sys.platform == "win32":
        from mindroom.desktop.windows_input import WindowsInput  # noqa: PLC0415

        return WindowsInput()
    return None


class LocalDesktopProvider:
    """Accessibility-first provider with native screenshots and fallback input."""

    def __init__(
        self,
        *,
        allowed_app_ids: frozenset[str],
        max_screenshot_width: int = 1600,
        jpeg_quality: int = 80,
        accessibility_backend: AccessibilityBackend | None = None,
        local_input: _LocalInput | None = None,
    ) -> None:
        if not allowed_app_ids:
            msg = "Desktop provider requires at least one allowed application."
            raise ValueError(msg)
        if not 320 <= max_screenshot_width <= 3840:
            msg = "max_screenshot_width must be between 320 and 3840."
            raise ValueError(msg)
        if not MIN_JPEG_QUALITY <= jpeg_quality <= MAX_JPEG_QUALITY:
            msg = f"jpeg_quality must be between {MIN_JPEG_QUALITY} and {MAX_JPEG_QUALITY}."
            raise ValueError(msg)
        self._local_input = local_input if local_input is not None else _platform_local_input()
        self._capture_screen = (
            _capture_macos_primary_screen if sys.platform == "darwin" else self._require_local_input().capture
        )
        self._capture_app_window: Callable[..., PillowImage] | None = (
            _capture_macos_window if sys.platform == "darwin" else None
        )
        self._display_geometry = macos_displays if sys.platform == "darwin" else self._primary_display_geometry
        self._hud = _HudWindows()
        self._max_screenshot_width = max_screenshot_width
        self._jpeg_quality = jpeg_quality
        self._allowed_app_ids = allowed_app_ids
        self._accessibility = accessibility_backend or create_accessibility_backend(
            allowed_app_ids,
            self._screen_size,
        )

    def live_layout(self) -> tuple[DisplayGeometry, ...]:
        """Return the complete immutable layout, including pixel scale, for local-only comparison."""
        if sys.platform != "darwin":
            raise DesktopProviderError(_WINDOW_BINDING_ERROR)
        try:
            return tuple(sorted(self._display_geometry(), key=lambda display: display.display_id))
        except DisplayMappingError:
            return ()

    @contextmanager
    def live_window(self, app_id: str, window_id: int, pid: int) -> Iterator[None]:
        """Constrain this command and its worker threads to the selected base window, never HID or panels."""

        def require_target(target: AccessibilityCapture) -> None:
            if (
                target.state.app_id != app_id
                or target.process_id != pid
                or target.state.window_id != window_id
                or target.window_id != window_id
                or target.state.has_attached_sheet
                or target.attached_sheets
                or target.allow_xpc_panel
                or target.input_window_id not in (None, window_id)
            ):
                raise DesktopProviderError(_WINDOW_BINDING_ERROR)
            _macos_window_id(pid, target.state.window, expected_window_id=window_id)

        token = _live_window.set(require_target)
        try:
            yield
        finally:
            _live_window.reset(token)

    def _require_local_input(self) -> _LocalInput:
        if self._local_input is None:
            msg = "Local desktop input is available only on macOS, X11, or Windows."
            raise DesktopProviderError(msg)
        return self._local_input

    def status(self) -> dict[str, object]:
        """Return coarse geometry without reading clipboard or disallowed applications."""
        try:
            displays = [display.to_result() for display in self._display_geometry()]
            width, height = self._screen_size()
            x, y = (
                macos_input.cursor_position()
                if sys.platform == "darwin"
                else self._require_local_input().cursor_position()
            )
        except DesktopProviderError:
            raise
        except Exception as exc:
            raise DesktopProviderError(str(exc)) from exc
        return {
            "screen": {"width": width, "height": height},
            "cursor": {"x": x, "y": y},
            "accessibility": self._accessibility.availability(),
            "displays": displays,
        }

    def reset_ax_enablements(self) -> int:
        """Restore any per-app macOS AX enablement attributes flipped during this session."""
        reset = getattr(self._accessibility, "reset_ax_enablements", None)
        return int(reset()) if callable(reset) else 0

    def close(self) -> None:
        """Release provider-level macOS accessibility enablement state on bridge teardown."""
        self.reset_ax_enablements()

    def _check_macos_keyboard_safety(self, *, background_pid: int | None = None) -> None:
        if sys.platform != "darwin":
            return
        state = macos_secure_input.secure_input_state()
        if background_pid is None or state.owner_pid == background_pid:
            macos_secure_input.ensure_not_secure_input(state=state)
        if background_pid is None and (conflict := detect_physical_input_conflict()) is not None:
            msg = f"Cannot send foreground keyboard input while {conflict.describe()}; release physical keys and retry."
            raise DesktopProviderError(msg)

    def _check_macos_foreground_pointer_safety(self) -> None:
        if sys.platform != "darwin":
            return
        if (conflict := detect_physical_input_conflict(check_mouse_buttons=True)) is not None:
            msg = f"Cannot send foreground pointer input while {conflict.describe()}; release physical input and retry."
            raise DesktopProviderError(msg)

    def list_apps(self) -> list[DesktopApp]:
        """List only applications explicitly allowed on this machine."""
        return self._accessibility.list_apps()

    def launch_app(self, app_id: str) -> None:
        """Launch or unhide one exact allowlisted application without stealing foreground focus."""
        self._accessibility.launch_app(app_id)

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
        display_id: str | None = None,
        primary_only: bool = False,
    ) -> AccessibilityState:
        """Capture a fresh semantic state for one allowed application."""
        if display_id is not None and (app_id != PRIMARY_SCREEN_APP_ID or window_id is not None):
            msg = "display_id requires primary-screen without window_id."
            raise DesktopProviderError(msg)
        bind = sys.platform == "darwin" or display_id is not None
        state = self._accessibility.get_app_state(
            app_id,
            include_elements=include_elements,
            window_id=window_id,
            interactive_only=interactive_only,
            query=query,
            root_state_id=root_state_id,
            root_element_index=root_element_index,
            previous_fingerprint=previous_fingerprint,
            wait_budget_ms=wait_budget_ms,
            deadline_monotonic=deadline_monotonic,
            replace_state_id=replace_state_id,
            bind_display=partial(self._bind_display, display_id=display_id, primary_only=primary_only)
            if bind
            else None,
        )
        if require_target := _live_window.get():
            target = self._accessibility.prepare_capture(app_id, state.state_id)
            require_target(target)
            self._mapped_display(state.window)
            if target.state.window != state.window or state.stability != "stable" or state.truncated or state.filtered:
                raise DesktopProviderError(_WINDOW_BINDING_ERROR)
        return state

    def set_excluded_window_ids(
        self,
        window_ids: frozenset[int],
        interactive_window_ids: frozenset[int] | None = None,
    ) -> None:
        """Publish capture exclusions and the hit-test subset together to input workers."""
        excluded = frozenset(window_ids)
        interactive = excluded if interactive_window_ids is None else frozenset(interactive_window_ids)
        self._hud = _HudWindows(excluded, interactive)

    def _guard_hud(self, point: tuple[int, int]) -> None:
        hud = self._hud
        if not hud.interactive:
            return
        try:
            covered = _hud_covers_point(hud.interactive, point)
        except Exception:
            covered = None
        if covered is False and hud is self._hud:
            return
        reason = (
            "A MindRoom control covers this point. Ask the user to uncover the target, then re-observe."
            if covered
            else "Could not verify MindRoom control positions. Check the local controls and re-observe before acting."
        )
        raise AccessibilityError(AppAccessRefusal("protected_app", reason))

    def _verified_displays(
        self,
        target: AccessibilityState | InputDestination,
    ) -> tuple[DisplayGeometry, ...]:
        try:
            displays = self._display_geometry()
            if target.topology_id is not None and display_topology_id(displays) != target.topology_id:
                msg = "The display topology changed; request fresh app state before acting."
                raise DesktopProviderError(msg)
        except DisplayMappingError as exc:
            raise DesktopProviderError(str(exc)) from exc
        if target.requires_computer and command_app_scope() != "computer":
            msg = "Viewing or targeting this display requires active whole-computer control."
            raise DesktopProviderError(msg)
        return displays

    def _bind_display(
        self,
        state: AccessibilityState,
        *,
        display_id: str | None,
        primary_only: bool,
    ) -> AccessibilityState:
        """Select once, before AX retains the observation; never consult the cursor during input."""
        try:
            displays = self._display_geometry()
            topology = display_topology_id(displays)
            if state.app_id != PRIMARY_SCREEN_APP_ID:
                display = display_for_region(displays, state.window)
                return replace(state, display_id=display.display_id, topology_id=topology)
            primary = display_for_region(displays, state.window)
            if primary.bounds != state.window:
                msg = "The primary display changed; request fresh app state."
                raise DesktopProviderError(msg)
            computer = command_app_scope() == "computer"
            pane = None
            if display_id is not None:
                if not computer:
                    msg = "Selecting a display requires active whole-computer control."
                    raise DesktopProviderError(msg)
                display = resolve_display(displays, display_id)
            elif computer and not primary_only and len(displays) > 1:
                try:
                    cursor = macos_input.cursor_position()
                except Exception:
                    cursor = None
                display = (display_containing_point(displays, cursor) if cursor is not None else None) or primary
                layout = compute_overview_layout(displays, display.display_id, self._max_screenshot_width)
                pane = layout.active_image_rect
            else:
                display = primary
        except DisplayMappingError as exc:
            raise DesktopProviderError(str(exc)) from exc
        return replace(
            state,
            window=display.bounds,
            display_id=display.display_id,
            topology_id=topology,
            active_image_rect=pane,
            requires_computer=display_id is not None or pane is not None,
        )

    def verify_screen_recipient(self, state_id: str, recipient: tuple[object, ...]) -> None:
        """Recheck the private AX identities bound to this screen observation."""
        self._accessibility.verify_screen_recipient(state_id, recipient)

    def verify_input_display(self, destination: InputDestination) -> None:
        """Recheck the original observation without following the cursor or preparing input again."""
        self._verified_displays(destination)

    def _display_guard(
        self,
        destination: InputDestination,
        is_interrupted: Callable[[], bool] | None,
    ) -> Callable[[], bool] | None:
        """Fence preparation and each existing interruption checkpoint, including PID-routed input."""
        if destination.topology_id is None:
            return is_interrupted
        self.verify_input_display(destination)

        def check() -> bool:
            if is_interrupted is not None and is_interrupted():
                return True
            self.verify_input_display(destination)
            return False

        return check

    def annotation_target(self, destination: InputDestination) -> AccessibilityState:
        """Return the same revalidated global window and image pane used for pointer input."""
        return self._bound_target(destination).state

    def _bound_target(self, destination: InputDestination) -> AccessibilityCapture:
        target = self._accessibility.prepare_fallback(destination)
        if require_target := _live_window.get():
            require_target(target)
        state = target.state
        if (
            state.display_id != destination.display_id
            or state.topology_id != destination.topology_id
            or state.active_image_rect != destination.active_image_rect
            or state.requires_computer != destination.requires_computer
        ):
            msg = "The observed display mapping does not match the input destination; request fresh app state."
            raise DesktopProviderError(msg)
        self._mapped_display(state.window, displays=self._verified_displays(state))
        return target

    def _screen_capture_from_encoded(
        self,
        encoded: macos_imageio.EncodedCapture,
        *,
        region: DesktopRect,
        screen_width: int,
        screen_height: int,
        display: DisplayGeometry,
        state: AccessibilityState,
    ) -> ScreenCapture:
        if (
            state.display_id is not None
            and state.app_id == PRIMARY_SCREEN_APP_ID
            and (encoded.source_width, encoded.source_height) != (display.pixel_width, display.pixel_height)
        ):
            msg = "Display capture scale changed; request fresh app state."
            raise DesktopProviderError(msg)
        capture_scale = encoded.source_width / region.width
        if not math.isclose(capture_scale, encoded.source_height / region.height, rel_tol=0.02):
            msg = "Capture pixels do not match the logical window; request fresh app state."
            raise DesktopProviderError(msg)
        return ScreenCapture(
            content=encoded.content,
            mime_type="image/jpeg",
            screen_width=screen_width,
            screen_height=screen_height,
            image_width=encoded.image_width,
            image_height=encoded.image_height,
            capture_x=region.x,
            capture_y=region.y,
            capture_width=region.width,
            capture_height=region.height,
            coordinates={
                "display": display.to_result(),
                **({"topology_id": state.topology_id} if state.requires_computer else {}),
                "logical_bounds": region.to_result(),
                "source_pixels": {"width": encoded.source_width, "height": encoded.source_height},
                "capture_scale": capture_scale,
            },
        )

    def _capture_overview(
        self,
        state: AccessibilityState,
        displays: tuple[DisplayGeometry, ...],
        before_capture: Callable[[], None],
    ) -> ScreenCapture:
        assert state.display_id is not None
        assert state.active_image_rect is not None
        _require_macos_capture_permission()
        try:
            image, layout = macos_capture.capture_multi_display_overview(
                displays,
                state.display_id,
                max_width=self._max_screenshot_width,
                excluding_window_ids=self._hud.excluded,
                before_capture=before_capture,
            )
        except (macos_capture.MacOSCaptureError, DisplayMappingError) as exc:
            raise DesktopProviderError(str(exc)) from exc
        encoded = macos_imageio.encode_cgimage_to_jpeg(
            image,
            max_width=self._max_screenshot_width,
            jpeg_quality=self._jpeg_quality,
        )
        if (
            encoded is None
            or (encoded.image_width, encoded.image_height) != (layout.canvas_width, layout.canvas_height)
            or layout.active_image_rect != state.active_image_rect
        ):
            msg = "Could not verify the display overview geometry; request a specific display_id."
            raise DesktopProviderError(msg)
        before_capture()
        bounds = state.window
        metadata = []
        for index, key in enumerate(layout.ordered_display_ids, start=1):
            display = resolve_display(displays, key)
            metadata.append(
                {
                    **display.to_result(),
                    "index": index,
                    "primary": (display.bounds.x, display.bounds.y) == (0, 0),
                    "active": key == state.display_id,
                    "thumbnail_only": key != state.display_id,
                },
            )
        return ScreenCapture(
            content=encoded.content,
            mime_type="image/jpeg",
            screen_width=bounds.width,
            screen_height=bounds.height,
            image_width=encoded.image_width,
            image_height=encoded.image_height,
            capture_x=bounds.x,
            capture_y=bounds.y,
            capture_width=bounds.width,
            capture_height=bounds.height,
            coordinates={
                "mode": "multi_display_overview",
                "active_display_id": state.display_id,
                "topology_id": state.topology_id,
                "active_view_normalized": DesktopRect(*state.active_image_rect).to_result(),
                "displays": metadata,
                "truncated_displays": layout.truncated_displays,
            },
        )

    def _capture_primary_screen_region(
        self,
        region: DesktopRect,
        display_id: str | None,
        *,
        screen_width: int,
        screen_height: int,
        before_capture: Callable[[], None],
    ) -> tuple[macos_imageio.EncodedCapture | None, PillowImage | None]:
        _validate_region(region, screen_width=screen_width, screen_height=screen_height)
        if refusal := app_access_refusal(PRIMARY_SCREEN_APP_ID):
            raise DesktopProviderError(refusal)
        if self._capture_screen is _capture_macos_primary_screen:
            capture = _capture_macos_primary_screen_fast(
                region,
                screen_width=screen_width,
                screen_height=screen_height,
                max_width=self._max_screenshot_width,
                jpeg_quality=self._jpeg_quality,
                before_capture=before_capture,
                display_id=int(display_id) if display_id is not None else None,
                excluding_window_ids=self._hud.excluded,
            )
        else:
            before_capture()
            image = self._capture_screen()
            source_width, source_height = image.size
            left = round(region.x * source_width / screen_width)
            top = round(region.y * source_height / screen_height)
            right = round((region.x + region.width) * source_width / screen_width)
            bottom = round((region.y + region.height) * source_height / screen_height)
            capture = (None, image.crop((left, top, right, bottom)))
        if refusal := app_access_refusal(PRIMARY_SCREEN_APP_ID):
            raise DesktopProviderError(refusal)
        return capture

    def _capture_target_window_region(
        self,
        target: AccessibilityCapture,
        region: DesktopRect,
        *,
        before_capture: Callable[[], None],
    ) -> tuple[macos_imageio.EncodedCapture | None, PillowImage | None]:
        assert target.process_id is not None
        if self._capture_app_window is None:
            msg = "Window-bound capture is unavailable for this accessibility backend."
            raise DesktopProviderError(msg)
        if self._capture_app_window is _capture_macos_window:
            return _capture_macos_window_fast(
                target.process_id,
                region,
                target.window_id,
                attached_sheets=target.attached_sheets,
                allow_xpc_panel=target.allow_xpc_panel,
                max_width=min(1280, self._max_screenshot_width) if _live_window.get() else self._max_screenshot_width,
                jpeg_quality=65 if _live_window.get() else self._jpeg_quality,
                before_capture=before_capture,
            )
        before_capture()
        image = self._capture_app_window(
            target.process_id,
            region,
            target.window_id,
            attached_sheets=target.attached_sheets,
            allow_xpc_panel=target.allow_xpc_panel,
        )
        return None, image

    def _capture_guard(self, app_id: str, target: AccessibilityCapture) -> Callable[[], None]:
        state = target.state
        if require_target := _live_window.get():
            require_target(target)

        def check() -> None:
            if require_target is not None:
                require_target(target)
            if state.topology_id is not None:
                self._verified_displays(state)
            require_app_observation_access(app_id, self._allowed_app_ids, check_screen=state.topology_id is not None)

        return check

    def screenshot(self, *, app_id: str, state_id: str) -> ScreenCapture:
        """Revalidate, capture, and downscale one allowed app as JPEG."""
        target = self._accessibility.prepare_capture(app_id, state_id)
        before_capture = self._capture_guard(app_id, target)
        state = target.state
        region = state.window
        displays = self._verified_displays(state)
        display = self._mapped_display(region, displays=displays)
        screen_width, screen_height = self._screen_size()

        if state.topology_id is not None:
            if display.display_id != state.display_id or (target.process_id is None and region != display.bounds):
                msg = "The display changed before capture; request fresh app state."
                raise DesktopProviderError(msg)
            if state.active_image_rect is not None:
                return self._capture_overview(state, displays, before_capture)
        if target.process_id is None:
            local_region = region
            if state.display_id is not None:
                screen_width, screen_height = region.width, region.height
                local_region = DesktopRect(0, 0, screen_width, screen_height)
            encoded, image = self._capture_primary_screen_region(
                local_region,
                state.display_id,
                screen_width=screen_width,
                screen_height=screen_height,
                before_capture=before_capture,
            )
        else:
            encoded, image = self._capture_target_window_region(target, region, before_capture=before_capture)
        if encoded is None:
            assert image is not None
            encoded = self._encode_capture(image)
        before_capture()
        if state.topology_id is None and self._mapped_display(region) != display:
            msg = "The display changed during capture; request fresh app state."
            raise DesktopProviderError(msg)
        return self._screen_capture_from_encoded(
            encoded,
            region=region,
            screen_width=screen_width,
            screen_height=screen_height,
            display=display,
            state=state,
        )

    def _encode_capture(self, image: PillowImage) -> macos_imageio.EncodedCapture:
        source_width, source_height = image.size
        if source_width > self._max_screenshot_width:
            scaled_height = max(1, round(source_height * self._max_screenshot_width / source_width))
            image = image.resize((self._max_screenshot_width, scaled_height))
        output = io.BytesIO()
        image.convert("RGB").save(output, format="JPEG", quality=self._jpeg_quality, optimize=True)
        return macos_imageio.EncodedCapture(output.getvalue(), source_width, source_height, *image.size)

    def click_element(
        self,
        *,
        destination: InputDestination,
        element_index: int,
        click_count: int = 1,
        modifiers: Sequence[str] = (),
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Invoke the element's semantic press action, falling back to a validated background center click."""
        is_interrupted = self._display_guard(destination, is_interrupted)
        count = _validated_click_count(click_count)
        normalized_modifiers = _validated_click_modifiers(modifiers)
        require_fallback = count > 1 or bool(normalized_modifiers)
        fallback_target = self._accessibility.click_element(
            destination.app_id,
            destination.state_id,
            element_index,
            require_fallback=require_fallback,
            is_interrupted=is_interrupted,
        )
        if fallback_target is None:
            return
        if fallback_target.process_id is None:
            msg = f"Accessibility element {element_index} cannot use center-click fallback without an application process."
            raise DesktopProviderError(msg)
        bounds = fallback_target.element.bounds
        if bounds is None or not rect_inside(bounds, fallback_target.window):
            msg = f"Accessibility element {element_index} has no clickable bounds inside the allowed app window."
            raise DesktopProviderError(msg)
        x, y = _rect_center(bounds)
        self._mapped_display(DesktopRect(x, y, 1, 1), ax_scroll_sent=fallback_target.ax_scroll_sent)
        self._click_point(
            x,
            y,
            button="left",
            count=count,
            modifiers=normalized_modifiers,
            process_id=fallback_target.process_id,
            window_rect=fallback_target.window,
            window_id=fallback_target.window_id,
            input_window_id=fallback_target.input_window_id,
            allow_xpc_panel=fallback_target.allow_xpc_panel,
            is_interrupted=is_interrupted,
            ax_scroll_sent=fallback_target.ax_scroll_sent,
        )

    def set_value(
        self,
        *,
        destination: InputDestination,
        element_index: int,
        value: str,
        allow_value_change: bool = False,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Set one writable semantic value without keyboard emulation."""
        is_interrupted = self._display_guard(destination, is_interrupted)
        if len(value) > 2000:
            msg = "value must not exceed 2000 characters."
            raise DesktopProviderError(msg)
        self._accessibility.set_value(
            destination.app_id,
            destination.state_id,
            element_index,
            value,
            allow_value_change=allow_value_change,
            is_interrupted=is_interrupted,
        )

    def scroll_element(
        self,
        *,
        destination: InputDestination,
        element_index: int,
        direction: str,
        pages: int,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Send wheel input at the center of the validated scroll bounds."""
        self.scroll(
            destination=destination,
            element_index=element_index,
            direction=direction,
            pages=pages,
            is_interrupted=is_interrupted,
        )

    def _scroll_at_element(
        self,
        target: ElementActionTarget,
        element_index: int,
        direction: str,
        clicks: int,
        unit: Literal["line", "pixel"],
        is_interrupted: Callable[[], bool] | None,
    ) -> None:
        if target.element.bounds is None:
            msg = f"Accessibility element {element_index} has no scrollable screen bounds."
            error = AccessibilityScrollPartialError if target.ax_scroll_sent else DesktopProviderError
            raise error(msg)
        x, y = _rect_center(target.element.bounds)
        self._mapped_display(DesktopRect(x, y, 1, 1), ax_scroll_sent=target.ax_scroll_sent)
        self._scroll_input(
            direction,
            clicks,
            x,
            y,
            unit=unit,
            process_id=target.process_id,
            window_id=target.window_id,
            window_rect=target.window,
            input_window_id=target.input_window_id,
            allow_xpc_panel=target.allow_xpc_panel,
            is_interrupted=is_interrupted,
            ax_scroll_sent=target.ax_scroll_sent,
        )

    def perform_action(
        self,
        *,
        destination: InputDestination,
        element_index: int,
        action_name: str,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Invoke one action explicitly advertised in the current state."""
        is_interrupted = self._display_guard(destination, is_interrupted)
        self._accessibility.perform_action(
            destination.app_id,
            destination.state_id,
            element_index,
            action_name,
            is_interrupted=is_interrupted,
        )

    def click(
        self,
        *,
        destination: InputDestination,
        x: int,
        y: int,
        button: str,
        click_count: int = 1,
        modifiers: Sequence[str] = (),
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Click normalized coordinates within a freshly validated app window."""
        is_interrupted = self._display_guard(destination, is_interrupted)
        if button not in {"left", "middle", "right"}:
            msg = "button must be left, middle, or right."
            raise DesktopProviderError(msg)
        count = _validated_click_count(click_count)
        normalized_modifiers = _validated_click_modifiers(modifiers)
        point, target = self._fallback_target(destination, x, y)
        self._click_input(
            *point,
            button=button,
            count=count,
            modifiers=normalized_modifiers,
            target=target,
            is_interrupted=is_interrupted,
        )

    def _type_text_background(
        self,
        target: KeyboardTarget,
        *,
        app_id: str,
        process_id: int,
        text: str,
        is_interrupted: Callable[[], bool] | None,
    ) -> None:
        if (window := target.window) is None:
            raise DesktopProviderError(_WINDOW_BINDING_ERROR)
        resolved_target = _macos_input_target(
            process_id,
            window,
            expected_window_id=target.window_id,
            input_window_id=target.input_window_id,
            allow_xpc_panel=target.allow_xpc_panel,
        )
        target_pid, resolved_window_id, _ = resolved_target
        self._check_macos_keyboard_safety(background_pid=target_pid)
        target = replace(target.for_recipient(target_pid), is_interrupted=is_interrupted)
        chunk_guard: Callable[[], None] = target
        if target_pid != process_id:
            verify, _ = self._pinned_input_target_guard(
                process_id,
                window,
                window_id=target.window_id,
                input_window_id=target.input_window_id,
                allow_xpc_panel=target.allow_xpc_panel,
                resolved_target=resolved_target,
                nothing_sent_message=(
                    "The allowed application window changed before any input was sent; nothing was typed."
                ),
                keyboard_target=target,
            )

            def chunk_guard() -> None:
                target()
                verify()

        macos_input.type_text_background(
            target_pid,
            resolved_window_id,
            text,
            before_chunk=_interruptible_chunk_guard(target, app_id=app_id, guard=chunk_guard),
            before_focus=partial(_require_typing_delivery_access, target, app_id),
            on_focus=target.mark_focus_sent,
        )

    def type_text(
        self,
        *,
        destination: InputDestination,
        text: str,
        element_index: int | None = None,
        allow_value_change: bool = False,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Type bounded text into a validated app or an exact focused text element."""
        is_interrupted = self._display_guard(destination, is_interrupted)
        if not text or len(text) > 2000:
            msg = "text must contain between 1 and 2000 characters."
            raise DesktopProviderError(msg)
        if element_index is None and any(unicodedata.category(character) == "Cc" for character in text):
            # Without an exact text field, a line break could submit or run the text in whatever has focus.
            msg = (
                "Text without element_ref or element_index must not contain line breaks, tabs, or other control "
                "characters; send Enter or Tab with keypress."
            )
            raise DesktopProviderError(msg)
        if element_index is not None and (type(element_index) is not int or element_index < 0):
            msg = "element_index must be a nonnegative integer."
            raise DesktopProviderError(msg)
        if is_interrupted is not None and is_interrupted():
            raise UserInterruptedError(input_sent=False)
        if element_index is None:
            target = self._accessibility.prepare_keyboard(destination)
        else:
            target = self._accessibility.prepare_typing(
                destination.app_id,
                destination.state_id,
                element_index,
                allow_value_change=allow_value_change,
                is_interrupted=is_interrupted,
            )
        if sys.platform == "darwin" and target.process_id is not None:
            self._type_text_background(
                target,
                app_id=destination.app_id,
                process_id=target.process_id,
                text=text,
                is_interrupted=is_interrupted,
            )
            return
        target = replace(target, is_interrupted=is_interrupted)
        chunk_guard = _interruptible_chunk_guard(target, app_id=destination.app_id)
        if sys.platform == "darwin":
            self._check_macos_keyboard_safety(background_pid=None)
            _type_macos_unicode(text, before_chunk=chunk_guard)
        else:
            self._require_local_input().type_text(text, before_chunk=chunk_guard)

    def scroll(
        self,
        *,
        destination: InputDestination,
        direction: str | None = None,
        pages: int | None = None,
        pixels: int | None = None,
        x: int | None = None,
        y: int | None = None,
        element_index: int | None = None,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Wheel-scroll at an element or app coordinates; use AXScrollToVisible for an element without a direction."""
        if pixels is not None and sys.platform != "darwin":
            msg = "Pixel scrolling requires macOS."
            raise DesktopProviderError(msg)
        if direction is None and (pages is not None or pixels is not None):
            msg = "Scroll distance requires direction."
            raise DesktopProviderError(msg)
        is_interrupted = self._display_guard(destination, is_interrupted)
        unit: Literal["line", "pixel"] = "pixel" if pixels is not None else "line"
        if element_index is not None:
            if x is not None or y is not None:
                msg = "scroll cannot combine element_index with x or y coordinates."
                raise DesktopProviderError(msg)
            if type(element_index) is not int or element_index < 0:
                msg = "element_index must be a nonnegative integer."
                raise DesktopProviderError(msg)
            if direction is None:
                self._accessibility.scroll_to_visible(
                    destination.app_id,
                    destination.state_id,
                    element_index,
                    is_interrupted=is_interrupted,
                )
                return
            if pages is None and pixels is None:
                pages = 1
            clicks = _scroll_clicks(direction, pages, pixels=pixels)
            # Only page scrolling may reveal the target. Pixel wheels use its visible intersection.
            element = self._accessibility.scroll_element(
                destination.app_id,
                destination.state_id,
                element_index,
                direction,
                pages,
                is_interrupted=is_interrupted,
            )
            self._scroll_at_element(element, element_index, direction, clicks, unit, is_interrupted)
            return
        if direction is None:
            msg = "direction must be up, down, left, or right."
            raise DesktopProviderError(msg)
        if (x is None) != (y is None):
            msg = "x and y must either both be provided or both be omitted."
            raise DesktopProviderError(msg)
        clicks = _scroll_clicks(direction, pages, pixels=pixels)
        target = self._bound_target(destination)
        window = target.state.window
        point = (
            normalized_point(window, x=x, y=y, active_image_rect=target.state.active_image_rect)
            if x is not None and y is not None
            else _rect_center(window)
        )
        self._scroll_input(
            direction,
            clicks,
            *point,
            unit=unit,
            process_id=target.process_id,
            window_id=target.window_id,
            window_rect=window,
            input_window_id=target.input_window_id,
            allow_xpc_panel=target.allow_xpc_panel,
            is_interrupted=is_interrupted,
        )

    def select_text(
        self,
        *,
        destination: InputDestination,
        element_index: int,
        text: str | None = None,
        start: int | None = None,
        end: int | None = None,
        allow_value_change: bool = False,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Select text inside a state-scoped text element via ``AXSelectedTextRange``."""
        is_interrupted = self._display_guard(destination, is_interrupted)
        if type(element_index) is not int or element_index < 0:
            msg = "element_index must be a nonnegative integer."
            raise DesktopProviderError(msg)
        if text is not None and len(text) > 2000:
            msg = "text must not exceed 2000 characters."
            raise DesktopProviderError(msg)
        self._accessibility.select_text(
            destination.app_id,
            destination.state_id,
            element_index,
            text=text,
            start=start,
            end=end,
            allow_value_change=allow_value_change,
            is_interrupted=is_interrupted,
        )

    @staticmethod
    def _paste_recipient(target: KeyboardTarget) -> KeyboardTarget:
        if target.process_id is None:
            return target
        if target.window is None:
            raise DesktopProviderError(_WINDOW_BINDING_ERROR)
        pid, window_id, _ = _macos_input_target(
            target.process_id,
            target.window,
            expected_window_id=target.window_id,
            input_window_id=target.input_window_id,
            allow_xpc_panel=target.allow_xpc_panel,
        )
        return replace(target.for_recipient(pid, window_id=window_id), process_id=pid, input_window_id=window_id)

    def _guard_paste_target(
        self,
        target: KeyboardTarget,
        process_id: int | None,
        keys: tuple[str, ...] = _PASTE_KEYS,
    ) -> KeyboardTarget:
        if keys != _PASTE_KEYS:
            return target

        def guard() -> None:
            target.guard()
            self._check_macos_keyboard_safety(background_pid=process_id)

        return replace(target, guard=guard, preflight_guard=target.preflight_guard or target.guard)

    def _paste_callback(
        self,
        *,
        destination: InputDestination,
        target: KeyboardTarget,
        is_xpc_panel: bool,
    ) -> Callable[[Callable[[], None]], None]:
        process_id = target.process_id
        target = self._guard_paste_target(target, process_id)

        def send_paste(check_clipboard: Callable[[], None]) -> None:
            def before_deliver() -> None:
                target()
                check_clipboard()

            if process_id is None:
                macos_input.keypress(_PASTE_KEYS, before_deliver=before_deliver)
            elif not self._accessibility.perform_menu_shortcut(
                destination.app_id,
                destination.state_id,
                _PASTE_KEYS,
                target=replace(target, guard=before_deliver),
                is_xpc_panel=is_xpc_panel,
            ):
                self._check_macos_keyboard_safety(background_pid=process_id)
                macos_input.keypress_background(
                    process_id,
                    target.input_window_id,
                    _PASTE_KEYS,
                    before_focus=target.preflight,
                    on_focus=target.mark_focus_sent,
                    before_deliver=before_deliver,
                )

        return send_paste

    def paste(
        self,
        *,
        destination: InputDestination,
        text: str,
        fmt: str = "text",
        element_index: int | None = None,
        allow_value_change: bool = False,
        is_interrupted: Callable[[], bool] | None = None,
        deadline_monotonic: float | None = None,
    ) -> None:
        """Insert plain text natively where possible, otherwise paste through the saved/restored clipboard."""
        is_interrupted = self._display_guard(destination, is_interrupted)
        _validate_paste_request(text, fmt)
        if element_index is not None and (type(element_index) is not int or element_index < 0):
            msg = "element_index must be a nonnegative integer."
            raise DesktopProviderError(msg)
        if is_interrupted is not None and is_interrupted():
            raise UserInterruptedError(input_sent=False)
        target = (
            self._accessibility.prepare_keyboard(destination)
            if element_index is None
            else self._accessibility.prepare_typing(
                destination.app_id,
                destination.state_id,
                element_index,
                allow_value_change=allow_value_change,
                is_interrupted=is_interrupted,
            )
        )
        target = replace(target, is_interrupted=is_interrupted)
        before: tuple[object, str] | None = None
        read_value: Callable[[object | None], EditorValueSample] | None = None

        def observe(recipient: KeyboardTarget) -> KeyboardTarget:
            nonlocal read_value
            reader = recipient.read_editor_value
            read_value = reader

            def record_before_paste() -> None:
                nonlocal before
                sample = reader(recipient.element_reference) if reader is not None else None
                before = sample if isinstance(sample, tuple) else None
                recipient.guard()  # Sampling can race with focus changes; guard after it.

            return replace(
                recipient,
                guard=record_before_paste,
                preflight_guard=recipient.preflight_guard or recipient.guard,
            )

        recipient = self._paste_recipient(target) if target.allow_xpc_panel else target
        if not (
            fmt == "text"
            and recipient.process_id is not None
            and self._accessibility.paste_selected_text(
                destination.app_id,
                destination.state_id,
                text,
                target=observe(recipient),
                is_interrupted=is_interrupted,
            )
        ):
            before = None  # Observe again at actual clipboard delivery.
            if recipient is target:
                recipient = self._paste_recipient(target)
            # Even background menu paste can fall back to keystrokes after staging the clipboard.
            self._check_macos_keyboard_safety(background_pid=recipient.process_id)
            try:
                macos_paste.paste_with_clipboard(
                    text=text,
                    fmt=fmt,
                    before_paste=target.check_delivery,
                    send_paste=self._paste_callback(
                        destination=destination,
                        target=observe(recipient),
                        is_xpc_panel=recipient.process_id != target.process_id,
                    ),
                )
            except macos_paste.ClipboardChangedError as exc:
                error = AccessibilityActionOutcomeUnknownError if exc.input_sent else AccessibilityError
                raise error(str(exc)) from exc
            except AccessibilityMenuShortcutDisabledError as exc:
                plain_text_hint = (
                    " Try format='text' only if formatting is optional and the target supports native text insertion."
                )
                rich_formats = {"md": ("Markdown", plain_text_hint), "html": ("HTML", plain_text_hint)}
                format_name, hint = rich_formats.get(fmt, ("plain-text", ""))
                msg = (
                    f"The app's Paste menu item is disabled; no {format_name} paste was sent. "
                    "This can happen if the app hasn't been activated yet. "
                    f"If menu paste is needed, ask the user to bring the app to the front and re-observe.{hint}"
                )
                raise AccessibilityError(msg) from exc
        _verify_paste_change(
            before,
            read_value,
            check_observation_access=partial(
                require_app_observation_access,
                destination.app_id,
                self._allowed_app_ids,
                check_screen=True,
            ),
            is_interrupted=is_interrupted,
            deadline_monotonic=deadline_monotonic,
        )

    def keypress(
        self,
        *,
        destination: InputDestination,
        keys: list[str] | None = None,
        symbolic_hotkey: str | None = None,
        element_index: int | None = None,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Keep system shortcuts out of app-local input, including menu and PID routes."""
        is_interrupted = self._display_guard(destination, is_interrupted)
        if symbolic_hotkey is not None:
            self._symbolic_hotkey(destination, symbolic_hotkey, keys, element_index, is_interrupted)
            return
        try:
            normalized = normalize_key_chord(keys or [])
        except ValueError as exc:
            raise DesktopProviderError(str(exc)) from exc
        if is_interrupted is not None and is_interrupted():
            raise UserInterruptedError(input_sent=False)
        if element_index is None:
            target = self._accessibility.prepare_keyboard(destination)
        else:
            if type(element_index) is not int or element_index < 0:
                msg = "element_index must be a nonnegative integer."
                raise DesktopProviderError(msg)
            target = self._accessibility.prepare_element_keypress(
                destination.app_id,
                destination.state_id,
                element_index,
                is_interrupted=is_interrupted,
            )
        if sys.platform == "darwin" and target.process_id is not None:
            if target.window is None:
                raise DesktopProviderError(_WINDOW_BINDING_ERROR)
            target_pid, resolved_window_id, _ = _macos_input_target(
                target.process_id,
                target.window,
                expected_window_id=target.window_id,
                input_window_id=target.input_window_id,
                allow_xpc_panel=target.allow_xpc_panel,
            )
            target = replace(target.for_recipient(target_pid), is_interrupted=is_interrupted)
            target = self._guard_paste_target(target, target_pid, normalized)
            if "command" in normalized and self._accessibility.perform_menu_shortcut(
                destination.app_id,
                destination.state_id,
                normalized,
                target=target,
                is_xpc_panel=target_pid != target.process_id,
            ):
                return
            self._check_macos_keyboard_safety(background_pid=target_pid)
            macos_input.keypress_background(
                target_pid,
                resolved_window_id,
                normalized,
                before_focus=target.preflight,
                on_focus=target.mark_focus_sent,
                before_deliver=target,
            )
            return
        target = replace(target, is_interrupted=is_interrupted)
        if sys.platform == "darwin":
            self._check_macos_keyboard_safety(background_pid=None)
            target = self._guard_paste_target(target, None, normalized)
        input_api = macos_input if sys.platform == "darwin" else self._require_local_input()
        input_api.keypress(normalized, before_deliver=target)

    def _symbolic_hotkey(
        self,
        destination: InputDestination,
        name: str,
        keys: list[str] | None,
        element_index: int | None,
        is_interrupted: Callable[[], bool] | None,
    ) -> None:
        if keys is not None or element_index is not None or not destination.is_screen:
            msg = "Symbolic hotkeys require primary-screen without keys or an element target."
            raise DesktopProviderError(msg)
        if sys.platform != "darwin":
            msg = "Symbolic hotkeys require macOS."
            raise DesktopProviderError(msg)

        def check_scope() -> None:
            if is_interrupted is not None and is_interrupted():
                raise UserInterruptedError(input_sent=False)
            if command_app_scope() != "computer":
                msg = "Symbolic hotkeys require whole-computer control."
                raise DesktopProviderError(msg)

        check_scope()
        target = self._accessibility.prepare_keyboard(destination)
        if target.process_id is not None:
            raise DesktopProviderError(_WINDOW_BINDING_ERROR)
        self._check_macos_keyboard_safety()

        def before_deliver() -> None:
            target()
            require_app_input_access(destination.app_id, input_posted=False)
            check_scope()

        macos_input.trigger_symbolic_hotkey(name, before_deliver=before_deliver)

    def hover(
        self,
        *,
        destination: InputDestination,
        x: int,
        y: int,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Move inside the revalidated allowed window without pressing a button."""
        is_interrupted = self._display_guard(destination, is_interrupted)
        point, target = self._fallback_target(destination, x, y)
        if sys.platform == "darwin":
            if target.process_id is not None:
                bg = self._background_pointer_target(
                    target.process_id,
                    target.state.window,
                    window_id=target.window_id,
                    input_window_id=target.input_window_id,
                    allow_xpc_panel=target.allow_xpc_panel,
                    is_interrupted=is_interrupted,
                )
                macos_input.move_background(
                    bg.pid,
                    *point,
                    window_id=bg.window_id,
                    window_rect=bg.window_rect,
                    check=bg.check,
                )
            else:
                self._check_macos_foreground_pointer_safety()
                macos_input.move(*point, check=_interruptible_pointer_check(is_interrupted), hit_test=self._guard_hud)
        else:
            if is_interrupted is not None and is_interrupted():
                raise UserInterruptedError(input_sent=False)
            self._require_local_input().move(*point)

    def double_click(
        self,
        *,
        destination: InputDestination,
        x: int,
        y: int,
        button: str = "left",
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Perform a bounded double click at one validated app coordinate."""
        is_interrupted = self._display_guard(destination, is_interrupted)
        if button not in {"left", "middle", "right"}:
            msg = "button must be left, middle, or right."
            raise DesktopProviderError(msg)
        point, target = self._fallback_target(destination, x, y)
        self._click_input(*point, button=button, count=2, target=target, is_interrupted=is_interrupted)

    def drag(
        self,
        *,
        destination: InputDestination,
        start_x: int,
        start_y: int,
        end_x: int,
        end_y: int,
        duration_ms: int = 500,
        waypoints: Sequence[tuple[int, int]] = (),
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        """Drag within one observed window and release even if movement fails."""
        _validate_drag_request(duration_ms, waypoints)
        is_interrupted = self._display_guard(destination, is_interrupted)
        if is_interrupted is not None and is_interrupted():
            raise UserInterruptedError(input_sent=False)
        target = self._bound_target(destination)

        def map_point(x: int, y: int) -> tuple[int, int]:
            return normalized_point(target.state.window, x=x, y=y, active_image_rect=target.state.active_image_rect)

        start = map_point(start_x, start_y)
        path = [map_point(x, y) for x, y in waypoints]
        end = map_point(end_x, end_y)

        def before_press() -> AccessibilityCapture:
            check_delivery(is_interrupted, posted=True)
            refreshed = self._bound_target(destination)
            check_delivery(is_interrupted, posted=True)
            return refreshed

        if sys.platform == "darwin":
            if target.process_id is not None:
                bg = self._background_pointer_target(
                    target.process_id,
                    target.state.window,
                    window_id=target.window_id,
                    input_window_id=target.input_window_id,
                    allow_xpc_panel=target.allow_xpc_panel,
                    is_interrupted=is_interrupted,
                )
                macos_input.drag_background(
                    bg.pid,
                    start,
                    end,
                    duration=duration_ms / 1000,
                    waypoints=path,
                    window_id=bg.window_id,
                    window_rect=bg.window_rect,
                    check=bg.check,
                    on_post=bg.mark_posted,
                    before_press=before_press,
                )
            else:
                self._check_macos_foreground_pointer_safety()
                macos_input.drag(
                    start,
                    end,
                    duration=duration_ms / 1000,
                    waypoints=path,
                    check=_interruptible_pointer_check(is_interrupted),
                    hit_test=self._guard_hud,
                    before_press=before_press,
                )
            return
        if is_interrupted is not None and is_interrupted():
            raise UserInterruptedError(input_sent=False)
        self._require_local_input().drag(start, end, duration=duration_ms / 1000, before_press=before_press)

    def _fallback_target(
        self,
        destination: InputDestination,
        x: int,
        y: int,
    ) -> tuple[tuple[int, int], AccessibilityCapture]:
        target = self._bound_target(destination)
        point = normalized_point(target.state.window, x=x, y=y, active_image_rect=target.state.active_image_rect)
        return point, target

    def _pinned_input_target_guard(
        self,
        process_id: int,
        window_rect: DesktopRect,
        *,
        window_id: int | None,
        input_window_id: int | None,
        allow_xpc_panel: bool,
        resolved_target: tuple[int, int, DesktopRect],
        nothing_sent_message: str,
        is_interrupted: Callable[[], bool] | None = None,
        keyboard_target: KeyboardTarget | None = None,
        ax_scroll_sent: bool = False,
    ) -> tuple[Callable[[], None], Callable[[], None]]:
        """Verify the background target window still exists with the same PID/window_id/bounds, ignoring occlusion."""
        pointer_posted = False

        def verify() -> None:
            posted = keyboard_target.input_started if keyboard_target is not None else pointer_posted
            check_delivery(is_interrupted, posted=posted, ax_scroll_sent=ax_scroll_sent)
            cause: DesktopProviderError | None = None
            try:
                current: tuple[int, int, DesktopRect] | None = _macos_input_target(
                    process_id,
                    window_rect,
                    expected_window_id=window_id,
                    input_window_id=input_window_id,
                    allow_xpc_panel=allow_xpc_panel,
                )
            except DesktopProviderError as exc:
                current, cause = None, exc
            if current != resolved_target:
                if not (posted or ax_scroll_sent):
                    raise AccessibilityError(nothing_sent_message) from cause
                msg = "The allowed application window changed; input stopped and its outcome may be partial."
                raise AccessibilityActionOutcomeUnknownError(msg) from cause
            check_delivery(is_interrupted, posted=posted, ax_scroll_sent=ax_scroll_sent)

        def mark_posted() -> None:
            nonlocal pointer_posted
            pointer_posted = True

        return verify, mark_posted

    def _background_pointer_target(
        self,
        process_id: int,
        window_rect: DesktopRect,
        *,
        window_id: int | None = None,
        input_window_id: int | None = None,
        allow_xpc_panel: bool = False,
        is_interrupted: Callable[[], bool] | None = None,
        ax_scroll_sent: bool = False,
    ) -> _BackgroundPointerTarget:
        """Resolve the background pointer target and return a guard pinned to its PID, window ID, and bounds."""
        resolved_target = _macos_input_target(
            process_id,
            window_rect,
            expected_window_id=window_id,
            input_window_id=input_window_id,
            allow_xpc_panel=allow_xpc_panel,
        )
        verify, mark_posted = self._pinned_input_target_guard(
            process_id,
            window_rect,
            window_id=window_id,
            input_window_id=input_window_id,
            allow_xpc_panel=allow_xpc_panel,
            resolved_target=resolved_target,
            nothing_sent_message="The allowed application window changed before any input was sent; nothing was sent.",
            is_interrupted=is_interrupted,
            ax_scroll_sent=ax_scroll_sent,
        )
        return _BackgroundPointerTarget(
            pid=resolved_target[0],
            window_id=resolved_target[1],
            window_rect=resolved_target[2],
            check=lambda _point: verify(),
            mark_posted=mark_posted,
        )

    def _click_input(
        self,
        x: int,
        y: int,
        *,
        button: str,
        count: int,
        target: AccessibilityCapture,
        modifiers: tuple[str, ...] = (),
        is_interrupted: Callable[[], bool] | None = None,
    ) -> None:
        self._click_point(
            x,
            y,
            button=button,
            count=count,
            modifiers=modifiers,
            process_id=target.process_id,
            window_rect=target.state.window,
            window_id=target.window_id,
            input_window_id=target.input_window_id,
            allow_xpc_panel=target.allow_xpc_panel,
            is_interrupted=is_interrupted,
        )

    def _click_point(
        self,
        x: int,
        y: int,
        *,
        button: str,
        count: int,
        process_id: int | None,
        window_rect: DesktopRect,
        window_id: int | None = None,
        modifiers: tuple[str, ...] = (),
        input_window_id: int | None = None,
        allow_xpc_panel: bool = False,
        is_interrupted: Callable[[], bool] | None = None,
        ax_scroll_sent: bool = False,
    ) -> None:
        check = _interruptible_pointer_check(is_interrupted, ax_scroll_sent=ax_scroll_sent)
        if sys.platform == "darwin":
            if process_id is not None:
                bg = self._background_pointer_target(
                    process_id,
                    window_rect,
                    window_id=window_id,
                    input_window_id=input_window_id,
                    allow_xpc_panel=allow_xpc_panel,
                    is_interrupted=is_interrupted,
                    ax_scroll_sent=ax_scroll_sent,
                )
                macos_input.click_background(
                    bg.pid,
                    x,
                    y,
                    button=button,
                    count=count,
                    window_id=bg.window_id,
                    window_rect=bg.window_rect,
                    check=bg.check,
                    on_post=bg.mark_posted,
                    modifiers=modifiers,
                )
                if count > 1 or modifiers:
                    msg = "Background click events were posted to the app, but their effect is unverified."
                    raise BackgroundClickEffectUnverifiedError(msg)
            else:
                self._check_macos_foreground_pointer_safety()
                macos_input.click(
                    x,
                    y,
                    button=button,
                    count=count,
                    check=check,
                    hit_test=self._guard_hud,
                    modifiers=modifiers,
                )
            return
        check_delivery(is_interrupted, ax_scroll_sent=ax_scroll_sent)
        self._require_local_input().click(x, y, button=button, count=count, modifiers=modifiers, check=check)

    def _scroll_input(
        self,
        direction: str,
        clicks: int,
        x: int,
        y: int,
        *,
        process_id: int | None,
        window_rect: DesktopRect,
        unit: Literal["line", "pixel"] = "line",
        window_id: int | None = None,
        input_window_id: int | None = None,
        allow_xpc_panel: bool = False,
        is_interrupted: Callable[[], bool] | None = None,
        ax_scroll_sent: bool = False,
    ) -> None:
        if sys.platform == "darwin":
            if process_id is not None:
                bg = self._background_pointer_target(
                    process_id,
                    window_rect,
                    window_id=window_id,
                    input_window_id=input_window_id,
                    allow_xpc_panel=allow_xpc_panel,
                    is_interrupted=is_interrupted,
                    ax_scroll_sent=ax_scroll_sent,
                )
                macos_input.scroll_background(
                    bg.pid,
                    x,
                    y,
                    clicks=clicks,
                    unit=unit,
                    horizontal=direction in {"left", "right"},
                    window_id=bg.window_id,
                    window_rect=bg.window_rect,
                    check=bg.check,
                    on_post=bg.mark_posted,
                )
            else:
                self._check_macos_foreground_pointer_safety()
                macos_input.scroll(
                    x,
                    y,
                    clicks=clicks,
                    unit=unit,
                    horizontal=direction in {"left", "right"},
                    check=_interruptible_pointer_check(is_interrupted, ax_scroll_sent=ax_scroll_sent),
                    hit_test=self._guard_hud,
                )
            return
        check_delivery(is_interrupted, ax_scroll_sent=ax_scroll_sent)
        self._require_local_input().scroll(x, y, clicks=clicks, horizontal=direction in {"left", "right"})

    def _primary_display_geometry(self) -> tuple[DisplayGeometry, ...]:
        width, height = self._screen_size()
        return (DisplayGeometry("primary", DesktopRect(0, 0, width, height), width, height),)

    def _mapped_display(
        self,
        region: DesktopRect,
        *,
        displays: tuple[DisplayGeometry, ...] | None = None,
        ax_scroll_sent: bool = False,
    ) -> DisplayGeometry:
        try:
            return display_for_region(self._display_geometry() if displays is None else displays, region)
        except DisplayMappingError as exc:
            error = AccessibilityScrollPartialError if ax_scroll_sent else DesktopProviderError
            raise error(str(exc)) from exc

    def _screen_size(self) -> tuple[int, int]:
        try:
            return macos_input.screen_size() if sys.platform == "darwin" else self._require_local_input().screen_size()
        except DisplayMappingError as exc:
            raise DesktopProviderError(str(exc)) from exc


def _validate_region(region: DesktopRect, *, screen_width: int, screen_height: int) -> None:
    if (
        region.x < 0
        or region.y < 0
        or region.width <= 0
        or region.height <= 0
        or region.x + region.width > screen_width
        or region.y + region.height > screen_height
    ):
        msg = f"Capture region is outside the {screen_width}x{screen_height} primary screen."
        raise DesktopProviderError(msg)


def _require_macos_capture_permission() -> None:
    import Quartz  # noqa: PLC0415

    if not Quartz.CGPreflightScreenCaptureAccess():  # ty: ignore[missing-attribute]
        msg = "macOS Screen Recording permission is required for desktop screenshots."
        raise DesktopProviderError(msg)


def _capture_macos_primary_screen_cgimage(
    *,
    before_capture: Callable[[], None] | None = None,
    display_id: int | None = None,
    excluding_window_ids: frozenset[int] = frozenset(),
) -> object:
    """Capture the bound macOS display as a raw ``CGImage``."""
    import Quartz  # noqa: PLC0415

    _require_macos_capture_permission()
    if display_id is None:
        display_id = int(Quartz.CGMainDisplayID())  # ty: ignore[missing-attribute]
    if before_capture is not None:
        before_capture()
    try:
        return macos_capture.capture_display(
            display_id,
            before_capture=before_capture,
            excluding_window_ids=excluding_window_ids,
        )
    except macos_capture.MacOSCaptureError as exc:
        raise DesktopProviderError(str(exc)) from exc


def _capture_macos_primary_screen() -> PillowImage:
    """Capture the primary macOS display without spawning an unbounded child process."""
    return _pillow_image_from_macos_capture(_capture_macos_primary_screen_cgimage())


def _capture_macos_primary_screen_fast(
    region: DesktopRect,
    *,
    screen_width: int,
    screen_height: int,
    max_width: int,
    jpeg_quality: int,
    before_capture: Callable[[], None],
    display_id: int | None,
    excluding_window_ids: frozenset[int],
) -> tuple[macos_imageio.EncodedCapture | None, PillowImage | None]:
    """Use native CoreGraphics crop + ImageIO JPEG fast-path, falling back to Pillow."""
    cg_image = _capture_macos_primary_screen_cgimage(
        before_capture=before_capture,
        display_id=display_id,
        excluding_window_ids=excluding_window_ids,
    )
    target_cg: object | None = cg_image
    needs_crop = not (
        region.x == 0 and region.y == 0 and region.width == screen_width and region.height == screen_height
    )
    if needs_crop:
        import Quartz  # noqa: PLC0415

        get_w = getattr(Quartz, "CGImageGetWidth", None)
        get_h = getattr(Quartz, "CGImageGetHeight", None)
        if callable(get_w) and callable(get_h):
            src_w = int(get_w(cg_image))
            src_h = int(get_h(cg_image))
            left = round(region.x * src_w / screen_width)
            top = round(region.y * src_h / screen_height)
            right = round((region.x + region.width) * src_w / screen_width)
            bottom = round((region.y + region.height) * src_h / screen_height)
            target_cg = macos_imageio.crop_cgimage(cg_image, x=left, y=top, width=right - left, height=bottom - top)
        else:
            target_cg = None
    if target_cg is not None:
        encoded = macos_imageio.encode_cgimage_to_jpeg(target_cg, max_width=max_width, jpeg_quality=jpeg_quality)
        if encoded is not None:
            return encoded, None
    image = _pillow_image_from_macos_capture(cg_image)
    source_width, source_height = image.size
    left = round(region.x * source_width / screen_width)
    top = round(region.y * source_height / screen_height)
    right = round((region.x + region.width) * source_width / screen_width)
    bottom = round((region.y + region.height) * source_height / screen_height)
    return None, image.crop((left, top, right, bottom))


def _capture_macos_window_cgimage(
    process_id: int,
    region: DesktopRect,
    window_id: int | None = None,
    *,
    attached_sheets: tuple[AttachedSheetCapture, ...] = (),
    allow_xpc_panel: bool = False,
    before_capture: Callable[[], None] | None = None,
) -> object:
    """Capture the one Core Graphics window matching the revalidated AX target as a raw ``CGImage``."""
    _require_macos_capture_permission()
    allow_xpc = allow_xpc_panel and window_id is not None
    resolved_window_id = _macos_window_id(
        process_id,
        region,
        expected_window_id=window_id,
        allow_xpc_panel=allow_xpc,
    )
    if before_capture is not None:
        before_capture()
    try:
        cg_image = macos_capture.capture_window(
            resolved_window_id,
            process_id,
            region,
            attached_sheets=attached_sheets,
            allow_xpc_panel=allow_xpc,
            before_capture=before_capture,
        )
    except macos_capture.MacOSCaptureError as exc:
        raise DesktopProviderError(str(exc)) from exc
    if (
        _macos_window_id(
            process_id,
            region,
            expected_window_id=resolved_window_id,
            allow_xpc_panel=allow_xpc,
        )
        != resolved_window_id
    ):
        msg = "The application window changed during capture; request fresh app state."
        raise DesktopProviderError(msg)
    return cg_image


def _capture_macos_window(
    process_id: int,
    region: DesktopRect,
    window_id: int | None = None,
    *,
    attached_sheets: tuple[AttachedSheetCapture, ...] = (),
    allow_xpc_panel: bool = False,
) -> PillowImage:
    """Capture the one Core Graphics window matching the revalidated AX target."""
    cg_image = _capture_macos_window_cgimage(
        process_id,
        region,
        window_id,
        attached_sheets=attached_sheets,
        allow_xpc_panel=allow_xpc_panel,
    )
    return _pillow_image_from_macos_capture(cg_image)


def _capture_macos_window_fast(
    process_id: int,
    region: DesktopRect,
    window_id: int | None = None,
    *,
    attached_sheets: tuple[AttachedSheetCapture, ...] = (),
    allow_xpc_panel: bool = False,
    max_width: int,
    jpeg_quality: int,
    before_capture: Callable[[], None],
) -> tuple[macos_imageio.EncodedCapture | None, PillowImage | None]:
    """Encode a captured macOS window ``CGImage`` directly via ImageIO, falling back to Pillow."""
    cg_image = _capture_macos_window_cgimage(
        process_id,
        region,
        window_id,
        attached_sheets=attached_sheets,
        allow_xpc_panel=allow_xpc_panel,
        before_capture=before_capture,
    )
    encoded = macos_imageio.encode_cgimage_to_jpeg(cg_image, max_width=max_width, jpeg_quality=jpeg_quality)
    if encoded is not None:
        return encoded, None
    return None, _pillow_image_from_macos_capture(cg_image)


def _is_xpc_panel_pid(owner_pid: int) -> bool:
    try:
        import AppKit  # noqa: PLC0415

        running_app = AppKit.NSRunningApplication.runningApplicationWithProcessIdentifier_(owner_pid)  # ty: ignore[missing-attribute]
    except (ImportError, AttributeError):
        return False
    return running_app is not None and running_app.bundleIdentifier() == macos_capture.XPC_PANEL_SERVICE_BUNDLE_ID


def _hud_covers_point(interactive: frozenset[int], point: tuple[int, int]) -> bool:
    import Quartz  # noqa: PLC0415

    api: Any = Quartz
    windows = api.CGWindowListCopyWindowInfo(api.kCGWindowListOptionOnScreenOnly, api.kCGNullWindowID)
    if not isinstance(windows, Sequence) or isinstance(windows, (str, bytes)):
        raise TypeError
    for info in windows:
        number = info[api.kCGWindowNumber]
        if not isinstance(number, int) or isinstance(number, bool) or not 0 < number <= 0xFFFFFFFF:
            raise ValueError
        if number not in interactive:
            continue
        bounds = info[api.kCGWindowBounds]
        values = [bounds[key] for key in ("X", "Y", "Width", "Height")]
        if any(isinstance(n, bool) or not isinstance(n, (int, float)) or not math.isfinite(n) for n in values):
            raise ValueError
        x, y, width, height = values
        if width <= 0 or height <= 0:
            raise ValueError
        if x <= point[0] < x + width and y <= point[1] < y + height:
            return True
    return False


def _macos_window_bounds(quartz: Any, info: Any) -> DesktopRect | None:  # noqa: ANN401
    raw_bounds = info.get(quartz.kCGWindowBounds)
    if raw_bounds is None:
        return None
    converted, bounds = quartz.CGRectMakeWithDictionaryRepresentation(raw_bounds, None)
    if not converted:
        return None
    return DesktopRect(
        round(bounds.origin.x),
        round(bounds.origin.y),
        round(bounds.size.width),
        round(bounds.size.height),
    )


def _match_base_macos_window(
    quartz: Any,  # noqa: ANN401
    window_infos: Sequence[Any],
    process_id: int,
    region: DesktopRect,
    *,
    expected_window_id: int | None = None,
    allow_xpc_panel: bool = False,
) -> tuple[int, int]:
    matches: list[tuple[int, int]] = []
    for info in window_infos:
        window_number = int(info.get(quartz.kCGWindowNumber, -1))
        if expected_window_id is not None and window_number != expected_window_id:
            continue
        owner_pid = int(info.get(quartz.kCGWindowOwnerPID, -1))
        if owner_pid != process_id and not (
            allow_xpc_panel and expected_window_id is not None and _is_xpc_panel_pid(owner_pid)
        ):
            continue
        if expected_window_id is None and int(info.get(quartz.kCGWindowLayer, -1)) != 0:
            continue
        if _macos_window_bounds(quartz, info) == region:
            matches.append((owner_pid, window_number))
    if len(matches) != 1:
        raise DesktopProviderError(_WINDOW_BINDING_ERROR)
    return matches[0]


def _match_input_window(
    quartz: Any,  # noqa: ANN401
    window_infos: Sequence[Any],
    host_process_id: int,
    base_target: tuple[int, int],
    region: DesktopRect,
    input_window_id: int,
    *,
    allow_xpc_panel: bool,
) -> tuple[int, int, DesktopRect]:
    base_owner_pid, base_window_id = base_target
    matches: list[tuple[int, int, DesktopRect]] = []
    for info in window_infos:
        window_number = int(info.get(quartz.kCGWindowNumber, -1))
        if window_number <= 0 or window_number != input_window_id:
            continue
        owner_pid = int(info.get(quartz.kCGWindowOwnerPID, -1))
        if owner_pid == host_process_id:
            matches.append((base_owner_pid, base_window_id, region))
            continue
        if not allow_xpc_panel or not _is_xpc_panel_pid(owner_pid):
            continue
        bounds = _macos_window_bounds(quartz, info)
        if bounds is not None and rect_inside(bounds, region):
            matches.append((owner_pid, window_number, bounds))
    if len(matches) != 1:
        raise DesktopProviderError(_WINDOW_BINDING_ERROR)
    return matches[0]


def _macos_window_snapshot() -> tuple[Any, Sequence[Any]]:
    import Quartz  # noqa: PLC0415

    options = Quartz.kCGWindowListOptionAll | Quartz.kCGWindowListExcludeDesktopElements  # ty: ignore[missing-attribute]
    return Quartz, Quartz.CGWindowListCopyWindowInfo(options, Quartz.kCGNullWindowID) or ()  # ty: ignore[missing-attribute]


def _macos_window_id(
    process_id: int,
    region: DesktopRect,
    *,
    expected_window_id: int | None = None,
    allow_xpc_panel: bool = False,
) -> int:
    """Resolve the exact Core Graphics window across all Spaces without capturing unrelated pixels."""
    quartz, window_infos = _macos_window_snapshot()
    return _match_base_macos_window(
        quartz,
        window_infos,
        process_id,
        region,
        expected_window_id=expected_window_id,
        allow_xpc_panel=allow_xpc_panel,
    )[1]


def _macos_input_target(
    process_id: int,
    region: DesktopRect,
    *,
    expected_window_id: int | None = None,
    input_window_id: int | None = None,
    allow_xpc_panel: bool = False,
) -> tuple[int, int, DesktopRect]:
    """Resolve ``(target_pid, target_window_id, target_window_rect)`` for macOS background input."""
    if not allow_xpc_panel and (input_window_id is None or input_window_id == expected_window_id):
        return process_id, _macos_window_id(process_id, region, expected_window_id=expected_window_id), region
    quartz, window_infos = _macos_window_snapshot()
    base_owner_pid, base_window_id = _match_base_macos_window(
        quartz,
        window_infos,
        process_id,
        region,
        expected_window_id=expected_window_id,
        allow_xpc_panel=allow_xpc_panel,
    )
    if input_window_id is not None and input_window_id != base_window_id:
        return _match_input_window(
            quartz,
            window_infos,
            process_id,
            (base_owner_pid, base_window_id),
            region,
            input_window_id,
            allow_xpc_panel=allow_xpc_panel,
        )
    return base_owner_pid, base_window_id, region


def _pillow_image_from_macos_capture(cg_image: object) -> PillowImage:
    """Decode an in-memory PNG without assuming CGImage byte order or padding."""
    import AppKit  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    bitmap = AppKit.NSBitmapImageRep.alloc().initWithCGImage_(cg_image)  # ty: ignore[missing-attribute]
    if bitmap is None:
        msg = "macOS could not decode the screenshot."
        raise DesktopProviderError(msg)
    content = bitmap.representationUsingType_properties_(AppKit.NSBitmapImageFileTypePNG, {})  # ty: ignore[missing-attribute]
    if content is None:
        msg = "macOS could not encode the screenshot."
        raise DesktopProviderError(msg)
    with Image.open(io.BytesIO(bytes(content))) as image:
        return image.copy()


def _require_typing_delivery_access(
    target: KeyboardTarget,
    app_id: str,
) -> None:
    require_safe_app_access(input_posted=target.input_started)
    require_app_input_access(app_id, input_posted=target.input_started)
    target.check_delivery()


def _interruptible_chunk_guard(
    target: KeyboardTarget,
    *,
    app_id: str,
    guard: Callable[[], None] | None = None,
) -> Callable[[], None]:
    check = target if guard is None else guard

    def checked() -> None:
        require_app_input_access(app_id, input_posted=target.input_started)
        check()
        # Lock state may change during AX or visibility checks, even with no app PID.
        _require_typing_delivery_access(target, app_id)
        target.mark_input_started()

    return checked


def _interruptible_pointer_check(
    is_interrupted: Callable[[], bool] | None,
    *,
    ax_scroll_sent: bool = False,
) -> Callable[[tuple[int, int]], None] | None:
    if is_interrupted is None:
        return None
    posted = False

    def check(_point: tuple[int, int]) -> None:
        nonlocal posted
        check_delivery(is_interrupted, posted=posted, ax_scroll_sent=ax_scroll_sent)
        posted = True

    return check


def _type_macos_unicode(text: str, *, before_chunk: Callable[[], None]) -> None:
    """Post layout-independent Unicode keyboard events to the active macOS app after each focus check."""
    import Quartz  # noqa: PLC0415

    source = create_synthetic_event_source(Quartz)
    for chunk in macos_input.chunk_utf16(text):
        utf16_length = len(chunk.encode("utf-16-le")) // 2
        key_down = Quartz.CGEventCreateKeyboardEvent(source, 0, True)  # ty: ignore[missing-attribute]
        key_up = Quartz.CGEventCreateKeyboardEvent(source, 0, False)  # ty: ignore[missing-attribute]
        if key_down is None or key_up is None:
            msg = "macOS could not create a Unicode keyboard event."
            raise DesktopProviderError(msg)
        tag_macos_synthetic_event(Quartz, key_down)
        tag_macos_synthetic_event(Quartz, key_up)
        Quartz.CGEventKeyboardSetUnicodeString(key_down, utf16_length, chunk)  # ty: ignore[missing-attribute]
        Quartz.CGEventKeyboardSetUnicodeString(key_up, utf16_length, chunk)  # ty: ignore[missing-attribute]
        before_chunk()
        before_input_delivery()
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, key_down)  # ty: ignore[missing-attribute]
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, key_up)  # ty: ignore[missing-attribute]


def normalized_point(
    rect: DesktopRect,
    *,
    x: int,
    y: int,
    active_image_rect: tuple[int, int, int, int] | None = None,
) -> tuple[int, int]:
    """Map inclusive coordinates from the actionable part of the returned image into global points."""
    if type(x) is not int or type(y) is not int or not 0 <= x <= 1000 or not 0 <= y <= 1000:
        msg = "Fallback coordinates must be normalized integers between 0 and 1000."
        raise DesktopProviderError(msg)
    pane = (0, 0, 1000, 1000) if active_image_rect is None else active_image_rect
    if len(pane) != 4 or any(type(v) is not int for v in pane):
        msg = "Invalid display pane; request fresh app state."
        raise DesktopProviderError(msg)
    x0, y0, x1, y1 = pane
    if not (0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000 and min(rect.width, rect.height) > 0):
        msg = "Invalid display mapping; request fresh app state."
        raise DesktopProviderError(msg)
    if not (x0 <= x <= x1 and y0 <= y <= y1):
        msg = "Coordinates target the display thumbnail rail. Request desktop_read with display_id for that display."
        raise DesktopProviderError(msg)
    screen_x = rect.x + round((x - x0) * (rect.width - 1) / (x1 - x0))
    screen_y = rect.y + round((y - y0) * (rect.height - 1) / (y1 - y0))
    return screen_x, screen_y


def _validate_drag_request(duration_ms: int, waypoints: Sequence[tuple[int, int]]) -> None:
    if type(duration_ms) is not int or not 100 <= duration_ms <= 2000:
        msg = "duration_ms must be an integer between 100 and 2000."
        raise DesktopProviderError(msg)
    if len(waypoints) > MAX_DRAG_WAYPOINTS:
        msg = f"A drag supports at most {MAX_DRAG_WAYPOINTS} waypoints."
        raise DesktopProviderError(msg)
    if waypoints and sys.platform != "darwin":
        msg = "Drag waypoints require macOS."
        raise DesktopProviderError(msg)


def _scroll_clicks(direction: str, pages: int | None, *, pixels: int | None = None) -> int:
    if direction not in DESKTOP_SCROLL_DIRECTIONS:
        msg = "direction must be up, down, left, or right."
        raise DesktopProviderError(msg)
    if pixels is not None:
        if pages is not None or type(pixels) is not int or not 1 <= pixels <= MAX_SCROLL_PIXELS:
            msg = f"pixels must be between 1 and {MAX_SCROLL_PIXELS} and cannot be combined with pages."
            raise DesktopProviderError(msg)
        return pixels if direction in {"up", "right"} else -pixels
    if pages is None:
        pages = 1
    if type(pages) is not int or not 1 <= pages <= 10:
        msg = "pages must be between 1 and 10."
        raise DesktopProviderError(msg)
    clicks = pages * 3
    return clicks if direction in {"up", "right"} else -clicks


def _validate_paste_request(text: str, fmt: str) -> None:
    if not text or len(text) > 2000:
        msg = "text must contain between 1 and 2000 characters."
        raise DesktopProviderError(msg)
    if any(unicodedata.category(ch) == "Cc" and ch not in {"\n", "\r", "\t"} for ch in text):
        msg = "paste text must not contain non-whitespace control characters."
        raise DesktopProviderError(msg)
    if fmt not in PASTE_FORMATS:
        msg = "format must be text, md, or html."
        raise DesktopProviderError(msg)
    if sys.platform != "darwin":
        msg = "Rich clipboard paste is currently supported only on macOS."
        raise DesktopProviderError(msg)


def _verify_paste_change(
    before: tuple[object, str] | None,
    read_value: Callable[[object | None], EditorValueSample] | None,
    *,
    check_observation_access: Callable[[], None],
    is_interrupted: Callable[[], bool] | None,
    deadline_monotonic: float | None,
) -> None:
    msg = "Could not verify a change in the target editor after paste; the outcome is unknown."
    if before is None or read_value is None:
        raise AccessibilityActionOutcomeUnknownError(msg)

    timeout = DEFAULT_WAIT_FOR_TIMEOUT_MS / 1000.0
    verify_deadline = time.monotonic() + timeout
    poll_deadline = verify_deadline if deadline_monotonic is None else min(verify_deadline, deadline_monotonic)
    backoff = BoundedBackoff(delays=_PASTE_VERIFY_BACKOFF_SECONDS, budget_seconds=timeout, deadline=verify_deadline)
    # Retry only the read. The deadline bounds polling, not a synchronous AX call already in flight.
    while True:
        check_delivery(is_interrupted, posted=True)
        if time.monotonic() >= poll_deadline:
            break
        try:
            check_observation_access()
            after = read_value(before[0])
            check_delivery(is_interrupted, posted=True)
            check_observation_access()
        except AccessibilityError as exc:
            raise AccessibilityActionOutcomeUnknownError(exc.refusal or msg) from exc
        if after == "focus_changed" or (after is not None and after[0] != before[0]):
            break
        if after is not None and after[1] != before[1]:
            return
        delay = backoff.next_delay(time.monotonic(), hard_deadline=deadline_monotonic)
        if delay is None:
            break
        time.sleep(delay)
    raise AccessibilityActionOutcomeUnknownError(msg)


def _validated_click_count(click_count: int) -> int:
    if type(click_count) is not int or not 1 <= click_count <= 3:
        msg = "click_count must be an integer between 1 and 3."
        raise DesktopProviderError(msg)
    return click_count


def _validated_click_modifiers(modifiers: Sequence[str]) -> tuple[str, ...]:
    try:
        return normalize_click_modifiers(modifiers)
    except ValueError as exc:
        raise DesktopProviderError(str(exc)) from exc


def _rect_center(rect: DesktopRect) -> tuple[int, int]:
    return rect.x + rect.width // 2, rect.y + rect.height // 2


__all__ = [
    "BackgroundClickEffectUnverifiedError",
    "DesktopProvider",
    "DesktopProviderError",
    "LocalDesktopProvider",
    "ScreenCapture",
    "missing_macos_desktop_permissions",
    "normalized_point",
    "request_macos_desktop_permissions",
]
