"""ScreenCaptureKit captures only the bound content and terminates stalled callbacks."""

from __future__ import annotations

import platform
import sys
import weakref
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
from PIL import Image

from mindroom.desktop import macos_capture, macos_skylight
from mindroom.desktop.accessibility import (
    PRIMARY_SCREEN_APP_ID,
    AccessibilityError,
    AttachedSheetCapture,
    DesktopRect,
    desktop_app_scope,
    require_app_observation_access,
)
from mindroom.desktop.displays import DisplayGeometry
from mindroom.desktop.provider import _capture_macos_primary_screen_cgimage, _capture_macos_window_cgimage

if TYPE_CHECKING:
    from collections.abc import Callable

REGION = DesktopRect(-1800, 100, 800, 600)


def _frame(region: DesktopRect) -> SimpleNamespace:
    return SimpleNamespace(
        origin=SimpleNamespace(x=region.x, y=region.y),
        size=SimpleNamespace(width=region.width, height=region.height),
    )


@pytest.fixture
def framework(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Replace external Objective-C APIs while preserving their callback signatures."""
    window = SimpleNamespace(
        windowID=lambda: 3,
        owningApplication=lambda: SimpleNamespace(processID=lambda: 42),
        frame=lambda: _frame(REGION),
        isOnScreen=lambda: True,
    )
    display = SimpleNamespace(displayID=lambda: 7)
    content = SimpleNamespace(windows=lambda: [window], displays=lambda: [display])
    config = SimpleNamespace(
        setWidth_=Mock(),
        setHeight_=Mock(),
        setShowsCursor_=Mock(),
        setIgnoreShadowsSingleWindow_=Mock(),
        setIncludeChildWindows_=Mock(),
    )
    filter_object = SimpleNamespace(
        pointPixelScale=lambda: 2.0,
        contentRect=lambda: _frame(REGION),
    )
    filters = SimpleNamespace(
        initWithDesktopIndependentWindow_=Mock(return_value=filter_object),
        initWithDisplay_excludingWindows_=Mock(return_value=filter_object),
    )
    screenshot = Mock(side_effect=lambda _filter, _config, callback: callback("image", None))
    shared = Mock(side_effect=lambda _desktop, _on_screen, callback: callback(content, None))
    api = SimpleNamespace(
        SCShareableContent=SimpleNamespace(
            getShareableContentExcludingDesktopWindows_onScreenWindowsOnly_completionHandler_=shared,
        ),
        SCContentFilter=SimpleNamespace(alloc=lambda: filters),
        SCStreamConfiguration=SimpleNamespace(alloc=lambda: SimpleNamespace(init=lambda: config)),
        SCScreenshotManager=SimpleNamespace(
            captureImageWithFilter_configuration_completionHandler_=screenshot,
        ),
    )
    hw_capture = Mock(side_effect=lambda _: pytest.fail("Unexpected off-Space window capture"))
    monkeypatch.setattr(macos_skylight, "hw_capture_window", hw_capture)
    monkeypatch.setitem(sys.modules, "ScreenCaptureKit", api)
    monkeypatch.setitem(sys.modules, "objc", SimpleNamespace(autorelease_pool=nullcontext))
    monkeypatch.setitem(
        sys.modules,
        "Quartz",
        SimpleNamespace(
            CGImageGetWidth=lambda _image: 1600,
            CGImageGetHeight=lambda _image: 1200,
        ),
    )
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "mac_ver", lambda: ("14.0", ("", "", ""), ""))
    return SimpleNamespace(
        api=api,
        config=config,
        filters=filters,
        filter_object=filter_object,
        screenshot=screenshot,
        hw_capture=hw_capture,
        shared=shared,
        content=content,
        window=window,
        display=display,
    )


@pytest.mark.asyncio
async def test_direct_capture_check_discards_content_without_accessing_metadata_or_capturing(
    framework: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even a retained completion block must not keep the window list alive."""

    class OpaqueContent:
        __slots__ = ("__weakref__",)

    payloads: list[weakref.ReferenceType[OpaqueContent]] = []

    def enumerate_content(_exclude: bool, _on_screen: bool, complete: Callable[[object, None], None]) -> None:
        content = OpaqueContent()
        payloads.append(weakref.ref(content))
        complete(content, None)

    monkeypatch.setitem(
        sys.modules,
        "ScreenCaptureKit",
        SimpleNamespace(SCShareableContent=framework.api.SCShareableContent),
    )
    framework.shared.side_effect = enumerate_content
    assert await macos_capture.check_direct_capture(lambda: True) is None
    assert framework.shared.call_args[0][:2] == (True, True)
    framework.shared.assert_called_once()
    assert [payload() for payload in payloads] == [None]


@pytest.mark.asyncio
async def test_direct_capture_check_times_out_with_no_callback(
    framework: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lost OS reply gives the caller a deadline and doesn't cause a retry."""
    monkeypatch.setattr(macos_capture, "_CAPTURE_TIMEOUT_SECONDS", 0.2)
    framework.shared.side_effect = lambda *_args: None
    with pytest.raises(TimeoutError):
        await macos_capture.check_direct_capture(lambda: True)
    framework.shared.assert_called_once()


def test_window_capture_uses_exact_content_and_retina_size(framework: SimpleNamespace) -> None:
    """Another window cannot be captured by broadening the filter, and off-Space inventory is queried."""
    assert macos_capture.capture_window(3, 42, REGION) == "image"
    assert framework.shared.call_args[0][:2] == (True, False)
    framework.filters.initWithDesktopIndependentWindow_.assert_called_once_with(framework.window)
    framework.filters.initWithDisplay_excludingWindows_.assert_not_called()
    framework.config.setWidth_.assert_called_once_with(1600)
    framework.config.setHeight_.assert_called_once_with(1200)
    framework.config.setShowsCursor_.assert_called_once_with(False)
    framework.config.setIgnoreShadowsSingleWindow_.assert_called_once_with(True)
    framework.config.setIncludeChildWindows_.assert_called_once_with(False)


@pytest.mark.parametrize("target", ["display", "window", "off-space-window"])
def test_capture_stopped_during_shareable_content_discovery_never_acquires_pixels(
    framework: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
) -> None:
    """Use the provider's native path so the test also covers forwarding the live guard."""
    quartz = sys.modules["Quartz"]
    monkeypatch.setattr(quartz, "CGPreflightScreenCaptureAccess", lambda: True, raising=False)
    monkeypatch.setattr(quartz, "CGMainDisplayID", lambda: 7, raising=False)
    monkeypatch.setattr("mindroom.desktop.provider._macos_window_id", lambda *_args, **_kwargs: 3)
    framework.window.isOnScreen = lambda: target != "off-space-window"
    app_id = PRIMARY_SCREEN_APP_ID if target == "display" else "com.example.Editor"
    guard = partial(require_app_observation_access, app_id, frozenset({app_id}))
    stopped = False

    def stop_during_discovery(_exclude: bool, _on_screen: bool, complete: Callable[[object, None], None]) -> None:
        nonlocal stopped
        stopped = True
        complete(framework.content, None)

    framework.shared.side_effect = stop_during_discovery
    capture = (
        _capture_macos_primary_screen_cgimage
        if target == "display"
        else partial(_capture_macos_window_cgimage, 42, REGION, 3)
    )
    with (
        desktop_app_scope(lambda: "stopped" if stopped else "saved_apps"),
        pytest.raises(AccessibilityError, match="Desktop access stopped") as exc,
    ):
        capture(before_capture=guard)

    assert exc.value.refusal is not None
    assert exc.value.refusal.reason == "desktop_stopped"
    framework.shared.assert_called_once()
    framework.screenshot.assert_not_called()
    framework.hw_capture.assert_not_called()


@pytest.mark.parametrize("on_screen", [True, False], ids=["on-screen-sheet", "off-space-sheet"])
def test_scope_rechecked_before_each_attached_sheet_capture(
    framework: SimpleNamespace,
    *,
    on_screen: bool,
) -> None:
    """Completing the parent capture does not authorize another native request for a sheet."""
    sheet_window = SimpleNamespace(**vars(framework.window))
    sheet_window.windowID = lambda: 4
    sheet_window.isOnScreen = lambda: on_screen
    framework.content.windows = lambda: [framework.window, sheet_window]
    stopped = False

    def stop_during_parent_capture(_filter: object, _config: object, complete: Callable[[object, None], None]) -> None:
        nonlocal stopped
        stopped = True
        complete("image", None)

    framework.screenshot.side_effect = stop_during_parent_capture
    app_id = "com.example.Editor"
    with (
        desktop_app_scope(lambda: "stopped" if stopped else "saved_apps"),
        pytest.raises(AccessibilityError, match="Desktop access stopped"),
    ):
        macos_capture.capture_window(
            3,
            42,
            REGION,
            attached_sheets=(AttachedSheetCapture(window_id=4, rect=REGION),),
            before_capture=partial(require_app_observation_access, app_id, frozenset({app_id})),
        )

    framework.screenshot.assert_called_once()
    framework.hw_capture.assert_not_called()


@pytest.mark.parametrize("change", ["pid", "id", "frame", "duplicate"])
def test_changed_window_identity_never_starts_capture(framework: SimpleNamespace, change: str) -> None:
    """The SCWindow must still identify the process and bounds from CG inventory."""
    if change == "pid":
        framework.window.owningApplication = lambda: SimpleNamespace(processID=lambda: 99)
    elif change == "id":
        framework.window.windowID = lambda: 4
    elif change == "frame":
        framework.window.frame = lambda: _frame(DesktopRect(0, 0, 800, 600))
    else:
        framework.content.windows = lambda: [framework.window, framework.window]
    with pytest.raises(macos_capture.MacOSCaptureError, match="window"):
        macos_capture.capture_window(3, 42, REGION)
    framework.screenshot.assert_not_called()
    framework.hw_capture.assert_not_called()


def test_off_space_window_without_hardware_capture_fails_closed(framework: SimpleNamespace) -> None:
    """A hidden window still matches its identity, but cannot use the on-screen capture path."""
    framework.window.isOnScreen = lambda: False
    framework.hw_capture.side_effect = lambda _: None
    with pytest.raises(macos_capture.MacOSCaptureError, match="Off-space window capture is unavailable"):
        macos_capture.capture_window(3, 42, REGION)
    framework.hw_capture.assert_called_once_with(3)
    framework.screenshot.assert_not_called()


@pytest.mark.parametrize("stage", ["shared", "screenshot"])
def test_callback_error_fails_without_fallback(framework: SimpleNamespace, stage: str) -> None:
    """A denied or failed operation cannot produce a successful screenshot."""
    getattr(framework, stage).side_effect = lambda *args: args[-1](None, "permission denied")
    with pytest.raises(macos_capture.MacOSCaptureError, match="Screen Recording"):
        macos_capture.capture_window(3, 42, REGION)


@pytest.mark.parametrize("stage", ["shared", "screenshot"])
def test_missing_callback_has_bounded_wait(
    framework: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
) -> None:
    """An OS callback that never arrives cannot strand the bridge worker."""
    monkeypatch.setattr(macos_capture, "_CAPTURE_TIMEOUT_SECONDS", 0.01)
    getattr(framework, stage).side_effect = lambda *_args: None
    with pytest.raises(macos_capture.MacOSCaptureError, match="timed out"):
        macos_capture.capture_window(3, 42, REGION)


def test_overlay_exclusions_resolve_only_windows_in_the_bound_display_snapshot(
    framework: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Forward an immutable device union through the native capture path, ignoring retired window IDs."""
    quartz = sys.modules["Quartz"]
    monkeypatch.setattr(quartz, "CGPreflightScreenCaptureAccess", lambda: True, raising=False)
    monkeypatch.setattr(quartz, "CGMainDisplayID", lambda: 7, raising=False)
    framework.content.windows = lambda: [framework.window, SimpleNamespace(windowID=lambda: 4)]
    assert _capture_macos_primary_screen_cgimage(excluding_window_ids=frozenset({3, 9})) == "image"
    framework.filters.initWithDisplay_excludingWindows_.assert_called_once_with(framework.display, [framework.window])


def test_primary_display_is_selected_by_id(framework: SimpleNamespace) -> None:
    """Primary display selection cannot fall through to an arbitrary screen."""
    assert macos_capture.capture_display(7) == "image"
    assert framework.shared.call_args[0][:2] == (True, True)
    framework.filters.initWithDisplay_excludingWindows_.assert_called_once_with(framework.display, [])
    with pytest.raises(macos_capture.MacOSCaptureError, match="display"):
        macos_capture.capture_display(8)


@pytest.mark.parametrize("version", ["13.6", "unknown"])
def test_unsupported_macos_is_rejected_before_framework_calls(
    framework: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    version: str,
) -> None:
    """An old or unknown version fails before the framework is used."""
    monkeypatch.setattr(platform, "mac_ver", lambda: (version, ("", "", ""), ""))
    with pytest.raises(macos_capture.MacOSCaptureError, match="macOS 14"):
        macos_capture.capture_window(3, 42, REGION)
    framework.shared.assert_not_called()


@pytest.mark.usefixtures("framework")
def test_missing_framework_has_install_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Incomplete desktop installations fail before accessing content."""
    monkeypatch.setitem(sys.modules, "ScreenCaptureKit", None)
    with pytest.raises(macos_capture.MacOSCaptureError, match="desktop"):
        macos_capture.capture_window(3, 42, REGION)


@pytest.mark.parametrize("size", [(0, 1200), (800, 600), (1600, 1199)])
@pytest.mark.usefixtures("framework")
def test_unexpected_pixel_dimensions_are_rejected(
    monkeypatch: pytest.MonkeyPatch,
    size: tuple[int, int],
) -> None:
    """A scaled or clipped result cannot inherit incorrect logical geometry."""
    monkeypatch.setitem(
        sys.modules,
        "Quartz",
        SimpleNamespace(
            CGImageGetWidth=lambda _image: size[0],
            CGImageGetHeight=lambda _image: size[1],
        ),
    )
    with pytest.raises(macos_capture.MacOSCaptureError, match="dimensions"):
        macos_capture.capture_window(3, 42, REGION)


def test_macos_14_without_child_window_selector(framework: SimpleNamespace) -> None:
    """The macOS 14.0 single-window API works before the 14.2 child-window option."""
    del framework.config.setIncludeChildWindows_
    assert macos_capture.capture_window(3, 42, REGION) == "image"


@pytest.mark.parametrize("scale", [0, float("nan"), float("inf"), 8])
def test_uncertain_pixel_scale_never_starts_capture(framework: SimpleNamespace, scale: float) -> None:
    """Unavailable or unsupported Retina geometry cannot authorize a pixel mapping."""
    framework.filter_object.pointPixelScale = lambda: scale
    with pytest.raises(macos_capture.MacOSCaptureError, match="scale"):
        macos_capture.capture_window(3, 42, REGION)
    framework.screenshot.assert_not_called()


def test_filter_size_change_never_starts_capture(framework: SimpleNamespace) -> None:
    """A window resized between enumeration and filter creation needs a fresh observation."""
    framework.filter_object.contentRect = lambda: _frame(DesktopRect(-1800, 100, 640, 480))
    with pytest.raises(macos_capture.MacOSCaptureError, match="bounds changed"):
        macos_capture.capture_window(3, 42, REGION)
    framework.screenshot.assert_not_called()


def test_off_space_window_falls_back_to_hw_capture_and_validates_geometry(
    framework: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An off-Space window uses SLSHWCaptureWindowList without switching Spaces and rejects bad dimensions."""
    framework.window.isOnScreen = lambda: False
    framework.hw_capture.side_effect = lambda _: "hw-image"

    assert macos_capture.capture_window(3, 42, REGION) == "hw-image"
    framework.hw_capture.assert_called_once_with(3)
    framework.screenshot.assert_not_called()

    # Rejects zero, mismatched aspect ratio, and >4x scale on off-Space hardware captures.
    for bad_size in ((0, 1200), (1600, 900), (4000, 3000)):
        monkeypatch.setitem(
            sys.modules,
            "Quartz",
            SimpleNamespace(
                CGImageGetWidth=lambda _image, w=bad_size[0]: w,
                CGImageGetHeight=lambda _image, h=bad_size[1]: h,
            ),
        )
        with pytest.raises(macos_capture.MacOSCaptureError, match="dimensions"):
            macos_capture.capture_window(3, 42, REGION)


def test_window_capture_enables_child_windows_only_when_attached_sheet_fits_parent_bounds(
    framework: SimpleNamespace,
) -> None:
    """Child-window flag is used only as a fallback when contained sheets lack window_id; overhanging sheets never set it."""
    fitted_sheet = AttachedSheetCapture(window_id=None, rect=DesktopRect(-1750, 120, 600, 400))
    assert macos_capture.capture_window(3, 42, REGION, attached_sheets=(fitted_sheet,)) == "image"
    framework.config.setIncludeChildWindows_.assert_called_once_with(True)

    # An overhanging sheet keeps includeChildWindows=False so captured pixels match parent bounds without clipping/scaling.
    framework.config.setIncludeChildWindows_.reset_mock()
    overhanging_sheet = AttachedSheetCapture(window_id=None, rect=DesktopRect(-1820, 100, 850, 620))
    assert macos_capture.capture_window(3, 42, REGION, attached_sheets=(overhanging_sheet,)) == "image"
    framework.config.setIncludeChildWindows_.assert_called_once_with(False)

    framework.filter_object.contentRect = lambda: _frame(DesktopRect(-1800, 100, 820, 620))
    with pytest.raises(macos_capture.MacOSCaptureError, match="bounds changed"):
        macos_capture.capture_window(3, 42, REGION, attached_sheets=(fitted_sheet,))


def test_window_capture_composites_verified_attached_sheets_and_rejects_foreign_owners(
    framework: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verified attached sheet SCWindows are explicitly composited in bottom-left CG coords with strict ownership."""
    sheet_rect = DesktopRect(-1700, 130, 400, 200)
    sheet_window = SimpleNamespace(
        windowID=lambda: 36477,
        owningApplication=lambda: SimpleNamespace(processID=lambda: 42),
        frame=lambda: _frame(sheet_rect),
        isOnScreen=lambda: True,
    )
    framework.content.windows = lambda: [framework.window, sheet_window]

    parent_img = Image.new("RGBA", (1600, 1200), (0, 0, 255, 255))
    sheet_img = Image.new("RGBA", (800, 400), (255, 0, 0, 255))

    def make_filter(win: SimpleNamespace) -> SimpleNamespace:
        return SimpleNamespace(window=win, pointPixelScale=lambda: 2.0, contentRect=win.frame)

    def capture_image(content_filter: SimpleNamespace, _config: object, callback: object) -> None:
        img = sheet_img if content_filter.window is sheet_window else parent_img
        callback(img, None)  # type: ignore[operator]

    framework.filters.initWithDesktopIndependentWindow_.side_effect = make_filter
    framework.screenshot.side_effect = capture_image

    def draw_image(ctx: Image.Image, rect: tuple[int, int, int, int], img: Image.Image) -> None:
        x, y, width, height = rect
        top = ctx.height - y - height
        resized = img if img.size == (width, height) else img.resize((width, height))
        ctx.alpha_composite(resized, dest=(x, top))

    quartz = SimpleNamespace(
        CGImageGetWidth=lambda img: img.width,
        CGImageGetHeight=lambda img: img.height,
        CGImageGetColorSpace=lambda _img: "sRGB",
        CGColorSpaceCreateDeviceRGB=lambda: "DeviceRGB",
        kCGBitmapByteOrder32Little=0x2000,
        kCGImageAlphaPremultipliedFirst=2,
        CGBitmapContextCreate=lambda _data, w, h, _bpc, _bpr, _cs, _info: Image.new("RGBA", (w, h), (0, 0, 0, 0)),
        CGRectMake=lambda x, y, w, h: (int(x), int(y), int(w), int(h)),
        CGContextDrawImage=draw_image,
        CGBitmapContextCreateImage=lambda ctx: ctx.copy(),
    )
    monkeypatch.setitem(sys.modules, "Quartz", quartz)

    sheet = AttachedSheetCapture(window_id=36477, rect=sheet_rect)
    composited = macos_capture.capture_window(3, 42, REGION, attached_sheets=(sheet,))
    assert isinstance(composited, Image.Image)
    assert composited.size == (1600, 1200)
    # Sheet occupies logical x in [100, 500) -> px [200, 1000), logical y in [30, 230) -> px [60, 460).
    assert composited.getpixel((210, 70)) == (255, 0, 0, 255)
    assert composited.getpixel((210, 50)) == (0, 0, 255, 255)
    assert composited.getpixel((210, 470)) == (0, 0, 255, 255)
    assert framework.config.setIncludeChildWindows_.call_args_list[0].args == (False,)

    # Same window_id as parent is skipped without double-capture or compositing.
    same_id_sheet = AttachedSheetCapture(window_id=3, rect=sheet_rect)
    assert macos_capture.capture_window(3, 42, REGION, attached_sheets=(same_id_sheet,)) is parent_img

    # Off-screen sheet falls back to hardware capture and still composites cleanly.
    sheet_window.isOnScreen = lambda: False
    framework.hw_capture.side_effect = lambda _: sheet_img
    offscreen_composited = macos_capture.capture_window(3, 42, REGION, attached_sheets=(sheet,))
    framework.hw_capture.assert_called_once_with(36477)
    assert isinstance(offscreen_composited, Image.Image)
    assert offscreen_composited.getpixel((210, 70)) == (255, 0, 0, 255)

    # XPC panel sheet requires allow_xpc_panel=True; foreign PIDs fail closed.
    sheet_window.isOnScreen = lambda: True
    sheet_window.owningApplication = lambda: SimpleNamespace(
        processID=lambda: 777,
        bundleIdentifier=lambda: macos_capture.XPC_PANEL_SERVICE_BUNDLE_ID,
    )
    with pytest.raises(macos_capture.MacOSCaptureError, match="attached sheet"):
        macos_capture.capture_window(3, 42, REGION, attached_sheets=(sheet,))
    assert isinstance(
        macos_capture.capture_window(3, 42, REGION, attached_sheets=(sheet,), allow_xpc_panel=True),
        Image.Image,
    )

    sheet_window.owningApplication = lambda: SimpleNamespace(
        processID=lambda: 999,
        bundleIdentifier=lambda: "com.evil.ForeignApp",
    )
    with pytest.raises(macos_capture.MacOSCaptureError, match="attached sheet"):
        macos_capture.capture_window(3, 42, REGION, attached_sheets=(sheet,), allow_xpc_panel=True)


def test_xpc_open_and_save_panel_owner_requires_bundle_id_opt_in_and_rejects_foreign_pids(
    framework: SimpleNamespace,
) -> None:
    """Only verified openAndSavePanelService bundleIdentifier windows match allow_xpc_panel=True; spoofed names fail closed."""
    framework.window.owningApplication = lambda: SimpleNamespace(
        processID=lambda: 777,
        bundleIdentifier=lambda: macos_capture.XPC_PANEL_SERVICE_BUNDLE_ID,
    )
    with pytest.raises(macos_capture.MacOSCaptureError, match="exact application window"):
        macos_capture.capture_window(3, 42, REGION)
    assert macos_capture.capture_window(3, 42, REGION, allow_xpc_panel=True) == "image"

    # Spoofed applicationName without matching bundleIdentifier is rejected.
    framework.window.owningApplication = lambda: SimpleNamespace(
        processID=lambda: 888,
        bundleIdentifier=lambda: "com.evil.ForeignApp",
        applicationName=lambda: macos_capture.XPC_PANEL_SERVICE_BUNDLE_ID,
    )
    with pytest.raises(macos_capture.MacOSCaptureError, match="exact application window"):
        macos_capture.capture_window(3, 42, REGION, allow_xpc_panel=True)


def test_display_capture_excludes_only_listed_windows(framework: SimpleNamespace) -> None:
    """Unknown HUD IDs are harmless; the filter receives SCWindow objects, not integers."""
    macos_capture.capture_display(7, excluding_window_ids=frozenset({3, 8}))
    framework.filters.initWithDisplay_excludingWindows_.assert_called_once_with(framework.display, [framework.window])


def test_overview_uses_one_content_query_rechecks_access_and_flips_previews(
    framework: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The large and thumbnail copies use one active image, and each capture has a separate guard."""
    inventory = (
        DisplayGeometry("7", REGION, 1600, 1200),
        DisplayGeometry("9", DesktopRect(0, 0, 800, 600), 1600, 1200),
    )
    with pytest.raises(macos_capture.MacOSCaptureError, match="exact display"):
        macos_capture.capture_multi_display_overview(inventory, "7", max_width=800)
    framework.screenshot.assert_not_called()
    framework.content.displays = lambda: [framework.display, SimpleNamespace(displayID=lambda: 9)]
    framework.shared.reset_mock()
    api = Mock(
        CGImageGetWidth=lambda _: 1600,
        CGImageGetHeight=lambda _: 1200,
        CGRectMake=lambda *args: args,
    )
    monkeypatch.setitem(sys.modules, "Quartz", api)
    guard = Mock()
    image, layout = macos_capture.capture_multi_display_overview(
        inventory,
        "7",
        max_width=800,
        excluding_window_ids=frozenset({3}),
        before_capture=guard,
    )
    assert image is api.CGBitmapContextCreateImage.return_value
    framework.shared.assert_called_once()
    assert framework.screenshot.call_count == guard.call_count == 2
    assert all(
        call.args[1] == [framework.window]
        for call in framework.filters.initWithDisplay_excludingWindows_.call_args_list[-2:]
    )
    large, first, second = [call.args[1] for call in api.CGContextDrawImage.call_args_list]
    assert large == layout.active_rect_px
    assert first[1] > second[1]
    assert first[0] >= large[2] + 8
    framework.screenshot.reset_mock()
    with pytest.raises(AccessibilityError, match="revoked"):
        macos_capture.capture_multi_display_overview(
            inventory,
            "7",
            max_width=800,
            before_capture=Mock(side_effect=[None, AccessibilityError("revoked")]),
        )
    framework.screenshot.assert_called_once()
