"""Bounded, in-memory ScreenCaptureKit screenshots on macOS 14 and later."""

from __future__ import annotations

import asyncio
import math
import platform
import sys
import threading
import time
from concurrent.futures import Future
from typing import TYPE_CHECKING, Any

from mindroom.desktop import macos_skylight
from mindroom.desktop.accessibility import AttachedSheetCapture, DesktopRect
from mindroom.desktop.displays import DisplayCompositeLayout, DisplayGeometry, compute_overview_layout, resolve_display

# Objective-C framework and callback types are synthesized by PyObjC at runtime.
# ruff: noqa: ANN401

if TYPE_CHECKING:
    from collections.abc import Callable

_CAPTURE_TIMEOUT_SECONDS = 5.0
_DIRECT_CAPTURE_CHECK_LOCK = threading.Lock()
XPC_PANEL_SERVICE_BUNDLE_ID = "com.apple.appkit.xpc.openAndSavePanelService"


class MacOSCaptureError(RuntimeError):
    """A screenshot could not preserve its authorized content binding."""


def is_supported_platform() -> bool:
    """Check the OS and version without loading any capture frameworks."""
    if sys.platform != "darwin":
        return False
    major = platform.mac_ver()[0].partition(".")[0]
    return major.isdecimal() and int(major) >= 14


def _frameworks() -> tuple[Any, Any]:
    if not is_supported_platform():
        msg = "Desktop screenshots require macOS 14 or later."
        raise MacOSCaptureError(msg)
    try:
        import objc  # noqa: PLC0415
        import ScreenCaptureKit  # noqa: PLC0415
    except ImportError as exc:
        msg = "ScreenCaptureKit is missing; reinstall MindRoom with the 'desktop' extra."
        raise MacOSCaptureError(msg) from exc
    return ScreenCaptureKit, objc


def _await_result(
    start: Callable[[Callable[..., None]], None],
    deadline: float,
    *,
    discard_result: bool = False,
) -> Any:
    done = threading.Event()
    result: list[tuple[Any, Any]] = []

    def complete(value: Any, error: Any) -> None:
        if discard_result:
            # The OS may retain this callback or invoke it after the deadline.
            value, error = (True if value is not None and error is None else None), None
        result.append((value, error))
        done.set()

    start(complete)
    if not done.wait(max(0.0, deadline - time.monotonic())):
        if discard_result:
            raise TimeoutError
        msg = "macOS screenshot timed out; check Screen Recording permission and retry."
        raise MacOSCaptureError(msg)
    value, error = result[0]
    if error is not None or value is None:
        msg = "macOS screenshot failed; check Screen Recording permission and request fresh app state."
        raise MacOSCaptureError(msg)
    return value


def _content(framework: Any, deadline: float, *, on_screen_only: bool = True, discard_result: bool = False) -> Any:
    return _await_result(
        lambda complete: (
            framework.SCShareableContent.getShareableContentExcludingDesktopWindows_onScreenWindowsOnly_completionHandler_(
                True,
                on_screen_only,
                complete,
            )
        ),
        deadline,
        discard_result=discard_result,
    )


async def check_direct_capture(permissions_ready: Callable[[], bool]) -> None:
    """Query shareable content once without retaining or returning it."""
    deadline = time.monotonic() + _CAPTURE_TIMEOUT_SECONDS
    result: Future[None] = Future()
    finished = threading.Event()

    def run() -> None:
        if not result.set_running_or_notify_cancel():
            return
        if not _DIRECT_CAPTURE_CHECK_LOCK.acquire(blocking=False):
            result.set_exception(MacOSCaptureError("A direct capture check is already running."))
            return
        try:
            try:
                if not permissions_ready():
                    raise PermissionError
                framework, objc = _frameworks()
                with objc.autorelease_pool():
                    if finished.is_set() or time.monotonic() >= deadline:
                        raise TimeoutError
                    _content(framework, deadline, discard_result=True)
            finally:
                _DIRECT_CAPTURE_CHECK_LOCK.release()
        except PermissionError:
            result.set_exception(PermissionError())
        except TimeoutError:
            result.set_exception(TimeoutError())
        except BaseException:
            result.set_exception(MacOSCaptureError("The macOS direct capture check failed."))
        else:
            result.set_result(None)

    # A stalled native call must not be joined on helper exit or accumulate across checks.
    try:
        async with asyncio.timeout(_CAPTURE_TIMEOUT_SECONDS):
            threading.Thread(target=run, name="direct_capture_check", daemon=True).start()
            await asyncio.wrap_future(result)
    finally:
        finished.set()


def _rect(frame: Any) -> DesktopRect:
    return DesktopRect(
        round(frame.origin.x),
        round(frame.origin.y),
        round(frame.size.width),
        round(frame.size.height),
    )


def _is_xpc_panel_application(owning_app: Any) -> bool:
    bundle_id_getter = getattr(owning_app, "bundleIdentifier", None)
    return callable(bundle_id_getter) and bundle_id_getter() == XPC_PANEL_SERVICE_BUNDLE_ID


def _rect_contained(inner: DesktopRect, outer: DesktopRect) -> bool:
    return (
        inner.x >= outer.x
        and inner.y >= outer.y
        and inner.x + inner.width <= outer.x + outer.width
        and inner.y + inner.height <= outer.y + outer.height
    )


def _image(
    framework: Any,
    content_filter: Any,
    deadline: float,
    *,
    window: bool,
    before_capture: Callable[[], None] | None,
    include_child_windows: bool = False,
) -> object:
    import Quartz  # noqa: PLC0415

    scale = float(content_filter.pointPixelScale())
    rect = content_filter.contentRect()
    if not math.isfinite(scale) or not 0 < scale <= 4:
        msg = "ScreenCaptureKit returned an unsupported pixel scale."
        raise MacOSCaptureError(msg)
    width, height = round(rect.size.width * scale), round(rect.size.height * scale)
    if not 0 < width <= 32768 or not 0 < height <= 32768 or width * height > 100_000_000:
        msg = "ScreenCaptureKit returned unsupported capture dimensions."
        raise MacOSCaptureError(msg)
    configuration = framework.SCStreamConfiguration.alloc().init()
    configuration.setWidth_(width)
    configuration.setHeight_(height)
    configuration.setShowsCursor_(False)
    if window:
        configuration.setIgnoreShadowsSingleWindow_(True)
        # This selector was added in 14.2; earlier single-window captures do
        # not opt into child windows.
        if hasattr(configuration, "setIncludeChildWindows_"):
            configuration.setIncludeChildWindows_(include_child_windows)
    if before_capture is not None:
        before_capture()
    if time.monotonic() >= deadline:
        msg = "macOS screenshot timed out before capture; request fresh app state."
        raise MacOSCaptureError(msg)
    image = _await_result(
        lambda complete: framework.SCScreenshotManager.captureImageWithFilter_configuration_completionHandler_(
            content_filter,
            configuration,
            complete,
        ),
        deadline,
    )
    if (
        int(Quartz.CGImageGetWidth(image)) != width  # ty: ignore[missing-attribute]
        or int(Quartz.CGImageGetHeight(image)) != height  # ty: ignore[missing-attribute]
    ):
        msg = "ScreenCaptureKit returned unexpected pixel dimensions; request fresh app state."
        raise MacOSCaptureError(msg)
    return image


def _hw_capture_window(window_id: int, region: DesktopRect, *, before_capture: Callable[[], None] | None) -> object:
    """Capture an off-Space window via SkyLight hardware capture with strict geometry validation."""
    import Quartz  # noqa: PLC0415

    if before_capture is not None:
        before_capture()
    image = macos_skylight.hw_capture_window(window_id)
    if image is None:
        msg = "Off-space window capture is unavailable; move the window onto the active Space and request fresh app state."
        raise MacOSCaptureError(msg)
    width = int(Quartz.CGImageGetWidth(image))  # ty: ignore[missing-attribute]
    height = int(Quartz.CGImageGetHeight(image))  # ty: ignore[missing-attribute]
    if (
        not 0 < width <= 32768
        or not 0 < height <= 32768
        or width * height > 100_000_000
        or region.width <= 0
        or region.height <= 0
    ):
        msg = "Off-space window capture returned unexpected pixel dimensions; request fresh app state."
        raise MacOSCaptureError(msg)
    scale_x = width / region.width
    scale_y = height / region.height
    if (
        not math.isfinite(scale_x)
        or not math.isfinite(scale_y)
        or not 0 < scale_x <= 4
        or not 0 < scale_y <= 4
        or not math.isclose(scale_x, scale_y, rel_tol=0.02)
    ):
        msg = "Off-space window capture returned unexpected pixel dimensions; request fresh app state."
        raise MacOSCaptureError(msg)
    return image


def _matching_window(
    windows: Any,
    window_id: int,
    process_id: int,
    region: DesktopRect,
    *,
    allow_xpc_panel: bool,
) -> Any | None:
    matching = [
        w
        for w in windows
        if int(w.windowID()) == window_id
        and w.owningApplication() is not None
        and (
            int(w.owningApplication().processID()) == process_id
            or (allow_xpc_panel and _is_xpc_panel_application(w.owningApplication()))
        )
        and _rect(w.frame()) == region
    ]
    return matching[0] if len(matching) == 1 else None


def _capture_sc_window(
    framework: Any,
    window: Any,
    region: DesktopRect,
    deadline: float,
    *,
    before_capture: Callable[[], None] | None,
    include_child_windows: bool,
    bounds_error: str,
) -> object:
    if not window.isOnScreen():
        return _hw_capture_window(int(window.windowID()), region, before_capture=before_capture)
    content_filter = framework.SCContentFilter.alloc().initWithDesktopIndependentWindow_(window)
    content_rect = _rect(content_filter.contentRect())
    if content_rect.width != region.width or content_rect.height != region.height:
        raise MacOSCaptureError(bounds_error)
    return _image(
        framework,
        content_filter,
        deadline,
        window=True,
        before_capture=before_capture,
        include_child_windows=include_child_windows,
    )


def _composite_attached_sheets(
    parent_image: object,
    region: DesktopRect,
    sheet_images: list[tuple[DesktopRect, object]],
) -> object:
    import Quartz  # noqa: PLC0415

    pw = int(Quartz.CGImageGetWidth(parent_image))  # ty: ignore[missing-attribute]
    ph = int(Quartz.CGImageGetHeight(parent_image))  # ty: ignore[missing-attribute]
    if pw <= 0 or ph <= 0 or region.width <= 0 or region.height <= 0:
        msg = "ScreenCaptureKit returned unexpected pixel dimensions; request fresh app state."
        raise MacOSCaptureError(msg)
    scale_x, scale_y = pw / region.width, ph / region.height
    bitmap_info = int(Quartz.kCGBitmapByteOrder32Little) | int(Quartz.kCGImageAlphaPremultipliedFirst)  # ty: ignore[missing-attribute]
    color_space = Quartz.CGImageGetColorSpace(parent_image)  # ty: ignore[missing-attribute]
    context = Quartz.CGBitmapContextCreate(None, pw, ph, 8, 0, color_space, bitmap_info) if color_space else None  # ty: ignore[missing-attribute]
    if context is None:
        rgb = Quartz.CGColorSpaceCreateDeviceRGB()  # ty: ignore[missing-attribute]
        context = Quartz.CGBitmapContextCreate(None, pw, ph, 8, 0, rgb, bitmap_info)  # ty: ignore[missing-attribute]
    if context is None:
        msg = "macOS could not create a bitmap context for attached sheet compositing."
        raise MacOSCaptureError(msg)
    Quartz.CGContextDrawImage(context, Quartz.CGRectMake(0, 0, pw, ph), parent_image)  # ty: ignore[missing-attribute]
    for sheet_rect, sheet_image in sheet_images:
        sx = max(0, round((sheet_rect.x - region.x) * scale_x))
        sw, sh = round(sheet_rect.width * scale_x), round(sheet_rect.height * scale_y)
        # CoreGraphics bitmap contexts place (0, 0) at bottom-left while AX/SCWindow rects are top-left.
        sy = max(0, ph - round((sheet_rect.y - region.y) * scale_y) - sh)
        Quartz.CGContextDrawImage(context, Quartz.CGRectMake(sx, sy, sw, sh), sheet_image)  # ty: ignore[missing-attribute]
    composited = Quartz.CGBitmapContextCreateImage(context)  # ty: ignore[missing-attribute]
    if composited is None:
        msg = "macOS could not finalize the composited attached sheet screenshot."
        raise MacOSCaptureError(msg)
    return composited


def capture_window(
    window_id: int,
    process_id: int,
    region: DesktopRect,
    *,
    attached_sheets: tuple[AttachedSheetCapture, ...] = (),
    allow_xpc_panel: bool = False,
    before_capture: Callable[[], None] | None = None,
) -> object:
    """Capture the bound window and verified sheets, running the guard before each pixel request."""
    framework, objc = _frameworks()
    deadline = time.monotonic() + _CAPTURE_TIMEOUT_SECONDS
    with objc.autorelease_pool():
        windows = _content(framework, deadline, on_screen_only=False).windows()
        parent_window = _matching_window(windows, window_id, process_id, region, allow_xpc_panel=allow_xpc_panel)
        if parent_window is None:
            msg = "ScreenCaptureKit could not bind one exact application window; request fresh app state."
            raise MacOSCaptureError(msg)
        contained = tuple(sheet for sheet in attached_sheets if _rect_contained(sheet.rect, region))
        include_children = (
            bool(attached_sheets)
            and len(contained) == len(attached_sheets)
            and any(sheet.window_id is None for sheet in contained)
        )
        parent_image = _capture_sc_window(
            framework,
            parent_window,
            region,
            deadline,
            before_capture=before_capture,
            include_child_windows=include_children,
            bounds_error="ScreenCaptureKit window bounds changed; request fresh app state.",
        )
        sheet_images: list[tuple[DesktopRect, object]] = []
        for sheet in contained:
            if sheet.window_id is None or sheet.window_id == window_id:
                continue
            sheet_window = _matching_window(
                windows,
                sheet.window_id,
                process_id,
                sheet.rect,
                allow_xpc_panel=allow_xpc_panel,
            )
            if sheet_window is None:
                msg = "ScreenCaptureKit could not bind one exact attached sheet window; request fresh app state."
                raise MacOSCaptureError(msg)
            sheet_image = _capture_sc_window(
                framework,
                sheet_window,
                sheet.rect,
                deadline,
                before_capture=before_capture,
                include_child_windows=False,
                bounds_error="ScreenCaptureKit attached sheet bounds changed; request fresh app state.",
            )
            sheet_images.append((sheet.rect, sheet_image))
        return _composite_attached_sheets(parent_image, region, sheet_images) if sheet_images else parent_image


def _display_filter(framework: Any, content: Any, display_id: int, excluded: frozenset[int]) -> Any:
    matching = [display for display in content.displays() if int(display.displayID()) == display_id]
    if len(matching) != 1:
        msg = "ScreenCaptureKit could not bind one exact display."
        raise MacOSCaptureError(msg)
    windows = [window for window in content.windows() if int(window.windowID()) in excluded] if excluded else []
    return framework.SCContentFilter.alloc().initWithDisplay_excludingWindows_(matching[0], windows)


def capture_display(
    display_id: int,
    *,
    excluding_window_ids: frozenset[int] = frozenset(),
    before_capture: Callable[[], None] | None = None,
) -> object:
    """Capture one explicit display, running the guard after preflight and before reading pixels."""
    framework, objc = _frameworks()
    deadline = time.monotonic() + _CAPTURE_TIMEOUT_SECONDS
    with objc.autorelease_pool():
        content_filter = _display_filter(framework, _content(framework, deadline), display_id, excluding_window_ids)
        return _image(framework, content_filter, deadline, window=False, before_capture=before_capture)


# Small bitmap digits keep badges deterministic and avoid AppKit fonts or main-thread UI in the worker.
_DIGITS = (
    "010110010010111",
    "111001111100111",
    "111001111001111",
    "101101111001001",
    "111100111001111",
    "111100111101111",
)


def _draw_preview(api: Any, ctx: Any, layout: DisplayCompositeLayout, key: str, image: object, index: int) -> None:
    x, top, w, h = layout.thumbnail_rects_px[key]
    y = layout.canvas_height - top - h
    rect = api.CGRectMake(x, y, w, h)
    api.CGContextDrawImage(ctx, rect, image)
    color = (239, 68, 68) if index == 0 else (100, 116, 139)
    api.CGContextSetRGBStrokeColor(ctx, *(value / 255 for value in color), 1)
    api.CGContextStrokeRectWithWidth(ctx, rect, 3 if index == 0 else 1)
    unit = min(3, h // 6, w // 5)
    api.CGContextSetRGBFillColor(ctx, 0, 0, 0, 0.9)
    api.CGContextFillRect(ctx, api.CGRectMake(x, y + h - 6 * unit, 5 * unit, 6 * unit))
    api.CGContextSetRGBFillColor(ctx, 1, 1, 1, 1)
    for offset, bit in enumerate(_DIGITS[index]):
        if bit == "1":
            px = x + (offset % 3 + 1) * unit
            py = y + h - (offset // 3 + 1.5) * unit
            api.CGContextFillRect(ctx, api.CGRectMake(px, py, unit, unit))


def capture_multi_display_overview(
    displays: tuple[DisplayGeometry, ...],
    active_display_id: str,
    *,
    max_width: int,
    excluding_window_ids: frozenset[int] = frozenset(),
    before_capture: Callable[[], None] | None = None,
) -> tuple[object, DisplayCompositeLayout]:
    """Composite verified displays from one shareable-content snapshot under one capture deadline."""
    import Quartz  # noqa: PLC0415

    layout = compute_overview_layout(displays, active_display_id, max_width)
    width, height = layout.canvas_width, layout.canvas_height
    framework, objc = _frameworks()
    deadline = time.monotonic() + _CAPTURE_TIMEOUT_SECONDS
    api: Any = Quartz
    with objc.autorelease_pool():
        content = _content(framework, deadline)
        filters = {
            key: _display_filter(framework, content, int(key), excluding_window_ids)
            for key in layout.ordered_display_ids
        }
        rgb = api.CGColorSpaceCreateWithName(api.kCGColorSpaceSRGB)
        ctx = api.CGBitmapContextCreate(None, width, height, 8, 0, rgb, api.kCGImageAlphaPremultipliedFirst)
        if ctx is None:
            msg = "macOS could not allocate the display overview."
            raise MacOSCaptureError(msg)
        api.CGContextSetRGBFillColor(ctx, 17 / 255, 24 / 255, 39 / 255, 1)
        api.CGContextFillRect(ctx, api.CGRectMake(0, 0, width, height))
        for index, (key, content_filter) in enumerate(filters.items()):
            display = resolve_display(displays, key)
            bounds = display.bounds
            size = content_filter.contentRect().size
            scale = content_filter.pointPixelScale()
            if (size.width, size.height) != (bounds.width, bounds.height) or not math.isclose(
                scale,
                display.pixel_width / bounds.width,
                rel_tol=0.001,
            ):
                msg = "ScreenCaptureKit display bounds changed; request fresh app state."
                raise MacOSCaptureError(msg)
            with objc.autorelease_pool():
                image = _image(framework, content_filter, deadline, window=False, before_capture=before_capture)
                if index == 0:
                    api.CGContextDrawImage(ctx, api.CGRectMake(*layout.active_rect_px), image)
                _draw_preview(api, ctx, layout, key, image, index)
        composite = api.CGBitmapContextCreateImage(ctx)
        if composite is None:
            msg = "macOS could not finalize the display overview."
            raise MacOSCaptureError(msg)
        return composite, layout


__all__ = [
    "XPC_PANEL_SERVICE_BUNDLE_ID",
    "MacOSCaptureError",
    "capture_display",
    "capture_multi_display_overview",
    "capture_window",
    "check_direct_capture",
    "is_supported_platform",
]
