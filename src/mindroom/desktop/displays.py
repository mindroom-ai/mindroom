"""Verified logical display bounds and capture pixel scale."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

from mindroom.desktop.accessibility import DesktopRect, rect_inside


class DisplayMappingError(RuntimeError):
    """The target cannot be mapped to one verified display."""


def _uniform_scale(bounds: DesktopRect, width: int, height: int) -> bool:
    dimensions = (bounds.width, bounds.height, width, height)
    if any(type(value) is not int or value <= 0 for value in dimensions):
        msg = "Display bounds and scale must have positive integer dimensions."
        raise DisplayMappingError(msg)
    return math.isclose(width / bounds.width, height / bounds.height, rel_tol=0.001)


@dataclass(frozen=True, slots=True)
class DisplayGeometry:
    """Logical bounds and backing pixels in desktop axes, with rotation in degrees."""

    display_id: str
    bounds: DesktopRect
    pixel_width: int
    pixel_height: int
    rotation: float = 0.0

    def __post_init__(self) -> None:
        """Reject malformed or nonuniform transforms before any input."""
        if not self.display_id or type(self.bounds.x) is not int or type(self.bounds.y) is not int:
            msg = "Display identity and logical origin must be unambiguous."
            raise DisplayMappingError(msg)
        if type(self.rotation) not in (int, float) or self.rotation not in (0, 90, 180, 270):
            msg = "Display rotation is unsupported; reconfigure the display before retrying."
            raise DisplayMappingError(msg)
        if not _uniform_scale(self.bounds, self.pixel_width, self.pixel_height):
            msg = "Display scale is inconsistent; reconfigure the display before retrying."
            raise DisplayMappingError(msg)

    @property
    def _scale(self) -> float:
        """Return pixels per global logical point."""
        return self.pixel_width / self.bounds.width

    def to_result(self) -> dict[str, object]:
        """Describe the display without exposing other applications."""
        return {"id": self.display_id, "bounds": self.bounds.to_result(), "scale": self._scale}


def display_for_region(displays: tuple[DisplayGeometry, ...], region: DesktopRect) -> DisplayGeometry:
    """Require the whole target to lie on one unambiguous display."""
    matches = [display for display in displays if rect_inside(region, display.bounds)]
    intersecting = [display for display in displays if _intersects(display.bounds, region)]
    if len(matches) != 1 or len(intersecting) != 1:
        msg = "Place the full application window inside one display and request fresh app state."
        raise DisplayMappingError(msg)
    return matches[0]


def _intersects(first: DesktopRect, second: DesktopRect) -> bool:
    return (
        first.x < second.x + second.width
        and second.x < first.x + first.width
        and first.y < second.y + second.height
        and second.y < first.y + first.height
    )


def display_topology_id(displays: tuple[DisplayGeometry, ...]) -> str:
    """Fingerprint the whole layout, refusing ambiguous identities and overlapping desktop regions."""
    if not displays or len({d.display_id for d in displays}) != len(displays):
        msg = "Active display identities are unavailable or ambiguous; request fresh app state."
        raise DisplayMappingError(msg)
    canonical = []
    for display in sorted(displays, key=lambda d: d.display_id):
        bounds = display.bounds
        display_for_region(displays, bounds)
        canonical.append(
            (
                display.display_id,
                bounds.x,
                bounds.y,
                bounds.width,
                bounds.height,
                display.pixel_width,
                display.pixel_height,
                int(display.rotation),
            ),
        )
    return hashlib.sha256(json.dumps(canonical, separators=(",", ":")).encode()).hexdigest()[:16]


def display_containing_point(
    displays: tuple[DisplayGeometry, ...],
    point: tuple[int, int],
) -> DisplayGeometry | None:
    """Map a global point to exactly one display; never guess in a gap or overlap."""
    pixel = DesktopRect(*point, 1, 1)
    matches = [display for display in displays if rect_inside(pixel, display.bounds)]
    return matches[0] if len(matches) == 1 else None


def resolve_display(displays: tuple[DisplayGeometry, ...], display_id: str) -> DisplayGeometry:
    """Resolve a selected display without falling back to another screen."""
    matches = [display for display in displays if display.display_id == display_id]
    if len(matches) != 1:
        msg = f"Display {display_id!r} is no longer available; request fresh app state."
        raise DisplayMappingError(msg)
    return matches[0]


@dataclass(frozen=True, slots=True)
class DisplayCompositeLayout:
    """One top-left-origin image layout shared by observation, composition and input."""

    active_display_id: str
    canvas_width: int
    canvas_height: int
    active_rect_px: tuple[int, int, int, int]
    thumbnail_rects_px: dict[str, tuple[int, int, int, int]]
    truncated_displays: bool

    @property
    def ordered_display_ids(self) -> tuple[str, ...]:
        """Return display IDs in badge order, starting with the actionable pane."""
        return tuple(self.thumbnail_rects_px)

    @property
    def active_image_rect(self) -> tuple[int, int, int, int]:
        """Inclusive normalized image endpoints, derived from the actual integer pixel split."""
        return (0, 0, round(self.active_rect_px[2] * 1000 / self.canvas_width), 1000)


def compute_overview_layout(
    displays: tuple[DisplayGeometry, ...],
    active_display_id: str,
    max_width: int,
) -> DisplayCompositeLayout:
    """Lay out one large pane and up to six letterboxed previews in deterministic spatial order."""
    display_topology_id(displays)
    active = resolve_display(displays, active_display_id)
    others = sorted((d for d in displays if d != active), key=lambda d: (d.bounds.x, d.bounds.y, d.display_id))
    ordered = [active, *others[:5]]
    width = min(max_width, active.pixel_width)
    main_width = round(width * 0.78)
    height = round(main_width * active.bounds.height / active.bounds.width)
    gap = 8
    rail_width = width - main_width - gap
    slot = (height + gap) // len(ordered) - gap
    if len(ordered) < 2 or width > 3840 or height > 16384 or min(rail_width, slot) < 8:
        msg = "Cannot fit display previews; request one display_id instead."
        raise DisplayMappingError(msg)
    previews = {}
    for index, display in enumerate(ordered):
        bounds = display.bounds
        scale = min(rail_width / bounds.width, slot / bounds.height)
        w, h = round(bounds.width * scale), round(bounds.height * scale)
        if min(w, h) < 6:
            msg = "Display preview is too small; request one display_id instead."
            raise DisplayMappingError(msg)
        x = main_width + gap + (rail_width - w) // 2
        y = index * (slot + gap) + (slot - h) // 2
        previews[display.display_id] = (x, y, w, h)
    return DisplayCompositeLayout(
        active_display_id,
        width,
        height,
        (0, 0, main_width, height),
        previews,
        len(others) > 5,
    )


def macos_display_bounds(display_id: int) -> DesktopRect:
    """Read integral Quartz display bounds in global logical points."""
    from Quartz import CGDisplayBounds  # noqa: PLC0415  # ty: ignore[missing-module-member]

    bounds = CGDisplayBounds(display_id)
    values = (bounds.origin.x, bounds.origin.y, bounds.size.width, bounds.size.height)
    if any(not math.isfinite(value) or value != round(value) for value in values) or min(values[2:]) <= 0:
        msg = "macOS display mapping has uncertain logical bounds."
        raise DisplayMappingError(msg)
    return DesktopRect(*(round(value) for value in values))


def macos_displays() -> tuple[DisplayGeometry, ...]:
    """Read the active Quartz display topology without guessing unavailable geometry."""
    import Quartz  # noqa: PLC0415

    error, identifiers, count = Quartz.CGGetActiveDisplayList(32, None, None)  # ty: ignore[missing-attribute]
    if error or not identifiers or count != len(identifiers) or count >= 32:
        msg = "macOS display mapping is unavailable; reconnect displays and request fresh app state."
        raise DisplayMappingError(msg)
    displays = []
    for display_id in identifiers:
        bounds = macos_display_bounds(display_id)
        # CGDisplayPixelsWide/High can report point dimensions on Retina. The active mode exposes backing pixels.
        mode = Quartz.CGDisplayCopyDisplayMode(display_id)  # ty: ignore[missing-attribute]
        if mode is None:
            msg = "macOS display mode is unavailable; request fresh app state."
            raise DisplayMappingError(msg)
        width = Quartz.CGDisplayModeGetPixelWidth(mode)  # ty: ignore[missing-attribute]
        height = Quartz.CGDisplayModeGetPixelHeight(mode)  # ty: ignore[missing-attribute]
        try:
            rotation = Quartz.CGDisplayRotation(display_id)  # ty: ignore[missing-attribute]
        except Exception as exc:
            msg = "macOS display rotation is unavailable; request fresh app state."
            raise DisplayMappingError(msg) from exc
        # Quartz bounds already follow desktop axes. Only the mode may still use panel axes.
        if rotation in (90, 270) and width != height and _uniform_scale(bounds, height, width):
            if _uniform_scale(bounds, width, height):
                msg = "Rotated display pixel axes are ambiguous; request fresh app state."
                raise DisplayMappingError(msg)
            width, height = height, width
        displays.append(DisplayGeometry(str(display_id), bounds, width, height, rotation))
    return tuple(displays)


__all__ = [
    "DisplayCompositeLayout",
    "DisplayGeometry",
    "DisplayMappingError",
    "compute_overview_layout",
    "display_containing_point",
    "display_for_region",
    "display_topology_id",
    "macos_display_bounds",
    "macos_displays",
    "resolve_display",
]
