"""Verified logical display bounds and capture pixel scale."""

from __future__ import annotations

import math
from dataclasses import dataclass

from mindroom.desktop.accessibility import DesktopRect, rect_inside


class DisplayMappingError(RuntimeError):
    """The target cannot be mapped to one verified display."""


@dataclass(frozen=True, slots=True)
class DisplayGeometry:
    """One OS display in global logical coordinates with uniform pixel density."""

    display_id: str
    bounds: DesktopRect
    pixel_width: int
    pixel_height: int

    def __post_init__(self) -> None:
        """Reject malformed or nonuniform transforms before any input."""
        dimensions = (self.bounds.width, self.bounds.height, self.pixel_width, self.pixel_height)
        if any(type(value) is not int or value <= 0 for value in dimensions):
            msg = "Display bounds and scale must have positive integer dimensions."
            raise DisplayMappingError(msg)
        if not math.isclose(
            self.pixel_width / self.bounds.width,
            self.pixel_height / self.bounds.height,
            rel_tol=0.001,
        ):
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
    return tuple(
        DisplayGeometry(
            str(display_id),
            macos_display_bounds(display_id),
            int(Quartz.CGDisplayPixelsWide(display_id)),  # ty: ignore[missing-attribute]
            int(Quartz.CGDisplayPixelsHigh(display_id)),  # ty: ignore[missing-attribute]
        )
        for display_id in identifiers
    )


__all__ = ["DisplayGeometry", "DisplayMappingError", "display_for_region", "macos_display_bounds", "macos_displays"]
