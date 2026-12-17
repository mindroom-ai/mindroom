"""Logical display geometry is independent of capture pixel density."""

import sys
from types import SimpleNamespace

import pytest

from mindroom.desktop import displays
from mindroom.desktop.accessibility import DesktopRect
from mindroom.desktop.displays import DisplayGeometry, DisplayMappingError, display_for_region, macos_displays


def test_negative_origin_retina_display_contains_exact_app_region() -> None:
    """A secondary screen to the left retains negative logical points and 2x scale."""
    secondary = DisplayGeometry("2", DesktopRect(-1920, 0, 1920, 1080), 3840, 2160)
    primary = DisplayGeometry("1", DesktopRect(0, 0, 1512, 982), 3024, 1964)
    selected = display_for_region((primary, secondary), DesktopRect(-1800, 100, 800, 600))
    assert selected.display_id == "2"
    assert selected._scale == 2.0
    assert selected.to_result() == {
        "id": "2",
        "bounds": {"x": -1920, "y": 0, "width": 1920, "height": 1080},
        "scale": 2.0,
    }


@pytest.mark.parametrize("region", [DesktopRect(-10, 20, 100, 100), DesktopRect(1100, 0, 100, 100)])
def test_window_spanning_or_outside_displays_fails_closed(region: DesktopRect) -> None:
    """An unsupported capture mapping cannot silently clip or choose a monitor."""
    displays = (
        DisplayGeometry("left", DesktopRect(-1000, 0, 1000, 800), 1000, 800),
        DisplayGeometry("right", DesktopRect(0, 0, 1000, 800), 2000, 1600),
    )
    with pytest.raises(DisplayMappingError, match="one display"):
        display_for_region(displays, region)


def test_mirrored_geometry_is_ambiguous() -> None:
    """Two displays at the same logical location do not provide exact identity."""
    displays = tuple(DisplayGeometry(name, DesktopRect(0, 0, 1000, 800), 1000, 800) for name in ("a", "b"))
    with pytest.raises(DisplayMappingError, match="one display"):
        display_for_region(displays, DesktopRect(10, 10, 200, 200))


def test_inconsistent_axis_scale_is_rejected() -> None:
    """Nonuniform or unknown transforms cannot be used for input or capture metadata."""
    with pytest.raises(DisplayMappingError, match="scale"):
        DisplayGeometry("bad", DesktopRect(0, 0, 1000, 800), 2000, 800)


@pytest.fixture
def quartz(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Simulate a mixed-density Mac without reading the host's display settings."""
    bounds = {
        1: SimpleNamespace(origin=SimpleNamespace(x=0, y=0), size=SimpleNamespace(width=1000, height=800)),
        2: SimpleNamespace(origin=SimpleNamespace(x=-1920, y=-200), size=SimpleNamespace(width=1920, height=1080)),
    }
    api = SimpleNamespace(
        CGGetActiveDisplayList=lambda _limit, _ids, _count: (0, (1, 2), 2),
        CGDisplayBounds=bounds.__getitem__,
        CGDisplayRotation=lambda _: 0.0,
        CGDisplayCopyDisplayMode=lambda display: display,
        CGDisplayModeGetPixelWidth=lambda display: 1000 if display == 1 else 3840,
        CGDisplayModeGetPixelHeight=lambda display: 800 if display == 1 else 2160,
    )
    monkeypatch.setitem(sys.modules, "Quartz", api)
    return api


def test_macos_display_inventory_uses_global_bounds_and_pixels(quartz: SimpleNamespace) -> None:
    """A half-turn changes the fence even though both logical and pixel dimensions match."""
    inventory = macos_displays()
    assert inventory[1].bounds == DesktopRect(-1920, -200, 1920, 1080)
    assert inventory[1]._scale == 2.0
    quartz.CGDisplayRotation = lambda display: 180.0 if display == 2 else 0.0
    flipped = macos_displays()
    assert flipped[0] == inventory[0]
    assert flipped[1] != inventory[1]
    assert displays.display_topology_id(flipped) != displays.display_topology_id(inventory)


@pytest.mark.parametrize("angle", [False, None, 90.5, float("nan"), 360])
def test_macos_unknown_rotation_is_not_treated_as_upright(quartz: SimpleNamespace, angle: object) -> None:
    """Only exact, known rotations can authorize a mapping."""
    quartz.CGDisplayRotation = lambda _: angle
    with pytest.raises(DisplayMappingError, match="rotation"):
        macos_displays()


def test_macos_missing_rotation_probe_refuses_the_inventory(quartz: SimpleNamespace) -> None:
    """Never substitute a default angle for missing OS information."""
    del quartz.CGDisplayRotation
    with pytest.raises(DisplayMappingError, match="rotation"):
        macos_displays()


@pytest.mark.parametrize(("angle", "height"), [(90, 900), (180, 1000)])
def test_macos_rejects_inconsistent_rotated_pixels(quartz: SimpleNamespace, angle: int, height: int) -> None:
    """Only a quarter-turn can swap axes, and only if it restores a uniform scale."""
    quartz.CGGetActiveDisplayList = lambda *_: (0, (1,), 1)
    quartz.CGDisplayRotation = lambda _: angle
    quartz.CGDisplayModeGetPixelWidth = lambda _: 800
    quartz.CGDisplayModeGetPixelHeight = lambda _: height
    with pytest.raises(DisplayMappingError, match="scale"):
        macos_displays()


def test_macos_rejects_ambiguous_panel_axes(quartz: SimpleNamespace) -> None:
    """Different pixel dimensions can both fit near-square bounds within the scale tolerance."""
    quartz.CGDisplayBounds(1).size.height = 1000
    quartz.CGDisplayRotation = lambda _: 90.0
    quartz.CGDisplayModeGetPixelHeight = lambda display: 1001 if display == 1 else 2160
    with pytest.raises(DisplayMappingError, match="ambiguous"):
        macos_displays()


def test_topology_is_order_independent_but_includes_geometry_scale_and_membership() -> None:
    """Every active screen, not just the current target, participates in the fence."""
    left = DisplayGeometry("2", DesktopRect(-1000, -200, 1000, 800), 1000, 800)
    right = DisplayGeometry("1", DesktopRect(0, 0, 1200, 900), 1200, 900)
    topology = displays.display_topology_id((left, right))
    assert len(topology) == 16
    assert topology == displays.display_topology_id((right, left))
    for changed in (
        (left,),
        (left, DisplayGeometry("1", DesktopRect(1, 0, 1200, 900), 1200, 900)),
        (left, DisplayGeometry("1", right.bounds, 2400, 1800)),
    ):
        assert displays.display_topology_id(changed) != topology
    assert displays.display_containing_point((left, right), (-1000, -200)) == left
    assert displays.display_containing_point((left, right), (0, 0)) == right
    assert displays.display_containing_point((left, right), (0, -1)) is None
    for inventory in ((), (left, left), (left,)):
        with pytest.raises(DisplayMappingError):
            displays.resolve_display(inventory, "1" if len(inventory) != 2 else "2")


@pytest.mark.parametrize("count", [2, 3, 4, 8])
def test_overview_layout_is_bounded_ordered_and_preserves_aspect(count: int) -> None:
    """All previews, even portrait and mixed-density ones, fit to the right of the active pane."""
    inventory = tuple(
        DisplayGeometry(str(i), DesktopRect(i * 1000, 0, 800, 1200), 1600, 2400) for i in reversed(range(count))
    )
    layout = displays.compute_overview_layout(inventory, "1", 999)
    assert layout.truncated_displays == (count > 6)
    assert layout.ordered_display_ids == ("1", "0", *(str(i) for i in range(2, min(count, 6))))
    assert layout.canvas_width == 999
    _, _, main_width, height = layout.active_rect_px
    assert height == layout.canvas_height == round(main_width * 1.5)
    bottom = -8
    for key in layout.ordered_display_ids:
        x, y, w, h = layout.thumbnail_rects_px[key]
        assert main_width + 8 <= x < x + w <= 999
        assert bottom + 8 <= y < y + h <= height
        assert abs(h - w * 1.5) <= 1
        bottom = y + h


def test_rounded_split_and_ambiguous_or_missing_inventory() -> None:
    """The pane endpoint follows the actual integer canvas, not a constant 780."""
    left = DisplayGeometry("left", DesktopRect(-800, 0, 800, 600), 800, 600)
    right = DisplayGeometry("right", DesktopRect(0, 0, 800, 600), 800, 600)
    assert displays.compute_overview_layout((left, right), "left", 321).active_image_rect == (0, 0, 779, 1000)
    overlap = DisplayGeometry("other", DesktopRect(-1, 0, 800, 600), 800, 600)
    assert displays.display_containing_point((left, overlap), (-1, 1)) is None
    for invalid in ((), (left, left), (left, overlap)):
        with pytest.raises(DisplayMappingError):
            displays.display_topology_id(invalid)
