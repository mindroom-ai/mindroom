"""Exercise display binding, physical takeover and native motion together through the desktop bridge."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

import pytest

from mindroom.desktop import macos_capture, macos_imageio, macos_input, macos_input_monitor
from mindroom.desktop.accessibility import PRIMARY_SCREEN_APP_ID
from mindroom.desktop.displays import compute_overview_layout
from mindroom.desktop.macos_event_source import PhysicalInputConflict
from tests import test_desktop_display_binding as displays
from tests import test_desktop_macos_input_monitor as activity
from tests.desktop_helpers import MEDIA, _command
from tests.test_desktop_os_safety import _event, _handle, _response

if TYPE_CHECKING:
    from mindroom.desktop.protocol import DesktopResponse
    from mindroom.desktop.provider import LocalDesktopProvider

pytestmark = pytest.mark.asyncio
monitored = activity.mac
display_provider = displays.mac


@pytest.fixture
def overview(
    monitored: activity._Mac,
    display_provider: LocalDesktopProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> activity._Mac:
    """Real native AX state store plus the synthetic event tap, clock, and recording HID backend."""
    monitored.bridge.provider = display_provider
    api = monitored.api
    api.CGPreflightScreenCaptureAccess = lambda: True
    api.CGEventSourceSecondsSinceLastEventType = lambda _, kind: 1.1 if kind == 2 else 500
    monkeypatch.setitem(sys.modules, "Quartz", api)
    layout = compute_overview_layout((displays._LEFT, displays._MAIN), "7", 991)
    image = macos_imageio.EncodedCapture(b"synthetic", 991, layout.canvas_height, 991, layout.canvas_height)
    monkeypatch.setattr(macos_capture, "capture_multi_display_overview", Mock(return_value=("composite", layout)))
    monkeypatch.setattr(macos_imageio, "encode_cgimage_to_jpeg", Mock(return_value=image))
    return monitored


async def _act(mac: activity._Mac, action: str, **params: object) -> DesktopResponse:
    read = _command("screenshot", parameters={"app": PRIMARY_SCREEN_APP_ID})
    await _handle(mac.bridge, _event(read))
    response = _response(mac.send)
    assert response.screenshot == MEDIA, response.error
    state = cast("dict[str, object]", response.result["state"])
    assert state["display_id"] == "7"
    control = _command(
        action,
        request_id="control",
        sequence=2,
        parameters={"app": PRIMARY_SCREEN_APP_ID, "state_id": state["state_id"], "observation": "none", **params},
    )
    await _handle(mac.bridge, _event(control))
    return _response(mac.send)


@pytest.mark.parametrize("stop", ["rail", "unplug", "escape", "takeover", "complete"])
async def test_drag_after_yield_uses_only_the_original_pane(
    overview: activity._Mac,
    display_provider: LocalDesktopProvider,
    monkeypatch: pytest.MonkeyPatch,
    stop: str,
) -> None:
    """A nudge can move the pointer to another display, but never the verified path or its release."""
    mac = overview
    edge = round(round(991 * 0.78) * 1000 / 991)
    corner = (-1, -300)

    def during_yield() -> None:
        monkeypatch.setattr(macos_input, "cursor_position", lambda: (100, 100))
        if stop == "unplug":
            display_provider._display_geometry = lambda: (displays._MAIN,)

    def on_post(kind: int) -> None:
        if kind == 6 and mac.posts[-1][1] == corner:
            if stop == "takeover":
                mac.physical()
            if stop == "escape":
                mac.bridge._escape_monitor.handle_event(10, {9: 53}, quartz=mac.api)

    mac.clock.tick = during_yield
    mac.on_post = on_post
    response = await _act(
        mac,
        "drag",
        start_x=0,
        start_y=0,
        waypoints=[{"x": edge, "y": 0}, {"x": edge + (stop == "rail"), "y": 1000}],
        end_x=0,
        end_y=1000,
        duration_ms=100,
    )
    assert mac.changes == [True, False]
    if stop in {"rail", "unplug"}:
        assert not response.ok
        assert not mac.posts
        assert ("thumbnail" if stop == "rail" else "topology") in str(response.error)
        return
    assert mac.posts[:2] == [(5, (-1600, -300)), (1, (-1600, -300))]
    if stop == "complete":
        assert response.result["action_completed"] is True
        assert mac.posts.index((6, corner)) < mac.posts.index((6, (-1, 599)))
        assert mac.posts[-2:] == [(6, (-1600, 599)), (2, (-1600, 599))]
        return
    assert mac.posts[-2:] == [(6, corner), (2, corner)]
    assert response.result["action_outcome"] == "unknown"
    if stop == "takeover":
        assert response.result["error_code"] == "user_takeover"
    else:
        assert response.result["interrupted_by_user"] is True


@pytest.mark.parametrize("batch", [False, True])
async def test_unplug_during_quiet_preserves_first_step_refusal(
    overview: activity._Mac,
    display_provider: LocalDesktopProvider,
    *,
    batch: bool,
) -> None:
    """No display remained bound after yielding, so no click was sent."""
    overview.clock.tick = lambda: setattr(display_provider, "_display_geometry", lambda: (displays._MAIN,))
    if batch:
        response = await _act(overview, "batch", steps=[{"action": "click", "x": 0, "y": 0}])
    else:
        response = await _act(overview, "click", x=0, y=0)
    assert overview.changes == [True, False]
    assert not overview.posts
    assert not response.ok
    assert "topology" in str(response.error)
    assert response.result["action_outcome"] == "not_sent"
    if batch:
        assert response.result["completed_steps"] == 0
        assert response.result["total_steps"] == 1
        assert response.result["failed_step"] == {"index": 0, "action": "click"}


async def test_topology_change_during_creation_blocks_even_the_first_move(
    overview: activity._Mac,
    display_provider: LocalDesktopProvider,
) -> None:
    """The delivery check runs after native event construction, not just before it."""
    create = overview.api.CGEventCreateMouseEvent

    def unplug(*args: object) -> object:
        display_provider._display_geometry = lambda: (displays._MAIN,)
        return create(*args)

    overview.api.CGEventCreateMouseEvent = unplug
    response = await _act(overview, "scroll", x=0, y=0, pixels=51, direction="down")
    assert not overview.posts
    assert not response.ok
    assert "topology" in str(response.error)
    assert response.result["action_outcome"] == "not_sent"


async def test_hotkey_fences_the_base_key_but_releases_the_modifier(
    overview: activity._Mac,
    display_provider: LocalDesktopProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A topology change between two downs must not deliver the shortcut or strand Option."""
    monkeypatch.setattr(macos_input_monitor, "foreground_recipient", lambda _ax: (1, 2, 3))
    prefs = {"64": {"enabled": True, "value": {"type": "standard", "parameters": [32, 49, 0x80000]}}}
    monkeypatch.setitem(sys.modules, "CoreFoundation", SimpleNamespace(CFPreferencesCopyAppValue=lambda *_: prefs))

    def unplug(_kind: int) -> None:
        display_provider._display_geometry = lambda: (displays._MAIN,)

    overview.on_post = unplug
    response = await _act(overview, "keypress", symbolic_hotkey="spotlight")
    assert overview.changes == [True, False]
    assert [kind for kind, _ in overview.posts] == [12, 12]
    assert response.result["action_outcome"] == "unknown"
    assert "topology" in str(response.result["warning"])


@pytest.mark.parametrize("after", [5, 22], ids=["move", "first-chunk"])
@pytest.mark.parametrize("stop", ["shift", "topology"])
async def test_wheel_rechecks_between_move_and_each_chunk_without_a_second_wait(
    overview: activity._Mac,
    display_provider: LocalDesktopProvider,
    monkeypatch: pytest.MonkeyPatch,
    after: int,
    stop: str,
) -> None:
    """A newly held Shift can redirect a wheel event even though ordinary typing need not delay scrolling."""
    mac = overview
    mac.api.CGEventCreateScrollWheelEvent2 = lambda *_: {"kind": 22}
    mac.api.CGEventSetLocation = lambda event, point: event.update(point=point)

    def intervene(kind: int) -> None:
        if kind != after:
            return
        if stop == "topology":
            display_provider._display_geometry = lambda: (displays._MAIN,)
        else:
            mac.physical(12)
            monkeypatch.setattr(
                "mindroom.desktop.macos_input_monitor.detect_physical_input_conflict",
                lambda **_: PhysicalInputConflict(modifiers=("shift",)),
            )

    mac.on_post = intervene
    response = await _act(mac, "scroll", x=0, y=1000, pixels=43, direction="down")
    assert mac.changes == [True, False]
    assert mac.posts == [(kind, (-1600, 599)) for kind in ([5] if after == 5 else [5, 22])]
    assert response.result["action_outcome"] == "unknown"
    if stop == "shift":
        assert response.result["error_code"] == "user_takeover"
    else:
        assert "topology" in str(response.result["warning"])
