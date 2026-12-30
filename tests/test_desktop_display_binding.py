"""Synthetic multi-display Mac: bind native AX, encrypted receipts and each effect to one image."""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest
from nio import AuthenticatedDevice, AuthenticatedToDeviceEvent

from mindroom.desktop import macos_capture, macos_imageio, macos_input, macos_skylight
from mindroom.desktop.accessibility import (
    PRIMARY_SCREEN_APP_ID,
    AccessibilityActionOutcomeUnknownError,
    AccessibilityState,
    DesktopRect,
    InputDestination,
    desktop_app_scope,
)
from mindroom.desktop.bridge import DesktopBridge, DesktopBridgePolicy
from mindroom.desktop.displays import DisplayGeometry, compute_overview_layout, macos_displays
from mindroom.desktop.macos_input_monitor import PhysicalInputMonitor
from mindroom.desktop.observations import DesktopObservations
from mindroom.desktop.os_safety import DesktopGUIError, EscapeInterruptMonitor
from mindroom.desktop.protocol import DESKTOP_COMMAND_EVENT_TYPE, DesktopProtocolError, DesktopResponse
from mindroom.desktop.provider import DesktopProviderError, LocalDesktopProvider, normalized_point
from mindroom.matrix.device_identity import PinnedMatrixDevice
from tests.desktop_helpers import ALICE, MEDIA, NOW_SECONDS, _command, virtual_ax_clock
from tests.test_desktop_accessibility import _fake_mac_backend
from tests.test_desktop_macos_capture import _frame

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator

    type ScreenBridge = tuple[DesktopBridge, Callable[..., Awaitable[DesktopResponse]], Mock, Mock]

_MAIN = DisplayGeometry("1", DesktopRect(0, 0, 1200, 900), 1200, 900)
_LEFT = DisplayGeometry("7", DesktopRect(-1600, -300, 1600, 900), 3200, 1800)
_SCREEN = PRIMARY_SCREEN_APP_ID


@pytest.fixture
def mac(monkeypatch: pytest.MonkeyPatch) -> LocalDesktopProvider:
    """Exercise the native state store without touching the host's AX, HID, or capture stack."""
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "AppKit", SimpleNamespace(NSWorkspace=SimpleNamespace(sharedWorkspace=object)))
    monkeypatch.setitem(sys.modules, "ApplicationServices", SimpleNamespace(AXIsProcessTrusted=lambda: True))
    monkeypatch.setitem(sys.modules, "Quartz", SimpleNamespace(CGPreflightScreenCaptureAccess=lambda: True))
    monkeypatch.setitem(sys.modules, "ScreenCaptureKit", None)
    monkeypatch.setattr("mindroom.desktop.os_safety.is_macos_screen_locked", lambda: False)
    monkeypatch.setattr("mindroom.desktop.os_safety.find_visible_protected_security_app", lambda: None)
    monkeypatch.setattr("mindroom.desktop.provider.detect_physical_input_conflict", lambda **_: None)
    monkeypatch.setattr(macos_input, "screen_size", lambda: (1200, 900))
    monkeypatch.setattr(macos_input, "cursor_position", lambda: (-150, -100))
    provider = LocalDesktopProvider(allowed_app_ids=frozenset({_SCREEN}), max_screenshot_width=991)
    provider._display_geometry = lambda: (_LEFT, _MAIN)
    return provider


def _destination(state: AccessibilityState) -> InputDestination:
    observations = DesktopObservations()
    observations.remember(state, _command(parameters={"app": state.app_id}), screenshot_captured=True)
    result = observations.input_destination(state.state_id)
    assert result is not None
    return result


def test_primary_grants_never_follow_the_cursor_or_allow_explicit_ids(mac: LocalDesktopProvider) -> None:
    """A saved primary-screen target stays at the main display, independent of inventory order."""
    state = mac.get_app_state(_SCREEN)
    assert state.window == _MAIN.bounds
    assert state.display_id == "1"
    assert state.active_image_rect is None
    for display_id in ("7", "1"):
        with pytest.raises(DesktopProviderError, match="computer"):
            mac.get_app_state(_SCREEN, display_id=display_id)
    with desktop_app_scope(lambda: "computer"), pytest.raises(DesktopProviderError, match="available"):
        mac.get_app_state(_SCREEN, display_id="absent")


@pytest.mark.parametrize("cursor", [(3000, 3000), None])
def test_overview_cursor_failure_uses_verified_primary(
    mac: LocalDesktopProvider,
    monkeypatch: pytest.MonkeyPatch,
    cursor: tuple[int, int] | None,
) -> None:
    """Gaps and failed cursor reads cannot select an arbitrary first display."""
    probe = Mock(return_value=cursor, side_effect=DesktopGUIError("no cursor") if cursor is None else None)
    monkeypatch.setattr(macos_input, "cursor_position", probe)
    with desktop_app_scope(lambda: "computer"):
        assert mac.get_app_state(_SCREEN).display_id == "1"
        assert mac.get_app_state(_SCREEN, display_id="7").display_id == "7"
    probe.assert_called_once_with()


def test_overview_uses_observed_pane_even_after_cursor_moves(
    mac: LocalDesktopProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Native state, screenshots, annotation and pointer actions all use the exact rounded pane."""
    click = Mock()
    monkeypatch.setattr(macos_input, "click", click)
    layout = compute_overview_layout((_MAIN, _LEFT), "7", 991)
    overview = Mock(return_value=("composite", layout))
    monkeypatch.setattr(macos_capture, "capture_multi_display_overview", overview)
    encoded = macos_imageio.EncodedCapture(b"synthetic", 991, layout.canvas_height, 991, layout.canvas_height)
    monkeypatch.setattr(macos_imageio, "encode_cgimage_to_jpeg", Mock(return_value=encoded))
    with desktop_app_scope(lambda: "computer"):
        state = mac.get_app_state(_SCREEN)
        destination = _destination(state)
        monkeypatch.setattr(macos_input, "cursor_position", lambda: (100, 100))
        assert state.window == _LEFT.bounds
        assert destination.display_id == "7"
        edge = round(round(991 * 0.78) * 1000 / 991)
        assert state.active_image_rect == destination.active_image_rect == (0, 0, edge, 1000)
        assert mac.annotation_target(destination) == state
        image = mac.screenshot(app_id=_SCREEN, state_id=state.state_id)
        assert image.coordinates is not None
        assert image.coordinates["active_display_id"] == "7"
        assert image.coordinates["active_view_normalized"] == {"x": 0, "y": 0, "width": edge, "height": 1000}
        assert image.coordinates["topology_id"] == destination.topology_id
        assert image.coordinates["displays"][1]["thumbnail_only"] is True
        assert image.coordinates["displays"][1]["primary"] is True
        assert overview.call_args.args[1] == "7"
        assert normalized_point(state.window, x=edge // 2, y=500, active_image_rect=state.active_image_rect) == (
            -800,
            150,
        )
        mac.click(destination=destination, x=edge, y=0, button="left")
        assert click.call_args.args == (-1, -300)
        mac.click(destination=destination, x=0, y=1000, button="left")
        assert click.call_args.args == (-1600, 599)
        for action in (
            lambda: mac.click(destination=destination, x=edge + 1, y=0, button="left"),
            lambda: mac.double_click(destination=destination, x=900, y=0),
            lambda: mac.hover(destination=destination, x=900, y=0),
            lambda: mac.scroll(destination=destination, x=900, y=0, direction="down", pages=1),
            lambda: mac.drag(destination=destination, start_x=0, start_y=0, end_x=900, end_y=0),
            lambda: mac.drag(destination=destination, start_x=900, start_y=0, end_x=0, end_y=0),
        ):
            with pytest.raises(DesktopProviderError, match="display_id"):
                action()
        assert click.call_count == 2
        with pytest.raises(DesktopProviderError):
            mac.annotation_target(replace(destination, active_image_rect=None))


@pytest.mark.parametrize("pixels", [(3200, 1800), (1800, 3200)])
def test_portrait_overview_and_explicit_input_are_bound_to_rotation(
    mac: LocalDesktopProvider,
    monkeypatch: pytest.MonkeyPatch,
    pixels: tuple[int, int],
) -> None:
    """Quartz mode axes can follow the panel or the desktop; input always follows logical points."""
    portrait = DesktopRect(-900, -300, 900, 1600)
    rotations = {1: 0.0, 7: 90.0}
    quartz = SimpleNamespace(
        CGGetActiveDisplayList=lambda *_: (0, (1, 7), 2),
        CGDisplayBounds={1: _frame(_MAIN.bounds), 7: _frame(portrait)}.__getitem__,
        CGDisplayRotation=rotations.__getitem__,
        CGDisplayCopyDisplayMode={1: (1200, 900), 7: pixels}.__getitem__,
        CGDisplayModeGetPixelWidth=lambda mode: mode[0],
        CGDisplayModeGetPixelHeight=lambda mode: mode[1],
    )
    monkeypatch.setitem(sys.modules, "Quartz", quartz)
    mac._display_geometry = macos_displays
    click = Mock()
    monkeypatch.setattr(macos_input, "click", click)
    with desktop_app_scope(lambda: "computer"):
        overview = mac.get_app_state(_SCREEN)
        explicit = mac.get_app_state(_SCREEN, display_id="7")
        assert overview.window == explicit.window == portrait
        assert overview.active_image_rect is not None
        layout = mac.live_layout()
        assert (layout[1].pixel_width, layout[1].pixel_height) == (1800, 3200)
        mac.click(destination=_destination(overview), x=overview.active_image_rect[2], y=1000, button="left")
        assert click.call_args.args == (-1, 1299)
        rotations[7] = 270.0
        with pytest.raises(DesktopProviderError, match="topology"):
            mac.click(destination=_destination(explicit), x=0, y=0, button="left")
        click.assert_called_once()
        assert mac.live_layout() != layout


def test_explicit_capture_preserves_global_points_and_exclusions(
    mac: LocalDesktopProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A negative origin is not a crop of the primary display."""
    capture = Mock(return_value="raw")
    monkeypatch.setattr(macos_capture, "capture_display", capture)
    encoded = macos_imageio.EncodedCapture(b"synthetic", 3200, 1800, 991, 557)
    monkeypatch.setattr(macos_imageio, "encode_cgimage_to_jpeg", Mock(return_value=encoded))
    scroll = Mock()
    monkeypatch.setattr(macos_input, "scroll", scroll)
    mac.set_excluded_window_ids(frozenset({123}))
    with desktop_app_scope(lambda: "computer"):
        state = mac.get_app_state(_SCREEN, display_id="7")
        image = mac.screenshot(app_id=_SCREEN, state_id=state.state_id)
        assert image.content == encoded.content
        assert capture.call_args.args == (7,)
        assert capture.call_args.kwargs["excluding_window_ids"] == frozenset({123})
        assert (image.capture_x, image.capture_y) == (-1600, -300)
        mac.scroll(destination=_destination(state), x=1000, y=1000, direction="down", pages=1)
        assert scroll.call_args.args == (-1, 599)


def test_stale_or_downgraded_destination_never_posts(mac: LocalDesktopProvider) -> None:
    """A retained display binding is not a grant. A change to *another* monitor also fences input."""
    with desktop_app_scope(lambda: "computer"):
        state = mac.get_app_state(_SCREEN, display_id="7")
    destination = _destination(state)
    for scope in ("saved_apps", "computer"):
        if scope == "computer":
            mac._display_geometry = lambda: (_LEFT,)
        with desktop_app_scope(lambda scope=scope: scope):
            for action in (
                lambda: mac.annotation_target(destination),
                lambda: mac.screenshot(app_id=_SCREEN, state_id=state.state_id),
                lambda: mac.click(destination=destination, x=500, y=500, button="left"),
                lambda: mac.drag(destination=destination, start_x=0, start_y=0, end_x=1, end_y=1),
                lambda: mac.keypress(destination=destination, keys=["enter"]),
                lambda: mac.type_text(destination=destination, text="a"),
                lambda: mac.paste(destination=destination, text="a"),
            ):
                with pytest.raises(DesktopGUIError, match=r"computer|display|topology"):
                    action()


@pytest.mark.parametrize("before_down", [True, False])
def test_post_capture_and_mid_drag_topology_checks(
    mac: LocalDesktopProvider,
    monkeypatch: pytest.MonkeyPatch,
    *,
    before_down: bool,
) -> None:
    """Discard captured pixels and interrupt subsequent posts if scaling changes during an operation."""

    def rescale() -> None:
        mac._display_geometry = lambda: (_LEFT, replace(_MAIN, pixel_width=2400, pixel_height=1800))

    def drag(
        *_args: object,
        check: Callable[[tuple[int, int]], None],
        before_press: Callable[[], object],
        **_kwargs: object,
    ) -> None:
        check((-100, -100))
        rescale()
        if before_down:
            before_press()
        check((-90, -90))
        pytest.fail("Second drag event should have been stopped")

    monkeypatch.setattr(macos_input, "drag", drag)
    monkeypatch.setattr(macos_capture, "capture_display", Mock(return_value="raw"))
    encoded = macos_imageio.EncodedCapture(b"synthetic", 3200, 1800, 991, 557)
    monkeypatch.setattr(macos_imageio, "encode_cgimage_to_jpeg", lambda *_args, **_kw: rescale() or encoded)
    with desktop_app_scope(lambda: "computer"):
        state = mac.get_app_state(_SCREEN, display_id="7")
        with pytest.raises(DesktopProviderError, match=r"display|topology"):
            mac.screenshot(app_id=_SCREEN, state_id=state.state_id)
        mac._display_geometry = lambda: (_LEFT, _MAIN)
        with pytest.raises(AccessibilityActionOutcomeUnknownError, match=r"display|topology"):
            mac.drag(destination=_destination(state), start_x=1, start_y=1, end_x=100, end_y=100)


class _ArmedPhysicalInputMonitor(PhysicalInputMonitor):
    """Keep foreground quiet and delivery checks without starting a Quartz tap."""

    @property
    def armed(self) -> bool:
        return self._active

    def start(self) -> bool:
        self._active = True
        return True

    def stop(self, *, wait: bool = False) -> None:
        del wait
        self._active = False


@pytest.fixture
def screen_bridge(mac: LocalDesktopProvider, monkeypatch: pytest.MonkeyPatch) -> Iterator[ScreenBridge]:
    """Drive the real observation and receipt lifecycle with a synthetic transport and display."""
    controller = PinnedMatrixDevice("@cloud:example.org", "CLOUD", "cloud-fingerprint")
    policy = DesktopBridgePolicy(
        controller=controller,
        allowed_requester_ids=frozenset({ALICE}),
        allowed_agent_names=frozenset({"computer"}),
        allowed_app_ids=frozenset({_SCREEN}),
    )
    send = AsyncMock()
    click = Mock()
    capture = Mock(return_value="raw")
    monkeypatch.setattr("mindroom.desktop.bridge.authenticated_sender_matches", lambda *_args: True)
    monkeypatch.setattr("mindroom.desktop.bridge.resolve_pinned_device", AsyncMock())
    monkeypatch.setattr("mindroom.desktop.bridge.missing_macos_desktop_permissions", lambda: ())
    monkeypatch.setattr("mindroom.desktop.bridge.send_encrypted_to_device", send)
    monkeypatch.setattr("mindroom.desktop.bridge.upload_encrypted_media", AsyncMock(return_value=MEDIA))
    monkeypatch.setattr(macos_input, "click", click)
    monkeypatch.setattr("mindroom.desktop.macos_input_monitor.detect_physical_input_conflict", lambda **_: None)
    monkeypatch.setattr(macos_capture, "capture_display", capture)
    encoded = macos_imageio.EncodedCapture(b"synthetic", 3200, 1800, 991, 557)
    monkeypatch.setattr(macos_imageio, "encode_cgimage_to_jpeg", Mock(return_value=encoded))
    clock = virtual_ax_clock(monkeypatch)
    bridge = DesktopBridge(
        object(),
        mac,
        policy,
        clock=lambda: NOW_SECONDS,
        monotonic_clock=clock,
        escape_monitor_factory=lambda callback: _ArmedPhysicalInputMonitor(callback, monotonic_clock=clock),
        display_sleep_assertion=MagicMock(),
    )

    async def run(action: str, sequence: int, **params: object) -> DesktopResponse:
        command = _command(action, request_id=f"r{sequence}", sequence=sequence, parameters=params)
        event = AuthenticatedToDeviceEvent(
            source={"content": command.to_content()},
            sender=controller.user_id,
            type=DESKTOP_COMMAND_EVENT_TYPE,
            authenticated_sender=AuthenticatedDevice(controller.user_id, "CLOUD", "curve", controller.ed25519),
        )
        await bridge.on_to_device_event(event)
        await bridge._execute_pending(shell_starts=False)
        await bridge._deliver_pending()
        return DesktopResponse.from_content(send.await_args.kwargs["content"])

    try:
        yield bridge, run, click, capture
    finally:
        bridge.close()


@pytest.mark.asyncio
async def test_screen_bridge_click_ignores_monotonic_stalls_without_starting_tap_threads(
    screen_bridge: ScreenBridge,
) -> None:
    """A synthetic click keeps its deadline and needs no native tap thread."""
    bridge, run, click, _ = screen_bridge
    monitor = bridge._escape_monitor
    assert bridge.monotonic_clock is monitor._monotonic_clock
    assert bridge.monotonic_clock is not time.monotonic
    bridge.grant_local_control(60)
    initial = await run("get_app_state", 1, app=_SCREEN, observation="tree")
    assert initial.ok, initial.error
    state_id = initial.result["state"]["state_id"]
    now = bridge.monotonic_clock()
    admit = bridge.on_to_device_event
    real_monotonic = time.monotonic
    offset = 0.0

    async def admit_then_stall(event: AuthenticatedToDeviceEvent) -> None:
        nonlocal offset
        await admit(event)
        offset = 10.0
        assert bridge.monotonic_clock() == now

    with (
        patch.object(bridge, "on_to_device_event", admit_then_stall),
        patch.object(time, "monotonic", lambda: real_monotonic() + offset),
        patch.object(
            EscapeInterruptMonitor,
            "_run_tap_loop",
            autospec=True,
            side_effect=EscapeInterruptMonitor._run_tap_loop,
        ) as tap_loop,
        patch.object(threading.Thread, "start", autospec=True, side_effect=threading.Thread.start) as start,
    ):
        response = await run("click", 2, app=_SCREEN, x=500, y=500, state_id=state_id, observation="tree")

    tap_loop.assert_not_called()
    assert "escape-monitor" not in [call.args[0].name for call in start.call_args_list]
    assert response.ok, response.error
    assert "state" in response.result
    click.assert_called_once()


@pytest.mark.asyncio
async def test_implicit_primary_survives_tree_follow_up_and_saved_scope(
    mac: LocalDesktopProvider,
    screen_bridge: ScreenBridge,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A one-display follow-up is still implicit, even with a whole-computer lease."""
    bridge, run, click, capture = screen_bridge
    mac._display_geometry = lambda: (_MAIN,)
    encoded = macos_imageio.EncodedCapture(b"synthetic", 1200, 900, 991, 743)
    monkeypatch.setattr(macos_imageio, "encode_cgimage_to_jpeg", Mock(return_value=encoded))
    bridge.grant_local_control(computer=True)
    initial = await run("get_app_state", 1, app=_SCREEN, observation="tree")
    assert initial.ok, initial.error
    point = {"app": _SCREEN, "x": 500, "y": 500}
    tree = await run("click", 2, **point, state_id=initial.result["state"]["state_id"], observation="tree")
    assert tree.ok, tree.error
    capture.assert_not_called()
    captured = await run("click", 3, **point, state_id=tree.result["state"]["state_id"])
    assert captured.ok, captured.error
    assert captured.screenshot == MEDIA
    assert click.call_count == 2
    bridge.grant_local_control(60)
    receipt = (await run("request_status", 4, request_id="r3")).result["response"]
    assert "screenshot" in receipt
    assert receipt["result"]["state"] == captured.result["state"]


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["click", "batch"])
async def test_scope_upgrade_keeps_the_original_implicit_primary(
    screen_bridge: ScreenBridge,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    """An upgrade cannot move the follow-up to an overview or the display under the cursor."""
    bridge, run, click, capture = screen_bridge
    encoded = macos_imageio.EncodedCapture(b"synthetic", 1200, 900, 991, 743)
    monkeypatch.setattr(macos_imageio, "encode_cgimage_to_jpeg", Mock(return_value=encoded))
    cursor = Mock(return_value=(-150, -100))
    monkeypatch.setattr(macos_input, "cursor_position", cursor)
    initial = await run("get_app_state", 1, app=_SCREEN, observation="tree")
    bridge.grant_local_control(computer=True)
    point = {"x": 1000, "y": 0}
    params = {"steps": [{"action": "click", **point}]} if action == "batch" else point
    result = await run(action, 2, app=_SCREEN, state_id=initial.result["state"]["state_id"], **params)
    assert result.result["action_completed"] is True
    assert result.screenshot == MEDIA
    assert click.call_args.args == (1199, 0)
    assert capture.call_args.args == (1,)
    cursor.assert_not_called()
    bridge.grant_local_control(60)
    receipt = (await run("request_status", 3, request_id="r2")).result["response"]
    assert "screenshot" in receipt
    assert receipt["result"]["state"] == result.result["state"]


@pytest.mark.asyncio
async def test_implicit_follow_up_does_not_switch_to_a_new_display(
    mac: LocalDesktopProvider,
    screen_bridge: ScreenBridge,
) -> None:
    """A topology change after input must not silently retarget the follow-up."""
    bridge, run, click, capture = screen_bridge
    mac._display_geometry = lambda: (_MAIN,)
    bridge.grant_local_control(computer=True)
    initial = await run("get_app_state", 1, app=_SCREEN, observation="tree")
    click.side_effect = lambda *_a, **_kw: setattr(mac, "_display_geometry", lambda: (_LEFT, _MAIN))
    point = {"app": _SCREEN, "x": 5, "y": 10}
    result = await run("click", 2, **point, state_id=initial.result["state"]["state_id"], observation="tree")
    assert result.result["action_completed"] is True
    assert result.result["follow_up_state"] == "failed"
    assert "state" not in result.result
    capture.assert_not_called()


@pytest.mark.asyncio
async def test_display_follow_up_and_receipts_do_not_outlive_computer_access(
    screen_bridge: ScreenBridge,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After contraction, neither direct replay nor request_status can recover the secondary image."""
    bridge, run, click, capture = screen_bridge
    assert not (await run("screenshot", 1, app=_SCREEN, display_id="7")).ok
    capture.assert_not_called()
    bridge.grant_local_control(computer=True)
    response = await run("screenshot", 2, app=_SCREEN, display_id="7")
    assert response.screenshot == MEDIA
    params = {"app": _SCREEN, "state_id": response.result["state"]["state_id"], "x": 1000, "y": 0}
    monkeypatch.setattr(macos_input, "cursor_position", lambda: (100, 100))
    follow_up = await run("click", 3, **params)
    assert click.call_args.args == (-1, -300)
    assert follow_up.screenshot == MEDIA
    assert [call.args for call in capture.call_args_list] == [(7,), (7,)]
    bridge.grant_local_control(60)
    assert not (await run("click", 4, **params)).ok
    click.assert_called_once()
    replay = await run("screenshot", 2, app=_SCREEN, display_id="7")
    assert replay.screenshot is None
    assert "state" not in replay.result
    assert "coordinates" not in replay.result
    receipt = (await run("request_status", 5, request_id="r3")).result["response"]
    assert "screenshot" not in receipt
    assert "state" not in receipt["result"]
    assert receipt["result"]["action_completed"] is True
    bridge.grant_local_control(computer=True)
    upload = AsyncMock(side_effect=lambda *_a, **_kw: bridge.grant_local_control(60) and MEDIA)
    monkeypatch.setattr("mindroom.desktop.bridge.upload_encrypted_media", upload)
    expired = await run("screenshot", 6, app=_SCREEN, display_id="7")
    upload.assert_awaited_once()
    assert expired.screenshot is None
    assert not {"state", "image", "capture", "coordinates"}.intersection(expired.result)


@pytest.mark.parametrize("pane", [(0, 0, 0, 1000), (-1, 0, 500, 1000), (0, 0, 1001, 1000), (0, 10, 500, 2)])
def test_invalid_pane_cannot_be_used_as_a_coordinate_transform(pane: tuple[int, int, int, int]) -> None:
    """Never clamp, silently re-target or divide by zero for malformed geometry."""
    with pytest.raises(DesktopProviderError, match="mapping"):
        normalized_point(_MAIN.bounds, x=0, y=0, active_image_rect=pane)


def test_saved_screen_and_expanded_state_both_revalidate_on_delivery(
    mac: LocalDesktopProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A downgrade after validation but before delivery cannot consume a multi-display binding."""
    computer = True

    def click(x: int, y: int, *, check: Callable[[tuple[int, int]], None], **_kwargs: object) -> None:
        nonlocal computer
        computer = False
        check((x, y))
        pytest.fail("Should never reach mouse-down")

    monkeypatch.setattr(macos_input, "click", click)
    with desktop_app_scope(lambda: "computer" if computer else "saved_apps"):
        state = mac.get_app_state(_SCREEN)
        with pytest.raises(DesktopProviderError, match="computer"):
            mac.click(destination=_destination(state), x=500, y=500, button="left")
        primary = mac.get_app_state(_SCREEN)
        mac._display_geometry = lambda: (_MAIN,)
        with pytest.raises(DesktopProviderError, match="topology"):
            mac.annotation_target(_destination(primary))


@pytest.mark.parametrize("include_elements", [True, False])
def test_app_state_keeps_its_screen_fence_in_both_ax_paths(
    mac: LocalDesktopProvider,
    monkeypatch: pytest.MonkeyPatch,
    *,
    include_elements: bool,
) -> None:
    """Even a window that has not moved cannot reuse a sample from a different topology."""
    backend, _, _ = _fake_mac_backend()
    monkeypatch.setattr("mindroom.desktop.accessibility.macos_skylight.ax_window_id", lambda _win: 77)
    mac._accessibility = backend
    app_id = "com.example.Editor"
    state = mac.get_app_state(app_id, include_elements=include_elements)
    assert state.display_id == "1"
    assert backend.prepare_capture(app_id, state.state_id).state == state
    destination = _destination(state)
    if not include_elements:
        destination = replace(destination, validation="same_window")
    assert mac.annotation_target(destination).topology_id == state.topology_id
    mac._display_geometry = lambda: (_MAIN,)
    with pytest.raises(DesktopProviderError, match="topology"):
        mac.click_element(destination=destination, element_index=0)
    with pytest.raises(DesktopProviderError, match="topology"):
        mac.annotation_target(destination)


def test_overview_without_pixels_does_not_authorize_input(mac: LocalDesktopProvider) -> None:
    """An empty primary-screen tree cannot substitute for a failed image capture."""
    with desktop_app_scope(lambda: "computer"):
        state = mac.get_app_state(_SCREEN)
    observations = DesktopObservations()
    observations.remember(state, _command(parameters={"app": _SCREEN}))
    click = _command("click", parameters={"app": _SCREEN, "state_id": state.state_id, "x": 1, "y": 1})
    with pytest.raises(DesktopProtocolError, match="fresh screenshot"):
        observations.resolve(click)
    with pytest.raises(DesktopProtocolError, match="fresh screenshot"):
        observations.resolve_batch(replace(click, action="batch"), [{"action": "click", "x": 1, "y": 1}])


@pytest.mark.parametrize("action", ["type_text", "paste", "keypress"])
@pytest.mark.parametrize("change", ["traversal", "activation", "AXMain", "focused"])
def test_element_keyboard_fences_each_focus_change(
    mac: LocalDesktopProvider,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    change: str,
) -> None:
    """A stale AX traversal cannot activate a window, make it main, focus a field or send input."""
    backend, services, _ = _fake_mac_backend()
    mac._accessibility = backend
    services.attributes["button"].update(role="AXTextArea", settable=True)
    services.windows = ["window-1", "window-2"]
    window_ids = {"window-1": 77, "window-2": 88}
    monkeypatch.setattr(macos_skylight, "ax_window_id", window_ids.get)
    destination = _destination(mac.get_app_state("com.example.Editor"))
    services.window = "window-2"
    effects: list[str] = []

    def checkpoint(name: str) -> None:
        if name == change:
            mac._display_geometry = lambda: (_MAIN,)

    def activate(*_args: object) -> bool:
        effects.append("activation")
        checkpoint("activation")
        return True

    write = services.AXUIElementSetAttributeValue

    def record_write(reference: object, name: str, value: object) -> int:
        effects.append(name)
        if name == "AXMain":
            services.window = reference
        checkpoint(name)
        return write(reference, name, value)

    services.collection_hook = lambda _count: checkpoint("traversal")
    monkeypatch.setattr(macos_skylight, "activate_without_raise", activate)
    monkeypatch.setattr(services, "AXUIElementSetAttributeValue", record_write)
    monkeypatch.setattr("mindroom.desktop.provider._macos_input_target", lambda *_a, **_kw: pytest.fail("Stale focus"))
    kwargs = {"keys": ["enter"]} if action == "keypress" else {"text": "hello"}
    error = DesktopProviderError if change == "traversal" else AccessibilityActionOutcomeUnknownError
    with pytest.raises(error, match="topology"):
        getattr(mac, action)(destination=destination, element_index=1, **kwargs)
    stages = ["traversal", "activation", "AXMain", "focused"]
    assert effects == stages[1 : stages.index(change) + 1]


@pytest.mark.parametrize("after_activation", [False, True])
def test_pid_keypress_fences_activation_and_delivery(
    mac: LocalDesktopProvider,
    monkeypatch: pytest.MonkeyPatch,
    *,
    after_activation: bool,
) -> None:
    """Recheck after preparing the chord, before activation and again before delivery."""
    backend, _, _ = _fake_mac_backend()
    mac._accessibility = backend
    monkeypatch.setattr(macos_skylight, "ax_window_id", lambda _win: 77)
    state = mac.get_app_state("com.example.Editor")
    monkeypatch.setattr("mindroom.desktop.provider._macos_input_target", Mock(return_value=(42, 77, state.window)))
    monkeypatch.setattr(mac, "_check_macos_keyboard_safety", Mock())
    monkeypatch.setattr(macos_input, "_quartz", Mock())
    monkeypatch.setattr(macos_input, "_resolve_key_chord", Mock(return_value=(36, ())))
    monkeypatch.setattr(macos_input, "_stamp_window_fields", Mock())
    monkeypatch.setattr(macos_input, "_deliver_pid_event", lambda *_a, **_kw: pytest.fail("Unexpected key post"))

    def prepare(*_args: object) -> list[tuple[object, object]]:
        if not after_activation:
            mac._display_geometry = lambda: (_MAIN,)
        return [(object(), object())]

    def activate(*_args: object) -> bool:
        mac._display_geometry = lambda: (_MAIN,)
        return True

    activation = Mock(side_effect=activate)
    monkeypatch.setattr(macos_input, "_key_chord_events", prepare)
    monkeypatch.setattr(macos_skylight, "activate_without_raise", activation)
    error = AccessibilityActionOutcomeUnknownError if after_activation else DesktopProviderError
    with pytest.raises(error, match="topology"):
        mac.keypress(destination=_destination(state), keys=["enter"])
    assert activation.call_count == int(after_activation)
