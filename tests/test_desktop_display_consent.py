"""Join the real input, display, native prompt and overlay paths on a synthetic Mac."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import pytest
import pytest_asyncio

from mindroom.desktop import macos_capture, macos_input_monitor, os_safety
from mindroom.desktop.accessibility import PRIMARY_SCREEN_APP_ID
from mindroom.desktop.native_host import _NativeDesktopHost
from mindroom.desktop.shell import DesktopShellError
from tests import test_desktop_display_input as motion
from tests.desktop_helpers import APP_ID, MEDIA, _command
from tests.test_desktop_native_host import _device_paths
from tests.test_desktop_os_safety import _event, _handle, _response
from tests.test_desktop_overlay import _ACCOUNT, _rpc

if TYPE_CHECKING:
    from pathlib import Path
    from unittest.mock import Mock

    from mindroom.desktop.protocol import DesktopResponse
    from mindroom.desktop.provider import LocalDesktopProvider
    from tests.test_desktop_macos_input_monitor import _Mac

pytestmark = pytest.mark.asyncio
monitored = motion.monitored
display_provider = motion.display_provider
overview = motion.overview
_EDGE = round(round(991 * 0.78) * 1000 / 991)


class _Screen:
    def __init__(self, mac: _Mac, provider: LocalDesktopProvider, root: Path) -> None:
        self.mac = mac
        self.host = _NativeDesktopHost(_device_paths(root), helper_version="1")
        self.frames: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.host._overlays.emit = self.emit
        mac.bridge.approval_interlock = self.host._approval_interlock
        mac.bridge.overlay = self.host._overlays.attach(_ACCOUNT, provider)
        self.sequence = 0
        self.target: dict[str, object] = {"app": PRIMARY_SCREEN_APP_ID}

    def emit(self, frame: dict[str, Any]) -> bool:
        assert frame["account_key"] == _ACCOUNT
        self.frames.put_nowait(frame["command"])
        return True

    async def windows(self, *ids: int) -> None:
        await self.host.handle(_rpc("set_excluded_windows", window_ids=list(ids), overlay_available=True))

    async def event(self, kind: str, **params: object) -> None:
        await self.host.handle(_rpc("overlay_event", account_key=_ACCOUNT, event={"type": kind, **params}))

    async def execute(self, action: str, **params: object) -> DesktopResponse:
        self.sequence += 1
        command = _command(action, request_id=f"r{self.sequence}", sequence=self.sequence, parameters=params)
        await _handle(self.mac.bridge, _event(replace(command, expires_at_ms=20_000)))
        return _response(self.mac.send)

    async def frame(self, kind: str) -> dict[str, Any]:
        value = await asyncio.wait_for(self.frames.get(), 2)
        assert value["type"] == kind
        return value


@pytest_asyncio.fixture
async def screen(
    overview: _Mac,
    display_provider: LocalDesktopProvider,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> _Screen:
    """The host and input provider share one HUD window set, interlock, monitor and clock."""
    monkeypatch.setattr(os_safety, "find_visible_protected_security_app", lambda **_: None)
    api = overview.api
    api.kCGWindowListOptionOnScreenOnly, api.kCGNullWindowID = 1, 0
    api.kCGWindowNumber, api.kCGWindowBounds = "number", "bounds"
    api.CGWindowListCopyWindowInfo = lambda *_: []
    hud = _Screen(overview, display_provider, tmp_path)
    await hud.windows(8)
    read = await hud.execute("screenshot", **hud.target)
    assert read.screenshot == MEDIA, read.error
    state = cast("dict[str, object]", read.result["state"])
    assert state["display_id"] == "7"
    hud.target["state_id"] = state["state_id"]
    return hud


async def test_pictured_display_annotations_share_input_space_and_exclusion_union(screen: _Screen) -> None:
    """Acknowledge only after exclusions, leave the observation usable, clear by the host's ID."""
    mark = {"kind": "arrow", "x1": 0, "y1": 0, "x2": _EDGE, "y2": 1000}
    pending = asyncio.create_task(screen.execute("annotate", **screen.target, primitives=[mark]))
    draw = await screen.frame("draw")
    assert draw["primitives"][0].items() >= {"x1": -1600, "y1": -300, "x2": -1, "y2": 599}.items()
    assert not pending.done()
    await screen.windows(8, 99)
    await screen.event("annotation_shown", id=draw["id"])
    result = await pending
    assert result.ok
    assert result.result["action_outcome"] == "completed"
    assert not screen.mac.posts
    assert (await screen.execute("screenshot", app=PRIMARY_SCREEN_APP_ID)).screenshot == MEDIA
    capture = cast("Mock", macos_capture.capture_multi_display_overview)
    assert [c.kwargs["excluding_window_ids"] for c in capture.call_args_list] == [{8}, {8, 99}]
    cleared = await screen.execute("clear_annotations", annotation_id=result.result["annotation_id"])
    assert cleared.ok
    assert cleared.result["action_outcome"] == "completed"
    assert await screen.frame("clear") == {"type": "clear", "id": draw["id"]}
    assert not screen.mac.bridge._escape_monitor.armed


def _intervene(mac: _Mac, stop: str) -> None:
    if stop == "switch":
        mac.focus = 2
    elif stop == "yield":
        mac.clock.tick = lambda: setattr(mac, "focus", 2)
    elif stop == "construct":
        create = mac.api.CGEventCreateMouseEvent

        def switch(*args: object) -> object:
            mac.focus = 2
            return create(*args)

        mac.api.CGEventCreateMouseEvent = switch
    elif stop == "listener":
        mac.api.CGEventTapIsEnabled = lambda _: False
    elif stop == "escape":
        mac.bridge._escape_monitor.handle_event(10, {9: 53}, quartz=mac.api)
    elif stop == "regrant":
        mac.bridge.revoke_local_control()
        mac.bridge.grant_local_control(computer=True)


@pytest.mark.parametrize("stop", ["approve", "switch", "yield", "construct", "escape", "regrant", "listener"])
async def test_confirmation_cannot_follow_a_new_recipient(screen: _Screen, stop: str) -> None:
    """The same foreground snapshot must survive both approval and quiet time until native down."""
    mac = screen.mac
    params = {**screen.target, "confirm": True, "observation": "none", "x": _EDGE, "y": 1000}
    pending = asyncio.create_task(screen.execute("click", **params))
    pill = await screen.frame("confirm_show")
    assert (pill["x"], pill["y"]) == (-1, 599)
    assert not mac.posts
    assert not mac.changes
    interlock = screen.host._approval_interlock
    with pytest.raises(DesktopShellError), interlock.agent_input():
        pytest.fail("Another slot was admitted while the pill was visible")
    _intervene(mac, stop)
    if stop in {"escape", "regrant"}:
        assert (await screen.frame("confirm_cancel"))["requestId"] == pill["requestId"]
        with pytest.raises(DesktopShellError), interlock.agent_input():
            pytest.fail("The interlock must wait until orderOut even after local withdrawal")
    await screen.event("confirm_result", requestId=pill["requestId"], decision="approve")
    response = await pending
    with interlock.agent_input():
        assert not screen.host._overlays.confirming()
    if stop == "approve":
        assert response.ok
        assert response.result["action_completed"] is True
        assert mac.changes == [True, False]
        assert mac.posts == [(1, (-1, 599)), (2, (-1, 599))]
    else:
        assert not mac.posts
        assert not response.ok
        assert response.result["action_outcome"] == "not_sent"
        if stop in {"switch", "yield", "construct", "escape"}:
            retry = await screen.execute("click", **screen.target, x=0, y=0, observation="none")
            assert not retry.ok
            assert not mac.posts


@pytest.mark.parametrize(
    ("action", "count", "change"),
    [
        ("double_click", 2, "field"),
        ("click", 2, "field"),
        ("click", 3, "field"),
        *(("click", 3, change) for change in ("early", "app", "window", "geometry", "lost", "physical", "hud")),
    ],
)
async def test_confirmed_repeated_click_stays_on_the_approved_target(
    screen: _Screen,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    count: int,
    change: str,
) -> None:
    """The first press can focus the clicked field, but cannot authorize a new pointer recipient."""
    mac = screen.mac
    focus = (1, 2, "A", ((3, (-1600, -300, 800, 600)),))
    changed = {
        "app": (9, *focus[1:]),
        "window": (1, 9, *focus[2:]),
        "geometry": (1, 2, "A", ((3, (-1599, -300, 800, 600)),)),
        "lost": None,
    }.get(change, (1, 2, "B", focus[3]))
    monkeypatch.setattr(macos_input_monitor, "foreground_focus", lambda: changed if mac.posts else focus)
    if change == "physical":
        mac.on_post = lambda _: mac.physical()
    elif change == "hud":
        mac.api.CGWindowListCopyWindowInfo = lambda *_: [_HUD] if mac.posts else []
    args = {"click_count": count} if action == "click" else {}
    command = screen.execute(action, **screen.target, x=0, y=0, confirm=True, observation="none", **args)
    pending = asyncio.create_task(command)
    pill = await screen.frame("confirm_show")
    assert f"x{count}" in pill["summary"]
    if change == "early":
        monkeypatch.setattr(macos_input_monitor, "foreground_focus", lambda: changed)
    await screen.event("confirm_result", requestId=pill["requestId"], decision="approve")
    response = await pending
    pairs = count if change == "field" else 0 if change == "early" else 1
    assert mac.posts == [(1, (-1600, -300)), (2, (-1600, -300))] * pairs
    if change == "field":
        assert response.result["action_completed"] is True
    else:
        assert response.result["action_outcome"] == ("unknown" if pairs else "not_sent")


async def test_confirmed_drag_cannot_press_after_move_changes_recipient(
    screen: _Screen,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The preliminary move is an effect but is not yet the promised press."""
    mac = screen.mac
    monkeypatch.setattr(macos_input_monitor, "foreground_focus", lambda: (1, 2, mac.focus, ()))
    mac.on_post = lambda _: setattr(mac, "focus", 2)
    args = {**screen.target, "confirm": True, "observation": "none", "start_x": 0, "start_y": 0, "end_x": 1, "end_y": 2}
    pending = asyncio.create_task(screen.execute("drag", **args))
    pill = await screen.frame("confirm_show")
    await screen.event("confirm_result", requestId=pill["requestId"], decision="approve")
    response = await pending
    assert mac.posts == [(5, (-1600, -300))]
    assert response.result["action_outcome"] == "unknown"


async def test_confirmation_requires_verified_focus_before_show(
    screen: _Screen,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a recipient, no prompt may claim the action is safe to approve."""
    monkeypatch.setattr(macos_input_monitor, "foreground_focus", lambda: None)
    response = await screen.execute("click", **screen.target, x=0, y=0, confirm=True)
    assert not response.ok
    assert response.result["action_outcome"] == "not_sent"
    assert screen.frames.empty()
    assert not screen.mac.posts


@pytest.mark.parametrize("loss", ["none", "quiet", "disconnect", "after_down"])
async def test_ordered_out_approval_is_not_inherited_by_a_new_hud(screen: _Screen, loss: str) -> None:
    """Loss between approval and a native event must fence it, never the corresponding release."""
    mac = screen.mac
    loop = asyncio.get_running_loop()

    async def update() -> None:
        if loss == "disconnect":
            screen.host._overlays.disconnect()
            screen.host._overlays.emit = screen.emit
        elif loss != "none":
            await screen.host.handle(_rpc("set_excluded_windows", window_ids=[], overlay_available=False))
        await screen.windows(8, 99)  # A normal exclusion update alone must not invalidate approval.

    def refresh() -> None:
        mac.clock.tick = lambda: None
        asyncio.run_coroutine_threadsafe(update(), loop).result(timeout=2)

    if loss == "after_down":
        mac.on_post = lambda kind: refresh() if kind == 1 else None
    else:
        mac.clock.tick = refresh
    args = {**screen.target, "confirm": True, "observation": "none"}
    command = screen.execute("drag", **args, start_x=0, start_y=0, end_x=100, end_y=200)
    pending = asyncio.create_task(command)
    pill = await screen.frame("confirm_show")
    mac.physical(2)  # The actual affirmative click starts a fresh quiet interval.
    await screen.event("confirm_result", requestId=pill["requestId"], decision="approve")
    response = await pending
    assert mac.changes == [True, False]
    if loss == "after_down":
        assert [kind for kind, _ in mac.posts] == [5, 1, 2]
        assert response.result["action_outcome"] in {"unknown", "partial"}
    elif loss == "none":
        assert response.ok
        assert response.result["action_completed"] is True
        assert mac.posts[-1][0] == 2
    else:
        assert not mac.posts
        assert not response.ok
        assert response.result["action_outcome"] == "not_sent"


_HUD = {"number": 8, "bounds": {"X": -1600, "Y": -300, "Width": 200, "Height": 60}}


@pytest.mark.parametrize("action", ["click", "hover", "double_click"])
async def test_hidden_from_capture_is_not_clickable_after_quiet_yield(screen: _Screen, action: str) -> None:
    """Even the legacy two-field update protects Stop when it moves during native construction."""
    mac = screen.mac
    create = mac.api.CGEventCreateMouseEvent
    windows = [{"number": 8, "bounds": {"X": 0, "Y": 0, "Width": 100, "Height": 60}}]
    mac.api.CGWindowListCopyWindowInfo = lambda *_: windows

    def cover(*args: object) -> object:
        windows[:] = [_HUD]
        return create(*args)

    mac.api.CGEventCreateMouseEvent = cover
    response = await screen.execute(action, **screen.target, x=0, y=0, observation="none")
    assert mac.changes == [True, False]
    assert not mac.posts
    assert not response.ok
    assert response.result["action_outcome"] == "not_sent"
    assert "MindRoom" in str(response.error)


@pytest.mark.parametrize("interactive", [[], [99], [8]])
async def test_excluded_canvas_and_ordered_out_panels_do_not_block_input(
    screen: _Screen,
    interactive: list[int],
) -> None:
    """Keep the capture union; only a visible, interactive HUD window intercepts clicks."""
    await screen.host.handle(
        _rpc("set_excluded_windows", window_ids=[8, 99], interactive_window_ids=interactive, overlay_available=True),
    )
    screen.mac.api.CGWindowListCopyWindowInfo = lambda options, _: (
        [_HUD] if options & 1 else [_HUD, _HUD | {"number": 99}]
    )
    response = await screen.execute("click", **screen.target, x=0, y=0, observation="none")
    assert response.ok is (8 not in interactive)
    assert screen.mac.posts == ([] if 8 in interactive else [(1, (-1600, -300)), (2, (-1600, -300))])


async def test_hud_replacement_during_hit_test_is_not_a_clear_target(screen: _Screen) -> None:
    """A worker may not deliver on an old answer after new exclusion IDs arrive."""
    loop = asyncio.get_running_loop()

    def replace_windows(*_: object) -> list[object]:
        asyncio.run_coroutine_threadsafe(screen.windows(99), loop).result(timeout=2)
        return []

    screen.mac.api.CGWindowListCopyWindowInfo = replace_windows
    response = await screen.execute("click", **screen.target, x=0, y=0, observation="none")
    assert not screen.mac.posts
    assert response.result["action_outcome"] == "not_sent"


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        {},
        [{}],
        [{"number": 8}],
        [_HUD | {"bounds": {"X": 0}}],
        [{"number": 8, "bounds": {"X": float("nan"), "Y": 0, "Width": 1, "Height": 1}}],
    ],
)
async def test_unverifiable_hud_bounds_fail_closed(screen: _Screen, invalid: object) -> None:
    """An invalid WindowServer response is not evidence that a Stop panel is hidden."""
    screen.mac.api.CGWindowListCopyWindowInfo = lambda *_: invalid
    response = await screen.execute("click", **screen.target, x=0, y=0, observation="none")
    assert not screen.mac.posts
    assert response.result["action_outcome"] == "not_sent"
    assert "MindRoom" in str(response.error)


@pytest.mark.parametrize(
    ("action", "after", "posted"),
    [("drag", 5, [5]), ("drag", 1, [5, 1, 2]), ("scroll", 5, [5]), ("scroll", 22, [5, 22])],
)
async def test_moving_hud_fences_each_post_but_not_release(
    screen: _Screen,
    action: str,
    after: int,
    posted: list[int],
) -> None:
    """A late overlap blocks a press, the next waypoint or wheel chunk, never a mandatory up."""
    mac = screen.mac
    mac.api.CGEventCreateScrollWheelEvent2 = lambda *_: {"kind": 22}
    mac.api.CGEventSetLocation = lambda event, point: event.update(point=point)
    mac.api.CGWindowListCopyWindowInfo = lambda *_: [_HUD] if mac.posts and mac.posts[-1][0] == after else []
    args = (
        {"start_x": 0, "start_y": 0, "end_x": 50, "end_y": 10}
        if action == "drag"
        else {"x": 0, "y": 0, "pixels": 64, "direction": "down"}
    )
    response = await screen.execute(action, **screen.target, **args, observation="none")
    assert mac.posts == [(kind, (-1600, -300)) for kind in posted]
    assert response.result["action_outcome"] in {"partial", "unknown"}
    assert "MindRoom" in str(response.result["warning"])


async def test_pid_click_never_probes_the_foreground_hud(monitored: _Mac) -> None:
    """A background mouse event cannot hit a foreground Stop control."""
    cast("LocalDesktopProvider", monitored.bridge.provider).set_excluded_window_ids(frozenset({8}))
    monitored.api.CGWindowListCopyWindowInfo = lambda *_: pytest.fail("PID delivery queried foreground HUD bounds")
    response = await monitored.act("click", app=APP_ID, x=0, y=0)
    assert response.ok, response.error
    assert [kind for kind, _ in monitored.posts][-2:] == [1, 2]
