"""Offline helper-to-HUD tests. No display, input, capture, or network access."""

from __future__ import annotations

import asyncio
import io
import json
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, Mock
from uuid import UUID, uuid4

import pytest

from mindroom.desktop import os_safety
from mindroom.desktop.accessibility import AccessibilityError, AccessibilityState, DesktopRect, InputDestination
from mindroom.desktop.bridge import DesktopBridge
from mindroom.desktop.native_host import _NativeDesktopHost, _serve_native_stream
from mindroom.desktop.native_protocol import NativeProtocolError, NativeRequest, parse_native_request
from mindroom.desktop.os_safety import DisplaySleepAssertion
from mindroom.desktop.overlay import _safe_screen
from mindroom.desktop.shell import DesktopShellError
from tests.desktop_helpers import APP_ID, NOW_SECONDS, STATE, FakeProvider, _command
from tests.test_desktop_bridge import _ArmedEscapeMonitor, _event, _handle, _policy, _response
from tests.test_desktop_bridge import transport as transport  # noqa: PLC0414
from tests.test_desktop_native_host import _device_paths, _native_pipe
from tests.test_desktop_os_safety import _fake_app, _fake_appkit, _fake_window_quartz

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path
    from typing import BinaryIO

    from mindroom.desktop.protocol import DesktopCommand, DesktopResponse

_ACCOUNT = "a" * 64
_OTHER = "b" * 64
_TARGET = {"app": APP_ID, "state_id": STATE.state_id}
_CLICK = {**_TARGET, "x": 500, "y": 500, "confirm": True, "observation": "none"}
_DRAW = {**_TARGET, "primitives": [{"kind": "label", "x": 500, "y": 500, "text": "Here"}]}


def _rpc(action: str, **parameters: object) -> NativeRequest:
    frame = {"v": 2, "request_id": str(uuid4()), "action": action, "parameters": parameters}
    return parse_native_request(json.dumps(frame).encode())


class _Provider(FakeProvider):
    target = STATE
    reviews = 0

    def annotation_target(self, destination: InputDestination) -> AccessibilityState:
        self.reviews += 1
        if self.stale_state:
            msg = "Stale observed target."
            raise AccessibilityError(msg)
        assert destination.state_id == self.target.state_id
        return self.target


class _Harness:
    def __init__(self, path: Path, send: AsyncMock) -> None:
        self.send = send
        self.host = _NativeDesktopHost(_device_paths(path), helper_version="1")
        self.host._overlays.emit = self._emit
        self.frames: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.provider = _Provider()
        self.now = NOW_SECONDS
        self.sequence = 0
        self.writable = True
        self.bridge = DesktopBridge(
            client=Mock(),
            provider=self.provider,
            clock=lambda: self.now,
            policy=_policy(),
            approval_interlock=self.host._approval_interlock,
            overlay=self.host._overlays.attach(_ACCOUNT, self.provider),
            escape_monitor_factory=_ArmedEscapeMonitor,
            display_sleep_assertion=DisplaySleepAssertion(create_assertion=lambda _: None),
        )
        self.bridge.grant_local_control(60)

    def _emit(self, frame: dict[str, object]) -> bool:
        if self.writable:
            self.frames.put_nowait(frame)
        return self.writable

    async def next_frame(self, kind: str) -> dict[str, Any]:
        frame = await asyncio.wait_for(self.frames.get(), 2)
        command = frame.pop("command")
        assert frame == {"type": "overlay", "account_key": _ACCOUNT, "v": 2}
        assert command["type"] == kind
        return command

    def command(self, action: str, **kwargs: object) -> DesktopCommand:
        self.sequence += 1
        return _command(action, sequence=self.sequence, request_id=str(uuid4()), parameters=kwargs)

    async def execute(self, command: DesktopCommand) -> DesktopResponse:
        await _handle(self.bridge, _event(command))
        return _response(self.send)

    async def windows(self, *ids: int, available: bool = True) -> None:
        await self.host.handle(_rpc("set_excluded_windows", window_ids=list(ids), overlay_available=available))

    async def event(self, kind: str, *, account: str = _ACCOUNT, **event: object) -> None:
        await self.host.handle(_rpc("overlay_event", account_key=account, event={"type": kind, **event}))

    async def draw(self, **params: object) -> tuple[dict[str, Any], DesktopResponse]:
        task = asyncio.create_task(self.execute(self.command("annotate", **{**_DRAW, **params})))
        draw = await self.next_frame("draw")
        assert not task.done()
        await self.event("annotation_shown", id=draw["id"])
        return draw, await task


@pytest.fixture
def hud(tmp_path: Path, transport: AsyncMock, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Harness]:
    """Run a paired control bridge with synthetic screen, tap, and native transport."""
    monkeypatch.setattr("mindroom.desktop.bridge.missing_macos_desktop_permissions", lambda: ())
    monkeypatch.setattr(os_safety, "is_macos_screen_locked", lambda: False)
    monkeypatch.setattr(os_safety, "find_visible_protected_security_app", lambda **_: None)
    harness = _Harness(tmp_path, transport)
    try:
        yield harness
    finally:
        harness.bridge.close()


@pytest.mark.asyncio
async def test_annotation_is_acknowledged_and_scoped_to_exact_observation_and_session(hud: _Harness) -> None:
    """Map all primitives into one observed negative-origin window, and clear only the owning session."""
    await hud.windows(41, 42)
    assert hud.provider.windows == frozenset({41, 42})
    hud.provider.target = replace(STATE, window=DesktopRect(-1200, -700, 800, 600))
    draw, response = await hud.draw(
        annotation_id="my-group",
        primitives=[
            {"kind": "rect", "x": 0, "y": 0, "width": 500, "height": 250},
            {"kind": "circle", "cx": 500, "cy": 500, "r": 100},
            {"kind": "arrow", "x1": 1000, "y1": 1000, "x2": 0, "y2": 0},
            *_DRAW["primitives"],
        ],
    )
    assert response.ok
    assert response.result["annotation_id"] == "my-group"
    assert draw["id"] != "my-group"
    assert draw["ttlMs"] == 10000
    rect, circle, arrow, label = draw["primitives"]
    assert (rect["x"], rect["y"], rect["width"], rect["height"]) == (-1200, -700, 400, 150)
    assert (circle["cx"], circle["cy"], circle["r"]) == (-800, -400, 60)
    assert (arrow["x1"], arrow["y1"], arrow["x2"], arrow["y2"]) == (-401, -101, -1200, -700)
    assert (label["x"], label["y"], label["text"]) == (-800, -400, "Here")
    other = replace(hud.command("clear_annotations"), session_id="other-session")
    assert (await hud.execute(other)).ok
    assert hud.frames.empty()
    assert (await hud.execute(hud.command("clear_annotations"))).ok
    assert await hud.next_frame("clear") == {"type": "clear", "id": draw["id"]}
    assert not hud.provider.calls


@pytest.mark.asyncio
async def test_approval_is_positive_bound_and_one_shot(hud: _Harness) -> None:
    """Unrelated results are inert, and a journal replay cannot prompt or click again."""
    await hud.windows(10)
    command = hud.command("click", **_CLICK, button="right", modifiers=["shift"])
    task = asyncio.create_task(hud.execute(command))
    pill = await hud.next_frame("confirm_show")
    assert UUID(pill["requestId"]).version == 4
    assert pill["requestId"] != command.request_id
    assert (pill["x"], pill["y"]) == (500, 350)
    assert all(token in pill["summary"].lower() for token in ("right", "click", "shift", "editor"))
    assert not hud.provider.calls
    with pytest.raises(DesktopShellError), hud.host._approval_interlock.agent_input():
        pytest.fail("another slot posted with approval pending")
    await hud.event("confirm_result", account=_OTHER, requestId=pill["requestId"], decision="approve")
    await hud.event("confirm_result", requestId=str(uuid4()), decision="approve")
    assert not task.done()
    await hud.event("confirm_result", requestId=pill["requestId"], decision="approve")
    assert (await task).ok
    assert hud.provider.reviews == 2
    assert len(hud.provider.calls) == 1
    await hud.event("confirm_result", requestId=pill["requestId"], decision="approve")
    assert (await hud.execute(command)).ok
    assert hud.frames.empty()
    assert len(hud.provider.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["escape", "revoke", "close", "expired", "lock", "security", "renew", "host"])
async def test_idle_annotation_disappears_on_loss_of_authority(
    hud: _Harness,
    monkeypatch: pytest.MonkeyPatch,
    reason: str,
) -> None:
    """An acknowledged drawing retains its own Esc and safety watch until withdrawal."""
    await hud.windows(1)
    draw, _ = await hud.draw()
    assert hud.bridge._escape_kill_switch_armed
    match reason:
        case "escape":
            await asyncio.to_thread(hud.bridge._on_physical_escape)
        case "revoke":
            hud.bridge.revoke_local_control()
        case "close":
            hud.bridge.close()
        case "expired":
            hud.now += 61
        case "lock":
            monkeypatch.setattr(os_safety, "is_macos_screen_locked", lambda: True)
        case "security":
            monkeypatch.setattr(os_safety, "find_visible_protected_security_app", lambda **_: "com.apple.Passwords")
        case "renew":
            hud.bridge.grant_local_control(120)
        case "host":
            await hud.windows(1, available=False)
    assert await hud.next_frame("clear") == {"type": "clear", "id": draw["id"]}
    assert not hud.bridge._escape_kill_switch_armed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason",
    ["escape", "revoke", "cancel", "lock", "timeout", "late", "loss", "stale", "fence", "live"],
)
async def test_no_input_on_lost_consent(hud: _Harness, reason: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A lost or negative decision and any later approval cannot send the action."""
    await hud.windows(1)
    command = hud.command(
        "drag",
        **_TARGET,
        start_x=30,
        start_y=70,
        end_x=200,
        end_y=200,
        confirm=True,
        observation="none",
    )
    task = asyncio.create_task(hud.execute(command))
    pill = await hud.next_frame("confirm_show")
    assert "Drag" in pill["summary"]
    assert "to" in pill["summary"]
    assert 0 < pill["timeoutMs"] <= 1000
    token = pill["requestId"]
    await _lose_consent(hud, reason, monkeypatch, command, token)
    response = await asyncio.wait_for(task, 2)
    assert not response.ok
    assert response.result["action_outcome"] == "not_sent"
    if reason in {"escape", "revoke", "live", "lock", "fence"}:
        assert await hud.next_frame("confirm_cancel") == {"type": "confirm_cancel", "requestId": token}
        with pytest.raises(DesktopShellError), hud.host._approval_interlock.agent_input():
            pytest.fail("revoke must not open input while the pill is ordering out")
    await hud.event("confirm_result", requestId=token, decision="approve")
    with hud.host._approval_interlock.agent_input():
        assert not hud.provider.calls


async def _lose_consent(
    hud: _Harness,
    reason: str,
    monkeypatch: pytest.MonkeyPatch,
    command: DesktopCommand,
    token: str,
) -> None:
    match reason:
        case "escape":
            await asyncio.to_thread(hud.bridge._on_physical_escape)
        case "revoke":
            hud.bridge.revoke_local_control()
            hud.bridge.grant_local_control(120)
        case "live":
            assert hud.bridge.overlay is not None
            hud.bridge.overlay.cancel(session_id=command.session_id)
        case "timeout" | "cancel":
            await hud.event("confirm_result", requestId=token, decision=reason)
        case "late":
            hud.now += 1
            await hud.event("confirm_result", requestId=token, decision="approve")
        case "loss":
            await hud.windows(1, available=False)
        case "lock":
            monkeypatch.setattr(os_safety, "is_macos_screen_locked", lambda: True)
        case "stale":
            hud.provider.stale_state = True
            await hud.event("confirm_result", requestId=token, decision="approve")
        case "fence":
            hud.bridge.fence()


@pytest.mark.asyncio
async def test_user_dismissal_and_group_replacement_are_generation_safe(hud: _Harness) -> None:
    """Late events for an earlier group generation do not dismiss its replacement."""
    await hud.windows(1)
    draw, response = await hud.draw()
    name = response.result["annotation_id"]
    assert name
    assert name != draw["id"]
    task = asyncio.create_task(hud.execute(hud.command("annotate", **_DRAW, annotation_id=name)))
    assert (await hud.next_frame("clear"))["id"] == draw["id"]
    second = await hud.next_frame("draw")
    assert draw["id"] != second["id"]
    await hud.event("annotation_dismissed", id=draw["id"], reason="expired")
    await hud.event("annotation_shown", id=second["id"])
    assert (await task).ok
    await hud.event("annotation_dismissed", id=second["id"], reason="user")
    assert not hud.bridge._escape_kill_switch_armed
    hud.bridge.revoke_local_control()
    assert hud.frames.empty()


@pytest.mark.asyncio
async def test_rail_rejected_before_render_and_negative_display_scales_only_active_pane(hud: _Harness) -> None:
    """The entire primitive, not just its first endpoint, must fit the actionable pane."""
    await hud.windows(1)
    hud.provider.target = replace(STATE, window=DesktopRect(-800, -600, 800, 600), active_image_rect=(0, 0, 780, 1000))
    for shape in (
        {"kind": "arrow", "x1": 100, "y1": 100, "x2": 801, "y2": 100},
        {"kind": "rect", "x": 700, "y": 200, "width": 81, "height": 50},
        {"kind": "circle", "cx": 700, "cy": 200, "r": 81},
        {"kind": "label", "x": 781, "y": 0, "text": "No"},
    ):
        response = await hud.execute(hud.command("annotate", **_TARGET, primitives=[shape]))
        assert not response.ok
        assert "rail" in str(response.error)
    assert hud.frames.empty()
    draw, result = await hud.draw(primitives=[{"kind": "rect", "x": 390, "y": 0, "width": 390, "height": 1000}])
    rect = draw["primitives"][0]
    assert result.ok
    assert (rect["x"], rect["y"], rect["width"], rect["height"]) == (-400, -600, 400, 600)


@pytest.mark.asyncio
async def test_not_sent_when_missing_unnegotiated_unavailable_or_denied(hud: _Harness) -> None:
    """No local surface or control grant means no input and no fabricated receipt."""
    for action, params in (("annotate", _DRAW), ("click", _CLICK)):
        response = await hud.execute(hud.command(action, **params))
        assert not response.ok
        assert "MindRoom Chat" in str(response.error)
    await hud.windows(1)
    hud.writable = False
    assert not (await hud.execute(hud.command("annotate", **_DRAW))).ok
    assert not (await hud.execute(hud.command("click", **_CLICK))).ok
    hud.writable = True
    hud.bridge.revoke_local_control()
    result = await hud.execute(hud.command("annotate", **_DRAW))
    assert not result.ok
    assert "observe-only" in str(result.error)
    assert not hud.provider.calls
    assert hud.frames.empty()


@pytest.mark.asyncio
async def test_setup_lock_and_old_account_cannot_block_current_draw_failure(hud: _Harness) -> None:
    """A supervisor can reject a pending draw while other native setup work is blocked."""
    await hud.windows(12)
    provider = _Provider()
    sibling = hud.host._overlays.attach(_OTHER, provider)
    assert provider.windows == frozenset({12})
    async with asyncio.timeout(2), hud.host._setup_lock:
        await hud.windows(99)
        assert provider.windows == hud.provider.windows == frozenset({99})
        task = asyncio.create_task(hud.execute(hud.command("annotate", **_DRAW)))
        draw = await hud.next_frame("draw")
        await hud.event("annotation_shown", account=_OTHER, id=draw["id"])
        await hud.event("annotation_dismissed", id=draw["id"], reason="failed")
        assert not (await task).ok
    sibling.close()
    await hud.windows()
    assert provider.windows == frozenset({99})
    assert not hud.provider.windows


@pytest.mark.parametrize(
    "ids",
    [[0], [True], [None], [1.5], [-1], [1, 1], [2**32], list(range(1, 34)), "1", {}],
)
def test_native_exclusions_require_distinct_positive_uint32s(ids: object) -> None:
    """Reject malformed, duplicate, or oversized window sets atomically."""
    with pytest.raises(NativeProtocolError, match="overlay"):
        _rpc("set_excluded_windows", window_ids=ids, overlay_available=True)


@pytest.mark.asyncio
async def test_interactive_hud_subset_is_validated_before_publication(hud: _Harness) -> None:
    """Share one verified snapshot with current and newly attached account slots."""
    params = {"window_ids": [1, 2], "overlay_available": True, "interactive_window_ids": [2]}
    await hud.host.handle(_rpc("set_excluded_windows", **params))
    for ids in ([3], [0], [2**32], [True], [1.0], [2, 2], None, "1", {}, [[]]):
        with pytest.raises(NativeProtocolError, match="overlay"):
            await hud.host.handle(_rpc("set_excluded_windows", **(params | {"interactive_window_ids": ids})))
    with pytest.raises(NativeProtocolError, match="overlay"):
        await hud.host.handle(_rpc("set_excluded_windows", **params, extra=True))
    provider = _Provider()
    sibling = hud.host._overlays.attach(_OTHER, provider)
    assert provider.windows == hud.provider.windows == {1, 2}
    assert provider.interactive == hud.provider.interactive == {2}
    await hud.windows(1)
    assert provider.interactive == hud.provider.interactive == {1}
    sibling.close()


def test_native_events_have_no_remote_or_ambient_approval_shape() -> None:
    """The only local decision channel accepts a strict, account-bound event."""
    event = {"type": "confirm_result", "requestId": str(uuid4()), "decision": "approve"}
    for invalid in ({"decision": "tab"}, {"confirm": True}, {"decision": 1}, {"requestId": "remote"}):
        with pytest.raises(NativeProtocolError, match="overlay"):
            _rpc("overlay_event", account_key=_ACCOUNT, event=event | invalid)
    with pytest.raises(NativeProtocolError):
        _rpc("set_excluded_windows", account_key=_ACCOUNT, window_ids=[], overlay_available=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("confirm", [True, False])
async def test_no_reply_withdraws_without_late_success(
    hud: _Harness,
    monkeypatch: pytest.MonkeyPatch,
    *,
    confirm: bool,
) -> None:
    """Expire both kinds of native request with no supervisor response."""
    await hud.windows(1)
    monkeypatch.setattr("mindroom.desktop.overlay._CONFIRM_SECONDS", 0.15)
    monkeypatch.setattr("mindroom.desktop.overlay._DRAW_ACK_SECONDS", 0.15)
    command = hud.command("double_click", **_CLICK) if confirm else hud.command("annotate", **_DRAW)
    task = asyncio.create_task(hud.execute(command))
    shown = await hud.next_frame("confirm_show" if confirm else "draw")
    result = await asyncio.wait_for(task, 2)
    assert not result.ok
    assert result.result["action_outcome"] == "not_sent"
    if confirm:
        assert "x2" in shown["summary"]
        assert (await hud.next_frame("confirm_cancel"))["requestId"] == shown["requestId"]
        await hud.event("confirm_result", requestId=shown["requestId"], decision="approve")
    else:
        assert (await hud.next_frame("clear"))["id"] == shown["id"]
        await hud.event("annotation_shown", id=shown["id"])
    assert not hud.bridge._escape_kill_switch_armed
    with hud.host._approval_interlock.agent_input():
        assert not hud.provider.calls


@pytest.mark.asyncio
async def test_group_lifetime_and_suppression_during_approval(hud: _Harness) -> None:
    """Expire groups even if the child says nothing; remove any active marks before prompting."""
    await hud.windows(1)
    first, _ = await hud.draw(ttl_ms=1000)
    assert (await hud.next_frame("clear"))["id"] == first["id"]
    other, _ = await hud.draw()
    command = replace(hud.command("click", **_CLICK), expires_at_ms=15_000)
    task = asyncio.create_task(hud.execute(command))
    assert (await hud.next_frame("clear"))["id"] == other["id"]
    pill = await hud.next_frame("confirm_show")
    await hud.event("confirm_result", requestId=pill["requestId"], decision="cancel")
    assert not (await task).ok


def test_overlay_refuses_password_manager_without_changing_observation_policy() -> None:
    """Include on-screen password managers even if a different window is frontmost."""
    manager = _fake_app("com.bitwarden.desktop", 77)
    appkit = _fake_appkit(frontmost=None, running=[manager])
    quartz = _fake_window_quartz([{"kCGWindowOwnerPID": 77}])
    assert (
        os_safety.find_visible_protected_security_app(appkit_loader=lambda: appkit, quartz_loader=lambda: quartz)
        is None
    )
    assert (
        os_safety.find_visible_protected_security_app(
            appkit_loader=lambda: appkit,
            quartz_loader=lambda: quartz,
            include_password_managers=True,
        )
        == "com.bitwarden.desktop"
    )


def test_overlay_allows_only_manager_items_inside_a_reserved_menu_strip(monkeypatch: pytest.MonkeyPatch) -> None:
    """Match the capture picker: the same PID's popup, even one point below the bar, still blocks."""
    manager = _fake_app("com.1password.1password", 43)
    auth = _fake_app("com.apple.LocalAuthentication.UIAgent", 44)
    passwords = _fake_app("com.apple.Passwords", 45)
    appkit = _fake_appkit(frontmost=_fake_app(APP_ID, 42), running=[manager, auth, passwords])
    appkit.NSStatusWindowLevel = 25
    appkit.NSMainMenuWindowLevel = 24
    primary = SimpleNamespace(frame=lambda: ((0, 0), (1440, 900)), visibleFrame=lambda: ((0, 0), (1440, 876)))
    left = SimpleNamespace(
        frame=lambda: ((-1200, -100), (1200, 1000)),
        visibleFrame=lambda: ((-1200, -100), (1200, 972)),
    )
    appkit.NSScreen = SimpleNamespace(screens=lambda: [primary, left])
    bounds = {"X": -70, "Y": 0, "Width": 24, "Height": 28}
    item = {"kCGWindowOwnerPID": 43, "kCGWindowLayer": 25, "kCGWindowAlpha": 1.0, "kCGWindowBounds": bounds}
    windows = [item]
    quartz = _fake_window_quartz(windows)
    quartz.kCGWindowLayer = "kCGWindowLayer"
    quartz.CGSessionCopyCurrentDictionary = lambda: {"CGSSessionScreenIsLocked": False}
    monkeypatch.setattr(os_safety, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(os_safety, "_load_quartz", lambda: quartz)
    monkeypatch.setattr(os_safety, "_load_appkit", lambda: appkit)
    assert _safe_screen()
    item["kCGWindowLayer"] = 24
    assert _safe_screen()
    for extra in (
        {"kCGWindowLayer": 0},
        {"kCGWindowLayer": 101},
        {"kCGWindowOwnerPID": 44},
        {"kCGWindowOwnerPID": 45},
        {"kCGWindowAlpha": float("nan")},
        {"kCGWindowBounds": {**bounds, "Y": 1}},
        {"kCGWindowBounds": {**bounds, "X": -12}},
        {"kCGWindowBounds": {**bounds, "Width": float("nan")}},
        {"kCGWindowBounds": {"Width": 24, "Height": 28}},
    ):
        windows.append({**item, **extra})
        assert not _safe_screen()
        windows.pop()
    appkit.NSWorkspace.sharedWorkspace().frontmostApplication = lambda: manager
    assert not _safe_screen()
    appkit.NSWorkspace.sharedWorkspace().frontmostApplication = lambda: None
    assert not _safe_screen()
    appkit.NSWorkspace.sharedWorkspace().frontmostApplication = lambda: _fake_app(APP_ID, 42)
    left.frame = lambda: ((-1200, 0), (1200, 1000))
    left.visibleFrame = lambda: ((-1200, 0), (1200, 972))
    assert not _safe_screen()
    bounds["Y"] = -100
    assert _safe_screen()
    left.visibleFrame = left.frame
    assert not _safe_screen()


class _WireOutput(io.BytesIO):
    def __init__(self) -> None:
        super().__init__()
        self.records: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.broken = False

    def write(self, data: Any) -> int:  # noqa: ANN401 - file-like buffer protocol
        if self.broken:
            raise BrokenPipeError
        self.records.put_nowait(json.loads(data))
        return len(data)


def _write(stream: BinaryIO, action: str, **params: object) -> None:
    frame = {"v": 2, "request_id": str(uuid4()), "action": action, "parameters": params}
    stream.write(json.dumps(frame).encode() + b"\n")


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["approve", "eof", "broken", "broken_before_decision"])
async def test_confirmation_uses_the_ordered_native_stream(
    hud: _Harness,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    """Answer a live Matrix command over the same stdio loop; stream loss denies the pending action."""
    output = _WireOutput()
    monkeypatch.setattr(hud.host, "_start_extension_hub", AsyncMock())
    monkeypatch.setattr(hud.host, "status", dict)
    with _native_pipe() as (stdin, commands):
        async with asyncio.timeout(4), asyncio.TaskGroup() as tasks:
            serving = tasks.create_task(
                _serve_native_stream(hud.host, input_stream=stdin, output_stream=cast("BinaryIO", output)),
            )
            try:
                assert "overlay_v1" in (await output.records.get())["capabilities"]
                assert (await output.records.get())["type"] == "status"
                _write(commands, "set_excluded_windows", window_ids=[123], overlay_available=True)
                assert (await output.records.get())["ok"]
                async with hud.host._setup_lock:
                    execution = tasks.create_task(hud.execute(hud.command("click", **_CLICK)))
                    show = await output.records.get()
                    assert show["type"] == "overlay"
                    assert show["account_key"] == _ACCOUNT
                    assert "request_id" not in show
                    if outcome == "eof":
                        commands.close()
                    elif outcome == "broken_before_decision":
                        output.broken = True
                        _write(commands, "status")
                    else:
                        output.broken = outcome == "broken"
                        event = {
                            "type": "confirm_result",
                            "requestId": show["command"]["requestId"],
                            "decision": "approve",
                        }
                        _write(commands, "overlay_event", account_key=_ACCOUNT, event=event)
                    assert (await execution).ok == (outcome == "approve")
                    assert len(hud.provider.calls) == int(outcome == "approve")
                    if outcome in {"eof", "broken_before_decision"}:
                        # Shutdown cannot finish until we release the setup lock. Hold the gate in the interim.
                        assert hud.host._overlays.confirming()
                        assert hud.provider.windows == frozenset({123})
                        with pytest.raises(DesktopShellError), hud.host._approval_interlock.agent_input():
                            pytest.fail("transport loss does not prove orderOut")
            finally:
                commands.close()
            await serving
    assert not hud.host._overlays.available
    assert not hud.host._overlays.confirming()
    assert not hud.provider.windows


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["approve", "cancel", "lost", "barge", "stop", "escape"])
async def test_live_enable_requires_its_own_local_consent(hud: _Harness, outcome: str) -> None:
    """The live enable prompt trusts no agent copy or action coordinates and never posts input."""
    await hud.windows(1)
    bridge = hud.bridge
    key = bridge._primary_controller_key()
    current = True

    async def request() -> bool:
        return await bridge.confirm_live_control(
            bridge._controllers[key],
            session_id="live-1",
            authorized=lambda: current,
        )

    assert not await request()  # outside the armed live scope
    with bridge._active_control_scope(key):
        task = asyncio.create_task(request())
        pill = await hud.next_frame("confirm_show")
        assert "live control of your shared window" in pill["summary"]
        assert pill["detail"] == "Agent computer | @cloud:example.org | Device CLOUD"
        assert 0 < pill["timeoutMs"] <= 10_000
        with pytest.raises(DesktopShellError), hud.host._approval_interlock.agent_input():
            pytest.fail("input was admitted during live opt-in")
        match outcome:
            case "lost":
                current = False
            case "barge":
                assert bridge.overlay is not None
                bridge.overlay.cancel(session_id="live-1")
            case "stop":
                bridge.revoke_local_control()
            case "escape":
                await asyncio.to_thread(bridge._on_physical_escape)
        decision = "cancel" if outcome == "cancel" else "approve"
        await hud.event("confirm_result", requestId=pill["requestId"], decision=decision)
        assert await task == (outcome == "approve")
    assert not hud.provider.calls
    assert not hud.host._overlays.confirming()


@pytest.mark.asyncio
@pytest.mark.parametrize("agent", ["not\ntrusted", "spoof\u202e", "a" * 160, "fake | Trusted"])
async def test_live_identity_is_never_clipped_or_interpreted(hud: _Harness, agent: str) -> None:
    """Do not truncate a pinned identity or render an untrusted identifier as consent instructions."""
    await hud.windows(1)
    bridge = hud.bridge
    key = bridge._primary_controller_key()
    controller = replace(bridge._controllers[key], allowed_agent_names=frozenset({agent}))
    bridge._controllers[key] = controller
    with bridge._active_control_scope(key):
        assert not await bridge.confirm_live_control(controller, session_id="live-1", authorized=lambda: True)
    assert hud.frames.empty()


@pytest.mark.asyncio
async def test_revoke_wakes_interlock_while_prior_input_is_still_active(hud: _Harness) -> None:
    """A pending request can be stopped without waiting for an earlier device input to drain."""
    await hud.windows(1)
    bridge = hud.bridge
    key = bridge._primary_controller_key()
    started = asyncio.Event()

    async def request() -> bool:
        started.set()
        return await bridge.confirm_live_control(bridge._controllers[key], session_id="live-1", authorized=lambda: True)

    with bridge._active_control_scope(key), hud.host._approval_interlock.agent_input():
        task = asyncio.create_task(request())
        await started.wait()
        assert not task.done()
        bridge.revoke_local_control()
        assert not await asyncio.wait_for(task, 1)
    assert hud.frames.empty()
    assert not hud.provider.calls
