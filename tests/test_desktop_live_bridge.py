"""Live dispatch through the real bridge, with only host, pin and consent effects replaced."""

from __future__ import annotations

import asyncio
import threading
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from nio import AuthenticatedDevice, AuthenticatedToDeviceEvent

from mindroom.desktop import bridge as bridge_module
from mindroom.desktop import macos_input, os_safety, provider
from mindroom.desktop.accessibility import AccessibilityCapture
from mindroom.desktop.bridge import DesktopBridge, DesktopBridgePolicy, DesktopControllerPolicy
from mindroom.desktop.displays import DisplayGeometry
from mindroom.desktop.live_bridge import LiveBridge
from mindroom.desktop.os_safety import DisplaySleepAssertion
from mindroom.desktop.provider import LocalDesktopProvider
from mindroom.desktop.reply_fitting import success_response
from mindroom.desktop.shell import DesktopApprovalInterlock
from mindroom.matrix.device_identity import PinnedMatrixDevice
from tests.desktop_helpers import ALICE, APP_ID, BOB, STATE, WINDOW
from tests.test_desktop_accessibility import _fake_mac_backend
from tests.test_desktop_bridge import _ArmedEscapeMonitor

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

pytestmark = pytest.mark.asyncio
_PIN = PinnedMatrixDevice("@agent:example.org", "AGENT", "agent-fingerprint")
_SOURCE: dict[str, object] = {"kind": "window", "app_id": APP_ID, "window_id": 24, "pid": 42}
_CLICK: dict[str, object] = {"action": "click", "x": 0, "y": 1000}


class _Host:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.now = 10.0
        self.locked = False
        self.device = SimpleNamespace(ed25519=_PIN.ed25519, curve25519="curve", deleted=False, blacklisted=False)
        client = Mock(user_id=ALICE, device_id="HELPER")
        client.olm.device_store = {_PIN.user_id: {_PIN.device_id: self.device}}
        self.layout = (DisplayGeometry("1", WINDOW, 800, 600),)
        self.capture = AccessibilityCapture(replace(STATE, window_id=24), 42, window_id=24)
        self.ax = Mock()
        self.ax.reset_ax_enablements.return_value = 0
        self.ax.get_app_state.side_effect = lambda *_a, **_kw: replace(self.capture.state, state_id=uuid4().hex)
        self.ax.prepare_capture.side_effect = lambda _app, sid: replace(
            self.capture,
            state=replace(self.capture.state, state_id=sid),
        )
        self.ax.prepare_fallback.side_effect = lambda dest: self.ax.prepare_capture(dest.app_id, dest.state_id)
        self.pin_query = AsyncMock()
        self.gate = AsyncMock(return_value=True)
        monkeypatch.setattr(DesktopBridge, "confirm_live_control", self.gate)
        self.dismiss = Mock()
        self.click = Mock()
        self.drag = Mock()
        monkeypatch.setattr(provider, "sys", SimpleNamespace(platform="darwin"))
        monkeypatch.setattr(provider, "macos_displays", lambda: self.layout)
        monkeypatch.setattr(provider, "_macos_window_id", lambda *_a, **_kw: 24)
        monkeypatch.setattr(macos_input, "click_background", self.click)
        monkeypatch.setattr(macos_input, "drag_background", self.drag)
        monkeypatch.setattr(macos_input, "click", Mock(side_effect=AssertionError))
        monkeypatch.setattr(macos_input, "drag", Mock(side_effect=AssertionError))
        monkeypatch.setattr(os_safety, "is_macos_screen_locked", lambda: self.locked)
        monkeypatch.setattr(bridge_module, "resolve_pinned_device", self.pin_query)
        monkeypatch.setattr(bridge_module, "missing_macos_desktop_permissions", lambda: ())
        apps = frozenset({APP_ID})
        names = frozenset({"agent"})
        callers = frozenset({ALICE})
        self.local = LocalDesktopProvider(allowed_app_ids=apps, accessibility_backend=self.ax, local_input=Mock())
        monkeypatch.setattr(
            self.local,
            "screenshot",
            Mock(return_value=SimpleNamespace(content=b"image", mime_type="image/jpeg")),
        )
        entry = DesktopControllerPolicy(_PIN, callers, names, pairing_id="pair")
        self.bridge = DesktopBridge(
            client=client,
            provider=self.local,
            policy=DesktopBridgePolicy(_PIN, callers, names, apps, controllers=(entry,)),
            clock=lambda: self.now,
            monotonic_clock=lambda: self.now,
            approval_interlock=DesktopApprovalInterlock(),
            escape_monitor_factory=_ArmedEscapeMonitor,
            display_sleep_assertion=DisplaySleepAssertion(create_assertion=lambda _: None),
            live_overlay_cancel=self.dismiss,
        )
        self.bridge.grant_local_control(60)
        self.sessions: list[LiveBridge] = []

    async def open(self, **overrides: object) -> LiveBridge:
        kwargs: dict[str, Any] = {
            "user_id": ALICE,
            "room_id": "!call:example.org",
            "agent_user_id": _PIN.user_id,
            "agent_device_id": _PIN.device_id,
            "source": _SOURCE,
        }
        live = LiveBridge(self.bridge, **(kwargs | overrides))
        self.sessions.append(live)
        assert await live.confirm()
        return live

    def approve(self, monkeypatch: pytest.MonkeyPatch, shown: asyncio.Event | None = None) -> None:
        # Replace the local confirmation decision only. Run the real interlock,
        # normalization, PID routing and delivery guards after it.
        run = self.bridge._execute

        async def approved(prepared: bridge_module._PreparedCommand, key: str) -> object:
            if prepared.command.action in {"click", "drag"}:
                assert prepared.command.parameters.pop("confirm") is True
                if shown is not None:
                    release = asyncio.Event()
                    self.dismiss.side_effect = lambda session: (
                        release.set() if session == prepared.command.session_id else None
                    )
                    shown.set()
                    await release.wait()
            return await run(prepared, key)

        monkeypatch.setattr(self.bridge, "_execute", approved)


@pytest.fixture
def host(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Host]:
    """Never touch the host window server, input devices or persistent Matrix state."""
    fake = _Host(monkeypatch)
    try:
        yield fake
    finally:
        for live in fake.sessions:
            live.cancel()
        fake.bridge.close()


async def _observe(live: LiveBridge) -> str:
    result = await live.execute({"action": "observe"})
    assert result.pop("jpeg") == b"image"
    assert result.keys() == {"ok", "state_id"}
    assert result["ok"] is True
    sid = result["state_id"]
    assert isinstance(sid, str)
    return sid


async def test_answer_only_from_current_pinned_authenticated_controller(host: _Host) -> None:
    """Plain, unrelated and stale to-device events never reach the live handler or the journal."""
    answers: list[AuthenticatedToDeviceEvent] = []
    host.bridge.live_answer = answers.append
    event = AuthenticatedToDeviceEvent(
        source={"content": {}},
        sender=_PIN.user_id,
        type="io.mindroom.desktop.live_session.v1",
        authenticated_sender=AuthenticatedDevice(_PIN.user_id, _PIN.device_id, "curve", _PIN.ed25519),
    )
    await host.bridge.on_to_device_event(event)
    await host.bridge.on_to_device_event(replace(event, type="other"))
    await host.bridge.on_to_device_event(replace(event, sender=BOB))
    host.device.deleted = True
    await host.bridge.on_to_device_event(event)
    assert answers == [event]
    assert not host.bridge._journal.has_pending_responses()


async def test_local_open_requires_exact_grant_controller_account_and_window(host: _Host) -> None:
    """Sharing is not a grant and even computer authority never widens this source."""
    for overrides in (
        {"user_id": BOB},
        {"room_id": ""},
        {"agent_device_id": "OTHER"},
        {"agent_user_id": BOB},
        {"source": {"kind": "display", "display_id": "1"}},
        {"source": {**_SOURCE, "pid": True}},
        {"source": {**_SOURCE, "app_id": "com.example.Other"}},
    ):
        with pytest.raises(ValueError, match="Live desktop"):
            await host.open(**overrides)
    host.bridge.revoke_local_control()
    with pytest.raises(ValueError, match="Live desktop"):
        await host.open()
    host.bridge.grant_local_control(computer=True)
    with pytest.raises(ValueError, match="Live desktop"):
        await host.open(source={**_SOURCE, "app_id": "com.apple.SecurityAgent"})
    host.device.blacklisted = True
    with pytest.raises(ValueError, match="Live desktop"):
        await host.open()
    host.ax.get_app_state.assert_not_called()


@pytest.mark.parametrize("browser", [False, True])
async def test_live_recovery_never_bypasses_unwinding_input_or_browser_escape(host: _Host, *, browser: bool) -> None:
    """Neither a still-running worker nor an outstanding browser requery admits a fresh prompt."""
    live = await host.open()
    bridge = host.bridge
    key = bridge._primary_controller_key()
    with bridge._active_control_scope(key, "browser_setup" if browser else None):
        bridge._on_physical_escape()
        live.cancel()
        with pytest.raises(ValueError, match="Live desktop"):
            await host.open()
    if browser:
        with pytest.raises(ValueError, match="Live desktop"):
            await host.open()
        assert bridge._is_controller_interrupted(key, "browser")
    host.gate.assert_awaited_once()


async def test_observe_and_consume_exact_window_once_without_olm_or_journal(
    host: _Host,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only fixed, confirmed commands can act, using normalized coordinates on the retained window."""
    host.approve(monkeypatch)
    live = await host.open()
    assert live.controller == _PIN
    sid = await _observe(live)
    assert host.ax.get_app_state.call_args.kwargs["window_id"] == 24
    assert not host.bridge._observations.input_destination(sid)
    command = {**_CLICK, "state_id": sid}
    assert await live.execute(command) == {"ok": True}
    assert host.click.call_args.args == (42, 100, 649)
    assert host.click.call_args.kwargs["window_id"] == 24
    assert host.pin_query.await_count == 2
    assert not (await live.execute(command))["ok"]
    assert host.click.call_count == 1
    destination = host.ax.prepare_fallback.call_args.args[0]
    assert (destination.validation, destination.pinned_window_id) == ("same_window", 24)
    assert not host.bridge._queued_commands()
    assert not host.bridge._journal.has_pending_responses()
    host.ax.screenshot.assert_not_called()


async def test_no_unconfirmed_or_unscoped_command(host: _Host) -> None:
    """There is no fallback to unconfirmed input if the optional native capability is absent."""
    live = await host.open()
    sid = await _observe(live)
    for params in ({"action": "keypress"}, {**_CLICK, "confirm": False}, {**_CLICK, "x": True}, {**_CLICK, "y": 1001}):
        assert not (await live.execute({**params, "state_id": sid}))["ok"]
    assert not (await live.execute({**_CLICK, "state_id": sid}))["ok"]
    host.click.assert_not_called()


@pytest.mark.parametrize("loss", ["time", "future", "layout", "pid", "sheet", "lock", "regrant", "pin", "escape"])
async def test_guard_before_dispatch(host: _Host, monkeypatch: pytest.MonkeyPatch, loss: str) -> None:
    """Neither elapsed time, a changed target nor replacement authority may reuse an observation."""
    host.approve(monkeypatch)
    live = await host.open()
    sid = await _observe(live)
    if loss == "time":
        host.now += 3.1
    elif loss == "future":
        host.now -= 1
    elif loss == "layout":
        host.layout = (replace(host.layout[0], display_id="2"),)
    elif loss == "pid":
        host.capture = replace(host.capture, process_id=None)
    elif loss == "sheet":
        host.capture = replace(host.capture, allow_xpc_panel=True, input_window_id=29)
    elif loss == "lock":
        host.locked = True
    elif loss == "regrant":
        host.bridge.grant_local_control(60)
    elif loss == "pin":
        host.device.ed25519 = "changed"
    else:
        host.bridge._on_physical_escape()
    assert not (await live.execute({**_CLICK, "state_id": sid}))["ok"]
    host.click.assert_not_called()


@pytest.mark.parametrize("loss", ["barge_in", "expiry", "revoke", "layout", "escape"])
async def test_stop_reaches_worker_between_posts(host: _Host, monkeypatch: pytest.MonkeyPatch, loss: str) -> None:
    """Fence a worker between effects without releasing the bridge or approval interlock early."""
    host.approve(monkeypatch)
    live = await host.open()
    sid = await _observe(live)
    started = asyncio.Event()
    resume = threading.Event()
    loop = asyncio.get_running_loop()
    sent: list[str] = []

    def drag(
        pid: int,
        start: tuple[int, int],
        end: tuple[int, int],
        *,
        check: Callable[[tuple[int, int]], None],
        on_post: Callable[[], None],
        **_kwargs: object,
    ) -> None:
        assert pid == 42
        check(start)
        on_post()
        sent.append("down")
        loop.call_soon_threadsafe(started.set)
        assert resume.wait(timeout=5)
        check(end)
        sent.append("move")

    host.drag.side_effect = drag
    task = asyncio.create_task(live.execute({**_CLICK, "action": "drag", "state_id": sid, "end_x": 20, "end_y": 70}))
    try:
        await asyncio.wait_for(started.wait(), timeout=3)
        if loss == "barge_in":
            live.cancel()
            host.dismiss.assert_called_once()
        elif loss == "expiry":
            host.now += 3.1
        elif loss == "revoke":
            host.bridge.revoke_local_control()
        elif loss == "layout":
            host.layout = ()
        else:
            host.bridge._on_physical_escape()
        assert host.bridge._execution_lock.locked()
    finally:
        resume.set()
    result = await task
    assert not result["ok"]
    assert result["action_outcome"] in {"partial", "unknown"}
    assert sent == ["down"]


async def test_barge_in_dismisses_exact_confirmation_and_fences_late_approval(
    host: _Host,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancel bypasses both the occupied bridge lane and the pending confirmation."""
    shown = asyncio.Event()
    host.approve(monkeypatch, shown)
    live = await host.open()
    sid = await _observe(live)
    task = asyncio.create_task(live.execute({**_CLICK, "state_id": sid}))
    await asyncio.wait_for(shown.wait(), timeout=2)
    assert not (await live.execute({"action": "observe"}))["ok"]
    live.cancel()
    live.cancel()
    host.dismiss.assert_called_once()
    result = await asyncio.wait_for(task, timeout=2)
    assert not result["ok"]
    assert result["action_outcome"] == "not_sent"
    assert not live.valid()
    host.click.assert_not_called()


async def test_pin_refresh_cannot_revive_replaced_grant(host: _Host, monkeypatch: pytest.MonkeyPatch) -> None:
    """A grant replaced during the remote key lookup is no longer this session's lease."""
    host.approve(monkeypatch)
    live = await host.open()
    sid = await _observe(live)
    host.pin_query.side_effect = lambda *_: host.bridge.grant_local_control(60)
    assert not (await live.execute({**_CLICK, "state_id": sid}))["ok"]
    assert not live.valid()
    host.click.assert_not_called()


async def test_volatile_frame_and_filtered_errors(host: _Host) -> None:
    """Do not reuse a superseded frame or disclose host exception text to the caller."""
    live = await host.open()
    first = await _observe(live)
    assert first != await _observe(live)
    assert not (await live.execute({**_CLICK, "state_id": first}))["ok"]
    host.ax.get_app_state.side_effect = provider.DesktopProviderError("private-example-window")
    result = await live.execute({"action": "observe"})
    assert not result["ok"]
    assert "private-example-window" not in str(result)
    host.ax.get_app_state.side_effect = RuntimeError("private-example-window")
    with pytest.raises(ValueError, match=r"^Live desktop unavailable\.$"):
        await live.execute({"action": "observe"})
    assert not live.valid()


async def test_live_annotations_are_scoped_and_single_source(
    host: _Host,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the helper can choose a group, target app and fixed-size guide geometry."""
    live = await host.open()
    sid = await _observe(live)
    record = AsyncMock(
        side_effect=lambda prepared, _key: success_response(
            prepared.command,
            result={"private": "not-for-wire", "action_outcome": "completed"},
        ),
    )
    monkeypatch.setattr(host.bridge, "_execute", record)
    annotate = {"action": "annotate", "state_id": sid, "x": 355, "y": 446}
    assert not (await live.execute({**annotate, "label": "x" * 81}))["ok"]
    assert await live.execute(annotate) == {"ok": True}
    prepared = record.await_args.args[0]
    session = prepared.command.session_id
    assert prepared.input_destination.pinned_window_id == 24
    assert prepared.command.parameters == {
        "app": APP_ID,
        "state_id": sid,
        "annotation_id": session,
        "ttl_ms": 10000,
        "primitives": [
            {"kind": "circle", "cx": 355, "cy": 446, "r": 30, "color": "blue", "strokeWidth": 3, "fillAlpha": 0},
        ],
    }
    assert await live.execute({"action": "clear_annotations", "state_id": sid}) == {"ok": True}
    assert record.await_args.args[0].command.parameters == {"annotation_id": session}
    live.cancel()
    host.dismiss.assert_called_once_with(session)


async def test_live_screenshot_uses_real_mac_same_window_revalidation(
    host: _Host,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A screenshot is not an AX tree. Use the real AX state cache and revalidation against fake services."""
    backend, services, workspace = _fake_mac_backend()
    services.attributes["window-1"]["position"] = SimpleNamespace(x=100, y=50)
    services.windows = ["window-1"]
    monkeypatch.setattr(
        "mindroom.desktop.accessibility.macos_skylight.ax_window_id",
        lambda ref: 24 if ref == "window-1" else None,
    )
    monkeypatch.setattr(host.local, "_accessibility", backend)
    host.approve(monkeypatch)
    live = await host.open()
    state = await _observe(live)
    assert not backend._states[state].tree_captured
    assert await live.execute({**_CLICK, "state_id": state}) == {"ok": True}
    assert host.click.call_args.args == (42, 100, 649)
    assert host.click.call_args.kwargs["window_id"] == 24
    state = await _observe(live)
    services.attributes["window-1"]["size"] = SimpleNamespace(width=900, height=600)
    assert not (await live.execute({**_CLICK, "state_id": state}))["ok"]
    assert host.click.call_count == 1
    assert not workspace.applications[0].activation_options
