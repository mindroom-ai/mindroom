"""Encrypted live dispatch through real native consent, annotation and PID delivery owners."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock
from uuid import uuid4

import pytest
import pytest_asyncio

from mindroom.desktop import macos_input, os_safety
from mindroom.desktop.bridge import DesktopBridge
from mindroom.desktop.live_helper import LiveHelper
from mindroom.desktop.native_host import _NativeBridgeRuntime, _NativeDesktopHost
from mindroom.desktop.protocol import DesktopProtocolError
from mindroom.desktop.shell import DesktopShellError
from mindroom.matrix_rtc.live_desktop import LiveDesktop
from tests.desktop_helpers import APP_ID, STATE, _command
from tests.test_desktop_live_session import _Link
from tests.test_desktop_macos_input import quartz as quartz  # noqa: PLC0414
from tests.test_desktop_macos_input import skylight as skylight  # noqa: PLC0414
from tests.test_desktop_native_host import _device_paths
from tests.test_desktop_overlay import _ACCOUNT, _rpc

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path
    from types import SimpleNamespace

pytestmark = pytest.mark.asyncio


class _Session:
    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        confirm = DesktopBridge.confirm_live_control
        click = macos_input.click_background
        self.link = _Link(monkeypatch)
        self.link.helper.close()
        monkeypatch.setattr(DesktopBridge, "confirm_live_control", confirm)
        monkeypatch.setattr(macos_input, "click_background", click)
        monkeypatch.setattr(os_safety, "find_visible_protected_security_app", lambda **_: None)
        self.frames: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.host = _NativeDesktopHost(_device_paths(root), helper_version="test")
        self.host._overlays.emit = self.emit
        bridge = self.link.host.bridge
        bridge.approval_interlock = self.host._approval_interlock
        bridge.overlay = self.host._overlays.attach(_ACCOUNT, self.link.host.local)
        self.runtime = _NativeBridgeRuntime(_device_paths(root), Mock())
        self.runtime._session = Mock(live=True, bridge=bridge)

    def emit(self, frame: dict[str, Any]) -> bool:
        assert frame["v"] == 2
        assert frame["account_key"] == _ACCOUNT
        self.frames.put_nowait(frame["command"])
        return True

    async def frame(self, kind: str) -> dict[str, Any]:
        command = await asyncio.wait_for(self.frames.get(), timeout=1)
        assert command["type"] == kind
        return command

    async def event(self, kind: str, **params: object) -> None:
        await self.host.handle(_rpc("overlay_event", account_key=_ACCOUNT, event={"type": kind, **params}))

    async def prompt(self) -> tuple[asyncio.Task[None], str]:
        assert self.runtime.status()["active_action"] is None
        self.link.helper = LiveHelper(self.runtime.live_bridge(), self.link.parameters, self.link.emit)
        opening = asyncio.create_task(self.link.helper.open())
        pill = await self.frame("confirm_show")
        assert "Enable live control" in pill["summary"]
        assert self.link.host.bridge.live_answer is None
        assert self.runtime.status()["active_action"] is None
        return opening, pill["requestId"]

    async def start(self) -> None:
        await self.host.handle(_rpc("set_excluded_windows", window_ids=[11], overlay_available=True))
        opening, token = await self.prompt()
        self.link.olm.assert_not_called()
        await self.event("confirm_result", requestId=token, decision="approve")
        await asyncio.wait_for(opening, 2)
        assert self.link.olm.await_count == 2

    async def reshare(self) -> tuple[asyncio.Task[None], str]:
        link = self.link
        link.helper.close()
        assert link.agent.closed
        link.share = replace(link.share, share_id=str(uuid4()), track_sid="TR_new")
        link.media.current_screen_share.return_value = link.share
        link.parameters.update(share_id=link.share.share_id, track_sid=link.share.track_sid)
        link.agent = LiveDesktop(link.agent._client, link.media, link.pairing, lambda: True)
        return await self.prompt()


@pytest_asyncio.fixture
async def session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[_Session]:
    """Replace the two decision mocks with the authenticated bridge and the helper-owned HUD."""
    live = _Session(tmp_path, monkeypatch)
    try:
        await live.start()
        yield live
    finally:
        live.link.helper.close()
        live.link.agent.close()
        live.link.host.bridge.close()


@pytest.mark.parametrize("end", ["close", "stop", "escape"])
async def test_live_stop_hud_tracks_local_authority(session: _Session, end: str) -> None:
    """Keep Stop available between packets, but never advertise control during opt-in or after Stop."""
    assert session.runtime.status()["active_action"] == "live"
    assert await session.link.agent.observe()
    assert session.runtime.status()["active_action"] == "live"
    if end == "stop":
        assert session.runtime.revoke_control()["active_action"] is None
    elif end == "escape":
        session.link.host.bridge._on_physical_escape()
        assert session.runtime.status()["active_action"] is None
    session.link.helper.close()
    assert session.runtime.status()["active_action"] is None


@pytest.mark.parametrize("decision", ["approve", "cancel", "revoke", "escape"])
async def test_escape_recovery_requires_fresh_live_consent(
    session: _Session,
    quartz: SimpleNamespace,
    skylight: SimpleNamespace,
    decision: str,
) -> None:
    """A new share can opt in, not resume the old session or unblock ordinary desktop input."""
    link = session.link
    bridge = link.host.bridge
    key = bridge._primary_controller_key()
    ordinary = _command(
        "click",
        agent_name="agent",
        parameters={"app": APP_ID, "state_id": STATE.state_id, "x": 1, "y": 2},
    )
    bridge._observations.remember(STATE, ordinary, controller_key=key)
    assert bridge._policy_error(ordinary, key) is None
    old = link.helper._live
    image = await link.agent.observe()
    assert image
    await asyncio.to_thread(bridge._on_physical_escape)
    assert not old.valid()

    opening, token = await session.reshare()
    assert link.olm.await_count == 2
    assert not (await link.helper._live.execute({"action": "observe"}))["ok"]
    assert bridge._policy_error(ordinary, key) == os_safety.USER_INTERRUPTED_ERROR
    await session.event("confirm_result", requestId=token, decision="cancel" if decision == "cancel" else "approve")
    # The decision has arrived, but the task has not resumed yet.
    if decision == "revoke":
        bridge.revoke_local_control()
    elif decision == "escape":
        bridge._on_physical_escape()
    if decision != "approve":
        with pytest.raises(ValueError, match="negotiation failed"):
            await asyncio.wait_for(opening, 2)
        assert link.olm.await_count == 2
        assert bridge._is_controller_interrupted(key, "native")
        assert not skylight.posts
        return

    await asyncio.wait_for(opening, 2)
    click = {"action": "click", "x": 0, "y": 1000}
    assert not (await link.helper._live.execute({**click, "state_id": image.state_id}))["ok"]
    fresh = await link.agent.observe()
    assert fresh
    assert fresh.state_id != image.state_id
    task = asyncio.create_task(link.agent.act(fresh, click))
    action = await session.frame("confirm_show")
    assert not skylight.posts
    await session.event("confirm_result", requestId=action["requestId"], decision="approve")
    assert await task == {"ok": True}
    assert skylight.posts
    assert not quartz.posted
    assert not old.valid()
    assert bridge._policy_error(ordinary, key) == os_safety.USER_INTERRUPTED_ERROR
    with pytest.raises(DesktopProtocolError, match="User interrupted control"):
        bridge._observations.resolve(ordinary, controller_key=key)


@pytest.mark.parametrize(
    ("x", "y", "expected"),
    [
        (980, 20, {"kind": "arrow", "x1": 851, "y1": 86, "x2": 883, "y2": 62}),
        (0, 0, {"kind": "arrow", "x1": 148, "y1": 86, "x2": 100, "y2": 50}),
        (1000, 500, {"kind": "arrow", "x1": 851, "y1": 350, "x2": 899, "y2": 350}),
        (500, 1000, {"kind": "arrow", "x1": 500, "y1": 613, "x2": 500, "y2": 649}),
        (30, 970, {"kind": "circle", "cx": 124, "cy": 631, "r": 18}),
    ],
)
async def test_live_annotation_preserves_target(session: _Session, x: int, y: int, expected: dict[str, object]) -> None:
    """Point from inside the shared window when a centered circle would cross its edge."""
    agent = session.link.agent
    image = await agent.observe()
    assert image
    task = asyncio.create_task(agent.act(image, {"action": "annotate", "x": x, "y": y, "label": "Format"}))
    draw = await session.frame("draw")
    await session.event("annotation_shown", id=draw["id"])
    assert await task == {"ok": True}
    mark, label = draw["primitives"]
    assert mark.items() >= expected.items()
    assert label["text"] == "Format"


@pytest.mark.parametrize("end", ["clear", "interrupt", "late_ack", "layout", "grant"])
async def test_live_annotation_ack_and_lifetime(session: _Session, end: str) -> None:
    """A mark needs a fresh observation up to ACK, not for the rest of its visible TTL."""
    link = session.link
    image = await link.agent.observe()
    assert image
    link.host.now += 2.5
    task = asyncio.create_task(link.agent.act(image, {"action": "annotate", "x": 500, "y": 500, "label": "here"}))
    draw = await session.frame("draw")
    assert draw["ttlMs"] == 10000
    assert draw["primitives"][0].items() >= {"cx": 500, "cy": 350}.items()
    assert not task.done()
    await session.host.handle(_rpc("set_excluded_windows", window_ids=[11, 12], overlay_available=True))
    if end == "late_ack":
        link.host.now += 1
    await session.event("annotation_shown", id=draw["id"])
    result = await task
    if end == "late_ack":
        assert not result["ok"]
    else:
        assert result == {"ok": True}
        link.host.now += 1
        overlay = link.host.bridge.overlay
        assert overlay is not None
        assert overlay._watch is not None
        overlay._watch.cancel()
        overlay._sweep()
        assert session.frames.empty()
        if end == "grant":
            link.host.bridge.grant_local_control(60)  # Replacement clears synchronously.
        elif end == "layout":
            link.host.layout = ()
            assert overlay._watch is not None
            overlay._watch.cancel()
            overlay._sweep()
        elif end == "clear":
            image = await link.agent.observe()
            assert image
            assert await link.agent.act(image, {"action": "clear_annotations"}) == {"ok": True}
        else:
            link.agent.interrupt()
    assert await session.frame("clear") == {"type": "clear", "id": draw["id"]}
    assert not link.host.bridge._journal.has_pending_responses()


@pytest.mark.parametrize("loss", ["none", "pid", "expired", "cancel"])
async def test_live_click_requires_new_approval_and_surviving_native_authority(
    session: _Session,
    quartz: SimpleNamespace,
    skylight: SimpleNamespace,
    loss: str,
) -> None:
    """Reach the real click code; lose the PID, fresh frame or consent before final delivery."""
    link = session.link
    image = await link.agent.observe()
    assert image
    task = asyncio.create_task(link.agent.act(image, {"action": "click", "x": 0, "y": 1000}))
    pill = await session.frame("confirm_show")
    assert (pill["x"], pill["y"]) == (100, 649)
    assert not skylight.activations
    if loss == "pid":
        link.host.capture = replace(link.host.capture, process_id=43)
    elif loss == "expired":
        create = quartz.CGEventCreateMouseEvent

        def expire(source: object, kind: int, point: tuple[int, int], button: int) -> object:
            if kind == 1 and point == (100, 649):
                link.host.now += 3.1
            return create(source, kind, point, button)

        quartz.CGEventCreateMouseEvent = expire
    elif loss == "cancel":
        link.agent.interrupt()
        assert (await session.frame("confirm_cancel"))["requestId"] == pill["requestId"]
        with pytest.raises(DesktopShellError), session.host._approval_interlock.agent_input():
            pytest.fail("Native orderOut has not yet arrived")
    await session.event("confirm_result", requestId=pill["requestId"], decision="approve")
    result = await task
    assert not quartz.posted
    assert not quartz.pid_posted
    assert all(pid == 42 and event["sl_fields"][51] == 24 for pid, event, _ in skylight.posts)
    events = [(event["kind"], event["point"]) for _, event, _ in skylight.posts]
    if loss == "none":
        assert result == {"ok": True}
        assert events[-2:] == [(1, (100, 649)), (2, (100, 649))]
    elif loss == "expired":
        assert not result["ok"]
        assert result["action_outcome"] in {"partial", "unknown"}
        assert events == [(8, (100, 649)), (1, (-1, -1)), (2, (-1, -1))]
    else:
        assert not result["ok"]
        assert not events
        assert not skylight.activations
