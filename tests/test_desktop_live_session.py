"""Synthetic encrypted native/helper/agent round trips. No platform, credential store or media service."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from nio import AuthenticatedDevice, AuthenticatedToDeviceEvent

from mindroom.agent_loop.build import AgentBuild
from mindroom.agent_loop.spec import AgentSpec
from mindroom.desktop import live_helper
from mindroom.desktop.configuration import DesktopComputer
from mindroom.desktop.live_helper import LiveHelper
from mindroom.desktop.native_host import _NativeBridgeRuntime, _NativeDesktopHost, _NativeHostDependencies
from mindroom.desktop.native_protocol import NativeProtocolError, encode_native_message, parse_native_request
from mindroom.matrix.device_identity import PinnedMatrixDevice
from mindroom.matrix_rtc import call_tools, live_desktop
from mindroom.matrix_rtc.live_control import live_control_turn
from mindroom.matrix_rtc.live_desktop import LiveDesktop
from mindroom.matrix_rtc.screen_share import ScreenShare
from mindroom.tool_jobs.execution import agent_tool_middleware
from mindroom.tool_system.invocation import ToolCallContext, run_tool_call
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.tool_function import AdaptedToolkit, ToolFunction
from tests import test_matrix_rtc_call_tools as tools
from tests.desktop_helpers import ALICE
from tests.test_desktop_live_bridge import _PIN, _SOURCE, _Host

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from contextvars import Context
    from pathlib import Path

    from mindroom.matrix_rtc.live_desktop import Observation
    from mindroom.tool_system.invocation import ToolCall, ToolNext

pytestmark = pytest.mark.asyncio
_MAC = PinnedMatrixDevice(ALICE, "HELPER", "helper-key")
_JPEG = b"\xff\xd8\xff" + b"private-sentinel" * 3000 + b"\xff\xd9"
_CLICK = {"action": "click", "x": 100, "y": 120}
_BUSY = {"ok": False, "error": "busy"}


_SHARE = ScreenShare("!call:example.org", ALICE, "CHAT", "8cb9e89d-da5a-48cc-bf64-7838631332c5", "TR_sid")


def _event(pin: PinnedMatrixDevice, content: dict[str, object]) -> AuthenticatedToDeviceEvent:
    return AuthenticatedToDeviceEvent(
        source={"content": content},
        sender=pin.user_id,
        type="io.mindroom.desktop.live_session.v1",
        authenticated_sender=AuthenticatedDevice(pin.user_id, pin.device_id, "curve", pin.ed25519),
    )


class _Link:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.host = _Host(monkeypatch)
        monkeypatch.setattr(
            self.host.local,
            "screenshot",
            Mock(return_value=SimpleNamespace(content=_JPEG, mime_type="image/jpeg")),
        )
        self.share = _SHARE
        self.media = Mock()
        self.media.current_screen_share.return_value = self.share
        self.media.current_desktop_turn.return_value = True
        self.media.bind_desktop.side_effect = self.bind
        self.media.wait_desktop_bound = AsyncMock(return_value=True)
        client = Mock(user_id=_PIN.user_id, device_id=_PIN.device_id)
        client.olm.device_store = {
            ALICE: {
                "HELPER": SimpleNamespace(ed25519=_MAC.ed25519, curve25519="curve", deleted=False, blacklisted=False),
            },
        }
        self.computer = DesktopComputer.from_legacy_pin(_MAC)
        self.pairing = Mock(return_value=self.computer)
        self.agent = LiveDesktop(client, self.media, self.pairing, lambda: True)
        self.messages: list[str] = []
        self.parameters = {
            "room_id": self.share.room_id,
            "user_id": self.share.user_id,
            "device_id": self.share.device_id,
            "share_id": self.share.share_id,
            "track_sid": self.share.track_sid,
            "agent_user_id": _PIN.user_id,
            "agent_device_id": _PIN.device_id,
            "source": _SOURCE,
        }
        self.helper = LiveHelper(self.host.bridge, self.parameters, self.emit)
        self.close_after_offer = False
        self.olm = AsyncMock(side_effect=self.send)
        monkeypatch.setattr(live_helper, "send_encrypted_to_device", self.olm)
        monkeypatch.setattr(live_desktop, "send_encrypted_to_device", self.olm)

    def bind(self, receive: Callable[[str | None], None], *, identity: str, share_id: str) -> Callable[[str], None]:
        assert identity == f"{ALICE}:CHAT"
        assert share_id == self.share.share_id
        self.receive = receive
        return self.helper.packet

    def emit(self, packet: str | None) -> None:
        if packet is not None:
            self.messages.append(packet)
        self.receive(packet)

    async def send(
        self,
        _client: object,
        pin: PinnedMatrixDevice,
        *,
        event_type: str,
        content: dict[str, object],
        **_: object,
    ) -> None:
        assert event_type == "io.mindroom.desktop.live_session.v1"
        if pin == _PIN:
            await self.agent.offer(_event(_MAC, content))
            if self.close_after_offer:
                self.helper.close()
        else:
            assert pin == _MAC
            await self.host.bridge.on_to_device_event(_event(_PIN, content))


@pytest.fixture
def link(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Link]:
    """Stop the helper and release its active synthetic lease after each test."""
    pair = _Link(monkeypatch)
    try:
        yield pair
    finally:
        pair.helper.close()
        pair.agent.close()
        pair.host.bridge.close()


async def _interrupt_click(link: _Link, monkeypatch: pytest.MonkeyPatch, image: Observation) -> Mock:
    shown = asyncio.Event()
    link.host.approve(monkeypatch, shown)
    task = asyncio.create_task(link.agent.act(image, _CLICK))
    await asyncio.wait_for(shown.wait(), 2)
    replies = Mock(wraps=link.helper._send)
    monkeypatch.setattr(link.helper, "_send", replies)
    link.agent._transmit({"id": "same-gen", "command": {"action": "observe"}})
    replies.assert_any_call({"id": "same-gen", "result": _BUSY})
    link.agent.interrupt()
    assert (await asyncio.wait_for(task, 1))["error"] == "interrupted"
    link.host.dismiss.assert_called_once()
    link.host.click.assert_not_called()
    assert not link.agent.fresh(image)
    return replies


async def test_paired_encrypted_window_and_barge_in(link: _Link, monkeypatch: pytest.MonkeyPatch) -> None:
    """A real bridge and cipher round trip, interrupt confirmation, then steer a fresh delegation."""
    await asyncio.wait_for(link.helper.open(), 2)
    image = await link.agent.observe()
    assert image
    assert image.jpeg == _JPEG
    assert len(link.messages) > 5
    assert "sentinel" not in repr(link.messages)
    assert "sentinel" not in str(link.olm.await_args_list)
    await _interrupt_click(link, monkeypatch, image)
    assert await link.agent.observe()
    assert link.olm.await_count == 2
    assert not link.host.bridge._journal.has_pending_responses()


async def test_desktop_offer_rejects_a_camera_publication(link: _Link) -> None:
    """A valid window offer cannot borrow a camera publication with the same identity and SID."""
    link.media.current_screen_share.return_value = replace(link.share, source="camera")
    await link.agent.offer(_event(_MAC, link.helper._offer))
    assert link.agent.closed
    link.media.bind_desktop.assert_not_called()
    link.olm.assert_not_awaited()


def _watch_observation_arrival(link: _Link, monkeypatch: pytest.MonkeyPatch) -> asyncio.Future[object]:
    arrived: asyncio.Future[object] = asyncio.get_running_loop().create_future()
    transmit = link.agent._transmit

    def notify(body: dict[str, object]) -> None:
        transmit(body)  # _Link delivers the encrypted packet to the helper synchronously.
        if not arrived.done() and body.get("command") == {"action": "observe"}:
            arrived.set_result(body["id"])

    monkeypatch.setattr(link.agent, "_transmit", notify)
    return arrived


def _pause_dispatch(link: _Link, monkeypatch: pytest.MonkeyPatch, action: str) -> tuple[asyncio.Event, asyncio.Event]:
    paused, resume = asyncio.Event(), asyncio.Event()
    dispatch = link.helper._live._dispatch

    async def hold_dispatch(command: dict[str, object], generation: int) -> dict[str, object]:
        result = await dispatch(command, generation)
        if command.get("action") == action:
            paused.set()
            await resume.wait()
        return result

    monkeypatch.setattr(link.helper._live, "_dispatch", hold_dispatch)
    return paused, resume


@pytest.mark.parametrize("end", ["resume", "timeout", "interrupt", "revoke", "stop"])
async def test_observe_while_interrupted_dispatch_cleans_up(
    link: _Link,
    monkeypatch: pytest.MonkeyPatch,
    end: str,
) -> None:
    """A fresh observation may wait, but never outlive its turn or authorization."""
    if end == "timeout":
        monkeypatch.setattr(live_helper, "_OBSERVATION_REPLY_SECONDS", 0.05)
    await asyncio.wait_for(link.helper.open(), 2)
    image = await link.agent.observe()
    assert image
    cleaning, release = _pause_dispatch(link, monkeypatch, "click")
    try:
        replies = await _interrupt_click(link, monkeypatch, image)
        await asyncio.wait_for(cleaning.wait(), 1)
        work = link.helper._work
        assert work is not None
        # Neither a mutation nor a second observation may enter the waiting slot.
        link.agent._transmit({"id": "mutation", "command": {**_CLICK, "state_id": image.state_id}})
        replies.assert_any_call({"id": "mutation", "result": _BUSY})
        arrived = _watch_observation_arrival(link, monkeypatch)
        observing = asyncio.create_task(link.agent.observe())
        request = await asyncio.wait_for(arrived, 1)
        assert not any(call.args[0].get("id") == request for call in replies.call_args_list)
        link.agent._transmit({"id": "concurrent", "command": {"action": "observe"}})
        replies.assert_any_call({"id": "concurrent", "result": _BUSY})
        if end == "timeout":
            assert await asyncio.wait_for(observing, 1) is None
            assert not work.done()
            replies.assert_any_call({"id": request, "result": _BUSY})
            assert not link.agent.closed
            assert not link.helper.closed
        elif end != "resume":
            {
                "interrupt": link.agent.interrupt,
                "revoke": link.host.bridge.revoke_local_control,
                "stop": link.helper.close,
            }[end]()
    finally:
        release.set()
    await asyncio.wait_for(work, 1)
    fresh = await link.agent.observe() if end == "timeout" else await asyncio.wait_for(observing, 1)
    link.host.click.assert_not_called()
    if end in ("resume", "timeout"):
        assert fresh is not None
        assert fresh.state_id != image.state_id
        assert fresh.jpeg == _JPEG
        assert link.agent.fresh(fresh)
    else:
        assert fresh is None
        assert link.agent.closed == (end != "interrupt")
        link.host.ax.get_app_state.assert_called_once()


async def test_reserved_observation_expires_during_capture(link: _Link, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cleanup can finish within the budget without giving the capture a new reply deadline."""
    loop = asyncio.get_running_loop()
    real_call_later = loop.call_later
    timers: list[tuple[float, Callable[[], object], Mock]] = []

    def call_later(
        delay: float,
        callback: Callable[..., object],
        *args: object,
        context: Context | None = None,
    ) -> asyncio.TimerHandle | Mock:
        if callback != link.helper._expire_reserved_observation:
            return real_call_later(delay, callback, *args, context=context)
        handle = Mock()
        timers.append((delay, callback, handle))
        return handle

    monkeypatch.setattr(loop, "call_later", call_later)
    await asyncio.wait_for(link.helper.open(), 2)
    image = await link.agent.observe()
    assert image
    cleaning, finish_cleanup = _pause_dispatch(link, monkeypatch, "click")
    capturing, finish_capture = _pause_dispatch(link, monkeypatch, "observe")
    try:
        replies = await _interrupt_click(link, monkeypatch, image)
        await asyncio.wait_for(cleaning.wait(), 1)
        work = link.helper._work
        assert work is not None
        arrived = _watch_observation_arrival(link, monkeypatch)
        observing = asyncio.create_task(link.agent.observe())
        request = await asyncio.wait_for(arrived, 1)
        ((delay, callback, handle),) = timers
        assert delay == live_helper._OBSERVATION_REPLY_SECONDS
        finish_cleanup.set()
        await asyncio.wait_for(capturing.wait(), 1)
        assert not handle.cancel.called
        callback()
        assert await asyncio.wait_for(observing, 1) is None
        assert not link.agent.closed
        assert not link.helper.closed
        assert not work.done()
        link.agent._transmit({"id": "still-capturing", "command": {"action": "observe"}})
        replies.assert_any_call({"id": "still-capturing", "result": _BUSY})
    finally:
        finish_cleanup.set()
        finish_capture.set()
    await asyncio.wait_for(work, 1)
    # No late result or JPEG chunks may follow the single busy response.
    assert [call.args[0] for call in replies.call_args_list if call.args[0].get("id") == request] == [
        {"id": request, "result": _BUSY},
    ]
    fresh = await link.agent.observe()
    assert fresh is not None
    assert fresh.jpeg == _JPEG


@pytest.mark.parametrize("loss", ["replay", "roster", "pin", "grant", "escape", "stop"])
async def test_session_loss_never_falls_back(link: _Link, loss: str) -> None:
    """All revocations are terminal for this negotiation, not for the voice connection."""
    await asyncio.wait_for(link.helper.open(), 2)
    image = await link.agent.observe()
    assert image
    if loss == "replay":
        link.receive(link.messages[-1])
    elif loss == "roster":
        link.media.current_screen_share.return_value = None
        link.media.set_screen_listener.call_args.args[0](None)
        link.media.close_desktop.assert_called_once()
        assert link.agent.closed
    elif loss == "pin":
        link.pairing.return_value = None
    elif loss == "grant":
        link.host.bridge.revoke_local_control()
    elif loss == "escape":
        link.host.bridge._on_physical_escape()
    else:
        link.helper.close()
    assert not (await link.agent.act(image, {"action": "click", "x": 5, "y": 6}))["ok"]
    link.host.click.assert_not_called()
    link.media.aclose.assert_not_called()
    assert link.olm.await_count == 2


@pytest.mark.parametrize("mode", ["control", "no_image_receipt", "hidden", "declined", "expired"])
async def test_actual_delegated_tool_routes_only_the_observed_window(
    link: _Link,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """Run both real tool-policy invocations, including refusal, across authenticated bridge dispatch."""
    link.host.approve(monkeypatch)
    await asyncio.wait_for(link.helper.open(), 2)
    ordinary = AsyncMock(side_effect=AssertionError("Do not fall back to Olm commands"))
    functions = tuple(
        ToolFunction(
            name=name,
            registered_toolkit="desktop",
            toolkit="desktop",
            description=name,
            parameters={},
            entrypoint=ordinary,
        )
        for name in ("desktop_read", "desktop_control", "run_desktop_shell")
    )
    toolkit = AdaptedToolkit(name="desktop", instructions=None, functions=functions, model_visible=mode != "hidden")
    calls: list[str] = []

    async def policy(call: ToolCall, next_call: ToolNext) -> object:
        calls.append(call.function.name)
        if mode == "declined":
            return "Denied"
        return await next_call(call.arguments)

    spec = AgentSpec(id="agent", name="agent", model=Mock(), system_messages=(), toolkits=(toolkit,))
    build = AgentBuild(
        spec=spec,
        prompt=Mock(),
        request_template=Mock(),
        history_settings=Mock(),
        surface=Mock(),
        tool_policy=(policy,),
        tool_jobs=None,
    )
    call = ToolCallContext(run_id="run", session_id="voice", user_id=ALICE)
    async with live_control_turn(
        link.agent,
        build,
        call,
        allowed=lambda _: True,
        share=lambda: link.share,
        received=lambda: mode != "no_image_receipt",
    ) as (selected, current):
        assert "desktop_read" not in selected.spec.functions
        assert "run_desktop_shell" not in selected.spec.functions
        if mode in {"hidden", "declined"}:
            assert current is None
            assert not selected.spec.functions
            link.host.ax.get_app_state.assert_not_called()
            return
        assert current
        image = current()
        assert image
        assert image.content == _JPEG
        if mode == "expired":
            link.host.now += 4
        reply = await run_tool_call(
            selected.spec.functions["desktop_control"],
            {"action": "click", "x": 0, "y": 1000},
            call,
            middleware=selected.tool_policy,
        )
        assert reply.succeeded
        assert "sentinel" not in repr(reply)
        assert calls == ["desktop_read", "desktop_control"]
        assert link.host.click.call_count == int(mode == "control")
    assert not current()
    assert build.spec.functions["desktop_control"].entrypoint is ordinary
    ordinary.assert_not_awaited()


@pytest.mark.parametrize("abort", ["denied", "stop", "revoke", "close_before_open", "late_answer"])
async def test_only_physical_confirmation_can_start_either_route(link: _Link, abort: str) -> None:
    """Even a controller with an existing grant cannot initiate or outlive the local prompt."""
    shown = asyncio.Event()
    release = asyncio.Event()

    async def prompt(_entry: object, *, authorized: Callable[[], bool], session_id: str) -> bool:
        assert authorized()
        assert link.host.bridge.live_answer is None
        link.host.dismiss.side_effect = lambda session: release.set() if session == session_id else None
        shown.set()
        await release.wait()
        return abort != "denied"  # Even a raced Yes after stop must not enable this session.

    link.host.gate.side_effect = prompt
    if abort == "close_before_open":
        link.helper.close()
    opening = asyncio.create_task(link.helper.open())
    try:
        if abort != "close_before_open":
            await asyncio.wait_for(shown.wait(), 1)
            link.olm.assert_not_called()
            if abort == "stop":
                link.helper.close()
            elif abort == "revoke":
                link.host.bridge.revoke_local_control()
            elif abort == "late_answer":
                link.close_after_offer = True
                release.set()
            else:
                release.set()
        with pytest.raises(ValueError, match="Live desktop negotiation failed"):
            await asyncio.wait_for(opening, 2)
        if abort != "late_answer":
            link.olm.assert_not_called()
        assert not link.messages
        assert link.host.bridge.live_answer is None
        assert link.helper.closed
        link.host.ax.get_app_state.assert_not_called()
    finally:
        release.set()
        await asyncio.gather(opening, return_exceptions=True)


@pytest.mark.parametrize("terminal", ["stop", "tampered"])
async def test_native_v1_opt_in_and_v2_bound_packet_route(link: _Link, tmp_path: Path, terminal: str) -> None:
    """The real host handles packets while opening, across one explicit account and share only."""
    link.helper.close()
    account = "a" * 64
    runtime = Mock(spec=_NativeBridgeRuntime)
    runtime.live_bridge.return_value = link.host.bridge
    slot = SimpleNamespace(active=True, runtime=runtime, startup_task=None, stop_task=None)
    host = _NativeDesktopHost(
        tools.test_runtime_paths(tmp_path),
        helper_version="test",
        dependencies=_NativeHostDependencies(extension_hub=Mock()),
    )
    slots = Mock(accounts={account: slot})
    slots.resolve.return_value = slot
    host._slots = slots
    sent: list[dict[str, object]] = []
    packets: asyncio.Queue[str] = asyncio.Queue()

    def emit(message: dict[str, object]) -> None:
        sent.append(message)
        assert (message["v"], message["account_key"], message["share_id"]) == (2, account, link.share.share_id)
        if message["type"] == "live_desktop_packet":
            link.emit(str(message["packet"]))

    def bind(receive: Callable[[str | None], None], **_: object) -> Callable[[str], None]:
        link.receive = receive
        return packets.put_nowait

    async def request(action: str, **parameters: object) -> dict[str, object]:
        message = {
            "v": 1,
            "request_id": str(uuid4()),
            "action": "live_desktop_" + action,
            "parameters": {"account_key": account, "share_id": link.share.share_id, **parameters},
        }
        return await host.handle(parse_native_request(encode_native_message(message)))

    host._emit_live = emit
    link.media.bind_desktop.side_effect = bind
    assert "live_desktop_v1" in host.hello()["capabilities"]
    opening = asyncio.create_task(request("open", **link.parameters))
    try:
        async with asyncio.timeout(2):
            packet = await packets.get()
            assert not opening.done()
            assert await request("packet", packet=packet) == {}
            assert await opening == {}
        with pytest.raises(NativeProtocolError):
            await request("close", share_id=str(uuid4()))
        assert host._live
        assert not host._live[2].closed
        if terminal == "stop":
            assert await request("close") == {}
        else:
            # A full-sized candidate must reach AEAD, not fail as a generic 4096 character text field.
            assert await request("packet", packet="A" * 12000) == {}
        assert host._live is None
        assert sent[-1]["type"] == "live_desktop_closed"
    finally:
        if host._live:
            host._live[2].close()
        await asyncio.gather(opening, return_exceptions=True)


@pytest.mark.parametrize("approval", [None, "desktop_read", "desktop_control"])
async def test_cached_agent_build_and_original_policy_are_required_for_live_tools(
    link: _Link,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    approval: str | None,
) -> None:
    """Exercise the actual Desktop registry, cached GPT-Live projection and its normal middleware."""
    link.host.approve(monkeypatch)
    await asyncio.wait_for(link.helper.open(), 2)
    paths = tools.test_runtime_paths(tmp_path)
    config = tools._ollama_config(paths, tools=["desktop"], include_default_tools=False, memory_backend="none")
    if approval:
        config.tool_approval.rules = [tools.ApprovalRuleConfig(match=approval, action="require_approval")]
    runtime = tools._runtime_context(config=config, runtime_paths=paths, target=tools._room_target())
    cache = call_tools._CallAgentCache(
        agent_name=tools.AGENT,
        config=config,
        runtime_paths=paths,
        context=runtime,
        active_model_name=None,
    )
    build, refused = cache._build(knowledge=None, refresh_scheduler=None)
    call = ToolCallContext(run_id="turn", session_id="call", user_id=ALICE)
    with tool_runtime_context(runtime):
        async with live_control_turn(
            link.agent,
            build,
            call,
            allowed=lambda fn: fn.name not in refused,
            share=lambda: link.share,
            received=lambda: True,
        ) as (selected, current):
            if approval:
                assert current is None
                assert "desktop_control" not in selected.spec.model_functions
                link.host.ax.get_app_state.assert_not_called()
                return
            assert current
            image = current()
            assert image
            assert image.content == _JPEG
            tool = selected.spec.model_functions["desktop_control"]
            reply = await run_tool_call(
                tool,
                {"action": "click", "x": 35, "y": 150},
                call,
                middleware=agent_tool_middleware(selected),
            )
            assert reply.succeeded
            link.host.click.assert_called_once()
            assert "sentinel" not in repr(reply)


async def test_takeover_preserves_partial_outcome_and_ends_only_desktop(
    link: _Link,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spec 02's terminal refusal is an outcome, not a safe retry or a new delegation."""
    await asyncio.wait_for(link.helper.open(), 2)
    image = await link.agent.observe()
    assert image
    monkeypatch.setattr(
        link.host.bridge,
        "_execute",
        AsyncMock(
            return_value=SimpleNamespace(
                result={"action_outcome": "partial", "error_code": "user_takeover"},
            ),
        ),
    )
    result = await link.agent.act(image, {"action": "click", "x": 40, "y": 50})
    assert result == {"ok": False, "action_outcome": "partial", "error": "user_takeover"}
    assert link.agent.closed
    assert link.helper.closed
    link.host.dismiss.assert_called_once()
    link.media.aclose.assert_not_called()
