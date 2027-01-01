"""Desktop relay tests with real audio IPC and GPT-Live; no hardware, provider, or SFU."""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, Mock

import pytest
from livekit import rtc

from mindroom.matrix_rtc import call_manager
from mindroom.matrix_rtc.live_control import live_control_turn
from mindroom.matrix_rtc.live_desktop import delegated_desktop
from mindroom.matrix_rtc.live_voice_agent import LiveVoiceBridge
from mindroom.matrix_rtc.screen_share import ScreenShare
from mindroom.matrix_rtc.voice_agent import CallAgentResponse, LiveVoiceAgentOptions
from mindroom.tool_jobs.execution import agent_tool_middleware
from mindroom.tool_system.invocation import ToolCallContext, run_tool_call
from mindroom.tool_system.runtime_context import tool_runtime_context
from tests import test_matrix_rtc_audio_process as audio
from tests import test_matrix_rtc_call_tools as tools
from tests.test_desktop_live_session import _JPEG, _Link
from tests.test_matrix_rtc_live_voice_sdk import _gpt_live_session, _push_input_silence
from tests.test_matrix_rtc_live_voice_sdk import provider as provider  # noqa: PLC0414

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.matrix_rtc.audio_process import ProcessLiveVoiceBridge
    from tests.test_matrix_rtc_live_voice_sdk import _ProviderHTTP

_TOPIC = "mindroom.desktop.live.v1"
_IDENTITY = "@alice:example.org:CHAT"
_SHARE = "8cb9e89d-da5a-48cc-bf64-7838631332c5"
_PUBLICATION = ScreenShare("!r:x", "@alice:example.org", "CHAT", _SHARE, "TR_screen")
pytestmark = pytest.mark.usefixtures("provider")


class _Room(rtc.EventEmitter[str]):
    connection_state = rtc.ConnectionState.CONN_CONNECTED

    def __init__(self) -> None:
        super().__init__()
        self.peer = SimpleNamespace(identity=_IDENTITY)
        self.remote_participants = {_IDENTITY: self.peer}
        self.publish = AsyncMock()
        self.local_participant = SimpleNamespace(publish_data=self.publish, set_track_subscription_permissions=Mock())
        self.disconnect = AsyncMock()

    def packet(self, **fields: object) -> rtc.DataPacket:
        """Use the pinned SDK's actual data event type."""
        body = {"v": 1, "share_id": _SHARE, "packet": "YQ==", **fields}
        return rtc.DataPacket(json.dumps(body).encode(), rtc.DataPacketKind.KIND_RELIABLE, self.peer, _TOPIC)


@pytest.fixture
def room(monkeypatch: pytest.MonkeyPatch) -> _Room:
    """Use the existing headless provider fixture and socketpair harness."""
    room = _Room()

    def factory(local_identity: str, e2ee_enabled: bool) -> LiveVoiceBridge:
        media = LiveVoiceBridge(local_identity=local_identity, e2ee_enabled=e2ee_enabled)
        media._room = room
        if e2ee_enabled:
            monkeypatch.setattr(media, "data_encryption_ready", lambda: True)
        return media

    monkeypatch.setattr(audio, "FakeLiveBridge", factory)
    return room


def _options(respond: AsyncMock | None = None) -> LiveVoiceAgentOptions:
    return LiveVoiceAgentOptions(
        get_instructions=AsyncMock(return_value="Delegate."),
        model="gpt-live-1",
        api_key="test-key",
        voice="marin",
        respond=respond or AsyncMock(return_value=CallAgentResponse("Done.")),
        screen_available=lambda: True,
    )


@pytest.mark.asyncio
async def test_only_current_reliable_peer_share_crosses_ipc(room: _Room) -> None:
    """Both directions pin the participant, share, and registration, never broadcasting."""
    seen: list[str | None] = []
    async with audio.proxy_bridge() as (bridge, media, children):
        bridge.set_participant_identities(frozenset({_IDENTITY}))
        await bridge.start_agent(_options())
        await _start_screen(bridge, cast("LiveVoiceBridge", media[0]), room)
        send = bridge.bind_desktop(seen.append, identity=_IDENTITY, share_id=_SHARE)
        send("YQ==")
        send("Yg==")
        await audio._until(lambda: room.publish.await_count == 2)
        for call, packet in zip(room.publish.await_args_list, ("YQ==", "Yg=="), strict=True):
            assert call.kwargs == {"topic": _TOPIC, "reliable": True, "destination_identities": [_IDENTITY]}
            assert json.loads(call.args[0]) == {"v": 1, "share_id": _SHARE, "packet": packet}
        wrong = room.packet()
        wrong.kind = rtc.DataPacketKind.KIND_LOSSY
        room.emit("data_received", wrong)
        wrong = room.packet()
        wrong.topic = "elsewhere"
        room.emit("data_received", wrong)
        wrong = room.packet()
        wrong.participant = SimpleNamespace(identity=_IDENTITY)
        room.emit("data_received", wrong)
        wrong = room.packet()
        wrong.data = b'{"share_id":"other",' + wrong.data[1:]
        room.emit("data_received", wrong)
        for bad in (room.packet(share_id="other"), room.packet(v=True), room.packet(packet="!"), room.packet(extra=1)):
            room.emit("data_received", bad)
        oversized = room.packet()
        oversized.data += b" " * 12_800
        room.emit("data_received", oversized)
        room.emit("data_received", room.packet())
        await audio._until(lambda: bool(seen))
        assert seen == ["YQ=="]

        delayed = next(iter(room._events["data_received"]))
        room.emit("data_received", room.packet())  # In flight across the old socket binding.
        replacement = bridge.bind_desktop(seen.append, identity=_IDENTITY, share_id=_SHARE)
        assert seen == ["YQ==", None]
        with pytest.raises(RuntimeError):
            send("YQ==")
        replacement("Yw==")
        await audio._until(lambda: room.publish.await_count == 3)
        delayed(room.packet())
        children[0].kill()
        await audio._until(lambda: len(seen) > 2)
        assert seen == ["YQ==", None, None]
        with pytest.raises(RuntimeError):
            replacement("YQ==")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "loss",
    ["roster", "vacate", "screen", "participant_connected", "reconnecting", "publish", "overflow"],
)
async def test_loss_fences_desktop_not_voice(room: _Room, loss: str) -> None:
    """No roster grace, silent overflow, or resurrected sender."""
    seen: list[str | None] = []
    async with audio.proxy_bridge() as (bridge, media, children):
        bridge.set_participant_identities(frozenset({_IDENTITY}))
        await bridge.start_agent(_options())
        await _start_screen(bridge, cast("LiveVoiceBridge", media[0]), room)
        send = bridge.bind_desktop(seen.append, identity=_IDENTITY, share_id=_SHARE)
        send("YQ==")
        await audio._until(lambda: room.publish.called)
        if loss == "roster":
            bridge.set_participant_identities(frozenset({_IDENTITY, "another"}))
        elif loss == "screen":
            bridge.close_desktop()
            await audio._until(lambda: not room._events.get("data_received"))
        elif loss == "vacate":
            bridge.vacate_roster()
        elif loss == "publish":
            room.publish.side_effect = RuntimeError("failed")
            send("Yg==")
        elif loss == "overflow":
            with pytest.raises(RuntimeError):
                send("YQ==" * 3001)
        elif loss == "participant_connected":
            other = SimpleNamespace(identity="another", track_publications={})
            room.remote_participants[other.identity] = other
            room.emit(loss, other)
        else:
            room.emit(loss)
        if loss not in {"roster", "vacate", "overflow"}:
            await audio._until(lambda: bool(seen))
        assert seen == [None]
        with pytest.raises(RuntimeError):
            send("YQ==")
        assert children[0].running()


@pytest.mark.asyncio
async def test_slow_publication_cannot_queue_unbounded_work(room: _Room) -> None:
    """A stuck SFU publish invalidates its sender and discards the queue without blocking audio."""
    seen: list[str | None] = []

    async def stall(*_args: object, **_kwargs: object) -> None:
        await asyncio.Event().wait()

    room.publish.side_effect = stall
    async with audio.proxy_bridge() as (bridge, media, children):
        bridge.set_participant_identities(frozenset({_IDENTITY}))
        await bridge.start_agent(_options())
        await _start_screen(bridge, cast("LiveVoiceBridge", media[0]), room)
        send = bridge.bind_desktop(seen.append, identity=_IDENTITY, share_id=_SHARE)
        send("YQ==")
        await audio._until(lambda: room.publish.called)
        for _ in range(100):
            send("YQ==")
        await audio._until(lambda: bool(seen))
        assert seen == [None]
        assert room.publish.await_count == 1
        assert children[0].running()
        with pytest.raises(RuntimeError):
            send("Yg==")


@pytest.mark.asyncio
@pytest.mark.parametrize("timed", [True, False], ids=["transcript-gap", "untimed-with-audio"])
async def test_provider_barge_in_invalidates_queued_work_and_sends_priority_cancel(
    room: _Room,
    provider: _ProviderHTTP,
    timed: bool,
) -> None:
    """The first request works. Speech over it fences that turn and its queue before a rebind."""
    active: list[bool] = []
    release = asyncio.Event()
    async with audio.proxy_bridge() as (bridge, media, children):
        bridge.set_participant_identities(frozenset({_IDENTITY}))

        async def respond(*_args: object) -> CallAgentResponse:
            active.append(bridge.current_desktop_turn())
            await release.wait()
            active.append(bridge.current_desktop_turn())
            return CallAgentResponse("Reply.")

        await bridge.start_agent(_options(AsyncMock(side_effect=respond)))
        await provider.socket.next_event("session.start")
        await _start_screen(bridge, cast("LiveVoiceBridge", media[0]), room)
        seen: list[str | None] = []

        def receive(packet: str | None) -> None:
            seen.append(packet)
            if packet == "":
                send("Yw==")  # Authenticated final cancel supplied synchronously by the owner.

        send = bridge.bind_desktop(receive, identity=_IDENTITY, share_id=_SHARE)
        send("YQ==")
        await audio._until(lambda: room.publish.called)
        provider.socket.feed(
            {
                "type": "session.input_transcript.delta",
                "delta": "Go.",
                **({"start_ms": 0, "end_ms": 100} if timed else {}),
            },
        )
        for request in ("first", "queued"):
            provider.socket.feed(
                {"type": "session.delegation.created", "delegation": {"id": request, "target": "client"}},
            )
        await audio._until(lambda: bool(active))
        assert active == [True]
        if not timed:
            _push_input_silence(_gpt_live_session(cast("LiveVoiceBridge", media[0])))
        provider.socket.feed(
            {
                "type": "session.input_transcript.delta",
                "delta": "Stop.",
                **({"start_ms": 2000, "end_ms": 2100} if timed else {}),
            },
        )
        await audio._until(lambda: room.publish.await_count == 2)
        assert seen == [""]
        assert json.loads(room.publish.await_args.args[0])["packet"] == "Yw=="
        send("ZA==")
        await audio._until(lambda: room.publish.await_count == 3)
        release.set()
        await audio._until(lambda: len(active) == 4)
        assert active == [True, False, False, False]
        provider.socket.feed(
            {"type": "session.input_transcript.delta", "delta": "New.", "start_ms": 5000, "end_ms": 5200},
        )
        provider.socket.feed({"type": "session.delegation.created", "delegation": {"id": "new", "target": "client"}})
        await audio._until(lambda: len(active) == 6)
        assert active[-2:] == [True, True]
        assert children[0].running()


@pytest.mark.asyncio
@pytest.mark.parametrize("encrypted", [True, False])
@pytest.mark.parametrize(
    ("loss", "native_action"),
    [("speech", None), ("mute", None), ("stop", None), ("stop", "click")],
)
async def test_gpt_live_cancels_a_real_encrypted_desktop_confirmation(  # noqa: PLR0915 - one paired turn lifecycle
    encrypted: bool,
    loss: str,
    native_action: str | None,
    room: _Room,
    provider: _ProviderHTTP,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Synthetic media/Olm and local UI, real call callback, SDK speech, IPC, AEAD, tool policy and bridge."""
    link = _Link(monkeypatch)
    shown = asyncio.Event()
    link.host.approve(monkeypatch, shown)
    paths = tools.test_runtime_paths(tmp_path)
    config = tools._ollama_config(
        paths,
        tools=["desktop", "calculator"],
        include_default_tools=False,
        memory_backend="none",
    )
    runtime = tools._runtime_context(config=config, runtime_paths=paths, target=tools._room_target())
    build = tools._cached_call_build(config, paths, runtime)
    call = ToolCallContext(run_id="turn", session_id="call", user_id=link.share.user_id)
    seen: list[bool] = []

    async def respond(*_args: object) -> CallAgentResponse:
        with tool_runtime_context(runtime):
            async with live_control_turn(
                delegated_desktop.get(),
                build,
                call,
                allowed=lambda _: True,
                share=bridge.current_screen_share,
                received=lambda: bool(seen),
                native_action=native_action,
            ) as (selected, window):
                assert window
                if native_action is not None:
                    assert set(selected.spec.model_functions) == {"desktop_control"}
                    tool = selected.spec.model_functions["desktop_control"]
                    assert tool.parameters["properties"]["action"]["enum"] == ["click"]
                    not_yet = await tool.entrypoint(action="click", x=5, y=20)
                    assert "No action sent" in not_yet
                    assert not shown.is_set()
                image = window()
                assert image
                seen.append(image.content == _JPEG)
                if native_action is not None:
                    mismatched = await selected.spec.model_functions["desktop_control"].entrypoint(
                        action="drag",
                        x=5,
                        y=20,
                        end_x=25,
                        end_y=40,
                    )
                    assert "No action sent" in mismatched
                if len(seen) == 1:
                    await run_tool_call(
                        selected.spec.model_functions["desktop_control"],
                        {"action": "click", "x": 5, "y": 20},
                        call,
                        middleware=agent_tool_middleware(selected),
                    )
                return CallAgentResponse("Done.")

    def publish(payload: bytes, **_: object) -> None:
        link.helper.packet(json.loads(payload)["packet"])

    room.publish.side_effect = publish
    async with audio.proxy_bridge(encrypted=encrypted) as (bridge, media, children):
        bridge.set_participant_identities(frozenset({_IDENTITY}))
        await bridge.start_agent(_options(AsyncMock(side_effect=respond)))
        await provider.socket.next_event("session.start")
        share = link.share
        with pytest.raises(RuntimeError, match="transport unavailable"):
            bridge.bind_desktop(Mock(), identity=share.identity, share_id=share.share_id)
        await _start_screen(bridge, cast("LiveVoiceBridge", media[0]), room, share)
        _bind_active_call(bridge, link, paths, monkeypatch)
        link.receive = lambda packet: (
            room.emit("data_received", room.packet(packet=packet)) if packet else bridge.close_desktop()
        )
        try:
            await asyncio.wait_for(link.helper.open(), 3)
            provider.socket.feed(
                {"type": "session.input_transcript.delta", "delta": "Click.", "start_ms": 0, "end_ms": 100},
            )
            provider.socket.feed(
                {"type": "session.delegation.created", "delegation": {"id": "one", "target": "client"}},
            )
            await asyncio.wait_for(shown.wait(), 3)
            if loss == "speech":
                await _steer(provider, link, seen)
            else:
                await _lose_screen(bridge, room, link, share, loss, monkeypatch)
            link.host.click.assert_not_called()
            assert children[0].running()
            assert link.olm.await_count == 2
            assert "sentinel" not in repr(link.messages)
        finally:
            link.helper.close()
            link.host.bridge.close()


async def _steer(provider: _ProviderHTTP, link: _Link, seen: list[bool]) -> None:
    provider.socket.feed(
        {"type": "session.input_transcript.delta", "delta": "Wait.", "start_ms": 2000, "end_ms": 2200},
    )
    await audio._until(lambda: link.host.dismiss.called)
    provider.socket.feed(
        {"type": "session.delegation.created", "delegation": {"id": "two", "target": "client"}},
    )
    await audio._until(lambda: len(seen) == 2)
    assert seen == [True, True]


async def _start_screen(
    bridge: ProcessLiveVoiceBridge,
    media: LiveVoiceBridge,
    room: _Room,
    share: ScreenShare = _PUBLICATION,
) -> None:
    room.peer.track_publications = {}
    if bridge.media_e2ee:
        room.e2ee_manager = SimpleNamespace(enabled=True)
        media._installed.add(_IDENTITY)
    else:
        room.e2ee_manager = rtc.E2EEManager(0, None)
    bridge.update_screen(share, active=True, allowed=lambda: True)
    await audio._until(lambda: media._screen is not None)
    assert media._screen
    grant = media._screen._consent
    assert grant is not None
    assert grant.share_id == share.share_id
    grant.on_sample(grant.share_id, time.monotonic_ns() // 1_000_000)
    await audio._until(lambda: bridge.current_screen_share() is share)


async def _lose_screen(
    bridge: ProcessLiveVoiceBridge,
    room: _Room,
    link: _Link,
    share: ScreenShare,
    loss: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cipher = link.helper._cipher
    assert cipher
    decrypt = cipher.open
    received = []

    def record(packet: str) -> dict[str, object]:
        body = decrypt(packet)
        received.append(body)
        return body

    monkeypatch.setattr(cipher, "open", record)
    publication = SimpleNamespace(sid=share.track_sid)
    if loss == "mute":
        room.emit("track_muted", room.peer, publication)
        assert not room._events.get("data_received")  # Immediate revocation before IPC round trip.
    else:
        bridge.update_screen(share, active=False, allowed=lambda: True)
    async with asyncio.timeout(1):  # Not the helper's 1.5 s watchdog.
        await audio._until(lambda: link.helper.closed)
    room.emit("track_unsubscribed", None, publication, room.peer)
    bridge.update_screen(share, active=False, allowed=lambda: True)
    assert bridge.current_screen_share() is None
    assert received == [{"close": True}]
    link.host.dismiss.assert_called_once()


def _bind_active_call(
    bridge: ProcessLiveVoiceBridge,
    link: _Link,
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = object.__new__(call_manager.CallManager)
    manager._agent_name = tools.AGENT
    manager._client = link.agent._client
    manager._background_tasks = set()
    manager._runtime_paths = paths
    manager._shutting_down = False
    manager._departed_rooms = set()
    manager._observes_call_room = lambda _room_id: True
    session = SimpleNamespace(
        deps=SimpleNamespace(bridge=bridge),
        members=(link.share,),
        e2ee_enabled=bridge.media_e2ee,
    )
    manager._rooms = {
        link.share.room_id: SimpleNamespace(
            room=SimpleNamespace(encrypted=bridge.media_e2ee),
            session=session,
            requester_id=link.share.user_id,
            screen_revision=0,
        ),
    }
    monkeypatch.setattr(manager, "is_authorized_call_member", Mock(return_value=True))
    monkeypatch.setattr(call_manager, "single_paired_desktop", link.pairing)
    monkeypatch.setattr(link.agent, "offer", manager.on_to_device_event)


@pytest.mark.asyncio
async def test_binding_ack_is_local_and_cannot_resurrect_lost_listener(
    room: _Room,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Losing a reader wakes the waiter, even if its child sends a belated ACK during the next bind."""
    seen: list[str | None] = []
    async with audio.proxy_bridge() as (bridge, media, children):
        bridge.set_participant_identities(frozenset({_IDENTITY}))
        await bridge.start_agent(_options())
        await _start_screen(bridge, cast("LiveVoiceBridge", media[0]), room)
        with monkeypatch.context() as delayed:
            delayed.setattr(bridge, "_send", Mock())
            bridge.bind_desktop(seen.append, identity=_IDENTITY, share_id=_SHARE)
            old = bridge._binding
            assert old
            opening = asyncio.create_task(bridge.wait_desktop_bound())
            await asyncio.sleep(0)
            bridge.close_desktop()
            bridge.bind_desktop(seen.append, identity=_IDENTITY, share_id=_SHARE)
            bridge._receive_desktop(old, ":bound")
            assert not await asyncio.wait_for(opening, 1)
            assert bridge._bound
            assert not bridge._bound.is_set()
            bridge.close_desktop()
        assert seen == [None, None]
        assert children[0].running()
        assert not room.publish.called
