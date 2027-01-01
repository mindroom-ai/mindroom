"""A private call from authenticated consent through GPT-Live delegation to paired window dispatch."""

from __future__ import annotations

import asyncio
import base64
import json
import time
from contextlib import AsyncExitStack
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock

import pytest
from livekit.agents.llm import ChatContext
from livekit.plugins.openai.realtime import GPTLiveDelegation, GPTLiveSession
from nio import AuthenticatedDevice, AuthenticatedToDeviceEvent
from structlog.testing import capture_logs

from mindroom.ai import TurnResult
from mindroom.desktop import client as desktop_client
from mindroom.desktop.configuration import DesktopComputer
from mindroom.desktop.live_crypto import LiveHandshake
from mindroom.desktop.protocol import DESKTOP_LIVE_SESSION_EVENT_TYPE
from mindroom.matrix.device_identity import PinnedMatrixDevice
from mindroom.matrix_rtc import call_manager, live_desktop
from mindroom.matrix_rtc.live_relay import LiveRelay
from mindroom.matrix_rtc.live_voice_agent import _LiveDelegationRunner
from mindroom.matrix_rtc.screen_share import NATIVE_SCREEN_SHARE_EVENT, SCREEN_SHARE_EVENT, ScreenShare
from mindroom.matrix_rtc.screen_track import LatestScreenFrame
from mindroom.matrix_rtc.voice_agent import VoiceAgentOptions
from tests import test_matrix_rtc_audio_process as audio
from tests import test_matrix_rtc_call_manager as calls
from tests import test_matrix_rtc_call_tools as tools
from tests import test_matrix_rtc_live_vision as vision
from tests.providers.golden_support import pipeline_provider, responses_events, sse_response
from tests.providers.openai_family_support import openai_family_adapter
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.support.turn_mocks import install_model_providers
from tests.test_desktop_client import _command
from tests.test_matrix_rtc_call_manager import deliver_frame_keys as deliver_frame_keys  # noqa: PLC0414
from tests.test_matrix_rtc_live_relay import _SHARE, _Room
from tests.test_matrix_rtc_live_voice_agent import CommentarySink

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import httpx
    from livekit import rtc

    from mindroom.config.main import Config
    from mindroom.matrix_rtc.audio_process import ProcessLiveVoiceBridge
    from mindroom.matrix_rtc.voice_agent import CallVoiceAgentOptions
    from mindroom.response_turn import ResponseTurnContext
    from tests.providers.golden_support import SentRequest

_CALL = ScreenShare(calls.ROOM_ID, tools.REQUESTER, "ALICEDEV", _SHARE, "TR_shared")
_MAC = PinnedMatrixDevice(tools.REQUESTER, "ALICESECOND", "signing")
_RESERVED_REQUESTS = (
    "MindRoom, ask the agent to click Save, end request.",
    "MindRoom, ask the agent to click Save and Close, end request.",
    "MindRoom, ask the agent to click Save.",
    "Click Save, end request.",
)
_WINDOW = b"\xff\xd8\xffprivate-helper-window\xff\xd9"
_ENCODED = base64.b64encode(_WINDOW).decode()


def _event(kind: str, device: str, **fields: object) -> AuthenticatedToDeviceEvent:
    content = {
        "room_id": _CALL.room_id,
        "device_id": _CALL.device_id,
        "share_id": _CALL.share_id,
        "track_sid": _CALL.track_sid,
        **fields,
    }
    return AuthenticatedToDeviceEvent(
        source={"type": kind, "sender": _CALL.user_id, "content": content},
        sender=_CALL.user_id,
        type=kind,
        authenticated_sender=AuthenticatedDevice(_CALL.user_id, device, "curve", "signing"),
    )


class _Media(audio.FakeLiveBridge):
    """Synthetic publisher with real ordered IPC and LiveKit event callbacks."""

    def bind_desktop(
        self,
        binding: str,
        identity: str,
        share_id: str,
        receive: Callable[[str | None], None],
    ) -> LiveRelay:
        """Expose the same participant to both media and data."""
        self.room = _Room()
        self.room.peer.identity = identity
        self.room.remote_participants = {identity: self.room.peer}
        self.relay = LiveRelay(cast("rtc.Room", self.room), binding, identity, share_id, receive, lambda: True)
        return self.relay

    def sample(self) -> None:
        """Emit a speaker-attributed sample and matching pixel-free heartbeat."""
        stamp = time.monotonic_ns() // 1_000_000
        self.latest = LatestScreenFrame(vision._JPEG, 16, 10, stamp, _CALL.identity, 9, _SHARE, _CALL.track_sid)
        assert self.matched
        self.matched(_SHARE, stamp)


async def _pair(
    manager: call_manager.CallManager,
    media: _Media,
    bridge: ProcessLiveVoiceBridge,
    monkeypatch: pytest.MonkeyPatch,
) -> list[object]:
    """Implement the other authenticated endpoint, never the agent's checks or a native input implementation."""
    answer = AsyncMock()
    monkeypatch.setattr(call_manager, "single_paired_desktop", lambda *_: DesktopComputer.from_legacy_pin(_MAC))
    monkeypatch.setattr(live_desktop, "send_encrypted_to_device", answer)
    keys = LiveHandshake()
    offer = _event(
        DESKTOP_LIVE_SESSION_EVENT_TYPE,
        _MAC.device_id,
        user_id=_CALL.user_id,
        agent_user_id=calls.BOT_USER,
        agent_device_id=calls.BOT_DEVICE,
        helper_device_id=_MAC.device_id,
        source={"kind": "window", "window_id": 24, "app_id": "org.example", "pid": 42},
        key=keys.public_key,
    )
    await manager.on_to_device_event(offer)
    await audio._until(lambda: answer.await_count == 1)
    # No synthetic flush: a peer can ping as soon as the authenticated Olm reply is sent.
    assert media.room._events.get("data_received")
    assert answer.await_args.args[1] == _MAC
    cipher = keys.finish(answer.await_args.kwargs["content"]["key"], offer.source["content"], helper=True)
    commands = []

    def emit(**body: object) -> None:
        media.room.emit("data_received", media.room.packet(packet=cipher.seal(body)))

    def publish(data: bytes, **_kwargs: object) -> None:
        body = cipher.open(json.loads(data)["packet"])
        if "command" not in body:
            return
        commands.append(body["command"])
        if body["command"] == {"action": "observe"}:
            emit(id=body["id"], chunk=_ENCODED)
            emit(id=body["id"], result={"ok": True, "state_id": "private-state"})
        else:
            emit(id=body["id"], result={"ok": True})

    media.room.publish.side_effect = publish
    emit(ready=True)
    await audio._until(lambda: bool(bridge.live_desktop and bridge.live_desktop._ready))
    return commands


def _install_delegate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    bridge: ProcessLiveVoiceBridge,
    mode: str,
) -> list[bytes]:
    sent: list[bytes] = []

    def respond(request: SentRequest) -> httpx.Response:
        sent.append(request.content)
        if mode == "read_only" or len(sent) > 2:
            return vision._reply()
        if mode == "stop" and len(sent) == 1:
            bridge.clear_screen()  # Lost after image delivery, before the model's first action.
        call = {
            "type": "function_call",
            "id": f"fc_{len(sent)}",
            "call_id": f"call_{len(sent)}",
            "name": "desktop_control",
            "arguments": json.dumps({"action": "click", "x": 12, "y": 30}),
        }
        return sse_response(responses_events({"status": "completed", "id": "test", "output": [call]}))

    provider = pipeline_provider(openai_family_adapter(vision._OPENAI, tmp_path, respond), log_dir=tmp_path)
    install_model_providers(monkeypatch, {"default": provider})
    return sent


def _call_config(backend: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, native: bool = False) -> Config:
    paths = test_runtime_paths(tmp_path)
    config = tools._ollama_config(
        paths,
        tools=["desktop", "browser"],
        include_default_tools=False,
        memory_backend="none",
    )
    profiles = {"realtime": calls._config, "cascaded": calls._cascaded_config, "live": calls._live_config}
    config.calls = (calls._live_config(native_video=True) if native else profiles[backend]()).calls
    config.agents[tools.AGENT].rooms = [_CALL.room_id]
    config.agents[tools.AGENT].access = calls._config().agents[tools.AGENT].access
    monkeypatch.setattr("mindroom.credentials.sync.get_api_key_for_service", lambda *_: "test")
    monkeypatch.setattr("mindroom.matrix_rtc.call_backends.request_sfu_grant", AsyncMock(return_value=calls.GRANT))
    return config


@pytest.mark.asyncio
@pytest.mark.usefixtures("deliver_frame_keys")
@pytest.mark.parametrize("encrypted", [True, False])
@pytest.mark.parametrize("mode", ["paired", "stop", "read_only"])
async def test_screen_call_never_replays_pixels_or_falls_back_to_ordinary_desktop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    encrypted: bool,
) -> None:
    """Only the first authorized model step gets a picture; replay and post-Stop turns get no authority."""
    paths = test_runtime_paths(tmp_path)
    config = _call_config("live", tmp_path, monkeypatch)
    monkeypatch.setattr(audio, "FakeLiveBridge", _Media)
    monkeypatch.setattr(call_manager, "send_encrypted_to_device", AsyncMock())
    ordinary = AsyncMock(side_effect=AssertionError("unexpected Olm fallback"))
    monkeypatch.setattr(desktop_client, "send_encrypted_to_device", ordinary)
    client = calls._client()
    sink = CommentarySink()

    def consent(*, active: bool) -> AuthenticatedToDeviceEvent:
        mode_fields = {} if encrypted else {"media_e2ee": False}
        return _event(SCREEN_SHARE_EVENT, _CALL.device_id, v=1, active=active, **mode_fields)

    async with audio.proxy_bridge(encrypted=encrypted) as (bridge, children, _):
        sent = _install_delegate(monkeypatch, tmp_path, bridge, mode)
        support = tools._tool_support(config, paths)
        manager = calls._manager(client, cast("calls.FakeBridge", bridge), tmp_path, config, support)
        try:
            await calls._reconcile_roster(
                manager,
                client,
                calls._room(encrypted=encrypted),
                calls._remote_member_event(),
                calls._remote_member_event(calls.BOT_USER, calls.BOT_DEVICE),
                calls._agent_call_state_event(),
                calls._join_rule_event(),
            )
            media = cast("_Media", children[0])
            await manager.on_to_device_event(consent(active=True))
            await audio._until(lambda: media.matched is not None)
            media.sample()
            await audio._until(lambda: bridge.current_screen_share() == _CALL)
            commands = [] if mode == "read_only" else await _pair(manager, media, bridge, monkeypatch)
            assert media.options
            runner = _LiveDelegationRunner(media.options, cast("GPTLiveSession", sink))
            with capture_logs() as logs:
                runner.user_spoke()
                runner.submit(GPTLiveDelegation(id="one", pending_transcript="Where is it?"), ChatContext.empty())
                await asyncio.gather(*runner._tasks)
                await manager.on_to_device_event(consent(active=False))
                await manager.on_to_device_event(consent(active=True))
                runner.submit(GPTLiveDelegation(id="two", pending_transcript="And now?"), ChatContext.empty())
                await asyncio.gather(*runner._tasks)
                assert not media.closed
                assert [c for c in media.calls if c[0] == "screen"] == [
                    ("screen", _CALL.identity, _SHARE, _CALL.track_sid),
                ]
        finally:
            await manager.shutdown()
    assert sink.results == [("A chart.", "one"), ("A chart.", "two")]
    assert (
        commands
        == {
            "paired": [{"action": "observe"}, {"action": "click", "x": 12, "y": 30, "state_id": "private-state"}],
            "stop": [{"action": "observe"}],
            "read_only": [],
        }[mode]
    )
    ordinary.assert_not_called()
    assert b"private-state" not in b"".join(sent)
    assert (vision._ENCODED if mode == "read_only" else _ENCODED).encode() in sent[0]
    assert b"input_image" not in b"".join(sent[1:])
    assert b"desktop_control" not in json.dumps(json.loads(sent[-1])["tools"]).encode()
    _assert_private(tmp_path, logs, sink.results)


def _assert_private(tmp_path: Path, *records: object) -> None:
    vision._assert_private(tmp_path, records)
    assert _ENCODED not in repr(records)
    assert "private-helper-window" not in repr(records)
    for path in tmp_path.rglob("*"):
        if path.is_file():
            content = path.read_bytes()
            assert _WINDOW not in content
            assert _ENCODED.encode() not in content
            assert b"private-state" not in content


async def _voice_bridge(
    stack: AsyncExitStack,
    backend: str,
    queue: Callable[[float], None],
) -> tuple[calls.FakeBridge, list[audio.FakeLiveBridge]]:
    if backend == "live":
        proxy, media, _ = await stack.enter_async_context(audio.proxy_bridge())
        return cast("calls.FakeBridge", proxy), media

    class Bridge(calls.FakeBridge):
        def set_speaking_rate(self, rate: float) -> None:
            queue(rate)

    return Bridge(), []


async def _invoke_voice_tool(options: CallVoiceAgentOptions | None, prompt: str = "Open Notes.") -> None:
    assert options
    if isinstance(options, VoiceAgentOptions):
        rate = options.tools[tools._tool_names(options.tools).index("set_speaking_rate")]
        assert await rate({"rate": 1.1}) == "Speaking rate set to 1.1x."
    else:
        assert (await options.respond(prompt, None)).text == "ok"
    assert desktop_client.screen_call.get() is None


async def _assert_transport_fenced(router: desktop_client.DesktopResponseRouter) -> None:
    for action in ("get_app_state", "click", "browser_control", "browser_observe", "run_shell", "read_file"):
        with pytest.raises(desktop_client.DesktopRequestError, match="screen-sharing") as blocked:
            await router.request(_MAC, _command(action=action), timeout_seconds=0.1)
        assert blocked.value.action_outcome == "not_sent"


@pytest.mark.asyncio
@pytest.mark.usefixtures("deliver_frame_keys")
@pytest.mark.parametrize(
    ("backend", "native"),
    [("realtime", False), ("cascaded", False), ("live", False), ("live", True)],
)
async def test_screen_intent_fences_every_call_tool_including_earlier_nested_work(
    backend: str,
    native: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real agent admission, realtime tool and voice responders. None can use an ordinary paired route."""
    client = calls._client()
    router = desktop_client.DesktopResponseRouter(client)
    ack = AsyncMock()
    ordinary = AsyncMock(side_effect=AssertionError("ordinary Olm dispatch reached after share intent"))
    monkeypatch.setattr(call_manager, "send_encrypted_to_device", ack)
    monkeypatch.setattr(desktop_client, "send_encrypted_to_device", ordinary)
    release = asyncio.Event()
    tasks: list[asyncio.Task[None]] = []
    offered: list[bool] = []

    async def nested() -> None:
        await release.wait()
        await _assert_transport_fenced(router)

    def queue(_rate: float) -> None:
        tasks.append(asyncio.create_task(nested()))

    async def respond(turn: ResponseTurnContext, *_args: object, **_kwargs: object) -> TurnResult:
        assert turn.reusable_build
        assert not turn.live_vision
        functions = turn.reusable_build.spec.model_functions
        assert any(item.key == "live_caller_authority" for item in turn.system_enrichment_items) is native
        if turn.prompt in _RESERVED_REQUESTS:
            assert not functions  # An unavailable or malformed helper request cannot switch tools.
            await _assert_transport_fenced(router)
        else:
            assert "browser_control" in functions  # Host-only browser use stays possible.
            offered.append("desktop_control" in functions)
            queue(1.1)
        return TurnResult("ok")

    monkeypatch.setattr("mindroom.ai.ai_response", respond)
    async with AsyncExitStack() as stack:
        config = _call_config(backend, tmp_path, monkeypatch, native=native)
        support = tools._tool_support(config, test_runtime_paths(tmp_path))
        bridge, media = await _voice_bridge(stack, backend, queue)
        manager = calls._manager(client, bridge, tmp_path, config, support)
        stack.push_async_callback(manager.shutdown)
        await calls._reconcile_roster(
            manager,
            client,
            calls._room(encrypted=True),
            calls._remote_member_event(),
            calls._remote_member_event(calls.BOT_USER, calls.BOT_DEVICE),
            calls._agent_call_state_event(),
            calls._join_rule_event(),
        )
        options = media[0].options if media else bridge.agent_options
        if native:
            for request in _RESERVED_REQUESTS:
                await _invoke_voice_tool(options, request)
        await _invoke_voice_tool(options)  # Reserved requests cannot fence later voice-only turns.
        for active in (True, False):
            await manager.on_to_device_event(calls._screen_event(_SHARE, active=active))
            await _invoke_voice_tool(options)
        release.set()
        assert len(tasks) == 3
        await asyncio.gather(*tasks)
        ordinary.assert_not_called()
        if backend != "realtime":
            assert offered == [True, False, False]
        ack.assert_awaited_once()
        assert not ack.await_args.kwargs["content"]["active"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("deliver_frame_keys")
@pytest.mark.parametrize(("source", "encrypted"), [("ios_app", False), ("ios_screen", True)])
async def test_ios_grant_uses_the_admitted_parent_key_and_never_changes_the_roster(  # noqa: PLR0915 - one authenticated call lifecycle
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    encrypted: bool,
) -> None:
    """Exercise authenticated Start/Stop, bounded client retry, signed readiness and first-sample age over IPC."""
    share_id = "5bab3a27-9c5f-4a58-b996-38f5462331bf"
    client = calls._client()
    send = AsyncMock()
    monkeypatch.setattr(call_manager, "send_encrypted_to_device", send)
    monkeypatch.setattr(call_manager, "build_call_tools", calls._screen_tools)
    config = _call_config("live", tmp_path, monkeypatch, native=True)
    start_index = {"parent_key_index": 2} if encrypted else {}
    mode = {} if encrypted else {"media_e2ee": False}

    def consent(*, active: bool = True, **overrides: object) -> AuthenticatedToDeviceEvent:
        fields = {"source": source, "share_id": share_id, **(start_index if active else {}), **mode, **overrides}
        return _event(
            NATIVE_SCREEN_SHARE_EVENT,
            _CALL.device_id,
            v=2,
            mode="openai_live_video",
            active=active,
            **fields,
        )

    async with audio.proxy_bridge(encrypted=encrypted) as (bridge, children, _):
        manager = calls._manager(client, cast("calls.FakeBridge", bridge), tmp_path, config)
        try:
            room = calls._room(encrypted=encrypted)
            parent = calls._remote_member_event()
            private_pair = (
                calls._remote_member_event(calls.BOT_USER, calls.BOT_DEVICE),
                calls._agent_call_state_event(),
                calls._join_rule_event(),
            )
            await calls._reconcile_roster(
                manager,
                client,
                room,
                parent,
                *private_pair,
            )
            child = children[0]
            assert child.options is not None
            assert child.options.native_video
            stopped = "0c34c939-49fd-4d76-bb76-ba5e22dd9786"
            await manager.on_to_device_event(consent(active=False, share_id=stopped))
            if encrypted:
                await manager.on_to_device_event(consent())  # No caller key yet.
                await manager.on_to_device_event(calls._frame_key_event(device_id="ALICESECOND"))
                await manager.on_to_device_event(calls._sdk_45_frame_key_event(_CALL.device_id, b"B" * 16, 1))
                await manager.on_to_device_event(consent())  # A valid but different caller slot is insufficient.
                await manager.on_to_device_event(calls._frame_key_event())
                # A renewal extends the same membership; the client need not resend its installed key.
                renewal = calls._remote_member_event(
                    created_ts=parent["origin_server_ts"],
                    expires_ms=parent["content"]["expires"] * 2,
                )
                await calls._reconcile_roster(manager, client, room, renewal, *private_pair)
            await manager.on_to_device_event(consent(share_id=stopped))
            await bridge.connect(calls.GRANT)  # Drain ordered parent -> child IPC before checking refusals.
            assert child.native_ready is None
            send.assert_not_called()
            await manager.on_to_device_event(consent())
            await audio._until(lambda: child.native_ready is not None)
            assert child.native_ready is not None
            assert child.matched is not None
            expected_key = bytes.fromhex("cd514e6d2683c89071b11b95eeeb92cfb122ac9af98e05f1b5afdb6f10f9f747")
            assert child.sender_key == (expected_key if encrypted else None)
            assert [c for c in child.calls if c[0] == "native_screen"] == [
                ("native_screen", _CALL.identity, share_id, _CALL.track_sid, 1, source),
            ]
            assert {c[1] for c in child.calls if c[0] == "roster"} == {frozenset({_CALL.identity})}
            assert {c[1] for c in child.calls if c[0] == "key"} <= {
                _CALL.identity,
                f"{calls.BOT_USER}:{calls.BOT_DEVICE}",
            }
            child.native_ready()
            await audio._until(lambda: send.await_count == 1)
            assert bridge.current_screen_share() is None
            child.matched(share_id, time.monotonic_ns() // 1_000_000)
            await audio._until(lambda: send.await_count == 2)
            share = bridge.current_screen_share()
            assert share == ScreenShare(
                _CALL.room_id,
                _CALL.user_id,
                _CALL.device_id,
                share_id,
                _CALL.track_sid,
                source,
            )
            if encrypted:
                await manager.on_to_device_event(calls._frame_key_event())  # Exact resends don't revoke.
                assert bridge.current_screen_share() is share
                await manager.on_to_device_event(calls._sdk_45_frame_key_event(_CALL.device_id, b"C" * 16, 2))
            else:
                await manager.on_to_device_event(consent(active=False, source="ios_screen"))
                assert bridge.current_screen_share() is share
                await manager.on_to_device_event(consent(active=False))
            assert bridge.current_screen_share() is None
            await manager.on_to_device_event(consent())  # A replay never resumes pixels after loss.
            await audio._until(lambda: send.await_count == 3)
            assert not child.closed
            for sent, kind, active in zip(
                send.await_args_list,
                ("ready", "ack", "ack"),
                (True, True, False),
                strict=True,
            ):
                assert sent.args[1] == PinnedMatrixDevice(_CALL.user_id, _CALL.device_id, "signing")
                assert sent.kwargs["event_type"] == f"io.mindroom.screen_share_{kind}.v2"
                assert sent.kwargs["content"] == {
                    "v": 2,
                    "mode": "openai_live_video",
                    "source": source,
                    "room_id": _CALL.room_id,
                    "device_id": calls.BOT_DEVICE,
                    "share_id": share_id,
                    "track_sid": _CALL.track_sid,
                    "active": active,
                }
        finally:
            await manager.shutdown()
