"""Tests for the failure-safe LiveKit voice bridge teardown."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from livekit import rtc
from livekit.agents import APIConnectionError, APIStatusError, CloseReason, llm
from livekit.agents.metrics.usage import AgentSessionUsage, LLMModelUsage, TTSModelUsage
from livekit.agents.voice import io as agents_io
from openai import AsyncOpenAI
from structlog.testing import capture_logs

from mindroom.matrix_rtc.focus import SfuGrant
from mindroom.matrix_rtc.voice_agent import (
    CallAgentResponse,
    CascadedVoiceAgentOptions,
    CascadedVoiceBridge,
    RealtimeCallUsage,
    RealtimeVoiceBridge,
    SpeechServiceOptions,
    VoiceAgentOptions,
    _AudioFrameStream,
    _AuthorizedParticipantAudioInput,
    _build_mindroom_llm,
    _describe_voice_error,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable


@pytest.mark.asyncio
async def test_bridge_connect_disables_automatic_sfu_subscriptions(monkeypatch: pytest.MonkeyPatch) -> None:
    """The SDK cannot select or subscribe an unverified participant by default."""

    class FakeRoom:
        def __init__(self) -> None:
            self.local_participant = MagicMock()
            self.options = None

        async def connect(self, _url: str, _jwt: str, options: object) -> None:
            self.options = options

    room = FakeRoom()
    monkeypatch.setattr("livekit.rtc.Room", lambda: room)
    bridge = RealtimeVoiceBridge(local_identity="@bot:example.org:BOTDEV", e2ee_enabled=False)

    await bridge.connect(SfuGrant(url="wss://sfu.example.org", jwt="jwt"))

    assert room.options is not None
    assert room.options.auto_subscribe is False
    assert room.options.connect_timeout is not None


@pytest.mark.asyncio
async def test_bridge_e2ee_uses_matrix_compatible_hkdf(monkeypatch: pytest.MonkeyPatch) -> None:
    """Raw MatrixRTC keys derive the same AES key as Element Call's Web Crypto path."""

    class FakeRoom:
        def __init__(self) -> None:
            self.local_participant = MagicMock()
            self.options = None

        async def connect(self, _url: str, _jwt: str, options: object) -> None:
            self.options = options

        def on(self, _event: str, callback: object) -> object:
            return callback

    room = FakeRoom()
    monkeypatch.setattr("livekit.rtc.Room", lambda: room)
    bridge = RealtimeVoiceBridge(local_identity="@bot:example.org:BOTDEV", e2ee_enabled=True)

    await bridge.connect(SfuGrant(url="wss://sfu.example.org", jwt="jwt"))

    assert room.options is not None
    assert room.options.e2ee is None
    provider = room.options.encryption.key_provider_options
    assert provider.key_derivation_function == rtc.KeyDerivationFunction.HKDF
    derived = HKDF(
        algorithm=hashes.SHA256(),
        length=16,
        salt=provider.ratchet_salt,
        info=bytes(128),
    ).derive(bytes(range(16)))
    # Captured from the Web Crypto HKDF derivation used by LiveKit JS.
    assert derived.hex() == "4086b4641064e1ae8b63d4eb83ad3e7e"


_OWN = "@bot:example.org:BOTDEV"
_ALICE = "@alice:example.org:ALICEDEV"


class _FakeCryptor:
    def __init__(self, participant_identity: str, track_sid: str, log: list[tuple[object, ...]]) -> None:
        self.participant_identity = participant_identity
        self.track_sid = track_sid
        # LiveKit creates every sender cryptor on key index 0.
        self.key_index = 0
        self.key_indices: list[int] = []
        self._log = log

    def set_key_index(self, key_index: int) -> None:
        self.key_index = key_index
        self.key_indices.append(key_index)
        self._log.append(("index", self.track_sid, key_index))


class _FakeE2EERoom:
    """A LiveKit room whose E2EE manager keeps per-identity key slots and sender key indices."""

    def __init__(self) -> None:
        self.local_participant = MagicMock()
        self.local_participant.track_publications = {}
        self.cryptors: list[_FakeCryptor] = []
        self.slots: dict[tuple[str, int], bytes] = {}
        self.log: list[tuple[object, ...]] = []
        self.listeners: dict[str, list[Callable[..., object]]] = {}
        self.disconnect = AsyncMock()
        self.e2ee_manager = SimpleNamespace(
            enabled=True,
            key_provider=SimpleNamespace(set_key=self._set_key),
            frame_cryptors=lambda: list(self.cryptors),
        )

    def _set_key(self, identity: str, key: bytes, key_index: int) -> None:
        self.slots[identity, key_index] = key
        self.log.append(("key", identity, key_index))

    def new_cryptor(self, identity: str, track_sid: str) -> _FakeCryptor:
        cryptor = _FakeCryptor(identity, track_sid, self.log)
        self.cryptors.append(cryptor)
        return cryptor

    def key_used_by(self, cryptor: _FakeCryptor) -> bytes | None:
        """The secret the native sender encrypts its next frame with."""
        return self.slots.get((cryptor.participant_identity, cryptor.key_index))

    def publish_local_track(self, sid: str) -> SimpleNamespace:
        track = SimpleNamespace(muted=False)

        def mute() -> None:
            track.muted = True

        track.mute = mute
        self.local_participant.track_publications[sid] = SimpleNamespace(track=track)
        return track

    def on(self, event: str, callback: Callable[..., object]) -> Callable[..., object]:
        self.listeners.setdefault(event, []).append(callback)
        return callback

    def emit(self, event: str, *args: object) -> None:
        for callback in self.listeners.get(event, []):
            callback(*args)

    async def connect(self, _url: str, _jwt: str, _options: object) -> None:
        return


async def _connected_e2ee_bridge(
    monkeypatch: pytest.MonkeyPatch,
    *,
    e2ee_enabled: bool = True,
) -> tuple[RealtimeVoiceBridge, _FakeE2EERoom]:
    room = _FakeE2EERoom()
    monkeypatch.setattr("livekit.rtc.Room", lambda: room)
    bridge = RealtimeVoiceBridge(local_identity=_OWN, e2ee_enabled=e2ee_enabled)
    await bridge.connect(SfuGrant(url="wss://sfu.example.org", jwt="jwt"))
    return bridge, room


@pytest.mark.asyncio
async def test_own_frame_key_switches_only_our_outgoing_cryptors(monkeypatch: pytest.MonkeyPatch) -> None:
    """LiveKit keeps a sender on its old key index until told, so our own key must move it."""
    bridge, room = await _connected_e2ee_bridge(monkeypatch)
    ours = room.new_cryptor(_OWN, "TR_AUDIO")
    alices = room.new_cryptor(_ALICE, "TR_ALICE")

    bridge.set_frame_key(_ALICE, b"A" * 16, 3)
    assert ours.key_indices == []
    assert alices.key_indices == []
    assert room.slots == {(_ALICE, 3): b"A" * 16}

    bridge.set_frame_key(_OWN, b"B" * 16, 1)

    assert ours.key_indices == [1]
    assert alices.key_indices == []
    assert room.key_used_by(ours) == b"B" * 16


@pytest.mark.asyncio
async def test_own_key_is_stored_before_every_own_sender_moves(monkeypatch: pytest.MonkeyPatch) -> None:
    """No sender switches to an index whose slot does not hold the key yet."""
    bridge, room = await _connected_e2ee_bridge(monkeypatch)
    room.new_cryptor(_OWN, "TR_AUDIO")
    room.new_cryptor(_OWN, "TR_SECOND")
    room.new_cryptor(_ALICE, "TR_ALICE")

    bridge.set_frame_key(_OWN, b"B" * 16, 2)

    assert room.log == [
        ("key", _OWN, 0),
        ("key", _OWN, 2),
        ("index", "TR_AUDIO", 2),
        ("index", "TR_SECOND", 2),
    ]


@pytest.mark.asyncio
async def test_own_rotations_move_a_published_track_each_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every activated own key moves the senders again, including a wrap back to index 0."""
    bridge, room = await _connected_e2ee_bridge(monkeypatch)
    ours = room.new_cryptor(_OWN, "TR_AUDIO")

    bridge.set_frame_key(_OWN, b"1" * 16, 1)
    bridge.set_frame_key(_OWN, b"2" * 16, 2)
    bridge.set_frame_key(_OWN, b"0" * 16, 0)

    assert ours.key_indices == [1, 2, 0]
    assert room.key_used_by(ours) == b"0" * 16
    later = room.new_cryptor(_OWN, "TR_LATER")
    room.emit("local_track_published", MagicMock(), MagicMock())
    assert later.key_indices == [0]
    assert room.key_used_by(later) == b"0" * 16


@pytest.mark.asyncio
@pytest.mark.parametrize("event", ["local_track_published", "local_track_republished"])
async def test_new_sender_never_encrypts_with_a_retired_own_key(
    monkeypatch: pytest.MonkeyPatch,
    event: str,
) -> None:
    """A sender LiveKit creates on index 0 after a rotation cannot use the key a departed device knows.

    LiveKit enables a (re)published track before its event reaches Python, so frames sent in
    that window use slot 0. That slot must already hold the active key, not the retired one.
    """
    bridge, room = await _connected_e2ee_bridge(monkeypatch)
    alices = room.new_cryptor(_ALICE, "TR_ALICE")
    bridge.set_frame_key(_OWN, b"0" * 16, 0)
    bridge.set_frame_key(_OWN, b"2" * 16, 2)

    later = room.new_cryptor(_OWN, "TR_LATER")
    # Before the event is delivered: still on index 0, which must not hold the retired key.
    assert later.key_index == 0
    assert room.key_used_by(later) == b"2" * 16

    room.emit(event, MagicMock(), MagicMock())

    assert later.key_indices == [2]
    assert room.key_used_by(later) == b"2" * 16
    assert alices.key_indices == []


@pytest.mark.asyncio
async def test_reconnect_moves_a_sender_whose_publish_event_was_suppressed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A track first published during a full reconnect gets no publish event, only ``reconnected``."""
    bridge, room = await _connected_e2ee_bridge(monkeypatch)
    bridge.set_frame_key(_OWN, b"2" * 16, 2)
    during_reconnect = room.new_cryptor(_OWN, "TR_DURING_RECONNECT")

    room.emit("reconnected")

    assert during_reconnect.key_indices == [2]


@pytest.mark.asyncio
@pytest.mark.parametrize("event", [None, "local_track_published", "local_track_republished", "reconnected"])
async def test_own_key_failure_mutes_publication_before_teardown(
    monkeypatch: pytest.MonkeyPatch,
    event: str | None,
) -> None:
    """Mute even when shutdown has not run, and silence late publications while disconnecting."""
    bridge, room = await _connected_e2ee_bridge(monkeypatch)
    bridge.set_frame_key(_OWN, b"1" * 16, 1)
    track = room.publish_local_track("TR_AUDIO")
    failed = Mock(side_effect=RuntimeError("synthetic sender switch failure"))
    monkeypatch.setattr(room.new_cryptor(_OWN, "TR_AUDIO"), "set_key_index", failed)
    report = Mock()
    bridge.set_own_key_failure_handler(report)

    if event is None:
        bridge.set_frame_key(_OWN, b"2" * 16, 2)
    else:
        room.emit(event)

    report.assert_called_once_with()
    assert track.muted
    late_track = room.publish_local_track("TR_LATE")
    room.emit("local_track_published")
    assert late_track.muted
    failed.assert_called_once()
    await asyncio.sleep(0)
    room.disconnect.assert_awaited_once()
    await bridge.aclose()
    room.disconnect.assert_awaited_once()


@pytest.mark.asyncio
async def test_track_published_before_own_key_keeps_livekit_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no own key installed yet there is no index to apply."""
    _bridge, room = await _connected_e2ee_bridge(monkeypatch)
    ours = room.new_cryptor(_OWN, "TR_AUDIO")

    room.emit("local_track_published", MagicMock(), MagicMock())

    assert ours.key_indices == []


@pytest.mark.asyncio
async def test_unencrypted_call_registers_no_key_listeners(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without E2EE the bridge neither listens for publishes nor touches keys or cryptors."""
    bridge, room = await _connected_e2ee_bridge(monkeypatch, e2ee_enabled=False)
    ours = room.new_cryptor(_OWN, "TR_AUDIO")

    bridge.set_frame_key(_OWN, b"B" * 16, 1)

    assert room.listeners == {}
    assert room.slots == {}
    assert ours.key_indices == []


@pytest.mark.asyncio
async def test_aclose_settles_cancelled_connect_before_disconnect(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cancelling the join cannot orphan a native connection still completing."""

    class FakeRoom:
        def __init__(self) -> None:
            self.local_participant = MagicMock()
            self.connect_started = asyncio.Event()
            self.release_connect = asyncio.Event()
            self.disconnected = False

        async def connect(self, _url: str, _jwt: str, _options: object) -> None:
            self.connect_started.set()
            await self.release_connect.wait()

        async def disconnect(self) -> None:
            self.disconnected = True

    room = FakeRoom()
    monkeypatch.setattr("livekit.rtc.Room", lambda: room)
    bridge = RealtimeVoiceBridge(local_identity="@bot:example.org:BOTDEV", e2ee_enabled=False)
    connect_waiter = asyncio.create_task(bridge.connect(SfuGrant(url="wss://sfu.example.org", jwt="jwt")))
    await room.connect_started.wait()

    connect_waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await connect_waiter
    close_waiter = asyncio.create_task(bridge.aclose())
    await asyncio.sleep(0)

    assert not close_waiter.done()
    room.release_connect.set()
    await close_waiter
    assert room.disconnected


@pytest.mark.asyncio
async def test_aclose_cancels_stalled_connect_after_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stalled native connect cannot block call teardown forever."""

    class FakeRoom:
        def __init__(self) -> None:
            self.local_participant = MagicMock()
            self.connect_started = asyncio.Event()
            self.connect_cancelled = False
            self.disconnected = False

        async def connect(self, _url: str, _jwt: str, _options: object) -> None:
            self.connect_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.connect_cancelled = True
                raise

        async def disconnect(self) -> None:
            self.disconnected = True

    monkeypatch.setattr("mindroom.matrix_rtc.voice_agent._SFU_CONNECT_TIMEOUT_S", 0.01)
    room = FakeRoom()
    monkeypatch.setattr("livekit.rtc.Room", lambda: room)
    bridge = RealtimeVoiceBridge(local_identity="@bot:example.org:BOTDEV", e2ee_enabled=False)
    connect_waiter = asyncio.create_task(bridge.connect(SfuGrant(url="wss://sfu.example.org", jwt="jwt")))
    await room.connect_started.wait()

    connect_waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await connect_waiter
    await asyncio.wait_for(bridge.aclose(), timeout=0.5)

    assert room.connect_cancelled
    assert room.disconnected


@pytest.mark.asyncio
async def test_agent_session_uses_group_safe_room_options(monkeypatch: pytest.MonkeyPatch) -> None:
    """A linked participant leaving cannot close the group session or inject text."""

    class FakeSession:
        def __init__(self) -> None:
            self.input = SimpleNamespace(audio=None)
            self.room_options = None
            self.handlers: dict[str, object] = {}

        async def start(self, _agent: object, *, room: object, room_options: object) -> None:
            assert room is bridge._room
            self.room_options = room_options

        def generate_reply(self, **_kwargs: object) -> None:
            return

        def on(self, event: str, callback: object) -> None:
            self.handlers[event] = callback

        async def aclose(self) -> None:
            return

    fake_session = FakeSession()
    fake_audio_input = MagicMock()
    fake_audio_input.aclose = AsyncMock()
    fake_model = SimpleNamespace(aclose=AsyncMock())
    monkeypatch.setattr("livekit.agents.AgentSession", lambda **_kwargs: fake_session)
    monkeypatch.setattr("livekit.agents.Agent", lambda **_kwargs: object())
    monkeypatch.setattr("livekit.plugins.openai.realtime.RealtimeModel", lambda **_kwargs: fake_model)
    monkeypatch.setattr(
        "mindroom.matrix_rtc.voice_agent._AuthorizedParticipantAudioInput",
        lambda *_args, **_kwargs: fake_audio_input,
    )
    bridge = RealtimeVoiceBridge(local_identity="@bot:example.org:BOTDEV", e2ee_enabled=False)
    bridge._room = MagicMock()
    bridge._room.disconnect = AsyncMock()

    close_tools = AsyncMock()
    await bridge.start_agent(
        VoiceAgentOptions(instructions="Be concise.", model="gpt-realtime-2.1", api_key="sk", close_tools=close_tools),
    )

    assert fake_session.input.audio is fake_audio_input
    assert fake_session.room_options.audio_input is False
    assert fake_session.room_options.text_input is False
    assert fake_session.room_options.text_output is False
    assert fake_session.room_options.close_on_disconnect is False

    await bridge.aclose()

    fake_model.aclose.assert_awaited_once()
    # What the call's tools connected closes with the session.
    close_tools.assert_awaited_once()


@pytest.mark.asyncio
async def test_bridge_reports_only_caller_audio_that_stays_undecryptable(monkeypatch: pytest.MonkeyPatch) -> None:
    """A late key, a non-member, or a departed caller posts nothing; lasting undecryptable audio does, also after a rejoin."""
    monkeypatch.setattr("mindroom.matrix_rtc.voice_agent._INBOUND_KEY_TIMEOUT_S", 0)

    class FakeSession:
        def __init__(self) -> None:
            self.input = SimpleNamespace(audio=None)

        async def start(self, _agent: object, **_kwargs: object) -> None:
            return

        def generate_reply(self, **_kwargs: object) -> None:
            return

        def on(self, _event: str, _callback: object) -> None:
            return

        async def aclose(self) -> None:
            return

    fake_audio_input = MagicMock()
    fake_audio_input.aclose = AsyncMock()
    monkeypatch.setattr("livekit.agents.AgentSession", lambda **_kwargs: FakeSession())
    monkeypatch.setattr("livekit.agents.Agent", lambda **_kwargs: object())
    monkeypatch.setattr(
        "livekit.plugins.openai.realtime.RealtimeModel",
        lambda **_kwargs: SimpleNamespace(aclose=AsyncMock()),
    )
    monkeypatch.setattr(
        "mindroom.matrix_rtc.voice_agent._AuthorizedParticipantAudioInput",
        lambda *_args, **_kwargs: fake_audio_input,
    )
    bridge = RealtimeVoiceBridge(local_identity="@bot:example.org:BOTDEV", e2ee_enabled=True)
    room = MagicMock()
    room.disconnect = AsyncMock()
    bridge._room = room
    bridge.set_participant_identities(frozenset({"@alice:example.org:ALICEDEV"}))
    errors: list[str] = []

    await bridge.start_agent(
        VoiceAgentOptions(
            instructions="Be concise.",
            model="gpt-realtime-2.1",
            api_key="sk",
            on_session_error=errors.append,
        ),
    )
    on_state_changed = next(call.args[1] for call in room.on.call_args_list if call.args[0] == "e2ee_state_changed")
    alice = SimpleNamespace(identity="@alice:example.org:ALICEDEV")

    on_state_changed(SimpleNamespace(identity="@mallory:example.org:EVILDEV"), rtc.EncryptionState.MISSING_KEY)
    on_state_changed(alice, rtc.EncryptionState.MISSING_KEY)
    on_state_changed(alice, rtc.EncryptionState.OK)
    for _ in range(5):
        await asyncio.sleep(0)
    assert errors == []

    # Left and rejoined before the timeout: the old timer cannot report on the new participation.
    on_state_changed(alice, rtc.EncryptionState.MISSING_KEY)
    bridge.set_participant_identities(frozenset())
    bridge.set_participant_identities(frozenset({alice.identity}))
    for _ in range(5):
        await asyncio.sleep(0)
    assert errors == []

    # Still away when the timeout passes: the expired timer cannot block the rejoined caller's next one.
    on_state_changed(alice, rtc.EncryptionState.MISSING_KEY)
    bridge.set_participant_identities(frozenset())
    for _ in range(5):
        await asyncio.sleep(0)
    assert errors == []
    bridge.set_participant_identities(frozenset({alice.identity}))

    on_state_changed(alice, rtc.EncryptionState.DECRYPTION_FAILED)
    for _ in range(5):
        await asyncio.sleep(0)
    assert len(errors) == 1
    assert "cannot hear you" in errors[0]
    assert "ALICEDEV" in errors[0]

    await bridge.aclose()


_ALICE = "@alice:example.org:ALICEDEV"


class _PresenceRoom:
    """An SFU room whose remote participants a test connects and disconnects."""

    def __init__(self, *identities: str) -> None:
        self.local_participant = MagicMock()
        self.remote_participants = {identity: self._participant(identity) for identity in identities}
        self.handlers: dict[str, list[Callable[[object], None]]] = {}
        self.disconnect = AsyncMock()
        self.connected = True

    def isconnected(self) -> bool:
        """Report whether the agent's own SFU connection is up."""
        return self.connected

    @staticmethod
    def _participant(identity: str) -> SimpleNamespace:
        return SimpleNamespace(identity=identity, track_publications={})

    def on(self, event: str, callback: Callable[[object], None]) -> None:
        """Register a room event handler."""
        self.handlers.setdefault(event, []).append(callback)

    def off(self, event: str, callback: Callable[[object], None]) -> None:
        """Remove a room event handler."""
        self.handlers[event].remove(callback)

    def connect_participant(self, identity: str) -> None:
        """Add a remote participant and emit ``participant_connected``."""
        participant = self._participant(identity)
        self.remote_participants[identity] = participant
        for callback in self.handlers.get("participant_connected", []):
            callback(participant)

    def disconnect_participant(self, identity: str) -> None:
        """Remove a remote participant and emit ``participant_disconnected``."""
        participant = self.remote_participants.pop(identity)
        for callback in self.handlers.get("participant_disconnected", []):
            callback(participant)


async def _start_presence_bridge(
    monkeypatch: pytest.MonkeyPatch,
    room: _PresenceRoom,
    *,
    absent_timeout_s: float = 0,
) -> tuple[RealtimeVoiceBridge, list[bool]]:
    """Start a realtime bridge on ``room`` with Alice in the roster, by default with no absence grace."""
    monkeypatch.setattr("mindroom.matrix_rtc.voice_agent._CALLER_ABSENT_TIMEOUT_S", absent_timeout_s)

    class FakeSession:
        def __init__(self) -> None:
            self.input = SimpleNamespace(audio=None)

        async def start(self, _agent: object, **_kwargs: object) -> None:
            """Start without media."""
            return

        def on(self, _event: str, _callback: object) -> None:
            """Ignore session events."""
            return

        async def aclose(self) -> None:
            """Close without media."""
            return

    fake_audio_input = MagicMock()
    fake_audio_input.aclose = AsyncMock()
    monkeypatch.setattr("livekit.agents.AgentSession", lambda **_kwargs: FakeSession())
    monkeypatch.setattr("livekit.agents.Agent", lambda **_kwargs: object())
    monkeypatch.setattr(
        "livekit.plugins.openai.realtime.RealtimeModel",
        lambda **_kwargs: SimpleNamespace(aclose=AsyncMock()),
    )
    monkeypatch.setattr(
        "mindroom.matrix_rtc.voice_agent._AuthorizedParticipantAudioInput",
        lambda *_args, **_kwargs: fake_audio_input,
    )
    bridge = RealtimeVoiceBridge(local_identity="@bot:example.org:BOTDEV", e2ee_enabled=False)
    bridge._room = room
    bridge.set_participant_identities(frozenset({_ALICE}))
    terminations: list[bool] = []
    await bridge.start_agent(
        VoiceAgentOptions(
            instructions="Be concise.",
            model="gpt-realtime-2.1",
            api_key="sk",
            on_session_terminated=terminations.append,
        ),
    )
    return bridge, terminations


async def _settle() -> None:
    """Let timers due now and the callbacks they schedule run."""
    for _ in range(3):
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_bridge_ends_call_whose_caller_never_reaches_the_sfu(monkeypatch: pytest.MonkeyPatch) -> None:
    """A membership left behind by a closed client cannot keep the agent waiting in an empty SFU room."""
    room = _PresenceRoom()
    with capture_logs() as logs:
        bridge, terminations = await _start_presence_bridge(monkeypatch, room)
        await _settle()

    assert terminations == [False]
    absent = [log for log in logs if log["event"] == "call_roster_absent_from_sfu"]
    assert [log["roster"] for log in absent] == [[_ALICE]]
    await bridge.aclose()


@pytest.mark.asyncio
async def test_bridge_keeps_call_while_a_roster_device_is_in_the_sfu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only a caller who stays away ends the call; a reconnect or another roster device keeps it."""
    room = _PresenceRoom(_ALICE, "@mallory:example.org:EVILDEV")
    bridge, terminations = await _start_presence_bridge(monkeypatch, room)
    await _settle()
    assert terminations == []

    # Reconnecting before the grace passes keeps the call.
    room.disconnect_participant(_ALICE)
    room.connect_participant(_ALICE)
    await _settle()
    assert terminations == []

    # The caller's second device keeps the call while the first one is away.
    bridge.set_participant_identities(frozenset({_ALICE, "@alice:example.org:ALICESECOND"}))
    room.connect_participant("@alice:example.org:ALICESECOND")
    room.disconnect_participant(_ALICE)
    await _settle()
    assert terminations == []

    # A participant outside the roster does not count as the caller.
    room.disconnect_participant("@alice:example.org:ALICESECOND")
    await _settle()
    assert terminations == [False]
    await bridge.aclose()


@pytest.mark.asyncio
async def test_vacated_roster_ends_the_call_once_its_devices_leave_the_sfu(monkeypatch: pytest.MonkeyPatch) -> None:
    """After the Matrix roster empties, the caller's media decides: still connected keeps it, gone ends it now."""
    room = _PresenceRoom(_ALICE)
    bridge, terminations = await _start_presence_bridge(monkeypatch, room, absent_timeout_s=3600)
    monkeypatch.setattr("mindroom.matrix_rtc.voice_agent._VACATED_ROSTER_ABSENT_TIMEOUT_S", 0)

    bridge.vacate_roster()
    await _settle()
    assert terminations == []

    # The lapsed membership returns, which restores the long grace for an SFU reconnect.
    bridge.set_participant_identities(frozenset({_ALICE}))
    room.disconnect_participant(_ALICE)
    await _settle()
    assert terminations == []

    room.connect_participant(_ALICE)
    bridge.vacate_roster()
    room.disconnect_participant(_ALICE)
    await _settle()
    assert terminations == [False]
    await bridge.aclose()


@pytest.mark.asyncio
async def test_bridge_reports_an_empty_room_after_its_own_sfu_loss_as_retryable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The caller may still be in the call when the agent's own SFU connection is what emptied the room."""
    room = _PresenceRoom(_ALICE)
    bridge, terminations = await _start_presence_bridge(monkeypatch, room)

    room.connected = False
    room.disconnect_participant(_ALICE)
    await _settle()

    assert terminations == [True]
    await bridge.aclose()


@pytest.mark.asyncio
async def test_bridge_absence_watch_follows_roster_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    """A caller who moves the call to a device that never connects media is absent."""
    room = _PresenceRoom(_ALICE)
    bridge, terminations = await _start_presence_bridge(monkeypatch, room)

    bridge.set_participant_identities(frozenset({"@alice:example.org:ALICESECOND"}))
    await _settle()

    assert terminations == [False]
    await bridge.aclose()


@pytest.mark.asyncio
async def test_bridge_roster_update_restarts_the_absence_grace(monkeypatch: pytest.MonkeyPatch) -> None:
    """A membership the caller just published, even from a device already in the roster, gets the full grace."""
    room = _PresenceRoom()
    bridge, terminations = await _start_presence_bridge(monkeypatch, room, absent_timeout_s=60)
    first_grace = bridge._caller_absent_timer
    assert first_grace is not None

    bridge.set_participant_identities(frozenset({_ALICE}))

    renewed_grace = bridge._caller_absent_timer
    assert first_grace.cancelled()
    assert renewed_grace is not None
    assert renewed_grace.when() >= first_grace.when()
    await bridge.aclose()
    assert renewed_grace.cancelled()
    assert terminations == []


@pytest.mark.asyncio
async def test_bridge_close_cancels_the_absence_watch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Leaving the call cannot report the session as terminated afterwards."""
    room = _PresenceRoom()
    bridge, terminations = await _start_presence_bridge(monkeypatch, room)

    await bridge.aclose()
    await _settle()

    assert terminations == []
    assert room.handlers["participant_connected"] == []
    assert room.handlers["participant_disconnected"] == []
    room.connect_participant(_ALICE)
    room.disconnect_participant(_ALICE)
    await _settle()
    assert terminations == []


def _llm_usage(inputs: int, outputs: int = 10, **counters: int) -> LLMModelUsage:
    return LLMModelUsage(
        provider="openai",
        model="gpt-realtime-2.1",
        input_tokens=inputs,
        output_tokens=outputs,
        **counters,
    )


async def _realtime_bridge_with_usage(
    monkeypatch: pytest.MonkeyPatch,
    record_usage: Callable[[RealtimeCallUsage], Awaitable[None]],
    *,
    usage_on_close: tuple[LLMModelUsage, ...] = (),
) -> tuple[RealtimeVoiceBridge, Callable[..., None]]:
    """Start a realtime bridge on a fake session; return it and a function reporting LiveKit's running usage."""

    def report_to(handlers: dict[str, Callable[[object], None]], *model_usage: object) -> None:
        handlers["session_usage_updated"](SimpleNamespace(usage=AgentSessionUsage(model_usage=list(model_usage))))

    class FakeSession:
        def __init__(self) -> None:
            self.input = SimpleNamespace(audio=None)
            self.handlers: dict[str, Callable[[object], None]] = {}

        async def start(self, _agent: object, **_kwargs: object) -> None:
            return

        def on(self, event: str, callback: Callable[[object], None]) -> None:
            self.handlers[event] = callback

        async def aclose(self) -> None:
            # A response cut off by the hang-up can report its usage while LiveKit drains the session.
            if usage_on_close:
                report_to(self.handlers, *usage_on_close)

    fake_session = FakeSession()
    fake_audio_input = MagicMock()
    fake_audio_input.aclose = AsyncMock()
    monkeypatch.setattr("livekit.agents.AgentSession", lambda **_kwargs: fake_session)
    monkeypatch.setattr("livekit.agents.Agent", lambda **_kwargs: object())
    monkeypatch.setattr(
        "livekit.plugins.openai.realtime.RealtimeModel",
        lambda **_kwargs: SimpleNamespace(aclose=AsyncMock()),
    )
    monkeypatch.setattr(
        "mindroom.matrix_rtc.voice_agent._AuthorizedParticipantAudioInput",
        lambda *_args, **_kwargs: fake_audio_input,
    )
    bridge = RealtimeVoiceBridge(local_identity="@bot:example.org:BOTDEV", e2ee_enabled=False)
    bridge._room = MagicMock()
    bridge._room.disconnect = AsyncMock()
    await bridge.start_agent(
        VoiceAgentOptions(
            instructions="Be concise.",
            model="gpt-realtime-2.1",
            api_key="sk",
            record_usage=record_usage,
        ),
    )
    return bridge, lambda *model_usage: report_to(fake_session.handlers, *model_usage)


@pytest.mark.asyncio
async def test_realtime_session_records_each_responses_token_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    """LiveKit reports running totals after each response; the call keeps one record listing every response."""
    recorded: list[RealtimeCallUsage] = []

    async def record_usage(usage: RealtimeCallUsage) -> None:
        recorded.append(usage)

    bridge, report = await _realtime_bridge_with_usage(monkeypatch, record_usage)
    tts = TTSModelUsage(provider="openai", model="tts", characters_count=10)
    report(_llm_usage(900, 300, input_cached_tokens=400, input_audio_tokens=800, output_audio_tokens=250), tts)
    report(_llm_usage(2000, 700, input_cached_tokens=1200, input_audio_tokens=1800, output_audio_tokens=600), tts)
    await bridge.aclose()

    assert len({usage.usage_id for usage in recorded}) == 1
    latest = recorded[-1]
    assert latest.model == "gpt-realtime-2.1"
    assert [
        (
            r.tokens.input_tokens,
            r.tokens.output_tokens,
            r.tokens.cache_read_tokens,
            r.tokens.audio_input_tokens,
            r.tokens.audio_output_tokens,
        )
        for r in latest.responses
    ] == [(900, 300, 400, 800, 250), (1100, 400, 800, 1000, 350)]


@pytest.mark.asyncio
async def test_realtime_usage_reported_while_the_call_closes_is_saved(monkeypatch: pytest.MonkeyPatch) -> None:
    """A response cut off by the hang-up reports its usage while LiveKit drains the session."""
    recorded: list[RealtimeCallUsage] = []

    async def record_usage(usage: RealtimeCallUsage) -> None:
        recorded.append(usage)

    bridge, report = await _realtime_bridge_with_usage(monkeypatch, record_usage, usage_on_close=(_llm_usage(2000),))
    report(_llm_usage(900))
    await bridge.aclose()

    assert [response.tokens.input_tokens for response in recorded[-1].responses] == [900, 1100]


@pytest.mark.asyncio
async def test_slow_realtime_usage_saves_never_overlap_or_go_stale(monkeypatch: pytest.MonkeyPatch) -> None:
    """A newer total reported during a slow save is saved after it, never before it."""
    release_first = asyncio.Event()
    saving = 0
    overlapped = False
    saved: list[int] = []

    async def record_usage(usage: RealtimeCallUsage) -> None:
        nonlocal saving, overlapped
        saving += 1
        overlapped = overlapped or saving > 1
        if not saved:
            await release_first.wait()
        saved.append(len(usage.responses))
        saving -= 1

    bridge, report = await _realtime_bridge_with_usage(monkeypatch, record_usage)
    report(_llm_usage(900))
    await asyncio.sleep(0)
    report(_llm_usage(2000))
    release_first.set()
    await bridge.aclose()

    assert not overlapped
    assert saved[-1] == 2


@pytest.mark.asyncio
async def test_unsaved_realtime_usage_is_retried_when_the_call_closes(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed save of the latest total is retried at teardown, as GPT-Live duration is."""
    saved: list[int] = []
    failures = 1

    async def record_usage(usage: RealtimeCallUsage) -> None:
        nonlocal failures
        if failures:
            failures -= 1
            msg = "database is locked"
            raise RuntimeError(msg)
        saved.append(len(usage.responses))

    bridge, report = await _realtime_bridge_with_usage(monkeypatch, record_usage)
    report(_llm_usage(900))
    await bridge.aclose()

    assert saved == [1]


@pytest.mark.asyncio
async def test_cascaded_session_wires_stt_normal_agent_and_tts(  # noqa: C901, PLR0915
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cascaded bridge gives LiveKit speech legs and the MindRoom LLM adapter."""
    built: dict[str, object] = {}
    turns: list[tuple[str, str, float]] = []
    tool_uses: list[list[str]] = []
    finalized: list[tuple[str | None, str, bool]] = []
    responder_inputs: list[str] = []

    class FakeSpeechModel:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs
            self.closed = False

        async def aclose(self) -> None:
            self.closed = True

    class FakeOpenAIClient:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs
            self.closed = False

        async def close(self) -> None:
            self.closed = True

    class FakeSession:
        def __init__(self, **kwargs: object) -> None:
            built["session_kwargs"] = kwargs
            self.input = SimpleNamespace(audio=None)
            built["room_audio_output"] = object()
            self.output = SimpleNamespace(audio=built["room_audio_output"], transcription=None)
            self.handlers: dict[str, object] = {}
            self.greetings: list[str] = []

        async def start(self, agent: object, *, room: object, room_options: object) -> None:
            built["agent"] = agent
            built["room"] = room
            built["room_options"] = room_options

        def on(self, event: str, callback: object) -> None:
            self.handlers[event] = callback

        def say(self, text: str) -> None:
            self.greetings.append(text)

        async def aclose(self) -> None:
            built["session_closed"] = True

    class FakeTranscriptSynchronizer:
        def __init__(self, **kwargs: object) -> None:
            built["transcript_sync_kwargs"] = kwargs
            self.audio_output = object()
            self.text_output = object()
            self.closed = False

        async def aclose(self) -> None:
            self.closed = True

    async def respond(
        transcript: str,
        on_tools_executed: Callable[[list[str]], None] | None,
    ) -> CallAgentResponse:
        responder_inputs.append(transcript)
        if on_tools_executed is not None:
            on_tools_executed(["weather"])
        return CallAgentResponse(text=f"heard {transcript}", tool_names=("weather",), turn_id="turn-1")

    async def finalize_spoken_response(token: str | None, text: str, interrupted: bool) -> None:
        finalized.append((token, text, interrupted))

    close_responder = AsyncMock()

    fake_session = FakeSession()
    stt = FakeSpeechModel()
    tts = FakeSpeechModel()
    stt_client = FakeOpenAIClient()
    transcript_synchronizer = FakeTranscriptSynchronizer()
    monkeypatch.setattr(
        "livekit.agents.AgentSession",
        lambda **kwargs: (built.update(session_kwargs=kwargs), fake_session)[1],
    )
    monkeypatch.setattr("livekit.agents.Agent", lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr("livekit.agents.inference.VAD", lambda **kwargs: ("vad", kwargs))
    monkeypatch.setattr(
        "livekit.plugins.openai.STT",
        lambda **kwargs: (setattr(stt, "kwargs", kwargs), stt)[1],
    )
    monkeypatch.setattr(
        "livekit.plugins.openai.TTS",
        lambda **kwargs: (setattr(tts, "kwargs", kwargs), tts)[1],
    )
    monkeypatch.setattr(
        "openai.AsyncOpenAI",
        lambda **kwargs: (setattr(stt_client, "kwargs", kwargs), stt_client)[1],
    )
    monkeypatch.setattr(
        "livekit.agents.voice.transcription.TranscriptSynchronizer",
        lambda **kwargs: (
            setattr(transcript_synchronizer, "kwargs", kwargs),
            built.__setitem__("transcript_sync_kwargs", kwargs),
            transcript_synchronizer,
        )[-1],
    )
    fake_audio_input = MagicMock()
    fake_audio_input.aclose = AsyncMock()
    monkeypatch.setattr(
        "mindroom.matrix_rtc.voice_agent._AuthorizedParticipantAudioInput",
        lambda *_args, **_kwargs: fake_audio_input,
    )
    bridge = CascadedVoiceBridge(local_identity="@bot:example.org:BOTDEV", e2ee_enabled=False)
    bridge._room = MagicMock()
    bridge._room.disconnect = AsyncMock()
    options = CascadedVoiceAgentOptions(
        stt=SpeechServiceOptions(
            provider="openai_compatible",
            model="whisper-large-v3",
            api_key="local-stt",
            base_url="http://127.0.0.1:9000/v1",
            extra_kwargs={"language": "en"},
        ),
        tts=SpeechServiceOptions(
            provider="openai",
            model="tts-1",
            api_key="tts-key",
            extra_kwargs={"voice": "ash"},
        ),
        respond=respond,
        finalize_spoken_response=finalize_spoken_response,
        close_responder=close_responder,
        greeting_text="Hello.",
        on_conversation_turn=lambda role, text, spoken_at: turns.append((role, text, spoken_at)),
        on_tools_executed=tool_uses.append,
    )

    await bridge.start_agent(options)

    session_kwargs = cast("dict[str, object]", built["session_kwargs"])
    assert session_kwargs["stt"] is stt
    assert stt.kwargs == {
        "language": "en",
        "model": "whisper-large-v3",
        "client": stt_client,
    }
    assert stt_client.kwargs == {
        "api_key": "local-stt",
        "base_url": "http://127.0.0.1:9000/v1",
        "max_retries": 0,
    }
    assert session_kwargs["tts"] is tts
    assert tts.kwargs == {"voice": "ash", "model": "tts-1", "api_key": "tts-key"}
    assert session_kwargs["vad"] == ("vad", {"model": "silero"})
    assert session_kwargs["turn_handling"] == {
        "turn_detection": "vad",
        "endpointing": {"min_delay": 1.0},
        "interruption": {"enabled": True, "mode": "vad"},
        "preemptive_generation": {"enabled": False},
    }
    assert fake_session.input.audio is fake_audio_input
    assert fake_session.greetings == ["Hello."]
    room_options = built["room_options"]
    assert room_options.text_output is False  # type: ignore[union-attr]
    assert room_options.get_text_output_options() is None  # type: ignore[union-attr]
    assert built["transcript_sync_kwargs"] == {
        "next_in_chain_audio": built["room_audio_output"],
        "next_in_chain_text": None,
    }
    assert fake_session.output.audio is transcript_synchronizer.audio_output
    assert fake_session.output.transcription is transcript_synchronizer.text_output

    # A turn's time is when its speech started, not when LiveKit finished the item.
    user_message = llm.ChatContext.empty().add_message(
        role="user",
        content="hello",
        created_at=1050.0,
        metrics={"started_speaking_at": 1042.0},
    )
    callback = cast("Callable[[object], None]", fake_session.handlers["conversation_item_added"])
    callback(SimpleNamespace(item=user_message))
    assert turns == [("user", "hello", 1042.0)]

    # An interrupted response can leave consecutive user items in LiveKit's
    # context; replaying the first one could repeat side effects or tools.
    chat_context = llm.ChatContext.empty()
    chat_context.add_message(role="user", content="first side-effecting request")
    chat_context.add_message(role="user", content="new request")
    stream = session_kwargs["llm"].chat(chat_ctx=chat_context)  # type: ignore[union-attr]
    assert stream._conn_options.max_retry == 0
    chunks = [chunk async for chunk in stream]
    assert responder_inputs == ["new request"]
    assert [chunk.delta.content for chunk in chunks] == ["heard new request"]
    assert chunks[0].delta.extra == {"mindroom_call_turn_id": "turn-1"}
    assert tool_uses == [["weather"]]

    assistant_message = llm.ChatContext.empty().add_message(
        role="assistant",
        content="heard sta",
        interrupted=True,
        created_at=1060.0,
        extra={"mindroom_call_turn_id": "turn-1"},
    )
    callback(SimpleNamespace(item=assistant_message))
    await asyncio.sleep(0)
    assert finalized == [("turn-1", "heard sta", True)]
    # Without speaking metrics, the item's own time (LiveKit's speech start for replies) stands in.
    assert turns[-1] == ("assistant", "heard sta", 1060.0)

    class UnforwardedSpeech:
        def __init__(self) -> None:
            self.chat_items: list[object] = []

        def add_done_callback(self, done: Callable[[object], None]) -> None:
            done(self)

    speech_callback = cast("Callable[[object], None]", fake_session.handlers["speech_created"])
    speech_callback(SimpleNamespace(source="generate_reply", speech_handle=UnforwardedSpeech()))
    await asyncio.sleep(0)
    assert finalized[-1] == (None, "", True)

    await bridge.aclose()
    assert stt_client.closed
    assert not stt.closed
    assert tts.closed
    assert transcript_synchronizer.closed
    assert built["session_closed"] is True
    fake_audio_input.aclose.assert_awaited_once()
    close_responder.assert_awaited_once()


@pytest.mark.asyncio
async def test_cascaded_start_closes_stt_when_tts_construction_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """Partial speech-provider construction cannot leak the first client."""

    class FakeOpenAIClient:
        closed = False

        def __init__(self, **_kwargs: object) -> None:
            return

        async def close(self) -> None:
            self.closed = True

    stt_client = FakeOpenAIClient()
    monkeypatch.setattr("openai.AsyncOpenAI", lambda **_kwargs: stt_client)
    monkeypatch.setattr("livekit.plugins.openai.STT", lambda **_kwargs: object())

    def fail_tts(**_kwargs: object) -> None:
        msg = "tts construction failed"
        raise RuntimeError(msg)

    monkeypatch.setattr("livekit.plugins.openai.TTS", fail_tts)
    bridge = CascadedVoiceBridge(local_identity="@bot:example.org:BOTDEV", e2ee_enabled=False)
    bridge._room = MagicMock()
    options = CascadedVoiceAgentOptions(
        stt=SpeechServiceOptions(provider="openai", model="gpt-transcribe", api_key="stt-key"),
        tts=SpeechServiceOptions(provider="openai", model="tts-1", api_key="tts-key"),
        respond=AsyncMock(),
    )

    with pytest.raises(RuntimeError, match="tts construction failed"):
        await bridge.start_agent(options)

    assert stt_client.closed


@pytest.mark.asyncio
async def test_cascaded_close_closes_real_openai_stt_client() -> None:
    """The explicitly owned OpenAI client closes despite LiveKit STT's no-op close."""
    client = AsyncOpenAI(api_key="sk-test", base_url="http://127.0.0.1:9000/v1")
    bridge = CascadedVoiceBridge(local_identity="@bot:example.org:BOTDEV", e2ee_enabled=False)
    bridge._owned_speech_resource_closers = (client.close,)

    await bridge.aclose()

    assert client.is_closed()


@pytest.mark.asyncio
async def test_cascaded_agent_failure_propagates_to_session_lifecycle() -> None:
    """Retryable SDK errors cannot duplicate a normal-agent turn or its tools."""
    attempts = 0

    async def fail(
        _transcript: str,
        _on_tools_executed: Callable[[list[str]], None] | None,
    ) -> CallAgentResponse:
        nonlocal attempts
        attempts += 1
        message = "agent unavailable"
        raise APIConnectionError(message, retryable=True)

    context = llm.ChatContext.empty()
    context.add_message(role="user", content="hello")
    stream = _build_mindroom_llm(fail, None).chat(chat_ctx=context)

    with pytest.raises(APIConnectionError, match="agent unavailable"):
        _ = [chunk async for chunk in stream]

    assert attempts == 1


@pytest.mark.asyncio
async def test_cascaded_empty_transcript_is_ignored() -> None:
    """Noise-only turns cannot terminate the active call session."""
    respond = AsyncMock()
    context = llm.ChatContext.empty()
    context.add_message(role="user", content="already answered")
    context.add_message(role="assistant", content="previous answer")

    chunks = [chunk async for chunk in _build_mindroom_llm(respond, None).chat(chat_ctx=context)]

    assert chunks == []
    respond.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("transcript", ["   ", ".", "...?!", "—"])
async def test_cascaded_transcript_without_speech_content_is_ignored(transcript: str) -> None:
    """Whitespace and punctuation-only STT artifacts cannot start agent work."""
    respond = AsyncMock()
    context = llm.ChatContext.empty()
    context.add_message(role="user", content=transcript)

    chunks = [chunk async for chunk in _build_mindroom_llm(respond, None).chat(chat_ctx=context)]

    assert chunks == []
    respond.assert_not_awaited()


@pytest.mark.asyncio
async def test_cascaded_transcript_filter_accepts_unicode_speech() -> None:
    """The structural noise filter must not guess which language is valid."""
    respond = AsyncMock(return_value=CallAgentResponse(text="ok"))
    context = llm.ChatContext.empty()
    context.add_message(role="user", content="  はい  ")

    chunks = [chunk async for chunk in _build_mindroom_llm(respond, None).chat(chat_ctx=context)]

    assert [chunk.delta.content for chunk in chunks] == ["ok"]
    respond.assert_awaited_once_with("はい", None)


def test_voice_agent_import_keeps_livekit_and_openai_lazy() -> None:
    """Importing the optional bridge does not import either provider SDK."""
    probe = (
        "import json, sys; import mindroom.matrix_rtc.voice_agent; "
        "print(json.dumps(sorted(name for name in sys.modules "
        "if name == 'livekit' or name.startswith('livekit.') or name == 'openai' or name.startswith('openai.'))))"
    )

    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )

    assert json.loads(result.stdout) == []


@pytest.mark.parametrize(
    ("api_error", "retryable"),
    [
        (APIConnectionError("offline", retryable=True), True),
        (APIStatusError("bad key", status_code=401), False),
    ],
)
def test_terminal_session_close_reports_api_retryability(api_error: object, retryable: bool) -> None:
    """Terminal SDK errors preserve public API retryability for the manager."""
    callbacks: list[bool] = []
    handlers: dict[str, object] = {}
    session = SimpleNamespace(on=lambda event, callback: handlers.__setitem__(event, callback))
    bridge = RealtimeVoiceBridge(local_identity="@bot:example.org:BOTDEV", e2ee_enabled=False)
    bridge._session = session
    bridge._register_termination_listener(
        session,  # type: ignore[arg-type]
        VoiceAgentOptions(
            instructions="Be concise.",
            model="gpt-realtime-2.1",
            api_key="sk",
            on_session_terminated=callbacks.append,
        ),
    )

    handler = cast("Callable[[object], None]", handlers["close"])
    handler(
        SimpleNamespace(
            reason=CloseReason.ERROR,
            error=SimpleNamespace(error=api_error),
        ),
    )

    assert callbacks == [retryable]


def test_realtime_auth_error_reports_actionable_notice_without_secret() -> None:
    """Provider auth failures explain the operator fix without echoing credentials."""
    notices: list[str] = []
    handlers: dict[str, object] = {}
    session = SimpleNamespace(on=lambda event, callback: handlers.__setitem__(event, callback))
    bridge = RealtimeVoiceBridge(local_identity="@bot:example.org:BOTDEV", e2ee_enabled=False)
    bridge._session = session
    error = APIStatusError("invalid_api_key for sk-super-secret", status_code=401)
    bridge._register_error_listener(
        session,  # type: ignore[arg-type]
        VoiceAgentOptions(
            instructions="Be concise.",
            model="gpt-realtime-2.1",
            api_key="sk",
            on_session_error=notices.append,
        ),
    )

    handler = cast("Callable[[object], None]", handlers["error"])
    event = SimpleNamespace(
        error=SimpleNamespace(type="realtime_model_error", error=error),
    )
    handler(event)

    assert len(notices) == 1
    assert "OpenAI Realtime" in notices[0]
    assert "Update the credential" in notices[0]
    assert "restart the MindRoom service" in notices[0]
    assert "rejoin the call" in notices[0]
    assert "sk-super-secret" not in notices[0]


def test_realtime_tls_error_reports_ca_bundle_remediation() -> None:
    """A certificate failure names the concrete service-environment repair."""
    notices: list[str] = []
    handlers: dict[str, object] = {}
    session = SimpleNamespace(on=lambda event, callback: handlers.__setitem__(event, callback))
    bridge = RealtimeVoiceBridge(local_identity="@bot:example.org:BOTDEV", e2ee_enabled=False)
    bridge._session = session
    outer = APIConnectionError("OpenAI Realtime client connection error", retryable=True)
    outer.__cause__ = RuntimeError("SSL: CERTIFICATE_VERIFY_FAILED: unable to get local issuer certificate")
    bridge._register_error_listener(
        session,  # type: ignore[arg-type]
        VoiceAgentOptions(
            instructions="Be concise.",
            model="gpt-realtime-2.1",
            api_key="sk",
            on_session_error=notices.append,
        ),
    )

    handler = cast("Callable[[object], None]", handlers["error"])
    handler(SimpleNamespace(error=SimpleNamespace(type="realtime_model_error", error=outer)))

    assert len(notices) == 1
    assert "trusted TLS connection" in notices[0]
    assert "system CA bundle" in notices[0]
    assert "SSL_CERT_FILE" in notices[0]
    assert "Restart MindRoom" in notices[0]


def test_stale_session_error_does_not_report() -> None:
    """An error from a replaced SDK session cannot affect the active call."""
    notices: list[str] = []
    handlers: dict[str, object] = {}
    stale_session = SimpleNamespace(on=lambda event, callback: handlers.__setitem__(event, callback))
    bridge = RealtimeVoiceBridge(local_identity="@bot:example.org:BOTDEV", e2ee_enabled=False)
    bridge._session = stale_session
    bridge._register_error_listener(
        stale_session,  # type: ignore[arg-type]
        VoiceAgentOptions(
            instructions="Be concise.",
            model="gpt-realtime-2.1",
            api_key="sk",
            on_session_error=notices.append,
        ),
    )
    bridge._session = SimpleNamespace()

    handler = cast("Callable[[object], None]", handlers["error"])
    handler(
        SimpleNamespace(
            error=SimpleNamespace(
                type="realtime_model_error",
                error=APIStatusError("invalid_api_key", status_code=401),
            ),
        ),
    )

    assert notices == []


@pytest.mark.parametrize(
    ("error", "expected_text"),
    [
        (APIStatusError("rate limit reached", status_code=429), "rate-limiting"),
        (APIStatusError("provider unavailable", status_code=503), "server-side failure (HTTP 503)"),
        (RuntimeError("unexpected provider failure for sk-super-secret"), "voice runtime failed"),
    ],
)
def test_voice_error_classification_covers_remaining_safe_notices(
    error: Exception,
    expected_text: str,
) -> None:
    """Every remaining provider-error branch returns credential-safe remediation."""
    notice = _describe_voice_error(
        SimpleNamespace(error=SimpleNamespace(type="voice_error", error=error)),  # type: ignore[arg-type]
    )

    assert expected_text in notice
    assert "sk-super-secret" not in notice


def test_noncredential_authentication_text_uses_generic_notice() -> None:
    """A broad authentication phrase alone does not imply a rejected credential."""
    notice = _describe_voice_error(
        SimpleNamespace(
            error=SimpleNamespace(
                type="realtime_model_error",
                error=APIStatusError("multi-factor authentication required", status_code=400),
            ),
        ),  # type: ignore[arg-type]
    )

    assert "voice model failed" in notice
    assert "Update the credential" not in notice


@pytest.mark.asyncio
async def test_explicit_bridge_close_does_not_report_termination() -> None:
    """Manager-requested shutdown cannot feed back as an unexpected close."""
    callbacks: list[bool] = []
    handlers: dict[str, object] = {}

    class FakeSession:
        def on(self, event: str, callback: object) -> None:
            handlers[event] = callback

        async def aclose(self) -> None:
            handler = cast("Callable[[object], None]", handlers["close"])
            handler(SimpleNamespace(reason=CloseReason.USER_INITIATED, error=None))

    session = FakeSession()
    bridge = RealtimeVoiceBridge(local_identity="@bot:example.org:BOTDEV", e2ee_enabled=False)
    bridge._session = session
    room = MagicMock()
    room.disconnect = AsyncMock()
    bridge._room = room
    bridge._register_termination_listener(
        session,  # type: ignore[arg-type]
        VoiceAgentOptions(
            instructions="Be concise.",
            model="gpt-realtime-2.1",
            api_key="sk",
            on_session_terminated=callbacks.append,
        ),
    )

    await bridge.aclose()

    assert callbacks == []
    room.disconnect.assert_awaited_once()


def test_bridge_limits_output_subscriptions_to_matrix_roster() -> None:
    """Unrostered SFU participants cannot subscribe to the agent's audio."""
    bridge = RealtimeVoiceBridge(local_identity="@bot:example.org:BOTDEV", e2ee_enabled=False)
    room = MagicMock()
    bridge._room = room

    bridge.set_participant_identities(
        frozenset({"@bob:example.org:BOBDEV", "@alice:example.org:ALICEDEV"}),
    )

    kwargs = room.local_participant.set_track_subscription_permissions.call_args.kwargs
    assert kwargs["allow_all_participants"] is False
    assert [permission.participant_identity for permission in kwargs["participant_permissions"]] == [
        "@alice:example.org:ALICEDEV",
        "@bob:example.org:BOBDEV",
    ]


def test_bridge_logs_sorted_output_permission_roster() -> None:
    """Output permission diagnostics preserve the authoritative sorted roster."""
    bridge = RealtimeVoiceBridge(local_identity="@bot:example.org:BOTDEV", e2ee_enabled=False)
    room = MagicMock()
    bridge._room = room

    with capture_logs() as logs:
        bridge.set_participant_identities(
            frozenset({"@bob:example.org:BOBDEV", "@alice:example.org:ALICEDEV"}),
        )

    assert logs == [
        {
            "event": "call_output_permissions_applied",
            "log_level": "info",
            "participants": ["@alice:example.org:ALICEDEV", "@bob:example.org:BOBDEV"],
        },
    ]


@pytest.mark.asyncio
async def test_audio_frame_stream_logs_first_frame_once_with_participant_identity() -> None:
    """Only the first decoded frame emits the participant-scoped diagnostic."""

    class FakeAudioStream:
        def __init__(self) -> None:
            self.frames = iter(("first", "second"))

        async def __anext__(self) -> object:
            return SimpleNamespace(frame=next(self.frames))

    stream = _AudioFrameStream(
        cast("rtc.AudioStream", FakeAudioStream()),
        "@alice:example.org:ALICEDEV",
        MagicMock(),
    )

    with capture_logs() as logs:
        assert await stream.__anext__() == "first"
        assert await stream.__anext__() == "second"

    assert logs == [
        {
            "event": "call_audio_first_frame",
            "log_level": "info",
            "participant": "@alice:example.org:ALICEDEV",
        },
    ]


@pytest.mark.asyncio
async def test_authorized_audio_input_logs_added_stream_identity_and_sid() -> None:
    """Stream-add diagnostics identify both Matrix participant and LiveKit publication."""

    class FakeAudioStream:
        async def aclose(self) -> None:
            return

    class FakeMixer:
        def add_stream(self, _stream: object) -> None:
            return

        def remove_stream(self, _stream: object) -> None:
            return

        async def aclose(self) -> None:
            return

    fake_rtc = cast(
        "ModuleType",
        SimpleNamespace(
            AudioMixer=lambda *_args, **_kwargs: FakeMixer(),
            AudioStream=lambda *_args, **_kwargs: FakeAudioStream(),
            TrackKind=SimpleNamespace(KIND_AUDIO=1),
            TrackSource=SimpleNamespace(SOURCE_MICROPHONE=2),
        ),
    )
    room = MagicMock()
    room.remote_participants = {}
    identity = "@alice:example.org:ALICEDEV"
    audio_input = _AuthorizedParticipantAudioInput(room, fake_rtc, frozenset({identity}))

    with capture_logs() as logs:
        audio_input._add_stream("alice-mic", identity, cast("rtc.RemoteTrack", object()))

    assert logs == [
        {
            "event": "call_audio_stream_added",
            "log_level": "info",
            "participant": identity,
            "publication_sid": "alice-mic",
        },
    ]
    await audio_input.aclose()


@pytest.mark.asyncio
async def test_authorized_audio_input_mixes_all_and_only_rostered_microphones() -> None:
    """Group audio subscribes every rostered microphone and rejects an SFU-only identity."""

    class FakePublication:
        kind = 1
        source = 2

        def __init__(self, sid: str, *, subscribed: bool = False) -> None:
            self.sid = sid
            self.subscribed = subscribed
            self.track = object()
            self.subscription_changes: list[bool] = []

        def set_subscribed(self, subscribed: bool) -> None:
            self.subscribed = subscribed
            self.subscription_changes.append(subscribed)

    class FakeAudioStream:
        async def aclose(self) -> None:
            return

    class FakeMixer:
        def __init__(self) -> None:
            self.streams: set[object] = set()

        def add_stream(self, stream: object) -> None:
            self.streams.add(stream)

        def remove_stream(self, stream: object) -> None:
            self.streams.discard(stream)

        async def aclose(self) -> None:
            return

    mixer = FakeMixer()
    rtc = cast(
        "ModuleType",
        SimpleNamespace(
            AudioMixer=lambda *_args, **_kwargs: mixer,
            AudioStream=lambda *_args, **_kwargs: FakeAudioStream(),
            TrackKind=SimpleNamespace(KIND_AUDIO=1),
            TrackSource=SimpleNamespace(SOURCE_MICROPHONE=2),
        ),
    )
    alice_publication = FakePublication("alice-mic")
    bob_publication = FakePublication("bob-mic")
    rogue_publication = FakePublication("rogue-mic", subscribed=True)
    participants = {
        "alice": SimpleNamespace(
            identity="@alice:example.org:ALICEDEV",
            track_publications={alice_publication.sid: alice_publication},
        ),
        "bob": SimpleNamespace(
            identity="@bob:example.org:BOBDEV",
            track_publications={bob_publication.sid: bob_publication},
        ),
        "rogue": SimpleNamespace(
            identity="@rogue:example.org:ROGUEDEV",
            track_publications={rogue_publication.sid: rogue_publication},
        ),
    }
    room = MagicMock()
    room.remote_participants = participants
    audio_input = _AuthorizedParticipantAudioInput(
        room,
        rtc,
        frozenset({"@alice:example.org:ALICEDEV", "@bob:example.org:BOBDEV"}),
    )

    assert audio_input.label == "authorized MatrixRTC participants"
    assert audio_input.source is None
    assert alice_publication.subscription_changes == [True]
    assert bob_publication.subscription_changes == [True]
    assert rogue_publication.subscription_changes == [False]
    assert set(audio_input._streams) == {"alice-mic", "bob-mic"}

    audio_input.set_participant_identities(frozenset({"@bob:example.org:BOBDEV"}))
    assert alice_publication.subscription_changes[-1] is False
    assert set(audio_input._streams) == {"bob-mic"}
    await audio_input.aclose()


@pytest.mark.asyncio
async def test_authorized_audio_input_satisfies_agent_session_audio_interface() -> None:
    """The mixer input must expose every public AudioInput attribute AgentSession reads.

    AgentSession.start walks ``input.audio.source`` recursively to log the IO
    chain; a missing attribute aborts the realtime agent start and the bot
    leaves the call immediately after joining.
    """

    class FakeMixer:
        def add_stream(self, _stream: object) -> None:
            return

        async def aclose(self) -> None:
            return

    fake_rtc = cast(
        "ModuleType",
        SimpleNamespace(
            AudioMixer=lambda *_args, **_kwargs: FakeMixer(),
            TrackKind=SimpleNamespace(KIND_AUDIO=1),
            TrackSource=SimpleNamespace(SOURCE_MICROPHONE=2),
        ),
    )
    room = MagicMock()
    room.remote_participants = {}
    audio_input = _AuthorizedParticipantAudioInput(room, fake_rtc, frozenset())

    assert audio_input.source is None
    assert audio_input.label
    audio_input.on_attached()
    audio_input.on_detached()
    required = {name for name in dir(agents_io.AudioInput) if not name.startswith("_")}
    implemented = {name for name in dir(type(audio_input)) if not name.startswith("_")}
    assert required <= implemented
    await audio_input.aclose()


@pytest.mark.asyncio
async def test_start_agent_logs_detailed_media_snapshot_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Agent startup emits one INFO snapshot with local, remote, and roster fields."""

    class FakeSession:
        def __init__(self) -> None:
            self.input = SimpleNamespace(audio=None)

        async def start(self, _agent: object, *, room: object, room_options: object) -> None:
            assert room is bridge._room
            assert room_options is not None

    fake_session = FakeSession()
    monkeypatch.setattr("livekit.agents.AgentSession", lambda **_kwargs: fake_session)
    monkeypatch.setattr("livekit.agents.Agent", lambda **_kwargs: object())
    monkeypatch.setattr(
        "livekit.plugins.openai.realtime.RealtimeModel",
        lambda **_kwargs: SimpleNamespace(aclose=AsyncMock()),
    )
    monkeypatch.setattr(
        "mindroom.matrix_rtc.voice_agent._AuthorizedParticipantAudioInput",
        lambda *_args, **_kwargs: MagicMock(),
    )
    alice_identity = "@alice:example.org:ALICEDEV"
    bob_identity = "@bob:example.org:BOBDEV"
    room = SimpleNamespace(
        local_participant=SimpleNamespace(
            track_publications={"local": SimpleNamespace(sid="bot-audio")},
        ),
        remote_participants={
            "alice": SimpleNamespace(
                identity=alice_identity,
                track_publications={
                    "mic": SimpleNamespace(sid="alice-mic", subscribed=True, muted=False),
                },
            ),
        },
    )
    bridge = RealtimeVoiceBridge(local_identity="@bot:example.org:BOTDEV", e2ee_enabled=False)
    bridge._room = room
    bridge._participant_identities = frozenset({bob_identity, alice_identity})

    with capture_logs() as logs:
        await bridge.start_agent(
            VoiceAgentOptions(instructions="Be concise.", model="gpt-realtime-2.1", api_key="sk"),
        )

    assert logs == [
        {
            "event": "call_media_snapshot",
            "local_published_tracks": ["bot-audio"],
            "log_level": "info",
            "remote_participants": {
                alice_identity: [{"sid": "alice-mic", "subscribed": True, "muted": False}],
            },
            "roster": [alice_identity, bob_identity],
        },
    ]


@pytest.mark.asyncio
async def test_aclose_disconnects_room_when_session_close_fails() -> None:
    """A failing realtime session close must not leave the SFU connection open."""
    bridge = RealtimeVoiceBridge(local_identity="@bot:example.org:BOTDEV", e2ee_enabled=False)
    session = MagicMock()
    session.aclose = AsyncMock(side_effect=RuntimeError("session close failed"))
    room = MagicMock()
    room.disconnect = AsyncMock()
    bridge._session = session
    bridge._room = room

    with pytest.raises(RuntimeError, match="session close failed"):
        await bridge.aclose()

    room.disconnect.assert_awaited_once()


@pytest.mark.asyncio
async def test_realtime_bridge_applies_startup_pending_mid_call_and_closed_speaking_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RealtimeVoiceBridge forwards speed on startup, updates active models mid-call, and stops after aclose."""
    created_kwargs: list[dict[str, object]] = []
    updated_speeds: list[float] = []

    class FakeModel:
        def update_options(self, *, speed: float) -> None:
            updated_speeds.append(speed)

        async def aclose(self) -> None:
            return None

    class FakeSession:
        def __init__(self) -> None:
            self.input = SimpleNamespace(audio=None)
            self.output = SimpleNamespace(audio=MagicMock(), transcription=None)

        def on(self, _event: str, _callback: object) -> None:
            return None

        async def start(self, *_args: object, **_kwargs: object) -> None:
            return None

        async def aclose(self) -> None:
            return None

    fake_audio_input = MagicMock()
    fake_audio_input.aclose = AsyncMock()
    monkeypatch.setattr("livekit.agents.AgentSession", lambda **_kwargs: FakeSession())
    monkeypatch.setattr("livekit.agents.Agent", lambda **_kwargs: object())
    monkeypatch.setattr(
        "livekit.plugins.openai.realtime.RealtimeModel",
        lambda **kwargs: created_kwargs.append(kwargs) or FakeModel(),
    )
    monkeypatch.setattr(
        "mindroom.matrix_rtc.voice_agent._AuthorizedParticipantAudioInput",
        lambda *_args, **_kwargs: fake_audio_input,
    )

    bridge = RealtimeVoiceBridge(local_identity="@bot:example.org:BOTDEV", e2ee_enabled=False)
    bridge._room = MagicMock(
        disconnect=AsyncMock(),
        remote_participants={},
        local_participant=MagicMock(track_publications={}),
    )
    await bridge.start_agent(
        VoiceAgentOptions(instructions="Hi.", model="gpt-realtime-2.1", api_key="sk", voice="marin", speed=1.25),
    )
    assert created_kwargs[-1] == {"model": "gpt-realtime-2.1", "api_key": "sk", "voice": "marin", "speed": 1.25}

    bridge.set_speaking_rate(0.8)
    assert updated_speeds == [0.8]

    await bridge.aclose()
    bridge.set_speaking_rate(1.4)
    assert updated_speeds == [0.8]

    # Pre-start speaking rate overrides startup options when start_agent runs next.
    bridge2 = RealtimeVoiceBridge(local_identity="@bot:example.org:BOTDEV", e2ee_enabled=False)
    bridge2._room = MagicMock(
        disconnect=AsyncMock(),
        remote_participants={},
        local_participant=MagicMock(track_publications={}),
    )
    bridge2.set_speaking_rate(1.35)
    await bridge2.start_agent(
        VoiceAgentOptions(instructions="Hi.", model="gpt-realtime-2.1", api_key="sk", speed=0.9),
    )
    assert created_kwargs[-1] == {"model": "gpt-realtime-2.1", "api_key": "sk", "speed": 1.35}
    await bridge2.aclose()


@pytest.mark.asyncio
async def test_cascaded_bridge_applies_startup_pending_mid_call_and_closed_speaking_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CascadedVoiceBridge passes speed to TTS, updates it mid-call, and clears it on aclose."""
    tts_kwargs: list[dict[str, object]] = []
    updated_speeds: list[float] = []

    class FakeTTS:
        def update_options(self, *, speed: float) -> None:
            updated_speeds.append(speed)

        async def aclose(self) -> None:
            return None

    class FakeSession:
        def __init__(self) -> None:
            self.input = SimpleNamespace(audio=None)
            self.output = SimpleNamespace(audio=MagicMock(), transcription=None)

        def on(self, _event: str, _callback: object) -> None:
            return None

        async def start(self, *_args: object, **_kwargs: object) -> None:
            return None

        async def aclose(self) -> None:
            return None

    monkeypatch.setattr("livekit.agents.AgentSession", lambda **_kwargs: FakeSession())
    monkeypatch.setattr("livekit.agents.Agent", lambda **_kwargs: object())
    monkeypatch.setattr("livekit.agents.inference.VAD", lambda **_kwargs: object())
    monkeypatch.setattr("livekit.plugins.openai.STT", lambda **_kwargs: object())
    monkeypatch.setattr("livekit.plugins.openai.TTS", lambda **kwargs: tts_kwargs.append(kwargs) or FakeTTS())
    monkeypatch.setattr("openai.AsyncOpenAI", lambda **_kwargs: SimpleNamespace(close=AsyncMock()))
    monkeypatch.setattr(
        "livekit.agents.voice.transcription.TranscriptSynchronizer",
        lambda **_kwargs: SimpleNamespace(audio_output=object(), text_output=object(), aclose=AsyncMock()),
    )
    monkeypatch.setattr(
        "mindroom.matrix_rtc.voice_agent._AuthorizedParticipantAudioInput",
        lambda *_args, **_kwargs: MagicMock(aclose=AsyncMock()),
    )

    bridge = CascadedVoiceBridge(local_identity="@bot:example.org:BOTDEV", e2ee_enabled=False)
    bridge._room = MagicMock(
        disconnect=AsyncMock(),
        remote_participants={},
        local_participant=MagicMock(track_publications={}),
    )
    options = CascadedVoiceAgentOptions(
        stt=SpeechServiceOptions(provider="openai", model="gpt-transcribe", api_key="stt-key"),
        tts=SpeechServiceOptions(provider="openai", model="tts-1", api_key="tts-key", extra_kwargs={"voice": "ash"}),
        respond=AsyncMock(return_value=CallAgentResponse("Hi.")),
        speed=1.4,
    )
    await bridge.start_agent(options)
    assert tts_kwargs[-1]["speed"] == 1.4

    bridge.set_speaking_rate(0.85)
    assert updated_speeds == [0.85]

    await bridge.aclose()
    bridge.set_speaking_rate(1.9)
    assert updated_speeds == [0.85]

    bridge2 = CascadedVoiceBridge(local_identity="@bot:example.org:BOTDEV", e2ee_enabled=False)
    bridge2._room = MagicMock(
        disconnect=AsyncMock(),
        remote_participants={},
        local_participant=MagicMock(track_publications={}),
    )
    bridge2.set_speaking_rate(1.6)
    await bridge2.start_agent(options)
    assert tts_kwargs[-1]["speed"] == 1.6
    await bridge2.aclose()


@pytest.mark.asyncio
async def test_remote_key_never_leaves_data_sender_on_remote_index(monkeypatch: pytest.MonkeyPatch) -> None:
    """Native LiveKit uses the last installed slot for data, even for another participant."""
    bridge, room = await _connected_e2ee_bridge(monkeypatch)
    bridge.set_frame_key(_ALICE, b"A" * 16, 23)
    assert not bridge.data_encryption_ready()
    for index in (7, 8, 0):
        bridge.set_frame_key(_OWN, b"B" * 16, index)
        bridge.set_frame_key(_ALICE, b"C" * 16, 23)
        assert room.log[-1] == ("key", _OWN, index)
        assert bridge.data_encryption_ready()
    room.e2ee_manager.enabled = False
    assert not bridge.data_encryption_ready()


@pytest.mark.asyncio
async def test_failed_data_key_restore_stops_local_publication(monkeypatch: pytest.MonkeyPatch) -> None:
    """A data send that cannot restore the active slot also stops the call's local tracks."""
    bridge, room = await _connected_e2ee_bridge(monkeypatch)
    bridge.set_frame_key(_OWN, b"K" * 16, 1)
    track = room.publish_local_track("TR_AUDIO")
    report = Mock()
    bridge.set_own_key_failure_handler(report)
    failure = Mock(side_effect=RuntimeError("synthetic data key restore failure"))
    monkeypatch.setattr(room.e2ee_manager.key_provider, "set_key", failure)

    try:
        assert not bridge.data_encryption_ready()
        assert track.muted
        assert not bridge.data_encryption_ready()
        report.assert_called_once_with()
        failure.assert_called_once_with(_OWN, b"K" * 16, 1)
    finally:
        await bridge.aclose()
    room.disconnect.assert_awaited_once()


@pytest.mark.asyncio
async def test_only_recent_unmuted_single_microphone_can_attribute_screen_speech() -> None:
    """A matched screen must not be attached based on a silent, stale, or second microphone."""
    room = MagicMock()
    room.remote_participants = {}
    identity = "@alice:example.org:ALICEDEV"
    audio = _AuthorizedParticipantAudioInput(room, rtc, frozenset({identity}))
    track = SimpleNamespace(sid="TR_mic", muted=False, kind=rtc.TrackKind.KIND_AUDIO)
    stream = _AudioFrameStream(MagicMock(aclose=AsyncMock()), identity, track)
    publication = SimpleNamespace(
        sid=track.sid,
        kind=track.kind,
        source=rtc.TrackSource.SOURCE_MICROPHONE,
        subscribed=True,
        muted=False,
        track=track,
    )
    room.remote_participants[identity] = SimpleNamespace(track_publications={"TR_mic": publication})
    audio._streams["TR_mic"] = identity, stream
    try:
        assert audio.sole_microphone(identity) is None
        stream.last_received = time.monotonic() - 6
        assert audio.sole_microphone(identity) is None
        stream.last_received = time.monotonic()
        assert audio.sole_microphone(identity) is publication
        publication.muted = True
        assert audio.sole_microphone(identity) is None
        publication.muted = False
        audio._streams["TR_other"] = identity, stream
        assert audio.sole_microphone(identity) is None
        del audio._streams["TR_other"]
        room.remote_participants[identity].track_publications["other"] = SimpleNamespace(**vars(publication))
        assert audio.sole_microphone(identity) is None
    finally:
        audio._streams.clear()
        await audio.aclose()
