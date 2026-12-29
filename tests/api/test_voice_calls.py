"""Native call discovery, handshake and media on the same client session."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient
from starlette.testclient import WebSocketDenialResponse

from mindroom import voice_calls
from mindroom.api import client_sessions, main
from mindroom.api.app_state import ensure_app_state
from mindroom.config.calls import CallsConfig
from mindroom.contacts.store import ContactParty, ContactRecord, ContactSide, update_contacts
from mindroom.matrix_rtc.call_manager import ActiveWsCall, CallBusyError, WsCallEnd
from mindroom.matrix_rtc.transcript import CallTranscript
from tests.api.test_plugin_room_agents import ALICE, BOB, CAROL, DAVE, ROOM, _agents, _Room, _room
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.test_generated_agents import _load, _personal, _with_template

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator
    from pathlib import Path

    from mindroom.matrix_rtc.ws_bridge import WebSocketVoiceBridge

pytestmark = pytest.mark.usefixtures("enforce_turn_authorization")
_DISCOVERY = f"/api/calls/v1/rooms/{ROOM}/agents"
_ORIGIN = "https://voice.client.example"
_START = {"type": "start", "version": 1, "sample_rate": 16_000, "channels": 1, "frame_ms": 20, "thread_id": "$root"}


@dataclass
class _Probe:
    voice_backend_available: bool = True
    busy: bool = False
    started: list[tuple[str, str, str | None]] = field(default_factory=list)
    received: list[object] = field(default_factory=list)
    closed: int = 0
    end: WsCallEnd | None = None

    def is_authorized_call_member(self, user_id: str, room_id: str) -> bool:
        return user_id == ALICE and room_id == ROOM

    def is_busy_for(self, _requester_id: str, _room_id: str) -> bool:
        return self.busy

    @asynccontextmanager
    async def open_ws_call(
        self,
        *,
        room_id: str,
        requester_id: str,
        thread_id: str | None,
        bridge: WebSocketVoiceBridge,
        end: WsCallEnd,
    ) -> AsyncIterator[ActiveWsCall]:
        if self.busy:
            raise CallBusyError
        self.started.append((room_id, requester_id, thread_id))
        self.end = end
        await bridge.start_agent(Mock())
        try:
            yield ActiveWsCall("call-1", "Coder", Mock(spec=CallTranscript), will_writeback=True)
        finally:
            await bridge.aclose()


@dataclass
class _Client:
    probe: _Probe
    http: TestClient
    path: str
    notes_path: str

    def headers(self, user: str = ALICE) -> dict[str, str]:
        token = client_sessions.client_session_store(self.http.app).create(user).token  # type: ignore[arg-type]
        return {"Authorization": f"Bearer {token}"}


def _calls(agent_name: str) -> CallsConfig:
    return CallsConfig.model_validate(
        {
            "enabled": True,
            "profiles": {
                "speech": {
                    "backend": "realtime",
                    "model": "gpt-realtime",
                    "credentials_service": "openai",
                    "voice": "marin",
                },
            },
            "agents": {agent_name: "speech"},
        },
    )


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Client]:
    """Serve real client-session and room policy checks; replace only the voice provider/lifecycle boundary."""
    room = _room(tmp_path, _agents(), MINDROOM_COMPUTER_ALLOWED_ORIGINS=f'["{_ORIGIN}"]')
    room.config.calls = _calls("coder")
    room.app.add_middleware(main._RuntimeDashboardCorsMiddleware, api_app=room.app, fallback_runtime_paths=room.paths)
    room.app.include_router(voice_calls.router)
    room.app.include_router(voice_calls.direct_router)
    room.app.include_router(client_sessions.router)
    probe = _Probe()
    monkeypatch.setattr(room.bots["coder"], "call_manager", probe, raising=False)

    class ProbeBridge:
        def __init__(self, **callbacks: Callable) -> None:
            self._send = callbacks["on_audio_frame"]
            self._control = callbacks["on_control_event"]
            self._state = callbacks["on_state_changed"]
            self._caption = callbacks["on_transcript"]

        async def start_agent(self, _options: object) -> None:
            self._state("listening")

        def push_audio(self, pcm: bytes) -> None:
            probe.received.append(pcm)
            self._caption("user", "Hi")
            self._control({"type": "output_segment", "segment_id": 1, "event": "start"})
            self._send(bytes(640))
            if pcm == b"\x02\x00":
                self._control({"type": "clear_output", "segment_id": 1})
            else:
                self._control({"type": "output_segment", "segment_id": 1, "event": "flush"})

        def set_muted(self, *, muted: bool) -> None:
            probe.received.append(muted)

        def on_playout_ack(self, segment_id: int, event: str, played_samples: int) -> None:
            probe.received.append((segment_id, event, played_samples))

        async def aclose(self) -> None:
            probe.closed += 1

    monkeypatch.setattr(voice_calls, "WebSocketVoiceBridge", ProbeBridge)
    with TestClient(room.app) as http:
        yield _Client(probe, http, f"{_DISCOVERY}/{room.ids['coder']}", f"{_DISCOVERY}/{room.ids['notes']}")


def test_discovery_only_lists_callable_joined_agents(client: _Client) -> None:
    """Discovery wires up room admission, no-store and browser-client CORS."""
    assert client.http.get(_DISCOVERY).status_code == 401
    assert client.http.get(_DISCOVERY, headers=client.headers(DAVE)).status_code == 403
    assert client.http.get(_DISCOVERY, headers=client.headers(CAROL)).json() == {"calls_enabled": True, "agents": []}
    client.probe.busy = True
    response = client.http.get(_DISCOVERY, headers={**client.headers(), "Origin": _ORIGIN})
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["access-control-allow-origin"] == _ORIGIN
    assert response.json() == {
        "calls_enabled": True,
        "agents": [
            {
                "agent_name": "coder",
                "user_id": client.path.rsplit("/", 1)[1],
                "display_name": "Coder",
                "busy": True,
                "voice_available": True,
            },
        ],
    }
    client.probe.voice_backend_available = False
    assert not client.http.get(_DISCOVERY, headers=client.headers()).json()["agents"][0]["voice_available"]


def test_discovery_reuses_its_admission_roster_but_next_request_reads_fresh(
    client: _Client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Discovery needs one roster per request, and a later request cannot use the old grant."""
    state = ensure_app_state(client.http.app)  # type: ignore[arg-type]
    roster = AsyncMock(side_effect=[{ALICE: "Alice", client.path.rsplit("/", 1)[1]: "Coder"}, {}])
    monkeypatch.setattr(state, "room_members", roster)
    headers = client.headers()
    assert client.http.get(_DISCOVERY, headers=headers).json()["agents"][0]["voice_available"]
    roster.assert_awaited_once_with(ROOM)
    assert client.http.get(_DISCOVERY, headers=headers).status_code == 403
    assert roster.await_count == 2


def test_contact_room_does_not_offer_the_owners_agent_or_accept_a_call(tmp_path: Path) -> None:
    """Being the personal agent's owner does not bypass contact-room message policy."""
    data = _with_template()
    data["personal_agents"]["mind"]["agent"]["contacts"] = {}
    room = _Room(_load(tmp_path, data, entries=[_personal(ALICE)]), test_runtime_paths(tmp_path), ("mind_alice",))
    room.config.calls = _calls("mind_alice")
    probe = room.bots["mind_alice"].call_manager = _Probe()
    room.app.include_router(voice_calls.router)
    room.app.include_router(voice_calls.direct_router)
    token = client_sessions.client_session_store(room.app).create(ALICE).token
    headers = {"Authorization": f"Bearer {token}"}
    with TestClient(room.app) as http:
        assert http.get(_DISCOVERY, headers=headers).json()["agents"][0]["voice_available"]
        record = ContactRecord(
            id="first-contact",
            status="active",
            requester=ContactParty(kind="agent", id="mind_alice", owner=ALICE),
            target=ContactParty(kind="person", id=BOB, owner=BOB),
            reason="Plan the trip",
            requester_side=ContactSide(),
            target_side=ContactSide(),
            origin_room_id="!personal:localhost",
            origin_thread_id=None,
            room_id=ROOM,
        )
        update_contacts(room.paths, lambda book: book.contacts.append(record))
        assert http.get(_DISCOVERY, headers=headers).json() == {"calls_enabled": True, "agents": []}
        with (
            pytest.raises(WebSocketDenialResponse) as denied,
            http.websocket_connect(f"{_DISCOVERY}/{room.ids['mind_alice']}", headers=headers),
        ):
            pytest.fail("A contact room accepted a direct call")
        assert denied.value.status_code == 403
    assert not probe.started


def test_native_full_duplex_call(client: _Client) -> None:
    """Ready follows admission, PCM and control packets are ordered, and hangup drains the call."""
    with client.http.websocket_connect(client.path, headers=client.headers()) as socket:
        assert socket.accepted_subprotocol is None
        socket.send_json(_START)
        assert socket.receive_json() == {
            "type": "ready",
            "version": 1,
            "call_id": "call-1",
            "sample_rate": 16_000,
            "channels": 1,
            "frame_ms": 20,
            "agent_display_name": "Coder",
        }
        assert socket.receive_json() == {"type": "state", "state": "listening"}
        pcm = b"\x01\x00" * 320
        socket.send_bytes(pcm)
        assert socket.receive_json() == {"type": "transcript", "role": "user", "text": "Hi", "final": True}
        assert socket.receive_json() == {"type": "output_segment", "segment_id": 1, "event": "start"}
        assert socket.receive_bytes() == bytes(640)
        assert socket.receive_json() == {"type": "output_segment", "segment_id": 1, "event": "flush"}
        socket.send_json({"type": "playout", "segment_id": 1, "event": "finished", "played_samples": 320})
        socket.send_json({"type": "mute", "muted": True})
        socket.send_json({"type": "end", "reason": "hangup"})
        assert socket.receive_json() == {"type": "ended", "reason": "hangup", "will_writeback": True}
        assert socket.receive()["code"] == 1000
    assert client.probe.started == [(ROOM, ALICE, "$root")]
    assert client.probe.received == [pcm, (1, "finished", 320), True]
    assert client.probe.closed == 1


@pytest.mark.parametrize(
    "change",
    [{"version": True}, {"sample_rate": 24_000}, {"channels": 2}, {"frame_ms": 30}, None],
)
def test_invalid_or_missing_start_never_starts_the_provider(
    client: _Client,
    monkeypatch: pytest.MonkeyPatch,
    change: dict[str, object] | None,
) -> None:
    """Reject bad v1 negotiation, including booleans in numeric fields, and bound idle connections."""
    monkeypatch.setattr(voice_calls, "_START_TIMEOUT_S", 0.05)
    with client.http.websocket_connect(client.path, headers=client.headers()) as socket:
        if change is not None:
            socket.send_json(_START | change)
        error = socket.receive_json()
        assert error["code"] == "invalid_start"
        assert error["fatal"] is True
        assert socket.receive()["code"] == 1008
    assert not client.probe.started


@pytest.mark.parametrize(
    ("frame", "code"),
    [(b"x", 1003), (bytes(6402), 1009), ("not JSON", 1008), (" " * 16_385, 1009)],
)
def test_malformed_media_closes_the_call(client: _Client, frame: str | bytes, code: int) -> None:
    """Reject oversized, odd-byte or invalid controls without forwarding them or leaking the provider."""
    with client.http.websocket_connect(client.path, headers=client.headers()) as socket:
        socket.send_json(_START)
        assert socket.receive_json()["type"] == "ready"
        assert socket.receive_json()["type"] == "state"
        socket.send_bytes(frame) if isinstance(frame, bytes) else socket.send_text(frame)
        assert socket.receive_json()["fatal"] is True
        assert socket.receive()["code"] == code
    assert not client.probe.received
    assert client.probe.closed == 1


def test_unauthorized_and_busy_clients_do_not_start_a_provider(client: _Client) -> None:
    """A disabled or denied target fails the handshake; busy is reported in the v1 protocol."""
    with (
        pytest.raises(WebSocketDenialResponse) as denied,
        client.http.websocket_connect(
            client.notes_path,
            headers=client.headers(),
        ),
    ):
        pytest.fail("A non-callable agent accepted a call")
    assert denied.value.status_code == 403
    with (
        pytest.raises(WebSocketDenialResponse) as denied,
        client.http.websocket_connect(
            client.path,
            headers=client.headers(CAROL),
        ),
    ):
        pytest.fail("An unauthorized caller was admitted")
    assert denied.value.status_code == 403
    client.probe.busy = True
    with client.http.websocket_connect(client.path, headers=client.headers()) as socket:
        socket.send_json(_START)
        assert socket.receive_json()["code"] == "busy"
        assert socket.receive()["code"] == 1008
    assert not client.probe.started


def test_revoking_client_session_stops_media_and_requests_sign_in(client: _Client) -> None:
    """A native client signed out during a call gets 4401 and the provider shuts down."""
    headers = client.headers()
    with client.http.websocket_connect(client.path, headers=headers) as socket:
        socket.send_json(_START)
        assert socket.receive_json()["type"] == "ready"
        assert socket.receive_json()["type"] == "state"
        assert client.http.delete("/api/client-sessions", headers=headers).status_code == 204
        assert socket.receive()["code"] == 4401
    assert client.probe.closed == 1


@pytest.mark.parametrize("reason", ["provider_closed", "revoked"])
def test_barge_in_drops_queued_pcm_and_call_can_end_server_side(
    client: _Client,
    reason: Literal["provider_closed", "revoked"],
) -> None:
    """A clear overtakes unsent PCM; a terminal revocation vetoes even planned writeback."""
    with client.http.websocket_connect(client.path, headers=client.headers()) as socket:
        socket.send_json(_START)
        assert socket.receive_json()["type"] == "ready"
        assert socket.receive_json()["type"] == "state"
        socket.send_bytes(b"\x02\x00")
        assert socket.receive_json()["type"] == "transcript"
        assert socket.receive_json()["type"] == "output_segment"
        assert socket.receive_json() == {"type": "clear_output", "segment_id": 1}
        assert client.http.portal is not None
        assert client.probe.end is not None
        client.http.portal.call(client.probe.end.finish, reason)
        assert socket.receive_json() == {"type": "ended", "reason": reason, "will_writeback": reason != "revoked"}
        assert socket.receive()["code"] == 1000
    assert client.probe.closed == 1
