"""In-memory Matrix transport for exercising native poll actions end to end."""

from __future__ import annotations

import json
from collections import defaultdict, deque
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import parse_qs, unquote, urlsplit

import nio
import pytest_asyncio
from nio.crypto import InboundGroupSession, OlmAccount, OutboundGroupSession
from nio.responses import RoomEventRelationsResponse

from mindroom.constants import ACTING_REQUESTER_KEY
from mindroom.custom_tools.polls import PollsTools
from mindroom.matrix.client_visible_messages import RawRoomEventResponse
from mindroom.matrix.event_types import STABLE_POLL_START_TYPE, UNSTABLE_POLL_RESPONSE_TYPE
from mindroom.matrix.polls import build_poll_start_content
from mindroom.tool_system.runtime_context import tool_runtime_context
from tests.polls.conftest import build_poll_response_content, wire_event
from tests.test_matrix_message_tool import _make_context

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    import pytest

    from mindroom.matrix.polls import PollStart
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

_POLL = "$poll"
_ALICE = "@alice:localhost"
_BOB = "@bob:localhost"
_BRIDGE = "@bridge_alice:localhost"


@dataclass
class _Room:
    context: ToolRuntimeContext
    root: dict[str, Any]
    pages: list[list[dict[str, Any]]] = field(default_factory=lambda: [[]])
    sent: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    reads: list[str] = field(default_factory=list)
    powers: dict[str, Any] | None = field(default_factory=dict)
    joined: set[str] | None = field(default_factory=lambda: {_ALICE, _BOB})
    create: dict[str, Any] = field(default_factory=dict)
    additional_state: list[dict[str, Any]] = field(default_factory=list)
    thread_events: dict[str, dict[str, Any]] = field(default_factory=dict)
    encrypted: bool = False

    @property
    def bot(self) -> str:
        return self.context.client.user_id

    def use_stable_root(self, content: dict[str, Any]) -> None:
        """Set the root to an agent-authored poll in the stable namespace."""
        self.root = wire_event(
            _POLL,
            {**content, ACTING_REQUESTER_KEY: _ALICE},
            event_type=STABLE_POLL_START_TYPE,
            sender=self.bot,
        )

    async def run(
        self,
        action: Literal["create", "get", "edit", "close"],
        **kwargs: Any,  # noqa: ANN401
    ) -> dict[str, Any]:
        if action != "create":
            kwargs.setdefault("event_id", _POLL)
        with tool_runtime_context(self.context):
            return json.loads(await PollsTools().polls(action, **kwargs))

    async def send(
        self,
        response: type[nio.Response],
        method: str,
        path: str,
        data: str | None = None,
        response_data: tuple[str, ...] = (),
    ) -> nio.Response:
        url = urlsplit(path)
        if response is nio.RoomSendResponse:
            assert method == "PUT"
            assert data is not None
            event_type = unquote(url.path.split("/")[-2])
            self.sent.append((event_type, json.loads(data)))
            return response.from_dict({"event_id": f"$sent{len(self.sent)}"}, *response_data)
        assert method == "GET"
        if response in (RawRoomEventResponse, nio.RoomGetEventResponse):
            event_id = unquote(url.path.rsplit("/", 1)[-1])
            self.reads.append("root" if event_id == _POLL else event_id)
            source = self.root if event_id == _POLL else self.thread_events[event_id]
            return response.from_dict(source, *response_data)
        if response is RoomEventRelationsResponse:
            assert unquote(url.path).endswith(f"/relations/{_POLL}")
            query = parse_qs(url.query)
            assert "recurse" not in query
            page = int(query.get("from", ["0"])[0])
            self.reads.append(f"relations:{page}")
            payload: dict[str, Any] = {"chunk": [{"room_id": self.context.room_id, **e} for e in self.pages[page]]}
            if page + 1 < len(self.pages):
                payload["next_batch"] = str(page + 1)
            return response.from_dict(payload, *response_data)
        if response is nio.RoomGetStateResponse:
            self.reads.append("state")
            return response(
                [
                    {"type": "m.room.create", "state_key": "", "sender": _ALICE, "content": self.create},
                    *self.additional_state,
                ],
                self.context.room_id,
            )
        return self.room_state_or_members(response, unquote(url.path), response_data)

    def room_state_or_members(
        self,
        response: type[nio.Response],
        path: str,
        response_data: tuple[str, ...],
    ) -> nio.Response:
        """Serve single state events and the roster used for poll write authorization."""
        if response is nio.JoinedMembersResponse:
            self.reads.append("joined_members")
            if self.joined is None:
                return nio.JoinedMembersError("Unavailable", "M_FORBIDDEN", room_id=self.context.room_id)
            return response.from_dict({"joined": {user_id: {} for user_id in self.joined | {self.bot}}}, *response_data)
        assert response is nio.RoomGetStateEventResponse
        key = path.rstrip("/").split("/")[-1]
        self.reads.append(key)
        content = {
            "m.room.create": self.create,
            "m.room.power_levels": self.powers,
            "m.room.encryption": {"algorithm": "m.megolm.v1.aes-sha2"} if self.encrypted else None,
        }[key]
        if content is None:
            return nio.RoomGetStateEventError("Not found", "M_NOT_FOUND", room_id=self.context.room_id)
        return response.from_dict(content, *response_data)

    def encrypt(self, clear: dict[str, Any], *, with_key: bool) -> dict[str, Any]:
        """Use real Megolm ciphertext and expose the cleartext relation that indexes it."""
        client, room_id = self.context.client, self.context.room_id
        peer, session = OlmAccount(), OutboundGroupSession()
        sender_key = peer.identity_keys["curve25519"]
        if with_key:
            assert client.olm is not None
            inbound = InboundGroupSession(session.session_key, peer.identity_keys["ed25519"], sender_key, room_id)
            client.olm.inbound_group_store.add(inbound)
        session.mark_as_shared()
        content = {
            "algorithm": "m.megolm.v1.aes-sha2",
            "sender_key": sender_key,
            "session_id": session.id,
            "device_id": "PEER",
            "ciphertext": session.encrypt(
                json.dumps({"room_id": room_id, "type": clear["type"], "content": clear["content"]}),
            ),
        }
        if "m.relates_to" in clear["content"]:
            content["m.relates_to"] = clear["content"]["m.relates_to"]
        return {**clear, "type": "m.room.encrypted", "content": content}


@pytest_asyncio.fixture(name="room")
async def room_fixture(tmp_path: Path, draft: PollStart, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[_Room]:
    """Use genuine wire parsing, room state, policy and send preparation with an in-memory transport."""
    context = _make_context(storage_path=tmp_path, requester_id=_ALICE)
    crypto_path = tmp_path / "crypto"
    crypto_path.mkdir()
    client = nio.AsyncClient("https://localhost", store_path=str(crypto_path))
    client.restore_login(context.client.user_id, "DEVICE", "test-token")
    client.rooms.update(context.client.rooms)
    content = build_poll_start_content(draft)
    content[ACTING_REQUESTER_KEY] = _ALICE
    server = _Room(replace(context, client=client), wire_event(_POLL, content, sender=client.user_id))
    monkeypatch.setattr(client, "_send", server.send)
    monkeypatch.setattr(PollsTools, "_recent_actions", defaultdict(deque))
    try:
        yield server
    finally:
        await client.close()


def _restrict_history(room: _Room, visibility: str = "joined") -> None:
    room.additional_state = [
        {
            "type": "m.room.history_visibility",
            "state_key": "",
            "origin_server_ts": 1,
            "content": {"history_visibility": visibility},
        },
        {"type": "m.room.member", "state_key": _ALICE, "origin_server_ts": 9, "content": {"membership": "join"}},
    ]


def _vote(event_id: str, ids: list[str], *, ts: int = 10) -> dict[str, Any]:
    return wire_event(event_id, build_poll_response_content(_POLL, ids), event_type=UNSTABLE_POLL_RESPONSE_TYPE, ts=ts)
