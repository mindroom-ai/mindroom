"""The polls toolkit uses real nio pagination, Matrix payloads, and requester policy."""

from __future__ import annotations

import json
from collections import defaultdict, deque
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal
from unittest.mock import AsyncMock
from urllib.parse import parse_qs, unquote, urlsplit

import nio
import pytest
import pytest_asyncio
from nio.crypto import InboundGroupSession, OlmAccount, OutboundGroupSession
from nio.responses import RoomEventRelationsResponse

from mindroom.config.auth import AuthorizationConfig
from mindroom.constants import ACTING_REQUESTER_KEY
from mindroom.custom_tools import polls as polls_module
from mindroom.custom_tools.matrix_message import MatrixMessageTools
from mindroom.custom_tools.polls import PollsTools
from mindroom.custom_tools.room_read_history import read_room_history_window
from mindroom.matrix.client_visible_messages import RawRoomEventResponse
from mindroom.matrix.event_types import (
    STABLE_POLL_END_TYPE,
    STABLE_POLL_RESPONSE_TYPE,
    STABLE_POLL_START_TYPE,
    UNSTABLE_POLL_END_TYPE,
    UNSTABLE_POLL_RESPONSE_TYPE,
    UNSTABLE_POLL_START_TYPE,
)
from mindroom.matrix.polls import (
    PollKind,
    PollStart,
    build_poll_edit_content,
    build_poll_end_content,
    build_poll_response_content,
    build_poll_start_content,
)
from mindroom.tool_system.runtime_context import ToolRuntimeContext, tool_runtime_context
from tests.polls.conftest import wire_event
from tests.support.delivery import serve_conversation_reader
from tests.support.turn_mocks import make_visible_message
from tests.test_matrix_message_tool import _make_context

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

pytestmark = pytest.mark.asyncio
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


@pytest_asyncio.fixture
async def room(tmp_path: Path, draft: PollStart, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[_Room]:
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


async def test_create_stamps_requester_and_thread_fallback(room: _Room) -> None:
    """Send a single native poll in the inherited thread and return its generated answer IDs."""
    reader = room.context.conversation_reader
    monkeypatch_latest = AsyncMock(return_value="$latest")
    reader.latest_thread_event_id = monkeypatch_latest
    result = await room.run("create", question="Pick lunch", answers=["Pizza", "Tacos"], max_selections=2)
    assert result["status"] == "ok"
    assert result["event_id"] == "$sent1"
    assert result["room_id"] == room.context.room_id
    assert result["thread_id"] == room.context.resolved_thread_id
    [(kind, content)] = room.sent
    assert kind == "org.matrix.msc3381.poll.start"
    assert content[ACTING_REQUESTER_KEY] == _ALICE
    assert content["m.relates_to"] == {
        "rel_type": "m.thread",
        "event_id": room.context.resolved_thread_id,
        "is_falling_back": True,
        "m.in_reply_to": {"event_id": "$latest"},
    }
    assert [answer["id"] for answer in content[kind]["answers"]] == [answer["id"] for answer in result["answers"]]
    assert room.reads == ["state", "m.room.power_levels", "m.room.create", "joined_members", "m.room.encryption"]


@pytest.mark.parametrize("visibility", ["joined", "invited"])
async def test_create_checks_explicit_target_root_and_fallback_history(
    room: _Room,
    draft: PollStart,
    visibility: str,
) -> None:
    """A visible reply cannot authorize its hidden root or leak a hidden fallback event ID."""
    room.additional_state = [
        {
            "type": "m.room.history_visibility",
            "state_key": "",
            "origin_server_ts": 1,
            "content": {"history_visibility": visibility},
        },
        {"type": "m.room.member", "state_key": _ALICE, "origin_server_ts": 9, "content": {"membership": "join"}},
    ]
    room.thread_events = {
        "$old-root": wire_event("$old-root", build_poll_start_content(draft), ts=7),
        "$visible-reply": wire_event(
            "$visible-reply",
            {"msgtype": "m.text", "body": "reply", "m.relates_to": {"rel_type": "m.thread", "event_id": "$old-root"}},
            event_type="m.room.message",
            ts=19,
        ),
        "$hidden-reply": wire_event(
            "$hidden-reply",
            {"msgtype": "m.text", "body": "old reply"},
            event_type="m.room.message",
            ts=8,
        ),
        "$new-edit": wire_event(
            "$new-edit",
            {
                "msgtype": "m.text",
                "body": "edited",
                "m.relates_to": {"rel_type": "m.replace", "event_id": "$hidden-reply"},
            },
            event_type="m.room.message",
            ts=20,
        ),
    }
    reader = room.context.conversation_reader
    latest = AsyncMock(return_value="$new-edit")
    reader.latest_thread_event_id = latest
    denied = await room.run("create", thread_id="$visible-reply", question="Q?", answers=["A", "B"])
    assert denied["status"] == "error"
    assert "readable room history" in denied["message"]
    assert not room.sent
    latest.assert_not_awaited()

    room.thread_events["$old-root"]["origin_server_ts"] = 10
    created = await room.run("create", thread_id="$visible-reply", question="Q?", answers=["A", "B"])
    assert created["status"] == "ok"
    assert created["thread_id"] == "$old-root"
    [(_, content)] = room.sent
    assert content["m.relates_to"]["m.in_reply_to"] == {"event_id": "$old-root"}


async def test_get_paginates_and_decrypts_before_tally(room: _Room, draft: PollStart) -> None:
    """Decrypt the root and references, keep the latest ballot, and hide undisclosed counts."""
    hidden = replace(draft, kind=PollKind.UNDISCLOSED)
    room.root = room.encrypt(wire_event(_POLL, build_poll_start_content(hidden), sender=room.bot), with_key=True)
    vote = wire_event("$vote", build_poll_response_content(_POLL, ["a"]), event_type=UNSTABLE_POLL_RESPONSE_TYPE, ts=15)
    room.pages = [
        [room.encrypt(vote, with_key=True)],
        [
            wire_event(
                "$old",
                build_poll_response_content(_POLL, ["b"]),
                event_type=UNSTABLE_POLL_RESPONSE_TYPE,
                ts=14,
            ),
        ],
    ]
    result = await room.run("get")
    assert result["has_responses"]
    assert result["total_voters"] == 1
    assert result["complete"]
    assert result["results_hidden"]
    assert "counts" not in result
    assert "winner_ids" not in result
    assert room.reads == ["root", "state", "relations:0", "relations:1"]
    room.pages[1].append(
        wire_event("$end", build_poll_end_content(_POLL), event_type=UNSTABLE_POLL_END_TYPE, sender=room.bot, ts=16),
    )
    result = await room.run("get")
    assert result["ended"]
    assert result["end_event_id"] == "$end"
    assert result["winner_ids"] == ["a"]
    assert result["counts"] == {"a": 1, "b": 0, "c": 0}
    assert "m.room.power_levels" not in room.reads  # Root sender's end needs no current powers.


async def test_edit_keeps_exact_stable_namespace_and_ids(room: _Room, stable_content: dict[str, Any]) -> None:
    """Use the root's event type, not the default unstable start, when replacing a poll."""
    content = {**stable_content, ACTING_REQUESTER_KEY: _ALICE}
    room.root = wire_event(_POLL, content, event_type=STABLE_POLL_START_TYPE, sender=room.bot)
    result = await room.run(
        "edit",
        question="Dinner?",
        answers=[{"id": "a", "text": "Pie"}, "Tacos"],
        kind="undisclosed",
    )
    assert result["status"] == "ok"
    [(event_type, edit)] = room.sent
    assert event_type == STABLE_POLL_START_TYPE
    assert edit["m.relates_to"] == {"rel_type": "m.replace", "event_id": _POLL}
    new = edit["m.new_content"]["m.poll"]
    assert new["kind"] == "m.undisclosed"
    assert new["question"] == {"m.text": [{"body": "Dinner?"}]}
    assert new["answers"] == [
        {"m.id": "a", "m.text": [{"body": "Pie"}]},
        {"m.id": "b", "m.text": [{"body": "Tacos"}]},
    ]
    assert room.reads.count("m.room.power_levels") == 1


async def test_get_and_close_standard_name_poll(room: _Room, stable_content: dict[str, Any]) -> None:
    """Tally a literal MSC3381 ballot and emit the matching end format."""
    room.root = wire_event(
        _POLL,
        {**stable_content, ACTING_REQUESTER_KEY: _ALICE},
        event_type=STABLE_POLL_START_TYPE,
        sender=room.bot,
    )
    relation = {"rel_type": "m.reference", "event_id": _POLL}
    room.pages = [
        [
            wire_event(
                "$vote",
                {"m.relates_to": relation, "m.selections": ["b"]},
                event_type=STABLE_POLL_RESPONSE_TYPE,
                ts=14,
            ),
        ],
    ]
    result = await room.run("get")
    assert result["counts"] == {"a": 0, "b": 1, "c": 0}
    assert result["total_voters"] == 1
    assert (await room.run("close"))["status"] == "ok"
    [(event_type, content)] = room.sent
    assert event_type == STABLE_POLL_END_TYPE
    assert content["m.relates_to"] == relation
    assert content["m.text"] == [{"body": "Poll closed."}]
    assert UNSTABLE_POLL_END_TYPE not in content
    assert STABLE_POLL_END_TYPE not in content


async def test_edit_preserves_the_effective_poll_settings_unless_explicitly_changed(
    room: _Room,
    draft: PollStart,
) -> None:
    """Omitting settings preserves the latest definition, not the root's disclosed single-select defaults."""
    updated = replace(draft, kind=PollKind.UNDISCLOSED, max_selections=2)
    room.pages = [[wire_event("$edit", build_poll_edit_content(_POLL, updated), sender=room.bot, ts=12)]]
    fields = {"question": "Dinner?", "answers": ["Pizza", "Tacos"]}
    assert (await room.run("edit", **fields))["status"] == "ok"
    assert (await room.run("edit", **fields, kind="disclosed", max_selections=1))["status"] == "ok"
    first, second = [content["m.new_content"][event_type] for event_type, content in room.sent]
    assert (first["kind"], first["max_selections"]) == ("org.matrix.msc3381.poll.undisclosed", 2)
    assert (second["kind"], second["max_selections"]) == ("org.matrix.msc3381.poll.disclosed", 1)


@pytest.mark.parametrize("unreadable", [False, True], ids=["retraction", "undecryptable-edit"])
async def test_edit_fails_with_existing_activity(room: _Room, unreadable: bool) -> None:
    """Even a retraction or an undecryptable same-sender replacement seals the definition."""
    if unreadable:
        edit = wire_event(
            "$hidden-edit",
            {"m.relates_to": {"rel_type": "m.replace", "event_id": _POLL}},
            sender=room.bot,
            ts=15,
        )
        room.pages = [[room.encrypt(edit, with_key=False)]]
    else:
        room.pages = [
            [wire_event("$retracted", build_poll_response_content(_POLL, []), event_type=UNSTABLE_POLL_RESPONSE_TYPE)],
        ]
    result = await room.run("get")
    assert result["unreadable_count"] == int(unreadable)
    assert result["has_responses"] is not unreadable
    result = await room.run("edit", question="Dinner?", answers=["Pizza", "Tacos"])
    assert result["status"] == "error"
    assert not room.sent


def _restrict_history(room: _Room) -> None:
    room.additional_state = [
        {
            "type": "m.room.history_visibility",
            "state_key": "",
            "origin_server_ts": 1,
            "content": {"history_visibility": "joined"},
        },
        {"type": "m.room.member", "state_key": _ALICE, "origin_server_ts": 9, "content": {"membership": "join"}},
    ]


async def test_history_window_on_root_and_relations(room: _Room) -> None:
    """A joined-only window filters a hidden vote even if this agent can decrypt it."""
    _restrict_history(room)
    room.root["origin_server_ts"] = 8
    denied = await room.run("get")
    assert denied["status"] == "error"
    assert "readable room history" in denied["message"]
    assert room.reads == ["root", "state"]
    room.root["origin_server_ts"] = 10
    hidden = wire_event(
        "$hidden",
        build_poll_response_content(_POLL, ["a"]),
        event_type=UNSTABLE_POLL_RESPONSE_TYPE,
        ts=8,
    )
    room.pages = [[room.encrypt(hidden, with_key=True)]]
    result = await room.run("get")
    assert result["status"] == "ok"
    assert not result["has_responses"]
    assert result["total_voters"] == 0
    assert result["unreadable_count"] == 0
    assert not result["complete"]
    assert (await room.run("close"))["status"] == "error"
    assert not room.sent


async def test_matrix_message_read_does_not_advertise_poll_edits(room: _Room) -> None:
    """An agent-authored poll is visible but not editable as a text message."""
    poll = replace(
        make_visible_message(event_id=_POLL, sender=room.bot, content=room.root["content"], timestamp=10),
        event_type=room.root["type"],
    )
    serve_conversation_reader(room.context.conversation_reader, [poll])
    with tool_runtime_context(room.context):
        result = json.loads(await MatrixMessageTools().matrix_message(action="read"))
    [option] = result["edit_options"]
    assert option["event_id"] == _POLL
    assert option["can_edit"] is False
    assert "edit_action" not in option


@pytest.mark.parametrize("visibility", ["clear", "decrypted", "hidden", "no-key"])
async def test_matrix_message_edit_refuses_polls(
    room: _Room,
    visibility: Literal["clear", "decrypted", "hidden", "no-key"],
) -> None:
    """Only a readable poll reveals that it needs the dedicated edit tool."""
    _restrict_history(room)
    if visibility == "hidden":
        room.root["origin_server_ts"] = 8
    if visibility != "clear":
        room.root = room.encrypt(room.root, with_key=visibility != "no-key")
    with tool_runtime_context(room.context):
        result = json.loads(await MatrixMessageTools().matrix_message(action="edit", event_id=_POLL, message="Dinner?"))
    assert result["status"] == "error"
    assert result["message"] == (
        'Use polls(action="edit") to edit a poll.'
        if visibility in ("clear", "decrypted")
        else "Target event is unavailable."
    )
    assert not room.sent


async def test_edited_poll_root_is_visible_in_joined_history(room: _Room, draft: PollStart) -> None:
    """A visible native poll can prove the original content of its edited thread root."""
    _restrict_history(room)
    window = await read_room_history_window(room.context, room.context.room_id)
    assert not window.is_unrestricted
    poll = replace(
        make_visible_message(event_id=_POLL, sender=room.bot, content=room.root["content"], timestamp=10),
        event_type=room.root["type"],
    )
    poll.apply_edit(
        body="",
        timestamp=12,
        latest_event_id="$edit",
        content=build_poll_start_content(replace(draft, question="Dinner?")),
    )
    assert await window.allows_thread(_POLL, [poll])
    assert room.reads == ["state", "root"]


async def test_relation_ceiling_refuses_writes(room: _Room, monkeypatch: pytest.MonkeyPatch) -> None:
    """A still-continuing paginated read never authorizes an edit or end."""
    monkeypatch.setattr(polls_module, "_MAX_RELATION_EVENTS", 1)
    room.pages = [[wire_event("$one", {}, event_type="m.reaction")], [wire_event("$two", {}, event_type="m.reaction")]]
    result = await room.run("get")
    assert result["status"] == "ok"
    assert not result["complete"]
    assert "relations:1" in room.reads
    assert (await room.run("edit", question="Dinner?", answers=["Pizza", "Tacos"]))["status"] == "error"
    assert (await room.run("close"))["status"] == "error"
    assert not room.sent


@pytest.mark.parametrize("action", ["edit", "close"])
async def test_requester_cannot_borrow_sender_authority(room: _Room, action: Literal["edit", "close"]) -> None:
    """The poll sender has authority, but a distinct requester needs their own grant."""
    room.context = replace(room.context, requester_id=_BOB)
    room.powers = {"users": {_BOB: 60}, "redact": 50, "events": {"m.room.redaction": 70}}
    kwargs = {"question": "Dinner?", "answers": ["Pizza", "Tacos"]} if action == "edit" else {}
    result = await room.run(action, **kwargs)
    assert result["status"] == "error"
    assert "Requester" in result["message"]
    assert not room.sent
    room.powers["users"][_BOB] = 70
    assert (await room.run(action, **kwargs))["status"] == "ok"


async def test_close_requires_both_actors_and_rejects_forged_marker(room: _Room) -> None:
    """A requester cannot borrow another account's power, or gain power from untrusted provenance."""
    room.root["sender"] = _ALICE
    assert "sending account" in (await room.run("close"))["message"]
    room.context = replace(room.context, requester_id=_BOB)
    room.root["content"][ACTING_REQUESTER_KEY] = _BOB
    room.powers = {"users": {room.bot: 100}}
    assert "poll sender" in (await room.run("edit", question="Q?", answers=["A", "B"]))["message"]
    assert "Requester" in (await room.run("close"))["message"]
    assert not room.sent


async def test_v12_creator_moderation_and_idempotent_refusal(room: _Room, draft: PollStart) -> None:
    """Room v12 additional creators have redact power despite being absent from users."""
    room.create = {"room_version": "12", "additional_creators": [room.bot]}
    room.root = wire_event(_POLL, build_poll_start_content(replace(draft, kind=PollKind.UNDISCLOSED)), sender=_ALICE)
    room.powers = {"redact": 80, "events": {"m.room.redaction": 100}}
    vote = wire_event(
        "$hidden",
        build_poll_response_content(_POLL, ["a"]),
        event_type=UNSTABLE_POLL_RESPONSE_TYPE,
        ts=15,
    )
    room.pages = [[room.encrypt(vote, with_key=False)]]
    result = await room.run("close")
    assert result["status"] == "ok"
    [(event_type, content)] = room.sent
    assert event_type == UNSTABLE_POLL_END_TYPE
    assert content["body"] == "Poll closed."
    room.pages[0].append(wire_event(result["event_id"], content, event_type=event_type, sender=room.bot, ts=16))
    read = await room.run("get")
    assert read["ended"]
    assert read["end_event_id"] == result["event_id"]
    assert read["unreadable_count"] == 1
    assert not read["complete"]
    assert "winner_ids" not in read
    assert "already closed" in (await room.run("close"))["message"]
    assert len(room.sent) == 1


async def test_unreadable_retraction_withholds_stale_tally_but_does_not_block_close(room: _Room) -> None:
    """An unreadable newer reference from an ordinary voter can change the tally but cannot end the poll."""
    votes = [
        wire_event(event_id, build_poll_response_content(_POLL, ids), event_type=UNSTABLE_POLL_RESPONSE_TYPE, ts=ts)
        for event_id, ids, ts in (("$vote", ["a"], 14), ("$retraction", [], 15))
    ]
    room.pages = [[votes[0], room.encrypt(votes[1], with_key=False)]]
    result = await room.run("get")
    assert result["status"] == "ok"
    assert not result["complete"]
    assert result["unreadable_count"] == 1
    assert "counts" not in result
    assert (await room.run("close"))["status"] == "ok"


@pytest.mark.parametrize("moderator", [False, True], ids=["poll-author", "moderator"])
async def test_unreadable_reference_from_authorized_closer_blocks_close(room: _Room, moderator: bool) -> None:
    """A sender who may end the poll might already have done so with an unreadable event."""
    room.powers = {"users": {_BOB: 50}}
    end = wire_event(
        "$hidden-end",
        build_poll_end_content(_POLL),
        event_type=UNSTABLE_POLL_END_TYPE,
        sender=_BOB if moderator else room.bot,
        ts=15,
    )
    room.pages = [[room.encrypt(end, with_key=False)]]
    result = await room.run("get")
    assert not result["complete"]
    assert result["unreadable_count"] == 1
    assert "complete poll history" in (await room.run("close"))["message"]
    assert not room.sent


@pytest.mark.parametrize("action", ["create", "edit", "close"])
async def test_poll_write_fails_when_power_is_unreadable(
    room: _Room,
    action: Literal["create", "edit", "close"],
) -> None:
    """An unavailable power-level read never authorizes sending a poll event."""
    room.powers = None
    kwargs = {"question": "Q?", "answers": ["A", "B"]} if action != "close" else {}
    assert "power levels" in (await room.run(action, **kwargs))["message"]
    assert not room.sent


@pytest.mark.parametrize(
    ("action", "event_type"),
    [("create", UNSTABLE_POLL_START_TYPE), ("edit", STABLE_POLL_START_TYPE), ("close", STABLE_POLL_END_TYPE)],
)
async def test_poll_write_requires_both_actors_to_meet_event_send_level(
    room: _Room,
    stable_content: dict[str, Any],
    action: Literal["create", "edit", "close"],
    event_type: str,
) -> None:
    """Even the original requester needs send power, for the exact event type being written."""
    room.root = wire_event(
        _POLL,
        {**stable_content, ACTING_REQUESTER_KEY: _ALICE},
        event_type=STABLE_POLL_START_TYPE,
        sender=room.bot,
    )
    kwargs = {"question": "Q?", "answers": ["A", "B"]} if action != "close" else {}
    room.powers = {"events": {event_type: 50}, "users": {room.bot: 50}}
    denied = await room.run(action, **kwargs)
    assert denied["status"] == "error"
    assert denied["message"] == f"Requester lacks permission to send {event_type} in this room."

    room.powers["users"] = {_ALICE: 50}
    denied = await room.run(action, **kwargs)
    assert denied["status"] == "error"
    assert denied["message"] == f"The sending account lacks permission to send {event_type} in this room."

    room.powers["users"][room.bot] = 50
    room.powers["events"][event_type] = None
    assert "power levels" in (await room.run(action, **kwargs))["message"]
    assert not room.sent

    room.powers["events"][event_type] = 50
    assert (await room.run(action, **kwargs))["status"] == "ok"
    assert [wire_type for wire_type, _ in room.sent] == [event_type]


async def test_encrypted_poll_requires_requester_power_for_encrypted_envelope(room: _Room) -> None:
    """The logical start type being allowed does not let the requester bypass the encrypted send threshold."""
    room.encrypted = True
    room.context.client.rooms[room.context.room_id].encrypted = True
    room.powers = {"events": {"m.room.encrypted": 50}, "users": {room.bot: 50}}
    denied = await room.run("create", thread_id="room", question="Q?", answers=["A", "B"])
    assert denied["status"] == "error"
    assert denied["message"] == "Requester lacks permission to send m.room.encrypted in this room."
    assert not room.sent


@pytest.mark.parametrize(
    ("action", "event_type"),
    [("create", UNSTABLE_POLL_START_TYPE), ("edit", UNSTABLE_POLL_START_TYPE), ("close", UNSTABLE_POLL_END_TYPE)],
)
async def test_poll_write_uses_only_the_power_of_joined_requester_ids(
    room: _Room,
    action: Literal["create", "edit", "close"],
    event_type: str,
) -> None:
    """An alias can't lend its membership to a non-joined canonical account with retained power."""
    config = room.context.config.model_copy(update={"authorization": AuthorizationConfig(aliases={_ALICE: [_BRIDGE]})})
    room.context = replace(room.context, config=config)
    room.joined = {_BRIDGE}
    room.powers = {"events": {event_type: 50}, "users": {room.bot: 50, _ALICE: 100}}
    kwargs = {"question": "Q?", "answers": ["A", "B"]} if action != "close" else {}
    denied = await room.run(action, **kwargs)
    assert denied["status"] == "error"
    assert denied["message"] == f"Requester lacks permission to send {event_type} in this room."
    assert not room.sent

    room.powers["users"] = {room.bot: 50, _BRIDGE: 50}
    assert (await room.run(action, **kwargs))["status"] == "ok"


@pytest.mark.parametrize("action", ["edit", "close"])
async def test_poll_moderation_requires_a_joined_requester(room: _Room, action: Literal["edit", "close"]) -> None:
    """A non-joined account's power cannot authorize an edit or close even if the joined alias can send."""
    config = room.context.config.model_copy(update={"authorization": AuthorizationConfig(aliases={_ALICE: [_BRIDGE]})})
    room.context = replace(room.context, config=config)
    room.joined = {_BRIDGE}
    room.root["content"][ACTING_REQUESTER_KEY] = _BOB
    room.powers = {"users": {_ALICE: 100, _BRIDGE: 10}}
    kwargs = {"question": "Q?", "answers": ["A", "B"]} if action == "edit" else {}
    assert (await room.run(action, **kwargs))["message"] == f"Requester is not authorized to {action} this poll."
    assert not room.sent

    room.powers["users"] = {_BRIDGE: 50}
    assert (await room.run(action, **kwargs))["status"] == "ok"


async def test_poll_close_cannot_split_ownership_and_send_power_between_joined_ids(room: _Room) -> None:
    """The join, close authority, and power to send must belong to the same requester account."""
    config = room.context.config.model_copy(update={"authorization": AuthorizationConfig(aliases={_ALICE: [_BRIDGE]})})
    room.context = replace(room.context, config=config)
    room.joined = {_ALICE, _BRIDGE}
    room.root["sender"] = _BRIDGE
    room.powers = {"events": {UNSTABLE_POLL_END_TYPE: 40}, "users": {room.bot: 50, _ALICE: 40}}
    denied = await room.run("close")
    assert denied["message"] == f"Requester lacks permission to send {UNSTABLE_POLL_END_TYPE} in this room."
    assert not room.sent

    room.powers["users"][_BRIDGE] = 40
    assert (await room.run("close"))["status"] == "ok"


@pytest.mark.parametrize("joined", [None, {_BOB}], ids=["unreadable", "not-joined"])
async def test_poll_write_requires_verified_requester_membership(room: _Room, joined: set[str] | None) -> None:
    """The current conversation alone doesn't prove the requester is joined."""
    room.joined = joined
    result = await room.run("create", question="Q?", answers=["A", "B"])
    assert result["status"] == "error"
    assert "membership" in result["message"]
    assert not room.sent


async def test_single_event_size_and_encryption_guards(room: _Room) -> None:
    """A native poll cannot spill into sidecars or leak through a stale plaintext room cache."""
    oversized = await room.run("create", thread_id="room", question="x" * 65000, answers=["A", "B"])
    assert oversized["status"] == "error"
    assert "size" in oversized["message"]
    room.encrypted = True  # State says encrypted, but the sync cache still says plaintext.
    sealed = await room.run("create", thread_id="room", question="Q?", answers=["A", "B"])
    assert sealed["status"] == "error"
    assert "encryption" in sealed["message"]
    assert not room.sent


async def test_create_cannot_post_to_inherited_subagent_thread(room: _Room) -> None:
    """A delegated child must report to its caller instead of posting an inherited-thread poll."""
    room.context = replace(room.context, _delegated_child=True)
    denied = await room.run("create", question="Q?", answers=["A", "B"])
    assert denied["status"] == "error"
    assert "inherited" in denied["message"]
    assert not room.sent
