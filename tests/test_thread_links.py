"""Linked threads use the registered tool and actual Matrix send operations."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import nio
import pytest
from aiohttp import web
from nio.crypto import OlmAccount
from nio.durable import open_durable_sync

from mindroom.attachments.storage import register_local_attachment
from mindroom.contacts.store import ContactParty, ContactRecord, ContactSide, update_contacts
from mindroom.custom_tools.matrix_message import MatrixMessageTools
from mindroom.custom_tools.thread_links import ThreadLinksTools
from mindroom.matrix.client_session import MindRoomAsyncClient
from mindroom.matrix.conversation_reads import ConversationReader
from mindroom.matrix.journal_ingress import ingestion_timeline_views
from mindroom.matrix_content_keys import SUPPRESS_PUSH_KEY
from mindroom.message_target import MessageTarget
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import tool_runtime_context
from tests.matrix_state_helpers import room_state_from_room
from tests.runtime_fixture_helpers import make_relation_lookup
from tests.support.delivery import make_thread_reply_lookup
from tests.test_matrix_agent_discovery import context as context  # noqa: PLC0414
from tests.test_matrix_message_idempotency import transport as transport  # noqa: PLC0414
from tests.test_membership_encryption_ownership import PEER, ROOM, USER, _membership_app, _seed_peer_keys

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from mindroom.event_journal.store import EventJournalStore
    from mindroom.matrix.conversation_hydration import ConversationHydrator
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from tests.test_matrix_message_idempotency import MatrixTransport

pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures("enforce_turn_authorization")]
_FIXTURE = Path(__file__).resolve().parents[1] / "docs/dev/thread-links-v1.json"


async def test_catalog_offers_action_scoped_thread_links(context: ToolRuntimeContext) -> None:
    """The tool runs under normal room-scoped approval, not a standalone action."""
    registry = builtin_tool_registry()
    assert "thread_links" in registry
    entry = registry.entries["thread_links"]
    assert entry.requires_room_context
    assert "thread_links" in (entry.action_scoped_grants or ())
    assert (toolkit := get_tool_by_name("thread_links", context.runtime_paths, worker_target=None, tools=registry))
    assert set(toolkit.functions) == {"thread_links"}


async def test_keyed_same_room_start_carries_origin_on_the_actual_message(
    context: ToolRuntimeContext,
    transport: MatrixTransport,
) -> None:
    """A lost response does not create a second send or change the originating anchor."""
    same_room = json.loads(_FIXTURE.read_text())["sameRoomOrigin"]["content"]["io.mindroom.origin"]
    target = replace(
        context.target.with_thread_root(same_room["thread_id"]),
        reply_to_event_id=same_room["event_id"],
    )
    context = replace(
        context,
        target=target,
        relations=make_thread_reply_lookup(same_room["event_id"], same_room["thread_id"]),
    )
    transport.lose_response = True
    with tool_runtime_context(context):
        first = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                message="work here",
                new_thread=True,
                idempotency_key="origin",
            ),
        )
        second = json.loads(await MatrixMessageTools().matrix_message(action="send", idempotency_key="origin"))
    assert first["status"] == "error"
    assert second["status"] == "ok"
    assert len(transport.events) == 1
    assert transport.attempts[0]["content"]["io.mindroom.origin"] == same_room
    assert transport.attempts[0] == transport.attempts[1]


class _Matrix:
    """Serve Matrix point reads, relations, and scoped room history over one event stream."""

    def __init__(self, context: ToolRuntimeContext, journal_store: EventJournalStore) -> None:
        wire = json.loads(_FIXTURE.read_text())
        self.fixture = wire
        self.store = journal_store.principal("links")
        self.events: dict[tuple[str, str], dict[str, Any]] = {}
        self.transactions: dict[str, str] = {}
        self.fail_room: str | None = None
        self.lost_type: str | None = None
        self.hidden_history_events: set[str] = set()
        self.attempts: list[tuple[str, str, dict[str, Any]]] = []
        self.context = replace(
            context,
            target=MessageTarget.resolve(
                room_id="!work:example.org",
                thread_id="$planning",
                reply_to_event_id="$suggestion",
            ),
            conversation_reader=ConversationReader(self.store, cast("ConversationHydrator", None)),
        )
        client = context.client
        client.rooms = {}
        self.rooms = client.rooms
        client.user_id = "@actual_general:localhost"
        for room_id in ("!work:example.org", "!notes:example.org"):
            room = nio.MatrixRoom(room_id, client.user_id)
            room.add_member(client.user_id, "General", None)
            room.add_member(context.requester_id, "Requester", None)
            room.members_synced = True
            self.rooms[room_id] = room
        cast("AsyncMock", client.room_get_state).side_effect = lambda room_id: room_state_from_room(self.rooms[room_id])
        cast("AsyncMock", client.joined_members).side_effect = lambda room_id: nio.JoinedMembersResponse.from_dict(
            {"joined": {user_id: {} for user_id in self.rooms[room_id].users}},
            room_id,
        )
        cast("AsyncMock", client.room_get_event).side_effect = self.get_event
        client.room_get_event_relations = Mock(side_effect=self.relations)
        client._send = AsyncMock(side_effect=self.send_http)
        client.room_send = AsyncMock(side_effect=self.send_event)
        client.upload = AsyncMock(return_value=(nio.UploadResponse("mxc://example.org/uploaded"), None))
        self.context = replace(
            self.context,
            relations=make_relation_lookup(client=client),
            room=self.rooms[self.context.room_id],
        )
        MatrixMessageTools._recent_actions.clear()

    def get_event(self, room: str, event_id: str) -> nio.RoomGetEventResponse | nio.RoomGetEventError:
        source = self.events.get((room, event_id))
        if source is None:
            return nio.RoomGetEventError("Missing", "M_NOT_FOUND")
        return nio.RoomGetEventResponse.from_dict(source)

    async def relations(self, room: str, root: str, **kwargs: Any) -> AsyncIterator[nio.Event]:  # noqa: ANN401
        assert kwargs["rel_type"].value == "m.reference"
        for (room_id, _), event in tuple(self.events.items()):
            if room_id == room and event["content"].get("m.relates_to") == {
                "rel_type": "m.reference",
                "event_id": root,
            }:
                parsed = nio.Event.parse_event(event)
                assert isinstance(parsed, nio.Event)
                yield parsed

    async def send_http(self, response_class: type, _method: str, path: str, *, response_data: tuple[str]) -> object:
        assert path.split("?", maxsplit=1)[0].endswith("/messages")
        (room,) = response_data
        filter_types = json.loads(parse_qs(urlsplit(path).query)["filter"][0])["types"]
        return response_class.from_dict(
            {
                "chunk": [
                    event
                    for (room_id, _), event in self.events.items()
                    if room_id == room
                    and event["type"] in filter_types
                    and event["event_id"] not in self.hidden_history_events
                ],
                "start": "recent",
            },
            room,
        )

    async def send_event(self, *, room_id: str, message_type: str, content: dict[str, Any], **kwargs: Any) -> object:  # noqa: ANN401
        self.attempts.append((room_id, message_type, content))
        if room_id == self.fail_room and message_type == "io.mindroom.thread.link":
            return nio.RoomSendError("Forbidden", "M_FORBIDDEN")
        tx = kwargs.get("tx_id") or f"unkeyed-{len(self.attempts)}"
        if tx not in self.transactions:
            event_id = self.transactions[tx] = f"$sent-{len(self.attempts)}"
            await self.ingest(
                {
                    "room_id": room_id,
                    "event_id": event_id,
                    "sender": self.context.client.user_id,
                    "content": content,
                    "type": message_type,
                },
            )
        if self.lost_type == message_type:
            self.lost_type = None
            msg = "Lost response after accepting a send"
            raise TimeoutError(msg)
        return nio.RoomSendResponse(self.transactions[tx], room_id)

    async def ingest(
        self,
        event: dict[str, Any],
        *,
        provenance: nio.TimelineEventProvenance = nio.TimelineEventProvenance.LIVE,
    ) -> None:
        event = {"origin_server_ts": 100 + len(self.events), **event}
        room_id = event["room_id"]
        if event["type"] == "m.room.redaction":
            original = self.events[room_id, event["redacts"]]
            original["content"] = {}
            original["unsigned"] = {"redacted_because": event}
        self.events[room_id, event["event_id"]] = event
        if views := ingestion_timeline_views(
            room_id=room_id,
            source=event,
            self_sender=self.context.client.user_id,
            provenance=provenance,
        ):
            await self.store.admit(*views)

    async def message(self, room: str, event_id: str, body: str = "sample", **extra: object) -> None:
        await self.ingest(
            {
                "room_id": room,
                "event_id": event_id,
                "type": "m.room.message",
                "sender": "@casey:example.org",
                "content": {"msgtype": "m.text", "body": body, **extra},
            },
        )

    async def tool(self, action: Literal["list", "link", "unlink"] = "list", **args: str) -> dict[str, Any]:
        registry = builtin_tool_registry()
        toolkit = get_tool_by_name("thread_links", self.context.runtime_paths, worker_target=None, tools=registry)
        assert isinstance(toolkit, ThreadLinksTools)
        with tool_runtime_context(self.context):
            return json.loads(await toolkit.thread_links(action, **args))


@pytest.fixture
def server(context: ToolRuntimeContext, journal_store: EventJournalStore) -> _Matrix:
    """A two-room Matrix transport over a real test journal."""
    return _Matrix(context, journal_store)


async def test_manual_pairing_writes_two_local_halves_and_no_duplicate(server: _Matrix) -> None:
    """Each side can read and remove the link; partial linking remains invisible."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    target = {"room_id": notes, "thread_id": "$notes"}
    server.fail_room = notes
    assert (await server.tool("link", **target))["status"] == "error"
    assert (await server.tool())["links"] == []
    server.fail_room = None
    assert (await server.tool("link", **target))["changed"]
    assert (await server.tool("link", **target))["changed"] is False
    first, second = [record[2] for record in server.attempts[-2:]]
    assert first["id"] == second["id"]
    assert len(bytes.fromhex(first["id"])) == 32
    assert first[SUPPRESS_PUSH_KEY]
    assert second[SUPPRESS_PUSH_KEY]
    assert first["m.relates_to"] == {"rel_type": "m.reference", "event_id": "$planning"}
    assert second["m.relates_to"] == {"rel_type": "m.reference", "event_id": "$notes"}
    assert "$notes" not in json.dumps(first)
    assert "$planning" not in json.dumps(second)
    listing = await server.tool()
    assert listing["coverage"] == "partial"
    assert listing["links"] == [
        {
            "room_id": notes,
            "thread_id": "$notes",
            "evidence": [
                {
                    "kind": "manual",
                    "direction": "both",
                    "here_event_id": "$planning",
                    "there_event_id": "$notes",
                },
            ],
        },
    ]
    # A separate device/author may have linked the same endpoints with a second random ID.
    for event in server.fixture["manualHalves"]:
        await server.ingest(event)
    server.context = replace(
        server.context,
        target=MessageTarget.resolve(room_id=notes, thread_id="$notes", reply_to_event_id=None),
    )
    server.fail_room = work
    assert (await server.tool("unlink", room_id=work, thread_id="$planning"))["changed"]
    assert (await server.tool())["links"] == []


@pytest.mark.parametrize(
    "denied",
    [
        "requester-left",
        "wider-output",
        "same-room-old",
        "unknown-state",
        "contact",
        "encrypted-state",
    ],
)
async def test_pair_hidden_without_both_history_and_audience_proofs(server: _Matrix, denied: str) -> None:
    """Bot membership does not let it expose a private counterpart or its activity."""
    work, notes = server.rooms
    await server.message(work, "$planning", "Secret source")
    await server.message(notes, "$notes", "Secret counterpart")
    for event in server.fixture["manualHalves"]:
        await server.ingest(event)
    assert (await server.tool())["links"]
    if denied == "requester-left":
        server.rooms[notes].users.pop(server.context.requester_id)
    elif denied == "wider-output":
        server.rooms[work].add_member("@not-in-notes:example.org", "Not in notes", None)
    elif denied == "same-room-old":
        state = room_state_from_room(server.rooms[work])
        member = next(event for event in state.events if event.get("state_key") == server.context.requester_id)
        member["origin_server_ts"] = 1000
        state.events.append(
            {
                "type": "m.room.history_visibility",
                "state_key": "",
                "origin_server_ts": 0,
                "content": {"history_visibility": "joined"},
            },
        )
        cast("AsyncMock", server.context.client.room_get_state).side_effect = lambda room_id: (
            state if room_id == work else room_state_from_room(server.rooms[notes])
        )
    elif denied == "contact":
        record = ContactRecord(
            id="example-contact",
            status="active",
            reason="Example",
            room_id=notes,
            requester=ContactParty(kind="remote_agent", id="@remote:example.org", owner=None),
            target=ContactParty(kind="person", id=server.context.requester_id, owner=server.context.requester_id),
            requester_side=ContactSide(),
            target_side=ContactSide(),
            origin_room_id=None,
            origin_thread_id=None,
        )
        update_contacts(server.context.runtime_paths, lambda book: book.contacts.append(record))
    elif denied == "encrypted-state":
        state = room_state_from_room(server.rooms[notes])
        encryption = {"algorithm": "m.megolm.v1.aes-sha2"}
        state.events.append({"type": "m.room.encryption", "state_key": "", "content": encryption})
        cast("AsyncMock", server.context.client.room_get_state).side_effect = lambda room_id: (
            state if room_id == notes else room_state_from_room(server.rooms[work])
        )
    else:
        cast("AsyncMock", server.context.client.room_get_state).return_value = nio.RoomGetStateError("Unknown")
        cast("AsyncMock", server.context.client.room_get_state).side_effect = None
    assert not (await server.tool()).get("links")
    rejected = await server.tool("link", room_id=notes, thread_id="$notes")
    assert rejected["status"] == "error"
    assert "$notes" not in json.dumps(rejected)


async def test_fixture_evidence_edits_redaction_and_original_metadata(server: _Matrix) -> None:
    """One counterpart can have several reasons, which are independently retractable."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(work, "$suggestion", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}})
    await server.message(notes, "$notes")
    await server.ingest(server.fixture["sameRoomOrigin"])
    await server.ingest(server.fixture["crossRoomOrigin"])
    await server.ingest(server.fixture["crossRoomMarker"])
    await server.ingest(server.fixture["unlink"])  # Before the matching two link halves.
    for event in server.fixture["manualHalves"]:
        await server.ingest(event)
    await server.message(
        work,
        "$mention",
        "[There](https://matrix.to/#/!notes:example.org/$crossSent)",
        **{
            "m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"},
        },
    )
    await server.message(work, "$fork", **{"io.mindroom.fork": {"thread_id": "$planning", "event_id": "$suggestion"}})
    links = {row["thread_id"]: row["evidence"] for row in (await server.tool())["links"]}
    assert [(r["kind"], r["here_event_id"], r["there_event_id"]) for r in links["$notes"]] == [
        ("sent", "$suggestion", "$crossSent"),
        ("reference", "$mention", "$crossSent"),
    ]
    assert links["$started"][0]["kind"] == "started"
    assert links["$fork"][0]["kind"] == "fork"
    await server.message(
        work,
        "$edit",
        "* revised",
        **{
            "m.relates_to": {"rel_type": "m.replace", "event_id": "$mention"},
            "m.new_content": {
                "msgtype": "m.text",
                "body": "> <@casey:example.org> https://matrix.to/#/!notes:example.org/$notes\n\nNo reference now",
            },
        },
    )
    started = {
        **server.fixture["sameRoomOrigin"],
        "event_id": "$edit-started",
        "content": {
            "msgtype": "m.text",
            "body": "* New wording",
            "m.relates_to": {"rel_type": "m.replace", "event_id": "$started"},
            "m.new_content": {"msgtype": "m.text", "body": "New wording"},
        },
    }
    await server.ingest(started)
    links = {row["thread_id"]: row["evidence"] for row in (await server.tool())["links"]}
    assert [r["kind"] for r in links["$notes"]] == ["sent"]
    assert links["$started"][0]["kind"] == "started"
    await server.ingest(
        {
            "type": "m.room.redaction",
            "room_id": work,
            "event_id": "$redact",
            "sender": "@casey:example.org",
            "redacts": "$suggestion",
            "content": {"redacts": "$suggestion"},
        },
    )
    assert (await server.tool())["links"] == []


async def test_remote_marker_failure_and_replay_do_not_change_the_receipt(server: _Matrix) -> None:
    """Retry the same intent and marker ID, including after a source marker acknowledgement is lost."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(work, "$suggestion", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}})
    await server.message(notes, "$notes")
    server.lost_type = "io.mindroom.thread.link"
    with tool_runtime_context(server.context):
        first = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                room_id=notes,
                thread_id="$notes",
                message="memo",
                idempotency_key="cross-room",
            ),
        )
        second = json.loads(
            await MatrixMessageTools().matrix_message(action="send", room_id=notes, idempotency_key="cross-room"),
        )
    assert first["status"] == "ok"
    assert first == second
    sent, marker, repeated_marker = server.attempts
    assert marker == repeated_marker
    assert sent[2]["io.mindroom.origin"] == {"v": 1, "id": marker[2]["id"]}
    assert marker[0] == work
    assert marker[2]["event_id"] == "$suggestion"
    assert "$notes" not in json.dumps(marker[2])
    assert "$planning" not in json.dumps(sent[2])
    assert len(server.transactions) == 2
    assert (await server.tool())["links"][0]["evidence"][0]["kind"] == "sent"


async def test_unlink_outside_counterpart_discovery_page_is_respected(server: _Matrix) -> None:
    """A bounded history page cannot resurrect a link absent from the current relations snapshot."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    for event in server.fixture["manualHalves"]:
        await server.ingest(event)
    assert (await server.tool())["links"]
    event = server.fixture["unlink"]
    await server.ingest(event)
    server.hidden_history_events.add(event["event_id"])
    assert (await server.tool())["links"] == []


@pytest.mark.parametrize("damage", ["sender", "redacted", "extra-endpoint", "state-event"])
async def test_manual_links_require_exactly_two_live_same_sender_halves(server: _Matrix, damage: str) -> None:
    """A third observed root, unmatched sender, redaction or state event cannot form a link."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    first, other = server.fixture["manualHalves"]
    await server.ingest(first)
    if damage == "sender":
        other["sender"] = "@robin:example.org"
    if damage == "state-event":
        other["state_key"] = ""
    await server.ingest(other)
    if damage == "extra-endpoint":
        await server.message(notes, "$third")
        await server.ingest(
            {
                **other,
                "event_id": "$thirdHalf",
                "content": {
                    **other["content"],
                    "m.relates_to": {"rel_type": "m.reference", "event_id": "$third"},
                },
            },
        )
    if damage == "redacted":
        await server.ingest(
            {
                "type": "m.room.redaction",
                "room_id": notes,
                "event_id": "$redact",
                "sender": other["sender"],
                "redacts": other["event_id"],
                "content": {"redacts": other["event_id"]},
            },
        )
    assert (await server.tool())["links"] == []


@pytest.mark.parametrize(
    "origin",
    [
        {"v": 1, "thread_id": "$planning", "event_id": "$wrongThread"},
        {"v": 1, "thread_id": "$started", "event_id": "$started"},
        {"v": True, "thread_id": "$planning", "event_id": "$planning"},
        {"v": 1, "thread_id": "$planning", "event_id": "not-an-id"},
        {"v": 1, "thread_id": "$planning", "event_id": "$planning", "room_id": "!notes:example.org"},
    ],
)
async def test_invalid_origin_markers_are_not_evidence(server: _Matrix, origin: dict[str, object]) -> None:
    """An origin must name an actual anchor in a different thread and exactly match the v1 wire."""
    work = server.context.room_id
    await server.message(work, "$planning")
    await server.message(work, "$wrongThread")
    await server.message(work, "$started", **{"io.mindroom.origin": origin})
    assert (await server.tool())["links"] == []


async def test_html_and_native_permalinks_resolve_replies_but_ignore_quotes(server: _Matrix) -> None:
    """Both supported host formats resolve to one exact jump, without detecting fallback quotations."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    await server.message(notes, "$quoted")
    await server.message(notes, "$reply", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$notes"}})
    await server.message(notes, "$legacy", **{"m.relates_to": {"m.in_reply_to": {"event_id": "$reply"}}})
    await server.message(
        work,
        "$ref",
        "> https://matrix.to/#/!notes:example.org/$quoted\n\nLook there",
        **{
            "m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"},
            "format": "org.matrix.custom.html",
            "formatted_body": '<mx-reply><a href="https://matrix.to/#/!notes:example.org/$quoted">Quoted</a></mx-reply>'
            '<a href="https://chat.mindroom.chat/home/%21notes%3Aexample.org/%24legacy?threadId=%24notes">Look there</a>'
            '<a href="https://matrix.to/#/!notes:example.org/$legacy?via=example.org">Same anchor</a>',
        },
    )
    assert (await server.tool())["links"] == [
        {
            "room_id": notes,
            "thread_id": "$notes",
            "evidence": [
                {
                    "kind": "reference",
                    "direction": "out",
                    "here_event_id": "$ref",
                    "there_event_id": "$legacy",
                },
            ],
        },
    ]


@pytest.mark.parametrize("recipient", [None, "general"])
async def test_media_root_gets_origin_before_any_recipient_dispatch(
    server: _Matrix,
    tmp_path: Path,
    recipient: str | None,
) -> None:
    """A media-only start links the actual first file; a recipient dispatch doesn't get a second edge."""
    work = server.context.room_id
    await server.message(work, "$planning")
    await server.message(work, "$suggestion", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}})
    file = tmp_path / "example.txt"
    file.write_text("Sample attachment")
    assert register_local_attachment(
        tmp_path,
        file,
        kind="file",
        attachment_id="att_sample",
    )
    ctx = replace(server.context, storage_path=tmp_path, attachment_ids=("att_sample",))
    with tool_runtime_context(ctx):
        result = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                new_thread=True,
                attachments=["att_sample"],
                recipient=recipient,
            ),
        )
    assert result["status"] == "ok", result
    (attachment,) = result["attachment_event_ids"]
    assert attachment == result["thread_id"]
    first = server.attempts[0][2]
    assert first["msgtype"] == "m.file"
    assert first["io.mindroom.origin"] == {"v": 1, "thread_id": "$planning", "event_id": "$suggestion"}
    if recipient is not None:
        second = server.attempts[1][2]
        assert "io.mindroom.origin" not in second
        assert second["m.relates_to"]["event_id"] == attachment
        assert second["m.mentions"]["user_ids"]
    assert (await server.tool())["links"][0]["evidence"] == [
        {
            "kind": "started",
            "direction": "out",
            "here_event_id": "$suggestion",
            "there_event_id": attachment,
        },
    ]


@pytest.mark.parametrize("target", ["$planning", "room", "$alternate", "!notes:example.org"])
async def test_send_origin_is_scoped_to_permitted_branch(server: _Matrix, target: str) -> None:
    """Timeline and same-thread sends get none; an unavailable trigger uses the root, not the latest reply."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(work, "$alternate")
    await server.message(work, "$latest", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}})
    await server.message(notes, "$notes")
    args = {"thread_id": target}
    if target == notes:
        server.rooms[notes].add_member("@elsewhere:example.org", "Elsewhere", None)
        args = {"thread_id": "$notes", "room_id": notes}
    with tool_runtime_context(server.context):
        result = json.loads(await MatrixMessageTools().matrix_message(action="send", message="memo", **args))
    assert result["status"] == "ok", result
    [(room_id, message_type, content)] = server.attempts
    assert room_id == (notes if target == notes else work)
    assert message_type == "m.room.message"
    if target == "$alternate":
        assert content["io.mindroom.origin"] == {"v": 1, "thread_id": "$planning", "event_id": "$planning"}
    else:
        assert "io.mindroom.origin" not in content


async def test_manual_halves_use_real_encrypted_matrix_delivery(
    context: ToolRuntimeContext,
    tmp_path: Path,
    journal_store: EventJournalStore,
) -> None:
    """Normal nio delivery encrypts the wire and relation discovery decrypts it without storing a graph."""
    wire_events: list[dict[str, Any]] = []

    @web.middleware
    async def routes(request: web.Request, handler: Any) -> web.StreamResponse:  # noqa: ANN401
        if "/relations/" in request.path or request.path.endswith("/messages"):
            root = request.path.split("/relations/")[-1].partition("/")[0]
            return web.json_response(
                {
                    "start": "recent",
                    "chunk": [
                        event
                        for event in wire_events
                        if request.path.endswith("/messages") or event["content"]["m.relates_to"]["event_id"] == root
                    ],
                },
            )
        response = await handler(request)
        if "/send/m.room.encrypted/" not in request.path:
            return response
        event_id = f"$encrypted-{len(wire_events)}"
        wire_events.append(
            {
                "room_id": ROOM,
                "event_id": event_id,
                "sender": USER,
                "origin_server_ts": 100,
                "type": "m.room.encrypted",
                "content": await request.json(),
            },
        )
        return web.json_response({"event_id": event_id})

    app = _membership_app([USER, PEER], [], [])
    app.middlewares.append(routes)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        host, port = runner.addresses[0]
        client = MindRoomAsyncClient(f"http://{host}:{port}", USER, "BOT", store_path=None)
        client.restore_login(USER, "BOT", "test-token")
        durable = open_durable_sync(client, consumer_id=uuid4(), store_path=tmp_path / "crypto")
        peer = OlmAccount()
        peer.generate_one_time_keys(1)
        try:
            _seed_peer_keys(durable, client, peer)
            room = nio.MatrixRoom(ROOM, USER, encrypted=True)
            room.add_member(USER, "Bot", None)
            room.add_member(PEER, "Peer", None)
            client.rooms[ROOM] = room
            store = journal_store.principal("encrypted-links")
            ctx = replace(
                context,
                client=client,
                room=room,
                requester_id=PEER,
                conversation_reader=ConversationReader(store, cast("ConversationHydrator", None)),
                target=MessageTarget.resolve(room_id=ROOM, thread_id="$a", reply_to_event_id=None),
            )
            with (
                patch.object(
                    MindRoomAsyncClient,
                    "room_get_authorization_state",
                    new=AsyncMock(return_value=room_state_from_room(room)),
                ),
                patch.object(
                    client,
                    "room_get_event",
                    new=AsyncMock(
                        side_effect=lambda room_id, event_id: nio.RoomGetEventResponse.from_dict(
                            {
                                "type": "m.room.message",
                                "event_id": event_id,
                                "room_id": room_id,
                                "sender": PEER,
                                "origin_server_ts": 1,
                                "content": {"msgtype": "m.text", "body": "Root"},
                            },
                        ),
                    ),
                ),
                tool_runtime_context(ctx),
            ):
                toolkit = ThreadLinksTools()
                linked = json.loads(await toolkit.thread_links("link", "$b"))
                assert linked["status"] == "ok", linked
                listed = json.loads(await toolkit.thread_links("list"))
                assert [link["thread_id"] for link in listed["links"]] == ["$b"]
            assert len(wire_events) == 2
            for event, local_root in zip(wire_events, ("$a", "$b"), strict=True):
                wire = event["content"]
                assert wire[SUPPRESS_PUSH_KEY] is True
                assert wire["m.relates_to"] == {"rel_type": "m.reference", "event_id": local_root}
                assert "ciphertext" in wire
                assert not {"id", "op", "body", "m.mentions"}.intersection(wire)
        finally:
            await durable.close()
            await client.close()
    finally:
        await runner.cleanup()


async def test_a_focused_counterpart_reveals_historical_projected_evidence(server: _Matrix) -> None:
    """An old backlink appears after backfill, even if a busy room's recent page does not reach it."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    historical = {
        "room_id": notes,
        "event_id": "$old",
        "sender": "@casey:example.org",
        "origin_server_ts": 90,
        "type": "m.room.message",
        "content": {
            "msgtype": "m.text",
            "body": "See https://matrix.to/#/!work:example.org/$planning",
            "m.relates_to": {"rel_type": "m.thread", "event_id": "$notes"},
        },
    }
    for index in range(45):
        await server.message(notes, f"$noise-{index}")
    server.events[notes, "$old"] = historical
    counterpart = {"room_id": notes, "thread_id": "$notes"}
    assert (await server.tool(**counterpart))["links"] == []
    await server.ingest(historical, provenance=nio.TimelineEventProvenance.HISTORY)
    assert (await server.tool())["links"] == []
    focused = await server.tool(**counterpart)
    assert focused["coverage"] == "partial"
    assert focused["links"][0]["evidence"] == [
        {
            "kind": "reference",
            "direction": "in",
            "here_event_id": "$planning",
            "there_event_id": "$old",
        },
    ]
