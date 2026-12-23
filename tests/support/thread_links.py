"""Matrix test transport shared by the thread-link projection and tool-delivery suites."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal, TypedDict, Unpack
from unittest.mock import AsyncMock, Mock
from urllib.parse import unquote, urlsplit

import nio
import pytest
from nio.crypto import OutboundGroupSession

from mindroom.custom_tools.matrix_message import MatrixMessageTools
from mindroom.custom_tools.thread_links import ThreadLinksTools
from mindroom.matrix.client_session import MindRoomAsyncClient
from mindroom.matrix.client_visible_messages import RawRoomEventResponse
from mindroom.matrix.conversation_hydration import ConversationHydrator
from mindroom.matrix.conversation_reads import ConversationReader
from mindroom.matrix.journal_ingress import ingestion_timeline_views
from mindroom.message_target import MessageTarget
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import tool_runtime_context
from tests.matrix_state_helpers import room_state_from_room
from tests.runtime_fixture_helpers import make_relation_lookup

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from mindroom.event_journal.store import EventJournalStore
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

THREAD_LINK_FIXTURE = Path(__file__).resolve().parents[2] / "docs/dev/thread-links-v2.json"


class _LinkArguments(TypedDict, total=False):
    room_id: str
    thread_id: str


class ThreadLinksMatrix:
    """Serve Matrix point reads and relations over one event stream."""

    def __init__(
        self,
        context: ToolRuntimeContext,
        journal_store: EventJournalStore,
        *,
        wire_sends: bool = False,
    ) -> None:
        self.fixture = json.loads(THREAD_LINK_FIXTURE.read_text())
        self.store = journal_store.principal("links")
        self.events: dict[tuple[str, str], dict[str, Any]] = {}
        self.transactions: dict[str, str] = {}
        self.fail_room: str | None = None
        self.fail_type: str | None = None
        self.lost_type: str | None = None
        self.attempts: list[tuple[str, str, dict[str, Any]]] = []
        self.context = context
        self.decrypt_relations = False
        self.state_overrides: dict[str, nio.RoomGetStateResponse] = {}
        client = context.client
        client.rooms = {}
        client.encrypted_rooms = set()
        self.rooms = client.rooms
        client.user_id = "@actual_general:localhost"
        target = MessageTarget.resolve("!work:example.org", "$planning", "$suggestion")
        for room_id in (target.room_id, "!notes:example.org"):
            self.add_room(room_id)
        client.room_get_state = AsyncMock(side_effect=self._room_state)
        client.joined_members = AsyncMock(
            side_effect=lambda room_id: nio.JoinedMembersResponse.from_dict(
                {"joined": {user_id: {} for user_id in self.rooms[room_id].users}},
                room_id,
            ),
        )
        client.room_get_event = AsyncMock(side_effect=self.get_event)
        client.room_get_event_relations = Mock(side_effect=self.relations)
        client.room_messages = AsyncMock(side_effect=AssertionError("Unexpected room history request"))
        client._send = AsyncMock(side_effect=self.send_http)
        if not wire_sends:
            client.room_send = AsyncMock(side_effect=self.send_event)
        client.upload = AsyncMock(return_value=(nio.UploadResponse("mxc://example.org/uploaded"), None))
        self.context = replace(
            context,
            target=target,
            membership_turn_id="$suggestion",
            conversation_reader=ConversationReader(
                self.store,
                ConversationHydrator(self.store, SimpleNamespace(client=client, config=context.config), client.user_id),
            ),
            relations=make_relation_lookup(client=client),
            room=self.rooms[target.room_id],
        )
        MatrixMessageTools._recent_actions.clear()

    def _room_state(self, room_id: str) -> nio.RoomGetStateResponse:
        """Serve an explicit snapshot or the live fixture room's state."""
        if room_id in self.state_overrides:
            return self.state_overrides[room_id]
        return room_state_from_room(self.rooms[room_id])

    def add_room(self, room_id: str) -> nio.MatrixRoom:
        """Join a new fixture room with the agent and requester."""
        client = self.context.client
        room = nio.MatrixRoom(room_id, client.user_id)
        room.add_member(client.user_id, "General", None)
        room.add_member(self.context.requester_id, "Requester", None)
        room.members_synced = True
        self.rooms[room_id] = room
        return room

    def add_distinct_members(self) -> None:
        """Join one different person and one different managed agent to each room."""
        work, notes = self.rooms.values()
        work.add_member("@work-reader:example.org", "Work reader", None)
        work.add_member("@actual_code:localhost", "Code", None)
        notes.add_member("@notes-reader:example.org", "Notes reader", None)
        notes.add_member("@actual_blocked:localhost", "Blocked", None)

    def encrypt_room(self, room_id: str) -> None:
        """Enable Megolm with a real outbound session ready to send without key-sharing HTTP."""
        client = self.context.client
        assert client.olm is not None
        self.rooms[room_id].encrypted = True
        client.encrypted_rooms.add(room_id)
        client.olm.create_outbound_group_session(room_id)
        client.olm.outbound_group_sessions[room_id].mark_as_shared()

    def encrypted_event(self, event: dict[str, Any], *, with_key: bool = True) -> dict[str, Any]:
        """Build a real Megolm wire event, optionally from a session not shared with the agent."""
        room, kind, content = event["room_id"], event["type"], event["content"]
        wire_type, wire_content = self.context.client.encrypt(room, kind, content)
        if not with_key:
            session = OutboundGroupSession()
            session.mark_as_shared()
            wire_content.update(
                session_id=session.id,
                ciphertext=session.encrypt(json.dumps({"room_id": room, "type": kind, "content": content})),
            )
        return {**event, "type": wire_type, "content": wire_content}

    def get_event(self, room: str, event_id: str) -> nio.RoomGetEventResponse | nio.RoomGetEventError:
        """Serve an original or the homeserver's current redaction of it."""
        source = self.events.get((room, event_id))
        if source is None:
            return nio.RoomGetEventError("Missing", "M_NOT_FOUND")
        return nio.RoomGetEventResponse.from_dict(source)

    async def relations(self, room_id: str, event_id: str, **kwargs: Any) -> AsyncIterator[nio.Event]:  # noqa: ANN401
        """Yield matching relations newest first, as the Matrix client iterator does."""
        rel_type = kwargs["rel_type"].value
        for (rid, _), event in reversed(tuple(self.events.items())):
            relation = event["content"].get("m.relates_to", {})
            if (
                rid == room_id
                and relation.get("rel_type") == rel_type
                and relation.get("event_id") == event_id
                and (kwargs.get("event_type") is None or event["type"] == kwargs["event_type"])
            ):
                parsed = nio.Event.parse_event({key: value for key, value in event.items() if key != "room_id"})
                assert isinstance(parsed, nio.Event)
                if self.decrypt_relations and isinstance(parsed, nio.MegolmEvent):
                    parsed.room_id = room_id
                    parsed = self.context.client.decrypt_event(parsed)
                    assert isinstance(parsed, nio.Event)
                    assert parsed.decrypted
                yield parsed

    async def send_http(
        self,
        response_class: type,
        _method: str,
        path: str,
        data: str | None = None,
        response_data: tuple[str, ...] = (),
    ) -> object:
        """Read original events or accept a PUT after the real client has encoded it."""
        url = urlsplit(path)
        if response_class is nio.RoomSendResponse:
            kind, tx = map(unquote, url.path.rsplit("/", 2)[-2:])
            assert data is not None
            return await self.send_event(
                room_id=response_data[0],
                message_type=kind,
                tx_id=tx,
                content=json.loads(data),
            )
        assert response_class is RawRoomEventResponse, f"Unexpected Matrix request: {url.path}"
        (room,) = response_data
        event_id = unquote(url.path.rsplit("/", 1)[-1])
        source = self.events.get((room, event_id))
        return (
            RawRoomEventResponse.from_dict(source, room)
            if source is not None
            else nio.RoomGetEventError("Missing", "M_NOT_FOUND")
        )

    async def send_event(self, *, room_id: str, message_type: str, content: dict[str, Any], **kwargs: Any) -> object:  # noqa: ANN401
        """Acknowledge a send or simulate a failure, with Matrix transaction deduplication."""
        self.attempts.append((room_id, message_type, content))
        if (room_id == self.fail_room and message_type == "io.mindroom.thread.link") or (
            self.fail_type is not None and content.get("msgtype") == self.fail_type
        ):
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

    async def ingest(self, event: dict[str, Any]) -> None:
        """Install at the server and feed the application journal."""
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
            provenance=nio.TimelineEventProvenance.LIVE,
        ):
            await self.store.admit(*views)

    async def message(
        self,
        room: str,
        event_id: str,
        body: str = "sample",
        **extra: object,
    ) -> None:
        """Insert a human message with optional Matrix relations."""
        event = {
            "room_id": room,
            "event_id": event_id,
            "type": "m.room.message",
            "sender": "@casey:example.org",
            "content": {"msgtype": "m.text", "body": body, **extra},
        }
        await self.ingest(self.encrypted_event(event) if self.rooms[room].encrypted else event)

    async def tool(
        self,
        action: Literal["list", "link", "unlink"] = "list",
        **args: Unpack[_LinkArguments],
    ) -> dict[str, Any]:
        """Call the registered toolkit in the fixture's current turn."""
        registry = builtin_tool_registry()
        toolkit = get_tool_by_name("thread_links", self.context.runtime_paths, worker_target=None, tools=registry)
        assert isinstance(toolkit, ThreadLinksTools)
        with tool_runtime_context(self.context):
            return json.loads(await toolkit.thread_links(action, **args))


@pytest.fixture
def server(context: ToolRuntimeContext, journal_store: EventJournalStore) -> ThreadLinksMatrix:
    """A two-room Matrix transport over a real test journal."""
    return ThreadLinksMatrix(context, journal_store)


@pytest.fixture
def encrypted_server(
    context: ToolRuntimeContext,
    journal_store: EventJournalStore,
    tmp_path: Path,
) -> ThreadLinksMatrix:
    """Replace transport, not nio's custom-event encryption or Megolm decryption."""
    client = MindRoomAsyncClient("https://example.org", store_path=str(tmp_path))
    client.restore_login("@actual_general:localhost", "LINKS", "token")
    return ThreadLinksMatrix(replace(context, client=client), journal_store, wire_sends=True)
