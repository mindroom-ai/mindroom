"""Matrix test transport shared by the thread-link projection and tool-delivery suites."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal, TypedDict, Unpack, cast
from unittest.mock import AsyncMock, Mock
from urllib.parse import parse_qs, unquote, urlsplit

import nio
import pytest

from mindroom.custom_tools.matrix_message import MatrixMessageTools
from mindroom.custom_tools.thread_links import ThreadLinksTools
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

THREAD_LINK_FIXTURE = Path(__file__).resolve().parents[2] / "docs/dev/thread-links-v1.json"


class _LinkArguments(TypedDict, total=False):
    room_id: str
    thread_id: str
    room_page: int
    result_page: int


class ThreadLinksMatrix:
    """Serve Matrix point reads, relations, and scoped room history over one event stream."""

    def __init__(self, context: ToolRuntimeContext, journal_store: EventJournalStore) -> None:
        self.fixture = json.loads(THREAD_LINK_FIXTURE.read_text())
        self.store = journal_store.principal("links")
        self.events: dict[tuple[str, str], dict[str, Any]] = {}
        self.transactions: dict[str, str] = {}
        self.fail_room: str | None = None
        self.lost_type: str | None = None
        self.hidden_history_events: set[str] = set()
        self.echo_sends = True
        self.attempts: list[tuple[str, str, dict[str, Any]]] = []
        self.context = context
        self.state_overrides: dict[str, nio.RoomGetStateResponse] = {}
        client = context.client
        client.rooms = {}
        self.rooms = client.rooms
        client.user_id = "@actual_general:localhost"
        target = MessageTarget.resolve("!work:example.org", "$planning", "$suggestion")
        for room_id in (target.room_id, "!notes:example.org"):
            self.add_room(room_id)
        cast("AsyncMock", client.room_get_state).side_effect = self._room_state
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
                parsed = nio.Event.parse_event(event)
                assert isinstance(parsed, nio.Event)
                yield parsed

    async def send_http(self, response_class: type, _method: str, path: str, *, response_data: tuple[str]) -> object:
        """Serve original wire events and bounded room history separately from the journal."""
        url = urlsplit(path)
        (room,) = response_data
        if response_class is RawRoomEventResponse:
            event_id = unquote(url.path.rsplit("/", 1)[-1])
            source = self.events.get((room, event_id))
            return (
                RawRoomEventResponse.from_dict(source, room)
                if source is not None
                else nio.RoomGetEventError("Missing", "M_NOT_FOUND")
            )
        assert url.path.endswith("/messages")
        filter_types = json.loads(parse_qs(url.query)["filter"][0])["types"]
        return response_class.from_dict(
            {
                "chunk": [
                    event
                    for (room_id, _), event in reversed(tuple(self.events.items()))
                    if room_id == room
                    and event["type"] in filter_types
                    and event["event_id"] not in self.hidden_history_events
                ][:100],
                "start": "recent",
            },
            room,
        )

    async def send_event(self, *, room_id: str, message_type: str, content: dict[str, Any], **kwargs: Any) -> object:  # noqa: ANN401
        """Acknowledge a send or simulate a failure, with Matrix transaction deduplication."""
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
                echo=self.echo_sends,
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
        echo: bool = True,
    ) -> None:
        """Install at the server and optionally feed the application journal."""
        event = {"origin_server_ts": 100 + len(self.events), **event}
        room_id = event["room_id"]
        if event["type"] == "m.room.redaction":
            original = self.events[room_id, event["redacts"]]
            original["content"] = {}
            original["unsigned"] = {"redacted_because": event}
        self.events[room_id, event["event_id"]] = event
        if echo and (
            views := ingestion_timeline_views(
                room_id=room_id,
                source=event,
                self_sender=self.context.client.user_id,
                provenance=provenance,
            )
        ):
            await self.store.admit(*views)

    async def message(
        self,
        room: str,
        event_id: str,
        body: str = "sample",
        *,
        echo: bool = True,
        **extra: object,
    ) -> None:
        """Insert a human message with optional v1 metadata or Matrix relations."""
        await self.ingest(
            {
                "room_id": room,
                "event_id": event_id,
                "type": "m.room.message",
                "sender": "@casey:example.org",
                "content": {"msgtype": "m.text", "body": body, **extra},
            },
            echo=echo,
        )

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
