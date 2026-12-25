"""Thread export's read of the journal projection.

These run against a real store on both backends and a fake homeserver, because
the properties that matter here are exactly the ones a mock would assert away:
how many Matrix calls a warm thread costs, whether a thread longer than one
page comes back in order with its root once, and whether edits, redactions and
sidecars reduce the way the prompt path reduces them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import quote

import nio
import pytest
import pytest_asyncio
import yaml
from nio.crypto.attachments import encrypt_attachment

from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.config.main import Config
from mindroom.conversation_resolver import ConversationResolver
from mindroom.dispatch_handoff import PreparedIngress
from mindroom.event_journal import journal, views
from mindroom.event_journal.identity import journal_principal_id
from mindroom.event_journal.models import DepartureSource, EventClass, EventKind, HydrationPolicy
from mindroom.event_journal.principal_rows import PrincipalRows
from mindroom.event_journal.views import ExportProjectionView
from mindroom.matrix.conversation_hydration import (
    _MAX_FETCHED_EVENTS,
    _MAX_MESSAGES_REQUESTS,
    HYDRATED_PROMPT_WINDOW_MESSAGES,
    ConversationHydrator,
)
from mindroom.matrix.conversation_reads import ConversationReader, complete_thread_history
from mindroom.matrix.journal_ingress import _inbound_event
from mindroom.matrix.projected_events import projected_event
from mindroom.matrix_content_keys import STREAM_STATUS_COMPLETED, STREAM_STATUS_KEY, STREAM_STATUS_PENDING
from mindroom.thread_export import projected_history
from mindroom.thread_export.models import ThreadExportRoom, ThreadExportSource, ThreadExportTarget
from mindroom.thread_export.projected_history import (
    ProjectedThreadReader,
    _ThreadExportIncompleteError,
    export_conversation_reader,
    fetch_projected_thread_history,
)
from mindroom.thread_export.service import export_threads_to_sources
from mindroom.thread_summary.state import TruncatedThreadHistoryError, load_complete_thread_history
from mindroom.tool_system.events import ToolTraceEntry, build_tool_trace_content, tool_markers_out_of_text
from mindroom.turns.dispatch import _PreparedTextDispatch, _split_opening_prompt_summary_inputs
from tests.journal_helpers import record_room_history_recovery
from tests.journal_membership_helpers import admit_room_membership
from tests.runtime_fixture_helpers import (
    TEST_ACCESS_TOKEN,
    FakeMediaResponse,
    make_matrix_client_mock,
    runtime_paths_for,
    serve_media_download,
)
from tests.thread_export_helpers import thread_export_config
from tests.tool_position_helpers import _SHELL, _marked
from tests.turn_dispatch_helpers import make_test_turn

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterable
    from pathlib import Path

    from nio.api import RelationshipType

    from mindroom.event_journal.store import EventJournalStore, PrincipalStore
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.thread_export.execution import ExportedThreads

pytestmark = pytest.mark.asyncio

ROOM = "!room:example.org"
ROOT = "$root:example.org"
ALICE = "@alice:example.org"
ROUTER = "@mindroom_router:example.org"
HELPER = "@mindroom_helper:example.org"
PRINCIPAL = journal_principal_id("router", ROUTER)
SIDECAR_URL = "mxc://example.org/whole-message"
SIDECAR_TEXT = "the whole long message, all of it, well past any preview"
THREAD_SUMMARY_KEY = "io.mindroom.thread_summary"


def raw(
    event_id: str,
    body: str,
    *,
    ts: int,
    sender: str = ALICE,
    thread_id: str | None = None,
    replaces: str | None = None,
    extra_content: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return one raw Matrix room message, threaded or replacing as asked."""
    content: dict[str, Any] = {"msgtype": "m.text", "body": body}
    if replaces is not None:
        content["body"] = f"* {body}"
        content["m.new_content"] = {"msgtype": "m.text", "body": body}
        content["m.relates_to"] = {"rel_type": "m.replace", "event_id": replaces}
    elif thread_id is not None:
        content["m.relates_to"] = {"rel_type": "m.thread", "event_id": thread_id}
    content.update(extra_content or {})
    return {
        "event_id": event_id,
        "sender": sender,
        "origin_server_ts": ts,
        "room_id": ROOM,
        "type": "m.room.message",
        "content": content,
    }


def redaction(event_id: str, redacts: str, *, ts: int, sender: str = ALICE) -> dict[str, Any]:
    """Return one raw Matrix redaction of another event."""
    return {
        "event_id": event_id,
        "sender": sender,
        "origin_server_ts": ts,
        "room_id": ROOM,
        "type": "m.room.redaction",
        "redacts": redacts,
        "content": {"reason": "oops"},
    }


def sidecar_content() -> dict[str, Any]:
    """Return the content keys that make a body a preview of an attached file."""
    return {
        "url": SIDECAR_URL,
        "io.mindroom.long_text": {"version": 2, "encoding": "matrix_event_content_json"},
    }


def parse(source: dict[str, Any]) -> nio.Event:
    """Return the parsed nio event for one raw source."""
    event = nio.Event.parse_event(source)
    assert isinstance(event, nio.Event)
    return event


@dataclass
class FakeHomeserver:
    """A homeserver that answers a thread, and counts every history call.

    The counters are the point. "This export was warm" is a claim about what
    did *not* happen, and nothing except a call count can observe it.
    """

    events: dict[str, dict[str, Any]] = field(default_factory=dict)
    relations: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    sidecars: dict[str, str] = field(default_factory=dict)
    get_event_calls: int = 0
    relation_calls: int = 0
    messages_calls: int = 0
    download_calls: int = 0
    access_token: str = TEST_ACCESS_TOKEN
    # No decryption keys: an encrypted event reaches the hydrator unreadable.
    olm: object | None = None

    @property
    def history_calls(self) -> int:
        """Return every Matrix call that could have carried a thread body."""
        return self.get_event_calls + self.relation_calls + self.messages_calls + self.download_calls

    def reset_counts(self) -> None:
        """Forget what earlier passes cost."""
        self.get_event_calls = 0
        self.relation_calls = 0
        self.messages_calls = 0
        self.download_calls = 0

    async def room_get_event(self, room_id: str, event_id: str) -> nio.RoomGetEventResponse | nio.RoomGetEventError:
        """Return one stored event."""
        del room_id
        self.get_event_calls += 1
        source = self.events.get(event_id)
        if source is None:
            return nio.RoomGetEventError("M_NOT_FOUND")
        # nio builds this response by assignment rather than construction.
        response = nio.RoomGetEventResponse()
        response.event = parse(source)
        return response

    async def room_get_event_relations(
        self,
        *,
        room_id: str,
        event_id: str,
        rel_type: RelationshipType | None = None,
        direction: nio.MessageDirection = nio.MessageDirection.back,
        recurse: bool = False,
        minimum_recursion_depth: int | None = None,
    ) -> AsyncIterator[nio.Event]:
        """Yield one event's relations in the order the caller asked for.

        Newest first is what the bounded walk rests on, so the fake honours the
        direction rather than accepting and ignoring it. A relation type asks
        for the event's direct relations of that type only.
        """
        del room_id, recurse, minimum_recursion_depth
        self.relation_calls += 1
        direct = None if rel_type is None else {"rel_type": rel_type.value, "event_id": event_id}
        sources = sorted(
            (
                source
                for source in self.relations.get(event_id, [])
                if direct is None or source["content"].get("m.relates_to") == direct
            ),
            key=lambda source: (source["origin_server_ts"], source["event_id"]),
            reverse=direction is nio.MessageDirection.back,
        )
        for source in sources:
            yield parse(source)

    async def room_messages(self, *args: object, **kwargs: object) -> nio.RoomMessagesResponse:
        """Return an exhausted room, and record that someone scanned it."""
        del args, kwargs
        self.messages_calls += 1
        return nio.RoomMessagesResponse(ROOM, [], "start", None)

    async def download(self, mxc: str) -> nio.DownloadResponse | nio.DownloadError:
        """Return one stored long-text sidecar."""
        self.download_calls += 1
        payload = self.sidecars.get(mxc)
        if payload is None:
            return nio.DownloadError("M_NOT_FOUND")
        return nio.DownloadResponse(payload.encode(), "application/json", None)

    async def send(self, _method: str, path: str, *_args: object, **_kwargs: object) -> FakeMediaResponse:
        """Serve the streamed media requests sidecar resolution sends."""
        return await serve_media_download(self.download, path)


@pytest.fixture
def router(journal_store: EventJournalStore) -> PrincipalStore:
    """Return the projection view of the account an export logs in as."""
    return journal_store.principal(PRINCIPAL)


def reader_for(store: PrincipalStore, homeserver: FakeHomeserver) -> ProjectedThreadReader:
    """Return the projection view one export login would build for this homeserver."""
    return export_conversation_reader(
        client=homeserver,  # type: ignore[arg-type]
        config=Config(),
        store=store,
        self_sender=ROUTER,
    )


@dataclass(frozen=True, slots=True)
class _BotRuntime:
    """The client-and-config view a running bot hands its hydrator."""

    client: FakeHomeserver
    config: Config


def prompt_reader_for(
    store: PrincipalStore,
    homeserver: FakeHomeserver,
    *,
    window_messages: int,
) -> ConversationReader:
    """Return the conversation reader a running bot builds for the same account.

    Wired the way ``bot.py`` wires it: the prompt path's own hydration bounds
    over *the same journal principal* an export of that account reads. That
    sharing is deliberate -- it is what makes a warm export cost no Matrix
    calls -- so a test about the two callers meeting has to reproduce it rather
    than give each its own store.
    """
    return ConversationReader(
        store=store,
        hydrator=ConversationHydrator(
            store=store,
            runtime=_BotRuntime(client=homeserver, config=Config()),  # type: ignore[arg-type]
            self_sender=ROUTER,
            prompt_window_messages=window_messages,
        ),
    )


async def admit_live(store: PrincipalStore, sources: Iterable[dict[str, Any]]) -> None:
    """Admit raw events the way a running bot's sync loop would."""
    for source in sources:
        event = parse(source)
        kind = EventKind.REDACTION if isinstance(event, nio.RedactionEvent) else EventKind.MESSAGE
        await store.admit(
            _inbound_event(ROOM, event, kind, EventClass.ACTIONABLE),
            projected_event(ROOM, event),
        )


def serve_thread(homeserver: FakeHomeserver, root: dict[str, Any], relations: list[dict[str, Any]]) -> None:
    """Teach one fake homeserver a whole thread."""
    homeserver.events[root["event_id"]] = root
    for source in relations:
        homeserver.events[source["event_id"]] = source
    homeserver.relations[root["event_id"]] = relations


async def export(projection: ProjectedThreadReader, **kwargs: int) -> list[ResolvedVisibleMessage]:
    """Read one thread the way the export writer does."""
    return await fetch_projected_thread_history(projection, room_id=ROOM, thread_id=ROOT, **kwargs)


def bodies(messages: list[ResolvedVisibleMessage]) -> list[str]:
    """Return each exported message's current body."""
    return [message.body for message in messages]


def event_ids(messages: list[ResolvedVisibleMessage]) -> list[str]:
    """Return each exported message's logical event ID."""
    return [message.event_id for message in messages]


async def test_a_cold_thread_hydrates_once_and_then_costs_no_history_calls(
    router: PrincipalStore,
) -> None:
    """The whole point: a projection kept warm by sync makes export a local read.

    The cold pass is asserted too, and not only as setup. Without it the zero
    on the warm pass would prove nothing: a counter that never moves is
    indistinguishable from a counter nothing increments.
    """
    homeserver = FakeHomeserver()
    serve_thread(
        homeserver,
        raw(ROOT, "root", ts=100),
        [
            raw("$a:example.org", "first", ts=200, thread_id=ROOT),
            raw("$b:example.org", "second", ts=300, thread_id=ROOT),
        ],
    )
    reader = reader_for(router, homeserver)

    cold = await export(reader)

    assert bodies(cold) == ["root", "first", "second"]
    # One fetch of the root, one walk of its relation tree, and one request
    # asking how deep a walk holding no edit went: no `/messages` scan of the
    # room, and no per-message refetch.
    assert (homeserver.get_event_calls, homeserver.relation_calls) == (1, 2)
    assert (homeserver.messages_calls, homeserver.download_calls) == (0, 0)

    homeserver.reset_counts()
    warm = await export(reader)

    assert bodies(warm) == ["root", "first", "second"]
    assert homeserver.history_calls == 0


async def test_an_export_reads_an_agents_reply_with_tool_calls_as_it_was_built(router: PrincipalStore) -> None:
    """Matrix holds a reply without its tool marker lines, and the projection an export shares with turns holds them."""
    built = _marked("Looked.\n\n🔧 `shell` [1]", [_SHELL])
    held = tool_markers_out_of_text(built)
    assert held["body"] == "Looked."
    homeserver = FakeHomeserver()
    replies = [
        raw(f"$by{number}:example.org", "", ts=200 + number, sender=sender, thread_id=ROOT, extra_content=held)
        for number, sender in enumerate((HELPER, ALICE))
    ]
    serve_thread(homeserver, raw(ROOT, "root", ts=100), replies)
    reader = export_conversation_reader(
        client=homeserver,  # type: ignore[arg-type]
        config=Config(),
        store=router,
        self_sender=ROUTER,
    )

    assert bodies(await export(reader)) == ["root", "Looked.", "Looked."]

    page = await router.read_conversation(room_id=ROOM, thread_id=ROOT, limit=10)
    assert [message.content["body"] for message in page.messages] == ["root", built["body"], "Looked."]


async def test_a_warm_thread_reads_locally_from_a_second_export_login(
    journal_store: EventJournalStore,
    router: PrincipalStore,
) -> None:
    """A later pass is a fresh reader over the same principal's rows, and still free."""
    homeserver = FakeHomeserver()
    serve_thread(
        homeserver,
        raw(ROOT, "root", ts=100),
        [raw("$a:example.org", "first", ts=200, thread_id=ROOT)],
    )
    await export(reader_for(router, homeserver))
    homeserver.reset_counts()

    messages = await export(reader_for(journal_store.principal(PRINCIPAL), homeserver))

    assert bodies(messages) == ["root", "first"]
    assert homeserver.history_calls == 0


async def test_live_sync_rows_alone_do_not_count_as_a_built_conversation(
    router: PrincipalStore,
) -> None:
    """Rows without a hydration marker still owe one walk, and only one.

    A bot that watched a thread from its first message already holds every row,
    but nothing has established that it holds *all* of them. Export asks once,
    which is what makes every later pass free.
    """
    homeserver = FakeHomeserver()
    root = raw(ROOT, "root", ts=100)
    reply = raw("$a:example.org", "first", ts=200, thread_id=ROOT)
    serve_thread(homeserver, root, [reply])
    await admit_live(router, [root, reply])
    reader = reader_for(router, homeserver)

    await export(reader)

    assert (homeserver.get_event_calls, homeserver.relation_calls) == (1, 2)

    homeserver.reset_counts()
    await export(reader)

    assert homeserver.history_calls == 0


async def test_a_thread_longer_than_one_page_exports_in_order_with_one_root(
    router: PrincipalStore,
) -> None:
    """Paging runs backwards and the result does not; the root belongs to one page."""
    homeserver = FakeHomeserver()
    serve_thread(
        homeserver,
        raw(ROOT, "message-00", ts=1_000),
        [
            raw(f"$reply-{index:02d}:example.org", f"message-{index:02d}", ts=1_000 + index, thread_id=ROOT)
            for index in range(1, 12)
        ],
    )
    reader = reader_for(router, homeserver)

    messages = await export(reader, page_messages=3)

    assert bodies(messages) == [f"message-{index:02d}" for index in range(12)]
    assert event_ids(messages).count(ROOT) == 1
    assert event_ids(messages)[0] == ROOT
    # Paging must not re-hydrate: the walk happens once for the conversation,
    # not once per page.
    assert (homeserver.get_event_calls, homeserver.relation_calls) == (1, 2)


async def test_an_edited_message_exports_its_current_revision(router: PrincipalStore) -> None:
    """The newest replacement wins, and the original keeps its place in the thread."""
    homeserver = FakeHomeserver()
    serve_thread(
        homeserver,
        raw(ROOT, "root", ts=100),
        [
            raw("$b:example.org", "v1", ts=200, thread_id=ROOT),
            raw("$edit-1:example.org", "v2", ts=400, replaces="$b:example.org"),
            raw("$edit-2:example.org", "v3", ts=500, replaces="$b:example.org"),
        ],
    )

    messages = await export(reader_for(router, homeserver))

    assert event_ids(messages) == [ROOT, "$b:example.org"]
    edited = messages[1]
    assert edited.body == "v3"
    assert edited.latest_event_id == "$edit-2:example.org"
    # The ordering key stays the original's; the edit's own time is separate.
    assert edited.timestamp == 200
    assert edited.edited_timestamp == 500


def streamed_reply(event_id: str, *, ts: int) -> dict[str, Any]:
    """Return an agent reply still showing its streaming placeholder."""
    return raw(
        event_id,
        "Thinking...",
        ts=ts,
        sender=HELPER,
        thread_id=ROOT,
        extra_content={STREAM_STATUS_KEY: STREAM_STATUS_PENDING},
    )


def stream_ending(event_id: str, *, replaces: str, ts: int) -> dict[str, Any]:
    """Return the edit that ends a streamed reply, its status in the new content."""
    ending = raw(event_id, "the whole answer", ts=ts, sender=HELPER, replaces=replaces)
    ending["content"]["m.new_content"][STREAM_STATUS_KEY] = STREAM_STATUS_COMPLETED
    return ending


async def test_a_reply_ending_the_thread_walk_missed_is_exported(router: PrincipalStore) -> None:
    """A recursive walk that left out how a reply ended still exports the ending, not its placeholder."""
    homeserver = FakeHomeserver()
    serve_thread(homeserver, raw(ROOT, "root", ts=100), [streamed_reply("$a:example.org", ts=200)])
    homeserver.relations["$a:example.org"] = [stream_ending("$a-end:example.org", replaces="$a:example.org", ts=300)]

    messages = await export(reader_for(router, homeserver))

    assert bodies(messages) == ["root", "the whole answer"]


async def test_a_thread_an_older_walk_left_mid_stream_exports_the_ending(
    journal_store: EventJournalStore,
    router: PrincipalStore,
) -> None:
    """A thread an older walk marked whole with a reply at its placeholder is walked again before it is exported.

    Export rewrites a thread's file whenever its bytes change, so the next pass
    after this read replaces a placeholder already written to disk.
    """
    root = raw(ROOT, "root", ts=100)
    reply = streamed_reply("$a:example.org", ts=200)
    await router.install_hydrated_conversation(
        room_id=ROOM,
        thread_id=ROOT,
        events=tuple(
            projected for source in (root, reply) if (projected := projected_event(ROOM, parse(source))) is not None
        ),
        complete=True,
        attempted_policy_rank=HydrationPolicy.EXPORT,
        expected_membership_epoch=await router.membership_epoch(ROOM),
    )
    await journal_store.backend.write(
        lambda transaction: transaction.execute("UPDATE conversation_hydration SET walk_version = walk_version - 1"),
    )
    homeserver = FakeHomeserver()
    serve_thread(homeserver, root, [reply])
    homeserver.relations["$a:example.org"] = [stream_ending("$a-end:example.org", replaces="$a:example.org", ts=300)]

    messages = await export(reader_for(router, homeserver))

    assert bodies(messages) == ["root", "the whole answer"]


async def test_a_replacement_from_another_sender_is_not_an_edit(router: PrincipalStore) -> None:
    """Author identity decides what an edit is, and export inherits that rule."""
    homeserver = FakeHomeserver()
    serve_thread(
        homeserver,
        raw(ROOT, "root", ts=100),
        [
            raw("$b:example.org", "second", ts=200, thread_id=ROOT),
            raw("$edit:example.org", "hijacked", ts=400, sender="@mallory:example.org", replaces="$b:example.org"),
        ],
    )

    messages = await export(reader_for(router, homeserver))

    assert event_ids(messages) == [ROOT, "$b:example.org"]
    assert messages[1].body == "second"
    assert messages[1].latest_event_id == "$b:example.org"
    assert messages[1].edited_timestamp is None


async def test_a_redacted_reply_leaves_the_export(router: PrincipalStore) -> None:
    """A message the server stripped is absent rather than exported empty."""
    homeserver = FakeHomeserver()
    root = raw(ROOT, "root", ts=100)
    doomed = raw("$b:example.org", "second", ts=200, thread_id=ROOT)
    kept = raw("$c:example.org", "third", ts=300, thread_id=ROOT)
    serve_thread(homeserver, root, [doomed, kept])
    await admit_live(router, [root, doomed, kept, redaction("$r:example.org", "$b:example.org", ts=400)])

    messages = await export(reader_for(router, homeserver))

    assert event_ids(messages) == [ROOT, "$c:example.org"]
    assert bodies(messages) == ["root", "third"]


async def test_redacting_the_visible_edit_refetches_rather_than_exporting_a_hole(
    router: PrincipalStore,
) -> None:
    """A deleted revision is a debt the strict read settles before the page returns."""
    homeserver = FakeHomeserver()
    root = raw(ROOT, "root", ts=100)
    original = raw("$b:example.org", "v1", ts=200, thread_id=ROOT)
    edit = raw("$edit:example.org", "v2", ts=300, replaces="$b:example.org")
    serve_thread(homeserver, root, [original, edit])
    await admit_live(router, [root, original, edit])
    # The homeserver no longer serves the redacted edit, so a refetch of the
    # original reduces back to the text it was first sent with.
    homeserver.relations[ROOT] = [original]
    homeserver.relations["$b:example.org"] = []
    await admit_live(router, [redaction("$r:example.org", "$edit:example.org", ts=400)])

    messages = await export(reader_for(router, homeserver))

    assert event_ids(messages) == [ROOT, "$b:example.org"]
    assert messages[1].body == "v1"
    assert messages[1].latest_event_id == "$b:example.org"


async def test_a_long_text_sidecar_is_fetched_once_and_then_stays_local(
    router: PrincipalStore,
) -> None:
    """Export writes the message, not its preview, and does not refetch it every pass."""
    homeserver = FakeHomeserver(sidecars={SIDECAR_URL: json.dumps({"msgtype": "m.text", "body": SIDECAR_TEXT})})
    serve_thread(
        homeserver,
        raw(ROOT, "root", ts=100),
        [
            raw(
                "$b:example.org",
                "the whole long mes…",
                ts=200,
                thread_id=ROOT,
                extra_content=sidecar_content(),
            ),
        ],
    )
    reader = reader_for(router, homeserver)

    cold = await export(reader)

    assert bodies(cold) == ["root", SIDECAR_TEXT]
    assert homeserver.download_calls == 1

    homeserver.reset_counts()
    warm = await export(reader)

    assert bodies(warm) == ["root", SIDECAR_TEXT]
    assert homeserver.history_calls == 0


@pytest.mark.parametrize("encrypted", [False, True])
@pytest.mark.parametrize("nested", [False, True])
async def test_legacy_file_edit_exports_the_entire_sidecar(
    router: PrincipalStore,
    encrypted: bool,
    nested: bool,
) -> None:
    """A malformed old fallback must not lose its valid full replacement text."""
    payload = json.dumps({"msgtype": "m.text", "body": SIDECAR_TEXT})
    homeserver = FakeHomeserver(sidecars={SIDECAR_URL: payload})
    inner_url = "mxc://example.org/inner"
    if nested:
        homeserver.sidecars[inner_url] = payload
        payload = json.dumps(
            {
                "msgtype": "m.file",
                "body": "* nested preview",
                "m.new_content": {"msgtype": "m.file", "body": "nested preview", **sidecar_content(), "url": inner_url},
            },
        )
        homeserver.sidecars[SIDECAR_URL] = payload
    original = raw("$file", "old preview", ts=200, thread_id=ROOT)
    edited = raw("$edit", "new preview", ts=300, replaces="$file")
    edited["content"]["msgtype"] = "m.file"
    edited["content"]["m.new_content"].update(msgtype="m.file", **sidecar_content())
    encrypted_payload, descriptor = encrypt_attachment(payload.encode())
    if encrypted:
        replacement = edited["content"]["m.new_content"]
        replacement["file"] = {**descriptor, "url": replacement.pop("url")}
    serve_thread(homeserver, raw(ROOT, "root", ts=100), [original, edited])
    homeserver.relations["$file"] = [edited]

    async def relations(*, event_id: str, **_kwargs: object) -> AsyncIterator[nio.BaseEvent]:
        for source in reversed(homeserver.relations.get(event_id, [])):
            yield nio.Event.parse_event(source)

    client = make_matrix_client_mock()
    client.room_get_event.side_effect = homeserver.room_get_event
    client.room_get_event_relations = Mock(side_effect=relations)
    client.download.side_effect = homeserver.download
    if encrypted:

        async def download(mxc: str) -> nio.DownloadResponse:
            if mxc == SIDECAR_URL:
                return nio.DownloadResponse(encrypted_payload, "application/octet-stream", None)
            return await homeserver.download(mxc)

        client.download.side_effect = download
    reader = export_conversation_reader(client=client, config=Config(), store=router, self_sender=ROUTER)
    messages = await export(reader)
    assert bodies(messages) == ["root", SIDECAR_TEXT]
    assert await router.conversation_is_complete(room_id=ROOM, thread_id=ROOT)
    client.room_get_event.reset_mock()
    client.room_get_event_relations.reset_mock()
    client.download.reset_mock()
    assert bodies(await export(reader)) == ["root", SIDECAR_TEXT]
    client.room_get_event.assert_not_awaited()
    client.room_get_event_relations.assert_not_called()
    client.download.assert_not_awaited()


async def test_an_unreadable_sidecar_exports_its_preview_marked_incomplete(
    router: PrincipalStore,
) -> None:
    """A file that cannot be read exports the preview with a notice rather than failing the thread."""
    homeserver = FakeHomeserver()
    serve_thread(
        homeserver,
        raw(ROOT, "root", ts=100),
        [
            raw(
                "$b:example.org",
                "the whole long mes…",
                ts=200,
                thread_id=ROOT,
                extra_content=sidecar_content(),
            ),
        ],
    )

    messages = await export(reader_for(router, homeserver))

    assert bodies(messages) == ["root", "the whole long mes…\n\n[The rest of this message could not be loaded.]"]


async def test_a_thread_summary_notice_keeps_its_metadata_through_the_export(
    router: PrincipalStore,
) -> None:
    """The summary lives in message content, and the export keeps what picks the current summary and nothing else."""
    homeserver = FakeHomeserver()
    serve_thread(
        homeserver,
        raw(ROOT, "root", ts=100),
        [
            raw(
                "$summary:example.org",
                "Deploy pipeline fix",
                ts=200,
                sender=ROUTER,
                thread_id=ROOT,
                extra_content={
                    "msgtype": "m.notice",
                    "m.relates_to": {"rel_type": "m.thread", "event_id": ROOT, "m.in_reply_to": {"event_id": ROOT}},
                    THREAD_SUMMARY_KEY: {
                        "version": 1,
                        "summary": "Deploy pipeline fix",
                        "message_count": 4,
                        "generated_at": "2026-01-01T00:00:00+00:00",
                        "model": "manual",
                        "pinned": True,
                    },
                    "formatted_body": "<p>Deploy pipeline fix</p>",
                },
            ),
        ],
    )

    messages = await export(reader_for(router, homeserver))

    assert messages[1].content == {
        "msgtype": "m.notice",
        "m.relates_to": {"m.in_reply_to": {"event_id": ROOT}},
        THREAD_SUMMARY_KEY: {
            "version": 1,
            "summary": "Deploy pipeline fix",
            "generated_at": "2026-01-01T00:00:00+00:00",
            "model": "manual",
            "pinned": True,
        },
    }
    assert messages[1].reply_to_event_id == ROOT


async def test_an_agent_reply_exports_without_tool_display_markers(router: PrincipalStore) -> None:
    """Agents grep exports with file tools, so a reply keeps its text and loses its display markers."""
    homeserver = FakeHomeserver()
    body = "Checked.\n\n🔧 `shell` [1]\n\nAll good."
    serve_thread(
        homeserver,
        raw(ROOT, "root", ts=100),
        [
            raw(
                "$reply:example.org",
                body,
                ts=200,
                sender=ROUTER,
                thread_id=ROOT,
                extra_content=build_tool_trace_content([ToolTraceEntry(type="tool_call_completed", tool_name="shell")]),
            ),
        ],
    )

    messages = await export(reader_for(router, homeserver))

    assert "🔧" not in messages[1].body
    assert messages[1].body.endswith("All good.")


@pytest.mark.parametrize("character", ["x", "€"])
async def test_a_thread_fails_as_too_large_once_it_holds_twice_the_read_cap(
    router: PrincipalStore,
    monkeypatch: pytest.MonkeyPatch,
    character: str,
) -> None:
    """Pages of three messages each fit, and a thread past the read cap exports until its UTF-8 content passes twice that."""
    homeserver = FakeHomeserver()
    serve_thread(
        homeserver,
        raw(ROOT, "root", ts=1_000),
        [
            raw(f"$reply-{index:02d}:example.org", character * 1_000, ts=1_000 + index, thread_id=ROOT)
            for index in range(1, 12)
        ],
    )
    reader = reader_for(router, homeserver)
    messages = await export(reader, page_messages=3)
    held = sum(len(json.dumps(message.to_dict(), ensure_ascii=False).encode()) for message in messages)

    monkeypatch.setattr(projected_history, "MAX_READ_BYTES", held * 2 // 3)
    assert len(await export(reader, page_messages=3)) == 12
    monkeypatch.setattr(projected_history, "MAX_READ_BYTES", held // 3)
    with pytest.raises(_ThreadExportIncompleteError, match="too large to export"):
        await export(reader, page_messages=3)


async def test_rejoining_the_room_forces_one_fresh_hydration(router: PrincipalStore) -> None:
    """Hydration is per membership, so a rejoin invalidates what the last one built."""
    homeserver = FakeHomeserver()
    serve_thread(
        homeserver,
        raw(ROOT, "root", ts=100),
        [raw("$a:example.org", "first", ts=200, thread_id=ROOT)],
    )
    reader = reader_for(router, homeserver)
    await export(reader)
    homeserver.reset_counts()

    await admit_room_membership(router, ROOM, "leave", source=DepartureSource.LOCAL)
    await admit_room_membership(router, ROOM, "join")
    homeserver.relations[ROOT] = [
        raw("$a:example.org", "first", ts=200, thread_id=ROOT),
        raw("$b:example.org", "second", ts=300, thread_id=ROOT),
    ]
    messages = await export(reader)

    assert (homeserver.get_event_calls, homeserver.relation_calls) == (1, 2)
    assert bodies(messages) == ["root", "first", "second"]


@pytest.mark.parametrize("departs", ["before_the_first_chunk", "after_the_first_chunk"])
async def test_a_walk_the_account_left_the_room_under_installs_no_more_and_the_export_walks_again(
    router: PrincipalStore,
    monkeypatch: pytest.MonkeyPatch,
    departs: str,
) -> None:
    """A departure refuses what a walk in flight still writes, so no rejoin reads the membership before.

    The owner account keeps one membership epoch, so only the room's projection generation tells its memberships
    apart: without it the walk would install the chunks the departure did not drop, or the history it fetched before
    the departure, and mark that complete.
    """
    homeserver = FakeHomeserver()
    serve_thread(
        homeserver,
        raw(ROOT, "root", ts=100),
        [
            raw("$a:example.org", "first", ts=200, thread_id=ROOT),
            raw("$b:example.org", "second", ts=300, thread_id=ROOT),
        ],
    )
    await admit_room_membership(router, ROOM, "join")
    monkeypatch.setattr(views, "_HYDRATION_INSTALL_CHUNK_SIZE", 1)
    write = PrincipalRows._write
    rejoined = False

    async def rejoin_once() -> None:
        nonlocal rejoined
        if not rejoined:
            rejoined = True
            await admit_room_membership(router, ROOM, "leave", source=DepartureSource.LOCAL)
            await admit_room_membership(router, ROOM, "join")
            homeserver.relations[ROOT] = [raw("$c:example.org", "third", ts=400, thread_id=ROOT)]

    async def write_around_a_rejoin(self: PrincipalRows, operation: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        installs = operation is journal.install_hydration_chunk
        if installs and departs == "before_the_first_chunk":
            await rejoin_once()
        result = await write(self, operation, *args, **kwargs)
        if installs:
            await rejoin_once()
        return result

    monkeypatch.setattr(PrincipalRows, "_write", write_around_a_rejoin)
    reader = reader_for(router, homeserver)

    assert bodies(await export(reader)) == ["root", "third"]
    homeserver.reset_counts()
    assert bodies(await export(reader)) == ["root", "third"]
    assert (homeserver.get_event_calls, homeserver.relation_calls) == (0, 0)


async def test_a_thread_fingerprint_moves_with_every_change_its_export_shows(router: PrincipalStore) -> None:
    """A thread's fingerprint holds while nothing its export shows changes, and moves with every change that does.

    A workspace pass skips a thread whose fingerprint has not moved since the pass that wrote it, so a change this
    missed would leave an export showing what the thread no longer says.
    """
    homeserver = FakeHomeserver()
    root = raw(ROOT, "root", ts=100)
    original = raw("$b:example.org", "v1", ts=200, thread_id=ROOT)
    serve_thread(homeserver, root, [original])
    reader = reader_for(router, homeserver)
    await admit_live(router, [root, original])
    # Without a hydration marker a strict read walks the server, so nothing local vouches for the thread.
    assert await router.thread_fingerprint(room_id=ROOM, thread_id=ROOT) is None
    await prompt_reader_for(router, homeserver, window_messages=1).read_strict(room_id=ROOM, thread_id=ROOT, limit=50)
    assert (await router.read_conversation(room_id=ROOM, thread_id=ROOT, limit=1)).hydration_truncated
    seen = [await router.thread_fingerprint(room_id=ROOM, thread_id=ROOT)]
    assert seen[0] is not None

    async def moved() -> bool:
        fingerprint = await router.thread_fingerprint(room_id=ROOM, thread_id=ROOT)
        new = fingerprint not in seen
        seen.append(fingerprint)
        return new

    # The export walks the whole thread, finding only rows sync already admitted, so only the marker changes.
    await export(reader)
    assert await moved()
    await admit_live(router, [raw("$other:example.org", "elsewhere", ts=150, thread_id="$elsewhere:example.org")])
    assert not await moved()
    await admit_live(router, [raw("$edit:example.org", "v2", ts=300, replaces="$b:example.org")])
    assert await moved()
    reply = raw("$c:example.org", "reply", ts=350, thread_id=ROOT)
    await admit_live(router, [reply])
    assert await moved()
    await admit_live(router, [raw("$root-edit:example.org", "root v2", ts=360, replaces=ROOT)])
    assert await moved()
    # Redacting the visible edit withholds the body until a strict read refetches the original.
    homeserver.relations["$b:example.org"] = []
    await admit_live(router, [redaction("$r:example.org", "$edit:example.org", ts=400)])
    assert await moved()
    await export(reader)
    assert await moved()
    await admit_live(router, [redaction("$r2:example.org", "$c:example.org", ts=500)])
    assert await moved()
    # A rejoin ends the hydration marker, so the next strict read walks the thread again.
    await admit_room_membership(router, ROOM, "leave", source=DepartureSource.LOCAL)
    await admit_room_membership(router, ROOM, "join")
    assert await router.thread_fingerprint(room_id=ROOM, thread_id=ROOT) is None


async def workspace_pass(
    store: PrincipalStore,
    homeserver: FakeHomeserver,
    tmp_path: Path,
    exported: ExportedThreads,
) -> list[str]:
    """Run one workspace export pass over the thread and return the bodies its file holds."""
    config = thread_export_config(tmp_path)
    output_dir = tmp_path / "exports"
    source = ThreadExportSource(
        client=homeserver,  # type: ignore[arg-type]
        reader=reader_for(store, homeserver),
        rooms=(ThreadExportRoom(key="room", room_id=ROOM, alias="", name="Room"),),
        entity_name="router",
        membership_index=AgentReplyMembershipIndex(),
        exported=exported,
    )
    with patch(
        "mindroom.thread_export.execution.enumerate_room_thread_root_ids",
        new=AsyncMock(return_value=([ROOT], False)),
    ):
        (stats,) = await export_threads_to_sources(
            config=config,
            runtime_paths=runtime_paths_for(config),
            sources=(source,),
            targets=(ThreadExportTarget(output_dir=output_dir),),
            full_pass=False,
        )
    assert stats.failures == 0
    exported_file = output_dir / "room" / f"{quote(ROOT, safe='')}.yaml"
    return [message["body"] for message in yaml.safe_load(exported_file.read_text(encoding="utf-8"))["messages"]]


async def test_a_rejoin_after_a_cold_export_exports_what_changed_while_away(
    router: PrincipalStore,
    tmp_path: Path,
) -> None:
    """A workspace pass after a rejoin walks the thread again, even one the previous pass exported cold.

    The cold pass read the thread with no hydration marker. A rejoin removes the marker again, and sync can deliver
    the same rows back, so the thread looks as it did when the cold pass read it, and only a walk shows what changed.
    """
    homeserver = FakeHomeserver()
    root = raw(ROOT, "root", ts=100)
    first = raw("$a:example.org", "first", ts=200, thread_id=ROOT)
    serve_thread(homeserver, root, [first])
    exported: ExportedThreads = {}

    assert await workspace_pass(router, homeserver, tmp_path, exported) == ["root", "first"]
    await admit_room_membership(router, ROOM, "leave", source=DepartureSource.LOCAL)
    await admit_room_membership(router, ROOM, "join")
    await admit_live(router, [root, first])
    serve_thread(homeserver, root, [first, raw("$b:example.org", "second", ts=300, thread_id=ROOT)])

    assert await workspace_pass(router, homeserver, tmp_path, exported) == ["root", "first", "second"]


async def test_a_reply_a_pass_read_and_its_sender_deleted_since_leaves_the_export(
    router: PrincipalStore,
    tmp_path: Path,
) -> None:
    """A reply admitted while a pass reads the thread, then deleted, is gone after the next pass.

    The thread's rows after the deletion are the rows the pass found before it read, so what the pass remembers
    has to be the rows it read.
    """
    homeserver = FakeHomeserver()
    serve_thread(homeserver, raw(ROOT, "root", ts=100), [raw("$a:example.org", "first", ts=200, thread_id=ROOT)])
    exported: ExportedThreads = {}
    await workspace_pass(router, homeserver, tmp_path, exported)
    fingerprint = ExportProjectionView.thread_fingerprint

    async def admit_after_fingerprint(view: ExportProjectionView, **kwargs: str) -> object:
        taken = await fingerprint(view, **kwargs)
        await admit_live(router, [raw("$late:example.org", "regret", ts=300, thread_id=ROOT)])
        return taken

    with patch.object(ExportProjectionView, "thread_fingerprint", admit_after_fingerprint):
        assert await workspace_pass(router, homeserver, tmp_path, exported) == ["root", "first", "regret"]
    await admit_live(router, [redaction("$r:example.org", "$late:example.org", ts=400)])

    assert await workspace_pass(router, homeserver, tmp_path, exported) == ["root", "first"]


async def test_a_thread_whose_root_the_server_lost_fails_rather_than_exporting_replies(
    router: PrincipalStore,
) -> None:
    """A thread export missing its root is not a shorter thread; it is a wrong one."""
    homeserver = FakeHomeserver()
    homeserver.relations[ROOT] = [raw("$a:example.org", "first", ts=200, thread_id=ROOT)]

    with pytest.raises(RuntimeError, match="Could not fetch thread root"):
        await export(reader_for(router, homeserver))


async def test_one_principals_warm_projection_does_not_serve_another(
    journal_store: EventJournalStore,
    router: PrincipalStore,
) -> None:
    """The projection is per principal, which is why export must bind to an active bot."""
    homeserver = FakeHomeserver()
    serve_thread(
        homeserver,
        raw(ROOT, "root", ts=100),
        [raw("$a:example.org", "first", ts=200, thread_id=ROOT)],
    )
    await export(reader_for(router, homeserver))
    homeserver.reset_counts()

    other = journal_store.principal("general@@mindroom_general:example.org")
    await export(reader_for(other, homeserver))

    assert (homeserver.get_event_calls, homeserver.relation_calls) == (1, 2)


async def test_a_thread_hydration_could_not_finish_fails_rather_than_exporting_a_suffix(
    router: PrincipalStore,
) -> None:
    """The bounded-walk reconciliation, from export's side.

    Hydration has one bound and prompts accept it: a shorter conversation is a
    shorter prompt. Export cannot, because the file it writes carries a
    ``message_count`` and reads as the whole thread. Nothing in a page says
    which of the two it is -- a truncated walk leaves an entirely warm marker --
    so the completeness marker is what decides, and this one thread fails.
    """
    homeserver = FakeHomeserver()
    serve_thread(
        homeserver,
        raw(ROOT, "root", ts=100),
        [raw(f"$reply-{index}:example.org", f"message-{index}", ts=200 + index, thread_id=ROOT) for index in range(5)],
    )
    projection = reader_for(router, homeserver)
    # The bound the prompt path carries, set low enough that this thread trips it.
    projection.reader.hydrator.prompt_window_messages = 2

    with pytest.raises(_ThreadExportIncompleteError, match="rather than to its start"):
        await export(projection)


async def test_a_thread_that_fits_the_window_is_complete_and_exports(router: PrincipalStore) -> None:
    """The mirror of the bound: reaching the end of the relations is what completeness means.

    Without this the failure above would also pass if export simply refused
    every thread, which is the mistake a completeness gate is most likely to
    make.
    """
    homeserver = FakeHomeserver()
    serve_thread(
        homeserver,
        raw(ROOT, "root", ts=100),
        [raw(f"$reply-{index}:example.org", f"message-{index}", ts=200 + index, thread_id=ROOT) for index in range(5)],
    )
    projection = reader_for(router, homeserver)
    projection.reader.hydrator.prompt_window_messages = 50

    messages = await export(projection)

    assert bodies(messages) == ["root", "message-0", "message-1", "message-2", "message-3", "message-4"]


@pytest_asyncio.fixture
async def thread_with_missed_redaction(router: PrincipalStore) -> tuple[FakeHomeserver, ConversationReader]:
    """Cache a reply whose redaction fell outside the room recovery's budget."""
    homeserver = FakeHomeserver()
    root = raw(ROOT, "root", ts=100)
    deleted = raw("$deleted:example.org", "deleted reply", ts=200, thread_id=ROOT)
    reply = raw("$reply:example.org", "visible reply", ts=300, thread_id=ROOT)
    serve_thread(homeserver, root, [deleted, reply])
    reader = prompt_reader_for(router, homeserver, window_messages=50)
    await reader.read_strict(room_id=ROOM, thread_id=ROOT, limit=50)

    recovery = await record_room_history_recovery(router, ROOM)
    del homeserver.events[deleted["event_id"]]
    serve_thread(homeserver, root, [reply])
    await router.settle_room_history_recovery(
        recovery,
        exhausted_server=False,
        unreadable=False,
        attempted_policy_rank=HydrationPolicy.EXPORT,
        expected_membership_epoch=await router.membership_epoch(ROOM),
    )
    homeserver.reset_counts()
    return homeserver, reader


async def test_a_truncated_room_recovery_stops_exports_but_not_replies(
    router: PrincipalStore,
    thread_with_missed_redaction: tuple[FakeHomeserver, ConversationReader],
) -> None:
    """A fresh thread walk restores replies without making a missed deletion safe to copy."""
    homeserver, reader = thread_with_missed_redaction
    resolver = ConversationResolver(deps=Mock(conversation_reader=reader))
    history = await resolver.fetch_thread_history(ROOM, ROOT, include_cross_room_forks=False)
    assert homeserver.relation_calls > 0
    assert history.is_full_history
    assert bodies(list(history)) == ["root", "deleted reply", "visible reply"]

    homeserver.reset_counts()
    planning = await resolver._dispatch_thread_snapshot(ROOM, ROOT, include_cross_room_forks=False)
    assert planning.is_full_history
    assert not (await complete_thread_history(reader, ROOM, ROOT)).is_full_history
    assert homeserver.history_calls == 0
    with pytest.raises(_ThreadExportIncompleteError):
        await export(reader_for(router, homeserver))


async def test_summary_loader_refuses_a_thread_with_a_missed_redaction(
    thread_with_missed_redaction: tuple[FakeHomeserver, ConversationReader],
) -> None:
    """Summaries cannot use a thread walk as proof that its cached messages still exist."""
    _, reader = thread_with_missed_redaction
    with pytest.raises(TruncatedThreadHistoryError):
        await load_complete_thread_history(reader, ROOM, ROOT)


async def test_split_opening_title_cannot_reuse_a_potentially_deleted_prompt(
    journal_store: EventJournalStore,
    thread_with_missed_redaction: tuple[FakeHomeserver, ConversationReader],
) -> None:
    """The same live follow-up can title a healthy thread, but not one with a missed redaction."""
    homeserver, gapped_reader = thread_with_missed_redaction
    healthy = journal_store.principal(journal_principal_id("healthy", ROUTER))
    healthy_reader = prompt_reader_for(healthy, homeserver, window_messages=50)
    event_id = "$reply:example.org"
    turn = make_test_turn(
        nio.MatrixRoom(ROOM, ROUTER),
        PreparedIngress(ALICE, event_id, "visible reply", homeserver.events[event_id]),
        ALICE,
    )

    for reader, expected in ((healthy_reader, ("root\nvisible reply", (ROOT, event_id))), (gapped_reader, None)):
        resolver = ConversationResolver(deps=Mock(conversation_reader=reader))
        await resolver.fetch_thread_history(ROOM, ROOT)
        history = await resolver._dispatch_thread_snapshot(ROOM, ROOT)
        assert history.is_full_history
        dispatch = Mock(context=Mock(thread_history=history, command_event_ids=frozenset()))
        prepared = _PreparedTextDispatch(turn, turn.handled_turn, dispatch, 0.0)
        assert _split_opening_prompt_summary_inputs(prepared, ROOT, trusted_sender_ids=()) == expected


async def test_a_thread_the_prompt_path_already_hydrated_still_exports_whole(
    router: PrincipalStore,
) -> None:
    """Export's larger bounds must survive the prompt path getting there first.

    Export reads the running bot's own principal, so by the time anyone exports
    a thread the bot has been answering in, a hydration marker already exists --
    one left by a walk bounded for a *prompt*. A marker that vouches only for a
    suffix must not satisfy a caller that needs the whole thread, or export's
    larger bounds are dead code for every warm thread and the only threads that
    export are the ones nobody has used.

    The second pass is asserted too. A deeper walk that did not record its
    better coverage would leave every later export paying for the same walk
    again.
    """
    homeserver = FakeHomeserver()
    serve_thread(
        homeserver,
        raw(ROOT, "message-00", ts=1_000),
        [
            raw(f"$reply-{index:02d}:example.org", f"message-{index:02d}", ts=1_000 + index, thread_id=ROOT)
            for index in range(1, 6)
        ],
    )
    # The running bot reads the thread first. Its walk stops at the prompt
    # window and leaves a perfectly warm marker over a partial conversation.
    await prompt_reader_for(router, homeserver, window_messages=2).read_strict(
        room_id=ROOM,
        thread_id=ROOT,
        limit=50,
    )
    assert (await router.read_conversation(room_id=ROOM, thread_id=ROOT, limit=1)).hydration_truncated

    messages = await export(reader_for(router, homeserver))

    assert bodies(messages) == [f"message-{index:02d}" for index in range(6)]

    homeserver.reset_counts()
    again = await export(reader_for(router, homeserver))

    assert bodies(again) == [f"message-{index:02d}" for index in range(6)]
    assert homeserver.history_calls == 0


async def test_export_does_not_inherit_the_prompt_window(router: PrincipalStore) -> None:
    """An export must not refuse a thread merely for being longer than a prompt.

    The prompt window sizes a model's context. Imposed on export it silently
    turns "export this thread" into "refuse any thread longer than a prompt",
    because hydration records ``complete=False`` past the window and export then
    rightly declines to write a suffix as though it were the whole thread.
    Before this cutover an export paginated Matrix directly and had no such
    limit, so inheriting it was a regression rather than a simplification.

    The bounds are still finite: a runaway guard that never fires is not a
    guard. What matters is that they are the export's own.
    """
    hydrator = reader_for(router, FakeHomeserver()).reader.hydrator

    assert hydrator.prompt_window_messages > HYDRATED_PROMPT_WINDOW_MESSAGES
    assert hydrator.max_fetched_events > _MAX_FETCHED_EVENTS
    assert hydrator.max_requests > _MAX_MESSAGES_REQUESTS
