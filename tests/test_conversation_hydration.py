"""Hydration, point refetch, and the strict/non-strict read split."""

from __future__ import annotations

import asyncio
import itertools
import json
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import aiohttp
import nio
import pytest
from structlog.testing import capture_logs

from mindroom.attachments.storage import register_thread_history_media_attachments
from mindroom.constants import ACTING_REQUESTER_KEY, TURN_RESTRICTIONS_KEY
from mindroom.event_journal import reads
from mindroom.event_journal.history_recovery import HistoryRecoveryState
from mindroom.event_journal.models import EventClass, EventKind, HydrationPolicy
from mindroom.execution_preparation import _get_unseen_messages_for_sender
from mindroom.matrix.agent_message_snapshot import AgentMessageSnapshot
from mindroom.matrix.client_delivery import build_edit_event_content
from mindroom.matrix.conversation_hydration import (
    _MESSAGES_PAGE_LIMIT,
    HYDRATED_PROMPT_WINDOW_MESSAGES,
    ConversationHydrator,
    ConversationReadError,
    _projected_from_event,
    _reduce_current_revision,
)
from mindroom.matrix.conversation_reads import (
    _LATEST_SENDER_MESSAGE_WINDOW_MESSAGES,
    ConversationReader,
    complete_thread_history,
    latest_agent_message_snapshot,
    projected_thread_history,
    refetched_thread_history,
)
from mindroom.matrix.journal_ingress import _inbound_event
from mindroom.matrix.projected_events import projected_event
from mindroom.matrix.sidecar_content import holds_unresolved_sidecar
from mindroom.matrix_content_keys import (
    STREAM_STATUS_APPROVAL_PENDING,
    STREAM_STATUS_CANCELLED,
    STREAM_STATUS_COMPLETED,
    STREAM_STATUS_ERROR,
    STREAM_STATUS_INTERRUPTED,
    STREAM_STATUS_KEY,
    STREAM_STATUS_PENDING,
    STREAM_STATUS_STREAMING,
    UNREADABLE_EDIT_NOTICE,
)
from tests.journal_helpers import record_room_history_recovery
from tests.runtime_fixture_helpers import TEST_ACCESS_TOKEN, FakeMediaResponse, serve_media_download
from tests.tool_position_helpers import _SENT_CASES, _sent, _wire, reply_with_calls

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Iterator
    from pathlib import Path

    from nio.api import RelationshipType

    from mindroom.event_journal.models import ConversationPage, RefreshRequest
    from mindroom.event_journal.projection import ProjectedEvent
    from mindroom.event_journal.store import EventJournalStore, PrincipalStore

pytestmark = pytest.mark.asyncio

ROOM = "!room:example.org"
ALICE = "@alice:example.org"
BOB = "@bob:example.org"
BOT = "@mindroom_general:example.org"


@pytest.fixture
def alice(journal_store: EventJournalStore) -> PrincipalStore:
    """Return one bound principal view."""
    return journal_store.principal("agent@alice")


def raw(
    event_id: str,
    body: str,
    *,
    sender: str = ALICE,
    ts: int = 1_000,
    thread_id: str | None = None,
    replaces: str | None = None,
    redacted: bool = False,
) -> dict[str, Any]:
    """Return one raw Matrix message event."""
    content: dict[str, Any] = {"msgtype": "m.text", "body": body}
    if replaces is not None:
        content["m.new_content"] = {"msgtype": "m.text", "body": body}
        content["m.relates_to"] = {"rel_type": "m.replace", "event_id": replaces}
    elif thread_id is not None:
        content["m.relates_to"] = {"rel_type": "m.thread", "event_id": thread_id}
    source: dict[str, Any] = {
        "event_id": event_id,
        "sender": sender,
        "origin_server_ts": ts,
        "type": "m.room.message",
        "content": {} if redacted else content,
    }
    if redacted:
        source["unsigned"] = {
            "redacted_because": {"type": "m.room.redaction", "sender": sender, "content": {}},
        }
    return source


def redaction(event_id: str, redacts: str, *, ts: int = 1_000, sender: str = ALICE) -> dict[str, Any]:
    """Return one raw Matrix redaction of another event."""
    return {
        "event_id": event_id,
        "sender": sender,
        "origin_server_ts": ts,
        "type": "m.room.redaction",
        "redacts": redacts,
        "content": {},
    }


def encrypted(
    event_id: str,
    *,
    sender: str = ALICE,
    ts: int = 1_000,
    relates_to: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return one raw Matrix event the way it sits on the wire in an encrypted room.

    nio parses this into a ``MegolmEvent``, whose ``source`` type is
    ``m.room.encrypted`` rather than ``m.room.message``, so it projects to
    nothing until something decrypts it. That is what every relation in an
    encrypted room looks like to a hydrator, because nio's ``receive_response``
    has no branch for a relations response and so never decrypts one.

    ``relates_to`` is the relation an encrypted event carries in cleartext.
    """
    content: dict[str, Any] = {
        "algorithm": "m.megolm.v1.aes-sha2",
        "ciphertext": f"ciphertext-of-{event_id}",
        "sender_key": "sender-key",
        "session_id": "session",
        "device_id": "DEVICE",
    }
    if relates_to is not None:
        content["m.relates_to"] = relates_to
    return {
        "event_id": event_id,
        "sender": sender,
        "origin_server_ts": ts,
        "type": "m.room.encrypted",
        "content": content,
    }


def parse(source: dict[str, Any]) -> nio.Event:
    """Return the parsed nio event for one raw source."""
    event = nio.Event.parse_event(source)
    assert isinstance(event, nio.Event)
    return event


@dataclass
class FakeClient:
    """A homeserver that answers exactly what a test set up."""

    events: dict[str, dict[str, Any]] = field(default_factory=dict)
    relations: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)
    reported_depth: int | None = 3
    event_calls: int = 0
    relation_calls: int = 0
    relation_events: int = 0
    # A relation tree that outlives any one walk, which is what a long thread of
    # streamed answers is: one original and a run of edits per answer, forever.
    endless_relations: bool = False
    endless_relation_edits: int = 0
    history_pages: int = 0
    # A room whose history outlives any startup walk, which is what a
    # long-lived room actually looks like.
    endless_history: bool = False
    # What each endless page is made of. A streamed answer is one original
    # followed by a run of edits, so a page of a busy MindRoom room carries far
    # fewer logical messages than it carries events.
    endless_originals_per_page: int = 1
    endless_edits_per_page: int = 0
    # Explicit (chunk, end) pages, for shapes a real server produces that the
    # endless generator cannot express.
    pages: list[tuple[list[dict[str, Any]], str | None]] | None = None
    repeat_last: bool = False
    # The bodies this server serves for long-text sidecars, by MXC URL, and a
    # count of how many times each was actually fetched.
    sidecars: dict[str, str] = field(default_factory=dict)
    downloads: list[str] = field(default_factory=list)
    # Whether this device has crypto set up at all. nio only attempts
    # decryption when it does, so neither does anything reading through it.
    olm: object | None = None
    # The cleartext each encrypted event stands for, by event ID. An encrypted
    # event missing from here is one whose room key never reached this device,
    # which is the ordinary way decryption fails against a real homeserver.
    room_keys: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Events the server refuses to this account, by event ID, with the errcode
    # it refuses them with.
    hidden_events: dict[str, str] = field(default_factory=dict)
    event_failure_statuses: dict[str, list[int]] = field(default_factory=dict)

    def decrypt_event(self, event: nio.MegolmEvent) -> nio.Event:
        """Decrypt one event, or refuse the way nio refuses.

        Only the relation walk ever reaches this. The other reads a hydrator
        makes come back decrypted already, which is modelled by the fixtures
        storing cleartext for them rather than by decrypting here -- that is
        what nio's own ``receive_response`` has done by the time those return.
        """
        cleartext = self.room_keys.get(event.event_id)
        if cleartext is None:
            msg = f"no megolm session for {event.event_id}"
            raise nio.EncryptionError(msg)
        return parse(cleartext)

    access_token: str = TEST_ACCESS_TOKEN

    async def download(self, mxc: str) -> nio.DownloadResponse | nio.DownloadError:
        """Return one stored attachment."""
        self.downloads.append(mxc)
        payload = self.sidecars.get(mxc)
        if payload is None:
            return nio.DownloadError("M_NOT_FOUND")
        return nio.DownloadResponse(payload.encode(), "application/json", None)

    async def send(self, _method: str, path: str, *_args: object, **_kwargs: object) -> FakeMediaResponse:
        """Serve the streamed media requests sidecar resolution sends."""
        return await serve_media_download(self.download, path)

    async def room_get_event(
        self,
        room_id: str,
        event_id: str,
    ) -> nio.RoomGetEventResponse | nio.RoomGetEventError:
        """Return one stored event."""
        del room_id
        self.event_calls += 1
        if statuses := self.event_failure_statuses.get(event_id):
            error = nio.RoomGetEventError("Server unavailable")
            error.http_status = statuses.pop(0)
            return error
        if event_id in self.hidden_events:
            errcode = self.hidden_events[event_id]
            return nio.RoomGetEventError(f"{errcode}: Event not found.", errcode)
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
        """Yield stored relations in server order, enforcing depth the way nio does.

        A relation type asks for the event's direct relations of that type only.
        """
        del room_id, recurse
        self.relation_calls += 1
        if rel_type is None:
            sources = self._ordered_relations(event_id, direction)
        else:
            direct = {"rel_type": rel_type.value, "event_id": event_id}
            sources = iter(
                sorted(
                    (
                        source
                        for source in self.relations.get(event_id, [])
                        if source["content"].get("m.relates_to") == direct
                    ),
                    key=lambda source: (source["origin_server_ts"], source["event_id"]),
                    reverse=direction is not nio.MessageDirection.front,
                ),
            )
        first = next(sources, None)
        # Mirrors nio: an empty page has no depth to report and nothing that
        # could have been truncated, so it is never rejected.
        if first is None:
            return
        if minimum_recursion_depth is not None and (
            self.reported_depth is None or self.reported_depth < minimum_recursion_depth
        ):
            raise nio.InsufficientRecursionDepthError(minimum_recursion_depth, self.reported_depth)
        for source in itertools.chain([first], sources):
            self.relation_events += 1
            yield parse(source)

    def _ordered_relations(
        self,
        event_id: str,
        direction: nio.MessageDirection,
    ) -> Iterator[dict[str, Any]]:
        """Return stored relations in the order a homeserver would send them.

        MSC3981: relations come back in the same topological order ``/messages``
        would give for the same direction, which for these fixtures is their
        timestamp order. A walk that stops early depends on that, so the fake
        has to honor it rather than replay insertion order.
        """
        if self.endless_relations:
            return self._endless_relations()
        return iter(
            sorted(
                self.relations.get(event_id, []),
                key=lambda source: (source["origin_server_ts"], source["event_id"]),
                reverse=direction is not nio.MessageDirection.front,
            ),
        )

    def _endless_relations(self) -> Iterator[dict[str, Any]]:
        """Yield an inexhaustible relation tree, newest first.

        Each answer arrives as its edits and then the answer itself, because
        every edit is newer than the message it revises. Backwards is the only
        direction this one can express, which is the only direction hydration
        asks for.
        """
        for index in itertools.count():
            ts = 1_000_000 - index * 100
            original = f"$answer{index}"
            for edit in reversed(range(self.endless_relation_edits)):
                yield raw(
                    f"{original}-edit{edit}",
                    f"answer {index} v{edit}",
                    ts=ts + 1 + edit,
                    replaces=original,
                )
            yield raw(original, f"answer {index}", ts=ts, thread_id="$root")

    async def room_messages(
        self,
        room_id: str,
        start: str | None = None,
        direction: object = None,
        limit: int = 10,
    ) -> nio.RoomMessagesResponse | nio.RoomMessagesError:
        """Return the explicit pages, an endless room, or the whole history as one last page."""
        del room_id, start, direction, limit
        self.history_pages += 1
        if self.pages is not None:
            index = min(self.history_pages - 1, len(self.pages) - 1) if self.repeat_last else self.history_pages - 1
            sources, end = self.pages[index]
            return nio.RoomMessagesResponse(ROOM, [parse(source) for source in sources], "start", end)
        if self.endless_history:
            return nio.RoomMessagesResponse(
                ROOM,
                self._endless_page(self.history_pages),
                "start",
                f"token-{self.history_pages}",
            )
        return nio.RoomMessagesResponse(ROOM, [parse(source) for source in self.history], "start", None)

    def _endless_page(self, page: int) -> list[nio.Event]:
        """Return one page of an inexhaustible room."""
        events: list[nio.Event] = []
        for index in range(self.endless_originals_per_page):
            original = f"$page{page}-{index}"
            events.append(parse(raw(original, f"message {page}-{index}", ts=1_000 + page)))
            events.extend(
                parse(
                    raw(
                        f"{original}-edit{edit}",
                        f"message {page}-{index} v{edit}",
                        ts=1_001 + page + edit,
                        replaces=original,
                    ),
                )
                for edit in range(self.endless_edits_per_page)
            )
        return events


def hydrator(
    store: PrincipalStore,
    client: FakeClient,
    *,
    self_sender: str = BOT,
    require_complete: bool = False,
    policy: HydrationPolicy = HydrationPolicy.PROMPT,
    **bounds: int,
) -> ConversationHydrator:
    """Return a hydrator wired to a fake homeserver.

    The bounds are shrunk far below either policy's real ceilings so a walk can
    reach one inside a test. The policy is passed separately for that reason:
    it names which caller this stands for, and the ordering that the durable
    marker is compared on is the policy's, not the shrunken numbers'.
    """
    return ConversationHydrator(
        store=store,
        runtime=SimpleNamespace(client=client),  # type: ignore[arg-type]
        self_sender=self_sender,
        require_complete=require_complete,
        policy=policy,
        **bounds,
    )


# What an export caller is, as the hydrator sees it: it needs the whole
# conversation and it walks under the widest policy there is. Named once
# because the two travel together. A strict caller left on the prompt policy
# would be satisfied by a prompt's own marker, which is the bug that made every
# warm thread unexportable.
EXPORT_CALLER: dict[str, Any] = {"require_complete": True, "policy": HydrationPolicy.EXPORT}


def edited_thread(answers: int, edits: int) -> FakeClient:
    """Return a thread of streamed answers, each ending at its newest edit."""
    relations: list[dict[str, Any]] = []
    for index in range(answers):
        ts = 1_000 + index * 100
        original = f"$answer{index}"
        relations.append(raw(original, f"answer {index}", ts=ts, thread_id="$root"))
        relations.extend(
            raw(f"{original}-edit{edit}", f"answer {index} v{edit}", ts=ts + 1 + edit, replaces=original)
            for edit in range(edits)
        )
    return FakeClient(events={"$root": raw("$root", "root", ts=500)}, relations={"$root": relations})


@dataclass
class HeldFirstWalk(FakeClient):
    """A homeserver that holds the first thread walk open until the test lets it go.

    Two hydrators walk one principal and nothing sequences them, so which of
    them installs last is a real degree of freedom rather than a scheduling
    accident. Holding the first walk at the server picks that order outright,
    which is the only way to state it without a timing guess.
    """

    started: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)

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
        """Yield stored relations, parking the first caller at the gate."""
        if not self.started.is_set():
            self.started.set()
            await self.release.wait()
        async for event in super().room_get_event_relations(
            room_id=room_id,
            event_id=event_id,
            rel_type=rel_type,
            direction=direction,
            recurse=recurse,
            minimum_recursion_depth=minimum_recursion_depth,
        ):
            yield event


async def admit_all(store: PrincipalStore, sources: Iterable[dict[str, Any]]) -> None:
    """Admit raw events as live traffic."""
    for source in sources:
        event = parse(source)
        await store.admit(
            _inbound_event(ROOM, event, EventKind.MESSAGE, EventClass.ACTIONABLE),
            projected_event(ROOM, event),
        )


def conversation_reader(store: PrincipalStore, client: FakeClient | None = None) -> ConversationReader:
    """Return a reader whose hydrator asks ``client``, or a homeserver that has nothing."""
    return ConversationReader(store=store, hydrator=hydrator(store, client or FakeClient()))


async def redact_current_edit(store: PrincipalStore, *, edited_body: str = "second") -> None:
    """Admit a message and one edit of it, then redact that edit, leaving the projection owing a refetch."""
    await admit_all(store, [raw("$m", "first"), raw("$e", edited_body, ts=2_000, replaces="$m")])
    deletion = parse(redaction("$r", "$e", ts=3_000))
    await store.admit(
        _inbound_event(ROOM, deletion, EventKind.REDACTION, EventClass.ACTIONABLE),
        projected_event(ROOM, deletion),
    )


async def bodies(store: PrincipalStore, thread_id: str | None = None) -> list[str]:
    """Return the visible bodies of one conversation."""
    page = await store.read_conversation(room_id=ROOM, thread_id=thread_id, limit=50)
    return [str(m.content["body"]) for m in page.messages]


async def refreshes(store: PrincipalStore, thread_id: str | None = None) -> tuple[RefreshRequest, ...]:
    """Return the refetch debts one conversation read reports, the way production learns them."""
    page = await store.read_conversation(room_id=ROOM, thread_id=thread_id, limit=50)
    return page.refresh_pending


async def revisions(store: PrincipalStore, thread_id: str | None = None) -> list[str]:
    """Return which revision each logical message is currently showing."""
    page = await store.read_conversation(room_id=ROOM, thread_id=thread_id, limit=50)
    return [m.revision_event_id for m in page.messages]


def stream_raw(
    event_id: str,
    body: str,
    status: str,
    *,
    sender: str = BOT,
    ts: int = 1_000,
    thread_id: str | None = None,
    replaces: str | None = None,
) -> dict[str, Any]:
    """Return one frame of a streamed answer, as the server would serve it.

    Edits go through the production envelope builder rather than a
    hand-written shape, so a change to where the stream status lives inside an
    edit breaks these tests instead of quietly making them test nothing.
    """
    if replaces is not None:
        content = build_edit_event_content(
            event_id=replaces,
            new_content={"msgtype": "m.text", "body": body},
            new_text=body,
            extra_content={STREAM_STATUS_KEY: status},
        )
    else:
        content = {"msgtype": "m.text", "body": body, STREAM_STATUS_KEY: status}
        if thread_id is not None:
            content["m.relates_to"] = {"rel_type": "m.thread", "event_id": thread_id}
    return {
        "event_id": event_id,
        "sender": sender,
        "origin_server_ts": ts,
        "type": "m.room.message",
        "content": content,
    }


class TestRevisionReduction:
    """Hydration must reach the same answer the live projection would."""

    async def test_the_original_wins_when_there_are_no_edits(self) -> None:
        """The original wins when there are no edits."""
        original = _projected_from_event(ROOM, parse(raw("$m", "first")), self_sender=BOT)
        assert original is not None

        revision = _reduce_current_revision(original, ())

        assert revision.event_id == "$m"
        assert revision.content["body"] == "first"

    async def test_the_newest_edit_wins(self) -> None:
        """The newest edit wins."""
        original = _projected_from_event(ROOM, parse(raw("$m", "first")), self_sender=BOT)
        assert original is not None
        relations = [
            _projected_from_event(ROOM, parse(raw("$e1", "second", ts=2_000, replaces="$m")), self_sender=BOT),
            _projected_from_event(ROOM, parse(raw("$e2", "third", ts=3_000, replaces="$m")), self_sender=BOT),
        ]

        revision = _reduce_current_revision(original, [r for r in relations if r is not None])

        assert revision.content["body"] == "third"

    async def test_an_edit_from_another_sender_is_ignored(self) -> None:
        """An edit from another sender is ignored."""
        original = _projected_from_event(ROOM, parse(raw("$m", "first")), self_sender=BOT)
        assert original is not None
        forged = _projected_from_event(
            ROOM,
            parse(raw("$e", "forged", sender=BOB, ts=9_000, replaces="$m")),
            self_sender=BOT,
        )
        assert forged is not None

        revision = _reduce_current_revision(original, [forged])

        assert revision.content["body"] == "first"

    @pytest.mark.parametrize("status", [STREAM_STATUS_PENDING, STREAM_STATUS_STREAMING])
    async def test_this_bots_progress_edit_converts_to_nothing(self, status: str) -> None:
        """The converter is where the two paths are made to agree."""
        source = parse(stream_raw("$p", "half an ans", status, ts=2_000, replaces="$answer"))

        assert _projected_from_event(ROOM, source, self_sender=BOT) is None

    @pytest.mark.parametrize(
        "status",
        [
            STREAM_STATUS_COMPLETED,
            STREAM_STATUS_CANCELLED,
            STREAM_STATUS_ERROR,
            STREAM_STATUS_INTERRUPTED,
        ],
    )
    async def test_this_bots_terminal_edit_still_converts(self, status: str) -> None:
        """Only an unfinished revision is transport; every ending is content."""
        source = parse(stream_raw("$t", "the whole answer", status, ts=2_000, replaces="$answer"))

        projected = _projected_from_event(ROOM, source, self_sender=BOT)

        assert projected is not None
        assert projected.replaces_event_id == "$answer"

    @pytest.mark.parametrize("status", [STREAM_STATUS_PENDING, STREAM_STATUS_STREAMING])
    async def test_someone_elses_progress_edit_still_converts(self, status: str) -> None:
        """Only this bot's own revisions are transport."""
        source = parse(stream_raw("$p", "half an ans", status, sender=ALICE, ts=2_000, replaces="$answer"))

        assert _projected_from_event(ROOM, source, self_sender=BOT) is not None

    @pytest.mark.parametrize(
        ("replacement_status", "fallback_status", "is_transport"),
        [
            (STREAM_STATUS_STREAMING, STREAM_STATUS_COMPLETED, True),
            (STREAM_STATUS_COMPLETED, STREAM_STATUS_STREAMING, False),
        ],
    )
    async def test_the_replacement_body_decides_not_the_fallback(
        self,
        replacement_status: str,
        fallback_status: str,
        is_transport: bool,
    ) -> None:
        """An edit says two things, and only one of them is the message.

        A Matrix edit carries its real content under ``m.new_content`` and a
        fallback copy at the top level for clients that do not resolve edits.
        The projection installs the replacement, so the replacement is what has
        to be classified; reading the fallback would let the two disagree and
        pick the wrong one.
        """
        source = stream_raw("$e", "half an ans", replacement_status, ts=2_000, replaces="$answer")
        source["content"][STREAM_STATUS_KEY] = fallback_status

        projected = _projected_from_event(ROOM, parse(source), self_sender=BOT)

        assert (projected is None) is is_transport

    async def test_this_bots_placeholder_still_converts(self) -> None:
        """A pending original is the message the answer will land on."""
        source = parse(stream_raw("$answer", "Thinking...", STREAM_STATUS_PENDING, ts=2_000))

        projected = _projected_from_event(ROOM, source, self_sender=BOT)

        assert projected is not None
        assert projected.replaces_event_id is None

    async def test_a_redacted_event_projects_as_its_own_deletion(self) -> None:
        """A stripped body is a deletion, and dropping it applies nothing.

        A thread walk never sees the ``m.room.redaction`` event -- a redaction
        carries no ``m.relates_to``, so it is in no relation tree -- and this
        shape is the only thing that says the message is gone. Reading it as a
        deletion of itself is what removes the body already in the projection
        instead of leaving it readable.
        """
        projected = _projected_from_event(ROOM, parse(raw("$m", "gone", redacted=True)), self_sender=BOT)

        assert projected is not None
        assert projected.redacts_event_id == "$m"

    async def test_a_redaction_projects_as_a_deletion_of_its_target(self) -> None:
        """The other shape a walk meets, carrying the same fact about another event."""
        projected = _projected_from_event(ROOM, parse(redaction("$r", "$m", ts=3_000)), self_sender=BOT)

        assert projected is not None
        assert projected.redacts_event_id == "$m"

    async def test_a_decrypted_redaction_deletes_nothing(self) -> None:
        """A redaction is never encrypted, so one read out of Megolm plaintext is a sender's claim, not a deletion."""
        event = parse(redaction("$r", "$m", ts=3_000))
        event.decrypted = True

        assert _projected_from_event(ROOM, event, self_sender=BOT) is None

    async def test_a_redacted_event_this_projection_never_held_deletes_nothing(self) -> None:
        """Only a message can be deleted from a projection, because only a message is in one.

        A redaction preserves its target's ``type``, so a stripped event whose
        type is not ``m.room.message`` is the remains of something this
        projection never stored -- a reaction, a state event. Reading that as a
        deletion of itself writes a durable tombstone naming an event no visible
        message ever had: it removes nothing, and every later walk of the room
        has to carry it.
        """
        source = {
            "event_id": "$reaction",
            "sender": ALICE,
            "origin_server_ts": 1_000,
            "type": "m.reaction",
            "content": {},
            "unsigned": {"redacted_because": {"type": "m.room.redaction", "sender": ALICE, "content": {}}},
        }

        assert _projected_from_event(ROOM, parse(source), self_sender=BOT) is None


class TestThreadHydration:
    """A thread is built from its root plus its whole relation tree."""

    async def test_a_thread_is_hydrated_once(self, alice: PrincipalStore) -> None:
        """A thread is hydrated once."""
        client = FakeClient(
            events={"$root": raw("$root", "root")},
            relations={
                "$root": [
                    raw("$reply", "reply", ts=2_000, thread_id="$root"),
                    raw("$edit", "reply edited", ts=3_000, replaces="$reply"),
                ],
            },
        )
        hydrate = hydrator(alice, client)

        await hydrate.ensure_hydrated(room_id=ROOM, thread_id="$root")
        await hydrate.ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert client.relation_calls == 1
        # The root carries no thread relation of its own, so reading the thread
        # has to merge it back in; a thread that starts at its first reply is
        # missing the message the whole thread is about.
        assert await bodies(alice, "$root") == ["root", "reply edited"]

    async def test_concurrent_readers_share_one_hydration(self, alice: PrincipalStore) -> None:
        """Concurrent readers share one hydration."""
        client = FakeClient(events={"$root": raw("$root", "root")}, relations={"$root": []})
        hydrate = hydrator(alice, client)

        await asyncio.gather(
            *(hydrate.ensure_hydrated(room_id=ROOM, thread_id="$root") for _ in range(5)),
        )

        assert client.relation_calls == 1

    async def test_a_reader_that_reaches_the_walk_late_does_not_walk_again(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A reader that arrives at the walk after another finished it does not walk again.

        The sibling above races five readers and so only catches this when the
        scheduler happens to cooperate. This one reproduces the losing ordering
        directly. ``ensure_hydrated`` checks the marker before it awaits, but it
        awaits twice more before starting the walk, and ``_shared`` can only join
        a task it can still see -- a finished one has already been dropped. So the
        last arrival reaches the walk itself, and the durable marker is what has
        to stop it.
        """
        client = FakeClient(events={"$root": raw("$root", "root")}, relations={"$root": []})
        hydrate = hydrator(alice, client)

        await hydrate.ensure_hydrated(room_id=ROOM, thread_id="$root")
        assert client.relation_calls == 1

        await hydrate._hydrate(room_id=ROOM, thread_id="$root")

        assert client.relation_calls == 1
        assert await bodies(alice, "$root") == ["root"]

    async def test_a_server_that_ignores_recurse_fails_the_read(
        self,
        alice: PrincipalStore,
    ) -> None:
        """No fallback: such a server silently returns only direct children.

        Omitting the depth is the only portable signal that ``recurse`` was not
        honored, because the number itself means different things on different
        servers.
        """
        client = FakeClient(
            events={"$root": raw("$root", "root")},
            relations={"$root": [raw("$reply", "reply", ts=2_000, thread_id="$root")]},
            reported_depth=None,
        )

        with pytest.raises(ConversationReadError, match="recursion depth"):
            await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert not await alice.conversation_is_hydrated(room_id=ROOM, thread_id="$root")

    async def test_an_empty_relation_page_is_not_a_failure(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A message with no relations reports no depth, and that is fine."""
        client = FakeClient(
            events={"$root": raw("$root", "root")},
            relations={"$root": []},
            reported_depth=None,
        )

        await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert await bodies(alice, "$root") == ["root"]

    async def test_a_failed_hydration_is_retried_not_cached(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A failed hydration is retried not cached."""
        client = FakeClient(events={}, relations={})

        with pytest.raises(ConversationReadError):
            await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id="$root")

        client.events["$root"] = raw("$root", "root")
        client.relations["$root"] = []
        await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert await bodies(alice, "$root") == ["root"]


class TestThreadHydrationBounds:
    """A thread's relation tree is walked as far as a prompt needs, and no further.

    The room walk's ceilings do not carry over mechanically, because a thread
    has no backwards pagination of its own. What carries over is the unit: the
    window counts logical messages, and the event ceiling counts raw relation
    events, which in this product differ by an order of magnitude because a
    streamed answer is one message and a long run of ``m.replace`` edits.
    """

    async def test_the_window_counts_messages_a_prompt_can_read_not_events(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Edits revise a message; they do not fill the window with new ones.

        The room walk learned this the hard way and the thread walk never got
        the same treatment. A thread of streamed answers has far more relations
        than messages, so a bound counted in events would call a handful of
        answers a full prompt window and hydrate almost nothing.
        """
        client = FakeClient(events={"$root": raw("$root", "root")}, endless_relations=True, endless_relation_edits=19)

        await hydrator(
            alice,
            client,
            prompt_window_messages=5,
            max_fetched_events=2_000,
        ).ensure_hydrated(room_id=ROOM, thread_id="$root")

        page = await alice.read_conversation(room_id=ROOM, thread_id="$root", limit=100)
        # The root over and above the window: a thread that starts at its first
        # reply is missing the message the whole thread is about.
        assert len(page.messages) == 6

    async def test_a_message_inside_the_window_keeps_its_whole_edit_tail(
        self,
        alice: PrincipalStore,
    ) -> None:
        """The one thing truncation must never do is split a message from its edits.

        A message installed without its newest edit is shown at a stale
        revision, which is wrong text rather than less history, and no reader
        can tell. The walk may therefore only stop where the relation stream has
        just finished delivering a message -- which, newest first, is the moment
        an original arrives, because every edit of it is newer and already read.
        """
        client = edited_thread(answers=4, edits=3)

        await hydrator(alice, client, prompt_window_messages=2).ensure_hydrated(room_id=ROOM, thread_id="$root")

        # The two newest answers, each at its newest revision, and the root.
        assert await bodies(alice, "$root") == ["root", "answer 2 v2", "answer 3 v2"]
        assert await revisions(alice, "$root") == ["$root", "$answer2-edit2", "$answer3-edit2"]

    @pytest.mark.parametrize(
        ("bounds", "edit_ts", "relation_calls"),
        [
            ({"prompt_window_messages": 2}, 600, 2),
            ({"max_fetched_events": 3}, 600, 2),
            ({"prompt_window_messages": 2}, 5_000, 1),
        ],
    )
    async def test_the_root_keeps_its_newest_edit_when_the_walk_stops_short(
        self,
        alice: PrincipalStore,
        bounds: dict[str, int],
        edit_ts: int,
        relation_calls: int,
    ) -> None:
        """The root is kept outside the window, and so is its edit.

        An edit made early in a long thread sorts behind every newer reply, so
        a walk that stops at a bound never reached it, and the root was shown
        at its original text as if it had never been edited. An edit the walk
        already read costs no further request.
        """
        client = edited_thread(answers=4, edits=1)
        client.relations["$root"].append(raw("$root-edit", "root edited", ts=edit_ts, replaces="$root"))

        await hydrator(alice, client, **bounds).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert (await bodies(alice, "$root"))[0] == "root edited"
        assert (await revisions(alice, "$root"))[0] == "$root-edit"
        assert client.relation_calls == relation_calls

    @pytest.mark.parametrize(
        ("ceiling", "expected"),
        [(3, f"root\n\n{UNREADABLE_EDIT_NOTICE}"), (4, "root edited")],
        ids=["edits_past_ceiling", "edit_before_ceiling"],
    )
    async def test_others_edits_filling_the_root_edit_fetch_do_not_pass_the_root_off_as_unedited(
        self,
        alice: PrincipalStore,
        ceiling: int,
        expected: str,
    ) -> None:
        """A root-edit fetch stopped before any of the sender's edits cannot vouch for the root.

        Edits arrive newest first, so enough edits of the root by someone else
        end the edits-only fetch before the sender's own. Installing the root
        as though it had never been edited would let any room member roll it
        back. An edit by the sender found before the ceiling needs no notice.
        """
        client = edited_thread(answers=4, edits=1)
        client.relations["$root"].append(raw("$root-edit", "root edited", ts=600, replaces="$root"))
        client.relations["$root"].extend(
            raw(f"$forged{index}", "forged", sender=BOB, ts=700 + index, replaces="$root") for index in range(3)
        )

        await hydrator(alice, client, max_fetched_events=ceiling).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert (await bodies(alice, "$root"))[0] == expected
        assert client.relation_calls == 2

    async def test_the_event_ceiling_stops_a_thread_the_window_never_would(
        self,
        alice: PrincipalStore,
    ) -> None:
        """One pathological thread must not walk its whole relation tree.

        This is the bound the thread walk was missing entirely: every relation
        was accumulated into one list and written in one projection
        transaction, so a first strict read paid for the whole tree before it
        returned anything.

        Reaching the ceiling still marks the thread hydrated: the marker records
        that the one-time walk ran, not that it filled. Withholding it would
        re-run the whole truncated walk on every read of that thread, which is
        far worse than a prompt with less history than its maximum. This is the
        room walk's recorded trade and it transfers.
        """
        client = FakeClient(events={"$root": raw("$root", "root")}, endless_relations=True, endless_relation_edits=19)

        await hydrator(
            alice,
            client,
            prompt_window_messages=50,
            max_fetched_events=200,
        ).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert client.relation_events == 200
        page = await alice.read_conversation(room_id=ROOM, thread_id="$root", limit=100)
        assert len(page.messages) < 50
        assert await alice.conversation_is_hydrated(room_id=ROOM, thread_id="$root")

    async def test_a_bounded_thread_is_hydrated_but_not_complete(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Being hydrated and being whole are different facts, and both are recorded.

        A reader whose correctness is completeness rather than recency -- an
        export, not a prompt -- cannot tell a windowed thread from a short one
        by looking at the projection, so the walk records why it stopped
        instead of leaving it to be inferred.
        """
        client = edited_thread(answers=4, edits=1)

        await hydrator(alice, client, prompt_window_messages=2).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert await alice.conversation_is_hydrated(room_id=ROOM, thread_id="$root")
        assert not await alice.conversation_is_complete(room_id=ROOM, thread_id="$root")

    async def test_a_thread_the_walk_read_to_the_end_is_complete(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Running out of relations is completeness, and it is recorded as such: a whole thread is not a suffix."""
        client = edited_thread(answers=4, edits=1)

        await hydrator(alice, client, prompt_window_messages=50).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert await alice.conversation_is_complete(room_id=ROOM, thread_id="$root")
        assert not (await alice.read_conversation(room_id=ROOM, thread_id="$root", limit=1)).hydration_truncated

    async def test_a_truncated_walk_is_the_only_thing_that_proves_a_page_is_a_suffix(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A prompt must reject a windowed thread without rejecting a new room.

        These are the two halves a prompt has to tell apart, and the negation
        of `conversation_is_complete` conflates them: a conversation nothing
        ever walked is not complete, but nothing is missing from it either.
        Reporting it truncated would mark every brand-new room's first turn as
        partial history, so the question is asked the other way round.
        """
        client = edited_thread(answers=4, edits=1)

        assert not (await alice.read_conversation(room_id=ROOM, thread_id="$root", limit=1)).hydration_truncated

        await hydrator(alice, client, prompt_window_messages=2).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert (await alice.read_conversation(room_id=ROOM, thread_id="$root", limit=1)).hydration_truncated


class TestCompletenessRequirement:
    """Who a hydration marker is good enough for.

    One projection serves both kinds of caller, on purpose and under the same
    principal, so the marker a bounded walk leaves is read by a caller that can
    use a suffix and by one that cannot. The bounds a strict caller is built
    with are worth nothing if the short-circuit hands it someone else's walk.
    """

    async def test_a_prompt_keeps_its_warm_marker_and_never_rewalks(
        self,
        alice: PrincipalStore,
    ) -> None:
        """The short-circuit is why startup prewarm could be deleted; it stays cheap.

        A prompt read of a thread whose walk stopped at the window must cost
        nothing at all. Making every warm read re-walk would trade the export
        defect for a far worse one, on the hot path rather than a batch job.
        """
        client = edited_thread(answers=4, edits=1)
        await hydrator(alice, client, prompt_window_messages=2).ensure_hydrated(room_id=ROOM, thread_id="$root")
        assert (await alice.read_conversation(room_id=ROOM, thread_id="$root", limit=1)).hydration_truncated
        walked = client.relation_calls

        await hydrator(alice, client, prompt_window_messages=2).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert client.relation_calls == walked

    async def test_a_strict_caller_walks_past_a_marker_left_by_a_bounded_walk(
        self,
        alice: PrincipalStore,
    ) -> None:
        """The defect itself, at the seam that owns it.

        The prompt path gets to every thread first, so a strict caller that
        accepted its marker would never once use the larger bounds it was
        built with.
        """
        client = edited_thread(answers=4, edits=1)
        await hydrator(alice, client, prompt_window_messages=2).ensure_hydrated(room_id=ROOM, thread_id="$root")

        await hydrator(
            alice,
            client,
            prompt_window_messages=50,
            **EXPORT_CALLER,
        ).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert await alice.conversation_is_complete(room_id=ROOM, thread_id="$root")
        assert await bodies(alice, "$root") == [
            "root",
            "answer 0 v0",
            "answer 1 v0",
            "answer 2 v0",
            "answer 3 v0",
        ]

    async def test_a_strict_caller_retries_room_recovery_past_a_prompt_ceiling(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A wider caller must spend its room budget before refusing a thread.

        A skipped sync interval is room-wide, so a complete relation walk cannot
        certify an export while that interval remains truncated. The
        prompt caller may legitimately stop its repair at a small bound, but an
        exporter has a larger bound precisely so it can finish that same walk.
        """
        client = FakeClient(
            events={"$root": raw("$root", "root", ts=1_000)},
            relations={"$root": [raw("$reply", "reply", ts=2_000, thread_id="$root")]},
            pages=[
                ([raw("$reply", "reply", ts=2_000, thread_id="$root")], "older"),
                ([raw("$root", "root", ts=1_000)], None),
            ],
        )
        await record_room_history_recovery(alice, ROOM)
        await hydrator(alice, client, max_requests=1).ensure_hydrated(room_id=ROOM, thread_id="$root")
        recovery = await alice.room_history_recovery(ROOM)
        assert recovery is not None
        assert recovery.state is HistoryRecoveryState.TRUNCATED
        assert not await alice.conversation_is_complete(room_id=ROOM, thread_id="$root")
        relation_calls = client.relation_calls
        client.history_pages = 0

        await hydrator(alice, client, max_requests=3, **EXPORT_CALLER).ensure_hydrated(
            room_id=ROOM,
            thread_id="$root",
        )

        assert await alice.room_history_recovery(ROOM) is None
        assert await alice.conversation_is_complete(room_id=ROOM, thread_id="$root")
        assert client.history_pages == 2
        assert client.relation_calls == relation_calls

    async def test_a_thread_proves_itself_once_per_truncated_gap(self, alice: PrincipalStore) -> None:
        """A complete walk before a gap cannot certify a bounded walk after it, or vice versa."""
        client = edited_thread(answers=4, edits=1)
        client.endless_history = True
        await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id="$root")
        for window, truncated in ((2, True), (50, False)):
            await record_room_history_recovery(alice, ROOM)
            await hydrator(alice, client, max_requests=1).ensure_hydrated(room_id=ROOM, thread_id=None)
            assert (await alice.read_conversation(room_id=ROOM, thread_id="$root", limit=1)).hydration_truncated
            walked = client.relation_calls
            await hydrator(alice, client, prompt_window_messages=window).ensure_hydrated(
                room_id=ROOM,
                thread_id="$root",
            )
            assert client.relation_calls > walked
            assert (
                await alice.read_conversation(room_id=ROOM, thread_id="$root", limit=1)
            ).hydration_truncated is truncated
            assert not await alice.conversation_is_complete(room_id=ROOM, thread_id="$root")
            walked = client.relation_calls
            await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id="$root")
            assert client.relation_calls == walked

    async def test_a_wider_walk_cannot_certify_a_page_read_before_it_finished(
        self,
        alice: PrincipalStore,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Do not count participants from a partial snapshot using the next snapshot's marker."""
        client = edited_thread(answers=4, edits=1)
        client.endless_history = True
        await record_room_history_recovery(alice, ROOM)
        await hydrator(alice, client, max_requests=1).ensure_hydrated(room_id=ROOM, thread_id=None)
        await hydrator(alice, client, prompt_window_messages=2).ensure_hydrated(room_id=ROOM, thread_id="$root")
        reader = conversation_reader(alice, client)
        read = ConversationReader.read_strict

        async def read_then_finish_walk(
            self: ConversationReader,
            *,
            room_id: str,
            thread_id: str,
            limit: int,
        ) -> ConversationPage:
            page = await read(self, room_id=room_id, thread_id=thread_id, limit=limit)
            await self.hydrator.rewalk(room_id=room_id, thread_id=thread_id, unreadable_is_missing=False)
            return page

        monkeypatch.setattr(ConversationReader, "read_strict", read_then_finish_walk)
        history = await complete_thread_history(reader, ROOM, "$root", allow_truncated_room_recovery=True)
        assert not history.is_full_history
        assert not (await alice.read_conversation(room_id=ROOM, thread_id="$root", limit=1)).hydration_truncated

    async def test_a_walk_started_before_a_gap_cannot_certify_a_later_partial_thread(
        self,
        alice: PrincipalStore,
    ) -> None:
        """The older walk finishes last but cannot lend its completeness to the newer one."""
        client = HeldFirstWalk(events={"$root": raw("$root", "root", ts=500)})
        pending = asyncio.create_task(hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id="$root"))
        await client.started.wait()
        try:
            await record_room_history_recovery(alice, ROOM)
            newer = edited_thread(answers=4, edits=1)
            newer.endless_history = True
            await hydrator(alice, newer, max_requests=1).ensure_hydrated(room_id=ROOM, thread_id=None)
            await hydrator(alice, newer, prompt_window_messages=2).ensure_hydrated(room_id=ROOM, thread_id="$root")
        finally:
            client.release.set()
            await pending
        assert (await alice.read_conversation(room_id=ROOM, thread_id="$root", limit=1)).hydration_truncated
        assert client.relation_calls == 1

    async def test_a_new_gap_does_not_inherit_an_older_recovery_policy(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A new recovery revision owes its own wider attempt.

        Conversation coverage retains the widest walk for a membership, but a
        later skipped interval is a new obligation. An export attempt against
        the older gap must not make the new gap look as if export already spent
        its allowance.
        """
        client = FakeClient(
            events={"$root": raw("$root", "root", ts=1_000)},
            relations={"$root": [raw("$reply", "reply", ts=2_000, thread_id="$root")]},
            pages=[
                ([raw("$reply", "reply", ts=2_000, thread_id="$root")], "older"),
                ([raw("$root", "root", ts=1_000)], None),
            ],
        )
        await record_room_history_recovery(alice, ROOM)
        await hydrator(alice, client, max_requests=1, **EXPORT_CALLER).ensure_hydrated(
            room_id=ROOM,
            thread_id="$root",
        )
        client.history_pages = 0

        await hydrator(alice, client, max_requests=1, **EXPORT_CALLER).ensure_hydrated(
            room_id=ROOM,
            thread_id="$root",
        )
        assert client.history_pages == 0

        await record_room_history_recovery(alice, ROOM)
        await hydrator(alice, client, max_requests=1).ensure_hydrated(room_id=ROOM, thread_id="$root")
        recovery = await alice.room_history_recovery(ROOM)
        assert recovery is not None
        assert recovery.state is HistoryRecoveryState.TRUNCATED
        client.history_pages = 0

        await hydrator(alice, client, max_requests=3, **EXPORT_CALLER).ensure_hydrated(
            room_id=ROOM,
            thread_id="$root",
        )

        assert await alice.room_history_recovery(ROOM) is None
        assert await alice.conversation_is_complete(room_id=ROOM, thread_id="$root")
        assert client.history_pages == 2

    async def test_a_truncated_gap_is_not_walked_again_under_the_policy_that_truncated_it(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A strict caller pays for a truncated gap once per policy, not on every read."""
        client = FakeClient(
            events={"$root": raw("$root", "root", ts=1_000)},
            relations={"$root": [raw("$reply", "reply", ts=2_000, thread_id="$root")]},
            endless_history=True,
        )
        await record_room_history_recovery(alice, ROOM)
        export = hydrator(alice, client, max_requests=1, **EXPORT_CALLER)

        await export.ensure_hydrated(room_id=ROOM, thread_id="$root")
        await export.ensure_hydrated(room_id=ROOM, thread_id="$root")

        recovery = await alice.room_history_recovery(ROOM)
        assert recovery is not None
        assert recovery.state is HistoryRecoveryState.TRUNCATED
        assert client.history_pages == 1

    async def test_a_strict_caller_accepts_a_walk_that_already_reached_the_end(
        self,
        alice: PrincipalStore,
    ) -> None:
        """The mirror: completeness is satisfiable, not a standing order to re-walk.

        Without this the fix above would also pass if a strict caller simply
        walked on every read, which is the mistake this shape is most likely to
        make.
        """
        client = edited_thread(answers=4, edits=1)
        strict = hydrator(alice, client, prompt_window_messages=50, **EXPORT_CALLER)
        await strict.ensure_hydrated(room_id=ROOM, thread_id="$root")
        walked = client.relation_calls

        await strict.ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert client.relation_calls == walked

    async def test_a_strict_caller_owes_the_deeper_walk_only_once(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A thread past even the strict caller's own bounds must not be re-walked.

        The deeper walk answers the question once. Repeating it would re-read
        the same ceiling for the same marker, and the epoch-retry budget would
        turn one unexportable thread into three full walks of it. The record
        stays honestly truncated, which is what lets the caller refuse.

        Once means once across calls and not merely within one, which is where
        this has to be measured: a strict caller builds a fresh hydrator every
        time it runs, so a requirement discharged in a local variable is
        discharged for nobody. Asked twice here for exactly that reason. At the
        real export allowance the repeat is millions of fetched events, paid on
        every read of a thread that will never satisfy it.
        """
        client = edited_thread(answers=4, edits=1)
        strict = hydrator(alice, client, prompt_window_messages=2, **EXPORT_CALLER)

        await strict.ensure_hydrated(room_id=ROOM, thread_id="$root")

        # The truncated walk, then the root's own edits it stopped short of.
        assert client.relation_calls == 2
        assert await alice.conversation_is_hydrated(room_id=ROOM, thread_id="$root")
        assert not await alice.conversation_is_complete(room_id=ROOM, thread_id="$root")

        await hydrator(alice, client, prompt_window_messages=2, **EXPORT_CALLER).ensure_hydrated(
            room_id=ROOM,
            thread_id="$root",
        )

        assert client.relation_calls == 2
        # Still refused, which is the other half: not re-walking must not
        # become quietly calling a truncated thread whole.
        assert not await alice.conversation_is_complete(room_id=ROOM, thread_id="$root")
        assert (await alice.read_conversation(room_id=ROOM, thread_id="$root", limit=1)).hydration_truncated

    async def test_a_narrower_walk_finishing_last_does_not_unsay_a_wider_one(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Coverage only grows inside a membership, whatever order the walks land in.

        The two callers own separate hydrators over one durable principal --
        that sharing is the whole reason a warm export costs no Matrix calls --
        and nothing sequences them, deliberately, because a lock between them
        would put a stall on every warm prompt read. So the narrower walk can
        finish last, and its install used to overwrite the wider walk's marker
        with its own smaller answer while every message that walk installed was
        still projected: the rows were right and the marker lied about them.
        Whoever read it next either failed a thread it was holding whole or
        paid for the whole larger walk again.
        """
        thread = edited_thread(answers=5, edits=1)
        client = HeldFirstWalk(events=thread.events, relations=thread.relations)
        prompt = hydrator(alice, client, prompt_window_messages=2)
        export = hydrator(alice, client, prompt_window_messages=50, **EXPORT_CALLER)

        bounded = asyncio.create_task(prompt.ensure_hydrated(room_id=ROOM, thread_id="$root"))
        await client.started.wait()
        await export.ensure_hydrated(room_id=ROOM, thread_id="$root")
        assert await alice.conversation_is_complete(room_id=ROOM, thread_id="$root")

        client.release.set()
        await bounded

        assert await bodies(alice, "$root") == [
            "root",
            "answer 0 v0",
            "answer 1 v0",
            "answer 2 v0",
            "answer 3 v0",
            "answer 4 v0",
        ]
        assert await alice.conversation_is_complete(room_id=ROOM, thread_id="$root")
        assert not (await alice.read_conversation(room_id=ROOM, thread_id="$root", limit=1)).hydration_truncated

    async def test_a_narrower_walk_finishing_last_does_not_unspend_a_wider_bound(
        self,
        alice: PrincipalStore,
    ) -> None:
        """The same race, for the other thing the marker remembers.

        When the wider walk also stops short there is no completeness for the
        narrower one to overwrite, and what it would take back instead is the
        record of which bound has been spent here. The next caller at the wider
        bound would then pay for the identical walk again -- the permanent
        re-walk this record exists to prevent, arrived at through the race
        rather than through a second call.
        """
        thread = edited_thread(answers=5, edits=1)
        client = HeldFirstWalk(events=thread.events, relations=thread.relations)
        prompt = hydrator(alice, client, prompt_window_messages=2)
        export = hydrator(alice, client, prompt_window_messages=3, **EXPORT_CALLER)

        bounded = asyncio.create_task(prompt.ensure_hydrated(room_id=ROOM, thread_id="$root"))
        await client.started.wait()
        await export.ensure_hydrated(room_id=ROOM, thread_id="$root")
        client.release.set()
        await bounded
        walked = client.relation_calls

        await hydrator(alice, client, prompt_window_messages=3, **EXPORT_CALLER).ensure_hydrated(
            room_id=ROOM,
            thread_id="$root",
        )

        assert client.relation_calls == walked
        # Neither walk reached the start, so the thread is still honestly
        # short and a strict caller still refuses it.
        assert not await alice.conversation_is_complete(room_id=ROOM, thread_id="$root")


class TestRoomHydration:
    """Room history is walked once, and exhaustion is not a failure."""

    async def test_history_populates_the_conversation(self, alice: PrincipalStore) -> None:
        """History populates the conversation."""
        client = FakeClient(history=[raw("$b", "second", ts=2_000), raw("$a", "first", ts=1_000)])

        await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id=None)

        assert await bodies(alice) == ["first", "second"]

    async def test_an_empty_chunk_without_an_end_token_is_exhaustion(
        self,
        alice: PrincipalStore,
    ) -> None:
        """An empty chunk without an end token is exhaustion.

        This shape used to be read as failure and left rooms unready.
        """
        client = FakeClient(pages=[([raw("$a", "first")], "t1"), ([], None)])

        await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id=None)

        assert client.history_pages == 2
        assert await alice.conversation_is_complete(room_id=ROOM, thread_id=None)
        assert await bodies(alice) == ["first"]

    async def test_hydration_stops_once_the_prompt_window_is_full(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Hydration promises the prompt window, not a mirror of the room.

        A long-lived room has more history than any startup walk should read.
        Stopping once the window is full is the contract being met, not a
        shortfall: a caller needing older history paginates Matrix directly.
        """
        client = FakeClient(endless_history=True, endless_originals_per_page=_MESSAGES_PAGE_LIMIT)

        await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id=None)

        assert client.history_pages == HYDRATED_PROMPT_WINDOW_MESSAGES // _MESSAGES_PAGE_LIMIT
        assert await alice.conversation_is_hydrated(room_id=ROOM, thread_id=None)

    async def test_the_window_counts_messages_a_prompt_can_read_not_events(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Edits revise a message; they do not fill the window with new ones.

        MindRoom streams by editing, so the ratio of Matrix events to logical
        messages in its own rooms is an order of magnitude, not a rounding
        error. A walk that stopped after a fixed number of pages would call a
        handful of messages a full prompt window and hydrate almost nothing.
        """
        client = FakeClient(
            endless_history=True,
            endless_originals_per_page=1,
            endless_edits_per_page=_MESSAGES_PAGE_LIMIT - 1,
        )
        window = 5

        await hydrator(alice, client, prompt_window_messages=window).ensure_hydrated(room_id=ROOM, thread_id=None)

        assert client.history_pages == window
        page = await alice.read_conversation(room_id=ROOM, thread_id=None, limit=window * 2)
        assert len(page.messages) == window

    async def test_the_window_is_not_spent_on_deletions_either(self, alice: PrincipalStore) -> None:
        """A redaction removes a message from the window; it does not fill a slot in it.

        Redactions project now, which is what applies a deletion the walk finds
        -- and a projection is not automatically a message. Counting one would
        make every deleted message in a room's recent history cost a live one
        out of the prompt, silently, and a room whose tip is a burst of cleanup
        would hydrate almost nothing.
        """
        window = 3
        client = FakeClient(
            pages=[
                ([redaction("$r1", "$gone1", ts=9_000), redaction("$r2", "$gone2", ts=8_900), raw("$c", "c")], "t1"),
                ([raw("$b", "b")], "t2"),
                ([raw("$a", "a")], "t3"),
                ([], None),
            ],
        )

        await hydrator(alice, client, prompt_window_messages=window).ensure_hydrated(room_id=ROOM, thread_id=None)

        assert client.history_pages == window
        page = await alice.read_conversation(room_id=ROOM, thread_id=None, limit=window * 2)
        assert len(page.messages) == window

    async def test_a_room_of_nothing_but_edits_still_stops(self, alice: PrincipalStore) -> None:
        """The window is what hydration aims for, not what it will spend."""
        client = FakeClient(
            endless_history=True,
            endless_originals_per_page=1,
            endless_edits_per_page=_MESSAGES_PAGE_LIMIT - 1,
        )

        await hydrator(
            alice,
            client,
            prompt_window_messages=1_000,
            max_fetched_events=_MESSAGES_PAGE_LIMIT * 3,
        ).ensure_hydrated(room_id=ROOM, thread_id=None)

        assert client.history_pages == 3
        assert await alice.conversation_is_hydrated(room_id=ROOM, thread_id=None)

    async def test_an_empty_page_with_a_continuation_is_not_exhaustion(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A filtered page can be empty and still have history behind it.

        Only the missing continuation token means the server has run out.
        Treating an empty chunk as exhaustion stops the walk one page early and
        then records the short result as a hydrated conversation.
        """
        client = FakeClient(pages=[([], "more"), ([raw("$older", "older")], None)])

        await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id=None)

        assert client.history_pages == 2
        assert await bodies(alice) == ["older"]

    async def test_a_repeated_token_fails_without_marking_the_room_hydrated(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Neither supported server signals exhaustion by repeating the token.

        Tuwunel derives `end` from the last event returned and omits it for an
        empty page; Synapse omits it explicitly. So a repeated token is a
        stall. Completing on it would install a hydration marker, and hydration
        runs once per membership, so one transient stall would become permanent
        truncation. Failing leaves the conversation unhydrated, which a later
        read can still repair.
        """
        client = FakeClient(pages=[([], "same"), ([], "same")], repeat_last=True)

        with pytest.raises(ConversationReadError):
            await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id=None)

        assert not await alice.conversation_is_hydrated(room_id=ROOM, thread_id=None)

    @pytest.mark.parametrize(
        ("bounds", "originals_per_page", "logged"),
        [
            ({"max_requests": 2}, 1, True),
            ({"max_fetched_events": 3}, 2, True),
            ({"prompt_window_messages": 1}, 1, False),
        ],
        ids=["request-ceiling", "partial-page", "window-met"],
    )
    async def test_a_walk_cut_short_by_its_cost_bounds_says_so(
        self,
        alice: PrincipalStore,
        bounds: dict[str, int],
        originals_per_page: int,
        *,
        logged: bool,
    ) -> None:
        """A room walk that stops at a ceiling is logged; one that fills its prompt window is not."""
        client = FakeClient(endless_history=True, endless_originals_per_page=originals_per_page)

        with capture_logs() as logs:
            await hydrator(alice, client, **bounds).ensure_hydrated(room_id=ROOM, thread_id=None)

        ceilings = [log for log in logs if log["event"] == "conversation_hydration_ceiling_reached"]
        assert len(ceilings) == int(logged)

    async def test_a_last_page_cut_at_the_event_ceiling_is_not_the_start_of_the_room(
        self,
        alice: PrincipalStore,
    ) -> None:
        """The events a cut page left behind are history the walk skipped, even on the room's last page."""
        client = FakeClient(pages=[([raw("$newer", "newer", ts=2_000), raw("$older", "older", ts=1_000)], None)])

        await hydrator(alice, client, max_fetched_events=1).ensure_hydrated(room_id=ROOM, thread_id=None)

        assert await alice.conversation_is_hydrated(room_id=ROOM, thread_id=None)
        assert not await alice.conversation_is_complete(room_id=ROOM, thread_id=None)

    async def test_the_request_ceiling_is_not_the_event_ceiling(self, alice: PrincipalStore) -> None:
        """One event per page must not be mistaken for a full event budget.

        Deriving the request bound from the event bound made a sparse room stop
        after two pages while reporting that it had read the whole event
        allowance.
        """
        client = FakeClient(endless_history=True, endless_originals_per_page=1)

        await hydrator(alice, client, max_fetched_events=200, max_requests=5).ensure_hydrated(
            room_id=ROOM,
            thread_id=None,
        )

        assert client.history_pages == 5

    async def test_hydration_does_not_create_pending_work(self, alice: PrincipalStore) -> None:
        """Hydration does not create pending work."""
        client = FakeClient(history=[raw("$a", "first")])

        await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id=None)

        assert await alice.pending() == ()


class TestStreamingProgressIsTransport:
    """A cold read must reach the conversation the live path would have kept.

    Hydration fetches the whole relation tree, so a rule applied only to live
    admission would be undone by the first cold read of the room: every
    progress edit the live path declined would come back from the server and
    reduce. The two paths therefore share one predicate, and these pin the
    hydration half of it.

    Unlike live admission, hydration does not filter by ``msgtype`` anywhere,
    so a progress edit really does arrive here whether it was sent as
    ``m.text`` or ``m.notice``. This is the path where the rule pays for
    itself.
    """

    @staticmethod
    def _streamed_answer(status: str | None, *, thread_id: str | None = "$root") -> list[dict[str, Any]]:
        """Return a placeholder, five progress edits, and an optional ending."""
        frames = [stream_raw("$answer", "Thinking...", STREAM_STATUS_PENDING, ts=2_000, thread_id=thread_id)]
        frames.extend(
            stream_raw(
                f"$progress{index}",
                f"partial {index}",
                STREAM_STATUS_STREAMING,
                ts=2_000 + index,
                replaces="$answer",
            )
            for index in range(1, 6)
        )
        if status is not None:
            frames.append(
                stream_raw("$terminal", "the whole answer", status, ts=2_100, replaces="$answer"),
            )
        return frames

    def _thread_client(self, status: str | None) -> FakeClient:
        return FakeClient(
            events={"$root": raw("$root", "the question")},
            relations={"$root": self._streamed_answer(status)},
        )

    @pytest.mark.parametrize("status", [STREAM_STATUS_PENDING, STREAM_STATUS_STREAMING])
    async def test_a_refetched_progress_edit_is_not_reinstalled(
        self,
        alice: PrincipalStore,
        status: str,
    ) -> None:
        """The one revision this bot never wrote down must not come back."""
        client = FakeClient(
            events={"$root": raw("$root", "the question")},
            relations={
                "$root": [
                    stream_raw("$answer", "Thinking...", STREAM_STATUS_PENDING, ts=2_000, thread_id="$root"),
                    stream_raw("$progress", "half an ans", status, ts=2_001, replaces="$answer"),
                ],
            },
        )

        await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert await bodies(alice, "$root") == ["the question", "Thinking..."]
        assert await revisions(alice, "$root") == ["$root", "$answer"]

    @pytest.mark.parametrize(
        "status",
        [
            STREAM_STATUS_COMPLETED,
            STREAM_STATUS_CANCELLED,
            STREAM_STATUS_ERROR,
            STREAM_STATUS_INTERRUPTED,
        ],
    )
    async def test_a_refetched_terminal_revision_is_installed(
        self,
        alice: PrincipalStore,
        status: str,
    ) -> None:
        """Every terminal ending is content, and a cold read must show it."""
        await hydrator(alice, self._thread_client(status)).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert await bodies(alice, "$root") == ["the question", "the whole answer"]
        assert await revisions(alice, "$root") == ["$root", "$terminal"]
        page = await alice.read_conversation(room_id=ROOM, thread_id="$root", limit=50)
        assert page.messages[1].content[STREAM_STATUS_KEY] == status

    async def test_a_cold_read_after_a_crash_mid_stream_shows_the_placeholder(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Nothing intermediate was durable, so nothing intermediate comes back.

        This is the ordering the whole rule has to survive: the process died
        between the last progress edit and the terminal one, so the server
        holds five progress edits and no ending. Reducing them would show the
        user a half-written answer as if it were finished.
        """
        await hydrator(alice, self._thread_client(None)).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert await bodies(alice, "$root") == ["the question", "Thinking..."]
        assert await revisions(alice, "$root") == ["$root", "$answer"]

    async def test_a_room_walk_skips_progress_edits_too(self, alice: PrincipalStore) -> None:
        """The room walk and the thread walk must agree.

        They are different fetches — ``/messages`` against a room, relations
        against a root — and only the shared converter makes them reach the
        same conversation.
        """
        client = FakeClient(history=list(reversed(self._streamed_answer(None, thread_id=None))))

        await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id=None)

        assert await bodies(alice) == ["Thinking..."]
        assert await revisions(alice) == ["$answer"]

    @pytest.mark.parametrize("status", [STREAM_STATUS_PENDING, STREAM_STATUS_STREAMING])
    async def test_a_refetched_user_edit_claiming_a_transport_status_reduces(
        self,
        alice: PrincipalStore,
        status: str,
    ) -> None:
        """A stream status in someone else's edit is a claim, not a permission."""
        client = FakeClient(
            events={"$root": raw("$root", "the question")},
            relations={
                "$root": [
                    raw("$ask", "frist follow-up", ts=2_000, thread_id="$root"),
                    stream_raw("$fix", "first follow-up", status, sender=ALICE, ts=2_001, replaces="$ask"),
                ],
            },
        )

        await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert await bodies(alice, "$root") == ["the question", "first follow-up"]
        assert await revisions(alice, "$root") == ["$root", "$fix"]

    @pytest.mark.parametrize("status", [STREAM_STATUS_PENDING, STREAM_STATUS_STREAMING])
    async def test_a_point_refetch_ignores_this_bots_progress_edits(
        self,
        alice: PrincipalStore,
        status: str,
    ) -> None:
        """The one exceptional repair reduces by the same rule as everything else.

        Redacting the visible revision sends the hydrator back to the server
        for whatever is left. If progress edits counted there, the repair would
        install a body the projection had spent the whole stream refusing.
        """
        answer = stream_raw("$answer", "Thinking...", STREAM_STATUS_PENDING, ts=2_000)
        terminal = stream_raw("$terminal", "the whole answer", STREAM_STATUS_COMPLETED, ts=2_100, replaces="$answer")
        progress = stream_raw("$late", "half an ans", status, ts=2_200, replaces="$answer")
        await admit_all(alice, (answer, terminal))
        deletion = parse(redaction("$redact", "$terminal", ts=2_300, sender=BOT))
        await alice.admit(
            _inbound_event(ROOM, deletion, EventKind.REDACTION, EventClass.ACTIONABLE),
            projected_event(ROOM, deletion),
        )
        client = FakeClient(events={"$answer": answer}, relations={"$answer": [progress]})

        page = await alice.read_conversation(room_id=ROOM, thread_id=None, limit=50)
        await hydrator(alice, client).resolve_refreshes(page.refresh_pending)

        assert await bodies(alice) == ["Thinking..."]
        assert await revisions(alice) == ["$answer"]


@dataclass
class ParentFirstWalk(FakeClient):
    """A homeserver whose recursive walk sends each reply before its own edits.

    Tuwunel pages a recursive relation walk this way: newest first between
    messages, but a reply's edits come back after the reply, or on no page at
    all. Only the order inside one message changes here.
    """

    def _ordered_relations(
        self,
        event_id: str,
        direction: nio.MessageDirection,
    ) -> Iterator[dict[str, Any]]:
        """Return stored relations newest message first, each reply ahead of its edits."""
        del direction
        sources = self.relations.get(event_id, [])
        timestamps = {source["event_id"]: source["origin_server_ts"] for source in sources}

        def position(source: dict[str, Any]) -> tuple[int, bool, int]:
            relation = source["content"].get("m.relates_to") or {}
            target = relation.get("event_id") if relation.get("rel_type") == "m.replace" else None
            message_ts = source["origin_server_ts"] if target is None else timestamps[target]
            return (message_ts, target is None, source["origin_server_ts"])

        return iter(sorted(sources, key=position, reverse=True))


@dataclass
class RecursionWithoutEdits(FakeClient):
    """A homeserver whose recursive walks return no edits, while its direct edit lookups do."""

    def _ordered_relations(
        self,
        event_id: str,
        direction: nio.MessageDirection,
    ) -> Iterator[dict[str, Any]]:
        """Return stored relations in server order, without any edit."""
        return (
            source
            for source in super()._ordered_relations(event_id, direction)
            if (source["content"].get("m.relates_to") or {}).get("rel_type") != "m.replace"
        )


def streamed_reply_client(*endings: dict[str, Any], client_type: type[FakeClient] = FakeClient) -> FakeClient:
    """Return a thread whose recursive walk holds a placeholder reply but not how it ended.

    The reply's own edit lookup does hold its endings, which is what Tuwunel
    answers: its recursive walk misses edits that its direct lookup returns.
    """
    placeholder = stream_raw("$answer", "Thinking...", STREAM_STATUS_PENDING, ts=2_000, thread_id="$root")
    return client_type(
        events={"$root": raw("$root", "the question"), "$answer": placeholder},
        relations={"$root": [placeholder], "$answer": list(endings)},
    )


def completed_ending(event_id: str = "$ending", *, target: str = "$answer", ts: int = 2_100) -> dict[str, Any]:
    """Return the edit that ends a streamed reply."""
    return stream_raw(event_id, "the whole answer", STREAM_STATUS_COMPLETED, ts=ts, replaces=target)


class TestEditsTheThreadWalkMissed:
    """A reply a thread walk leaves mid-stream still gets the ending the server holds.

    A recursive relation walk can miss edits: Tuwunel's paging drops edits of
    a reply whose parent fell on an earlier page, and sends the rest after the
    reply. A reply installed at its placeholder is a missing message rather
    than a stale one, because prompts drop a placeholder as nothing to read,
    and the walk's marker keeps it that way for the whole membership.
    """

    async def test_a_reply_whose_ending_the_walk_missed_shows_the_ending(self, alice: PrincipalStore) -> None:
        """The reply's own edit lookup answers what the recursive walk left out."""
        client = streamed_reply_client(completed_ending())

        await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert await bodies(alice, "$root") == ["the question", "the whole answer"]
        assert await revisions(alice, "$root") == ["$root", "$ending"]
        # The walk, and one edit lookup for the reply it left mid-stream.
        assert client.relation_calls == 2
        assert await alice.conversation_is_complete(room_id=ROOM, thread_id="$root")

    async def test_a_long_ending_the_walk_missed_is_read_from_its_attachment(self, alice: PrincipalStore) -> None:
        """An ending too long for one event is found the same way, and its attachment is what is read.

        Reading the attachment refetches the reply, and that refetch must not
        trust a recursive walk either: it would reduce the reply to its
        placeholder and settle it there.
        """
        whole = "the whole answer, far too long for a single Matrix event"
        preview = {
            "msgtype": "m.file",
            "body": "the whole an [Message continues in attached file]",
            "url": "mxc://s/ending",
            "io.mindroom.long_text": {"version": 2, "encoding": "matrix_event_content_json"},
            STREAM_STATUS_KEY: STREAM_STATUS_COMPLETED,
        }
        ending = {
            "event_id": "$ending",
            "sender": BOT,
            "origin_server_ts": 2_100,
            "type": "m.room.message",
            "content": {
                "msgtype": "m.text",
                "body": f"* {preview['body']}",
                "m.new_content": preview,
                "m.relates_to": {"rel_type": "m.replace", "event_id": "$answer"},
            },
        }
        client = streamed_reply_client(ending, client_type=RecursionWithoutEdits)
        client.sidecars["mxc://s/ending"] = json.dumps(
            build_edit_event_content(
                event_id="$answer",
                new_content={"msgtype": "m.text", "body": whole},
                new_text=whole,
                extra_content={STREAM_STATUS_KEY: STREAM_STATUS_COMPLETED},
            ),
        )
        reader = ConversationReader(store=alice, hydrator=hydrator(alice, client))

        page = await reader.read_strict(room_id=ROOM, thread_id="$root", limit=10)

        assert [message.content["body"] for message in page.messages] == ["the question", whole]
        assert [message.revision_event_id for message in page.messages] == ["$root", "$ending"]

    async def test_a_reply_the_walk_left_waiting_for_an_approval_shows_the_ending(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A reply paused for a tool approval is unfinished too, though its pause is not transport."""
        waiting = stream_raw(
            "$waiting",
            "Waiting for approval to run a tool",
            STREAM_STATUS_APPROVAL_PENDING,
            ts=2_050,
            replaces="$answer",
        )
        client = streamed_reply_client(waiting, completed_ending())
        client.relations["$root"].append(waiting)

        await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert await bodies(alice, "$root") == ["the question", "the whole answer"]
        assert client.relation_calls == 2

    @pytest.mark.parametrize("status", [[], {}], ids=["list", "object"])
    async def test_a_malformed_stream_status_from_another_participant_fails_nothing(
        self,
        alice: PrincipalStore,
        status: object,
    ) -> None:
        """Anyone can write a status, so one that is not text is not a stream and costs no lookup."""
        message = raw("$odd", "an ordinary message", ts=2_000, thread_id="$root")
        message["content"][STREAM_STATUS_KEY] = status
        client = FakeClient(events={"$root": raw("$root", "the question")}, relations={"$root": [message]})

        await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert await bodies(alice, "$root") == ["the question", "an ordinary message"]
        # The walk, and the request that asks a walk holding no edit how deep
        # it went. This server reached the edits, so no lookup follows.
        assert client.relation_calls == 2

    @pytest.mark.parametrize("reader_sender", [ALICE, BOT], ids=["another_participant", "its_author"])
    async def test_a_prompt_reads_the_ending_the_walk_missed(
        self,
        alice: PrincipalStore,
        reader_sender: str,
    ) -> None:
        """A model is shown the reply, not nothing.

        A placeholder is dropped from prompts as a message with nothing to read
        in it, so a reply stuck there disappears from the conversation a model
        answers for anyone reading the thread, its author included.
        """
        reader = ConversationReader(store=alice, hydrator=hydrator(alice, streamed_reply_client(completed_ending())))

        page = await reader.read_strict(room_id=ROOM, thread_id="$root", limit=10)
        unseen, _ = _get_unseen_messages_for_sender(
            projected_thread_history(page, complete=True).messages,
            sender_id=reader_sender,
            seen_event_ids=set(),
            current_event_id=None,
            active_event_ids=set(),
        )

        assert [(message.event_id, message.body) for message in unseen] == [
            ("$root", "the question"),
            ("$answer", "the whole answer"),
        ]

    async def test_the_last_reply_a_bounded_walk_admits_keeps_the_ending_sent_after_it(
        self,
        alice: PrincipalStore,
    ) -> None:
        """The window closes right after a message is admitted, which is before its edits on this server."""
        client = streamed_reply_client(completed_ending(), client_type=ParentFirstWalk)
        newer = raw("$newer", "a newer question", ts=3_000, thread_id="$root")
        client.relations["$root"] = [newer, *client.relations["$root"], completed_ending()]

        await hydrator(alice, client, prompt_window_messages=2).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert await bodies(alice, "$root") == ["the question", "the whole answer", "a newer question"]

    async def test_a_reply_the_walk_read_whole_costs_no_lookup(self, alice: PrincipalStore) -> None:
        """A server whose recursive walk is right pays nothing for the guard."""
        client = streamed_reply_client(completed_ending())
        client.relations["$root"].append(completed_ending())

        await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert await bodies(alice, "$root") == ["the question", "the whole answer"]
        assert client.relation_calls == 1

    async def test_a_stream_that_never_ended_costs_one_lookup_and_keeps_its_placeholder(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A reply cut off before its ending is looked up once and stays what the server holds."""
        progress = stream_raw("$progress", "half an ans", STREAM_STATUS_STREAMING, ts=2_050, replaces="$answer")
        client = streamed_reply_client(progress)

        await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert await bodies(alice, "$root") == ["the question", "Thinking..."]
        assert client.relation_calls == 2
        assert await alice.conversation_is_complete(room_id=ROOM, thread_id="$root")

    async def test_edit_lookups_stop_at_the_request_ceiling(self, alice: PrincipalStore) -> None:
        """Lookups run newest reply first and stop at the ceiling, leaving the thread incomplete."""
        placeholders = [
            stream_raw(
                f"$answer{index}",
                "Thinking...",
                STREAM_STATUS_PENDING,
                ts=2_000 + index * 100,
                thread_id="$root",
            )
            for index in range(3)
        ]
        client = FakeClient(
            events={"$root": raw("$root", "the question")},
            relations={
                "$root": placeholders,
                **{
                    f"$answer{index}": [
                        completed_ending(f"$ending{index}", target=f"$answer{index}", ts=2_050 + index * 100),
                    ]
                    for index in range(3)
                },
            },
        )

        await hydrator(alice, client, max_requests=2).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert await bodies(alice, "$root") == ["the question", "Thinking...", "the whole answer", "the whole answer"]
        assert client.relation_calls == 3
        assert await alice.conversation_is_hydrated(room_id=ROOM, thread_id="$root")
        assert not await alice.conversation_is_complete(room_id=ROOM, thread_id="$root")


def _relation_target(source: dict[str, Any]) -> object:
    """Return the event one raw relation points at."""
    return (source["content"].get("m.relates_to") or {}).get("event_id")


@dataclass
class DirectRelationsOnly(FakeClient):
    """A homeserver whose recursive walk serves only the root's direct relations and says so.

    The Tuwunel fork does this once a thread passes its walk limits: it serves
    fewer whole levels, down to the direct relations alone, and reports the
    depth it reached on every page. A reply's own edit lookup is still whole.
    """

    reported_depth: int | None = 0

    def _ordered_relations(
        self,
        event_id: str,
        direction: nio.MessageDirection,
    ) -> Iterator[dict[str, Any]]:
        """Return the stored relations that point at the walked event itself."""
        return (
            source for source in super()._ordered_relations(event_id, direction) if _relation_target(source) == event_id
        )


@dataclass
class ConcurrentDirectRelations(DirectRelationsOnly):
    """Record which fallback reads are live and let a test release them out of order."""

    before_lookup: Callable[[str], Awaitable[None]] | None = None
    started: list[str] = field(default_factory=list)
    finished: list[str] = field(default_factory=list)
    active: int = 0
    peak: int = 0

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
        """Pause direct reply lookups without changing the recursive walk or depth probe."""
        lookup = rel_type is not None and event_id != "$root"
        if lookup:
            self.started.append(event_id)
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            if lookup and self.before_lookup is not None:
                await self.before_lookup(event_id)
            async for event in super().room_get_event_relations(
                room_id=room_id,
                event_id=event_id,
                rel_type=rel_type,
                direction=direction,
                recurse=recurse,
                minimum_recursion_depth=minimum_recursion_depth,
            ):
                yield event
        finally:
            if lookup:
                # Closing a transport may itself await I/O.
                await asyncio.sleep(0)
                self.active -= 1
                self.finished.append(event_id)


def concurrent_reply_edits(
    count: int,
    before_lookup: Callable[[str], Awaitable[None]] | None = None,
) -> ConcurrentDirectRelations:
    """Serve reply edits only from the direct fallback lookups."""
    return ConcurrentDirectRelations(
        before_lookup=before_lookup,
        events={"$root": raw("$root", "the question")},
        relations={
            "$root": [raw(f"$reply{i}", f"reply {i}", ts=2_000 + i, thread_id="$root") for i in range(count)],
            **{
                f"$reply{i}": [raw(f"$edit{i}", f"edited {i}", ts=3_000 + i, replaces=f"$reply{i}")]
                for i in range(count)
            },
        },
    )


class TestConcurrentReplyEditFallback:
    """A shallower recursive walk still fetches and installs just the chosen edits."""

    @pytest.mark.parametrize(("max_requests", "unreadable"), [(7, False), (9, False), (9, True)])
    async def test_out_of_order_lookups_respect_priority_and_bounds(
        self,
        alice: PrincipalStore,
        max_requests: int,
        unreadable: bool,
    ) -> None:
        """An unfinished reply and explicitly requested edits come before the ordinary fallback."""
        sixth_started = asyncio.Event()

        async def before_lookup(event_id: str) -> None:
            if event_id == "$reply0":
                await sixth_started.wait()
            elif event_id == "$reply5":
                sixth_started.set()

        client = concurrent_reply_edits(9, before_lookup)
        client.relations["$root"][0] = stream_raw(
            "$reply0",
            "Thinking...",
            STREAM_STATUS_PENDING,
            ts=2_000,
            thread_id="$root",
        )
        client.relations["$reply0"] = [completed_ending("$edit0", target="$reply0", ts=3_000)]
        if unreadable:
            client.relations["$reply5"] = [
                encrypted("$hidden", ts=3_100, relates_to={"rel_type": "m.replace", "event_id": "$reply5"}),
            ]

        async with asyncio.timeout(3):
            complete = await hydrator(alice, client, max_requests=max_requests).rewalk(
                room_id=ROOM,
                thread_id="$root",
                edits_of={"$reply1"},
                unreadable_is_missing=True,
            )

        chosen = [0, 1, 8, 7, 6, 5, 4, 3, 2][:max_requests]
        assert client.started == [f"$reply{i}" for i in chosen]
        assert client.finished[0] != client.started[0]
        assert client.peak == 6
        assert client.relation_calls == max_requests + 2  # The recursive walk and its depth probe.
        assert await revisions(alice, "$root") == [
            "$root",
            *[f"$edit{i}" if i in chosen and not (unreadable and i == 5) else f"$reply{i}" for i in range(9)],
        ]
        assert complete is (max_requests == 9 and not unreadable)
        assert await alice.conversation_is_complete(room_id=ROOM, thread_id="$root") is complete

    async def test_strict_export_counts_unreadable_edits_across_batches(self, alice: PrincipalStore) -> None:
        """Export refuses unreadable edits and counts each session only once across batches."""
        client = concurrent_reply_edits(8)
        for index, session in ((7, "shared"), (6, "other"), (1, "shared")):
            reply = f"$reply{index}"
            edit = encrypted(f"$hidden{index}", relates_to={"rel_type": "m.replace", "event_id": reply})
            edit["content"]["session_id"] = f"private-session-{session}"
            client.relations[reply] = [edit]

        with pytest.raises(ConversationReadError, match="unreadable events remain") as failure:
            await hydrator(alice, client, **EXPORT_CALLER).ensure_hydrated(room_id=ROOM, thread_id="$root")

        diagnostic = str(failure.value)
        assert "encrypted_events=3, encrypted_sessions=2, invalid_events=0" in diagnostic
        assert "private-session-" not in diagnostic
        assert not await alice.conversation_is_hydrated(room_id=ROOM, thread_id="$root")

    @pytest.mark.parametrize("cancel", [False, True], ids=["transport-failure", "parent-cancellation"])
    async def test_aborted_lookup_drains_siblings_and_installs_nothing(
        self,
        alice: PrincipalStore,
        cancel: bool,
    ) -> None:
        """A completed edit does not justify installing anything from an aborted batch."""
        abort_ready = asyncio.Event()
        blocked = asyncio.Event()

        async def before_lookup(event_id: str) -> None:
            if event_id == "$reply8":
                return
            if event_id == "$reply7":
                if not cancel:
                    await abort_ready.wait()
                    raise aiohttp.ClientPayloadError
                abort_ready.set()
            if event_id == "$reply6" and not cancel:
                # The later failure is ready before the first lookup fails.
                abort_ready.set()
                raise aiohttp.ClientConnectionError
            await blocked.wait()

        client = concurrent_reply_edits(9, before_lookup)
        reader = conversation_reader(alice, client)
        async with asyncio.timeout(3):
            if cancel:
                read = asyncio.create_task(refetched_thread_history(reader, ROOM, "$root", unreadable_is_missing=True))
                try:
                    await abort_ready.wait()
                finally:
                    read.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await read
            else:
                diagnostic = "could not be read from the homeserver: ClientPayloadError"
                with pytest.raises(ConversationReadError, match=diagnostic):
                    await refetched_thread_history(reader, ROOM, "$root", unreadable_is_missing=True)

        assert client.active == 0
        assert client.finished[0] == "$reply8"
        assert sorted(client.started) == sorted(client.finished) == [f"$reply{i}" for i in range(3, 9)]
        assert await bodies(alice, "$root") == []
        assert not await alice.conversation_is_hydrated(room_id=ROOM, thread_id="$root")


@dataclass
class DeepestEventDepthPages(FakeClient):
    """A homeserver that reports each recursive page's depth as the depth of its deepest event.

    Older and upstream Tuwunel report the depth this way, so a page holding
    only replies reports 0 although the walk recursed. nio checks the required
    depth on every non-empty page, and this checks it the same way.
    """

    page_size: int = 2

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
        """Yield a recursive walk page by page, refusing a page below the required depth."""
        if not recurse:
            async for event in super().room_get_event_relations(
                room_id=room_id,
                event_id=event_id,
                rel_type=rel_type,
                direction=direction,
            ):
                yield event
            return
        self.relation_calls += 1
        sources = list(self._ordered_relations(event_id, direction))
        for start in range(0, len(sources), self.page_size):
            page = sources[start : start + self.page_size]
            depth = max(0 if _relation_target(source) == event_id else 1 for source in page)
            if minimum_recursion_depth is not None and depth < minimum_recursion_depth:
                raise nio.InsufficientRecursionDepthError(minimum_recursion_depth, depth)
            for source in page:
                self.relation_events += 1
                yield parse(source)


@dataclass
class BrokenOffClient(FakeClient):
    """A homeserver whose responses break off mid-body, which nio raises instead of returning an error response."""

    async def room_get_event(self, room_id: str, event_id: str) -> nio.RoomGetEventResponse:
        """Fail every event read the way a truncated response body does."""
        del room_id, event_id
        msg = "Response payload is not completed"
        raise aiohttp.ClientPayloadError(msg)


@dataclass
class FailingRecursiveRelations(FakeClient):
    """A homeserver that answers the first ``answered`` recursive relations requests and fails every later one.

    nio reports a relations request that comes back as an error response by
    raising a plain ``RemoteProtocolError`` from the iterator.
    """

    answered: int = 1
    recursive_requests: int = 0
    relation_error: nio.responses.RoomEventRelationsError = field(
        default_factory=lambda: nio.responses.RoomEventRelationsError("the homeserver could not answer", "M_UNKNOWN"),
    )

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
        """Yield the answered recursive walks, and fail the ones after them."""
        if recurse:
            self.recursive_requests += 1
            if self.recursive_requests > self.answered:
                raise nio.RemoteProtocolError(str(self.relation_error))
        async for event in super().room_get_event_relations(
            room_id=room_id,
            event_id=event_id,
            rel_type=rel_type,
            direction=direction,
            recurse=recurse,
            minimum_recursion_depth=minimum_recursion_depth,
        ):
            yield event


class TestAWalkThatStoppedAboveTheReplyEdits:
    """A thread walk that did not reach the depth replies' edits sit at does not pass them off as unedited.

    The edits of a thread's replies sit one level below the root's direct
    relations. A server may answer a recursive walk with the direct relations
    alone, and a walk read as whole would install every edited reply at its
    first wording for the whole membership.
    """

    async def test_an_edit_below_a_walk_reporting_depth_zero_is_looked_up(self, alice: PrincipalStore) -> None:
        """An ordinary edit the walk left out is read from the reply's own edit lookup."""
        reply = raw("$reply", "first wording", sender=BOB, ts=2_000, thread_id="$root")
        edit = raw("$edit", "second wording", sender=BOB, ts=3_000, replaces="$reply")
        client = DirectRelationsOnly(
            events={"$root": raw("$root", "the question")},
            relations={"$root": [reply, edit], "$reply": [edit]},
        )

        await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert await bodies(alice, "$root") == ["the question", "second wording"]
        assert await revisions(alice, "$root") == ["$root", "$edit"]
        # The walk, one request asking how deep it went, and the reply's lookup.
        assert client.relation_calls == 3
        assert await alice.conversation_is_complete(room_id=ROOM, thread_id="$root")

    async def test_an_edit_of_the_root_does_not_show_the_walk_reached_reply_edits(self, alice: PrincipalStore) -> None:
        """The root's edits are among its direct relations, so a walk that stopped above reply edits still holds them."""
        root_edit = raw("$root-edit", "the question, clarified", ts=1_500, replaces="$root")
        reply = raw("$reply", "first wording", sender=BOB, ts=2_000, thread_id="$root")
        edit = raw("$edit", "second wording", sender=BOB, ts=3_000, replaces="$reply")
        client = DirectRelationsOnly(
            events={"$root": raw("$root", "the question")},
            relations={"$root": [root_edit, reply, edit], "$reply": [edit]},
        )

        await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert await bodies(alice, "$root") == ["the question, clarified", "second wording"]
        assert client.relation_calls == 3

    @pytest.mark.parametrize("answered", [0, 1], ids=["thread walk", "depth check"])
    async def test_a_relations_request_the_server_fails_fails_the_read(
        self,
        alice: PrincipalStore,
        answered: int,
    ) -> None:
        """A failed thread walk, or a failed depth check after it, fails the read with the reason.

        Only a server saying it stopped above the edits sends the replies to
        their lookups; any other failure of the request is a failure to answer,
        which leaves the thread for the next read.
        """
        client = FailingRecursiveRelations(
            events={"$root": raw("$root", "the question")},
            relations={"$root": [raw("$reply", "a reply", sender=BOB, ts=2_000, thread_id="$root")]},
            answered=answered,
        )

        with pytest.raises(ConversationReadError, match=r"Could not fetch the relations of '\$root'.*M_UNKNOWN"):
            await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert client.recursive_requests == answered + 1
        assert not await alice.conversation_is_hydrated(room_id=ROOM, thread_id="$root")

    async def test_pages_reporting_varying_depths_hydrate_normally(self, alice: PrincipalStore) -> None:
        """A page holding only replies reports 0 on older servers, and that neither fails the read nor costs lookups.

        The first and last pages hold only replies and the middle one holds an
        edit, so neither the first page nor any single page speaks for the walk.
        """
        client = DeepestEventDepthPages(
            events={"$root": raw("$root", "root")},
            relations={
                "$root": [
                    raw("$r1", "first", ts=2_000, thread_id="$root"),
                    raw("$r2", "second", ts=3_000, thread_id="$root"),
                    raw("$r2-edit", "second edited", ts=3_500, replaces="$r2"),
                    raw("$r3", "third", ts=4_000, thread_id="$root"),
                    raw("$r4", "fourth", ts=5_000, thread_id="$root"),
                ],
            },
        )

        await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert await bodies(alice, "$root") == ["root", "first", "second edited", "third", "fourth"]
        assert client.relation_calls == 1
        assert await alice.conversation_is_complete(room_id=ROOM, thread_id="$root")

    async def test_a_walk_without_edits_costs_one_request_on_a_server_that_reached_their_depth(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A walk holding no edits cannot show its depth, so the server is asked once instead of every reply looked up."""
        client = FakeClient(
            events={"$root": raw("$root", "root")},
            relations={
                "$root": [
                    raw("$r1", "first", ts=2_000, thread_id="$root"),
                    raw("$r2", "second", ts=3_000, thread_id="$root"),
                ],
            },
        )

        await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert await bodies(alice, "$root") == ["root", "first", "second"]
        assert client.relation_calls == 2
        assert await alice.conversation_is_complete(room_id=ROOM, thread_id="$root")

    async def test_unfinished_replies_are_looked_up_first_and_the_ceiling_leaves_the_thread_incomplete(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A placeholder is a missing reply and an unedited message is an older one, so the request ceiling spends on the first."""
        placeholder = stream_raw("$answer", "Thinking...", STREAM_STATUS_PENDING, ts=2_000, thread_id="$root")
        reply = raw("$reply", "first wording", sender=BOB, ts=3_000, thread_id="$root")
        edit = raw("$edit", "second wording", sender=BOB, ts=3_500, replaces="$reply")
        client = DirectRelationsOnly(
            events={"$root": raw("$root", "the question")},
            relations={
                "$root": [placeholder, reply, edit, completed_ending(ts=2_100)],
                "$answer": [completed_ending(ts=2_100)],
                "$reply": [edit],
            },
        )

        await hydrator(alice, client, max_requests=1).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert await bodies(alice, "$root") == ["the question", "the whole answer", "first wording"]
        assert client.relation_calls == 3
        assert await alice.conversation_is_hydrated(room_id=ROOM, thread_id="$root")
        assert not await alice.conversation_is_complete(room_id=ROOM, thread_id="$root")


class TestMarkersFromAnOlderWalk:
    """A thread marked hydrated by a walk that could miss edits is walked again.

    Such a walk left replies at their placeholders and marked the thread whole,
    so nothing would ever have read those threads from the server again.
    """

    @staticmethod
    async def _left_by_an_older_walk(store: PrincipalStore, journal_store: EventJournalStore) -> None:
        """Install what an older walk left: the reply at its placeholder, in a thread marked whole."""
        await store.install_hydrated_conversation(
            room_id=ROOM,
            thread_id="$root",
            events=(
                _projected(raw("$root", "the question")),
                _projected(stream_raw("$answer", "Thinking...", STREAM_STATUS_PENDING, ts=2_000, thread_id="$root")),
            ),
            complete=True,
            attempted_policy_rank=HydrationPolicy.EXPORT,
            expected_membership_epoch=await store.membership_epoch(ROOM),
        )
        await journal_store.backend.write(
            lambda transaction: transaction.execute(
                "UPDATE conversation_hydration SET walk_version = walk_version - 1",
            ),
        )

    async def test_a_thread_an_older_walk_marked_is_walked_again(
        self,
        alice: PrincipalStore,
        journal_store: EventJournalStore,
    ) -> None:
        """The next read walks the thread under the current walk, which repairs the reply."""
        await self._left_by_an_older_walk(alice, journal_store)
        client = streamed_reply_client(completed_ending())

        assert not await alice.conversation_is_hydrated(room_id=ROOM, thread_id="$root")
        await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert await bodies(alice, "$root") == ["the question", "the whole answer"]
        assert await alice.conversation_is_complete(room_id=ROOM, thread_id="$root")

    async def test_a_new_walk_does_not_inherit_what_an_older_walk_claimed(
        self,
        alice: PrincipalStore,
        journal_store: EventJournalStore,
    ) -> None:
        """A bounded walk now does not stand for the whole thread an older walk claimed to have read."""
        await self._left_by_an_older_walk(alice, journal_store)
        client = streamed_reply_client(completed_ending())
        client.relations["$root"].append(raw("$newer", "a newer question", ts=3_000, thread_id="$root"))

        await hydrator(alice, client, prompt_window_messages=1).ensure_hydrated(room_id=ROOM, thread_id="$root")
        assert not await alice.conversation_is_complete(room_id=ROOM, thread_id="$root")
        walked = client.relation_calls
        await hydrator(alice, client, **EXPORT_CALLER).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert client.relation_calls > walked
        assert await bodies(alice, "$root") == ["the question", "the whole answer", "a newer question"]
        assert await alice.conversation_is_complete(room_id=ROOM, thread_id="$root")

    async def test_stale_thread_marker_rewalks_only_that_conversation(
        self,
        alice: PrincipalStore,
        journal_store: EventJournalStore,
    ) -> None:
        """A thread the previous walk marked gets back an ordinary edit, and the room it marked is not walked again.

        The stale thread walk trusted a recursive walk to deliver ordinary
        edits, which older Tuwunel paging dropped. The room marker is current.
        """
        epoch = await alice.membership_epoch(ROOM)
        reply = raw("$reply", "first wording", sender=BOB, ts=2_000, thread_id="$root")
        edit = raw("$edit", "second wording", sender=BOB, ts=3_000, replaces="$reply")
        await alice.install_hydrated_conversation(
            room_id=ROOM,
            thread_id="$root",
            events=(_projected(raw("$root", "the question")), _projected(reply)),
            complete=True,
            attempted_policy_rank=HydrationPolicy.PROMPT,
            expected_membership_epoch=epoch,
        )
        await alice.install_hydrated_conversation(
            room_id=ROOM,
            thread_id=None,
            events=(),
            complete=True,
            attempted_policy_rank=HydrationPolicy.PROMPT,
            expected_membership_epoch=epoch,
        )
        downgrade_thread = "UPDATE conversation_hydration SET walk_version = 1 WHERE thread_id = '$root'"
        await journal_store.backend.write(lambda transaction: transaction.execute(downgrade_thread))
        client = FakeClient(
            events={"$root": raw("$root", "the question")},
            relations={"$root": [reply, edit], "$reply": [edit]},
        )
        hydrate = hydrator(alice, client)

        await hydrate.ensure_hydrated(room_id=ROOM, thread_id=None)
        await hydrate.ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert client.history_pages == 0
        assert client.relation_calls == 1
        assert await bodies(alice, "$root") == ["the question", "second wording"]


def _projected(source: dict[str, Any]) -> ProjectedEvent:
    """Return the projection view of one raw event source."""
    event = parse(source)
    projected = projected_event(ROOM, event)
    assert projected is not None
    return projected


class TestSidecarResolution:
    """A message whose text lives in an attachment is served whole, or not at all."""

    @staticmethod
    def _sidecar_source(event_id: str, preview: str, mxc: str, *, ts: int = 1_000) -> dict[str, Any]:
        """Return one event whose body is a preview of an attached payload."""
        return {
            "event_id": event_id,
            "sender": ALICE,
            "origin_server_ts": ts,
            "type": "m.room.message",
            "content": {
                "msgtype": "m.file",
                "body": preview,
                "io.mindroom.long_text": {"version": 2, "encoding": "matrix_event_content_json"},
                "url": mxc,
            },
        }

    @staticmethod
    def _payload(body: str) -> str:
        """Return what the attachment holds: the whole original content."""
        return json.dumps({"msgtype": "m.text", "body": body})

    @staticmethod
    async def _reader(store: PrincipalStore, client: FakeClient) -> ConversationReader:
        """Return a reader over an already-hydrated conversation.

        Hydration is not what these tests are about, and leaving it to run
        would let an empty history walk decide the outcome instead of the
        attachment fetch.
        """
        await store.install_hydrated_conversation(
            room_id=ROOM,
            thread_id=None,
            events=(),
            complete=True,
            expected_membership_epoch=await store.membership_epoch(ROOM),
        )
        return ConversationReader(store=store, hydrator=hydrator(store, client))

    async def test_a_strict_read_returns_the_attached_body_not_the_preview(
        self,
        alice: PrincipalStore,
    ) -> None:
        """The exact text the sender wrote reaches the reader.

        Asserting the whole body, and not merely that it differs from the
        preview, is the point: an implementation that resolved to an empty
        string, or to the attachment's JSON envelope rather than its body,
        would satisfy "not the preview" while still handing a model something
        its author never wrote.
        """
        whole = "The answer begins here, and then continues for a very long time indeed."
        source = self._sidecar_source("$long", "The answer beg [Message continues in attached file]", "mxc://s/long")
        await admit_all(alice, [source])
        client = FakeClient(events={"$long": source}, sidecars={"mxc://s/long": self._payload(whole)})
        reader = await self._reader(alice, client)

        page = await reader.read_strict(room_id=ROOM, thread_id=None, limit=10)

        assert [message.content["body"] for message in page.messages] == [whole]
        assert page.refresh_pending == ()

    async def test_a_resolved_attachment_stores_only_the_fields_readers_use(
        self,
        alice: PrincipalStore,
    ) -> None:
        """The text, its formatting, and MindRoom's metadata are stored; anything else the uploader wrote is not."""
        source = self._sidecar_source("$long", "preview [Message continues in attached file]", "mxc://s/long")
        await admit_all(alice, [source])
        read_fields = {
            "msgtype": "m.text",
            "body": "whole",
            "format": "org.matrix.custom.html",
            "formatted_body": "<p>whole</p>",
            "m.mentions": {"user_ids": [BOB]},
            STREAM_STATUS_KEY: STREAM_STATUS_COMPLETED,
        }
        client = FakeClient(
            events={"$long": source},
            sidecars={"mxc://s/long": json.dumps({**read_fields, "pad": [1e15] * 10})},
        )
        reader = await self._reader(alice, client)

        page = await reader.read_strict(room_id=ROOM, thread_id=None, limit=10)

        assert [dict(message.content) for message in page.messages] == [read_fields]

    async def test_a_non_strict_read_reports_the_message_as_missing_rather_than_truncated(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A caller unwilling to wait is told the page is short, not given a stub.

        The preview is a plausible-looking body, so a reader handed it has no
        way to know it is incomplete. Absence is the only honest answer that
        costs nothing.
        """
        source = self._sidecar_source("$long", "preview [Message continues in attached file]", "mxc://s/long")
        await admit_all(alice, [source])
        client = FakeClient(events={"$long": source}, sidecars={"mxc://s/long": self._payload("whole")})
        reader = await self._reader(alice, client)

        page = await reader.read(room_id=ROOM, thread_id=None, limit=10)

        assert page.messages == ()
        assert [request.logical_event_id for request in page.refresh_pending] == ["$long"]
        assert client.downloads == []

    async def test_one_attachment_is_fetched_once_however_often_it_is_read(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Resolving is durable, so a second read costs no download.

        Most answers in this product are attachments, so a resolution that
        repeated per read would put a media fetch behind every prompt.
        """
        source = self._sidecar_source("$long", "preview [Message continues in attached file]", "mxc://s/long")
        await admit_all(alice, [source])
        client = FakeClient(events={"$long": source}, sidecars={"mxc://s/long": self._payload("whole")})
        reader = await self._reader(alice, client)

        await reader.read_strict(room_id=ROOM, thread_id=None, limit=10)
        await reader.read_strict(room_id=ROOM, thread_id=None, limit=10)

        assert client.downloads == ["mxc://s/long"]

    @pytest.mark.parametrize("first_pass_fails", [False, True], ids=["available", "503-then-available"])
    async def test_a_strict_read_bounds_refetches_to_its_page(
        self,
        alice: PrincipalStore,
        monkeypatch: pytest.MonkeyPatch,
        first_pass_fails: bool,
    ) -> None:
        """A message waiting for its attachment costs a page nothing, so the refetch stops at the page's budget.

        Anyone who can post can make every message in a thread name one large
        attachment. Refetching all of them would download and store it once per
        message, however few of them the page can hold.
        """
        monkeypatch.setattr("mindroom.event_journal.reads.PAGE_CONTENT_BUDGET_BYTES", 2_500)
        monkeypatch.setattr("mindroom.matrix.conversation_hydration.PAGE_CONTENT_BUDGET_BYTES", 2_500)
        sources = [
            self._sidecar_source(f"$long{index}", "preview [continues]", "mxc://s/shared", ts=1_000 + index)
            for index in range(10)
        ]
        await admit_all(alice, sources)
        client = FakeClient(
            events={source["event_id"]: source for source in sources},
            event_failure_statuses={"$long9": [503]} if first_pass_fails else {},
            sidecars={"mxc://s/shared": self._payload("x" * 1_000)},
        )
        reader = await self._reader(alice, client)

        page = await reader.read_strict(room_id=ROOM, thread_id=None, limit=50)

        # The retry fetches only the newest debt still on the bounded page.
        first_download_count = 4 if first_pass_fails else 3
        assert len(client.downloads) == first_download_count
        assert [message.logical_event_id for message in page.messages] == ["$long8", "$long9"]
        assert page.next_cursor is not None
        older = await reader.read_strict(room_id=ROOM, thread_id=None, limit=50, before=page.next_cursor)
        assert [message.logical_event_id for message in older.messages] == ["$long6", "$long7"]
        assert len(client.downloads) == first_download_count + 3

    async def test_a_strict_read_retries_if_a_missing_event_may_fall_off_the_page(
        self,
        alice: PrincipalStore,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An older 404 does not doom a changed page: the newest message may fill the page on retry."""
        monkeypatch.setattr("mindroom.event_journal.reads.PAGE_CONTENT_BUDGET_BYTES", 2_500)
        monkeypatch.setattr("mindroom.matrix.conversation_hydration.PAGE_CONTENT_BUDGET_BYTES", 2_500)
        newest = self._sidecar_source("$newest", "preview", "mxc://s/newest", ts=3_000)
        middle = self._sidecar_source("$middle", "preview", "mxc://s/middle", ts=2_000)
        older = self._sidecar_source("$older", "preview", "mxc://s/older")
        await admit_all(alice, [older, middle, newest])
        client = FakeClient(
            events={"$newest": newest, "$middle": middle},
            event_failure_statuses={"$newest": [503], "$older": [404, 404]},
            sidecars={"mxc://s/newest": self._payload("n" * 1_600), "mxc://s/middle": self._payload("m" * 1_200)},
        )
        reader = await self._reader(alice, client)

        page = await reader.read_strict(room_id=ROOM, thread_id=None, limit=10)

        assert [message.content["body"] for message in page.messages] == ["n" * 1_600]
        assert not page.refresh_pending
        assert page.next_cursor is not None
        assert client.event_calls == 5
        assert client.downloads == ["mxc://s/middle", "mxc://s/newest"]

    async def test_a_strict_read_refetches_a_skipped_debt_if_an_edit_makes_room(
        self,
        alice: PrincipalStore,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A budget cutoff is not a fetch failure when the next page still includes that debt."""
        monkeypatch.setattr("mindroom.event_journal.reads.PAGE_CONTENT_BUDGET_BYTES", 2_500)
        monkeypatch.setattr("mindroom.matrix.conversation_hydration.PAGE_CONTENT_BUDGET_BYTES", 2_500)
        sources = [
            self._sidecar_source(f"$m{index}", "preview", f"mxc://s/{index}", ts=1_000 + index) for index in range(4)
        ]
        await admit_all(alice, sources)

        class _ShorteningEditClient(FakeClient):
            async def download(self, mxc: str) -> nio.DownloadResponse | nio.DownloadError:
                if mxc == "mxc://s/1":
                    await admit_all(alice, [raw("$short", "short edit", ts=2_000, replaces="$m3")])
                return await super().download(mxc)

        client = _ShorteningEditClient(
            events={source["event_id"]: source for source in sources},
            sidecars={f"mxc://s/{index}": self._payload(str(index) * 1_000) for index in range(4)},
        )
        reader = await self._reader(alice, client)

        page = await reader.read_strict(room_id=ROOM, thread_id=None, limit=10)

        assert [message.content["body"] for message in page.messages] == ["1" * 1_000, "2" * 1_000, "short edit"]
        assert not page.refresh_pending
        assert page.next_cursor is not None
        assert client.downloads == ["mxc://s/3", "mxc://s/2", "mxc://s/1", "mxc://s/0"]
        older = await reader.read_strict(room_id=ROOM, thread_id=None, limit=10, before=page.next_cursor)
        assert [message.content["body"] for message in older.messages] == ["0" * 1_000]

    async def test_an_unedited_message_whose_relations_fill_the_walk_reads_whole(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Only falling back from an edit that was on screen is unproven, so a long thread root needs no notice."""
        source = self._sidecar_source("$long", "preview [Message continues in attached file]", "mxc://s/long")
        await admit_all(alice, [source])
        reaction = {
            "event_id": "$reaction",
            "sender": BOB,
            "origin_server_ts": 2_000,
            "type": "m.reaction",
            "content": {"m.relates_to": {"rel_type": "m.annotation", "event_id": "$long", "key": "x"}},
        }
        client = FakeClient(
            events={"$long": source},
            relations={"$long": [reaction]},
            sidecars={"mxc://s/long": self._payload("whole")},
        )

        assert await hydrator(alice, client, max_fetched_events=1).refresh(
            (await refreshes(alice))[0],
        )
        assert await bodies(alice) == ["whole"]

    async def test_refetch_keeps_outer_only_sidecar_edit_provenance(self, alice: PrincipalStore) -> None:
        """The winning wire edit's provenance survives selecting and downloading its replacement."""
        original = raw("$m", "first answer", ts=1_000)
        edit = raw("$e1", "preview", ts=2_000, replaces="$m")
        preview = self._sidecar_source("$e1", "preview", "mxc://s/edit", ts=2_000)
        wire = {TURN_RESTRICTIONS_KEY: {"denied": ["slack:write"]}, ACTING_REQUESTER_KEY: BOB}
        edit["content"].update({**wire, "m.new_content": preview["content"]})
        await admit_all(alice, [original, edit])
        client = FakeClient(
            events={"$m": original},
            relations={"$m": [edit]},
            sidecars={"mxc://s/edit": self._payload("The edit, whole")},
        )

        assert await hydrator(alice, client).refresh((await refreshes(alice))[0])
        page = await alice.read_conversation(room_id=ROOM, thread_id=None, limit=10)
        assert [dict(message.content) for message in page.messages] == [
            {"msgtype": "m.text", "body": "The edit, whole", **wire},
        ]
        assert page.refresh_pending == ()

    async def test_a_streamed_answer_downloads_only_the_revision_that_won(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Streaming rewrites one message many times before it settles.

        Each intermediate edit replaces the visible revision, so only the last
        one is ever owed a resolution. Downloading per admitted revision would
        fetch an attachment for every edit of every answer.
        """
        original = self._sidecar_source("$m", "p0 [Message continues in attached file]", "mxc://s/v0")
        edits = []
        for index, mxc in enumerate(("mxc://s/v1", "mxc://s/v2", "mxc://s/v3"), start=1):
            edit = self._sidecar_source(f"$e{index}", f"p{index} [continues]", mxc, ts=2_000 + index)
            edit["content"]["m.relates_to"] = {"rel_type": "m.replace", "event_id": "$m"}
            edits.append(edit)
        await admit_all(alice, [original, *edits])
        client = FakeClient(
            events={"$m": original},
            relations={"$m": edits},
            sidecars={f"mxc://s/v{index}": self._payload(f"answer v{index}") for index in range(4)},
        )
        reader = await self._reader(alice, client)

        page = await reader.read_strict(room_id=ROOM, thread_id=None, limit=10)

        assert [message.content["body"] for message in page.messages] == ["answer v3"]
        assert client.downloads == ["mxc://s/v3"]

    @pytest.mark.parametrize("first_pass_fails", [False, True], ids=["available", "503-then-available"])
    async def test_a_strict_read_retries_when_a_streaming_edit_lands_during_refetch(
        self,
        alice: PrincipalStore,
        first_pass_fails: bool,
    ) -> None:
        """A newer sidecar edit admitted mid-refetch moves the debt rather than failing the read."""
        original = self._sidecar_source("$m", "p0 [Message continues in attached file]", "mxc://s/v0", ts=1_000)
        edit_1 = self._sidecar_source("$e1", "p1 [continues]", "mxc://s/v1", ts=2_000)
        edit_1["content"]["m.relates_to"] = {"rel_type": "m.replace", "event_id": "$m"}
        edit_2 = self._sidecar_source("$e2", "p2 [continues]", "mxc://s/v2", ts=3_000)
        edit_2["content"]["m.relates_to"] = {"rel_type": "m.replace", "event_id": "$m"}
        await admit_all(alice, [original, edit_1])

        class _StreamingEditClient(FakeClient):
            async def download(self, mxc: str) -> nio.DownloadResponse | nio.DownloadError:
                if mxc == "mxc://s/v1" and edit_2 not in self.relations["$m"]:
                    self.relations["$m"].append(edit_2)
                    await admit_all(alice, [edit_2])
                return await super().download(mxc)

        client = _StreamingEditClient(
            events={"$m": original},
            relations={"$m": [edit_1]},
            event_failure_statuses={"$m": [503]} if first_pass_fails else {},
            sidecars={
                "mxc://s/v1": self._payload("answer v1"),
                "mxc://s/v2": self._payload("answer v2"),
            },
        )
        reader = await self._reader(alice, client)

        page = await reader.read_strict(room_id=ROOM, thread_id=None, limit=10)

        assert [message.content["body"] for message in page.messages] == ["answer v2"]
        assert page.refresh_pending == ()
        assert client.event_calls == (3 if first_pass_fails else 2)
        assert client.downloads == ["mxc://s/v1", "mxc://s/v2"]

    @pytest.mark.parametrize(
        "other_fetch_status",
        [
            pytest.param(None, id="no-other-debt"),
            pytest.param(200, id="other-repaired"),
            pytest.param(503, id="other-503"),
        ],
    )
    async def test_a_strict_read_retries_a_rejected_fallback_only_after_page_progress(
        self,
        alice: PrincipalStore,
        other_fetch_status: int | None,
    ) -> None:
        """A fallback redacted during download is rejected without moving the original refresh token."""
        await redact_current_edit(alice)
        fallback = self._sidecar_source("$fallback", "preview", "mxc://s/fallback", ts=1_500)
        fallback["content"]["m.relates_to"] = {"rel_type": "m.replace", "event_id": "$m"}
        events = {"$m": raw("$m", "first")}
        if other_fetch_status is not None:
            events["$other"] = self._sidecar_source("$other", "preview", "mxc://s/other", ts=4_000)
            await admit_all(alice, [events["$other"]])
        debts = await refreshes(alice)

        class _RedactingClient(FakeClient):
            async def download(self, mxc: str) -> nio.DownloadResponse | nio.DownloadError:
                if mxc == "mxc://s/fallback":
                    deletion = parse(redaction("$remove_fallback", "$fallback", ts=5_000))
                    await alice.admit(
                        _inbound_event(ROOM, deletion, EventKind.REDACTION, EventClass.ACTIONABLE),
                        projected_event(ROOM, deletion),
                    )
                    self.relations["$m"].clear()
                return await super().download(mxc)

        client = _RedactingClient(
            events=events,
            relations={"$m": [fallback]},
            event_failure_statuses={"$other": [503]} if other_fetch_status == 503 else {},
            sidecars={"mxc://s/fallback": self._payload("deleted fallback"), "mxc://s/other": self._payload("other")},
        )
        reader = await self._reader(alice, client)

        if other_fetch_status == 200:
            page = await reader.read_strict(room_id=ROOM, thread_id=None, limit=10)
            assert [message.content["body"] for message in page.messages] == ["first", "other"]
            assert not page.refresh_pending
            assert client.event_calls == 3
        else:
            with pytest.raises(ConversationReadError, match="awaiting a server refetch"):
                await reader.read_strict(room_id=ROOM, thread_id=None, limit=10)
            assert await refreshes(alice) == debts
            assert await bodies(alice) == []
            assert client.event_calls == len(debts)

    @pytest.mark.parametrize(
        "sidecar",
        [
            None,
            '{"body": "x", "a": ' + "[" * 100_000 + "]" * 100_000 + "}",
            '{"body": "x", "a": ' + "1" * 5_000 + "}",
            r'{"body": "x \ud800"}',
        ],
        ids=["missing", "nested_past_recursion_limit", "integer_over_digit_limit", "unpaired_surrogate"],
    )
    async def test_an_unreadable_attachment_is_marked_incomplete_and_never_fetched_again(
        self,
        alice: PrincipalStore,
        sidecar: str | None,
    ) -> None:
        """A failed fetch or parse settles the message as a preview that says it is incomplete.

        Anyone who can post can attach a sidecar that never resolves, including
        well-formed JSON that the parser still refuses. Keeping the debt would
        download it again on every strict read and fail every one of them, so
        the conversation could never be read again. The notice keeps the
        truncated body from passing for the whole message.
        """
        source = self._sidecar_source("$long", "The answer beg [continues]", "mxc://s/gone")
        await admit_all(alice, [source])
        client = FakeClient(events={"$long": source}, sidecars={} if sidecar is None else {"mxc://s/gone": sidecar})
        reader = await self._reader(alice, client)

        first = await reader.read_strict(room_id=ROOM, thread_id=None, limit=10)
        second = await reader.read_strict(room_id=ROOM, thread_id=None, limit=10)

        assert client.downloads == ["mxc://s/gone"]
        for page in (first, second):
            assert [message.content["body"] for message in page.messages] == [
                "The answer beg [continues]\n\n[The rest of this message could not be loaded.]",
            ]
            assert not holds_unresolved_sidecar(page.messages[0].content)
            assert page.refresh_pending == ()

    async def test_an_unreadable_edited_attachment_settles_with_the_notice_on_its_new_content(
        self,
        alice: PrincipalStore,
    ) -> None:
        """An edit keeps its sidecar and visible preview in ``m.new_content``, and that is what settles.

        The outer body of an edit is only a fallback for clients that do not
        apply edits. The revision installed is the new content, so the notice
        has to land on its body for the truncated edit not to pass for the
        whole message, on this read and every later one.
        """
        original = raw("$m", "first answer", ts=1_000)
        preview = self._sidecar_source("$e1", "The edit beg [continues]", "mxc://s/gone", ts=2_000)
        edit = {
            **preview,
            "content": {
                "msgtype": "m.text",
                "body": "* The edit beg [continues]",
                "m.new_content": preview["content"],
                "m.relates_to": {"rel_type": "m.replace", "event_id": "$m"},
            },
        }
        await admit_all(alice, [original, edit])
        client = FakeClient(events={"$m": original}, relations={"$m": [edit]})
        reader = await self._reader(alice, client)

        first = await reader.read_strict(room_id=ROOM, thread_id=None, limit=10)
        second = await reader.read_strict(room_id=ROOM, thread_id=None, limit=10)

        assert client.downloads == ["mxc://s/gone"]
        for page in (first, second):
            assert [message.content for message in page.messages] == [
                {
                    "msgtype": "m.text",
                    "body": "The edit beg [continues]\n\n[The rest of this message could not be loaded.]",
                },
            ]
            assert page.refresh_pending == ()

    @pytest.mark.parametrize("nested_layer", [False, True], ids=["whole_edit", "nested_edit_layer"])
    async def test_a_refetched_long_edit_stores_the_text_it_shows(
        self,
        alice: PrincipalStore,
        nested_layer: bool,
    ) -> None:
        """An edit's attachment holds the whole edit, and only its new content is installed.

        The outer body is the ``* `` fallback for clients that do not apply
        edits, and the new content repeats the text, so installing the whole
        edit would serve the fallback and store the text twice. A layer nested
        in the new content is dropped, so a sidecar reference hidden there
        cannot leave the message owing a refetch.
        """
        original = raw("$m", "first answer", ts=1_000)
        preview = self._sidecar_source("$e1", "The edit beg [continues]", "mxc://s/edit", ts=2_000)
        edit = {
            **preview,
            "content": {
                "msgtype": "m.text",
                "body": "* The edit beg [continues]",
                "m.new_content": preview["content"],
                "m.relates_to": {"rel_type": "m.replace", "event_id": "$m"},
            },
        }
        await admit_all(alice, [original, edit])
        whole_edit = build_edit_event_content(
            event_id="$m",
            new_content={"msgtype": "m.text", "body": "The edit, whole"},
            new_text="The edit, whole",
        )
        if nested_layer:
            nested = self._sidecar_source("$e2", "nested [continues]", "mxc://s/nested", ts=2_000)["content"]
            whole_edit["m.new_content"] = {**whole_edit["m.new_content"], "m.new_content": nested}
        client = FakeClient(
            events={"$m": original},
            relations={"$m": [edit]},
            sidecars={"mxc://s/edit": json.dumps(whole_edit)},
        )
        reader = await self._reader(alice, client)

        page = await reader.read_strict(room_id=ROOM, thread_id=None, limit=10)

        assert [dict(message.content) for message in page.messages] == [
            {"msgtype": "m.text", "body": "The edit, whole"},
        ]
        assert page.refresh_pending == ()

    async def test_an_edit_whose_attachment_holds_its_replacement_alone_installs_it(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A reply row wrapped as an edit only when it was sent had uploaded its replacement, not the edit."""
        original = raw("$m", "first answer", ts=1_000)
        preview = self._sidecar_source("$e1", "The edit beg [continues]", "mxc://s/edit", ts=2_000)
        # As a claimed row is wrapped: the fallback repeats the preview, sidecar reference included.
        wrapped = build_edit_event_content(
            event_id="$m",
            new_content=preview["content"],
            new_text=preview["content"]["body"],
        )
        edit = {**preview, "content": wrapped}
        await admit_all(alice, [original, edit])
        client = FakeClient(
            events={"$m": original},
            relations={"$m": [edit]},
            sidecars={"mxc://s/edit": json.dumps({"msgtype": "m.text", "body": "The edit, whole"})},
        )
        reader = await self._reader(alice, client)

        page = await reader.read_strict(room_id=ROOM, thread_id=None, limit=10)

        assert [dict(message.content) for message in page.messages] == [
            {"msgtype": "m.text", "body": "The edit, whole"},
        ]
        assert page.refresh_pending == ()

    async def test_an_unreadable_edit_with_a_nested_edit_layer_settles_once(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A sender-nested ``m.new_content`` inside an edit's new content cannot keep the debt alive.

        Settling keeps only the visible layer's text, so a second sidecar
        reference hidden one layer deeper never makes later reads fetch again.
        """
        original = raw("$m", "first answer", ts=1_000)
        preview = self._sidecar_source("$e1", "The edit beg [continues]", "mxc://s/gone", ts=2_000)
        nested = self._sidecar_source("$e2", "nested [continues]", "mxc://s/nested", ts=2_000)
        edit = {
            **preview,
            "content": {
                "msgtype": "m.text",
                "body": "* The edit beg [continues]",
                "m.new_content": {**preview["content"], "m.new_content": nested["content"]},
                "m.relates_to": {"rel_type": "m.replace", "event_id": "$m"},
            },
        }
        await admit_all(alice, [original, edit])
        client = FakeClient(events={"$m": original}, relations={"$m": [edit]})
        reader = await self._reader(alice, client)

        first = await reader.read_strict(room_id=ROOM, thread_id=None, limit=10)
        second = await reader.read_strict(room_id=ROOM, thread_id=None, limit=10)

        assert client.downloads == ["mxc://s/gone"]
        for page in (first, second):
            assert not holds_unresolved_sidecar(page.messages[0].content)
            assert page.refresh_pending == ()

    async def test_a_settled_unreadable_attachment_is_text_that_thread_media_never_downloads(
        self,
        alice: PrincipalStore,
        tmp_path: Path,
    ) -> None:
        """The settled preview keeps no file fields, so thread-history media collection skips it.

        Left as a file event pointing at the attachment, every turn in the
        thread would download the sender's file again as shared media.
        """
        source = self._sidecar_source("$long", "The answer beg [continues]", "mxc://s/gone")
        await admit_all(alice, [source])
        client = FakeClient(events={"$long": source})
        reader = await self._reader(alice, client)
        history = projected_thread_history(
            await reader.read_strict(room_id=ROOM, thread_id=None, limit=10),
            complete=True,
        )

        attachment_ids = await register_thread_history_media_attachments(
            client,  # type: ignore[arg-type]
            tmp_path,
            room_id=ROOM,
            thread_id=None,
            thread_history=history,
        )

        assert attachment_ids == []
        assert client.downloads == ["mxc://s/gone"]
        assert history[0].content["msgtype"] == "m.text"


class TestPointRefetch:
    """Redacting the visible edit is repaired by asking the server."""

    async def test_the_prior_edit_is_restored_when_the_server_still_has_it(
        self,
        alice: PrincipalStore,
    ) -> None:
        """The prior edit is restored when the server still has it."""
        await admit_all(
            alice,
            [
                raw("$m", "first"),
                raw("$e1", "second", ts=2_000, replaces="$m"),
                raw("$e2", "third", ts=3_000, replaces="$m"),
            ],
        )
        deletion = parse(redaction("$r", "$e2", ts=4_000))
        await alice.admit(
            _inbound_event(ROOM, deletion, EventKind.REDACTION, EventClass.ACTIONABLE),
            projected_event(ROOM, deletion),
        )
        client = FakeClient(
            events={"$m": raw("$m", "first")},
            relations={
                "$m": [
                    raw("$e1", "second", ts=2_000, replaces="$m"),
                    raw("$e2", "third", ts=3_000, replaces="$m", redacted=True),
                ],
            },
        )

        assert await hydrator(alice, client).refresh(
            (await refreshes(alice))[0],
        )
        assert await bodies(alice) == ["second"]

    @pytest.mark.parametrize(
        ("ceiling", "expected"),
        [(3, f"first\n\n{UNREADABLE_EDIT_NOTICE}"), (5, "second")],
        ids=["edits_past_ceiling", "edit_before_ceiling"],
    )
    async def test_others_relations_filling_the_walk_do_not_pass_the_original_off_as_unedited(
        self,
        alice: PrincipalStore,
        ceiling: int,
        expected: str,
    ) -> None:
        """A walk stopped before any of the sender's edits cannot vouch for the original.

        Edits arrive newest first, so enough edits by someone else sent after
        the surviving edit end the walk before it. Installing the original as
        though it had never been edited would let any room member roll the
        message back. An edit by the sender found before the ceiling is still
        their newest and needs no notice.
        """
        await admit_all(
            alice,
            [
                raw("$m", "first"),
                raw("$e1", "second", ts=2_000, replaces="$m"),
                raw("$e2", "third", ts=3_000, replaces="$m"),
            ],
        )
        deletion = parse(redaction("$r", "$e2", ts=4_000))
        await alice.admit(
            _inbound_event(ROOM, deletion, EventKind.REDACTION, EventClass.ACTIONABLE),
            projected_event(ROOM, deletion),
        )
        client = FakeClient(
            events={"$m": raw("$m", "first")},
            relations={
                "$m": [
                    raw("$e1", "second", ts=2_000, replaces="$m"),
                    raw("$e2", "third", ts=3_000, replaces="$m", redacted=True),
                    *(
                        raw(f"$forged{index}", "forged", sender=BOB, ts=5_000 + index, replaces="$m")
                        for index in range(3)
                    ),
                ],
            },
        )

        assert await hydrator(alice, client, max_fetched_events=ceiling).refresh(
            (await refreshes(alice))[0],
        )
        assert await bodies(alice) == [expected]
        assert await refreshes(alice) == ()

    async def test_the_original_is_restored_once_superseded_edits_are_purged(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A server may have already reclaimed the superseded edits.

        Both answers are correct, because both are what every other Matrix
        client in the room sees.
        """
        await redact_current_edit(alice)
        client = FakeClient(events={"$m": raw("$m", "first")}, relations={"$m": []})

        assert await hydrator(alice, client).refresh(
            (await refreshes(alice))[0],
        )
        assert await bodies(alice) == ["first"]

    async def test_a_message_the_server_lost_is_removed(self, alice: PrincipalStore) -> None:
        """A message the server lost is removed."""
        await redact_current_edit(alice)
        client = FakeClient(events={"$m": raw("$m", "first", redacted=True)}, relations={})

        assert (
            await hydrator(alice, client).refresh(
                (await refreshes(alice))[0],
            )
            == 0
        )
        page = await alice.read_conversation(room_id=ROOM, thread_id=None, limit=10)
        assert page.messages == ()
        assert page.refresh_pending == ()

    async def test_an_unreachable_server_keeps_the_message_hidden(
        self,
        alice: PrincipalStore,
    ) -> None:
        """An unreachable server keeps the message hidden."""
        await redact_current_edit(alice)
        client = FakeClient(events={}, relations={})

        assert (
            await hydrator(alice, client).refresh(
                (await refreshes(alice))[0],
            )
            is None
        )
        assert await bodies(alice) == []
        assert len(await refreshes(alice)) == 1


class TestEncryptedRelations:
    """What a walk of an encrypted room may claim about what it read.

    nio decrypts the responses ``receive_response`` recognizes -- a
    ``/messages`` chunk, a context response, a single fetched event -- and its
    chain has no branch for a relations response. So relations come back
    encrypted no matter how many keys this device holds, and the fixtures here
    model exactly that asymmetry: cleartext for the reads nio has already
    decrypted by the time they return, ciphertext for the relation walk.
    """

    @staticmethod
    def _thread_of_encrypted_replies(*, readable: bool) -> FakeClient:
        """Return a thread whose root is readable and whose replies are encrypted."""
        replies = [encrypted("$reply1", ts=2_000), encrypted("$reply2", ts=3_000)]
        return FakeClient(
            events={"$root": raw("$root", "root", ts=1_000)},
            relations={"$root": replies},
            olm=object(),
            room_keys=(
                {
                    "$reply1": raw("$reply1", "first reply", ts=2_000, thread_id="$root"),
                    "$reply2": raw("$reply2", "second reply", ts=3_000, thread_id="$root"),
                }
                if readable
                else {}
            ),
        )

    @classmethod
    def _readable_thread_beside_an_unreadable_welcome(cls) -> FakeClient:
        """Return a room whose thread is readable and whose welcome this device has no key for."""
        client = cls._thread_of_encrypted_replies(readable=True)
        client.pages = [
            (
                [
                    *reversed(client.relations["$root"]),
                    client.events["$root"],
                    encrypted("$welcome", sender=BOB, ts=500),
                ],
                None,
            ),
        ]
        client.repeat_last = True
        return client

    @pytest.mark.parametrize("truncated_room", [False, True])
    async def test_a_thread_whose_replies_could_not_be_read_is_not_complete(
        self,
        alice: PrincipalStore,
        *,
        truncated_room: bool,
    ) -> None:
        """A walk that dropped every reply unread must not call the thread whole.

        This is the difference between a degraded answer and a silently wrong
        one. Hydration runs once per membership, so a thread installed as
        complete here is never walked again for the life of that membership,
        and a strict export accepts root-only as the conversation -- forever,
        without anything ever having failed.
        """
        client = self._thread_of_encrypted_replies(readable=False)
        if truncated_room:
            client.endless_history = True
            await record_room_history_recovery(alice, ROOM)
            await hydrator(alice, client, max_requests=1).ensure_hydrated(room_id=ROOM, thread_id=None)

        await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert (await alice.read_conversation(room_id=ROOM, thread_id="$root", limit=1)).hydration_truncated
        assert await bodies(alice, "$root") == ["root"]
        assert not await alice.conversation_is_complete(room_id=ROOM, thread_id="$root")

    async def test_relations_this_device_holds_keys_for_are_decrypted(
        self,
        alice: PrincipalStore,
    ) -> None:
        """The replies are read, not merely reported missing.

        Marking the walk incomplete keeps a wrong answer from being cached, but
        on its own it would leave every encrypted thread permanently root-only.
        Decrypting is what makes the conversation actually arrive.
        """
        client = self._thread_of_encrypted_replies(readable=True)

        await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert await bodies(alice, "$root") == ["root", "first reply", "second reply"]
        assert await alice.conversation_is_complete(room_id=ROOM, thread_id="$root")

    @pytest.mark.parametrize("recover_room", [False, True])
    async def test_strict_unreadable_history_retries_after_keys_arrive(
        self,
        alice: PrincipalStore,
        *,
        recover_room: bool,
    ) -> None:
        """Missing keys must not permanently spend the export walk's allowance."""
        client = self._thread_of_encrypted_replies(readable=False)
        if recover_room:
            client.history = [client.events["$root"], *client.relations["$root"]]
            await record_room_history_recovery(alice, ROOM)
        strict = hydrator(alice, client, **EXPORT_CALLER)
        with pytest.raises(RuntimeError, match="unreadable events remain"):
            await strict.ensure_hydrated(room_id=ROOM, thread_id="$root")
        assert not await alice.conversation_is_hydrated(room_id=ROOM, thread_id="$root")
        if recover_room:
            assert await bodies(alice) == ["root"]
        client.room_keys = self._thread_of_encrypted_replies(readable=True).room_keys
        await strict.ensure_hydrated(room_id=ROOM, thread_id="$root")
        assert await bodies(alice, "$root") == ["root", "first reply", "second reply"]
        assert await alice.conversation_is_complete(room_id=ROOM, thread_id="$root")

    async def test_a_room_repair_reads_past_an_event_this_device_has_no_key_for(
        self,
        alice: PrincipalStore,
    ) -> None:
        """One undecryptable event must not fail every prompt read in its room.

        A new encrypted room has exactly this shape. The router encrypts its
        welcome before it has seen the agent's device, so that room key never
        reaches the agent, and the agent's join leaves a repairable obligation
        because sync could not prove where its history began. The repair walks
        the whole room, welcome included, and refusing at that one event failed
        every threaded follow-up in the room for as long as the key was missing.

        Live sync admits an undecryptable event without failing any read, so
        the repair settles too, and the room conversation, which holds the
        unreadable event, stops calling itself complete. An export still
        refuses it.
        """
        client = self._readable_thread_beside_an_unreadable_welcome()
        await record_room_history_recovery(alice, ROOM)

        await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert await alice.room_history_recovery(ROOM) is None
        assert await bodies(alice, "$root") == ["root", "first reply", "second reply"]
        assert await alice.conversation_is_complete(room_id=ROOM, thread_id="$root")
        assert await alice.conversation_is_hydrated(room_id=ROOM, thread_id=None)
        assert not await alice.conversation_is_complete(room_id=ROOM, thread_id=None)
        with pytest.raises(ConversationReadError, match="unreadable events remain"):
            await hydrator(alice, client, **EXPORT_CALLER).ensure_hydrated(room_id=ROOM, thread_id=None)

    async def test_an_export_reads_a_thread_past_an_unreadable_event_outside_it(
        self,
        alice: PrincipalStore,
    ) -> None:
        """An export refuses the threads holding an unreadable event, not every thread in the room."""
        client = self._readable_thread_beside_an_unreadable_welcome()
        await record_room_history_recovery(alice, ROOM)

        await hydrator(alice, client, **EXPORT_CALLER).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert client.history_pages == 1
        assert await alice.room_history_recovery(ROOM) is None
        assert await bodies(alice, "$root") == ["root", "first reply", "second reply"]
        assert await alice.conversation_is_complete(room_id=ROOM, thread_id="$root")

    async def test_a_repair_past_an_unreadable_event_makes_warm_threads_prove_themselves_again(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A marker from before the gap cannot vouch for an event the repair could not read.

        The undecryptable event may be a reply in a thread that was already
        complete. Trusting that thread's old marker would hand an export a
        thread with the reply silently missing, so each thread walks again: the
        one holding the event comes back incomplete and the other one whole.
        """
        hidden_reply = encrypted("$hidden", ts=2_000, relates_to={"rel_type": "m.thread", "event_id": "$root"})
        other_reply = raw("$other-reply", "other reply", ts=2_100, thread_id="$other")
        client = FakeClient(
            events={"$root": raw("$root", "root", ts=1_000), "$other": raw("$other", "other", ts=1_100)},
            relations={"$root": [hidden_reply], "$other": [other_reply]},
            olm=object(),
        )
        client.pages = [([other_reply, hidden_reply, client.events["$other"], client.events["$root"]], None)]
        client.repeat_last = True
        for thread_id in (None, "$root", "$other"):
            assert await alice.install_hydrated_conversation(
                room_id=ROOM,
                thread_id=thread_id,
                events=(),
                complete=True,
                attempted_policy_rank=HydrationPolicy.EXPORT,
                expected_membership_epoch=0,
            )
        await record_room_history_recovery(alice, ROOM)
        prompt = hydrator(alice, client)

        await prompt.ensure_hydrated(room_id=ROOM, thread_id="$root")
        await prompt.ensure_hydrated(room_id=ROOM, thread_id="$other")

        assert await alice.room_history_recovery(ROOM) is None
        assert await bodies(alice, "$root") == ["root"]
        assert not await alice.conversation_is_complete(room_id=ROOM, thread_id="$root")
        assert await bodies(alice, "$other") == ["other", "other reply"]
        assert await alice.conversation_is_complete(room_id=ROOM, thread_id="$other")
        assert not await alice.conversation_is_complete(room_id=ROOM, thread_id=None)
        for thread_id in (None, "$root"):
            with pytest.raises(ConversationReadError, match="unreadable events remain"):
                await hydrator(alice, client, **EXPORT_CALLER).ensure_hydrated(room_id=ROOM, thread_id=thread_id)

    @pytest.mark.parametrize("thread_id", [None, "$root"])
    async def test_strict_history_reports_encrypted_events_and_sessions(
        self,
        alice: PrincipalStore,
        thread_id: str | None,
    ) -> None:
        """Missing history is diagnosable without exposing ciphertext or session IDs."""
        events = [encrypted("$root"), encrypted("$reply1"), encrypted("$reply2")]
        client = FakeClient(
            events={"$root": events[0]},
            relations={"$root": events[1:]},
            history=events,
            olm=object(),
        )

        with pytest.raises(ConversationReadError, match="unreadable events remain") as failure:
            await hydrator(alice, client, **EXPORT_CALLER).ensure_hydrated(room_id=ROOM, thread_id=thread_id)

        diagnostic = str(failure.value)
        assert ROOM in diagnostic
        if thread_id is not None:
            assert thread_id in diagnostic
        assert "encrypted_events=3" in diagnostic
        assert "encrypted_sessions=1" in diagnostic
        assert "invalid_events=0" in diagnostic
        assert "historical encryption keys may be unavailable" in diagnostic
        assert "live E2EE counters" in diagnostic
        assert "ciphertext-of" not in diagnostic
        assert "sender-key" not in diagnostic
        assert not await alice.conversation_is_hydrated(room_id=ROOM, thread_id=thread_id)

    @pytest.mark.parametrize("location", ["room", "root", "relation"])
    async def test_decrypted_malformed_history_reports_invalid_events(
        self,
        alice: PrincipalStore,
        monkeypatch: pytest.MonkeyPatch,
        location: str,
    ) -> None:
        """Malformed plaintext must not suggest missing keys or decrypt twice."""
        malformed = raw("$broken", "malformed body")
        del malformed["content"]["msgtype"]
        decrypted = nio.Event.parse_decrypted_event(malformed)
        assert isinstance(decrypted, nio.BadEvent)
        encrypted_event = encrypted("$broken")
        thread_id = None if location == "room" else "$root"
        client = FakeClient(
            events={"$root": encrypted_event if location == "root" else raw("$root", "root")},
            relations={"$root": [encrypted_event] if location == "relation" else []},
            history=[encrypted_event] if location == "room" else [],
            olm=object(),
        )
        decrypt = Mock(return_value=decrypted)
        monkeypatch.setattr(client, "decrypt_event", decrypt)

        with pytest.raises(ConversationReadError, match="unreadable events remain") as failure:
            await hydrator(alice, client, **EXPORT_CALLER).ensure_hydrated(room_id=ROOM, thread_id=thread_id)

        diagnostic = str(failure.value)
        assert "invalid_events=1" in diagnostic
        assert "encrypted_events=0" in diagnostic
        assert "encrypted_sessions=0" in diagnostic
        assert "historical encryption keys" not in diagnostic
        assert "malformed body" not in diagnostic
        assert "ciphertext-of" not in diagnostic
        assert "sender-key" not in diagnostic
        decrypt.assert_called_once()
        assert not await alice.conversation_is_hydrated(room_id=ROOM, thread_id=thread_id)

    async def test_history_session_diagnostics_are_bounded(self, alice: PrincipalStore) -> None:
        """Large unreadable histories retain only a bounded set of session identities."""
        replies = []
        for index in range(105):
            event = encrypted(f"$reply{index}")
            event["content"]["session_id"] = f"private-session-{index}"
            replies.append(event)
        client = FakeClient(
            events={"$root": raw("$root", "root")},
            relations={"$root": replies},
            olm=object(),
        )

        with pytest.raises(ConversationReadError) as failure:
            await hydrator(alice, client, **EXPORT_CALLER).ensure_hydrated(room_id=ROOM, thread_id="$root")

        diagnostic = str(failure.value)
        assert "encrypted_events=105" in diagnostic
        assert "encrypted_sessions>=100" in diagnostic
        assert "private-session" not in diagnostic

    async def test_legacy_incomplete_export_is_revalidated(self, alice: PrincipalStore) -> None:
        """Rank20 did not distinguish missing keys from exhausted allowance."""
        await alice.install_hydrated_conversation(
            room_id=ROOM,
            thread_id="$root",
            events=(),
            complete=False,
            attempted_policy_rank=20,
            expected_membership_epoch=0,
        )
        client = self._thread_of_encrypted_replies(readable=True)
        await hydrator(alice, client, **EXPORT_CALLER).ensure_hydrated(room_id=ROOM, thread_id="$root")
        assert await bodies(alice, "$root") == ["root", "first reply", "second reply"]
        assert await alice.conversation_is_complete(room_id=ROOM, thread_id="$root")

    async def test_a_refresh_past_an_edit_it_could_not_read_says_so(
        self,
        alice: PrincipalStore,
    ) -> None:
        """An unread edit is not an absent one, and it must not block the conversation either.

        Reducing over an edit dropped unread would reinstall the pre-edit body
        as though the server had said it was current. Keeping the debt instead
        let the edit's sender fail every strict read of the conversation for as
        long as the edit stayed unreadable, so the body says what is missing.
        """
        await redact_current_edit(alice)
        client = FakeClient(
            events={"$m": raw("$m", "first")},
            relations={"$m": [encrypted("$e2", ts=4_000, relates_to={"rel_type": "m.replace", "event_id": "$m"})]},
            olm=object(),
        )

        assert await hydrator(alice, client).refresh(
            (await refreshes(alice))[0],
        )
        assert await bodies(alice) == [f"first\n\n{UNREADABLE_EDIT_NOTICE}"]
        assert await refreshes(alice) == ()

    async def test_an_unreadable_edit_older_than_the_winning_one_adds_no_notice(
        self,
        alice: PrincipalStore,
    ) -> None:
        """An unreadable edit that a newer readable edit supersedes changes nothing on screen."""
        await redact_current_edit(alice)
        client = FakeClient(
            events={"$m": raw("$m", "first")},
            relations={
                "$m": [
                    raw("$e3", "third", ts=5_000, replaces="$m"),
                    encrypted("$e2", ts=4_000, relates_to={"rel_type": "m.replace", "event_id": "$m"}),
                ],
            },
            olm=object(),
        )

        assert await hydrator(alice, client).refresh(
            (await refreshes(alice))[0],
        )
        assert await bodies(alice) == ["third"]
        assert await refreshes(alice) == ()

    async def test_unreadable_relations_that_cannot_be_its_edit_do_not_hold_a_refresh(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Only the sender's own edit can replace a message, so nothing else decides its refetch.

        Anyone in the room can relate an unreadable event to any message, and
        keeping the debt for it failed every strict read of the conversation.
        """
        await redact_current_edit(alice)
        client = FakeClient(
            events={"$m": raw("$m", "first")},
            relations={
                "$m": [
                    encrypted(
                        "$foreign-edit",
                        sender=BOB,
                        ts=4_000,
                        relates_to={"rel_type": "m.replace", "event_id": "$m"},
                    ),
                    encrypted(
                        "$reaction",
                        ts=5_000,
                        relates_to={"rel_type": "m.annotation", "event_id": "$m", "key": "x"},
                    ),
                ],
            },
            olm=object(),
        )

        assert await hydrator(alice, client).refresh(
            (await refreshes(alice))[0],
        )
        assert await bodies(alice) == ["first"]
        assert await refreshes(alice) == ()

    async def test_a_message_that_could_not_be_decrypted_is_not_treated_as_deleted(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Unreadable is not gone, and the two arrive here in the same shape.

        A message the server no longer has projects to nothing, and so does one
        this device has no key for. Reading the second as the first drops a row
        for a message every other client in the room can still see.
        """
        await redact_current_edit(alice)
        client = FakeClient(events={"$m": encrypted("$m")}, relations={"$m": []}, olm=object())

        assert (
            await hydrator(alice, client).refresh(
                (await refreshes(alice))[0],
            )
            is None
        )
        assert len(await refreshes(alice)) == 1

    async def test_a_thread_whose_root_could_not_be_read_is_not_complete(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Readable replies do not make up for a root nobody could read.

        The root is the one event a thread walk refuses to spend its window on,
        because a thread that starts at its first reply is missing the message
        the whole thread is about. Losing it to a missing key loses exactly as
        much as losing it to a bound.
        """
        client = FakeClient(
            events={"$root": encrypted("$root", ts=1_000)},
            relations={"$root": [raw("$reply", "a reply", ts=2_000, thread_id="$root")]},
            olm=object(),
        )

        await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert await bodies(alice, "$root") == ["a reply"]
        assert not await alice.conversation_is_complete(room_id=ROOM, thread_id="$root")

    @pytest.mark.parametrize("errcode", ["M_NOT_FOUND", "M_FORBIDDEN"])
    async def test_a_thread_whose_root_is_hidden_keeps_its_visible_replies(
        self,
        alice: PrincipalStore,
        errcode: str,
    ) -> None:
        """An agent invited after a thread began may not see its root, ever.

        Failing the walk on that refusal failed every message in the thread
        for as long as the agent stayed in the room, and silently. The replies
        the agent may see are still the thread, missing its root the way an
        undecryptable one is.
        """
        client = FakeClient(
            relations={"$root": [raw("$reply", "a reply", ts=2_000, thread_id="$root")]},
            hidden_events={"$root": errcode},
        )

        await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert await bodies(alice, "$root") == ["a reply"]
        assert not await alice.conversation_is_complete(room_id=ROOM, thread_id="$root")

    @pytest.mark.parametrize("errcode", ["M_NOT_FOUND", "M_FORBIDDEN"])
    async def test_hidden_thread_relations_keep_live_replies(self, alice: PrincipalStore, errcode: str) -> None:
        """A refusal of both the root and its relations still lets a live reply through."""
        await admit_all(alice, [raw("$reply", "a live reply", ts=2_000, thread_id="$root")])
        client = FailingRecursiveRelations(
            hidden_events={"$root": errcode},
            answered=0,
            relation_error=nio.responses.RoomEventRelationsError("Thread root is not visible", errcode),
        )
        hydration = hydrator(alice, client)
        reader = ConversationReader(store=alice, hydrator=hydration)

        await hydration.ensure_hydrated(room_id=ROOM, thread_id="$root")
        assert client.recursive_requests == 1
        assert not await hydration.rewalk(room_id=ROOM, thread_id="$root", unreadable_is_missing=False)
        page = await reader.read_strict(room_id=ROOM, thread_id="$root", limit=10)

        assert [message.content["body"] for message in page.messages] == ["a live reply"]
        assert await alice.conversation_is_hydrated(room_id=ROOM, thread_id="$root")
        assert not await alice.conversation_is_complete(room_id=ROOM, thread_id="$root")
        assert client.recursive_requests == 2

    async def test_hidden_thread_relations_probe_falls_back_to_reply_edits(self, alice: PrincipalStore) -> None:
        """When the depth probe is refused, the visible reply can still be updated directly."""
        reply = raw("$reply", "first wording", ts=2_000, thread_id="$root")
        edit = raw("$edit", "second wording", ts=3_000, replaces="$reply")
        client = FailingRecursiveRelations(
            hidden_events={"$root": "M_NOT_FOUND"},
            relations={"$root": [reply], "$reply": [edit]},
            relation_error=nio.responses.RoomEventRelationsError("Thread root is not visible", "M_NOT_FOUND"),
        )

        await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert await bodies(alice, "$root") == ["second wording"]
        assert not await alice.conversation_is_complete(room_id=ROOM, thread_id="$root")
        assert client.recursive_requests == 2

    @pytest.mark.parametrize(
        ("errcode", "message"),
        [("M_LIMIT_EXCEEDED", "Slow down"), ("M_UNKNOWN", "M_NOT_FOUND: upstream lookup failed")],
    )
    async def test_hidden_thread_root_does_not_mask_other_relation_errors(
        self,
        alice: PrincipalStore,
        errcode: str,
        message: str,
    ) -> None:
        """The relations errcode, not its human-readable message, decides whether to retry."""
        client = FailingRecursiveRelations(
            hidden_events={"$root": "M_NOT_FOUND"},
            answered=0,
            relation_error=nio.responses.RoomEventRelationsError(message, errcode),
        )

        with pytest.raises(ConversationReadError, match=rf"RoomEventRelationsError: {errcode}"):
            await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert not await alice.conversation_is_hydrated(room_id=ROOM, thread_id="$root")

    @pytest.mark.parametrize(
        "root",
        [pytest.param(raw("$root", "root"), id="readable"), pytest.param(encrypted("$root"), id="undecryptable")],
    )
    async def test_fetched_thread_root_does_not_mask_hidden_relation_errors(
        self,
        alice: PrincipalStore,
        root: dict[str, Any],
    ) -> None:
        """An undecryptable root is not a refusal to serve its event."""
        client = FailingRecursiveRelations(
            events={"$root": root},
            olm=object(),
            answered=0,
            relation_error=nio.responses.RoomEventRelationsError("Relations not found", "M_NOT_FOUND"),
        )

        with pytest.raises(ConversationReadError, match="RoomEventRelationsError: M_NOT_FOUND"):
            await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert not await alice.conversation_is_hydrated(room_id=ROOM, thread_id="$root")

    async def test_a_root_the_server_failed_to_return_still_fails_the_walk(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Only a refusal about the event is permanent; anything else is retried."""
        client = FakeClient(
            relations={"$root": [raw("$reply", "a reply", ts=2_000, thread_id="$root")]},
            hidden_events={"$root": "M_LIMIT_EXCEEDED"},
        )

        with pytest.raises(ConversationReadError, match="Could not fetch thread root"):
            await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id="$root")

        assert not await alice.conversation_is_hydrated(room_id=ROOM, thread_id="$root")

    async def test_a_room_walk_that_could_not_read_a_page_is_not_complete(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Nio decrypts `/messages`, so reaching this means decryption was tried and failed.

        Running out of history is only completeness if the walk could read what
        it ran through.
        """
        client = FakeClient(
            history=[raw("$m1", "readable", ts=1_000), encrypted("$m2", ts=2_000)],
            olm=object(),
        )

        await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id=None)

        assert await bodies(alice) == ["readable"]
        assert not await alice.conversation_is_complete(room_id=ROOM, thread_id=None)


AGENT = "@mindroom_other:example.org"


class TestRepliesWithToolCalls:
    """A fetched reply is stored as a synced one is: an agent's with its tool markers in its text."""

    @pytest.mark.parametrize("sender", [AGENT, ALICE])
    async def test_a_refresh_past_an_unreadable_edit_puts_the_notice_after_the_reply_as_its_agent_built_it(
        self,
        alice: PrincipalStore,
        sender: str,
    ) -> None:
        """The notice follows the whole reply, and nobody else's message gets marker lines its sender never wrote."""
        built, held = reply_with_calls("Before.\n\n🔧 `shell` [1]", 1)
        await redact_current_edit(alice)
        edit_of_it = {"rel_type": "m.replace", "event_id": "$m"}
        client = FakeClient(
            events={"$m": {**raw("$m", "first", sender=sender), "content": held}},
            relations={"$m": [encrypted("$e2", sender=sender, ts=4_000, relates_to=edit_of_it)]},
            olm=object(),
        )

        assert await hydrator(alice, client).refresh((await refreshes(alice))[0])

        page = await alice.read_conversation(room_id=ROOM, thread_id=None, limit=50)
        read_as = built if sender == AGENT else held
        assert [m.content for m in page.messages] == [
            {**read_as, "body": f"{read_as['body']}\n\n{UNREADABLE_EDIT_NOTICE}"},
        ]

    @pytest.mark.parametrize("sender", [AGENT, "@helper:example.org"], ids=["prefixed", "custom"])
    async def test_a_hydrated_thread_holds_each_reply_of_an_agent_as_it_was_built(
        self,
        alice: PrincipalStore,
        sender: str,
    ) -> None:
        """History, summaries, exports, judges and the read tool read these rows with main's code, unchanged."""
        thread = {"m.relates_to": {"rel_type": "m.thread", "event_id": "$root"}}
        on_wire = _wire if sender == AGENT else _sent
        replies = [
            {**raw(f"$reply{ts}", "", sender=sender, ts=ts), "content": {**on_wire(case), **thread}}
            for ts, case in enumerate(_SENT_CASES, start=2)
        ]
        client = FakeClient(events={"$root": raw("$root", "root")}, relations={"$root": replies})

        await hydrator(alice, client).ensure_hydrated(room_id=ROOM, thread_id="$root")

        page = await alice.read_conversation(room_id=ROOM, thread_id="$root", limit=50)
        held = {m.logical_event_id: m.content for m in page.messages}
        for ts, case in enumerate(_SENT_CASES, start=2):
            assert held[f"$reply{ts}"] == {**_sent(case), **thread}

    @pytest.mark.parametrize("sender", [AGENT, ALICE])
    async def test_a_refreshed_v3_sidecar_restores_markers_only_for_an_agent_sender(
        self,
        alice: PrincipalStore,
        sender: str,
    ) -> None:
        """Sidecar refresh passes the revision sender so any v3 attachment restores markers for agent senders alone."""
        thread = {"m.relates_to": {"rel_type": "m.thread", "event_id": "$root"}}
        built, held = reply_with_calls("Before.\n\n🔧 `shell` [1]\n\nAfter.", 1)
        preview = {
            "msgtype": "m.file",
            "body": "Before. [Message continues in attached file]",
            "url": "mxc://s/v3sidecar",
            "io.mindroom.long_text": {"version": 2, "encoding": "matrix_event_content_json"},
            **thread,
        }
        event = {**raw("$m", "", sender=sender, ts=2_000), "content": preview}
        client = FakeClient(
            events={"$root": raw("$root", "root"), "$m": event},
            relations={"$root": [event]},
            sidecars={"mxc://s/v3sidecar": json.dumps({**held, **thread})},
        )
        reader = ConversationReader(store=alice, hydrator=hydrator(alice, client))

        page = await reader.read_strict(room_id=ROOM, thread_id="$root", limit=10)

        expected = {**(built if sender == AGENT else held), **thread}
        assert page.messages[-1].content == expected

    async def test_a_hydrated_thread_fills_its_pages_as_a_synced_one_does(
        self,
        journal_store: EventJournalStore,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A page ends at a size, so the same replies must have the same size whichever way they arrived."""
        built, held = reply_with_calls("\n\n".join(["Looked.", *(f"🔧 `shell` [{index}]" for index in range(1, 9))]), 8)
        sizes = [len(json.dumps(content, separators=(",", ":"))) for content in (built, held)]
        monkeypatch.setattr(reads, "PAGE_CONTENT_BUDGET_BYTES", sum(sizes))

        async def page_of(principal: str, content: dict[str, Any]) -> tuple[list[object], bool]:
            """Return the bodies of the newest page of a thread of two such replies, and whether it is the whole thread."""
            store = journal_store.principal(principal)
            thread = {"m.relates_to": {"rel_type": "m.thread", "event_id": "$root"}}
            replies = [
                {**raw(f"$reply{ts}", "", sender=AGENT, ts=ts), "content": {**content, **thread}} for ts in (2, 3)
            ]
            client = FakeClient(events={"$root": raw("$root", "root")}, relations={"$root": replies})
            await hydrator(store, client).ensure_hydrated(room_id=ROOM, thread_id="$root")
            page = await store.read_conversation(room_id=ROOM, thread_id="$root", limit=50)
            return [m.content["body"] for m in page.messages], page.next_cursor is None

        page = await page_of("agent@held", held)
        assert page == await page_of("agent@built", built)
        assert (len(page[0]), page[1]) == (2, False)


class TestReplyFallback:
    """What a thread-blind client is told this message is replying to."""

    async def test_the_newest_projected_reply_answers(self, alice: PrincipalStore) -> None:
        """The newest projected reply answers."""
        await admit_all(alice, [raw("$root", "root"), raw("$reply", "reply", ts=2_000, thread_id="$root")])

        assert await conversation_reader(alice).latest_thread_event_id(room_id=ROOM, thread_id="$root") == "$reply"

    async def test_an_empty_thread_answers_with_its_root(self, alice: PrincipalStore) -> None:
        """An empty thread answers with its root."""
        await admit_all(alice, [raw("$root", "root")])

        assert await conversation_reader(alice).latest_thread_event_id(room_id=ROOM, thread_id="$root") == "$root"

    async def test_a_caller_that_just_sent_is_believed_over_the_projection(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Reads after a send are echo-ordered, so the sender holds the newer fact."""
        await admit_all(alice, [raw("$root", "root"), raw("$reply", "reply", ts=2_000, thread_id="$root")])

        answer = await conversation_reader(alice).latest_thread_event_id(
            room_id=ROOM,
            thread_id="$root",
            known_latest_thread_event_id="$just-sent",
        )

        assert answer == "$just-sent"

    async def test_a_known_event_does_not_invent_a_fallback_outside_a_thread(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A room-level send has no thread relation to hang a fallback on."""
        answer = await conversation_reader(alice).latest_thread_event_id(
            room_id=ROOM,
            thread_id=None,
            known_latest_thread_event_id="$just-sent",
        )

        assert answer is None

    async def test_a_caller_replying_deliberately_keeps_its_own_target(
        self,
        alice: PrincipalStore,
    ) -> None:
        """An explicit reply target outranks both the projection and a known send."""
        await admit_all(alice, [raw("$root", "root"), raw("$reply", "reply", ts=2_000, thread_id="$root")])
        reader = conversation_reader(alice)

        assert (
            await reader.latest_thread_event_id(
                room_id=ROOM,
                thread_id="$root",
                reply_to_event_id="$chosen",
                known_latest_thread_event_id="$just-sent",
            )
            is None
        )
        assert (
            await reader.latest_thread_event_id(
                room_id=ROOM,
                thread_id="$root",
                existing_event_id="$being-edited",
                known_latest_thread_event_id="$just-sent",
            )
            is None
        )


class TestReadModes:
    """The two callers, and what each is allowed to see."""

    async def test_a_non_strict_read_omits_rather_than_waits(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A non strict read omits rather than waits."""
        await redact_current_edit(alice, edited_body="deleted")
        client = FakeClient(events={}, relations={})
        reader = ConversationReader(store=alice, hydrator=hydrator(alice, client))

        page = await reader.read(room_id=ROOM, thread_id=None, limit=10)

        assert page.messages == ()
        assert client.relation_calls == 0

    @pytest.mark.parametrize("failures", [0, 1], ids=["available", "503-then-available"])
    async def test_a_strict_read_repairs_before_returning(
        self,
        alice: PrincipalStore,
        failures: int,
    ) -> None:
        """A strict read repairs before returning."""
        await redact_current_edit(alice, edited_body="deleted")
        await admit_all(alice, [raw("$next", "next", ts=4_000)])
        client = FakeClient(events={"$m": raw("$m", "first")}, event_failure_statuses={"$m": [503] * failures})
        await alice.install_hydrated_conversation(
            room_id=ROOM,
            thread_id=None,
            events=(),
            complete=True,
            expected_membership_epoch=await alice.membership_epoch(ROOM),
        )
        reader = ConversationReader(store=alice, hydrator=hydrator(alice, client))

        page = await reader.read_strict(room_id=ROOM, thread_id=None, limit=10)

        assert [m.content["body"] for m in page.messages] == ["first", "next"]
        assert page.refresh_pending == ()
        assert client.event_calls == failures + 1

    @pytest.mark.parametrize(
        ("event", "failures", "attempts"),
        [
            pytest.param(None, 0, 1, id="missing"),
            pytest.param(encrypted("$m"), 0, 1, id="unreadable"),
            pytest.param(raw("$m", "first"), 3, 3, id="persistent-503"),
        ],
    )
    async def test_a_strict_read_fails_rather_than_omitting(
        self,
        alice: PrincipalStore,
        event: dict[str, Any] | None,
        failures: int,
        attempts: int,
    ) -> None:
        """Prompt assembly cannot tell an omission from an absence."""
        await redact_current_edit(alice, edited_body="deleted")
        client = FakeClient(events={"$m": event} if event else {}, event_failure_statuses={"$m": [503] * failures})
        await alice.install_hydrated_conversation(
            room_id=ROOM,
            thread_id=None,
            events=(),
            complete=True,
            expected_membership_epoch=await alice.membership_epoch(ROOM),
        )
        reader = ConversationReader(store=alice, hydrator=hydrator(alice, client))

        with pytest.raises(ConversationReadError, match="awaiting a server refetch"):
            await reader.read_strict(room_id=ROOM, thread_id=None, limit=10)
        assert client.event_calls == attempts
        assert [request.logical_event_id for request in await refreshes(alice)] == ["$m"]

    @pytest.mark.parametrize("unreadable", [False, True], ids=["404", "unreadable"])
    async def test_a_strict_read_stops_on_an_unchanged_page_with_mixed_failures(
        self,
        alice: PrincipalStore,
        unreadable: bool,
    ) -> None:
        """One transient failure does not make an otherwise unchanged page worth retrying."""
        await redact_current_edit(alice)
        busy = TestSidecarResolution._sidecar_source("$busy", "preview", "mxc://s/busy")
        await admit_all(alice, [busy])
        debts = await refreshes(alice)
        client = FakeClient(
            events={"$m": encrypted("$m")} if unreadable else {},
            event_failure_statuses={"$busy": [503]} if unreadable else {"$busy": [503], "$m": [404]},
        )
        reader = await TestSidecarResolution._reader(alice, client)

        with pytest.raises(ConversationReadError, match=r"2 message\(s\) awaiting a server refetch"):
            await reader.read_strict(room_id=ROOM, thread_id=None, limit=10)

        assert client.event_calls == 2
        assert await refreshes(alice) == debts

    @pytest.mark.parametrize(
        "read",
        [
            lambda reader: complete_thread_history(reader, ROOM, "$root"),
            lambda reader: refetched_thread_history(reader, ROOM, "$root", unreadable_is_missing=True),
        ],
        ids=["strict", "rewalk"],
    )
    async def test_a_response_that_broke_off_fails_the_read(
        self,
        alice: PrincipalStore,
        read: Callable[[ConversationReader], Awaitable[object]],
    ) -> None:
        """Nio raises a response whose body broke off, and the read fails with the conversation layer's own error."""
        client = BrokenOffClient(events={"$root": raw("$root", "the question")}, relations={"$root": []})

        with pytest.raises(ConversationReadError, match="could not be read from the homeserver: ClientPayloadError"):
            await read(conversation_reader(alice, client))

        assert not await alice.conversation_is_hydrated(room_id=ROOM, thread_id="$root")


class TestUnreadHistory:
    """Only hydration proves a conversation has nothing behind it."""

    async def test_an_unhydrated_conversation_cannot_prove_it_is_fresh(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A room's first admitted event says nothing about what preceded it.

        This is what a cutover looks like from inside the journal: a room with
        years of Matrix history behind it, one row in the table, and nothing
        local that distinguishes it from a room created a second ago. Counting
        rows answers "fresh" here and only stops being wrong once a second
        event lands, which is one turn after the answer was needed.
        """
        await admit_all(alice, [raw("$first", "first event this journal ever saw")])

        assert await conversation_reader(alice).may_have_unread_history(room_id=ROOM, thread_id=None)

    async def test_a_hydrated_conversation_is_proven_fresh(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A walk that ran is the evidence, so a hydrated conversation is not degraded.

        The mirror of the case above: without it, "may have unread history"
        could be hard-coded true and every dispatch read would degrade forever.
        """
        await admit_all(alice, [raw("$first", "first event this journal ever saw")])
        await alice.install_hydrated_conversation(
            room_id=ROOM,
            thread_id=None,
            events=(),
            complete=True,
            expected_membership_epoch=await alice.membership_epoch(ROOM),
        )

        assert not await conversation_reader(alice).may_have_unread_history(room_id=ROOM, thread_id=None)

    async def test_hydration_is_scoped_to_one_conversation(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Hydrating the room says nothing about a thread inside it."""
        await alice.install_hydrated_conversation(
            room_id=ROOM,
            thread_id=None,
            events=(),
            complete=True,
            expected_membership_epoch=await alice.membership_epoch(ROOM),
        )

        assert await conversation_reader(alice).may_have_unread_history(room_id=ROOM, thread_id="$root")


class TestWindowTruncation:
    """A bounded page is not the whole conversation."""

    @pytest.mark.parametrize(
        ("message_count", "limit", "is_full_history"),
        [pytest.param(5, 3, False, id="more-behind"), pytest.param(3, 10, True, id="reaches-the-start")],
    )
    async def test_a_page_is_full_history_only_when_nothing_is_behind_it(
        self,
        alice: PrincipalStore,
        message_count: int,
        limit: int,
        is_full_history: bool,
    ) -> None:
        """A conversation longer than the read window reports itself truncated, and a page that reaches the start does not.

        Consumers do not all just render what they get. Thread summaries count
        the messages returned and record that count as the size of the thread,
        so a suffix reported as complete is written down as the whole history
        and the next pass compares against it. Without the second case, "not
        full history" could be hard-coded and still pass.
        """
        await admit_all(
            alice,
            [raw(f"$m{index}", f"message {index}", ts=1_000 + index) for index in range(message_count)],
        )
        client = FakeClient()
        reader = ConversationReader(store=alice, hydrator=hydrator(alice, client))
        await alice.install_hydrated_conversation(
            room_id=ROOM,
            thread_id=None,
            events=(),
            complete=True,
            expected_membership_epoch=await alice.membership_epoch(ROOM),
        )

        page = await reader.read_strict(room_id=ROOM, thread_id=None, limit=limit)
        history = projected_thread_history(page, complete=True)

        assert len(history) == 3
        assert (page.next_cursor is None) is is_full_history
        assert history.is_full_history is is_full_history


class TestRefreshStarvation:
    """A read repairs what it asked about, not the newest debts in the room."""

    async def test_an_older_debt_is_repaired_behind_many_unrepairable_newer_ones(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Re-selecting the conversation's newest debts starves the page's own.

        The selection this replaces returned newest-first and stopped at a
        fixed number. A page holding one older resolvable message behind
        enough newer unrepairable ones would spend every read retrying the
        newer ones and never once attempt the message it was asked for, so
        that message stayed hidden for good.
        """
        wanted = TestSidecarResolution._sidecar_source("$wanted", "old [continues]", "mxc://s/wanted", ts=1_000)
        unrepairable = [
            TestSidecarResolution._sidecar_source(
                f"$new{index}",
                "new [continues]",
                f"mxc://s/gone{index}",
                ts=2_000 + index,
            )
            for index in range(70)
        ]
        await admit_all(alice, [wanted, *unrepairable])
        client = FakeClient(
            events={"$wanted": wanted, **{f"$new{index}": source for index, source in enumerate(unrepairable)}},
            # Only the older message's attachment exists; every newer one fails.
            sidecars={"mxc://s/wanted": TestSidecarResolution._payload("the older answer")},
        )
        reader = ConversationReader(store=alice, hydrator=hydrator(alice, client))
        await alice.install_hydrated_conversation(
            room_id=ROOM,
            thread_id=None,
            events=(),
            complete=True,
            expected_membership_epoch=await alice.membership_epoch(ROOM),
        )

        await reader.read_strict(room_id=ROOM, thread_id=None, limit=100)

        assert "mxc://s/wanted" in client.downloads, "the requested message was never attempted"
        page = await alice.read_conversation(room_id=ROOM, thread_id=None, limit=100)
        assert page.messages[0].content["body"] == "the older answer"


class TestLatestSenderMessage:
    """What a hook is told one sender's newest visible message is."""

    async def test_the_newest_message_from_that_sender_answers(self, alice: PrincipalStore) -> None:
        """Someone else speaking last must not hide the sender that was asked about."""
        await admit_all(
            alice,
            [
                raw("$a1", "older", ts=1_000),
                raw("$a2", "newer", ts=2_000),
                raw("$b1", "not mine", sender=BOB, ts=3_000),
            ],
        )

        snapshot = await latest_agent_message_snapshot(
            conversation_reader(alice),
            room_id=ROOM,
            thread_id=None,
            sender=ALICE,
        )

        assert snapshot == AgentMessageSnapshot(
            content={"msgtype": "m.text", "body": "newer"},
            origin_server_ts=2_000,
        )

    async def test_an_edited_message_answers_with_the_edit(self, alice: PrincipalStore) -> None:
        """A streamed answer is read through its edits, so the revision is what counts."""
        await admit_all(
            alice,
            [raw("$m", "half", ts=1_000), raw("$e", "complete", ts=5_000, replaces="$m")],
        )

        snapshot = await latest_agent_message_snapshot(
            conversation_reader(alice),
            room_id=ROOM,
            thread_id=None,
            sender=ALICE,
        )

        assert snapshot is not None
        assert snapshot.content["body"] == "complete"
        assert snapshot.origin_server_ts == 5_000

    async def test_a_threaded_message_does_not_answer_a_room_scope_read(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Room scope is the unthreaded conversation, not everything in the room."""
        await admit_all(alice, [raw("$root", "root"), raw("$reply", "in thread", ts=2_000, thread_id="$root")])
        reader = conversation_reader(alice)

        room_scope = await latest_agent_message_snapshot(
            reader,
            room_id=ROOM,
            thread_id=None,
            sender=ALICE,
        )
        thread_scope = await latest_agent_message_snapshot(
            reader,
            room_id=ROOM,
            thread_id="$root",
            sender=ALICE,
        )

        assert room_scope is not None
        assert room_scope.content["body"] == "root"
        assert thread_scope is not None
        assert thread_scope.content["body"] == "in thread"

    async def test_a_silent_sender_answers_with_nothing(self, alice: PrincipalStore) -> None:
        """A sender with nothing visible has no snapshot rather than someone else's."""
        await admit_all(alice, [raw("$b1", "theirs", sender=BOB)])

        assert (
            await latest_agent_message_snapshot(
                conversation_reader(alice),
                room_id=ROOM,
                thread_id=None,
                sender=ALICE,
            )
            is None
        )

    async def test_a_message_awaiting_refetch_is_never_served(self, alice: PrincipalStore) -> None:
        """The redacted revision is content the sender deleted; absence is the honest answer."""
        await redact_current_edit(alice, edited_body="deleted")

        assert (
            await latest_agent_message_snapshot(
                conversation_reader(alice),
                room_id=ROOM,
                thread_id=None,
                sender=ALICE,
            )
            is None
        )

    async def test_the_read_never_reaches_the_homeserver(self, alice: PrincipalStore) -> None:
        """A hook must not block on Matrix, so an unhydrated conversation answers locally."""
        await admit_all(alice, [raw("$m", "only local", ts=1_000)])
        client = FakeClient(events={"$m": raw("$m", "only local")}, history=[raw("$old", "older", ts=500)])

        snapshot = await latest_agent_message_snapshot(
            conversation_reader(alice, client),
            room_id=ROOM,
            thread_id=None,
            sender=ALICE,
        )

        assert snapshot is not None
        assert snapshot.content["body"] == "only local"
        assert client.history_pages == 0
        assert client.relation_calls == 0

    async def test_a_sender_older_than_the_window_is_not_searched_for(
        self,
        alice: PrincipalStore,
    ) -> None:
        """The read is a bounded status probe, not a walk back through the conversation."""
        await admit_all(
            alice,
            [
                raw("$mine", "mine", ts=1_000),
                *(
                    raw(f"$b{index}", f"theirs {index}", sender=BOB, ts=2_000 + index)
                    for index in range(_LATEST_SENDER_MESSAGE_WINDOW_MESSAGES)
                ),
            ],
        )

        assert (
            await latest_agent_message_snapshot(
                conversation_reader(alice),
                room_id=ROOM,
                thread_id=None,
                sender=ALICE,
            )
            is None
        )

    async def test_a_message_from_before_this_run_still_answers(self, alice: PrincipalStore) -> None:
        """No runtime-start bound is applied here, and that is the decision, not an omission.

        The cache accessor this replaced refused a room-scope answer older than
        the current process, comparing the row's *cache* time against
        ``runtime_started_at``. The projection records what the server said,
        not when this process learned it, so that rule cannot be carried over:
        reinstating it against ``origin_server_ts`` would be a different rule
        wearing the same name, and it would blank this read for every
        conversation that predates a restart.

        A greet-once hook therefore still sees the greeting it posted before
        the restart, which is what "have I already spoken here" should mean.
        A hook that genuinely wants the old boundary can still apply it --
        ``HookContext.runtime_started_at`` is the timestamp and the snapshot
        carries ``origin_server_ts`` -- so the choice belongs to the plugin
        rather than to this read.
        """
        await admit_all(alice, [raw("$greeted", "hello, I am here", ts=1_000)])

        snapshot = await latest_agent_message_snapshot(
            conversation_reader(alice),
            room_id=ROOM,
            thread_id=None,
            sender=ALICE,
        )

        assert snapshot == AgentMessageSnapshot(
            content={"msgtype": "m.text", "body": "hello, I am here"},
            origin_server_ts=1_000,
        )
