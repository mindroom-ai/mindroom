"""Building a conversation from the server, once per membership.

Hydration is the only thing in MindRoom that reads conversation history from
Matrix -- turns, thread tools, and summaries all read the projection it fills;
the one exception is the `matrix_message` tool's room timeline read, which no
conversation in the projection answers -- and it runs at most once per
conversation per membership, except for an explicit
`rewalk` by a caller that must see another runtime's write before sync delivers
it. There is no periodic repair scan and no room-wide fallback: if hydration
fails, the read fails, which is visible. A background repairer that quietly
half-works is not.

The same code path serves three callers — first read of a conversation, the
point refetch owed after the visible revision of a message was redacted, and
the room walk owed after sync skipped a gap it could not rebuild — so there is
exactly one implementation of "ask the server what this looks like now".

The third caller is why hydration runs at all for a conversation that already
has a marker. A skipped gap makes the projection wrong rather than merely
short, and the store answers "not hydrated" for every conversation in a room
with a repairable obligation precisely so the next read comes back here. Repair
happens on that read, or on a lookup of the room's redactions, and nowhere else,
for the same reason nothing else here is a background pass: an unreachable
homeserver should degrade a read that someone is waiting for, not accumulate
retry state nobody is watching.

"Once per membership" is a statement about what a marker discharges, and a
marker only discharges the question its walk answered. A bounded walk answers
"is this conversation recent", which is all a prompt asks. A caller whose
correctness is completeness rather than recency asks a strictly harder
question, reads the same principal's projection, and always arrives second --
so `require_complete` lets it walk past a marker earned under smaller bounds
rather than inherit an answer to a question it did not ask.

The marker therefore records which policy the widest walk here ran under, not
only whether one reached the start. Without that, "walk past a marker earned
under smaller bounds" becomes "walk again on every read" the moment the bounds
already spent are this caller's own, which for a permanently oversized thread
is the entire maximum walk, every time, forever. A policy and not one of its
ceilings, because a caller is defined by all three of its ceilings at once and
two policies can differ on any one of them.

That record is a cost decision and never a proof. A walk that stopped at a
ceiling has not shown that a wider one would stop there too, and pagination
that collapses superseded edits can carry the same policy further tomorrow. It
says only that paying again for a walk no wider than one already tried here is
not worth it; completeness is a separate fact, and export reads that one.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import nio
from nio.api import RelationshipType

from mindroom.event_journal.history_recovery import HistoryRecoveryOutcome, HistoryRecoveryState
from mindroom.event_journal.models import HydrationPolicy, RefreshRequest
from mindroom.event_journal.projection import (
    ProjectedEvent,
    is_newer_revision,
    replacement_target,
    thread_root,
    visible_content,
)
from mindroom.event_journal.reads import PAGE_CONTENT_BUDGET_BYTES
from mindroom.logging_config import get_logger
from mindroom.matrix.event_types import POLL_START_EVENT_TYPES, VISIBLE_MESSAGE_EVENT_TYPES, is_timeline_event
from mindroom.matrix.legacy_media_edits import readable_legacy_file_edit
from mindroom.matrix.message_content import resolve_event_source_content
from mindroom.matrix.polls import parse_poll_start_event_content
from mindroom.matrix.provenance import PROVENANCE_CONTENT_KEYS
from mindroom.matrix.sidecar_content import holds_unresolved_sidecar, without_sidecar_reference
from mindroom.matrix.transport_progress import is_transport_progress_revision, is_unfinished_reply
from mindroom.matrix_content_keys import UNREADABLE_EDIT_NOTICE, UNREADABLE_SIDECAR_NOTICE
from mindroom.matrix_identifiers import has_agent_username, storable_matrix_id
from mindroom.runtime_protocols import SupportsClientConfig  # noqa: TC001
from mindroom.tool_system.events import tool_markers_in_text

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Coroutine, Mapping, Sequence

    from mindroom.event_journal.history_recovery import RoomHistoryRecovery
    from mindroom.event_journal.models import RefreshRequest
    from mindroom.event_journal.views import HydrationView

__all__ = ["HYDRATED_PROMPT_WINDOW_MESSAGES", "ConversationHydrator", "ConversationReadError", "readable_event"]

logger = get_logger(__name__)

# What every page of a recursive walk must report: only that the server
# recursed at all. A server that ignores `recurse` omits the field and returns
# direct children alone, and accepting that would lose every edit hanging off
# a threaded reply.
#
# It cannot also say how deep the walk went. nio checks it on every non-empty
# page and refuses the walk at the first page that falls short, and a refused
# walk fails the read without installing a marker, so the next read walks the
# same tree and fails the same way. A requirement is only safe if every page of
# every walk a server gives meets it, and the servers MindRoom talks to report
# different things under the same name:
#
# - The Tuwunel fork from v1.9.4-mindroom.17 reports the depth its walk
#   reached, the same on every page: 3 normally, and fewer whole levels, down
#   to 0, once a thread passes its walk limits, which a thread never shrinks
#   back under.
# - Older and upstream Tuwunel report the depth of the deepest event on each
#   page, so a page holding only replies reports 0.
# - Synapse reports 3, the depth it recurses to.
#
# Requiring the depth replies' edits sit at would make every thread past the
# fork's limits, and every older-Tuwunel thread with a page of only replies,
# unreadable. Whether a walk reached those edits is judged after it instead, by
# `_walk_reached_reply_edits`.
_REQUIRED_RECURSION_DEPTH = 0
# The depth the edits of a thread's replies sit at. The root's direct
# relations, its replies and its own edits among them, are depth 0.
_REPLY_EDIT_DEPTH = 1

_MESSAGES_PAGE_LIMIT = 100
# How much of a room hydration is for: enough recent logical messages to fill
# the largest prompt the runtime will build, and no more. The projection is a
# prompt view, not a Matrix replica, so "hydrated" means "the window a prompt
# can read is present" rather than "this room is fully mirrored". A caller that
# needs older history than this paginates Matrix directly.
HYDRATED_PROMPT_WINDOW_MESSAGES = 2_000
# Raw Matrix events and logical messages are not the same quantity, and in this
# product they are not even the same order of magnitude: a streamed answer is
# one original followed by a long tail of `m.replace` edits, all of which
# reduce to a single line in a prompt. Counting pages would therefore have
# hydration stop at a window that is mostly edits — a handful of messages in an
# edit-heavy room. The window is counted in logical messages, and this ceiling
# exists only so that one pathological room cannot walk its entire history.
#
# Reaching it means the window is short, and the conversation is still marked
# hydrated. That is the deliberate trade and it is worth being explicit about:
# the marker records that the one-time walk ran to completion, not that a
# particular number of messages exists. Withholding it would re-run a
# twenty-thousand-event walk on every single read of that room, which is a far
# worse outcome than a prompt with less history than its maximum.
_MAX_FETCHED_EVENTS = 20_000
# A separate bound, because it measures a different thing. Deriving it from the
# event ceiling made a room that returns one event per page stop after two
# pages while reporting that it had read twenty thousand events.
#
# A thread walk is a single `room_get_event_relations` call whose pagination
# happens inside nio, which yields events rather than pages, so there is no
# request in it to count. In a thread this bounds the per-message edit lookups
# that follow the walk instead, each of which is at least one request. See
# `_fetch_missed_edits`.
_MAX_MESSAGES_REQUESTS = 400

# Membership can move while a walk is in flight, refusing its install. Retrying
# under the fresh epoch is almost always enough; a room whose membership keeps
# moving is one the bot cannot get a stable view of, and a strict caller is
# better served by an error than by a page it cannot vouch for.
_HYDRATION_EPOCH_ATTEMPTS = 3

# How a homeserver refuses a thread root this account may not see. History
# visibility is judged at the event, so an agent invited after a thread began
# is refused its root on every request: Tuwunel and Synapse answer 404
# ``M_NOT_FOUND``, and ``M_FORBIDDEN`` is the other answer the spec allows.
_HIDDEN_EVENT_ERRCODES = frozenset({"M_NOT_FOUND", "M_FORBIDDEN"})

# The Matrix message fields readers of a stored message use. An attachment holds
# whatever its uploader wrote, and what it resolves to is stored with every
# message naming it, so only these and MindRoom's own namespaced metadata are kept.
# A shown layer has no edit wrapper of its own, so ``m.new_content`` is not one.
_STORED_MESSAGE_FIELDS = frozenset(
    {
        "msgtype",
        "body",
        "format",
        "formatted_body",
        "m.mentions",
        "m.relates_to",
        "url",
        "file",
        "info",
        "filename",
        "geo_uri",
        "org.matrix.msc3245.voice",
        "org.matrix.msc1767.audio",
    },
)
_MINDROOM_KEY_PREFIXES = ("io.mindroom.", "com.mindroom.")


class ConversationReadError(RuntimeError):
    """A conversation's complete content could not be read from the server, so no page was returned."""


def _is_hidden_relations_error(error: nio.RemoteProtocolError) -> bool:
    """Match the errcode in nio's stringified RoomEventRelationsError, not its message body."""
    message = str(error)
    for code in _HIDDEN_EVENT_ERRCODES:
        prefix = f"RoomEventRelationsError: {code}"
        if message == prefix or message.startswith(f"{prefix} "):
            return True
    return False


def _is_redacted(source: Mapping[str, object]) -> bool:
    unsigned = source.get("unsigned")
    return isinstance(unsigned, dict) and "redacted_because" in unsigned


def _redaction_target(event: nio.Event) -> str | None:
    """Return the event one fetched event deletes, if it deletes one.

    A walk meets a deletion in two shapes and both mean the same thing. The
    ``m.room.redaction`` event itself appears in ``/messages`` like any other
    timeline event; nio's schema requires it to name its target, and room
    version 11 moved ``redacts`` into content while servers still serve the
    top-level key over the client-server API, which is what nio parses.

    The other shape is the deleted event itself, which comes back with its
    content stripped and ``redacted_because`` in ``unsigned``. That one carries
    the whole fact on its own, and for a thread walk it is the only shape there
    is: a redaction carries no ``m.relates_to``, so it is not in any relation
    tree. Reading it as a redaction of itself is what makes both walks agree.

    The second shape is confined to events this projection could be storing. A
    redaction preserves its target's ``type``, so the type check is enough to
    say so, and without it a redacted reaction or state event would record a
    redaction of itself -- a durable row naming an event no visible message
    ever had, which deletes nothing and has to be read past forever after.
    """
    if isinstance(event, nio.RedactionEvent):
        # A redaction is never encrypted, so a decrypted one is a sender's claim the homeserver never checked.
        return None if event.decrypted else storable_matrix_id(event.redacts)
    if event.source.get("type") not in VISIBLE_MESSAGE_EVENT_TYPES:
        return None
    return event.event_id if _is_redacted(event.source) else None


def readable_event(
    client: nio.AsyncClient,
    event: nio.BaseEvent,
    unreadable: _UnreadableHistory | None = None,
) -> nio.Event | None:
    """Return one fetched event in the clear, or nothing if it stayed unreadable.

    ``room_get_event_relations`` is why this exists. nio decrypts what
    ``receive_response`` recognizes -- a ``/messages`` chunk, a context
    response, a single fetched event -- but that chain has no branch for a
    relations response, so nio yields those events exactly as they came off the
    wire. In an encrypted room every relation therefore arrives as a
    ``MegolmEvent`` no matter how many keys this device holds, and a
    ``MegolmEvent`` projects to nothing: its ``source`` type is
    ``m.room.encrypted``, not ``m.room.message``.

    The reads nio already decrypts are run through this too. It returns them
    untouched, and the boundary stays one rule instead of a list of which
    responses nio happens to handle -- a list that is only correct until nio's
    chain changes.

    Decrypting can still fail after being attempted, because a key for a
    session this device never received is not going to appear. So the answer is
    "readable or not" rather than "decrypted or not": a caller needs to know an
    event was dropped unread, and none of them can do anything about why.

    ``unreadable``, when given, records each event that stayed unreadable.
    """
    if isinstance(event, nio.MegolmEvent) and not is_timeline_event(event.source):
        return None
    if isinstance(event, nio.MegolmEvent) and client.olm is not None and event.sender_key and event.session_id:
        with contextlib.suppress(nio.EncryptionError):
            event = client.decrypt_event(event)
    if isinstance(event, nio.MegolmEvent):
        readable = None
    else:
        readable = event if isinstance(event, nio.Event) else readable_legacy_file_edit(event)
    if readable is None and unreadable is not None:
        unreadable.add(event)
    return readable


def _projected_from_event(room_id: str, event: nio.Event, *, self_sender: str) -> ProjectedEvent | None:
    """Return the projection view of one fetched event, or nothing.

    A deletion projects as a deletion, under exactly the semantics live
    admission gives one, because the projection is what has to end up the same
    either way. Dropping it instead -- which is what "the server already
    stripped the body" argued for -- left every redaction that happened inside
    a skipped gap unapplied: the original or edit it deleted had already been
    projected from before the gap, and nothing in the walk would otherwise
    remove it before the recovery obligation was settled.

    This bot's own in-flight streaming edits are dropped for the other reason
    the projection exists: they are transport. The same rule runs here and at
    live admission, because a cold read fetches the whole relation tree and
    would otherwise reinstall every progress edit the live path just declined.
    """
    event_type = event.source.get("type")
    if not isinstance(event_type, str) or not is_timeline_event(event.source):
        return None
    content = event.source.get("content")
    content = content if isinstance(content, dict) else {}
    if event_type not in POLL_START_EVENT_TYPES and has_agent_username(event.sender):
        # A fetch stores what sync stores: an agent's reply with its tool markers in its text.
        content = tool_markers_in_text(content)
    redacts = _redaction_target(event)
    if redacts is not None:
        return ProjectedEvent(
            event_id=event.event_id,
            room_id=room_id,
            thread_id=thread_root(content),
            sender=event.sender,
            origin_server_ts=event.server_timestamp,
            content=content,
            replaces_event_id=None,
            redacts_event_id=redacts,
            transaction_id=event.transaction_id,
            event_type=event_type,
        )
    if not content or event_type not in VISIBLE_MESSAGE_EVENT_TYPES:
        return None
    projected = ProjectedEvent(
        event_id=event.event_id,
        room_id=room_id,
        thread_id=thread_root(content),
        sender=event.sender,
        origin_server_ts=event.server_timestamp,
        content=content,
        replaces_event_id=replacement_target(content),
        redacts_event_id=None,
        transaction_id=event.transaction_id,
        event_type=event_type,
    )
    if event_type in POLL_START_EVENT_TYPES:
        return projected if parse_poll_start_event_content(content, event_type) else None
    if is_transport_progress_revision(projected, self_sender=self_sender):
        return None
    return projected


def _is_logical_message(projected: ProjectedEvent) -> bool:
    """Return whether one projection adds a message to a walk's window.

    An edit revises a message and a redaction removes one, so neither is a
    message the window is spent on. Counting a redaction would shorten every
    ordinary walk of a room by however many deletions it has seen. Proof-mode
    recovery ignores the prompt window entirely.
    """
    return projected.replaces_event_id is None and projected.redacts_event_id is None


def _advanced_room_cursor(*, room_id: str, start: str | None, end: str) -> str:
    """Return an advancing room pagination cursor, or fail the stalled walk."""
    if end == start:
        # Neither server MindRoom runs signals exhaustion this way. Tuwunel
        # derives `end` from the last event it returned and so omits it entirely
        # for an empty page; Synapse omits it too, explicitly, when pagination
        # found nothing. A repeated token is therefore a stall, not the start
        # of history.
        #
        # Failing is right, and the earlier reasoning that it was too harsh
        # missed why: returning here would install a hydration marker, and
        # hydration runs once per membership, so a single transient stall would
        # become permanent truncation. Raising leaves the conversation
        # unhydrated, which is the only outcome a later read can still repair.
        msg = f"Homeserver repeated pagination token {start!r} for {room_id!r} instead of advancing"
        raise ConversationReadError(msg)
    return end


def _with_notice(content: Mapping[str, object], notice: str) -> dict[str, object]:
    """Return one revision's content with a notice appended to its body."""
    return {**content, "body": f"{content.get('body', '')}\n\n{notice}"}


@dataclass
class _UnreadableHistory:
    """Bounded diagnostics for fetched events, separate from live E2EE counters."""

    encrypted_events: int = 0
    invalid_events: int = 0
    sessions: set[tuple[str, str]] = field(default_factory=set)
    sessions_limited: bool = False
    # A point refetch's message and its sender, and the newest unreadable event
    # that claims to be that sender's edit of it, as ``(origin_server_ts,
    # event_id)``. An encrypted event's relation is cleartext, so this is known
    # even when its content is not.
    revision_of: tuple[str, str] | None = None
    newest_hidden_revision: tuple[int, str] | None = None

    def __bool__(self) -> bool:
        return bool(self.encrypted_events or self.invalid_events)

    def add(self, event: nio.BaseEvent) -> None:
        """Count one unreadable event without retaining its payload."""
        content = event.source.get("content")
        timestamp = event.source.get("origin_server_ts")
        event_id = event.source.get("event_id")
        if (
            self.revision_of is not None
            and isinstance(content, dict)
            and isinstance(timestamp, int)
            and isinstance(event_id, str)
            and (replacement_target(content), event.source.get("sender")) == self.revision_of
        ):
            revision = (timestamp, event_id)
            if self.newest_hidden_revision is None or is_newer_revision(revision, self.newest_hidden_revision):
                self.newest_hidden_revision = revision
        if not isinstance(event, nio.MegolmEvent) or event.sender_key is None or event.session_id is None:
            self.invalid_events += 1
            return
        self.encrypted_events += 1
        session = (event.sender_key, event.session_id)
        if len(self.sessions) < 100:
            self.sessions.add(session)
        elif session not in self.sessions:
            self.sessions_limited = True

    def describe(self) -> str:
        """Explain unreadability without claiming every crypto failure is a missing key."""
        comparison = ">=" if self.sessions_limited else "="
        summary = (
            f"encrypted_events={self.encrypted_events}, "
            f"encrypted_sessions{comparison}{len(self.sessions)}, invalid_events={self.invalid_events}"
        )
        if self.encrypted_events:
            summary += (
                "; historical encryption keys may be unavailable; these reads are separate from live E2EE counters"
            )
        return summary


@dataclass(frozen=True, slots=True)
class _Walk:
    """What one hydration walk collected, and whether it reached the end.

    ``complete`` says the walk ran out of conversation rather than out of
    allowance. It is not the same statement as the hydration marker, which only
    records that the one-time walk ran: a bounded walk that stopped at the
    prompt window is hydrated and is not complete, and a reader whose
    correctness is completeness rather than recency has to be able to tell those
    apart instead of reading a warm marker as a whole conversation.

    ``unreadable`` says the walk fetched at least one event it could not read,
    which is a different failure from either bound and has to be kept apart
    from both. A walk that stopped at a ceiling knows exactly what it skipped
    and could fetch it by paying more; a walk that could not decrypt an event
    has already paid and still does not know what it holds.

    It forces ``complete`` down, because a conversation missing an event nobody
    could read is not whole. It is kept as its own field anyway, because
    "stopped early" and "read everything and understood some of it" call for
    opposite responses from a point refetch: the first still found the sender's
    newest edit if it found any of theirs, since relations arrive newest first,
    and the second may have dropped exactly the edit it was sent to fetch.

    ``ceiling_reached`` is what lets a point refetch tell those apart, because
    an unreadable event forces ``complete`` down as well. Only the relation
    walk sets it.

    ``stopped_early`` says a bound or a refusal of the thread root's relations
    ended the walk before the conversation did. An unreadable event never stops
    a walk, so a walk that met one and kept going is incomplete without having
    stopped early. Only thread walks set it.
    """

    events: tuple[ProjectedEvent, ...]
    complete: bool
    unreadable: _UnreadableHistory = field(default_factory=_UnreadableHistory)
    ceiling_reached: bool = False
    stopped_early: bool = False


@dataclass(frozen=True, slots=True)
class _ProjectedRoomPage:
    """One bounded room page after transport events become journal events."""

    events: tuple[ProjectedEvent, ...]
    logical_messages: int


@dataclass(frozen=True, slots=True)
class _RecoveryWalk:
    """The terminal facts retained after a streamed recovery walk."""

    exhausted_server: bool
    unreadable: _UnreadableHistory
    superseded: bool = False


def _project_room_page(
    client: nio.AsyncClient,
    room_id: str,
    page: Sequence[nio.BaseEvent],
    *,
    self_sender: str,
    unreadable: _UnreadableHistory,
) -> _ProjectedRoomPage:
    """Project one fetched page without retaining any preceding page."""
    events: list[ProjectedEvent] = []
    logical_messages = 0
    for event in page:
        readable = readable_event(client, event, unreadable)
        projected = None if readable is None else _projected_from_event(room_id, readable, self_sender=self_sender)
        if projected is None:
            continue
        events.append(projected)
        if _is_logical_message(projected):
            logical_messages += 1
    return _ProjectedRoomPage(
        events=tuple(events),
        logical_messages=logical_messages,
    )


@dataclass(frozen=True, slots=True)
class _Revision:
    """The revision of a logical message that is currently on the server."""

    event_id: str
    event_type: str
    origin_server_ts: int
    sender: str
    transaction_id: str | None
    content: Mapping[str, object]


def _is_replacement_of(relation: ProjectedEvent, original: ProjectedEvent) -> bool:
    return (
        relation.replaces_event_id == original.event_id
        and relation.sender == original.sender
        and relation.event_type == original.event_type
    )


def _reduce_current_revision(
    original: ProjectedEvent,
    relations: Sequence[ProjectedEvent],
) -> _Revision:
    """Return the revision the server would show for one logical message.

    Uses the same ordering rule as the live projection, so a refetched message
    and a message built from live events cannot disagree about which edit won.
    """
    winner = original
    for relation in relations:
        if not _is_replacement_of(relation, original):
            continue
        if not is_newer_revision(
            (relation.origin_server_ts, relation.event_id),
            (winner.origin_server_ts, winner.event_id),
        ):
            continue
        winner = relation
    content = visible_content(winner.content)
    # Legacy edits may carry wire provenance only on the wrapper. Keep it when resolving the visible sidecar.
    fallback = {
        key: winner.content[key] for key in PROVENANCE_CONTENT_KEYS if key not in content and key in winner.content
    }
    return _Revision(
        event_id=winner.event_id,
        event_type=winner.event_type,
        origin_server_ts=winner.origin_server_ts,
        sender=winner.sender,
        transaction_id=winner.transaction_id,
        content={**content, **fallback} if fallback else content,
    )


def _edited_by_sender(original: ProjectedEvent, relations: Sequence[ProjectedEvent]) -> bool:
    """Return whether the relations hold an eligible edit of one message by its sender."""
    return any(_is_replacement_of(relation, original) for relation in relations)


@dataclass
class ConversationHydrator:
    """One-time conversation hydration and point refetch against Matrix."""

    store: HydrationView
    # The runtime view rather than a client, because a client does not exist
    # when the bot assembles its collaborators: it arrives at login. This is
    # the same indirection the delivery gateway uses for the same reason.
    runtime: SupportsClientConfig
    # This bot's raw Matrix user ID, the same value live admission compares
    # senders against, so a refetched conversation reduces to what the live
    # projection would have held.
    self_sender: str
    # Which named set of bounds the three ceilings below belong to. It is what
    # a walk writes down about itself, and the three numbers are what the walk
    # actually spends -- recorded as a name because a caller is defined by all
    # three at once, and any single one of them read back later cannot tell two
    # policies apart that differ only on one of the others. A caller whose
    # bounds are not one of these named sets has to name a new policy and rank
    # it, which is the point: the ordering is declared rather than inferred
    # from whichever ceiling happened to get stored.
    policy: HydrationPolicy = HydrationPolicy.PROMPT
    prompt_window_messages: int = HYDRATED_PROMPT_WINDOW_MESSAGES
    max_fetched_events: int = _MAX_FETCHED_EVENTS
    max_requests: int = _MAX_MESSAGES_REQUESTS
    # Whether a marker left by a walk that stopped at a ceiling is good enough.
    #
    # It is for a prompt, and saying so is the whole reason the short-circuit
    # can stay cheap. It is not for a caller whose correctness is completeness,
    # and that caller shares this projection: the principal an export reads is
    # the one the running bot writes, deliberately, because that sharing is what
    # makes a warm export cost no Matrix calls. The consequence was that the
    # prompt path always got there first, so a hydrator configured with larger
    # bounds never once used them and every thread the bot had answered in was
    # unexportable until a rejoin moved the membership epoch.
    require_complete: bool = False
    interactive_projection_ready: Callable[[str], bool] = lambda _room_id: False
    _in_flight: dict[tuple[str, str | None], asyncio.Task[None]] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )
    # Recovery walks are shared per room rather than per conversation, because
    # one room walk repairs the whole room. Kept apart from the conversation
    # tasks rather than squeezed into their key: a recovery and the room
    # conversation are both "this room, no thread", and one of them waiting on
    # the other under a shared key is a deadlock.
    _recoveries: dict[str, asyncio.Task[HistoryRecoveryOutcome]] = field(default_factory=dict, init=False, repr=False)

    async def cancel_pending(self) -> None:
        """Drain private hydration work when its owning export is cancelled."""
        tasks = (*self._in_flight.values(), *self._recoveries.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._in_flight.clear()
        self._recoveries.clear()

    def _client(self) -> nio.AsyncClient:
        """Return the Matrix client, which only exists once the bot has logged in."""
        client = self.runtime.client
        if client is None:
            msg = "Matrix client is not ready for conversation hydration"
            raise RuntimeError(msg)
        return client

    async def repair_room_history(self, room_id: str) -> bool:
        """Install what a sync gap skipped in a room, if a repair is owed, and nothing else.

        Return whether this caller waited for repair, so it knows if it should recheck external authorization.
        """
        recovery = await self.store.room_history_recovery(room_id)
        if recovery is not None and recovery.state is HistoryRecoveryState.REPAIRABLE:
            await self.ensure_hydrated(room_id=room_id, thread_id=None)
            return True
        return False

    async def prove_interactive_prompt(
        self,
        room_id: str,
        question_event_id: str,
        revision_event_id: str,
    ) -> tuple[bool, RoomHistoryRecovery | None, bool]:
        """Return whether the prompt survives, its gap proof, and whether Matrix was read."""
        recovery = await self.store.room_history_recovery(room_id)
        if recovery is None and self.interactive_projection_ready(room_id):
            return True, None, False
        if recovery is not None and recovery.state is HistoryRecoveryState.REPAIRABLE:
            msg = "Interactive question room history recovery is pending"
            raise ConversationReadError(msg)
        # A truncated walk or a restored projection before fresh sync can miss a deletion.
        # Only fetch the original and the exact edit; local claims still decide which edit is current.
        intact = None
        with contextlib.suppress(Exception):
            async with asyncio.timeout(5):
                intact = await self._interactive_prompt_intact(room_id, question_event_id, revision_event_id)
        if intact is None:
            msg = "Unable to verify interactive question events"
            raise ConversationReadError(msg)
        if await self.store.room_history_recovery(room_id) != recovery:
            msg = "Interactive question room history recovery is pending"
            raise ConversationReadError(msg)
        return intact, recovery, True

    async def _interactive_prompt_intact(self, room_id: str, question_id: str, revision_id: str) -> bool:
        client = self._client()
        for event_id in dict.fromkeys((question_id, revision_id)):
            response = await client.room_get_event(room_id, event_id)
            if isinstance(response, nio.RoomGetEventError) and response.status_code == "M_NOT_FOUND":
                return False
            if not isinstance(response, nio.RoomGetEventResponse):
                raise TypeError
            source = response.event.source
            identity = (source.get("event_id"), source.get("room_id", room_id), source.get("sender"))
            if identity != (event_id, room_id, self.self_sender):
                raise ValueError
            if _is_redacted(source) or "redacted_because" in source:
                return False
            event = readable_event(client, response.event)
            if event is None or event.source.get("type") != "m.room.message":
                raise ValueError
            content = event.source.get("content")
            replaces = None if event_id == question_id else question_id
            if not isinstance(content, dict) or not content or replacement_target(content) != replaces:
                raise ValueError
        return True

    async def ensure_hydrated(self, *, room_id: str, thread_id: str | None) -> None:
        """Hydrate a conversation once, sharing one task among concurrent readers.

        Returning means a hydration marker exists for the *current* membership,
        and that is checked rather than assumed. A walk installs nothing when
        membership moved while it was in flight, and the shared task is keyed by
        conversation alone, so a reader that arrives in the new epoch joins the
        old epoch's walk and is handed its result. Both then believed a
        conversation was hydrated when the install had been refused.

        Silently, too: a missing hydration row is not a truncation, so the
        prompt path reads it as a whole conversation and a model answers from a
        page with history missing from behind it. Membership churn is exactly
        when that history matters.

        So each attempt re-checks the durable marker, and a walk refused by the
        epoch it was launched under is retried under the current one. Bounded,
        because membership that keeps moving is a room the bot cannot get a
        stable view of, and failing closed there is the safe direction -- a
        strict caller gets an error instead of a page it cannot vouch for.

        ``require_complete`` adds the one other reason to walk a conversation
        that already has a marker: the marker vouches for a bounded walk and
        this caller cannot use a suffix. That is owed exactly once, and once is
        counted durably rather than in a local variable, because a strict
        caller arrives in a fresh process and a fresh hydrator every time it
        runs. A second pass would re-read the same ceiling and reinstall the
        same marker, and both a thread past the larger bounds and an unknown-gap
        recovery that spent its ceiling are durable cost decisions. Whether the
        deeper walk reached the start is then a fact for the caller to judge,
        not a reason to walk again.
        """
        for _ in range(_HYDRATION_EPOCH_ATTEMPTS):
            recovery = await self.store.room_history_recovery(room_id)
            if recovery is not None and (
                recovery.state is HistoryRecoveryState.REPAIRABLE
                or (
                    recovery.state is HistoryRecoveryState.TRUNCATED
                    and self.require_complete
                    and recovery.attempted_policy_rank < self.policy
                )
            ):
                # Shared per room, so two readers in two threads walk one
                # repairable gap -- or one truncated gap under a wider policy --
                # between them rather than once each.
                await self._shared(
                    self._recoveries,
                    room_id,
                    lambda: self._repair(recovery),  # noqa: B023 - awaited before the next iteration rebinds it
                    name=f"repair_room_history_{room_id}",
                )
                if thread_id is None:
                    # The recovery walked the room conversation and installed
                    # it, under this hydrator's own bounds, so it is also the
                    # deeper walk a strict caller was owed -- and it recorded
                    # those bounds, so the loop's own check sees that. Walking
                    # it again here would fetch the same pages a second time to
                    # reach the same rows.
                    continue
            if await self._hydration_stands(room_id=room_id, thread_id=thread_id):
                return
            await self._shared(
                self._in_flight,
                (room_id, thread_id),
                lambda: self._hydrate(room_id=room_id, thread_id=thread_id),
                name=f"hydrate_conversation_{room_id}",
            )
        if await self.store.conversation_is_hydrated(room_id=room_id, thread_id=thread_id):
            return
        msg = f"Conversation hydration kept losing its membership epoch for {room_id} thread {thread_id}"
        raise ConversationReadError(msg)

    async def _hydration_stands(self, *, room_id: str, thread_id: str | None) -> bool:
        """Return whether the stored marker already answers what this caller asked.

        A prompt asks for recency, and any marker for the current membership
        answers it. A caller that needs the whole conversation asks a strictly
        harder question, and it is satisfied two ways: a walk ran out of
        conversation, or a walk under a policy ranked at least as wide as this
        one already ran and did not. Either way it is one store read.

        The two halves are not the same kind of statement and only the first is
        a guarantee. Reaching the start of the conversation is permanent. A
        spent policy is a cost decision: it does not say a wider walk would get
        no further -- the servers MindRoom runs against collapse superseded
        `m.replace` events out of pagination, so the same policy can carry a
        later walk past a ceiling it hit today -- it says only that paying for
        a walk no wider than one already tried here is not worth it. Which is
        why the caller's own completeness check reads `complete` and this is
        never allowed to stand in for it.

        The second half is still what keeps "owed exactly once" true across
        calls. Without it a thread past even this caller's bounds is walked to
        the same ceiling on every single read -- at export's policy, millions
        of fetched events each time -- because nothing durable distinguishes a
        conversation whose deepest walk has already been spent from one nobody
        walked deeply at all.

        Neither half is `conversation_is_complete`, which also answers no when
        an unknown-gap recovery spent its ceiling. That truncation is real and
        export must still refuse on it, but repeating the same bounded walk on
        every read is not useful.
        """
        if not self.require_complete:
            return await self.store.conversation_is_hydrated(room_id=room_id, thread_id=thread_id)
        coverage = await self.store.conversation_hydration_coverage(room_id=room_id, thread_id=thread_id)
        if coverage is None:
            return False
        return coverage.reached_its_end or coverage.attempted_policy_rank >= self.policy

    async def _shared[Key, Result](
        self,
        running: dict[Key, asyncio.Task[Result]],
        key: Key,
        start: Callable[[], Coroutine[None, None, Result]],
        *,
        name: str,
    ) -> Result:
        """Run one keyed piece of server work, joining whoever is already on it."""
        task = running.get(key)
        if task is None or task.done():
            task = asyncio.create_task(start(), name=name)
            running[key] = task
        try:
            return await asyncio.shield(task)
        finally:
            if running.get(key) is task and task.done():
                del running[key]

    async def _hydrate(self, *, room_id: str, thread_id: str | None) -> None:
        if await self._hydration_stands(room_id=room_id, thread_id=thread_id):
            # A concurrent reader finished this walk while this one was still on
            # its way here. `ensure_hydrated` checks the marker before it awaits
            # anything, but it awaits twice afterwards, and `_shared` can only
            # join a task it can still see -- a finished one has already been
            # dropped. So the durable marker is rechecked here, where it is the
            # last word, rather than trusting arrival order to a walk that costs
            # server requests. This is the contract, not an optimization: a
            # conversation is hydrated at most once per membership epoch.
            #
            # Rechecked against the same question the caller asked, because a
            # marker that only vouches for a bounded walk does not discharge a
            # strict caller's walk any more than it discharged its short-circuit.
            return
        await self._walk_and_install(room_id=room_id, thread_id=thread_id)

    async def rewalk(
        self,
        *,
        room_id: str,
        thread_id: str,
        edits_of: Collection[str] = (),
        unreadable_is_missing: bool,
    ) -> bool:
        """Walk one thread on the server again even though its marker stands, returning whether it was whole.

        The one exception to "once per membership", for a caller that must see
        a write another runtime made moments ago: sync delivers it eventually,
        and this caller cannot wait for eventually. Installing is idempotent and
        coverage only grows, so the walk can only add what the server has now.

        Returning means this walk's events were installed under the current
        membership. An existing marker proves nothing about that, and neither
        does joining a walk that started before the caller asked, so this walk
        is its own and a refused install is retried, then raised. The result is
        this walk's own completeness: the durable marker keeps the widest walk
        ever recorded, which says nothing about whether this one read everything.

        ``edits_of`` names messages whose direct edits are fetched whatever the
        recursive walk returned, because a server may page a reply's edits out
        of that walk, and a caller that must see one message's newest revision
        cannot wait for sync to deliver it.

        ``unreadable_is_missing`` decides what an event this walk could not
        decrypt means for "whole". A caller proving that a thread holds no such
        event counts it as missing; a caller that reads only what it can see,
        as the projection's own readers do, counts it as absent and asks only
        that the walk did not stop early.
        """
        for _ in range(_HYDRATION_EPOCH_ATTEMPTS):
            walk = await self._walk_and_install(room_id=room_id, thread_id=thread_id, edits_of=edits_of)
            if walk is not None:
                return walk.complete if unreadable_is_missing else not walk.stopped_early
        msg = f"Conversation rewalk kept losing its membership epoch for {room_id} thread {thread_id}"
        raise ConversationReadError(msg)

    async def _walk_and_install(
        self,
        *,
        room_id: str,
        thread_id: str | None,
        edits_of: Collection[str] = (),
    ) -> _Walk | None:
        """Walk one conversation and install it, returning the walk, or None if the current membership refused it."""
        epoch = await self.store.membership_epoch(room_id)
        generation = await self.store.projection_generation(room_id)
        walk = (
            await self._fetch_thread(room_id, thread_id, edits_of=edits_of)
            if thread_id is not None
            else await self._fetch_room(room_id)
        )
        if self.require_complete and walk.unreadable:
            msg = (
                f"Could not prove complete readable history for {room_id!r}/{thread_id!r}: "
                f"unreadable events remain ({walk.unreadable.describe()})"
            )
            raise ConversationReadError(msg)
        installed = await self.store.install_hydrated_conversation(
            room_id=room_id,
            thread_id=thread_id,
            events=walk.events,
            complete=walk.complete,
            attempted_policy_rank=self.policy,
            expected_membership_epoch=epoch,
            expected_projection_generation=generation,
        )
        if not installed:
            # Membership moved while the fetch was in flight, so this view is of
            # a room the bot is no longer in the same relationship with.
            logger.info("conversation_hydration_superseded", room_id=room_id, thread_id=thread_id)
            return None
        return walk

    async def _repair(self, recovery: RoomHistoryRecovery) -> HistoryRecoveryOutcome:
        """Walk a repairable room to server exhaustion or a configured ceiling.

        A room walk and not a thread walk, whichever conversation asked. The
        skipped gap is a range of the room's timeline, and ``/messages`` returns
        every event in it -- threaded replies included, each projected under the
        thread it belongs to -- so one walk repairs every conversation the hole
        touched. A thread's relation tree could never prove the same thing: it
        says what that thread contains, not what the room received.

        The prompt window is the wrong bound for this job: a busy room can fill
        it entirely with post-gap tail while the missing interval remains on
        the next page. The proof walk therefore continues to server exhaustion,
        while the raw-event and request ceilings still bound cost.

        Each fetched page is projected and installed before the next request.
        That write claims this exact recovery and membership epoch, so a retry
        may reapply committed pages and either changing fence stops stale work.

        A failure here propagates. The read that triggered it fails visibly, the
        obligation stays repairable, and the next read tries again -- which is the
        same contract every other hydration failure follows, and the reason
        there is no retry state to leak.

        An event the walk fetched but could not read is not such a failure.
        Reaching the start of the room still proves the gap was fetched, and a
        missing key may never arrive, so refusing there would fail every read
        in the room for as long as the key stays missing -- an export of every
        thread included, not only the thread the event belongs to. A new
        encrypted room routinely holds such an event: the owner account encrypts its
        welcome before it has seen the agent's device. Live sync admits an
        undecryptable event without failing any read either.

        What the walk cannot always say is which thread the event belonged to:
        an unreadable edit names only its target and a malformed event names
        nothing. So the settlement records the room conversation as incomplete
        and revokes every thread's marker, and each thread's own next walk
        decides whether it is complete. That walk is also where a caller that
        needs completeness refuses, for exactly the threads that hold an event
        it could not read.
        """
        if await self.store.room_history_recovery(recovery.room_id) != recovery:
            # Another reader already settled this. `_shared` only joins readers
            # that overlap in time: the caller read this obligation before that
            # settlement committed, and by the time it got here the finished
            # task had already been dropped from the map, so there was nothing
            # left to join. Walking anyway pages the entire room a second time
            # for a question that has been answered; the store's exact CAS would
            # refuse to install it, so every request would be spent on nothing.
            #
            # Rechecked here, inside the shared task, rather than at the call
            # site: the durable obligation is the serialization that already exists,
            # and a store read cannot re-enter `_shared` and wait on the task it
            # is running inside.
            #
            # A *different* obligation is superseding for the same reason a stale one
            # is -- a later gap is a different hole and this walk was not
            # launched for it -- and the caller's loop re-reads the obligation.
            logger.info("conversation_history_recovery_already_settled", room_id=recovery.room_id)
            return HistoryRecoveryOutcome.SUPERSEDED
        epoch = await self.store.membership_epoch(recovery.room_id)
        walk = await self._fetch_room_history_recovery(recovery, expected_membership_epoch=epoch)
        if walk.superseded:
            logger.info(
                "conversation_history_recovery_settled",
                room_id=recovery.room_id,
                outcome=HistoryRecoveryOutcome.SUPERSEDED.value,
                recovery_state=recovery.state.value,
                exhausted_server=False,
                unreadable=bool(walk.unreadable),
                walk_complete=False,
            )
            return HistoryRecoveryOutcome.SUPERSEDED
        outcome = await self.store.settle_room_history_recovery(
            recovery,
            exhausted_server=walk.exhausted_server,
            unreadable=bool(walk.unreadable),
            attempted_policy_rank=self.policy,
            expected_membership_epoch=epoch,
        )
        log = logger.info
        if outcome is HistoryRecoveryOutcome.TRUNCATED:
            # Not loss, but not nothing: the room is short until a walk
            # gets further back, and nothing schedules that on its own.
            log = logger.warning
        log(
            "conversation_history_recovery_settled",
            room_id=recovery.room_id,
            outcome=outcome.value,
            recovery_state=recovery.state.value,
            exhausted_server=walk.exhausted_server,
            unreadable=bool(walk.unreadable),
            # Why threads in this room may come back short of full history.
            unreadable_history=walk.unreadable.describe() if walk.unreadable else None,
            walk_complete=walk.exhausted_server and not walk.unreadable,
        )
        return outcome

    async def _fetch_room_history_recovery(
        self,
        recovery: RoomHistoryRecovery,
        *,
        expected_membership_epoch: int,
    ) -> _RecoveryWalk:
        """Fetch and immediately install bounded pages for one exact recovery."""
        logical = 0
        fetched = 0
        pages = 0
        unreadable = _UnreadableHistory()
        exhausted_server = False
        start: str | None = None
        client = self._client()
        while True:
            request_limit = min(_MESSAGES_PAGE_LIMIT, max(self.max_fetched_events - fetched, 0))
            if request_limit == 0:
                break
            response = await client.room_messages(
                recovery.room_id,
                start=start,
                direction=nio.MessageDirection.back,
                limit=request_limit,
            )
            if not isinstance(response, nio.RoomMessagesResponse):
                msg = f"Could not fetch history for {recovery.room_id!r}: {response}"
                raise ConversationReadError(msg)
            pages += 1
            page = response.chunk[:request_limit]
            fetched += len(page)
            projected_page = _project_room_page(
                client,
                recovery.room_id,
                page,
                self_sender=self.self_sender,
                unreadable=unreadable,
            )
            logical += projected_page.logical_messages
            installed = await self.store.install_room_history_recovery_chunk(
                recovery,
                events=projected_page.events,
                expected_membership_epoch=expected_membership_epoch,
            )
            if not installed:
                return _RecoveryWalk(
                    exhausted_server=False,
                    unreadable=unreadable,
                    superseded=True,
                )
            if len(page) < len(response.chunk):
                break
            if not response.end:
                exhausted_server = True
                break
            next_start = _advanced_room_cursor(room_id=recovery.room_id, start=start, end=response.end)
            if fetched >= self.max_fetched_events or pages >= self.max_requests:
                break
            start = next_start
        if not exhausted_server:
            logger.warning(
                "conversation_hydration_ceiling_reached",
                room_id=recovery.room_id,
                requests=pages,
                fetched_events=fetched,
                logical_messages=logical,
                prompt_window_messages=self.prompt_window_messages,
            )
        return _RecoveryWalk(exhausted_server=exhausted_server, unreadable=unreadable)

    async def _fetch_thread(self, room_id: str, thread_id: str, *, edits_of: Collection[str]) -> _Walk:
        """Build one thread from its root and a bounded walk of its relations.

        The room walk's ceilings apply here, but they do not carry over
        mechanically, because a thread has no "paginate backwards until the
        window fills" shape of its own.

        The window still counts logical messages, and the relation walk is what
        it bounds. The root is kept over and above it: a thread that starts at
        its first reply is missing the message the whole thread is about, so it
        is not a message the window is allowed to spend itself on.

        The event ceiling still counts raw relation events, and it is the one
        that matters most here. MindRoom streams by editing, so the relation
        tree of a thread of streamed answers is an order of magnitude larger
        than its logical message count, and all of it used to be accumulated in
        one list and written in one projection transaction.

        The request ceiling has no counterpart in the walk itself. nio
        paginates inside each ``room_get_event_relations`` call and yields
        events, not pages, so there is nothing there to count. The walk is one
        such call. A walk that is not complete, because it stopped at a bound
        or met an unreadable relation, may add one edits-only call for the
        root, and each message the walk left mid-stream gets one edits-only
        call of its own, up to the request ceiling. A walk holding no edit of a
        reply may add one call asking how deep it went, and if it stopped above
        the replies' edits, every reply gets an edits-only call too.
        """
        root = await self._client().room_get_event(room_id, thread_id)
        events: list[ProjectedEvent] = []
        unreadable = _UnreadableHistory()
        root_hidden = False
        if isinstance(root, nio.RoomGetEventResponse):
            readable_root = readable_event(self._client(), root.event, unreadable)
        elif isinstance(root, nio.RoomGetEventError) and root.status_code in _HIDDEN_EVENT_ERRCODES:
            # A root hidden from this account stays hidden, so failing here
            # fails every message in the thread forever. The replies it may
            # see are still the thread, missing its root like an undecryptable
            # one is.
            logger.info("conversation_thread_root_hidden", room_id=room_id, thread_id=thread_id)
            readable_root = None
            root_hidden = True
        else:
            msg = f"Could not fetch thread root {thread_id!r}: {root}"
            raise ConversationReadError(msg)
        root_projected = (
            None
            if readable_root is None
            else _projected_from_event(room_id, readable_root, self_sender=self.self_sender)
        )
        if root_projected is not None:
            events.append(root_projected)
        relations = await self._fetch_relations(
            room_id,
            thread_id,
            window_messages=self.prompt_window_messages,
            unreadable=unreadable,
            root_hidden=root_hidden,
        )
        events.extend(relations.events)
        edits_fetched: frozenset[str] = frozenset()
        root_edits_stopped_early = False
        if (
            root_projected is not None
            and not relations.complete
            and not _edited_by_sender(root_projected, relations.events)
        ):
            # The root sits outside the window, but an early edit of it sorts
            # behind every newer reply, so a walk that stopped short may never
            # reach it. Its direct edits are fetched on their own, so the root
            # is not installed at a stale revision.
            root_edits = await self._fetch_relations(
                room_id,
                thread_id,
                window_messages=None,
                unreadable=unreadable,
                edits_only=True,
            )
            events.extend(root_edits.events)
            edits_fetched = frozenset({thread_id})
            root_edits_stopped_early = root_edits.stopped_early
            if root_edits.ceiling_reached and not _edited_by_sender(root_projected, root_edits.events):
                # Edits arrive newest first, so anyone in the room can push the
                # sender's own past the ceiling with edits of theirs. The root,
                # first in the walk, gets the notice a refetch gives rather than
                # passing as unedited.
                events[0] = replace(
                    root_projected,
                    content=_with_notice(root_projected.content, UNREADABLE_EDIT_NOTICE),
                )
        missed_edits = await self._fetch_missed_edits(
            room_id,
            thread_id,
            events,
            edits_fetched=edits_fetched,
            edits_of=edits_of,
            unreadable=unreadable,
            root_hidden=root_hidden,
        )
        events.extend(missed_edits.events)
        # A thread whose root could not be read is missing the message the whole
        # thread is about, which is the one event this walk refuses to spend its
        # window on precisely because a thread without it is not the thread.
        # Root and relations share diagnostics, classified at their read seam.
        return _Walk(
            events=tuple(events),
            complete=relations.complete and missed_edits.complete and readable_root is not None,
            unreadable=unreadable,
            stopped_early=relations.stopped_early or root_edits_stopped_early or missed_edits.stopped_early,
        )

    async def _fetch_missed_edits(
        self,
        room_id: str,
        thread_id: str,
        events: Sequence[ProjectedEvent],
        *,
        edits_fetched: frozenset[str],
        edits_of: Collection[str],
        unreadable: _UnreadableHistory,
        root_hidden: bool,
    ) -> _Walk:
        """Fetch the direct edits of the messages a thread walk may hold at an old revision.

        A recursive relation walk does not always deliver a message's edits
        before the message, or at all. Tuwunel's paging drops edits of a reply
        whose parent fell on an earlier page and returns others after the
        reply, while its direct-edit lookup for that reply is right. That breaks
        both promises the walk rests on: that the tree is whole, and that
        stopping just after admitting a message keeps its edit tail.

        The damage that matters most has one shape. A streamed reply missing
        its ending is installed at its placeholder or at its wait for a tool
        approval, and prompts drop a placeholder as nothing to read, so a model
        loses the reply instead of reading an older revision of it. The walk
        can see that for free: the newest revision it holds of such a message
        still says the reply is unfinished. Those messages get the lookup the
        root gets, on any server.

        A user's edit of an ordinary message is covered only when the walk
        stopped above the depth replies' edits sit at, which the spec allows a
        server to do as long as it says so. Such a walk holds none of those
        edits, and without the lookups every edited reply would keep its first
        wording. After a walk that did reach them, nothing in a message says an
        edit is missing, so covering it would cost one lookup for every message
        in the window on every server, to repair text that is older rather than
        absent.

        Messages a caller names in ``edits_of`` are looked up on any server,
        right after the unfinished replies.

        Lookups run unfinished replies first, then in walk order, newest first,
        and stop at ``max_requests``, because each is at least one request and
        a missing reply costs a prompt more than an older one. Each walks one
        message's direct edits only and is held to the event ceiling, like the
        root's. On a server whose walk is whole, the only messages that qualify
        are replies still running, waiting for an approval, or cut off for good,
        and a lookup that finds no ending leaves them as the server holds them.
        Stopping at the ceiling, or meeting an edit nobody can read, leaves the
        thread incomplete, because it still holds messages nothing vouched for.
        """
        edits: defaultdict[str, list[ProjectedEvent]] = defaultdict(list)
        for event in events:
            if event.replaces_event_id is not None:
                edits[event.replaces_event_id].append(event)
        messages = [event for event in events if _is_logical_message(event) and event.event_id not in edits_fetched]
        unfinished = [
            message
            for message in messages
            if is_unfinished_reply(_reduce_current_revision(message, edits[message.event_id]).content)
        ]
        unfinished_ids = {message.event_id for message in unfinished}
        # The root's own edits are among its direct relations, which every
        # recursive walk holds.
        replies = [
            message for message in messages if message.event_id not in unfinished_ids and message.event_id != thread_id
        ]
        reached_reply_edits = not replies or await self._walk_reached_reply_edits(
            room_id,
            thread_id,
            events,
            root_hidden=root_hidden,
        )
        requested = [message for message in replies if message.event_id in edits_of]
        others = [] if reached_reply_edits else [message for message in replies if message.event_id not in edits_of]
        lookups = [*unfinished, *requested, *others]
        seen = {event.event_id for event in events}
        found: list[ProjectedEvent] = []
        complete = True
        stopped_early = len(lookups) > self.max_requests
        for message in lookups[: self.max_requests]:
            message_edits = await self._fetch_relations(
                room_id,
                message.event_id,
                window_messages=None,
                unreadable=unreadable,
                edits_only=True,
            )
            complete = complete and message_edits.complete
            stopped_early = stopped_early or message_edits.stopped_early
            for edit in message_edits.events:
                if edit.event_id not in seen:
                    seen.add(edit.event_id)
                    found.append(edit)
        if lookups:
            log = logger.info
            if len(lookups) > self.max_requests:
                complete = False
                log = logger.warning
            log(
                "conversation_hydration_missed_edits_refetched",
                room_id=room_id,
                thread_id=thread_id,
                unfinished_streams=len(unfinished),
                walk_reached_reply_edits=reached_reply_edits,
                edit_lookups=min(len(lookups), self.max_requests),
                edits_found=len(found),
            )
        return _Walk(events=tuple(found), complete=complete, unreadable=unreadable, stopped_early=stopped_early)

    async def _walk_reached_reply_edits(
        self,
        room_id: str,
        thread_id: str,
        events: Sequence[ProjectedEvent],
        *,
        root_hidden: bool,
    ) -> bool:
        """Return whether a thread walk reached the depth its replies' edits sit at.

        A walk holding an edit of a reply has shown that it did, whatever any
        one page reported. Older Tuwunel reports each page's deepest event, so
        a page holding only replies reports 0 although the walk recursed.

        A walk holding no such edit cannot tell a thread nobody edited from a
        walk that stopped above the edits, so the server is asked once, with
        the edits' depth as the requirement: one request instead of a lookup
        of every reply on the servers that did reach them. A server that
        reports one depth for the whole walk answers for all of it. Older
        Tuwunel answers for its first page only, which can send a walk of a
        thread nobody edited to the lookups; they are bounded like any other
        and find nothing to change.
        """
        if any(event.replaces_event_id not in {None, thread_id} for event in events):
            return True
        relations = self._client().room_get_event_relations(
            room_id=room_id,
            event_id=thread_id,
            direction=nio.MessageDirection.back,
            recurse=True,
            minimum_recursion_depth=_REPLY_EDIT_DEPTH,
        )
        try:
            async with contextlib.aclosing(relations):
                await anext(relations, None)
        except nio.InsufficientRecursionDepthError:
            return False
        except nio.RemoteProtocolError as error:
            if root_hidden and _is_hidden_relations_error(error):
                return False
            msg = f"Could not fetch the relations of {thread_id!r} in {room_id!r}: {error}"
            raise ConversationReadError(msg) from error
        return True

    async def _fetch_relations(
        self,
        room_id: str,
        event_id: str,
        *,
        window_messages: int | None,
        unreadable: _UnreadableHistory,
        edits_only: bool = False,
        edit_event_type: str | None = None,
        root_hidden: bool = False,
    ) -> _Walk:
        """Walk the relation tree newest first, filtering by type only for ``edits_only``.

        Filtering by ``m.thread`` would miss the edits and replies hanging off
        thread members, which is exactly the content a conversation is made of.

        Newest first is what makes stopping early safe, and it is asked for
        explicitly rather than inherited from nio's default because the whole
        truncation rests on it. MSC3981 has the server return relations in the
        same topological order ``/messages`` would give for the same direction,
        and an edit is sent after the message it revises, so every edit of a
        message arrives before that message does. The room walk's backwards
        pagination already rests on exactly this and for exactly this reason.
        Not every server keeps this order for a recursive walk, and
        `_fetch_missed_edits` repairs the messages that losing it costs most.

        So the unit the window is applied to is the logical message, and the
        only place the walk may stop for it is the moment one has just been
        admitted: at that point its whole edit tail is already collected, and a
        message can never be installed at a stale revision. The event ceiling
        can stop mid-message, and under this order that direction is the harmless
        one -- it drops an original and keeps edits nothing will claim, rather
        than keeping a message and dropping the edits that supersede it.

        ``window_messages`` is ``None`` for an edits-only lookup, which is one
        logical message and has no window.

        ``edits_only`` walks just the event's direct ``m.replace`` relations.
        That is every relation a reduction of one message reads, and a lookup
        a recursive walk can neither reorder nor drop edits from. If the root's
        ``edit_event_type`` is known, discard replacements of another wire type
        after decryption, not via a server filter that would skip Megolm edits.

        ``root_hidden`` marks a thread root the server already refused to serve.
        A matching relations refusal stops the walk early but preserves any events already read.
        """
        events: list[ProjectedEvent] = []
        admitted = 0
        fetched = 0
        complete = True
        ceiling_reached = False
        stopped_early = False
        client = self._client()
        relations = (
            client.room_get_event_relations(
                room_id=room_id,
                event_id=event_id,
                rel_type=RelationshipType.replacement,
                direction=nio.MessageDirection.back,
            )
            if edits_only
            else client.room_get_event_relations(
                room_id=room_id,
                event_id=event_id,
                direction=nio.MessageDirection.back,
                recurse=True,
                minimum_recursion_depth=_REQUIRED_RECURSION_DEPTH,
            )
        )
        try:
            # Closed explicitly, because every exit below but exhaustion leaves
            # the server mid-tree and nio's generator holding a page it will
            # never be asked for.
            async with contextlib.aclosing(relations):
                async for event in relations:
                    fetched += 1
                    readable = readable_event(client, event, unreadable)
                    if readable is None:
                        # nio hands relations over exactly as they arrived, so
                        # in an encrypted room this is every one of them until
                        # the decryption above succeeds -- and it still is for
                        # any session whose key never reached this device.
                        #
                        # Saying so is what separates a short answer from a
                        # wrong one. Every other reason an event projects to
                        # nothing is a decision this walk made: a reaction, a
                        # state event, this bot's own streaming frames. Those
                        # are events the conversation does not want. An event
                        # that could not be read is one the conversation may
                        # well want, dropped without knowing, and a walk that
                        # kept `complete` through it would install a thread
                        # holding only its root, mark it whole for the entire
                        # membership epoch, and hand that to an export as the
                        # conversation.
                        complete = False
                    else:
                        projected = _projected_from_event(room_id, readable, self_sender=self.self_sender)
                        if projected is not None and edit_event_type in (None, projected.event_type):
                            events.append(projected)
                            if _is_logical_message(projected):
                                admitted += 1
                                if window_messages is not None and admitted >= window_messages:
                                    complete = False
                                    stopped_early = True
                                    break
                    if fetched >= self.max_fetched_events:
                        complete = False
                        ceiling_reached = True
                        stopped_early = True
                        # Said out loud for the same reason the room walk says
                        # it: this is not the window being met, it is a
                        # conversation whose remaining relations cost more than
                        # they are worth to a prompt.
                        logger.warning(
                            "conversation_hydration_ceiling_reached",
                            room_id=room_id,
                            event_id=event_id,
                            fetched_events=fetched,
                            logical_messages=admitted,
                            prompt_window_messages=window_messages,
                        )
                        break
        except nio.InsufficientRecursionDepthError as error:
            msg = (
                f"Homeserver returned related events without reporting a recursion depth "
                f"({error.reported!r}), so it did not honor the recursive request and the "
                f"conversation would be missing indirectly related events"
            )
            raise ConversationReadError(msg) from error
        except nio.RemoteProtocolError as error:
            # nio raises an error response to a relations request from its iterator.
            if root_hidden and _is_hidden_relations_error(error):
                logger.info("conversation_thread_relations_hidden", room_id=room_id, thread_id=event_id)
                return _Walk(events=tuple(events), complete=False, unreadable=unreadable, stopped_early=True)
            msg = f"Could not fetch the relations of {event_id!r} in {room_id!r}: {error}"
            raise ConversationReadError(msg) from error
        return _Walk(
            events=tuple(events),
            complete=complete,
            unreadable=unreadable,
            ceiling_reached=ceiling_reached,
            stopped_early=stopped_early,
        )

    async def _fetch_room(self, room_id: str) -> _Walk:
        """Walk back until this walk's job is done, or the room runs out.

        A server that has run out of history answers with an empty chunk and no
        ``end`` token. That is successful exhaustion, not a failure, and
        treating it as one is what used to leave rooms permanently unready.

        Stopping at the window is the whole point rather than a shortfall: what
        hydration promises is the range a prompt can read, so a room with more
        history than that is hydrated once the window is full. The window is
        measured in logical messages, because that is the unit a prompt is
        built from; an edit does not add a message to it, it revises one.

        There are three ways this stops, and only two of them mean the walk
        finished its job. The third is the event ceiling, which is logged rather
        than raised: the caller gets a shorter conversation, not a failed read.
        """
        events: list[ProjectedEvent] = []
        logical = 0
        fetched = 0
        pages = 0
        unreadable = _UnreadableHistory()
        complete = False
        ceiling_reached = False
        start: str | None = None
        client = self._client()
        while True:
            response = await client.room_messages(
                room_id,
                start=start,
                direction=nio.MessageDirection.back,
                limit=_MESSAGES_PAGE_LIMIT,
            )
            if not isinstance(response, nio.RoomMessagesResponse):
                msg = f"Could not fetch history for {room_id!r}: {response}"
                raise ConversationReadError(msg)
            pages += 1
            remaining = max(self.max_fetched_events - fetched, 0)
            page = response.chunk[:remaining]
            fetched += len(page)
            projected_page = _project_room_page(
                client,
                room_id,
                page,
                self_sender=self.self_sender,
                unreadable=unreadable,
            )
            events.extend(projected_page.events)
            logical += projected_page.logical_messages
            if len(page) < len(response.chunk):
                # A partial page cannot safely advance to its continuation
                # token: that would skip the page suffix we did not retain.
                # It is therefore a bounded, truncated walk.
                ceiling_reached = True
                break
            if logical >= self.prompt_window_messages:
                break
            # An empty page is not exhaustion. The server may filter a page down
            # to nothing and still hand back a continuation token, and the room
            # can hold visible history behind it; only the absent token means
            # there is no more. A token that does not move is refusing to make
            # progress, which is the one shape that could spin forever, because
            # an empty page does not advance the event count either.
            if not response.end:
                # Running out of history is only completeness if the walk
                # could read what it ran through.
                complete = not unreadable
                break
            next_start = _advanced_room_cursor(room_id=room_id, start=start, end=response.end)
            if fetched >= self.max_fetched_events or pages >= self.max_requests:
                ceiling_reached = True
                break
            start = next_start
        if ceiling_reached:
            # Not the window being met, so it is said out loud. A room that
            # reaches this is one where reading further costs more than the
            # older messages are worth to a prompt.
            logger.warning(
                "conversation_hydration_ceiling_reached",
                room_id=room_id,
                requests=pages,
                fetched_events=fetched,
                logical_messages=logical,
                prompt_window_messages=self.prompt_window_messages,
            )
        return _Walk(events=tuple(events), complete=complete, unreadable=unreadable)

    async def refresh(self, request: RefreshRequest) -> int | None:
        """Refetch one logical message whose visible revision was redacted.

        Returns the size of the content the projection now stores for the
        message, 0 once the message is removed, or ``None`` when the projection
        was not updated. ``None`` leaves the message hidden and its refresh
        token durable, so the next strict read tries again rather than serving
        anything stale.
        """
        original = await self._client().room_get_event(request.room_id, request.logical_event_id)
        if not isinstance(original, nio.RoomGetEventResponse):
            logger.info(
                "conversation_refresh_unavailable",
                room_id=request.room_id,
                logical_event_id=request.logical_event_id,
            )
            return None
        readable_original = readable_event(self._client(), original.event)
        if readable_original is None:
            # Unreadable is not deleted, and the branch below would treat it as
            # deleted: an event that projects to nothing is how "the server no
            # longer has this message" arrives here, so an undecryptable one
            # would drop a message that exists and that every other client in
            # the room can still read. Keeping the token instead leaves the
            # message hidden and retries on the next strict read, which is what
            # every other unreachable-server case here already does.
            logger.info(
                "conversation_refresh_unreadable",
                room_id=request.room_id,
                logical_event_id=request.logical_event_id,
            )
            return None
        projected = _projected_from_event(request.room_id, readable_original, self_sender=self.self_sender)
        if projected is None or projected.redacts_event_id is not None:
            # The whole logical message is gone, not just the revision that was
            # on screen, so there is no revision left to reduce to. Dropping the
            # row is the conditional form of that -- it holds the refresh token
            # and membership epoch this request was issued under, which
            # projecting the redaction would bypass.
            return 0 if await self.store.drop_refetched_message(request) else None
        unreadable = _UnreadableHistory(revision_of=(request.logical_event_id, projected.sender))
        # Its direct edits, not its relation tree: they are all the reduction
        # reads, and a recursive walk can drop them.
        relations = await self._fetch_relations(
            request.room_id,
            request.logical_event_id,
            window_messages=None,
            unreadable=unreadable,
            edits_only=True,
            edit_event_type=projected.event_type,
        )
        revision = _reduce_current_revision(projected, relations.events)
        content = await self._resolved_content(revision.event_id, revision.sender, revision.content)
        hidden = unreadable.newest_hidden_revision
        if hidden is not None and is_newer_revision(hidden, (revision.origin_server_ts, revision.event_id)):
            # Only the sender's own edit can replace what is on screen, so no
            # other unreadable relation holds the refetch back. One that would
            # be the newest edit is not passed over silently: the newest
            # readable revision is installed with a notice. Keeping the debt
            # instead would fail every strict read of this conversation for as
            # long as the edit stays unreadable, which its sender alone decides.
            logger.info(
                "conversation_refresh_edit_unreadable",
                room_id=request.room_id,
                logical_event_id=request.logical_event_id,
            )
            content = _with_notice(content, UNREADABLE_EDIT_NOTICE)
        elif (
            relations.ceiling_reached
            and revision.event_id == request.logical_event_id
            and request.revision_event_id != request.logical_event_id
        ):
            # Edits arrive newest first, so a sender's edit found before the
            # ceiling is still their newest. Finding none proves nothing once
            # the screen held an edit, because anyone in the room can push the
            # sender's surviving edits past the ceiling with edits of their
            # own. The original gets the same notice rather than passing as
            # unedited, and the debt still settles: another walk stops there too.
            content = _with_notice(content, UNREADABLE_EDIT_NOTICE)
        return await self.store.install_refetched_revision(
            request,
            revision_event_id=revision.event_id,
            revision_event_type=revision.event_type,
            revision_ts=revision.origin_server_ts,
            revision_sender=revision.sender,
            revision_transaction_id=revision.transaction_id,
            content=content,
        )

    async def _resolved_content(
        self,
        event_id: str,
        sender: str,
        content: Mapping[str, object],
    ) -> Mapping[str, object]:
        """Return one revision's whole text, fetching its sidecar when it has one.

        A message too large for a single Matrix event carries a preview in its
        content and its real text in an attached file, and the projection
        refuses to store the preview. This is where that file is read.

        It happens here, and not at admission, because admission commits before
        nio accepts the sync response: making acceptance wait on a media
        download would let a slow or missing attachment decide whether an event
        counts as received. It happens per refetched message, and not per
        hydrated room, because the caller asking for the text is the one whose
        page size bounds how much of it is worth fetching.

        An attachment that cannot be read settles the debt with the preview and
        a notice that the rest is missing. Keeping the debt instead would fetch
        it again on every strict read and fail each one, so anyone able to post
        a message with an unreadable attachment could keep the conversation
        from ever being read. An edit or redaction still replaces it.
        """
        if not holds_unresolved_sidecar(content):
            return content
        resolved = await resolve_event_source_content(
            {"event_id": event_id, "sender": sender, "content": dict(content)},
            self._client(),
        )
        resolved_content = resolved.get("content")
        if isinstance(resolved_content, dict) and not holds_unresolved_sidecar(resolved_content):
            # An edit's attachment holds the whole edit, so what the message
            # shows is its new content, as settling an unreadable one keeps too.
            return {
                key: value
                for key, value in visible_content(resolved_content).items()
                if key in _STORED_MESSAGE_FIELDS or key.startswith(_MINDROOM_KEY_PREFIXES)
            }
        logger.info(
            "conversation_refresh_sidecar_unresolved",
            event_id=event_id,
        )
        return _with_notice(without_sidecar_reference(content), UNREADABLE_SIDECAR_NOTICE)

    async def resolve_refreshes(self, requests: Sequence[RefreshRequest]) -> None:
        """Repair exactly the messages one read found missing.

        The caller passes the debts from its own page rather than naming a
        conversation, because those are not the same set. Re-selecting from the
        conversation returns the newest debts first and stops at a fixed
        number, so a page containing one older unresolved message behind
        enough newer unrepairable ones would retry the newer ones on every
        read and never once attempt the message it was actually asked for.

        The next strict read is what runs this. There is no background refresh
        worker, so an unreachable homeserver degrades reads instead of building
        up retry state nobody is watching.

        A page lists its debts newest first, and refetching stops once what it
        stored passes the page's content budget. Debts cost that budget nothing
        until resolved, so otherwise one read would download and store every
        attachment its debts name, even when all of them name one large file.
        The read that follows ends its page at or before the last message
        refetched here, leaving the rest as history behind its cursor.
        """
        stored_bytes = 0
        for request in requests:
            if stored_bytes > PAGE_CONTENT_BUDGET_BYTES:
                return
            stored_bytes += await self.refresh(request) or 0
