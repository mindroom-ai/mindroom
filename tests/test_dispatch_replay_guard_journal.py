"""The degraded-history replay guard, which had no tests at all.

When a turn's thread history cannot be read, the ordinary "is there a newer
message from this requester?" check has nothing to read. This guard answers the
same question from the journal's pending set instead, and it is deliberately
one-directional: it suppresses an older turn only on positive proof, so every
way of not knowing lets the older turn run.

The case that matters most here is the one that justifies the branch's only
remaining pair of durable state. "Has this turn finished?" is answered by two
records that live in different tables -- the journal's pending set and the
turn rows -- and they settle at different moments. A turn recorded in the turn
rows and then interrupted before its journal source settles comes back as
a pending row describing work that is already done. Trusting pending alone
would let that finished turn suppress an older one forever, so the guard
consults both.

Deleting that second consultation used to pass the entire suite. These tests
exist so it cannot.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest
import structlog

from mindroom.constants import ORIGINAL_SENDER_KEY, SOURCE_KIND_KEY, VISIBLE_ROUTER_VOICE_ECHO_KEY
from mindroom.dispatch_handoff import PreparedIngress
from mindroom.dispatch_replay_guard import (
    has_newer_answered_thread_turn,
    has_newer_unresponded_in_thread,
    has_newer_unresponded_journal_thread_event,
)
from mindroom.dispatch_source import (
    EXTERNAL_TRIGGER_SOURCE_KIND,
    HOOK_DISPATCH_SOURCE_KIND,
    MESSAGE_SOURCE_KIND,
    SCHEDULED_SOURCE_KIND,
    TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
    source_kind_from_content,
)
from mindroom.event_journal import turn_rows
from mindroom.event_journal.models import EventClass, EventKind, InboundEvent, JournalEvent
from mindroom.event_journal.projection import ProjectedEvent
from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
from mindroom.turn_record import TurnRecord
from tests.journal_helpers import answer_journal_source
from tests.support.turn_inputs import make_ingress_facts

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    from mindroom.event_journal.store import EventJournalStore, PrincipalStore
    from mindroom.turns.facts import IngressFacts

pytestmark = pytest.mark.asyncio

ROOM = "!room:example.org"
THREAD = "$thread-root"
ALICE = "@alice:example.org"
BOB = "@bob:example.org"
OLDER = "$older"
NEWER = "$newer"
MANAGED = "@steward:example.org"


def _classify(
    sender: str,
    source: Mapping[str, object],
    *,
    requester_for: Mapping[str, str] | None = None,
) -> IngressFacts:
    """Classify a stored event from a trusted sender: content says its kind, an echo flag marks a router echo."""
    content = source.get("content")
    content = content if isinstance(content, dict) else {}
    echo = content.get(VISIBLE_ROUTER_VOICE_ECHO_KEY) is True
    return make_ingress_facts(
        sender,
        source_kind=source_kind_from_content(content) or MESSAGE_SOURCE_KIND,
        requester_user_id=(requester_for or {}).get(sender, sender),
        original_sender=sender if echo else None,
        sender_entity_name="router" if echo else None,
    )


async def _for_bob(_event_id: str, source: Mapping[str, object], _facts: IngressFacts) -> bool:
    """Stand in for the agent's mention check: a message that opens with ``@bob`` is for Bob alone."""
    content = source.get("content")
    return isinstance(content, dict) and str(content.get("body", "")).startswith("@bob")


def _older_turn(*, timestamp: int | None = 1_000) -> PreparedIngress:
    """Return the turn whose right to run is under question."""
    return PreparedIngress(
        sender=ALICE,
        event_id=OLDER,
        body="the older question",
        source={"content": {"msgtype": "m.text", "body": "the older question"}},
        server_timestamp=timestamp,
    )


def _pending(
    *,
    event_id: str = NEWER,
    sender: str = ALICE,
    body: str = "the newer question",
    origin_server_ts: int = 2_000,
    voice_echo: bool = False,
) -> JournalEvent:
    """Return one unsettled journal event newer than the turn under question, or the router's echo of one."""
    content: dict[str, object] = {"msgtype": "m.text", "body": body}
    if voice_echo:
        content[VISIBLE_ROUTER_VOICE_ECHO_KEY] = True
    return JournalEvent(
        event_id=event_id,
        room_id=ROOM,
        thread_id=THREAD,
        kind=EventKind.MESSAGE,
        sender=sender,
        origin_server_ts=origin_server_ts,
        source={"sender": sender, "content": content},
        receipt_order=1,
    )


@dataclass
class _PendingTurns:
    """The journal's pending set, or a journal that cannot be read."""

    events: tuple[JournalEvent, ...] = ()
    error: Exception | None = None
    calls: int = 0

    async def pending_thread_events_after(
        self,
        *,
        room_id: str,
        thread_id: str,
        after_origin_server_ts: int,
        excluding_event_id: str,
        limit: int = 64,
    ) -> tuple[JournalEvent, ...]:
        """Return unsettled events newer than a timestamp, honouring the filters."""
        del limit
        self.calls += 1
        if self.error is not None:
            raise self.error
        return tuple(
            event
            for event in self.events
            if event.room_id == room_id
            and event.thread_id == thread_id
            and event.origin_server_ts > after_origin_server_ts
            and event.event_id != excluding_event_id
        )

    async def pending_among(self, event_ids: Collection[str]) -> frozenset[str]:
        """Return which of these events are in the pending set."""
        return frozenset(event_ids) & {event.event_id for event in self.events}


async def _guard(
    pending_turns: _PendingTurns,
    *,
    event: PreparedIngress | None = None,
    handled_event_ids: Collection[str] = (),
    may_be_superseded_by_newer_requester_turn: bool = True,
    thread_id: str | None = THREAD,
    requester_for: Mapping[str, str] | None = None,
) -> bool:
    """Run the guard with the smallest collaborators that answer honestly."""
    resolved_event = event if event is not None else _older_turn()

    return await has_newer_unresponded_journal_thread_event(
        room_id=ROOM,
        event=resolved_event,
        run_identity=(ALICE, None),
        thread_id=thread_id,
        may_be_superseded_by_newer_requester_turn=may_be_superseded_by_newer_requester_turn,
        pending_turns=pending_turns,  # type: ignore[arg-type]
        classify=lambda sender, source: _classify(sender, source, requester_for=requester_for),
        is_handled=AsyncMock(side_effect=lambda event_ids: frozenset(event_ids) & frozenset(handled_event_ids)),
        for_another_participant=_for_bob,
        has_command_claim=AsyncMock(return_value=False),
        logger=structlog.get_logger("test"),
        # ``Any`` only to satisfy the structlog stub's bound-logger type.
    )  # type: ignore[no-any-return]


@pytest.mark.parametrize(
    ("sender", "body", "handled", "echo", "voice", "expected"),
    [
        (ALICE, "new question", False, False, False, True),
        (BOB, "new question", False, False, False, False),
        (ALICE, "new question", True, False, False, False),
        (ALICE, "new question", False, True, False, False),
        (ALICE, "!help", False, False, False, False),
        (ALICE, "!help", False, False, True, True),
        (ALICE, "", False, False, False, True),
        (ALICE, "@bob what do you think?", False, False, False, False),
    ],
)
async def test_history_and_journal_share_requester_turn_eligibility(
    sender: str,
    body: str,
    handled: bool,
    echo: bool,
    voice: bool,
    expected: bool,
) -> None:
    """Both evidence sources apply the same requester, echo, ledger, addressing, and command policy."""
    pending = _pending(sender=sender, body=body, voice_echo=echo)
    if voice:
        pending.source["content"][SOURCE_KIND_KEY] = "voice"
    pending_turns = _PendingTurns(events=(pending,))
    visible = ResolvedVisibleMessage(
        sender=sender,
        body=body,
        timestamp=pending.origin_server_ts,
        event_id=NEWER,
        content=pending.source["content"],
        thread_id=THREAD,
        latest_event_id=NEWER,
    )
    from_history = await has_newer_unresponded_in_thread(
        _older_turn(),
        (ALICE, None),
        [visible],
        may_be_superseded_by_newer_requester_turn=True,
        pending_turns=pending_turns,  # type: ignore[arg-type]
        classify=_classify,
        is_handled=AsyncMock(side_effect=lambda event_ids: frozenset(event_ids) if handled else frozenset()),
        for_another_participant=_for_bob,
        has_command_claim=AsyncMock(return_value=False),
        logger=structlog.get_logger("test"),
    )
    from_journal = await _guard(
        pending_turns,
        handled_event_ids={NEWER} if handled else (),
    )
    assert from_history is expected
    assert from_journal is expected


class TestTheTwoRecordsAreBothConsulted:
    """Why "is this turn finished?" needs the turn rows as well as the journal."""

    async def test_a_pending_event_already_in_the_ledger_does_not_suppress(self) -> None:
        """The interruption window between the two records, made concrete.

        The newer turn ran and was recorded in the turn rows, then
        the process died before its journal source settled. It comes back as a
        pending row that describes finished work. If the guard trusted the
        journal alone it would read that row as "a newer question is still
        waiting" and refuse to run the older turn -- not once, but on every
        replay, because nothing will ever settle it into an answer.
        """
        pending_turns = _PendingTurns(events=(_pending(),))

        suppressed = await _guard(pending_turns, handled_event_ids={NEWER})

        assert suppressed is False

    async def test_a_pending_event_absent_from_the_ledger_does_suppress(self) -> None:
        """The mirror, so the test above cannot pass by never suppressing.

        Same pending row, same everything, except that the ledger has never
        heard of it. Now it really is an unanswered newer question, and the
        older turn is the one that should stand aside.
        """
        pending_turns = _PendingTurns(events=(_pending(),))

        suppressed = await _guard(pending_turns, handled_event_ids=set())

        assert suppressed is True


class TestOnlyTheRequestersOwnNewerTurnCounts:
    """Whose turn an event is cannot be decided from a column."""

    async def test_a_newer_turn_from_someone_else_does_not_suppress(self) -> None:
        """Another participant talking is not this requester superseding themselves."""
        pending_turns = _PendingTurns(events=(_pending(sender=BOB),))

        assert await _guard(pending_turns) is False

    async def test_a_relayed_turn_is_attributed_to_the_person_behind_it(self) -> None:
        """A relay's own Matrix ID is not the requester; the metadata says who is.

        Without this the guard would compare against the bridge or relay
        account and never find the requester's own newer message.
        """
        pending_turns = _PendingTurns(events=(_pending(sender=BOB),))

        assert await _guard(pending_turns, requester_for={BOB: ALICE}) is True

    async def test_a_router_voice_echo_is_not_a_turn(self) -> None:
        """The echo is a display artifact of the turn, not a second question."""
        pending_turns = _PendingTurns(events=(_pending(voice_echo=True),))

        assert await _guard(pending_turns) is False

    async def test_a_newer_command_is_not_a_turn_that_owes_an_answer(self) -> None:
        """A command leaves dispatch long before a response would be owed."""
        pending_turns = _PendingTurns(events=(_pending(body="!help"),))

        assert await _guard(pending_turns) is False


class TestEveryWayOfNotKnowingLetsTheOlderTurnRun:
    """The guard acts on proof, so its failure direction is fixed."""

    async def test_an_unreadable_journal_does_not_suppress(self) -> None:
        """A guard that suppressed on error would drop turns whenever it broke."""
        pending_turns = _PendingTurns(error=RuntimeError("journal unavailable"))

        assert await _guard(pending_turns) is False

    async def test_an_empty_pending_set_does_not_suppress(self) -> None:
        """Nothing newer is pending, so there is nothing to stand aside for."""
        assert await _guard(_PendingTurns()) is False

    async def test_a_turn_outside_a_thread_is_never_suppressed(self) -> None:
        """The query is thread-scoped, so a roomwide turn has nothing to ask."""
        pending_turns = _PendingTurns(events=(_pending(),))

        assert await _guard(pending_turns, thread_id=None) is False
        assert pending_turns.calls == 0, "the journal was queried without a thread to query"

    async def test_a_turn_with_no_timestamp_is_never_suppressed(self) -> None:
        """Being newer is meaningless without one, and guessing would be worse."""
        pending_turns = _PendingTurns(events=(_pending(),))

        assert await _guard(pending_turns, event=_older_turn(timestamp=None)) is False
        assert pending_turns.calls == 0

    async def test_a_turn_that_cannot_be_superseded_is_never_suppressed(self) -> None:
        """The caller has already decided this turn stands on its own."""
        pending_turns = _PendingTurns(events=(_pending(),))

        assert await _guard(pending_turns, may_be_superseded_by_newer_requester_turn=False) is False
        assert pending_turns.calls == 0


class TestTheQueryIsAskedForTheRightWindow:
    """The filters the guard delegates to SQL still have to be the right ones."""

    async def test_the_turn_under_question_is_excluded_from_its_own_answer(self) -> None:
        """Its own pending row must not read as a newer turn than itself."""
        own_row: Any = _pending(event_id=OLDER, origin_server_ts=2_000)
        pending_turns = _PendingTurns(events=(own_row,))

        assert await _guard(pending_turns) is False

    async def test_an_older_pending_event_is_not_newer(self) -> None:
        """Ordering is by origin timestamp, and the query is asked for one side."""
        pending_turns = _PendingTurns(events=(_pending(origin_server_ts=500),))

        assert await _guard(pending_turns) is False


async def _admit_answer_candidate(
    principal: PrincipalStore,
    *,
    event_id: str,
    sender: str,
    body: str,
    kind: EventKind,
    timestamp: int = 2_000,
    thread_id: str | None = THREAD,
) -> None:
    content = {"body": body, "msgtype": "m.image" if kind is EventKind.MEDIA else "m.text"}
    await principal.admit(
        InboundEvent(event_id, ROOM, thread_id, kind, EventClass.ACTIONABLE, sender, timestamp, {"content": content}),
        ProjectedEvent(
            event_id,
            ROOM,
            thread_id,
            sender,
            timestamp,
            content,
            replaces_event_id=None,
            redacts_event_id=None,
        )
        if kind in {EventKind.MESSAGE, EventKind.MEDIA}
        else None,
    )


def _classify_answer(sender: str, source: Mapping[str, object]) -> IngressFacts:
    content = source["content"]
    assert isinstance(content, dict)
    original = content.get(ORIGINAL_SENDER_KEY) if sender == MANAGED else None
    return replace(
        make_ingress_facts(
            sender,
            source_kind=(source_kind_from_content(content) or MESSAGE_SOURCE_KIND)
            if sender == MANAGED
            else MESSAGE_SOURCE_KIND,
            requester_user_id=original or sender,
            original_sender=original,
            original_sender_is_human=original is not None,
            sender_entity_name="router" if sender == MANAGED else None,
        ),
        physical_sender_is_human=sender != MANAGED,
    )


@pytest.mark.parametrize(
    ("case", "mutation"),
    [
        ("answered", ""),
        ("thread-root", ""),
        ("mixed-scope-batch", ""),
        ("routed", ""),
        ("routed-thread-root", ""),
        ("routed-outside-thread", ""),
        ("routed-older-original", ""),
        ("routed-equal-original", ""),
        ("unverified-route", "DELETE FROM reply_span_sources WHERE role = 'discovery'"),
        ("redacted-discovery", "INSERT INTO event_redactions VALUES ('general', '!room:example.org', '$original')"),
        ("ignored", ""),
        ("failed", "UPDATE reply_messages SET state = 'failed'"),
        ("cancelled", "UPDATE reply_messages SET state = 'cancelled'"),
        ("suppressed", "UPDATE reply_spans SET outcome = 'suppressed'"),
        ("unacknowledged", "UPDATE matrix_delivery_outbox SET acknowledged_event_id = NULL"),
        ("retired", "UPDATE matrix_delivery_outbox SET retired = 1"),
        ("stale-epoch", "UPDATE matrix_delivery_outbox SET membership_epoch = membership_epoch + 1"),
        ("failed-run", "UPDATE matrix_delivery_outbox SET result_json = '{\"run_succeeded\": false}'"),
        ("non-boolean-result", "UPDATE matrix_delivery_outbox SET result_json = '{\"run_succeeded\": 1}'"),
        ("other-thread", "UPDATE reply_messages SET thread_id = '$elsewhere'"),
        ("redacted", "INSERT INTO event_redactions VALUES ('general', '!room:example.org', '$newer')"),
        ("started-command", "UPDATE turns SET command_execution_started = TRUE"),
        ("goal", "UPDATE turn_sources SET disposition = 'goal'"),
        ("goal-resume", "UPDATE turn_sources SET disposition = 'goal_resume'"),
        ("other-requester", "UPDATE turns SET requester_id = '@bob:example.org'"),
        ("other-speaker", "UPDATE turn_sources SET speaker = '@bob:example.org'"),
        ("no-attribution", "UPDATE turn_sources SET sender = NULL"),
        ("equal", "UPDATE journal_events SET origin_server_ts = 1000"),
        ("older", "UPDATE journal_events SET origin_server_ts = 999"),
        ("expired", "UPDATE visible_messages SET content_json = NULL"),
        ("missing", "DELETE FROM visible_messages"),
        ("unreadable", "UPDATE visible_messages SET content_json = '{'"),
        ("voice-echo", ""),
        (SCHEDULED_SOURCE_KIND, ""),
        (EXTERNAL_TRIGGER_SOURCE_KIND, ""),
        (HOOK_DISPATCH_SOURCE_KIND, ""),
        ("goal-text", ""),
        ("command-text", ""),
        ("claimed-command", ""),
        ("own-source", ""),
        ("db-error", ""),
    ],
    ids=lambda case: case if case and not case.startswith(("UPDATE", "INSERT", "DELETE")) else None,
)
async def test_answered_thread_turn_supersession(journal_store: EventJournalStore, case: str, mutation: str) -> None:
    """An ACK alone isn't enough: require successful delivery of the same requester's newer prompt."""
    turns = journal_store.turn_records("general")
    principal = journal_store.principal("general@alice")
    routed = case.startswith("routed") or case in {"unverified-route", "redacted-discovery"}
    automated = case in {SCHEDULED_SOURCE_KIND, EXTERNAL_TRIGGER_SOURCE_KIND, HOOK_DISPATCH_SOURCE_KIND}
    managed = routed or automated or case == "voice-echo"
    body = {"goal-text": "/goal resume", "command-text": "!help"}.get(case, "newer prompt")
    mixed = case == "mixed-scope-batch"
    event_id = THREAD if case == "thread-root" else NEWER
    discovery_id = THREAD if case == "routed-thread-root" else "$original"
    await _admit_answer_candidate(
        principal,
        event_id=event_id,
        sender=MANAGED if managed else ALICE,
        body=body,
        kind=EventKind.MEDIA if mixed else EventKind.ROUTE if routed else EventKind.MESSAGE,
        thread_id=None if mixed or case == "thread-root" else THREAD,
    )
    if mixed:
        # The reply was posted in the thread of the older caption, not of this separate top-level upload.
        await _admit_answer_candidate(
            principal,
            event_id="$caption",
            sender=ALICE,
            body="older caption",
            kind=EventKind.MESSAGE,
            timestamp=900,
        )
    if routed:
        await _admit_answer_candidate(
            principal,
            event_id=discovery_id,
            sender=ALICE,
            body=body,
            kind=EventKind.MESSAGE,
            timestamp={"routed-older-original": 900, "routed-equal-original": 1_000}.get(case, 1_500),
            thread_id=None if case in {"routed-thread-root", "routed-outside-thread"} else THREAD,
        )
    if case == "ignored":
        await turns.write(turn_rows.record_turn, TurnRecord.create([NEWER], requester_id=ALICE), room_id=ROOM)
        await principal.settle(NEWER)
    else:
        await answer_journal_source(
            principal,
            turns,
            event_id=event_id,
            room_id=ROOM,
            thread_id=THREAD,
            requester_id=ALICE,
            discovery_event_id=discovery_id if routed else None,
            other_event_ids=("$caption",) if mixed else (),
        )
    if automated or case == "voice-echo":
        content = {
            "body": body,
            SOURCE_KIND_KEY: case if automated else TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
            ORIGINAL_SENDER_KEY: ALICE,
            VISIBLE_ROUTER_VOICE_ECHO_KEY: case == "voice-echo",
        }
        await turns.backend.write(
            lambda tx: tx.execute("UPDATE visible_messages SET content_json = ?", (json.dumps(content),)),
        )
    if mutation:
        await turns.backend.write(lambda tx: tx.execute(mutation))
    assert not await principal.is_pending(event_id)
    assert await has_newer_answered_thread_turn(
        agent_name="general",
        room_id=ROOM,
        thread_id=THREAD,
        event_id=OLDER,
        source_timestamp_ms=1_000,
        run_identity=(ALICE, None),
        exclude_event_ids=(NEWER,) if case == "own-source" else (),
        pending_turns=AsyncMock(
            answered_thread_turn_sources_after=AsyncMock(side_effect=RuntimeError("journal unavailable")),
        )
        if case == "db-error"
        else principal,
        classify=_classify_answer,
        has_command_claim=AsyncMock(return_value=case == "claimed-command"),
        logger=structlog.get_logger("test"),
    ) is (case in {"answered", "routed", "thread-root", "routed-thread-root"})
