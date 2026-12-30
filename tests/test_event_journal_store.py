"""Backend-neutral contract for the event journal, projection, and outbox.

Every test here runs on SQLite and on PostgreSQL. A rule that holds on only one
backend is a rule MindRoom does not actually have.

The exceptions are the contention tests, which ask what two connections do to
the same row. SQLite has no second connection *in this process* to ask that of
-- the backend is one process behind one writer -- so running them there would
prove only that the fixture took turns. They take the PostgreSQL-only
``rival_stores`` fixture, which is where that is spelled out.

SQLite contention across processes needs a separate interpreter, which
``test_event_journal_store_subprocess.py`` uses to verify the database-level busy timeout.
CLI exports use the running API and create no second writer.
"""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import threading
import time
import tracemalloc
import uuid
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, suppress
from dataclasses import MISSING, asdict, dataclass, field, fields, replace
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar, cast

import pytest
import pytest_asyncio

from mindroom import reply_lifecycle as rl
from mindroom.constants import SOURCE_KIND_KEY
from mindroom.dispatch_source import (
    EXTERNAL_TRIGGER_SOURCE_KIND,
    MESSAGE_SOURCE_KIND,
    REACTIVE_TRIGGER_SOURCE_KIND,
    SCHEDULED_SOURCE_KIND,
    SILENT_SCHEDULE_SOURCE_KIND,
    TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
    ScheduledHistoryBudget,
)
from mindroom.event_journal import (
    approval_calls,
    journal,
    outbox,
    reads,
    reply_messages,
    reply_spans,
    room_claims,
    sqlite_backend,
    turn_rows,
)
from mindroom.event_journal.approval_calls import ApprovalCall, ApprovalDecision, CallKey, approval_arguments_digest
from mindroom.event_journal.approval_cards import ApprovalCardReservation, ApprovalDecisionMetadata
from mindroom.event_journal.approval_continuations import ApprovalContinuation, ApprovalFailure, ApprovalMemoryTurn
from mindroom.event_journal.approval_signals import ApprovalSignals, EndedApproval, PausedReply
from mindroom.event_journal.history_recovery import HistoryRecoveryOutcome
from mindroom.event_journal.identity import (
    agent_of_principal,
    delivery_transaction_id,
    encode_thread_id,
    journal_principal_id,
)
from mindroom.event_journal.models import (
    AdmissionResult,
    ConversationCursor,
    DeliveryAcknowledgement,
    DepartureSource,
    EventClass,
    EventKind,
    InboundEvent,
    IngestionBatchAdmission,
    IngestionBatchValidationError,
    IngestionConsumer,
    IngestionConsumerBindingError,
    IngestionRecordAdmission,
    IngestionRecordDisposition,
    SemanticConsumer,
)
from mindroom.event_journal.offloading import ThreadOffload, settled
from mindroom.event_journal.projection import ProjectedEvent
from mindroom.event_journal.reads import _CONVERSATION_CURSOR_CLAUSE, _ROOM_CURSOR_CLAUSE, _ROOM_UNTIL_CLAUSE
from mindroom.event_journal.replies import ApprovalEnded, PreparedReplyRow, ReplyRowRequest
from mindroom.event_journal.schema import (
    POSTGRES_DIALECT,
    SQLITE_DIALECT,
    render,
    schema_statements,
)
from mindroom.event_journal.sqlite_backend import SqliteBackend
from mindroom.event_journal.store import EventJournalStore
from mindroom.history.types import HistoryScope
from mindroom.interactive_models import InteractivePrompt, InteractiveSelection, interactive_prompt_content
from mindroom.matrix.event_types import POLL_START_EVENT_TYPES
from mindroom.matrix.polls import PollAnswer, PollStart, build_poll_start_content
from mindroom.matrix_content_keys import ROUTE_EVENT_TYPE, SCHEDULED_TASK_ID_KEY, SILENT_SCHEDULE_RUN_CONTENT_KEY
from mindroom.reply_lifecycle import ApprovalFailureKind, ReplyState
from mindroom.reply_lifecycle import WriteStage as DeliveryStage
from mindroom.response_sources import ResponseSources
from mindroom.turn_origin import TurnIntent
from mindroom.turn_record import TurnRecord
from mindroom.turn_restrictions import (
    _MALFORMED_TURN_RESTRICTIONS,
    AUTOMATION_WRITE_CAPABILITY,
    SCRIPT_CHECK_WRITE_CAPABILITY,
    UNRESTRICTED,
    GitHubPRScope,
    TurnRestrictions,
)
from tests.approval_card_helpers import card_is_terminal, pending_card, resolve_card_event, terminal_edit
from tests.approval_continuation_helpers import advance_continuation, approval_continuation, claim_continuation
from tests.journal_helpers import PlanRecorder, membership_position, record_room_history_recovery, sqlite_plan_database
from tests.journal_membership_helpers import admit_room_membership
from tests.reply_span_helpers import (
    pause_shown_reply,
    paused_for_approval,
    reply_shown_for_approval,
    reply_span,
    seed_finished_reply,
)
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.support.postgres import postgres_journal_schema_url, trace_protocol

if TYPE_CHECKING:
    from collections.abc import (
        AsyncGenerator,
        Awaitable,
        Callable,
        Iterable,
        Iterator,
        Mapping,
        Sequence,
    )
    from pathlib import Path

    from mindroom.event_journal.backend import Backend, Operation, Transaction
    from mindroom.event_journal.history_recovery import RoomHistoryRecovery
    from mindroom.event_journal.models import ConversationPage, RefreshRequest
    from mindroom.event_journal.postgres_backend import PostgresBackend
    from mindroom.event_journal.store import PrincipalStore
    from mindroom.event_journal.write_queue import WriteOutcome

pytestmark = pytest.mark.asyncio

ROOM = "!room:example.org"
# The account that sends an approval card, whose departure denies it.
CARD_SENDER = "code@shared"
OTHER_ROOM = "!other:example.org"
ALICE = "@alice:example.org"
BOB = "@bob:example.org"

# How long an await that must not finish yet is given to finish anyway before
# the test concludes it cannot. Paid in full only when the backend is correct,
# which is why it is small: an implementation that releases early gets there in
# microseconds, so no plausible machine turns a real failure into a pass.
_MUST_NOT_FINISH_SECONDS = 0.25
# The pause an operation leaves between the statements it holds a connection
# with. Short next to anything it is racing, long enough to cost no core.
_STATEMENT_GAP_SECONDS = 0.001
# More writes at once than the writer queue used to be bounded at, because the
# bound is what decided how many a close could reach. A close that answers only
# what it dequeues wakes one parked producer per entry, so any count at or
# below the old bound of 512 passes against the bug that stranded the rest.
_WRITES_OUTNUMBERING_THE_OLD_QUEUE_BOUND = 1_100
# One transaction this small is independent of the one-million-message export
# ceiling. The tests feed one more event than the bound so moving the complete
# loop back into one write is a directly observed failure, not a timing
# inference.
_HYDRATION_TRANSACTION_EVENT_LIMIT = 256
_EVENTS_SPANNING_TWO_HYDRATION_CHUNKS = _HYDRATION_TRANSACTION_EVENT_LIMIT + 1
# What one conversation page may take in memory at worst. Every agent in a room
# reads the thread at once, inside one process with a 2 GiB limit.
_MOST_ONE_PAGE_MAY_DECODE_TO = 100 * 1024 * 1024
# SQLite's OPFLAG_BYTELENARG: a column read only for its byte length, which the
# record header already holds, so the value itself is never loaded.
_SQLITE_BYTE_LENGTH_ONLY_COLUMN_READ = 0xC0


def _nested_empty_containers(depth: int) -> object:
    """Return an empty object wrapped in ``depth`` single-item lists."""
    nested: object = {}
    for _depth in range(depth):
        nested = [nested]
    return nested


# Message padding that decodes to many times its stored size, each about the
# size of one Matrix event, the most a message can carry inline.
_PADDING_COSTLIEST_TO_DECODE = {
    "nested-empty-containers": [_nested_empty_containers(32)] * 900,
    "short-strings": ["ab"] * 12_000,
    "three-digit-ints": [999] * 15_000,
    "one-key-objects": [{"a": 1}] * 7_500,
    # Just past a hash table resize, a dict holds about twice the slots it needs.
    "unique-keys-past-a-resize": {chr(0x100 + index): "\u0100" for index in range(5_462)},
    "one-character-non-ascii-strings": ["\u0100"] * 6_500,
}

# `PRAGMA synchronous` reports the mode it is set to as an integer.
_SQLITE_SYNCHRONOUS_NORMAL = 1
_SQLITE_SYNCHRONOUS_FULL = 2

# A statement against a real table, so the connection a test's operation holds
# is genuinely in use rather than merely borrowed.
_INSERT_MEMBERSHIP = "INSERT INTO room_membership (principal_id, room_id, membership_epoch) VALUES (?, ?, ?)"


def _hold_the_connection(
    transaction: Transaction,
    running: threading.Event,
    release: threading.Event,
) -> None:
    """Keep real statements on a real connection until the test lets go.

    Statements rather than a parked thread, because a connection taken away
    from an operation that is between statements only raises, while one taken
    away mid-statement is what ends the process. Spaced rather than in a tight
    loop: pinning a core for the whole grace window destabilizes unrelated
    timing-sensitive tests sharing the machine, and the connection is
    continuously in use either way.
    """
    transaction.fetchall("SELECT 1 AS one")
    running.set()
    while not release.wait(_STATEMENT_GAP_SECONDS):
        transaction.fetchall("SELECT 1 AS one")


def _synchronous_mode(transaction: Transaction) -> int:
    """Return the durability the connection running this commits at."""
    row = transaction.fetchone("PRAGMA synchronous")
    assert row is not None
    return int(row["synchronous"])


def _journal_mode(transaction: Transaction) -> str:
    """Return the rollback journal the connection running this uses."""
    row = transaction.fetchone("PRAGMA journal_mode")
    assert row is not None
    return str(row["journal_mode"])


async def _release_writes_the_store_abandoned(
    backend: SqliteBackend,
    abandoned: set[asyncio.Task[object]],
) -> None:
    """End writes the store left waiting, so a failure reads as one.

    Empty on a healthy close, and reached only when the test using it is
    already failing. It exists because an abandoned write cannot be cancelled
    out of the way: ``settled`` deliberately re-enters its wait rather than
    unwinding while the future it holds is still outstanding, so cancelling the
    task does nothing and the only thing that ends it is settling that future.
    Left alone, one stranded producer turns a clear assertion into a session
    that hangs until the suite timeout fires.
    """
    for task in abandoned:
        task.cancel()
    while any(not task.done() for task in abandoned):
        queue = backend._writes._queue
        while queue is not None and not queue.empty():
            queue.get_nowait().future.cancel()
        await asyncio.sleep(0)


async def _finished_within_grace(work: asyncio.Task[object]) -> bool:
    """Give ``work`` every chance to finish and report whether it did.

    Shielded, so waiting cannot itself cancel the thing being watched, and the
    outcome is read off the task rather than off what the wait raised.
    """
    with suppress(asyncio.CancelledError, Exception):
        await asyncio.wait_for(asyncio.shield(work), _MUST_NOT_FINISH_SECONDS)
    return work.done()


async def _membership_principals(store: EventJournalStore) -> list[str]:
    """Return the membership rows a backend test wrote, straight off the backend."""
    rows = await store.backend.read(
        lambda transaction: transaction.fetchall("SELECT principal_id FROM room_membership"),
    )
    return sorted(str(row["principal_id"]) for row in rows)


async def _held_edit_bodies(store: EventJournalStore) -> list[str]:
    """Return every replacement body still held in ``unresolved_edits``.

    Read straight off the backend because that is the whole point: a held edit
    for a target that never arrived has no reader above the table, so the only
    way to ask whether its text is still on this host is to look.
    """
    rows = await store.backend.read(
        lambda transaction: transaction.fetchall("SELECT content_json FROM unresolved_edits"),
    )
    return [str(row["content_json"]) for row in rows]


@pytest.fixture
def alice(journal_store: EventJournalStore) -> PrincipalStore:
    """Return one bound principal view."""
    return journal_store.principal("agent@alice")


async def test_reply_delivery_open(journal_store: EventJournalStore, alice: PrincipalStore) -> None:
    """Only the current, unstopped delivery of the named entity can be reclaimed."""
    old, new = "$original:example.org", "$edit:example.org"
    saved = await seed_finished_reply(
        alice,
        old,
        sources=ResponseSources(pending_event_ids=(old,), logical_source_event_ids=(old,)),
        room_id=ROOM,
        thread_id=None,
    )
    assert not await journal_store.reply_delivery_open("agent", saved.reply_id, old)
    async with reply_span(alice, source_event_id=new, room_id=ROOM, regenerated_event_id=old) as span:
        assert span.reply_id == saved.reply_id
        assert await journal_store.reply_delivery_open("agent", span.reply_id, new)
        assert not await journal_store.reply_delivery_open("other-agent", span.reply_id, new)
        assert not await journal_store.reply_delivery_open("agent", span.reply_id, old)
        stop = await alice.replies.stop(span.reply_id, receipt_order=1, now_ns=time.time_ns())
        assert stop is not None
        assert stop.transition.reply.unapplied_stop
        assert not await journal_store.reply_delivery_open("agent", span.reply_id, new)


def text(body: str) -> dict[str, object]:
    """Return a plain text message body."""
    return {"msgtype": "m.text", "body": body}


def edit(target: str, body: str) -> dict[str, object]:
    """Return an edit of ``target`` installing ``body``."""
    return {
        "msgtype": "m.text",
        "body": f"* {body}",
        "m.new_content": {"msgtype": "m.text", "body": body},
        "m.relates_to": {"rel_type": "m.replace", "event_id": target},
    }


def interactive_prompt(
    question: str,
    value: str,
    *,
    source_event_id: str,
) -> dict[str, object]:
    """Return literal Matrix content carrying one journal-authorized prompt."""
    return {
        "msgtype": "m.text",
        "body": question,
        "io.mindroom.interactive": {
            "creator_agent": "agent",
            "question_text": question,
            "options": {"1": value},
            "option_labels": {"1": value.title()},
            "source_event_id": source_event_id,
        },
    }


def interactive_edit(
    target: str,
    question: str,
    value: str,
    *,
    source_event_id: str,
) -> dict[str, object]:
    """Return one Matrix edit whose installed revision carries a prompt."""
    content = edit(target, question)
    metadata = interactive_prompt(question, value, source_event_id=source_event_id)["io.mindroom.interactive"]
    cast("dict[str, object]", content["m.new_content"])["io.mindroom.interactive"] = metadata
    content["io.mindroom.interactive"] = metadata
    return content


def reaction_content(target: str, key: str) -> dict[str, object]:
    """Return one Matrix annotation relation."""
    return {
        "m.relates_to": {
            "rel_type": "m.annotation",
            "event_id": target,
            "key": key,
        },
    }


class _PausingTransaction:
    """One real transaction that runs a hook after its first matching statement.

    With no matcher, every statement matches and this retains the ordinary
    pause-after-first-statement behavior. A matcher opens a causal window at a
    specific SQL boundary, so a race test cannot silently pause on an earlier
    lock and claim it exercised a later one.
    """

    def __init__(
        self,
        inner: Transaction,
        hook: Callable[[], object],
        statement_matches: Callable[[str], bool] | None = None,
    ) -> None:
        self._inner = inner
        self._hook = hook
        self._statement_matches = statement_matches
        self._paused = False

    def _pause(self, sql: str) -> None:
        if not self._paused and (self._statement_matches is None or self._statement_matches(sql)):
            self._paused = True
            self._hook()

    def execute(self, sql: str, params: Sequence[object] = ()) -> None:
        """Run one statement, then pause."""
        self._inner.execute(sql, params)
        self._pause(sql)

    def fetchone(self, sql: str, params: Sequence[object] = ()) -> Mapping[str, object] | None:
        """Run one query, then pause."""
        row = self._inner.fetchone(sql, params)
        self._pause(sql)
        return row

    def fetchall(self, sql: str, params: Sequence[object] = ()) -> tuple[Mapping[str, object], ...]:
        """Run one query, then pause."""
        rows = self._inner.fetchall(sql, params)
        self._pause(sql)
        return rows

    def fetchset(self, sql: str, params: Sequence[object] = ()) -> frozenset[tuple[object, ...]]:
        """Run one query, then pause."""
        rows = self._inner.fetchset(sql, params)
        self._pause(sql)
        return rows

    def signal(self, value: object) -> None:
        """Record a signal on the real transaction."""
        self._inner.signal(value)


@dataclass(frozen=True, slots=True)
class _PausingBackend:
    """A real backend whose writes pause partway through their transaction.

    The races the outbox guards against need one caller to still be inside its
    transaction when another starts, and the public API offers nowhere to stand
    between two statements of the same operation. Wrapping the transaction opens
    that window without substituting anything for the SQL under test.
    """

    inner: Backend
    after_first_statement: Callable[[], object]
    statement_matches: Callable[[str], bool] | None = None

    async def write[T](self, operation: Operation[T]) -> T:
        """Run one write, pausing inside its transaction."""
        return await self.inner.write(
            lambda transaction: operation(
                _PausingTransaction(
                    transaction,
                    self.after_first_statement,
                    self.statement_matches,
                ),
            ),
        )

    async def read[T](self, operation: Operation[T]) -> T:
        """Run one read, unpaused."""
        return await self.inner.read(operation)

    async def close(self) -> None:
        """Close the wrapped backend."""
        await self.inner.close()


@dataclass(slots=True)
class _WritesAfterTheFirstWait:
    """A real backend that starts each write after its first only once `gate` returns.

    An operation that commits in several transactions lets a racer be ordered
    between two of its commits, or after all of them if the racer loses the
    released row to the operation's next claim. Holding the later writes makes
    the first ordering the only one, instead of leaving it to whichever
    connection PostgreSQL grants the row first.
    """

    inner: Backend
    gate: Callable[[], Awaitable[object]]
    writes: int = 0

    async def write[T](self, operation: Operation[T]) -> T:
        """Run one write, behind the gate unless it is the first."""
        self.writes += 1
        if self.writes > 1:
            await self.gate()
        return await self.inner.write(operation)

    async def read[T](self, operation: Operation[T]) -> T:
        """Run one read, ungated."""
        return await self.inner.read(operation)

    async def close(self) -> None:
        """Close the wrapped backend."""
        await self.inner.close()


@dataclass(slots=True)
class _HydrationWriteShape:
    """The hydration work one real backend transaction was asked to commit."""

    membership_claims: int = 0
    recovery_claims: int = 0
    projected_messages: int = 0
    hydration_markers: int = 0
    recovery_settlements: int = 0
    completeness_retractions: int = 0


class _HydrationWriteTransaction:
    """Profile hydration statements while executing them on a real transaction."""

    def __init__(self, inner: Transaction) -> None:
        self._inner = inner
        self.shape = _HydrationWriteShape()

    def execute(self, sql: str, params: Sequence[object] = ()) -> None:
        """Run one statement and record the durable hydration effect it requests."""
        if "INSERT INTO visible_messages" in sql:
            self.shape.projected_messages += 1
        if "INSERT INTO conversation_hydration" in sql:
            self.shape.hydration_markers += 1
        if "UPDATE room_history_recovery SET state = ?" in sql and params[0] == "repaired":
            self.shape.recovery_settlements += 1
        if "UPDATE conversation_hydration SET complete = 0" in sql:
            self.shape.completeness_retractions += 1
        self._inner.execute(sql, params)

    def fetchone(self, sql: str, params: Sequence[object] = ()) -> Mapping[str, object] | None:
        """Run one query and record its durable fence claims."""
        if "INSERT INTO room_membership" in sql:
            self.shape.membership_claims += 1
        if "UPDATE room_history_recovery SET state = state" in sql:
            self.shape.recovery_claims += 1
        return self._inner.fetchone(sql, params)

    def fetchall(self, sql: str, params: Sequence[object] = ()) -> tuple[Mapping[str, object], ...]:
        """Run one query without changing the write profile."""
        return self._inner.fetchall(sql, params)

    def fetchset(self, sql: str, params: Sequence[object] = ()) -> frozenset[tuple[object, ...]]:
        """Run one query without changing the write profile."""
        return self._inner.fetchset(sql, params)

    def signal(self, value: object) -> None:
        """Record a signal on the real transaction."""
        self._inner.signal(value)


@dataclass(slots=True)
class _ObservedHydrationBackend:
    """Observe and control transaction boundaries around the real backend."""

    inner: Backend
    before_write: Callable[[int], Awaitable[None]] | None = None
    after_write: Callable[[int], Awaitable[None]] | None = None
    write_shapes: list[_HydrationWriteShape] = field(default_factory=list)
    writes_started: int = 0

    async def write[T](self, operation: Operation[T]) -> T:
        """Run one profiled write, with optional boundaries for failure races."""
        self.writes_started += 1
        write_number = self.writes_started
        if self.before_write is not None:
            await self.before_write(write_number)
        observed: _HydrationWriteTransaction | None = None

        def profile(transaction: Transaction) -> T:
            nonlocal observed
            observed = _HydrationWriteTransaction(transaction)
            return operation(observed)

        result = await self.inner.write(profile)
        assert observed is not None
        self.write_shapes.append(observed.shape)
        if self.after_write is not None:
            await self.after_write(write_number)
        return result

    async def read[T](self, operation: Operation[T]) -> T:
        """Run reads unchanged on the real backend."""
        return await self.inner.read(operation)

    async def close(self) -> None:
        """Close the wrapped backend."""
        await self.inner.close()


def sidecar(content: dict[str, object]) -> dict[str, object]:
    """Return one edit whose real text lives in an attached file."""
    new_content = dict(cast("dict[str, object]", content["m.new_content"]))
    new_content["io.mindroom.long_text"] = {"version": 2, "encoding": "matrix_event_content_json"}
    new_content["url"] = "mxc://example.org/body"
    return content | {"m.new_content": new_content}


def message(
    event_id: str,
    *,
    room_id: str = ROOM,
    sender: str = ALICE,
    ts: int = 1_000,
    content: Mapping[str, object] | None = None,
    thread_id: str | None = None,
    redacts: str | None = None,
    kind: EventKind = EventKind.MESSAGE,
    event_class: EventClass = EventClass.ACTIONABLE,
) -> tuple[InboundEvent, ProjectedEvent]:
    """Return the admission and projection views of one event."""
    body = dict(content) if content is not None else text(event_id)
    inbound = InboundEvent(
        event_id=event_id,
        room_id=room_id,
        thread_id=thread_id,
        kind=kind,
        event_class=event_class,
        sender=sender,
        origin_server_ts=ts,
        source={"event_id": event_id, "content": body},
    )
    projected = ProjectedEvent(
        event_id=event_id,
        room_id=room_id,
        thread_id=thread_id,
        sender=sender,
        origin_server_ts=ts,
        content=body,
        redacts_event_id=redacts,
    )
    return inbound, projected


def projection(event_id: str, **kwargs: object) -> ProjectedEvent:
    """Return only the projected half of one test event."""
    return message(event_id, **kwargs)[1]  # type: ignore[arg-type]


async def admit(store: PrincipalStore, *args: object, **kwargs: object) -> AdmissionResult:
    """Admit one event built by ``message``."""
    inbound, projected = message(*args, **kwargs)  # type: ignore[arg-type]
    return await store.admit(inbound, projected)


@pytest.mark.parametrize(
    ("kind", "source_kind", "silent", "matches"),
    [
        (EventKind.MESSAGE, SCHEDULED_SOURCE_KIND, False, True),
        (EventKind.MEDIA, SCHEDULED_SOURCE_KIND, False, True),
        (EventKind.ROUTE, TRUSTED_INTERNAL_RELAY_SOURCE_KIND, False, True),
        (EventKind.SCHEDULE_TRIGGER, SILENT_SCHEDULE_SOURCE_KIND, True, True),
        (EventKind.ROUTE, SILENT_SCHEDULE_SOURCE_KIND, True, True),
        (EventKind.MESSAGE, SILENT_SCHEDULE_SOURCE_KIND, True, False),
        (EventKind.MESSAGE, MESSAGE_SOURCE_KIND, False, False),
        (EventKind.SCHEDULE_TRIGGER, REACTIVE_TRIGGER_SOURCE_KIND, True, False),
        (EventKind.ROUTE, EXTERNAL_TRIGGER_SOURCE_KIND, True, False),
    ],
)
async def test_pending_schedule_identity(
    journal_store: EventJournalStore,
    kind: EventKind,
    source_kind: str,
    silent: bool,
    matches: bool,
) -> None:
    """Only an unfinished schedule wake from its owner or an admitted route counts."""
    active, removed = "active@@active:example.org", "removed@@removed:example.org"
    store = journal_store.principal(active)
    task_id = "daily"
    content: dict[str, object] = {SOURCE_KIND_KEY: source_kind}
    if kind == EventKind.ROUTE:
        content[ROUTE_EVENT_TYPE] = {"entity": "@active:example.org", "event_ids": ["$source"]}
    identity = {SILENT_SCHEDULE_RUN_CONTENT_KEY: {"task_id": task_id}} if silent else {SCHEDULED_TASK_ID_KEY: task_id}
    await admit(journal_store.principal(removed), "$removed", kind=kind, sender=BOB, content=content | identity)
    await admit(store, "$wrong-room", kind=kind, room_id=OTHER_ROOM, sender=BOB, content=content | identity)
    if kind != EventKind.ROUTE:
        await admit(store, "$spoofed", kind=kind, sender=ALICE, content=content | identity)
    overlap = partial(
        journal_store.has_pending_scheduled_task,
        room_id=ROOM,
        principal_ids=("steward@shared", active),
        owner_sender=BOB,
    )
    assert not await overlap(task_id=task_id)
    await admit(store, "$fresh-thread", kind=kind, sender=BOB, thread_id=None, content=content | identity)
    assert await overlap(task_id=task_id) is matches
    assert not await overlap(task_id="unrelated")
    await store.settle_many(("$fresh-thread",))
    assert not await overlap(task_id=task_id)


async def _finish_schedule_reply(store: PrincipalStore, span: rl.Span) -> None:
    ended = await store.enqueue_reply_row(
        ReplyRowRequest(
            reply_id=span.reply_id,
            span_id=span.span_id,
            stage=DeliveryStage.FINAL,
            decide=lambda reply, span: rl.finish(
                reply,
                span,
                rl.TerminalWrite(
                    shown=reply.presentation,
                    prepared_revision=reply.revision,
                    state=ReplyState.COMPLETED,
                ),
                now_ns=time.time_ns(),
            ),
        ),
        PreparedReplyRow(payload=text("finished")),
    )
    assert ended is not None
    assert ended.transition.applied
    assert await store.claim_matrix_delivery(delivery_id=span.delivery_id, stage=DeliveryStage.FINAL)
    await store.acknowledge_matrix_delivery(
        delivery_id=span.delivery_id,
        stage=DeliveryStage.FINAL,
        event_id="$finished",
        delivered_projections=(),
    )


@pytest.mark.parametrize("delivery", ["direct", "routed", "silent"])
async def test_pending_schedule_ignores_observer_after_reply_ends(
    journal_database: Callable[[], EventJournalStore],
    delivery: str,
) -> None:
    """One answer ends the wake even if an unrelated busy observer never dispatches its copy."""
    journal_store = journal_database()
    owner_id, observer_id = "owner@@worker:example.org", "observer@@observer:example.org"
    owner, observer = journal_store.principal(owner_id), journal_store.principal(observer_id)
    wake, route, next_wake = "$wake", "$route", "$next-wake"
    direct = {SOURCE_KIND_KEY: SCHEDULED_SOURCE_KIND, SCHEDULED_TASK_ID_KEY: "daily"}
    if delivery == "silent":
        direct = {SOURCE_KIND_KEY: SILENT_SCHEDULE_SOURCE_KIND, SILENT_SCHEDULE_RUN_CONTENT_KEY: {"task_id": "daily"}}
    kind = EventKind.SCHEDULE_TRIGGER if delivery == "silent" else EventKind.MESSAGE
    await admit(observer, wake, sender=BOB, kind=kind, content=direct)
    scope = {"room_id": ROOM, "task_id": "daily", "principal_ids": (owner_id, observer_id), "owner_sender": BOB}
    overlap = partial(journal_store.has_pending_scheduled_task, **scope)
    assert await overlap()  # Even before the steward hands off, no reply proves that work ended.

    if delivery == "routed":
        await admit(
            owner,
            route,
            kind=EventKind.ROUTE,
            content=direct
            | {
                SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
                ROUTE_EVENT_TYPE: {"entity": "@worker:example.org", "event_ids": [wake]},
            },
        )
        sources = ResponseSources((route,), (route,), (wake,))
    else:
        await admit(owner, wake, sender=BOB, kind=kind, content=direct)
        sources = ResponseSources((wake,), (wake,))
    span = await reply_shown_for_approval(owner, approval_continuation(room_id=ROOM, thread_id=None, sources=sources))
    assert span is not None
    assert await overlap()
    if delivery == "silent":
        ended = await owner.replies.decide(
            reply_id=span.reply_id,
            span_id=span.span_id,
            decide=lambda reply, span: rl.suppress(reply, span, reason="suppressed", now_ns=time.time_ns()),
        )
        assert ended.transition.reply is not None
        assert ended.transition.reply.state is ReplyState.GONE
    else:
        await _finish_schedule_reply(owner, span)
    assert not await owner.is_pending(sources.pending_event_ids[0])
    assert await observer.is_pending(wake)
    await admit(observer, next_wake, kind=kind, sender=BOB, content=direct)
    assert await overlap()  # Finishing one tick does not finish a different tick of the same task.
    await observer.settle_many((next_wake,))
    await journal_store.close()
    reopened = journal_database()
    assert await reopened.principal(observer_id).is_pending(wake)
    assert not await reopened.has_pending_scheduled_task(**scope)


@pytest.mark.parametrize(
    ("team_names", "independent"),
    [
        pytest.param((), False, id="ad-hoc-team"),
        pytest.param(("lead",), True, id="team-and-agent"),
        pytest.param(("lead", "peer"), True, id="configured-teams"),
        pytest.param(("ops",), False, id="ad-hoc-and-configured-team"),
    ],
)
async def test_pending_schedule_preserves_independent_addressees(
    journal_store: EventJournalStore,
    team_names: tuple[str, ...],
    independent: bool,
) -> None:
    """One reply doesn't clear an independently targeted copy, and never masks another live owner."""
    addressees = {name: f"@{name}:example.org" for name in dict.fromkeys(("lead", "peer", *team_names))}
    principal_ids = tuple(journal_principal_id(name, user_id) for name, user_id in addressees.items())
    lead_id, peer_id, *_ = principal_ids
    lead, peer = journal_store.principal(lead_id), journal_store.principal(peer_id)
    wake = "$wake"
    await admit(
        peer,
        wake,
        sender=BOB,
        content={
            SOURCE_KIND_KEY: SCHEDULED_SOURCE_KIND,
            SCHEDULED_TASK_ID_KEY: "daily",
            "m.mentions": {"user_ids": list(addressees.values())},
        },
    )
    overlap = partial(
        journal_store.has_pending_scheduled_task,
        room_id=ROOM,
        task_id="daily",
        principal_ids=principal_ids,
        owner_sender=BOB,
        team_user_ids=frozenset(addressees[name] for name in team_names),
    )
    sources = ResponseSources((wake,), (wake,))
    await seed_finished_reply(lead, "$finished", sources=sources, room_id=ROOM, thread_id=None)
    assert await overlap() is independent
    span = await reply_shown_for_approval(peer, approval_continuation(room_id=ROOM, thread_id=None, sources=sources))
    assert span is not None
    assert await overlap()
    await _finish_schedule_reply(peer, span)
    assert not await overlap()


async def test_pending_schedule_ignores_fenced_membership(journal_store: EventJournalStore) -> None:
    """A pending row left by a previous tenure cannot block future schedule runs."""
    principal_id = "agent@shared"
    await admit(
        journal_store.principal(principal_id),
        "$wake",
        sender=BOB,
        content={
            SOURCE_KIND_KEY: SCHEDULED_SOURCE_KIND,
            SCHEDULED_TASK_ID_KEY: "daily",
        },
    )
    overlap = partial(
        journal_store.has_pending_scheduled_task,
        room_id=ROOM,
        task_id="daily",
        principal_ids=(principal_id,),
        owner_sender=BOB,
    )
    assert await overlap()
    await journal_store.backend.write(
        lambda tx: tx.execute(
            "UPDATE room_membership SET departure_fenced = 1 WHERE principal_id = ? AND room_id = ?",
            (principal_id, ROOM),
        ),
    )
    assert not await overlap()


async def bodies(store: PrincipalStore, *, thread_id: str | None = None, limit: int = 50) -> list[str]:
    """Return the visible bodies of one conversation, oldest first."""
    page = await store.read_conversation(room_id=ROOM, thread_id=thread_id, limit=limit)
    return [str(m.content["body"]) for m in page.messages]


async def conversation_pages(store: PrincipalStore, *, limit: int, thread_id: str | None = None) -> list[list[str]]:
    """Page one conversation backwards to its start, and return each page's logical event IDs, oldest page first."""
    pages: list[list[str]] = []
    cursor = None
    while True:
        page = await store.read_conversation(room_id=ROOM, thread_id=thread_id, limit=limit, before=cursor)
        pages.insert(0, [m.logical_event_id for m in page.messages])
        if page.next_cursor is None:
            return pages
        cursor = page.next_cursor


def hydration_messages(count: int) -> tuple[ProjectedEvent, ...]:
    """Return enough distinct projected messages to exercise hydration batching."""
    return tuple(projection(f"$hydrated-{index:04d}", ts=1_000 + index) for index in range(count))


async def refreshes(
    store: PrincipalStore,
    *,
    thread_id: str | None = None,
    limit: int = 50,
) -> tuple[RefreshRequest, ...]:
    """Return the refetch debts one conversation read reports, the way production learns them."""
    page = await store.read_conversation(room_id=ROOM, thread_id=thread_id, limit=limit)
    return page.refresh_pending


async def _activate_interactive_question(
    store: PrincipalStore,
    question_event_id: str,
    *,
    revision_event_id: str | None = None,
    room_id: str = ROOM,
    thread_id: str | None = "$thread",
    question_text: str = "Choose",
    options: Mapping[str, str] | None = None,
    option_labels: Mapping[str, str] | None = None,
    source_event_id: str = "$turn",
    ts: int | None = None,
) -> None:
    """Admit one self-authored Matrix revision carrying an active prompt."""
    metadata = {
        "creator_agent": "agent",
        "question_text": question_text,
        "options": dict(options or {"1": "one", "👍": "one"}),
        "option_labels": dict(option_labels or {"1": "One", "👍": "One"}),
        "source_event_id": source_event_id,
    }
    content = text(question_text)
    event_id = question_event_id
    if revision_event_id is not None:
        event_id = revision_event_id
        content = edit(question_event_id, question_text)
        cast("dict[str, object]", content["m.new_content"])["io.mindroom.interactive"] = metadata
    content["io.mindroom.interactive"] = metadata
    assert (
        await admit(
            store,
            event_id,
            room_id=room_id,
            sender="alice",
            thread_id=thread_id,
            ts=ts if ts is not None else (3_000 if revision_event_id is not None else 2_000),
            content=content,
        )
        is AdmissionResult.ADMITTED
    )
    await store.settle(event_id)


async def _interactive_question_rows(store: EventJournalStore) -> list[dict[str, object]]:
    """Return currently visible, unconsumed, unredacted questions as plain test evidence."""

    def read(transaction: Transaction) -> list[dict[str, object]]:
        rows = transaction.fetchall(
            """
            SELECT iq.principal_id, iq.question_event_id, iq.room_id, vm.thread_id,
                   iq.revision_event_id, iq.question_json, vm.membership_epoch
            FROM interactive_questions AS iq
            JOIN visible_messages AS vm
              ON vm.principal_id = iq.principal_id
             AND vm.room_id = iq.room_id
             AND vm.logical_event_id = iq.question_event_id
             AND vm.revision_event_id = iq.revision_event_id
            WHERE iq.consumed_by_source_event_id IS NULL
            ORDER BY iq.question_event_id
            """,
        )
        return [
            dict(row)
            for row in rows
            if not turn_rows.redacted_events(
                transaction,
                agent_of_principal(str(row["principal_id"])),
                str(row["room_id"]),
                (str(row["revision_event_id"]),),
            )
        ]

    return await store.backend.read(read)


async def _interactive_selection_rows(store: EventJournalStore) -> list[dict[str, object]]:
    """Return source-bound selection snapshots as plain test evidence."""
    rows = await store.backend.read(
        lambda transaction: transaction.fetchall(
            """
            SELECT principal_id, source_event_id, question_event_id,
                   revision_event_id, selection_key
            FROM interactive_selections
            ORDER BY source_event_id
            """,
        ),
    )
    return [dict(row) for row in rows]


class TestPrincipalIsolation:
    """One database, many bots, no way to reach across."""

    async def test_bound_views_cannot_see_each_other(self, journal_store: EventJournalStore) -> None:
        """Bound views cannot see each other."""
        first = journal_store.principal("agent@one")
        second = journal_store.principal("agent@two")

        await admit(first, "$only-mine")

        assert await bodies(first) == ["$only-mine"]
        assert await bodies(second) == []
        assert await second.load_event("$only-mine") is None
        assert [event.event_id for event in await first.pending()] == ["$only-mine"]
        assert await second.pending() == ()

    async def test_settling_is_bound_to_its_principal(self, journal_store: EventJournalStore) -> None:
        """Settling is bound to its principal."""
        first = journal_store.principal("agent@one")
        second = journal_store.principal("agent@two")
        await admit(first, "$shared-id")
        await admit(second, "$shared-id")

        await second.settle("$shared-id")

        assert await first.is_pending("$shared-id")
        assert not await second.is_pending("$shared-id")


async def test_pending_among_reads_every_batch_and_skips_settled_events(journal_store: EventJournalStore) -> None:
    """A replay guard asking about a long thread learns which events this agent still owes, past the first query batch.

    Another agent still owing the same event says nothing about this one.
    """
    principal = journal_store.principal("agent@one")
    await admit(principal, "$settled")
    await admit(principal, "$pending")
    await principal.settle("$settled")
    await admit(journal_store.principal("agent@two"), "$settled")
    unknown = [f"$unknown-{index}" for index in range(600)]

    assert await principal.pending_among([*unknown, "$settled", "$pending"]) == frozenset({"$pending"})


class TestIngestionConsumer:
    """The inactive per-principal nio handshake survives every retry."""

    _GENERATION = uuid.UUID("77fb92ef-7c57-4054-b68c-162fe5bc44d1")
    _OTHER_GENERATION = uuid.UUID("794a25bb-d15b-407e-af09-47f12e9f7670")
    _STREAM = uuid.UUID("3a5dc4d3-d2c4-4b42-a0d6-256515114839")
    _OTHER_STREAM = uuid.UUID("00fea0f9-4f00-4d48-b820-38521918b87b")

    async def test_create_is_inactive_and_a_retry_keeps_the_established_generation(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A later candidate must not replace the identity already stored."""
        created = await alice.load_or_create_ingestion_consumer(new_generation=self._GENERATION)
        retried = await alice.load_or_create_ingestion_consumer(new_generation=self._OTHER_GENERATION)

        assert created == IngestionConsumer(generation=self._GENERATION, stream_id=None)
        assert retried == created

    async def test_consumers_are_scoped_per_principal(self, journal_store: EventJournalStore) -> None:
        """Each principal owns an independent generation and inactive state."""
        alice = journal_store.principal("agent@alice")
        bob = journal_store.principal("agent@bob")

        assert await alice.load_or_create_ingestion_consumer(
            new_generation=self._GENERATION,
        ) == IngestionConsumer(self._GENERATION, None)
        assert await bob.load_or_create_ingestion_consumer(
            new_generation=self._OTHER_GENERATION,
        ) == IngestionConsumer(self._OTHER_GENERATION, None)

    async def test_exact_bind_and_replay_are_idempotent(self, alice: PrincipalStore) -> None:
        """The established generation may bind one stream and replay it exactly."""
        await alice.load_or_create_ingestion_consumer(new_generation=self._GENERATION)

        first = await alice.bind_ingestion_stream(generation=self._GENERATION, stream_id=self._STREAM)
        replay = await alice.bind_ingestion_stream(generation=self._GENERATION, stream_id=self._STREAM)

        assert first == IngestionConsumer(self._GENERATION, self._STREAM)
        assert replay == first

    @pytest.mark.parametrize(
        ("generation", "stream_id"),
        [
            (_OTHER_GENERATION, _STREAM),
            (_GENERATION, _OTHER_STREAM),
        ],
        ids=("wrong-generation", "wrong-stream"),
    )
    async def test_disagreeing_bind_is_rejected_without_changing_the_row(
        self,
        alice: PrincipalStore,
        generation: uuid.UUID,
        stream_id: uuid.UUID,
    ) -> None:
        """Neither ownership predicate may overwrite an established binding."""
        await alice.load_or_create_ingestion_consumer(new_generation=self._GENERATION)
        established = await alice.bind_ingestion_stream(generation=self._GENERATION, stream_id=self._STREAM)

        with pytest.raises(IngestionConsumerBindingError):
            await alice.bind_ingestion_stream(generation=generation, stream_id=stream_id)

        assert await alice.load_or_create_ingestion_consumer(new_generation=self._OTHER_GENERATION) == established

    async def test_missing_consumer_cannot_be_bound(self, alice: PrincipalStore) -> None:
        """Binding never creates the consumer row as a side effect."""
        with pytest.raises(IngestionConsumerBindingError):
            await alice.bind_ingestion_stream(generation=self._GENERATION, stream_id=self._STREAM)

    @pytest.mark.parametrize(
        ("column", "malformed"),
        [("consumer_generation", "not-a-uuid"), ("stream_id", "not-a-uuid")],
    )
    async def test_malformed_stored_uuid_is_rejected_without_repair(
        self,
        alice: PrincipalStore,
        column: str,
        malformed: str,
    ) -> None:
        """Corrupt durable identity must fail closed rather than be rewritten."""
        await alice.load_or_create_ingestion_consumer(new_generation=self._GENERATION)
        await alice._backend.write(
            lambda transaction: transaction.execute(
                f"UPDATE matrix_sync_consumers SET {column} = ? WHERE principal_id = ?",  # noqa: S608
                (malformed, alice._principal_id),
            ),
        )

        with pytest.raises(IngestionConsumerBindingError):
            await alice.bind_ingestion_stream(generation=self._GENERATION, stream_id=self._STREAM)

        row = await alice._backend.read(
            lambda transaction: transaction.fetchone(
                f"SELECT {column} FROM matrix_sync_consumers WHERE principal_id = ?",  # noqa: S608
                (alice._principal_id,),
            ),
        )
        assert row is not None
        assert row[column] == malformed

    async def test_binding_survives_reopen(
        self,
        journal_database: Callable[[], EventJournalStore],
    ) -> None:
        """A new store instance reads the exact durable consumer identity."""
        first = journal_database().principal("agent@alice")
        await first.load_or_create_ingestion_consumer(new_generation=self._GENERATION)
        await first.bind_ingestion_stream(generation=self._GENERATION, stream_id=self._STREAM)

        reopened = journal_database().principal("agent@alice")
        assert await reopened.load_or_create_ingestion_consumer(
            new_generation=self._OTHER_GENERATION,
        ) == IngestionConsumer(self._GENERATION, self._STREAM)

    async def test_competing_different_streams_have_one_winner(
        self,
        journal_database: Callable[[], EventJournalStore],
    ) -> None:
        """The SQL ownership predicate admits exactly one concurrent stream."""
        first = journal_database().principal("agent@alice")
        second = journal_database().principal("agent@alice")
        await first.load_or_create_ingestion_consumer(new_generation=self._GENERATION)

        outcomes = await asyncio.gather(
            first.bind_ingestion_stream(generation=self._GENERATION, stream_id=self._STREAM),
            second.bind_ingestion_stream(generation=self._GENERATION, stream_id=self._OTHER_STREAM),
            return_exceptions=True,
        )

        winners = [result for result in outcomes if isinstance(result, IngestionConsumer)]
        losers = [result for result in outcomes if isinstance(result, IngestionConsumerBindingError)]
        assert len(winners) == 1
        assert len(losers) == 1
        assert winners[0].stream_id in {self._STREAM, self._OTHER_STREAM}

    async def test_a_stream_owned_by_another_principal_fails_with_the_binding_error(
        self,
        journal_store: EventJournalStore,
    ) -> None:
        """The shared stream uniqueness constraint has one backend-neutral failure."""
        alice = journal_store.principal("agent@alice")
        bob = journal_store.principal("agent@bob")
        await alice.load_or_create_ingestion_consumer(new_generation=self._GENERATION)
        await bob.load_or_create_ingestion_consumer(new_generation=self._OTHER_GENERATION)
        await alice.bind_ingestion_stream(generation=self._GENERATION, stream_id=self._STREAM)

        with pytest.raises(IngestionConsumerBindingError):
            await bob.bind_ingestion_stream(generation=self._OTHER_GENERATION, stream_id=self._STREAM)

        assert await bob.load_or_create_ingestion_consumer(
            new_generation=self._OTHER_GENERATION,
        ) == IngestionConsumer(self._OTHER_GENERATION, None)

    async def test_independent_backends_racing_for_one_stream_return_one_focused_error(
        self,
        journal_database: Callable[[], EventJournalStore],
    ) -> None:
        """A database-level UNIQUE race never escapes as a backend exception."""
        alice = journal_database().principal("agent@alice")
        bob = journal_database().principal("agent@bob")
        await alice.load_or_create_ingestion_consumer(new_generation=self._GENERATION)
        await bob.load_or_create_ingestion_consumer(new_generation=self._OTHER_GENERATION)

        outcomes = await asyncio.gather(
            alice.bind_ingestion_stream(generation=self._GENERATION, stream_id=self._STREAM),
            bob.bind_ingestion_stream(generation=self._OTHER_GENERATION, stream_id=self._STREAM),
            return_exceptions=True,
        )

        assert sum(isinstance(value, IngestionConsumer) for value in outcomes) == 1
        assert sum(isinstance(value, IngestionConsumerBindingError) for value in outcomes) == 1
        consumers = await asyncio.gather(
            alice.load_or_create_ingestion_consumer(new_generation=self._GENERATION),
            bob.load_or_create_ingestion_consumer(new_generation=self._OTHER_GENERATION),
        )
        assert sum(value.stream_id == self._STREAM for value in consumers) == 1
        assert sum(value.stream_id is None for value in consumers) == 1


class TestAdmission:
    """The journal decides exactly once what MindRoom accepted."""

    async def test_admitting_twice_creates_one_pending_event(self, alice: PrincipalStore) -> None:
        """Admitting twice creates one pending event."""
        assert await admit(alice, "$one") is AdmissionResult.ADMITTED
        assert await admit(alice, "$one") is AdmissionResult.DUPLICATE

        assert [event.event_id for event in await alice.pending()] == ["$one"]

    async def test_a_second_disagreeing_payload_for_one_event_id_never_projects(
        self,
        alice: PrincipalStore,
    ) -> None:
        """One event ID reaches the projection at most once, whatever it carries.

        This is why the projection needs no tiebreak for two payloads claiming
        one event ID, and the visible-message scan does. That scan merges a
        replacement bundled under `unsigned` with the standalone copy of the
        same event from the same page, so it genuinely holds two payloads for
        one ID and has to order them by content rather than by arrival.

        Nothing writing here can produce that pair. Admission conflicts on the
        `(principal_id, event_id)` primary key and returns before `project()`
        is called at all, so the losing payload is not ranked against the
        stored revision -- it never reaches the comparison. Unifying the two
        rules would move a JSON dump of every replacement onto this path, which
        streaming walks tens to hundreds of times per response, to decide a
        case it cannot observe.

        The second payload is given a later timestamp deliberately. A real
        second copy of one event carries the server's own `origin_server_ts`
        and would tie, and a tie is refused by the ordering rule as well as by
        the key -- so a tied payload would prove only that one of the two
        defences held. A payload that would win on the ordering rule isolates
        the key as the thing that stops it.
        """
        await admit(alice, "$original")
        first = await admit(alice, "$edit", ts=2_000, content=edit("$original", "first payload"))
        assert first is AdmissionResult.ADMITTED

        second = await admit(alice, "$edit", ts=3_000, content=edit("$original", "second payload"))

        assert second is AdmissionResult.DUPLICATE
        assert await bodies(alice) == ["first payload"]

    async def test_pending_replays_in_receipt_order(self, alice: PrincipalStore) -> None:
        """Replay order is admission order, not the senders' clocks."""
        await admit(alice, "$late-clock", ts=9_000)
        await admit(alice, "$early-clock", ts=1_000)

        assert [event.event_id for event in await alice.pending()] == ["$late-clock", "$early-clock"]

    async def test_context_only_events_never_become_pending(self, alice: PrincipalStore) -> None:
        """Cold history populates the conversation without starting work."""
        await admit(alice, "$history", event_class=EventClass.CONTEXT_ONLY)

        assert await alice.pending() == ()
        assert await bodies(alice) == ["$history"]

    async def test_settled_events_stay_out_of_replay(self, alice: PrincipalStore) -> None:
        """Settled events stay out of replay."""
        await admit(alice, "$one")
        await alice.settle("$one")

        assert await alice.pending() == ()
        assert await admit(alice, "$one") is AdmissionResult.DUPLICATE
        assert await alice.pending() == ()

    async def test_settlement_releases_the_replay_payload(self, alice: PrincipalStore) -> None:
        """The row outlives its payload: it is the proof, not the work item."""
        await admit(alice, "$one")
        await alice.settle("$one")

        settled = await alice.load_event("$one")
        assert settled is not None
        assert settled.source == {}

    async def test_replay_payload_survives_until_settlement(self, alice: PrincipalStore) -> None:
        """Replay payload survives until settlement."""
        await admit(alice, "$one")

        pending = await alice.pending()
        assert pending[0].source == {"event_id": "$one", "content": text("$one")}


class TestEditReduction:
    """One row per logical message, whatever order the events arrive in."""

    async def test_edit_replaces_the_visible_body(self, alice: PrincipalStore) -> None:
        """Edit replaces the visible body."""
        await admit(alice, "$original", content=text("first"))
        await admit(alice, "$edit", ts=2_000, content=edit("$original", "second"))

        assert await bodies(alice) == ["second"]

    async def test_older_edit_arriving_late_does_not_win(self, alice: PrincipalStore) -> None:
        """Older edit arriving late does not win."""
        await admit(alice, "$original", content=text("first"))
        await admit(alice, "$new", ts=3_000, content=edit("$original", "newest"))
        await admit(alice, "$old", ts=2_000, content=edit("$original", "stale"))

        assert await bodies(alice) == ["newest"]

    @pytest.mark.parametrize("arrival", [("$aaa", "$zzz"), ("$zzz", "$aaa")])
    async def test_same_timestamp_edits_resolve_by_event_id(
        self,
        alice: PrincipalStore,
        arrival: tuple[str, str],
    ) -> None:
        """Timestamps tie; the total order has to come from somewhere, whichever edit arrives first."""
        await admit(alice, "$original", content=text("first"))
        for event_id in arrival:
            await admit(alice, event_id, ts=2_000, content=edit("$original", f"from-{event_id[1:]}"))

        assert await bodies(alice) == ["from-zzz"]

    async def test_edit_before_original_applies_when_the_original_lands(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Edit before original applies when the original lands."""
        await admit(alice, "$edit", ts=2_000, content=edit("$original", "second"))
        assert await bodies(alice) == []

        await admit(alice, "$original", content=text("first"))
        assert await bodies(alice) == ["second"]

    async def test_a_stranger_cannot_evict_the_authors_pending_edit(
        self,
        alice: PrincipalStore,
    ) -> None:
        """The unresolved-edit key includes the sender, and this is why.

        Without it, anyone could send an edit for a message that has not
        arrived yet and displace the real author's edit before it could apply.
        """
        await admit(alice, "$alice-edit", sender=ALICE, ts=2_000, content=edit("$original", "authored"))
        await admit(alice, "$bob-edit", sender=BOB, ts=9_000, content=edit("$original", "forged"))

        await admit(alice, "$original", sender=ALICE, content=text("first"))

        assert await bodies(alice) == ["authored"]

    async def test_an_edit_from_another_sender_never_applies(self, alice: PrincipalStore) -> None:
        """An edit from another sender never applies."""
        await admit(alice, "$original", sender=ALICE, content=text("first"))
        await admit(alice, "$forged", sender=BOB, ts=9_000, content=edit("$original", "forged"))

        assert await bodies(alice) == ["first"]

    async def test_only_the_latest_unresolved_edit_is_kept(self, alice: PrincipalStore) -> None:
        """Only the latest unresolved edit is kept."""
        await admit(alice, "$e1", ts=2_000, content=edit("$original", "one"))
        await admit(alice, "$e2", ts=3_000, content=edit("$original", "two"))
        await admit(alice, "$e3", ts=2_500, content=edit("$original", "middle"))

        await admit(alice, "$original", content=text("first"))

        assert await bodies(alice) == ["two"]

    @pytest.mark.parametrize("edit_count", [1, 5, 25])
    async def test_edit_churn_leaves_one_row_and_no_history(
        self,
        alice: PrincipalStore,
        edit_count: int,
    ) -> None:
        """Streaming rewrites one projected row rather than accumulating messages."""
        await admit(alice, "$original", content=text("chunk 0"))
        for index in range(1, edit_count + 1):
            await admit(
                alice,
                f"$edit-{index:04d}",
                ts=1_000 + index,
                content=edit("$original", f"chunk {index}"),
            )

        page = await alice.read_conversation(room_id=ROOM, thread_id=None, limit=100)
        assert len(page.messages) == 1
        assert page.messages[0].content["body"] == f"chunk {edit_count}"
        assert page.messages[0].logical_event_id == "$original"


class TestRedaction:
    """Deleted content stops being readable in the transaction that admits it."""

    async def test_batch_redaction_lookup_matches_room_and_event_across_principals(
        self,
        journal_store: EventJournalStore,
        alice: PrincipalStore,
    ) -> None:
        """The SQLite and PostgreSQL readers both return only matching room/event pairs."""
        await admit(alice, "$redaction", redacts="$original", kind=EventKind.REDACTION)
        other = journal_store.principal("other")
        await admit(other, "$other-redaction", room_id=OTHER_ROOM, redacts="$second", kind=EventKind.REDACTION)
        refs = [(ROOM, "$original"), (OTHER_ROOM, "$second"), (ROOM, "$second"), (OTHER_ROOM, "$original")]
        assert await journal_store.redacted_event_ids(refs) == set(refs[:2])

    @pytest.mark.parametrize("source_first", [True, False], ids=["source-first", "redaction-first"])
    async def test_tombstoned_pending_turn_source_is_terminal(
        self,
        alice: PrincipalStore,
        *,
        source_first: bool,
    ) -> None:
        """Either admission order retires the source without removing its dedup proof."""
        if not source_first:
            await admit(alice, "$redaction", ts=2_000, redacts="$source", kind=EventKind.REDACTION)
        await admit(alice, "$source", content=text("secret"))
        if source_first:
            await admit(alice, "$redaction", ts=2_000, redacts="$source", kind=EventKind.REDACTION)

        assert not await alice.is_pending("$source")
        settled_source = await alice.load_event("$source")
        assert settled_source is not None
        assert settled_source.source == {}
        assert settled_source.semantic_consumer is None
        assert [event.event_id for event in await alice.pending()] == ["$redaction"]
        assert await bodies(alice) == []

    async def test_a_redaction_outlives_leaving_and_rejoining_the_room(
        self,
        journal_store: EventJournalStore,
        alice: PrincipalStore,
    ) -> None:
        """A rejoin that delivers the message again without its redaction still reads it deleted."""
        await admit_room_membership(alice, ROOM, "join")
        await admit(alice, "$original", content=text("secret"))
        await admit(alice, "$redaction", ts=2_000, redacts="$original", kind=EventKind.REDACTION)
        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)
        await admit_room_membership(alice, ROOM, "join")

        await admit(alice, "$original", ts=3_000, content=text("secret"))

        assert await journal_store.turn_records("agent").read(turn_rows.redacted_events, ROOM, ("$original",)) == {
            "$original",
        }
        assert not await alice.is_pending("$original")
        assert await bodies(alice) == []

    async def test_redaction_settlement_leaves_other_pending_work_unchanged(self, alice: PrincipalStore) -> None:
        """Only a matching turn-backed source becomes terminal."""
        await admit(alice, "$unrelated")
        reaction, _ = message("$reaction", kind=EventKind.REACTION)
        await alice.admit(reaction, None)

        await admit(alice, "$redaction", ts=2_000, redacts="$reaction", kind=EventKind.REDACTION)

        assert [event.event_id for event in await alice.pending()] == ["$unrelated", "$reaction", "$redaction"]

    async def test_redacting_the_original_removes_the_message(self, alice: PrincipalStore) -> None:
        """Redacting the original removes the message."""
        await admit(alice, "$original", content=text("secret"))
        await admit(alice, "$redaction", ts=2_000, redacts="$original", kind=EventKind.REDACTION)

        page = await alice.read_conversation(room_id=ROOM, thread_id=None, limit=50)
        assert page.messages == ()
        assert page.refresh_pending == ()

    async def test_a_redacted_original_cannot_be_resurrected(self, alice: PrincipalStore) -> None:
        """Backfill really does deliver a redaction before what it redacts."""
        await admit(alice, "$redaction", ts=2_000, redacts="$original", kind=EventKind.REDACTION)
        await admit(alice, "$original", content=text("secret"))

        assert await bodies(alice) == []

    async def test_a_redacted_edit_cannot_be_resurrected(self, alice: PrincipalStore) -> None:
        """A redacted edit cannot be resurrected."""
        await admit(alice, "$redaction", ts=3_000, redacts="$edit", kind=EventKind.REDACTION)
        await admit(alice, "$edit", ts=2_000, content=edit("$original", "deleted"))
        await admit(alice, "$original", content=text("first"))

        assert await bodies(alice) == ["first"]

    async def test_redacted_held_edit_refetches_surviving_revision_when_original_arrives(
        self,
        journal_database: Callable[[], EventJournalStore],
    ) -> None:
        """Discarded edit bodies must not make a late original look authoritative."""
        store = journal_database()
        alice = store.principal("agent@alice")
        await admit(alice, "$edit1", ts=2_000, content=edit("$original", "surviving edit"))
        await admit(alice, "$edit2", ts=3_000, content=edit("$original", "deleted edit"))
        await admit(alice, "$redaction", ts=4_000, redacts="$edit2", kind=EventKind.REDACTION)

        assert await _held_edit_bodies(store) == ["{}"]
        await store.close()
        reopened = journal_database()
        alice = reopened.principal("agent@alice")
        await admit(alice, "$original", content=text("original"))

        page = await alice.read_conversation(room_id=ROOM, thread_id=None, limit=50)
        assert page.messages == ()
        assert [request.logical_event_id for request in page.refresh_pending] == ["$original"]
        assert page.refresh_pending[0].revision_event_id == "$edit2"
        assert await _held_edit_bodies(reopened) == []
        await admit(alice, "$late-older-edit", ts=1_500, content=edit("$original", "stale edit"))
        assert await bodies(alice) == []
        assert (
            await alice.read_conversation(room_id=ROOM, thread_id=None, limit=50)
        ).refresh_pending == page.refresh_pending
        assert await alice.install_refetched_revision(
            page.refresh_pending[0],
            revision_event_id="$edit1",
            revision_ts=2_000,
            revision_sender=ALICE,
            content=text("surviving edit"),
        )
        assert await bodies(alice) == ["surviving edit"]

    async def test_redacting_a_target_that_never_arrived_drops_its_held_edit(
        self,
        alice: PrincipalStore,
        journal_store: EventJournalStore,
    ) -> None:
        """The replacement text must not outlive the redaction of what it revises.

        An edit that arrives before its target is parked in ``unresolved_edits``
        with its body, and only the target's arrival collected it. Redacting a
        target that never arrived left the row untouched: the target never
        lands afterwards either, because ``project`` turns it away at the
        tombstone, so nothing was left to collect it for the rest of the
        membership epoch.

        The body is what makes that matter. Settlement blanks the journal's own
        ``source_json``, so this row is the last copy of the replacement text on
        the host -- and `docs/architecture/matrix-event-journal-security.md`
        states the row is deleted the moment its target lands *or is redacted*.
        """
        await admit(alice, "$edit", ts=2_000, content=edit("$original", "secret replacement"))
        assert [body for body in await _held_edit_bodies(journal_store) if "secret replacement" in body]

        await admit(alice, "$redaction", ts=3_000, redacts="$original", kind=EventKind.REDACTION)

        assert await _held_edit_bodies(journal_store) == []

    async def test_a_held_edit_never_coexists_with_a_visible_target(
        self,
        alice: PrincipalStore,
        journal_store: EventJournalStore,
    ) -> None:
        """Why the delete had to move rather than be duplicated.

        An edit is only held when its target has no visible row, and the one
        statement that makes a row visible applies and drops the held edits for
        it in the same transaction. So the two states are mutually exclusive,
        and a delete guarded on the target being visible could only ever match
        nothing -- which is how the guarded one survived without any test
        noticing it did no work.
        """
        await admit(alice, "$original", content=text("first"))
        await admit(alice, "$forged", sender=BOB, ts=2_000, content=edit("$original", "forged"))

        assert await _held_edit_bodies(journal_store) == []
        assert await bodies(alice) == ["first"]

    async def test_redacting_a_superseded_edit_changes_nothing(self, alice: PrincipalStore) -> None:
        """Redacting a superseded edit changes nothing."""
        await admit(alice, "$original", content=text("first"))
        await admit(alice, "$edit1", ts=2_000, content=edit("$original", "second"))
        await admit(alice, "$edit2", ts=3_000, content=edit("$original", "third"))

        await admit(alice, "$redaction", ts=4_000, redacts="$edit1", kind=EventKind.REDACTION)

        page = await alice.read_conversation(room_id=ROOM, thread_id=None, limit=50)
        assert [m.content["body"] for m in page.messages] == ["third"]
        assert page.refresh_pending == ()

    async def test_redacting_the_visible_edit_hides_it_and_asks_for_a_refetch(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Redacting the visible edit hides it and asks for a refetch."""
        await admit(alice, "$original", content=text("first"))
        await admit(alice, "$edit", ts=2_000, content=edit("$original", "second"))

        await admit(alice, "$redaction", ts=3_000, redacts="$edit", kind=EventKind.REDACTION)

        page = await alice.read_conversation(room_id=ROOM, thread_id=None, limit=50)
        assert page.messages == ()
        assert [request.logical_event_id for request in page.refresh_pending] == ["$original"]

    async def test_no_read_of_any_kind_returns_the_redacted_revision(
        self,
        alice: PrincipalStore,
    ) -> None:
        """The gate is the cleared body, not the caller's willingness to wait."""
        await admit(alice, "$original", content=text("first"))
        await admit(alice, "$edit", ts=2_000, content=edit("$original", "deleted"))
        await admit(alice, "$redaction", ts=3_000, redacts="$edit", kind=EventKind.REDACTION)

        page = await alice.read_conversation(room_id=ROOM, thread_id=None, limit=50)
        cursor_page = await alice.read_conversation(
            room_id=ROOM,
            thread_id=None,
            limit=50,
            before=ConversationCursor(created_ts=99_999, logical_event_id="$zzzzz"),
        )
        tiny_page = await alice.read_conversation(room_id=ROOM, thread_id=None, limit=1)

        for read in (page, cursor_page, tiny_page):
            assert all(m.content["body"] != "deleted" for m in read.messages)

    async def test_the_refresh_token_survives_a_restart(
        self,
        journal_store: EventJournalStore,
    ) -> None:
        """A pending refetch is durable, so a crash cannot un-hide the content."""
        store = journal_store.principal("agent@alice")
        await admit(store, "$original", content=text("first"))
        await admit(store, "$edit", ts=2_000, content=edit("$original", "deleted"))
        await admit(store, "$redaction", ts=3_000, redacts="$edit", kind=EventKind.REDACTION)

        reopened = journal_store.principal("agent@alice")
        page = await reopened.read_conversation(room_id=ROOM, thread_id=None, limit=50)
        assert page.messages == ()
        assert len(page.refresh_pending) == 1

    async def test_a_failed_refetch_keeps_the_message_hidden(self, alice: PrincipalStore) -> None:
        """A failed refetch keeps the message hidden."""
        await admit(alice, "$original", content=text("first"))
        await admit(alice, "$edit", ts=2_000, content=edit("$original", "deleted"))
        await admit(alice, "$redaction", ts=3_000, redacts="$edit", kind=EventKind.REDACTION)

        requests = await refreshes(alice)
        assert len(requests) == 1

        still_pending = await refreshes(alice)
        assert still_pending == requests

    async def test_a_thread_read_can_repair_its_own_root(self, alice: PrincipalStore) -> None:
        """A read that can see a message must be able to repair it.

        The root belongs to the room conversation, so a thread read merges it
        in. The refetch debt it owes has to be merged in by that same read, or a
        strict thread read raises forever: it reports the root as needing a
        refetch that nothing will ever be asked to perform.
        """
        await admit(alice, "$root", content=text("first"))
        await admit(alice, "$reply", ts=2_000, thread_id="$root")
        await admit(alice, "$edit", ts=3_000, content=edit("$root", "deleted"))
        await admit(alice, "$redaction", ts=4_000, redacts="$edit", kind=EventKind.REDACTION)

        requests = await refreshes(alice, thread_id="$root")

        assert [request.logical_event_id for request in requests] == ["$root"]

    async def test_a_successful_refetch_installs_the_server_revision(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A successful refetch installs the server revision."""
        await admit(alice, "$original", content=text("first"))
        await admit(alice, "$edit", ts=2_000, content=edit("$original", "deleted"))
        await admit(alice, "$redaction", ts=3_000, redacts="$edit", kind=EventKind.REDACTION)
        request = (await refreshes(alice))[0]

        installed = await alice.install_refetched_revision(
            request,
            revision_event_id="$original",
            revision_ts=1_000,
            revision_sender="alice",
            content=text("first"),
        )

        assert installed
        assert await bodies(alice) == ["first"]
        assert await refreshes(alice) == ()

    async def test_a_refetch_cannot_install_a_revision_that_was_itself_redacted(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A redaction the token cannot see must still stop the install.

        Redacting a revision that is not the one on screen matches no visible
        row, so it correctly moves no refresh token -- but it does record a
        tombstone. A refetch already in flight, having picked that very revision
        off the server, still matches the token it was issued with. Without the
        tombstone check it would install a body the sender deleted, and nothing
        later disturbs it: hydration does not re-run under the same membership,
        so the deleted text would reach every prompt, summary and export of the
        room from then on.
        """
        await admit(alice, "$original", content=text("first"))
        await admit(alice, "$e1", ts=2_000, content=edit("$original", "first edit"))
        await admit(alice, "$e2", ts=3_000, content=edit("$original", "second edit"))
        await admit(alice, "$red2", ts=4_000, redacts="$e2", kind=EventKind.REDACTION)
        request = (await refreshes(alice))[0]

        # Redacting the superseded revision the refetch happens to be carrying.
        await admit(alice, "$red1", ts=5_000, redacts="$e1", kind=EventKind.REDACTION)

        installed = await alice.install_refetched_revision(
            request,
            revision_event_id="$e1",
            revision_ts=2_000,
            revision_sender="alice",
            content=text("first edit"),
        )

        assert installed is None
        assert "first edit" not in await bodies(alice)

    async def test_a_newer_edit_beats_an_in_flight_refetch(self, alice: PrincipalStore) -> None:
        """The refetch read the server before the newer edit existed."""
        await admit(alice, "$original", content=text("first"))
        await admit(alice, "$edit", ts=2_000, content=edit("$original", "deleted"))
        await admit(alice, "$redaction", ts=3_000, redacts="$edit", kind=EventKind.REDACTION)
        stale_request = (await refreshes(alice))[0]

        await admit(alice, "$newer", ts=4_000, content=edit("$original", "newest"))

        installed = await alice.install_refetched_revision(
            stale_request,
            revision_event_id="$original",
            revision_ts=1_000,
            revision_sender="alice",
            content=text("first"),
        )

        assert installed is None
        assert await bodies(alice) == ["newest"]

    async def test_a_stale_zero_token_cannot_drop_a_newer_outbox_projection(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Revision identity must disambiguate sidecar debts projected outside ingress."""
        await admit(alice, "$target", sender="alice", content=text("first"))

        async def acknowledge_sidecar_edit(turn_id: str, event_id: str, timestamp: int) -> None:
            content = sidecar(edit("$target", event_id))
            await alice.enqueue_matrix_delivery(
                delivery_id=turn_id,
                stage=DeliveryStage.FINAL,
                room_id=ROOM,
                thread_id=None,
                payload=content,
                edits_event_id="$target",
            )
            await alice.claim_matrix_delivery(delivery_id=turn_id, stage=DeliveryStage.FINAL)
            await alice.acknowledge_matrix_delivery(
                delivery_id=turn_id,
                stage=DeliveryStage.FINAL,
                event_id=event_id,
                delivered_projections=(
                    projection(
                        event_id,
                        sender="alice",
                        ts=timestamp,
                        content=content,
                    ),
                ),
            )

        await acknowledge_sidecar_edit("$first-turn", "$first-edit", 2_000)
        stale_request = (await refreshes(alice))[0]
        await acknowledge_sidecar_edit("$second-turn", "$second-edit", 3_000)

        assert not await alice.drop_refetched_message(stale_request)
        assert [request.logical_event_id for request in await refreshes(alice)] == ["$target"]

    async def test_a_refetch_can_remove_a_message_the_server_lost(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A refetch can remove a message the server lost."""
        await admit(alice, "$original", content=text("first"))
        await admit(alice, "$edit", ts=2_000, content=edit("$original", "deleted"))
        await admit(alice, "$redaction", ts=3_000, redacts="$edit", kind=EventKind.REDACTION)
        request = (await refreshes(alice))[0]

        assert await alice.drop_refetched_message(request)
        page = await alice.read_conversation(room_id=ROOM, thread_id=None, limit=50)
        assert page.messages == ()
        assert page.refresh_pending == ()


async def corrupt(store: PrincipalStore, *event_ids: str) -> None:
    """Make some admitted rows' replay payloads undecodable, in one transaction."""
    placeholders = ", ".join("?" for _ in event_ids)
    await store._backend.write(
        lambda transaction: transaction.execute(
            f"UPDATE journal_events SET source_json = ? WHERE event_id IN ({placeholders})",  # noqa: S608
            ("{", *event_ids),
        ),
    )


class TestUnreadableRowsDoNotEndTheBacklog:
    """A short page of pending work has to mean one thing, or paging is a lie."""

    async def test_room_pages_keep_order_and_unreadable_cursor(
        self,
        alice: PrincipalStore,
        journal_store: EventJournalStore,
    ) -> None:
        """Room selection must seek past its own corrupt row without mixing owners."""
        await admit(alice, "$first", ts=9_000)
        await admit(alice, "$other", room_id="!other:example.org")
        await admit(journal_store.principal("agent@bob"), "$foreign")
        await admit(alice, "$corrupt")
        await admit(alice, "$last", ts=1_000)
        await corrupt(alice, "$corrupt")

        page = await alice.pending(room_id=ROOM, limit=2)

        assert [event.event_id for event in page] == ["$first"]
        assert page.unreadable_rows == 1
        assert not page.reached_end
        tail = await alice.pending(room_id=ROOM, limit=2, after_receipt_order=page.resume_after)
        assert [event.event_id for event in tail] == ["$last"]
        assert tail.reached_end
        assert [event.event_id for event in await alice.pending(room_id="!other:example.org")] == ["$other"]

    async def test_a_corrupt_row_shortens_its_page_without_ending_the_backlog(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A caller paging on the result length would stop here and never resume.

        Dropping the row is right -- nothing ran, so nothing may claim it did --
        but a page that comes back short for that reason is indistinguishable
        from the end of the backlog *by its length*. Everything behind the
        corrupt row would then be durable work no scan looks at again, so the
        page has to say it stopped short and where to resume.
        """
        for index in range(5):
            await admit(alice, f"$m{index}", ts=1_000 + index)
        await corrupt(alice, "$m1")

        page = await alice.pending(limit=4)

        assert [event.event_id for event in page] == ["$m0", "$m2", "$m3"]
        assert page.unreadable_rows == 1
        assert not page.reached_end
        assert [event.event_id for event in await alice.pending(limit=4, after_receipt_order=page.resume_after)] == [
            "$m4",
        ]

    async def test_a_page_of_nothing_but_corrupt_rows_still_carries_a_cursor(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Otherwise the scan stalls: no events back, and no cursor to move past."""
        for index in range(3):
            await admit(alice, f"$m{index}", ts=1_000 + index)
        await corrupt(alice, "$m0", "$m1")

        page = await alice.pending(limit=2)

        assert page == ()
        assert page.unreadable_rows == 2
        assert not page.reached_end
        assert [event.event_id for event in await alice.pending(limit=2, after_receipt_order=page.resume_after)] == [
            "$m2",
        ]

    async def test_a_short_page_still_means_the_end_of_the_backlog(
        self,
        alice: PrincipalStore,
    ) -> None:
        """The signal the caller paginates on has to keep working."""
        for index in range(3):
            await admit(alice, f"$m{index}", ts=1_000 + index)

        assert len(await alice.pending(limit=10)) == 3
        assert await alice.pending(limit=10, after_receipt_order=1_000) == ()


class TestAPageIsBoundedByTheRowsItReads:
    """A page's limit counts rows the query read, not events it managed to decode."""

    async def test_a_page_stops_at_its_row_limit_with_readable_work_behind_it(
        self,
        alice: PrincipalStore,
    ) -> None:
        """The whole bound is this: one query's worth of rows, then report.

        Going back for more rows because too few decoded is what made the read
        unbounded, and it is invisible unless the events behind the corruption
        are readable -- a page that returns them read more rows than it was
        given a limit of.
        """
        for index in range(8):
            await admit(alice, f"$m{index}", ts=1_000 + index)
        await corrupt(alice, "$m0", "$m1")

        page = await alice.pending(limit=4)

        assert [event.event_id for event in page] == ["$m2", "$m3"]
        assert page.unreadable_rows == 2
        assert not page.reached_end
        # Four rows read, so the next pass starts on the fifth and nothing in
        # between is skipped or repeated.
        assert [event.event_id for event in await alice.pending(limit=4, after_receipt_order=page.resume_after)] == [
            "$m4",
            "$m5",
            "$m6",
            "$m7",
        ]

    async def test_a_corrupt_prefix_does_not_cost_one_pass_the_whole_backlog(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A bounded read that keeps querying until something decodes is not bounded.

        The rows are read inside one transaction and every one of them is
        logged, so a corrupt prefix long enough turns each wake of the pending
        scan into a scan of the entire pending table. The pass has to be able
        to stop part way and say so.
        """
        for index in range(12):
            await admit(alice, f"$m{index:02d}", ts=1_000 + index)
        await corrupt(alice, *(f"$m{index:02d}" for index in range(11)))

        page = await alice.pending(limit=4)

        assert page == ()
        assert page.unreadable_rows == 4
        assert not page.reached_end
        assert page.resume_after is not None

    async def test_a_pass_that_ran_out_of_budget_resumes_past_what_it_read(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Bounding the pass may not cost the events behind the corruption.

        The resume point is the last row looked at rather than the last event
        returned, which is the only version of it that exists when a page
        decodes nothing at all.
        """
        for index in range(12):
            await admit(alice, f"$m{index:02d}", ts=1_000 + index)
        await corrupt(alice, *(f"$m{index:02d}" for index in range(11)))

        seen: list[str] = []
        cursor: int | None = None
        for _ in range(12):
            page = await alice.pending(limit=4, after_receipt_order=cursor)
            seen.extend(event.event_id for event in page)
            if page.reached_end:
                break
            cursor = page.resume_after

        assert seen == ["$m11"]


async def _read_with_writes_between_page_queries(
    store: EventJournalStore,
    writes: Callable[[], Iterable[Awaitable[object]]],
    *,
    thread_id: str | None,
    limit: int,
) -> ConversationPage:
    """Read one page of agent@alice, committing ``writes`` after its size query and before its content query."""
    loop = asyncio.get_running_loop()

    def land() -> None:
        for write in writes():
            asyncio.run_coroutine_threadsafe(write, loop).result(SETTLE_TIMEOUT_SECONDS)

    return await store.backend.read(
        lambda transaction: reads.read_conversation(
            _PausingTransaction(transaction, land, lambda sql: reads._PAGE_SIZE_COLUMNS in sql),
            "agent@alice",
            room_id=ROOM,
            thread_id=thread_id,
            limit=limit,
        ),
    )


class TestBoundedReads:
    """Reads are paged; there is no call that returns a whole room."""

    async def test_a_read_requires_a_positive_limit(self, alice: PrincipalStore) -> None:
        """A read requires a positive limit."""
        with pytest.raises(ValueError, match="positive limit"):
            await alice.read_conversation(room_id=ROOM, thread_id=None, limit=0)

    async def test_replies_landing_mid_read_do_not_push_the_root_out_of_the_page(
        self,
        journal_database: Callable[[], EventJournalStore],
    ) -> None:
        """A page holds the rows it was sized on, whatever lands before its content is loaded.

        The page is sized in one query and loaded in a second. Before reads
        ran against one snapshot, replies committed in between pushed the
        oldest sized rows, the thread root first, out of the second query's
        window while the page still reported nothing behind it.
        A thread summary read that page as the whole thread and titled it from
        a mid-thread reply.
        """
        store = journal_database()
        alice = store.principal("agent@alice")
        replies = journal_database().principal("agent@alice")
        await admit(alice, "$root", ts=1_000)
        await admit(alice, "$answer", ts=2_000, thread_id="$root")

        page = await _read_with_writes_between_page_queries(
            store,
            lambda: [admit(replies, f"$reply{index}", ts=3_000 + index, thread_id="$root") for index in range(2)],
            thread_id="$root",
            limit=50,
        )

        assert [m.logical_event_id for m in page.messages] == ["$root", "$answer"]
        assert page.next_cursor is None

    async def test_a_read_does_not_see_a_write_committed_between_its_statements(
        self,
        journal_database: Callable[[], EventJournalStore],
    ) -> None:
        """Every statement of one read sees the same snapshot.

        SQLite reads ran in autocommit and PostgreSQL reads at READ COMMITTED,
        so each statement saw whatever had committed by then. A redaction
        landing between a page's size and content queries left the page sized
        on a row it could not load, and the page came back empty.
        """
        store = journal_database()
        alice = store.principal("agent@alice")
        redactions = journal_database().principal("agent@alice")
        await admit(alice, "$old", ts=1_000)
        await admit(alice, "$new", ts=2_000)

        page = await _read_with_writes_between_page_queries(
            store,
            lambda: [admit(redactions, "$redaction", ts=3_000, kind=EventKind.REDACTION, redacts="$new")],
            thread_id=None,
            limit=1,
        )

        assert [m.logical_event_id for m in page.messages] == ["$new"]
        assert page.next_cursor is not None
        behind = await alice.read_conversation(room_id=ROOM, thread_id=None, limit=1, before=page.next_cursor)
        assert [m.logical_event_id for m in behind.messages] == ["$old"]

    async def test_pages_walk_backwards_without_gaps_or_repeats(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Pages walk backwards without gaps or repeats."""
        for index in range(25):
            await admit(alice, f"$m{index:03d}", ts=1_000 + index)

        seen = [event_id for page in await conversation_pages(alice, limit=7) for event_id in page]

        assert seen == [f"$m{index:03d}" for index in range(25)]

    async def test_a_page_stops_at_its_content_budget_and_pages_on(
        self,
        alice: PrincipalStore,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A row limit does not bound a read whose rows anyone can make megabytes long.

        The page keeps its newest messages that fit the budget and hands back a
        cursor, so a reader sees history behind it instead of a whole thread.
        """
        monkeypatch.setattr(reads, "PAGE_CONTENT_BUDGET_BYTES", 2_500)
        for index in range(5):
            await admit(alice, f"$m{index}", ts=1_000 + index, content=text("x" * 1_000))

        assert await conversation_pages(alice, limit=50) == [["$m0"], ["$m1", "$m2"], ["$m3", "$m4"]]

    async def test_a_page_of_containers_stops_at_its_decoded_budget_and_pages_on(
        self,
        alice: PrincipalStore,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Rows that fit the byte budget still stop where their containers would decode too large."""
        monkeypatch.setattr(reads, "_PAGE_DECODED_BUDGET_BYTES", 40_000)
        for index in range(4):
            await admit(alice, f"$m{index}", ts=1_000 + index, content=text("x") | {"pad": [[]] * 100})

        assert await conversation_pages(alice, limit=50) == [["$m0", "$m1"], ["$m2", "$m3"]]

    async def test_a_sqlite_library_without_octet_length_still_sizes_pages(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Libraries before SQLite 3.43 have no ``octet_length``, so the backend supplies one."""
        measured: list[object] = []
        supplied = sqlite_backend._octet_length

        def measuring(value: str | bytes | None) -> int | None:
            measured.append(value)
            return supplied(value)

        monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 42, 0))
        monkeypatch.setattr(sqlite_backend, "_octet_length", measuring)
        monkeypatch.setattr(reads, "PAGE_CONTENT_BUDGET_BYTES", 2_500)
        store = EventJournalStore.open_sqlite(tmp_path / "older-library.db")
        try:
            principal = store.principal("agent@alice")
            for index in range(3):
                await admit(principal, f"$m{index}", ts=1_000 + index, content=text("x" * 1_000))

            page = await principal.read_conversation(room_id=ROOM, thread_id=None, limit=50)
        finally:
            await store.close()

        assert [m.logical_event_id for m in page.messages] == ["$m1", "$m2"]
        assert page.next_cursor is not None
        assert measured

    @pytest.mark.parametrize("padding", _PADDING_COSTLIEST_TO_DECODE.values(), ids=_PADDING_COSTLIEST_TO_DECODE)
    async def test_a_page_of_the_costliest_json_to_decode_stays_small_in_memory(
        self,
        alice: PrincipalStore,
        padding: list[object],
    ) -> None:
        """The budget bounds what a page decodes to, not only what it stores.

        Every decoded JSON value is a Python object, so a list of short strings
        or numbers decodes to about 10 times its stored size, one of one-key
        objects to about 24 and nested empty containers to about 45. A budget
        sized for text let anyone who can post make one page hold hundreds of
        megabytes, once for every agent reading the thread.
        """
        content = text("x") | {"pad": padding}
        stored_bytes = len(json.dumps(content, separators=(",", ":")))
        for index in range(reads.PAGE_CONTENT_BUDGET_BYTES // stored_bytes + 2):
            await admit(alice, f"$m{index:04d}", ts=1_000 + index, content=content)

        tracemalloc.start()
        try:
            page = await alice.read_conversation(room_id=ROOM, thread_id=None, limit=2_000)
            _held, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        assert page.next_cursor is not None
        assert peak <= _MOST_ONE_PAGE_MAY_DECODE_TO
        assert peak >= reads._PAGE_DECODED_BUDGET_BYTES // 2

    @pytest.mark.parametrize("json_results", [False, True], ids=["text-results", "json-results"])
    async def test_a_page_of_ordinary_replies_fills_its_content_budget(
        self,
        alice: PrincipalStore,
        json_results: bool,
    ) -> None:
        """Prose, code and tool traces decode to about their stored size, so the decoded cap does not cut them short.

        Tool results are often JSON text, whose separators sit inside strings and cost nothing extra to decode.
        """
        sentence = "The agent read the file and reported back: 12 tests passed, none failed. "
        if json_results:
            sentence = json.dumps({"passed": 12, "failed": 0, "files": ["a.py", "b.py", "c.py"], "ok": True}) + " "
        code = "```python\ndef handle(event: dict[str, object], *, limit: int = 10) -> list[str]:\n    ...\n```\n"
        trace = [
            {
                "type": "tool_call_completed",
                "tool_name": "read_file",
                "args_preview": f"path=src/mindroom/module_{index}.py, limit=200",
                "result_preview": sentence * 5,
                "truncated": False,
            }
            for index in range(20)
        ]
        content = text(sentence * 250 + code * 20) | {
            "format": "org.matrix.custom.html",
            "formatted_body": f"<p>{sentence * 250}</p>",
            "io.mindroom.tool_trace": {"version": 2, "events": trace},
        }
        stored_bytes = len(json.dumps(content, separators=(",", ":")))
        for index in range(reads.PAGE_CONTENT_BUDGET_BYTES // stored_bytes + 2):
            await admit(alice, f"$m{index:04d}", ts=1_000 + index, content=content)

        page = await alice.read_conversation(room_id=ROOM, thread_id=None, limit=2_000)

        assert page.next_cursor is not None
        assert len(page.messages) == reads.PAGE_CONTENT_BUDGET_BYTES // stored_bytes

    async def test_a_page_is_chronological(self, alice: PrincipalStore) -> None:
        """A page is chronological."""
        for index in range(5):
            await admit(alice, f"$m{index}", ts=1_000 + index)

        page = await alice.read_conversation(room_id=ROOM, thread_id=None, limit=5)
        assert [m.created_ts for m in page.messages] == [1_000, 1_001, 1_002, 1_003, 1_004]

    async def test_threads_are_separate_conversations(self, alice: PrincipalStore) -> None:
        """Threads are separate conversations."""
        await admit(alice, "$room-message")
        await admit(alice, "$thread-message", thread_id="$root")

        assert await bodies(alice) == ["$room-message"]
        assert await bodies(alice, thread_id="$root") == ["$thread-message"]

    async def test_a_thread_read_includes_its_root(self, alice: PrincipalStore) -> None:
        """The root has no thread relation of its own, but the thread is about it."""
        await admit(alice, "$root", ts=1_000)
        await admit(alice, "$reply", ts=2_000, thread_id="$root")

        assert await bodies(alice, thread_id="$root") == ["$root", "$reply"]

    async def test_the_root_appears_once_even_when_it_is_also_a_reply(
        self,
        alice: PrincipalStore,
    ) -> None:
        """The root appears once even when it is also a reply."""
        await admit(alice, "$root", ts=1_000, thread_id="$root")
        await admit(alice, "$reply", ts=2_000, thread_id="$root")

        assert await bodies(alice, thread_id="$root") == ["$root", "$reply"]

    async def test_a_thread_root_still_belongs_to_the_room_conversation(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A thread root still belongs to the room conversation."""
        await admit(alice, "$root", ts=1_000)
        await admit(alice, "$reply", ts=2_000, thread_id="$root")

        assert await bodies(alice) == ["$root"]

    async def test_a_thread_page_respects_its_limit_with_the_root_merged(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A thread page respects its limit with the root merged."""
        await admit(alice, "$root", ts=1_000)
        for index in range(5):
            await admit(alice, f"$reply{index}", ts=2_000 + index, thread_id="$root")

        page = await alice.read_conversation(room_id=ROOM, thread_id="$root", limit=3)

        assert [m.logical_event_id for m in page.messages] == ["$reply2", "$reply3", "$reply4"]

    async def test_paging_a_thread_reaches_the_root_last(self, alice: PrincipalStore) -> None:
        """Paging a thread reaches the root last."""
        await admit(alice, "$root", ts=1_000)
        for index in range(5):
            await admit(alice, f"$reply{index}", ts=2_000 + index, thread_id="$root")

        seen = [event_id for page in await conversation_pages(alice, limit=2, thread_id="$root") for event_id in page]

        assert seen == ["$root", "$reply0", "$reply1", "$reply2", "$reply3", "$reply4"]

    async def test_ordering_agrees_with_python_for_mixed_case_ids(
        self,
        alice: PrincipalStore,
    ) -> None:
        """SQLite, PostgreSQL, and Python must agree on the cursor's order.

        PostgreSQL's default locale can sort ``'a'`` before ``'B'`` while
        SQLite and Python sort by byte. If the cursor column is not pinned to
        byte order, paging silently skips or repeats rows on one backend only.
        """
        identifiers = ["$aaa", "$BBB", "$aBc", "$Abc", "$zzz", "$ZZZ"]
        for event_id in identifiers:
            await admit(alice, event_id, ts=5_000)

        page = await alice.read_conversation(room_id=ROOM, thread_id=None, limit=10)
        assert [m.logical_event_id for m in page.messages] == sorted(identifiers)

    async def test_cursor_paging_matches_byte_order_across_a_timestamp_tie(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Cursor paging matches byte order across a timestamp tie."""
        identifiers = ["$aaa", "$BBB", "$aBc", "$Abc", "$zzz", "$ZZZ"]
        for event_id in identifiers:
            await admit(alice, event_id, ts=5_000)

        seen = [event_id for page in await conversation_pages(alice, limit=2) for event_id in page]

        assert seen == sorted(identifiers)


class TestStoreGeneration:
    """The identity a sync checkpoint is saved beside."""

    async def test_the_generation_is_minted_once_and_then_kept(
        self,
        journal_store: EventJournalStore,
    ) -> None:
        """A second open must not rewrite it.

        This is the whole mechanism. If reopening the store minted a new
        generation, every saved checkpoint would be rejected on every restart
        and the bot would resync from scratch forever. If it *overwrote* the
        stored one, no checkpoint would ever be rejected and a replaced
        database would silently resume from a token covering events it never
        saw.
        """
        first = await journal_store.generation(new_generation="born-here")
        second = await journal_store.generation(new_generation="a-later-process")

        assert first == "born-here"
        assert second == "born-here"

    async def test_a_different_database_has_a_different_generation(
        self,
        journal_store: EventJournalStore,
        tmp_path: Path,
    ) -> None:
        """Two stores must not agree, or the check proves nothing."""
        mine = await journal_store.generation(new_generation="mine")
        replacement = EventJournalStore.open_sqlite(tmp_path / "replacement.db")
        try:
            theirs = await replacement.generation(new_generation="theirs")
        finally:
            await replacement.close()

        assert mine != theirs

    async def test_the_generation_belongs_to_the_database_not_a_principal(
        self,
        journal_store: EventJournalStore,
    ) -> None:
        """Every principal in one database lost the same history if it were replaced."""
        generation = await journal_store.generation(new_generation="shared")

        await admit(journal_store.principal(ALICE), "$only-alice")
        assert await journal_store.principal(BOB).load_event("$only-alice") is None
        assert await journal_store.generation(new_generation="ignored") == generation


class TestAdmittedThreadId:
    """What the journal already knows about an event's place in a thread."""

    @pytest.mark.parametrize(
        "thread_id",
        ["thread\x00root", "thread\ud800", "$" + "a" * 5_000],
        ids=["nul", "surrogate", "overlong"],
    )
    async def test_encode_thread_id_rejects_unstorable_text(self, thread_id: str) -> None:
        """Typed thread IDs must be safe for either SQL backend before encoding them for storage."""
        with pytest.raises(ValueError, match="thread ID must be storable text"):
            encode_thread_id(thread_id)

    @pytest.mark.parametrize(
        "target",
        ["$target\x00suffix", "$target\ud800", "$" + "a" * 5_000],
        ids=["nul", "surrogate", "overlong"],
    )
    @pytest.mark.parametrize("field_name", ["thread_id", "redacts_event_id"])
    async def test_direct_batch_admission_rejects_unstorable_targets(self, target: str, field_name: str) -> None:
        """A caller cannot bypass relation extraction by supplying an invalid admission view."""
        event, projected = message("$event", thread_id=target if field_name == "thread_id" else None)
        record = IngestionRecordAdmission(
            IngestionRecordDisposition.SEMANTIC_EVENT,
            event=event,
            projected=replace(projected, **{field_name: target}),
        )
        with pytest.raises(IngestionBatchValidationError, match="Invalid ingestion record admission"):
            journal.validate_ingestion_batch_admission(IngestionBatchAdmission(uuid.uuid4(), 1, (record,)))

    async def test_an_unseen_event_is_reported_as_unseen(self, alice: PrincipalStore) -> None:
        """An unseen event is reported as unseen, not as thread-less."""
        assert await alice.admitted_thread_id(room_id=ROOM, event_id="$never") == (False, None)

    async def test_a_room_event_is_admitted_and_in_no_thread(self, alice: PrincipalStore) -> None:
        """These two answers are opposite situations and only one is worth a fetch."""
        await admit(alice, "$room-message")

        assert await alice.admitted_thread_id(room_id=ROOM, event_id="$room-message") == (True, None)

    async def test_a_thread_reply_reports_its_root(self, alice: PrincipalStore) -> None:
        """A thread reply reports its root."""
        await admit(alice, "$reply", thread_id="$root")

        assert await alice.admitted_thread_id(room_id=ROOM, event_id="$reply") == (True, "$root")

    async def test_a_context_only_event_still_answers(self, alice: PrincipalStore) -> None:
        """Settlement clears the replay payload, not the relation the row records."""
        await admit(alice, "$context", thread_id="$root", event_class=EventClass.CONTEXT_ONLY)

        assert await alice.admitted_thread_id(room_id=ROOM, event_id="$context") == (True, "$root")

    async def test_another_room_does_not_answer(self, alice: PrincipalStore) -> None:
        """Another room does not answer."""
        await admit(alice, "$reply", thread_id="$root")

        assert await alice.admitted_thread_id(room_id=OTHER_ROOM, event_id="$reply") == (False, None)


class TestReadingAWholeRoom:
    """A room read spans every thread and the room level after a cursor."""

    async def _ids_after(self, store: PrincipalStore, after: ConversationCursor | None, limit: int = 50) -> list[str]:
        page = await store.read_room_after(room_id=ROOM, after=after, limit=limit)
        return [m.logical_event_id for m in page.messages]

    async def test_read_room_after_spans_threads_oldest_first(self, alice: PrincipalStore) -> None:
        """Room-level messages, a thread's root and replies, and other threads come together by time."""
        await admit(alice, "$root", ts=1_000)
        await admit(alice, "$other-thread", ts=1_500, thread_id="$elsewhere")
        await admit(alice, "$reply", ts=2_000, thread_id="$root")
        await admit(alice, "$room-level", ts=3_000)

        page = await alice.read_room_after(room_id=ROOM, after=None, limit=50)

        assert [m.logical_event_id for m in page.messages] == ["$root", "$other-thread", "$reply", "$room-level"]
        assert page.refresh_pending == ()
        assert page.last_cursor == ConversationCursor(created_ts=3_000, logical_event_id="$room-level")

    async def test_read_room_after_excludes_cursor_and_before(self, alice: PrincipalStore) -> None:
        """The cursor is exclusive, and a tie on time resolves by event ID."""
        await admit(alice, "$a", ts=1_000)
        await admit(alice, "$b", ts=2_000, thread_id="$a")
        await admit(alice, "$c", ts=2_000)
        await admit(alice, "$d", ts=3_000)

        after = ConversationCursor(created_ts=2_000, logical_event_id="$b")

        assert await self._ids_after(alice, after) == ["$c", "$d"]
        assert await self._ids_after(alice, ConversationCursor(created_ts=3_000, logical_event_id="$d")) == []

    async def test_read_room_after_limit(self, alice: PrincipalStore) -> None:
        """A limited page is the oldest messages, and its last cursor continues the read."""
        for index in range(5):
            await admit(alice, f"$m{index}", ts=1_000 + index, thread_id="$t" if index % 2 else None)

        first = await alice.read_room_after(room_id=ROOM, after=None, limit=2)
        second = await alice.read_room_after(room_id=ROOM, after=first.last_cursor, limit=2)
        last = await alice.read_room_after(room_id=ROOM, after=second.last_cursor, limit=2)

        assert [m.logical_event_id for m in first.messages] == ["$m0", "$m1"]
        assert [m.logical_event_id for m in second.messages] == ["$m2", "$m3"]
        assert [m.logical_event_id for m in last.messages] == ["$m4"]
        assert (first.more, second.more, last.more) == (True, True, False)
        with pytest.raises(ValueError, match="positive limit"):
            await alice.read_room_after(room_id=ROOM, after=None, limit=0)

    async def test_read_room_after_other_principal_sees_nothing(
        self,
        alice: PrincipalStore,
        journal_store: EventJournalStore,
    ) -> None:
        """Another principal's view, and another room, hold none of these messages."""
        await admit(alice, "$a", ts=1_000)
        bob = journal_store.principal("agent@bob")

        assert (await bob.read_room_after(room_id=ROOM, after=None, limit=50)).messages == ()
        assert await bob.latest_room_cursor(room_id=ROOM) is None
        assert (await alice.read_room_after(room_id=OTHER_ROOM, after=None, limit=50)).messages == ()

    async def _pending_message(self, store: PrincipalStore, event_id: str, ts: int) -> None:
        """Admit a message whose visible revision was then redacted, so it owes a refetch."""
        await admit(store, event_id, ts=ts, content=text("first"))
        await admit(store, f"{event_id}-edit", ts=ts + 1, content=edit(event_id, "deleted"))
        await admit(store, f"{event_id}-redaction", ts=ts + 2, redacts=f"{event_id}-edit", kind=EventKind.REDACTION)

    async def test_a_pending_row_in_the_middle_stops_the_page_before_it(self, alice: PrincipalStore) -> None:
        """The cursor never passes a message that is not in the page."""
        await admit(alice, "$a", ts=1_000)
        await self._pending_message(alice, "$p", 2_000)
        await admit(alice, "$z", ts=5_000, thread_id="$a")

        page = await alice.read_room_after(room_id=ROOM, after=None, limit=50)

        assert [m.logical_event_id for m in page.messages] == ["$a"]
        assert [r.logical_event_id for r in page.refresh_pending] == ["$p"]
        assert page.last_cursor == ConversationCursor(1_000, "$a")
        assert page.stopped_at == ConversationCursor(2_000, "$p")

    async def test_a_pending_first_row_makes_no_progress_and_resolves_later(self, alice: PrincipalStore) -> None:
        """An empty page keeps the held cursor, and the message returns once its refetch resolves."""
        await admit(alice, "$a", ts=1_000)
        await self._pending_message(alice, "$p", 2_000)
        await admit(alice, "$z", ts=5_000)
        held = ConversationCursor(1_000, "$a")

        page = await alice.read_room_after(room_id=ROOM, after=held, limit=50)

        assert page.messages == ()
        assert page.last_cursor is None
        assert page.stopped_at == ConversationCursor(2_000, "$p")
        assert [r.logical_event_id for r in page.refresh_pending] == ["$p"]
        skipped = await alice.read_room_after(room_id=ROOM, after=page.stopped_at, limit=50)
        assert [m.logical_event_id for m in skipped.messages] == ["$z"]
        installed = await alice.install_refetched_revision(
            page.refresh_pending[0],
            revision_event_id="$p",
            revision_ts=2_000,
            revision_sender="alice",
            content=text("first"),
        )
        assert installed
        resolved = await alice.read_room_after(room_id=ROOM, after=held, limit=50)
        assert [m.logical_event_id for m in resolved.messages] == ["$p", "$z"]
        assert resolved.refresh_pending == ()
        assert resolved.stopped_at is None

    async def test_read_room_after_shows_the_latest_revision_and_hides_a_redacted_one(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Edits are projected into the message, and a redacted revision is reported, as in read_conversation."""
        await admit(alice, "$a", ts=1_000, content=text("old"))
        await admit(alice, "$a-edit", ts=2_000, content=edit("$a", "new"))
        await self._pending_message(alice, "$p", 3_000)

        page = await alice.read_room_after(room_id=ROOM, after=None, limit=50)
        conversation = await alice.read_conversation(room_id=ROOM, thread_id=None, limit=50)

        assert [str(m.content["body"]) for m in page.messages] == ["new"]
        assert page.refresh_pending == conversation.refresh_pending
        assert [m.logical_event_id for m in conversation.messages] == ["$a"]

    async def test_a_page_cut_by_the_content_budget_continues_from_its_cursor(
        self,
        alice: PrincipalStore,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A page ends before the limit when its content passes the budget, and the rest follows."""
        monkeypatch.setattr(reads, "PAGE_CONTENT_BUDGET_BYTES", 2_500)
        for index in range(5):
            await admit(alice, f"$m{index}", ts=1_000 + index, content=text("x" * 1_000))

        collected: list[str] = []
        cursor = None
        sizes = []
        while True:
            page = await alice.read_room_after(room_id=ROOM, after=cursor, limit=50)
            if not page.messages:
                break
            sizes.append(len(page.messages))
            collected += [m.logical_event_id for m in page.messages]
            cursor = page.last_cursor

        assert sizes[0] < 5
        assert collected == [f"$m{index}" for index in range(5)]

    async def test_latest_room_cursor(self, alice: PrincipalStore) -> None:
        """The newest message of the room, in any thread, is the cursor."""
        assert await alice.latest_room_cursor(room_id=ROOM) is None
        await admit(alice, "$a", ts=1_000)
        await admit(alice, "$b", ts=2_000, thread_id="$a")
        await admit(alice, "$c", ts=2_000)

        assert await alice.latest_room_cursor(room_id=ROOM) == ConversationCursor(2_000, "$c")


def summary_notice(summary: str) -> dict[str, object]:
    """Return a thread summary notice as MindRoom sends one."""
    return {
        "msgtype": "m.notice",
        "body": summary,
        "io.mindroom.thread_summary": {
            "version": 1,
            "summary": summary,
            "message_count": 2,
            "generated_at": "2026-11-11T10:00:00+00:00",
            "model": "default",
        },
    }


class TestRoomThreadActivity:
    """One bounded read says which threads of a room had messages in a window, with each one's title sources."""

    async def _activity(self, store: PrincipalStore, **overrides: object) -> tuple[reads.ThreadActivity, ...]:
        arguments: dict[str, Any] = {
            "room_id": ROOM,
            "since_ts": 1_000,
            "until_ts": 9_000,
            "exclude_thread_id": "$current",
            "thread_limit": 5,
            "row_limit": 100,
            "summary_tail": 10,
            "summary_key": "io.mindroom.thread_summary",
        } | overrides
        return await store.room_thread_activity(**arguments)

    async def test_lists_other_threads_with_messages_in_the_window_newest_first(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Room-level messages, the excluded thread, other rooms, and messages outside the window never count."""
        await admit(alice, "$old-root", ts=100)
        await admit(alice, "$new-root", ts=2_000)
        await admit(alice, "$before-window", ts=900, thread_id="$old-root")
        await admit(alice, "$at-window-start", ts=1_000, thread_id="$old-root")
        await admit(alice, "$old-1", ts=3_000, thread_id="$old-root", sender=BOB)
        await admit(alice, "$new-1", ts=4_000, thread_id="$new-root")
        await admit(alice, "$old-2", ts=5_000, thread_id="$old-root")
        await admit(alice, "$current-1", ts=6_000, thread_id="$current")
        await admit(alice, "$room-level", ts=7_000)
        await admit(alice, "$elsewhere", ts=7_000, room_id=OTHER_ROOM, thread_id="$old-root")
        await admit(alice, "$after-window", ts=9_500, thread_id="$new-root")

        activity = await self._activity(alice)

        assert [thread.thread_id for thread in activity] == ["$old-root", "$new-root"]
        old, new = activity
        assert [(m.logical_event_id, m.sender, m.created_ts) for m in old.recent] == [
            ("$old-2", ALICE, 5_000),
            ("$old-1", BOB, 3_000),
        ]
        assert [m.logical_event_id for m in new.recent] == ["$new-1"]
        assert old.root is not None
        assert old.root.content["body"] == "$old-root"
        assert new.root is not None
        assert new.root.logical_event_id == "$new-root"

    async def test_the_thread_and_row_limits_keep_the_newest(self, alice: PrincipalStore) -> None:
        """At most ``thread_limit`` threads, read from at most ``row_limit`` of the window's newest messages."""
        for index in range(4):
            await admit(alice, f"$t{index}-reply", ts=2_000 + index, thread_id=f"$t{index}")
        await admit(alice, "$t3-second", ts=3_000, thread_id="$t3")

        assert [thread.thread_id for thread in await self._activity(alice, thread_limit=2)] == ["$t3", "$t2"]
        limited = await self._activity(alice, row_limit=2)
        assert [(thread.thread_id, len(thread.recent)) for thread in limited] == [("$t3", 2)]
        with pytest.raises(ValueError, match="positive"):
            await self._activity(alice, row_limit=0)

    async def test_activity_ignores_a_legacy_sqlite_thread_id(self, tmp_path: Path) -> None:
        """A historical unstorable thread ID is not counted as thread activity."""
        store = EventJournalStore.open_sqlite(tmp_path / "legacy.db")
        try:
            alice = store.principal(ALICE)
            await admit(alice, "$valid", thread_id="$root", ts=2_000)
            await admit(alice, "$legacy", ts=3_000)
            await store.backend.write(
                lambda tx: tx.execute(
                    "UPDATE visible_messages SET thread_id = ? WHERE logical_event_id = '$legacy'",
                    ("$legacy\x00thread",),
                ),
            )

            assert [thread.thread_id for thread in await self._activity(alice, thread_limit=1)] == ["$root"]
        finally:
            await store.close()

    async def test_loads_only_summaries_among_the_thread_s_newest_messages(self, alice: PrincipalStore) -> None:
        """Summary notices come with their content, oldest first; other messages and older summaries do not."""
        await admit(alice, "$root", ts=100)
        await admit(alice, "$too-old-summary", ts=200, thread_id="$root", content=summary_notice("Stale title"))
        for index in range(3):
            await admit(alice, f"$filler-{index}", ts=300 + index, thread_id="$root")
        await admit(alice, "$summary-1", ts=400, thread_id="$root", content=summary_notice("First title"))
        await admit(alice, "$summary-2", ts=1_500, thread_id="$root", content=summary_notice("Current title"))
        await admit(alice, "$reply", ts=2_000, thread_id="$root")

        (thread,) = await self._activity(alice, summary_tail=4)

        assert [m.logical_event_id for m in thread.summaries] == ["$summary-1", "$summary-2"]
        assert thread.summaries[-1].content["body"] == "Current title"

    async def test_a_redacted_or_oversized_root_and_summary_load_nothing(
        self,
        alice: PrincipalStore,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A root whose body was removed or that is too large for a title has no content, nor does an oversized summary."""
        monkeypatch.setattr(reads, "_ROOM_ACTIVITY_TITLE_BYTES", 2_000)
        await admit(alice, "$big-root", ts=100, content=text("x" * 3_000))
        await admit(alice, "$big-summary", ts=1_500, thread_id="$big-root", content=summary_notice("y" * 9_000))
        await admit(alice, "$gone", ts=100, content=text("first"))
        await admit(alice, "$gone-edit", ts=150, content=edit("$gone", "deleted"))
        await admit(alice, "$gone-redaction", ts=160, redacts="$gone-edit", kind=EventKind.REDACTION)
        await admit(alice, "$gone-reply", ts=3_000, thread_id="$gone")

        activity = await self._activity(alice)

        assert [(thread.thread_id, thread.root, thread.summaries) for thread in activity] == [
            ("$gone", None, ()),
            ("$big-root", None, ()),
        ]
        # Too large to be a summary notice, so it is ordinary activity.
        assert [m.logical_event_id for m in activity[1].recent] == ["$big-summary"]

    async def test_loads_only_the_newest_summary_notices(self, alice: PrincipalStore) -> None:
        """At most the five newest summary notices among a thread's newest messages are loaded, oldest first."""
        for index in range(7):
            await admit(alice, f"$title-{index}", ts=1_100 + index, thread_id="$t", content=summary_notice(f"T{index}"))
        await admit(alice, "$reply", ts=2_000, thread_id="$t")

        (thread,) = await self._activity(alice)

        assert [m.logical_event_id for m in thread.summaries] == [f"$title-{index}" for index in range(2, 7)]

    async def test_a_summary_notice_edited_later_counts_as_newer(self, alice: PrincipalStore) -> None:
        """An old summary notice edited into the current title is among the newest, by the time of its edit."""
        for index in range(6):
            await admit(alice, f"$title-{index}", ts=1_100 + index, thread_id="$t", content=summary_notice(f"T{index}"))
        edited = {
            "msgtype": "m.notice",
            "body": "* Pinned",
            "m.new_content": summary_notice("Pinned"),
            "m.relates_to": {"rel_type": "m.replace", "event_id": "$title-0"},
        }
        await admit(alice, "$title-0-edit", ts=1_900, thread_id="$t", content=edited)
        await admit(alice, "$reply", ts=2_000, thread_id="$t")

        (thread,) = await self._activity(alice)

        assert [m.logical_event_id for m in thread.summaries] == [
            "$title-2",
            "$title-3",
            "$title-4",
            "$title-5",
            "$title-0",
        ]
        assert thread.summaries[-1].content["body"] == "Pinned"

    async def test_summary_notices_are_no_activity_and_take_no_thread_slot(self, alice: PrincipalStore) -> None:
        """A thread whose only new message is a summary notice is left out before the thread limit applies."""
        await admit(alice, "$b-reply", ts=2_000, thread_id="$b")
        await admit(alice, "$a-title", ts=3_000, thread_id="$a", content=summary_notice("A title"))
        # The longest title in a non-Latin script is still a summary notice, however its text is escaped.
        title = "\U0001e900" * 300  # Adlam, outside the Basic Multilingual Plane: twelve escaped bytes each
        notice = summary_notice(title) | {"format": "org.matrix.custom.html", "formatted_body": title}
        await admit(alice, "$b-title", ts=4_000, thread_id="$b", content=notice)

        (thread,) = await self._activity(alice, thread_limit=1)

        assert thread.thread_id == "$b"
        assert [m.logical_event_id for m in thread.recent] == ["$b-reply"]
        assert [m.logical_event_id for m in thread.summaries] == ["$b-title"]

    async def test_another_principal_sees_nothing(
        self,
        alice: PrincipalStore,
        journal_store: EventJournalStore,
    ) -> None:
        """Each Matrix login reads only what it received."""
        await admit(alice, "$reply", ts=2_000, thread_id="$root")

        assert await self._activity(journal_store.principal("agent@bob")) == ()


class TestLatestVisibleEvent:
    """The reply target a thread-blind client is pointed at."""

    async def test_an_empty_thread_has_no_latest_event(self, alice: PrincipalStore) -> None:
        """An empty thread has no latest event."""
        assert await alice.latest_visible_event_id(room_id=ROOM, thread_id="$root") is None

    async def test_the_newest_reply_wins(self, alice: PrincipalStore) -> None:
        """The newest reply wins."""
        await admit(alice, "$root", ts=1_000)
        await admit(alice, "$early", ts=2_000, thread_id="$root")
        await admit(alice, "$late", ts=3_000, thread_id="$root")

        assert await alice.latest_visible_event_id(room_id=ROOM, thread_id="$root") == "$late"

    async def test_an_edited_message_answers_with_the_revision_on_screen(
        self,
        alice: PrincipalStore,
    ) -> None:
        """An edit is the event actually in the room, so it is what a reply quotes."""
        await admit(alice, "$root", ts=1_000)
        await admit(alice, "$child", ts=2_000, thread_id="$root")
        await admit(alice, "$child-edit", ts=3_000, thread_id="$root", content=edit("$child", "revised"))

        assert await alice.latest_visible_event_id(room_id=ROOM, thread_id="$root") == "$child-edit"

    async def test_a_redacted_revision_answers_with_its_logical_event(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Quoting a deleted edit renders as nothing; the original is still there."""
        await admit(alice, "$root", ts=1_000)
        await admit(alice, "$child", ts=2_000, thread_id="$root")
        await admit(alice, "$child-edit", ts=3_000, thread_id="$root", content=edit("$child", "revised"))
        await admit(alice, "$redaction", ts=4_000, kind=EventKind.REDACTION, redacts="$child-edit")

        page = await alice.read_conversation(room_id=ROOM, thread_id="$root", limit=10)
        assert [r.logical_event_id for r in page.refresh_pending] == ["$child"]

        assert await alice.latest_visible_event_id(room_id=ROOM, thread_id="$root") == "$child"

    async def test_a_redacted_logical_event_falls_through_to_the_message_behind_it(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Redacting the message itself removes the row, so the previous one answers."""
        await admit(alice, "$root", ts=1_000)
        await admit(alice, "$early", ts=2_000, thread_id="$root")
        await admit(alice, "$late", ts=3_000, thread_id="$root")
        await admit(alice, "$redaction", ts=4_000, kind=EventKind.REDACTION, redacts="$late")

        assert await alice.latest_visible_event_id(room_id=ROOM, thread_id="$root") == "$early"

    async def test_a_root_only_thread_has_no_latest_event(self, alice: PrincipalStore) -> None:
        """The root is stored in the room conversation, so a childless thread is empty.

        The caller falls back to the thread ID, which is the root's own event ID,
        so merging it here would only arrive at the same answer twice.
        """
        await admit(alice, "$root", ts=1_000)
        await admit(alice, "$root-edit", ts=2_000, content=edit("$root", "revised"))

        assert await alice.latest_visible_event_id(room_id=ROOM, thread_id="$root") is None

    async def test_another_thread_in_the_room_does_not_answer(self, alice: PrincipalStore) -> None:
        """Another thread in the room does not answer."""
        await admit(alice, "$other", ts=9_000, thread_id="$other-root")

        assert await alice.latest_visible_event_id(room_id=ROOM, thread_id="$root") is None

    async def test_a_sidecar_message_answers_with_the_revision_on_screen(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A withheld body is not proof of a redaction.

        A message whose text lives in a sidecar is stored exactly like a
        redacted one -- no body, refresh owed -- but its revision is a live
        event nobody deleted, and it is the right thing to quote.
        """
        await admit(alice, "$root", ts=1_000)
        await admit(alice, "$child", ts=2_000, thread_id="$root")
        await admit(
            alice,
            "$child-edit",
            ts=3_000,
            thread_id="$root",
            content=sidecar(edit("$child", "revised")),
        )

        page = await alice.read_conversation(room_id=ROOM, thread_id="$root", limit=10)
        assert [r.logical_event_id for r in page.refresh_pending] == ["$child"]

        assert await alice.latest_visible_event_id(room_id=ROOM, thread_id="$root") == "$child-edit"

    async def test_a_rejoin_stops_the_previous_membership_from_answering(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A rejoin can expose different history, so the old tail cannot be quoted."""
        await admit(alice, "$root", ts=1_000)
        await admit(alice, "$reply", ts=2_000, thread_id="$root")
        assert await alice.latest_visible_event_id(room_id=ROOM, thread_id="$root") == "$reply"

        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)

        assert await alice.latest_visible_event_id(room_id=ROOM, thread_id="$root") is None


class TestLaterMessage:
    """Whether someone wrote after a turn's messages, which decides whether an edit of them regenerates."""

    async def _later(
        self,
        store: PrincipalStore,
        *sources: str,
        thread_id: str | None = "$root",
        whole_room: bool = False,
    ) -> bool:
        return await store.later_message_exists(
            room_id=ROOM,
            thread_id=thread_id,
            source_event_ids=sources,
            excluded_senders=frozenset({BOB}),
            whole_room=whole_room,
        )

    async def test_a_later_message_in_the_thread_counts(self, alice: PrincipalStore) -> None:
        """A later message in the thread counts."""
        await admit(alice, "$root", ts=1_000)
        await admit(alice, "$asked", ts=2_000, thread_id="$root")
        assert not await self._later(alice, "$asked")

        await admit(alice, "$next", ts=3_000, thread_id="$root")

        assert await self._later(alice, "$asked")

    async def test_an_edit_of_the_source_does_not_count(self, alice: PrincipalStore) -> None:
        """An edit revises the source itself, so nothing came after it."""
        await admit(alice, "$root", ts=1_000)
        await admit(alice, "$asked", ts=2_000, thread_id="$root")
        await admit(alice, "$asked-edit", ts=3_000, thread_id="$root", content=edit("$asked", "revised"))

        assert not await self._later(alice, "$asked")

    async def test_an_excluded_sender_and_another_thread_do_not_count(self, alice: PrincipalStore) -> None:
        """An agent's answer and messages elsewhere in the room are not a later turn of this conversation."""
        await admit(alice, "$root", ts=1_000)
        await admit(alice, "$asked", ts=2_000, thread_id="$root")
        await admit(alice, "$answer", ts=3_000, thread_id="$root", sender=BOB)
        await admit(alice, "$elsewhere", ts=4_000, thread_id="$other-root")
        await admit(alice, "$room-message", ts=5_000)

        assert not await self._later(alice, "$asked")

    @pytest.mark.parametrize("event_type", POLL_START_EVENT_TYPES)
    @pytest.mark.parametrize("whole_room", [False, True])
    async def test_passive_polls_do_not_make_a_turn_stale(
        self,
        alice: PrincipalStore,
        event_type: str,
        whole_room: bool,
    ) -> None:
        """The latest-turn guard for edit regeneration and reruns ignores visible poll starts."""
        thread_id = None if whole_room else "$root"
        await admit(alice, "$root", ts=1_000)
        await admit(alice, "$asked", ts=2_000, thread_id=thread_id)
        await admit(alice, "$answer", ts=3_000, thread_id=thread_id, sender=BOB)
        poll = PollStart("Lunch?", (PollAnswer("a", "Pizza"), PollAnswer("b", "Soup")), event_type=event_type)
        inbound, projected = message(
            "$poll",
            ts=4_000,
            thread_id="$root",
            event_class=EventClass.CONTEXT_ONLY,
            content=build_poll_start_content(poll),
        )
        await alice.admit(inbound, replace(projected, event_type=event_type))
        history = await alice.read_conversation(room_id=ROOM, thread_id="$root", limit=1)
        assert history.messages[-1].logical_event_id == "$poll"

        assert not await self._later(alice, "$asked", thread_id=thread_id, whole_room=whole_room)

        await admit(alice, "$next", ts=5_000, thread_id="$root")
        assert await self._later(alice, "$asked", thread_id=thread_id, whole_room=whole_room)

    async def test_a_thread_root_counts_the_replies_in_its_thread(self, alice: PrincipalStore) -> None:
        """A root is stored in the room conversation, but its turn continues in its thread."""
        await admit(alice, "$root", ts=1_000)
        await admit(alice, "$reply", ts=2_000, thread_id="$root")

        assert await self._later(alice, "$root")
        assert not await self._later(alice, "$root", thread_id=None)

    async def test_in_room_mode_a_message_in_any_thread_counts(self, alice: PrincipalStore) -> None:
        """When the room is one conversation, a later message sent in one of its threads is a later turn."""
        await admit(alice, "$asked", ts=1_000)
        await admit(alice, "$threaded", ts=2_000, thread_id="$other-root")

        assert not await self._later(alice, "$asked", thread_id=None)
        assert await self._later(alice, "$asked", thread_id=None, whole_room=True)


class TestProjectedInteractivePrompts:
    """The Matrix-visible revision is the sole active-prompt authority."""

    @pytest.mark.parametrize(
        ("prompt_event_id", "prompt_ts", "reaction_event_id", "reaction_ts", "key", "value"),
        [
            ("$target", 2_000, "$reaction", 1_000, "📄", "pdf"),
            ("$z-target", 2_000, "$a-reaction", 2_000, "📊", "xlsx"),
        ],
    )
    async def test_reaction_snapshots_the_current_prompt_without_comparing_origin_clocks(
        self,
        alice: PrincipalStore,
        prompt_event_id: str,
        prompt_ts: int,
        reaction_event_id: str,
        reaction_ts: int,
        key: str,
        value: str,
    ) -> None:
        """Admission order is local truth; unrelated Matrix origin clocks are not causal order."""
        await admit(alice, "$turn", sender=BOB, thread_id="$thread", ts=500)
        prompt = InteractivePrompt(
            creator_agent="agent",
            question_text="Choose?",
            options={"📄": "pdf", "📊": "xlsx"},
            option_labels={"📄": "PDF", "📊": "Spreadsheet"},
            source_event_id="$turn",
            recommended_key="📊",
        )
        await admit(
            alice,
            prompt_event_id,
            sender="alice",
            thread_id="$thread",
            ts=prompt_ts,
            content={**text(prompt.question_text), **interactive_prompt_content(prompt)},
        )
        assert await alice.interactive_prompt_is_current(
            room_id=ROOM,
            question_event_id=prompt_event_id,
            expected=prompt,
        )

        await admit(
            alice,
            reaction_event_id,
            sender=BOB,
            kind=EventKind.REACTION,
            content=reaction_content(prompt_event_id, key),
            thread_id="$thread",
            ts=reaction_ts,
        )

        selection = await alice.claim_interactive_reaction(source_event_id=reaction_event_id)
        assert selection is not None
        assert (selection.question_text, selection.selected_value) == ("Choose?", value)

    async def test_reenqueueing_an_attempted_delivery_keeps_its_frozen_row(self, alice: PrincipalStore) -> None:
        """A retry of a delivery already offered to Matrix resolves to the row its first attempt froze."""
        await admit(alice, "$turn", sender=BOB)
        first = await alice.enqueue_matrix_delivery(
            delivery_id="$turn",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload={"msgtype": "m.text", "body": "first"},
        )
        assert first is not None
        assert await alice.claim_matrix_delivery(delivery_id="$turn", stage=DeliveryStage.FINAL)

        retried = await alice.enqueue_matrix_delivery(
            delivery_id="$turn",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload={"msgtype": "m.text", "body": "second"},
        )

        assert retried == first
        frozen = await alice.load_matrix_delivery(delivery_id="$turn", stage=DeliveryStage.FINAL)
        assert frozen is not None
        assert frozen.payload["body"] == "first"

    async def test_delivery_acknowledgement_projects_a_prompt_before_its_echo(
        self,
        alice: PrincipalStore,
    ) -> None:
        """The durable delivery boundary must not wait for a later sync echo."""
        await admit(alice, "$turn", sender=BOB, thread_id="$thread")
        content = interactive_prompt("Choose?", "yes", source_event_id="$turn")
        await alice.enqueue_matrix_delivery(
            delivery_id="$turn",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id="$thread",
            payload=content,
        )
        await alice.claim_matrix_delivery(delivery_id="$turn", stage=DeliveryStage.FINAL)

        acknowledgement = await alice.acknowledge_matrix_delivery(
            delivery_id="$turn",
            stage=DeliveryStage.FINAL,
            event_id="$prompt",
            delivered_projections=(
                projection("$prompt", thread_id="$thread", sender="alice", ts=2_000, content=content),
            ),
        )
        await admit(
            alice,
            "$reaction",
            sender=BOB,
            kind=EventKind.REACTION,
            content=reaction_content("$prompt", "1"),
            thread_id="$thread",
            ts=3_000,
        )

        assert acknowledgement == DeliveryAcknowledgement(settled_event_id="$prompt")
        assert await alice.claim_interactive_reaction(source_event_id="$reaction") == InteractiveSelection(
            question_event_id="$prompt",
            question_text="Choose?",
            selection_key="1",
            selected_label="Yes",
            selected_value="yes",
            thread_id="$thread",
        )

    async def test_delivery_acknowledgement_after_departure_does_not_restore_old_projection(
        self,
        alice: PrincipalStore,
        journal_store: EventJournalStore,
    ) -> None:
        """An attempted old-membership delivery may settle without repopulating history."""
        await admit(alice, "$turn", sender=BOB, thread_id="$thread")
        content = text("Old membership answer")
        await alice.enqueue_matrix_delivery(
            delivery_id="$turn",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id="$thread",
            payload=content,
        )
        await alice.claim_matrix_delivery(delivery_id="$turn", stage=DeliveryStage.FINAL)
        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)

        acknowledgement = await alice.acknowledge_matrix_delivery(
            delivery_id="$turn",
            stage=DeliveryStage.FINAL,
            event_id="$answer",
            delivered_projections=(
                projection("$answer", thread_id="$thread", sender="alice", ts=2_000, content=content),
            ),
            terminal_response_event_id="$answer",
        )
        await admit_room_membership(alice, ROOM, "join")

        assert acknowledgement == DeliveryAcknowledgement(settled_event_id="$answer")
        assert await bodies(alice, thread_id="$thread") == []
        assert await journal_store.turn_records("agent").read(turn_rows.get_turn_record, "$turn") is None, (
            "retired membership cannot publish new terminal proof"
        )

    async def test_source_less_delivery_keeps_the_membership_epoch_it_was_enqueued_under(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A scheduled or hook-authored delivery cannot adopt a later membership at ACK."""
        content = text("Source-less old answer")
        await alice.enqueue_matrix_delivery(
            delivery_id="scheduled-turn",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=content,
        )
        await alice.claim_matrix_delivery(delivery_id="scheduled-turn", stage=DeliveryStage.FINAL)
        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)
        await admit_room_membership(alice, ROOM, "join")

        acknowledgement = await alice.acknowledge_matrix_delivery(
            delivery_id="scheduled-turn",
            stage=DeliveryStage.FINAL,
            event_id="$answer",
            delivered_projections=(projection("$answer", sender="alice", ts=2_000, content=content),),
        )

        assert acknowledgement == DeliveryAcknowledgement(settled_event_id="$answer")
        assert await bodies(alice) == []

    async def test_delivery_marker_fences_an_old_device_echo_without_a_transaction_id(
        self,
        alice: PrincipalStore,
    ) -> None:
        """The frozen payload identifies a stale echo after Matrix loses device-local proof."""
        await alice.enqueue_matrix_delivery(
            delivery_id="scheduled-turn",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("scheduled"),
        )
        stored = await alice.load_matrix_delivery(delivery_id="scheduled-turn", stage=DeliveryStage.FINAL)
        assert stored is not None
        await alice.claim_matrix_delivery(delivery_id="scheduled-turn", stage=DeliveryStage.FINAL)
        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)
        await admit_room_membership(alice, ROOM, "join")

        await admit(
            alice,
            "$old-device-event",
            sender="alice",
            content=stored.payload,
            event_class=EventClass.CONTEXT_ONLY,
        )

        assert await bodies(alice) == []

    async def test_a_retired_delivery_still_fences_its_late_echo_and_ack(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Retirement stops recovery without deleting the old membership's identity."""
        await alice.enqueue_matrix_delivery(
            delivery_id="scheduled-turn",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("scheduled"),
        )
        stored = await alice.load_matrix_delivery(delivery_id="scheduled-turn", stage=DeliveryStage.FINAL)
        assert stored is not None
        await alice.claim_matrix_delivery(delivery_id="scheduled-turn", stage=DeliveryStage.FINAL)
        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)
        await admit_room_membership(alice, ROOM, "join")

        assert (
            await alice.retire_matrix_delivery(
                delivery_id="scheduled-turn",
                stage=DeliveryStage.FINAL,
                room_id=ROOM,
                membership_epoch=0,
            )
            is None
        )
        retired = await alice.load_matrix_delivery(delivery_id="scheduled-turn", stage=DeliveryStage.FINAL)
        assert retired is not None
        assert retired.retired

        await admit(
            alice,
            "$late-echo",
            sender="alice",
            content=stored.payload,
            event_class=EventClass.CONTEXT_ONLY,
        )
        acknowledgement = await alice.acknowledge_matrix_delivery(
            delivery_id="scheduled-turn",
            stage=DeliveryStage.FINAL,
            event_id="$late-echo",
            delivered_projections=(projection("$late-echo", sender="alice", ts=2_000, content=stored.payload),),
        )

        assert acknowledgement == DeliveryAcknowledgement(settled_event_id="$late-echo")
        assert await bodies(alice) == []

    async def test_retiring_an_edit_removes_an_echo_that_won_the_race(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Retirement reconciles an edit projected after its absence scan."""
        await admit(alice, "$target", sender="alice", content=text("Thinking..."), ts=1_000)
        await alice.enqueue_matrix_delivery(
            delivery_id="$turn",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=edit("$target", "old answer"),
            edits_event_id="$target",
        )
        stored = await alice.load_matrix_delivery(delivery_id="$turn", stage=DeliveryStage.FINAL)
        assert stored is not None
        await alice.claim_matrix_delivery(delivery_id="$turn", stage=DeliveryStage.FINAL)

        await admit(
            alice,
            "$physical-edit",
            sender="alice",
            content=stored.payload,
            event_class=EventClass.CONTEXT_ONLY,
            ts=2_000,
        )
        assert await bodies(alice) == ["old answer"]

        assert (
            await alice.retire_matrix_delivery(
                delivery_id="$turn",
                stage=DeliveryStage.FINAL,
                room_id=ROOM,
                membership_epoch=0,
            )
            is None
        )
        assert await bodies(alice) == []

    async def test_delivery_marker_does_not_claim_another_matrix_senders_copy(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Only this principal's Matrix sender can assert its delivery identity."""
        await alice.enqueue_matrix_delivery(
            delivery_id="scheduled-turn",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("copied answer"),
        )
        stored = await alice.load_matrix_delivery(delivery_id="scheduled-turn", stage=DeliveryStage.FINAL)
        assert stored is not None
        await alice.claim_matrix_delivery(delivery_id="scheduled-turn", stage=DeliveryStage.FINAL)
        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)
        await admit_room_membership(alice, ROOM, "join")

        await admit(
            alice,
            "$foreign-copy",
            sender=BOB,
            content=stored.payload,
            event_class=EventClass.CONTEXT_ONLY,
        )

        assert await bodies(alice) == ["copied answer"]

    async def test_delivery_marker_does_not_claim_a_same_sender_copy_in_another_room(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A room-local delivery owner says nothing about the bot's event elsewhere."""
        await alice.enqueue_matrix_delivery(
            delivery_id="scheduled-turn",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("copied answer"),
        )
        stored = await alice.load_matrix_delivery(delivery_id="scheduled-turn", stage=DeliveryStage.FINAL)
        assert stored is not None

        await admit(
            alice,
            "$other-room-copy",
            room_id=OTHER_ROOM,
            sender="alice",
            content=stored.payload,
            event_class=EventClass.CONTEXT_ONLY,
        )

        page = await alice.read_conversation(room_id=OTHER_ROOM, thread_id=None, limit=50)
        assert [message.content["body"] for message in page.messages] == ["copied answer"]

    @pytest.mark.parametrize("echo_before_ack", [False, True])
    async def test_stale_delivery_echo_cannot_restore_a_rejoined_membership(
        self,
        alice: PrincipalStore,
        *,
        echo_before_ack: bool,
    ) -> None:
        """ACK and sync-echo ordering cannot revive an old-membership prompt."""
        await admit(alice, "$turn", sender=BOB, thread_id="$thread")
        content = interactive_prompt("Old?", "old", source_event_id="$turn")
        assert (
            await alice.enqueue_matrix_delivery(
                delivery_id="$turn",
                stage=DeliveryStage.FINAL,
                room_id=ROOM,
                thread_id="$thread",
                payload=content,
            )
            is not None
        )
        stored = await alice.claim_matrix_delivery(delivery_id="$turn", stage=DeliveryStage.FINAL)
        assert stored is not None
        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)
        await admit_room_membership(alice, ROOM, "join")

        async def admit_echo() -> None:
            inbound, projected = message(
                "$prompt",
                sender="alice",
                thread_id="$thread",
                ts=2_000,
                content=stored.payload,
                event_class=EventClass.CONTEXT_ONLY,
            )
            await alice.admit(inbound, replace(projected, transaction_id=stored.transaction_id))

        if echo_before_ack:
            await admit_echo()
            assert await bodies(alice, thread_id="$thread") == []
        acknowledgement = await alice.acknowledge_matrix_delivery(
            delivery_id="$turn",
            stage=DeliveryStage.FINAL,
            event_id="$prompt",
            delivered_projections=(),
        )
        if not echo_before_ack:
            await admit_echo()

        assert acknowledgement == DeliveryAcknowledgement(settled_event_id="$prompt")
        assert await bodies(alice, thread_id="$thread") == []

    async def test_interactive_source_waits_for_an_attempted_delivery_to_be_projected(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A visible-but-unacknowledged edit can still change the active prompt."""
        await admit(alice, "$turn", sender=BOB, thread_id="$thread")
        await alice.enqueue_matrix_delivery(
            delivery_id="$turn",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id="$thread",
            payload=interactive_prompt("Choose?", "yes", source_event_id="$turn"),
        )
        await alice.claim_matrix_delivery(delivery_id="$turn", stage=DeliveryStage.FINAL)
        reaction, _projected = message(
            "$reaction",
            sender=BOB,
            kind=EventKind.REACTION,
            content=reaction_content("$prompt", "1"),
            thread_id="$thread",
            ts=3_000,
        )

        with pytest.raises(RuntimeError, match="delivery projection is pending"):
            await alice.admit(reaction)

        assert await alice.load_event("$reaction") is None

    @pytest.mark.parametrize("prompt_location", [None, "target", "payload"])
    async def test_only_an_interactive_edit_holds_the_projection_gate(
        self,
        journal_store: EventJournalStore,
        alice: PrincipalStore,
        prompt_location: str | None,
    ) -> None:
        """An ordinary edit cannot change a prompt unless its target or new content is a prompt."""
        await admit(alice, "$turn", sender=BOB)
        prompt = interactive_prompt("Choose?", "yes", source_event_id="$turn")
        content = prompt if prompt_location == "target" else {"msgtype": "m.text", "body": "Original"}
        await admit(alice, "$target", sender="alice", content=content, thread_id="$actual-thread")
        payload = (
            interactive_edit("$target", "New?", "yes", source_event_id="$turn")
            if prompt_location == "payload"
            else edit("$target", "Revised")
        )
        await alice.enqueue_matrix_delivery(
            delivery_id="$edit",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=payload,
            edits_event_id="$target",
        )
        assert await alice.claim_matrix_delivery(delivery_id="$edit", stage=DeliveryStage.FINAL) is not None

        def pending(tx: Transaction) -> tuple[bool, ...]:
            lookup = partial(
                outbox.has_attempted_unacknowledged_prompt_delivery,
                tx,
                alice.principal_id,
                room_id=ROOM,
                membership_epoch=0,
            )
            return (
                lookup(),
                lookup(target_event_id="$target"),
                lookup(thread_id="$actual-thread"),
                lookup(thread_id=None),
            )

        is_prompt = prompt_location is not None
        assert await journal_store.backend.read(pending) == (is_prompt, is_prompt, is_prompt, False)

    async def test_old_prompt_delivery_does_not_park_a_current_reaction(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Only unprojected prompts from the source's membership can delay its claim."""
        await admit(alice, "$old-turn", sender=BOB, thread_id="$thread")
        assert (
            await alice.enqueue_matrix_delivery(
                delivery_id="$old-turn",
                stage=DeliveryStage.FINAL,
                room_id=ROOM,
                thread_id="$thread",
                payload=interactive_prompt("Old?", "old", source_event_id="$old-turn"),
            )
            is not None
        )
        assert (
            await alice.claim_matrix_delivery(
                delivery_id="$old-turn",
                stage=DeliveryStage.FINAL,
            )
            is not None
        )
        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)
        await admit_room_membership(alice, ROOM, "join")

        await admit(alice, "$current-turn", sender=BOB, thread_id="$thread")
        await admit(
            alice,
            "$current-prompt",
            sender="alice",
            thread_id="$thread",
            content=interactive_prompt("Current?", "current", source_event_id="$current-turn"),
        )
        await admit(
            alice,
            "$reaction",
            sender=BOB,
            kind=EventKind.REACTION,
            content=reaction_content("$current-prompt", "1"),
            thread_id="$thread",
        )

        selection = await alice.claim_interactive_reaction(source_event_id="$reaction")
        assert selection is not None
        assert (selection.question_text, selection.selected_value) == ("Current?", "current")

    async def test_approval_edit_debt_does_not_block_interactive_source_admission(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Only response messages can owe the interactive-prompt projection gate."""
        await admit(alice, "$turn", sender=BOB, thread_id="$thread")
        await alice.enqueue_matrix_delivery(
            delivery_id="approval-card-1",
            stage=DeliveryStage.FINAL,
            event_type="io.mindroom.tool_approval",
            room_id=ROOM,
            thread_id="$thread",
            payload={"approval_id": "approval-card-1", "status": "approved"},
            edits_event_id="$approval",
        )
        await alice.claim_matrix_delivery(delivery_id="approval-card-1", stage=DeliveryStage.FINAL)
        reaction, _projected = message(
            "$reaction",
            sender=BOB,
            kind=EventKind.REACTION,
            content=reaction_content("$prompt", "1"),
            thread_id="$thread",
            ts=3_000,
        )

        assert await alice.admit(reaction) is AdmissionResult.ADMITTED
        assert await alice.load_event("$reaction") is not None

    async def test_edit_acknowledgement_projects_a_missing_target_before_its_prompt(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Target and edit share the ACK transaction when sync missed both echoes."""
        await admit(alice, "$turn", sender=BOB, thread_id="$thread")
        edit_content = interactive_edit("$target", "Choose?", "yes", source_event_id="$turn")
        await alice.enqueue_matrix_delivery(
            delivery_id="$turn",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id="$thread",
            payload=edit_content,
            edits_event_id="$target",
        )
        await alice.claim_matrix_delivery(delivery_id="$turn", stage=DeliveryStage.FINAL)

        await alice.acknowledge_matrix_delivery(
            delivery_id="$turn",
            stage=DeliveryStage.FINAL,
            event_id="$edit",
            delivered_projections=(
                projection("$target", thread_id="$thread", sender="alice", ts=2_000, content=text("Thinking...")),
                projection("$edit", thread_id="$thread", sender="alice", ts=3_000, content=edit_content),
            ),
        )
        await admit(
            alice,
            "$reaction",
            sender=BOB,
            kind=EventKind.REACTION,
            content=reaction_content("$target", "1"),
            thread_id="$thread",
            ts=4_000,
        )

        selection = await alice.claim_interactive_reaction(source_event_id="$reaction")
        assert selection is not None
        assert (selection.question_event_id, selection.question_text, selection.selected_value) == (
            "$target",
            "Choose?",
            "yes",
        )

    async def test_admitting_a_self_authored_prompt_activates_it_before_its_reaction(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Removing admission reconciliation would leave the reaction unclaimed."""
        await admit(alice, "$turn", sender=BOB, thread_id="$thread")
        await admit(
            alice,
            "$target",
            sender="alice",
            thread_id="$thread",
            content=interactive_prompt("Old?", "old", source_event_id="$turn"),
            event_class=EventClass.CONTEXT_ONLY,
        )
        await admit(
            alice,
            "$reaction",
            sender=BOB,
            kind=EventKind.REACTION,
            content=reaction_content("$target", "1"),
            ts=2_000,
        )

        selection = await alice.claim_interactive_reaction(
            source_event_id="$reaction",
        )

        assert selection == InteractiveSelection(
            question_event_id="$target",
            question_text="Old?",
            selection_key="1",
            selected_label="Old",
            selected_value="old",
            thread_id="$thread",
        )

    async def test_admission_rejects_an_option_the_visible_prompt_does_not_offer(
        self,
        alice: PrincipalStore,
        journal_store: EventJournalStore,
    ) -> None:
        """An invalid reaction never creates the source snapshot that claim trusts."""
        await admit(alice, "$turn", sender=BOB, thread_id="$thread")
        await admit(
            alice,
            "$target",
            sender="alice",
            thread_id="$thread",
            content=interactive_prompt("Choose?", "valid", source_event_id="$turn"),
            event_class=EventClass.CONTEXT_ONLY,
        )
        await admit(
            alice,
            "$reaction",
            sender=BOB,
            kind=EventKind.REACTION,
            content=reaction_content("$target", "missing"),
            ts=2_000,
        )

        assert await alice.claim_interactive_reaction(source_event_id="$reaction") is None
        assert await _interactive_selection_rows(journal_store) == []
        assert [row["question_event_id"] for row in await _interactive_question_rows(journal_store)] == ["$target"]

    async def test_a_sidecar_prompt_activates_from_the_revision_admission_installed(
        self,
        alice: PrincipalStore,
    ) -> None:
        """The projection withholds an unresolved preview body but still owns its prompt metadata."""
        await admit(alice, "$turn", sender=BOB, thread_id="$thread")
        content = interactive_prompt("Large?", "large", source_event_id="$turn")
        content["io.mindroom.long_text"] = {
            "version": 2,
            "encoding": "matrix_event_content_json",
        }
        content["url"] = "mxc://example.org/body"
        await admit(
            alice,
            "$target",
            sender="alice",
            thread_id="$thread",
            content=content,
        )
        assert await alice.interactive_prompt_is_current(
            room_id=ROOM,
            question_event_id="$target",
            expected=InteractivePrompt(
                creator_agent="agent",
                question_text="Large?",
                options={"1": "large"},
                option_labels={"1": "Large"},
                source_event_id="$turn",
            ),
        )
        await admit(
            alice,
            "$reaction",
            sender=BOB,
            kind=EventKind.REACTION,
            content=reaction_content("$target", "1"),
            ts=2_000,
        )

        selection = await alice.claim_interactive_reaction(
            source_event_id="$reaction",
        )

        assert selection is not None
        assert (selection.question_text, selection.selected_value) == ("Large?", "large")

    async def test_losing_edit_cannot_reactivate_its_prompt(
        self,
        alice: PrincipalStore,
    ) -> None:
        """HTTP completion order cannot override the projection's revision order."""
        await admit(alice, "$turn", sender=BOB, thread_id="$thread")
        await admit(
            alice,
            "$target",
            sender="alice",
            thread_id="$thread",
            content=interactive_prompt("Original?", "original", source_event_id="$turn"),
        )
        await admit(
            alice,
            "$newer",
            sender="alice",
            ts=3_000,
            content=interactive_edit("$target", "New?", "new", source_event_id="$turn"),
        )
        await admit(
            alice,
            "$older",
            sender="alice",
            ts=2_000,
            content=interactive_edit("$target", "Stale?", "stale", source_event_id="$turn"),
        )
        await admit(
            alice,
            "$reaction",
            sender=BOB,
            kind=EventKind.REACTION,
            content=reaction_content("$target", "1"),
            ts=4_000,
        )

        selection = await alice.claim_interactive_reaction(
            source_event_id="$reaction",
        )

        assert selection is not None
        assert (selection.question_text, selection.selected_value) == ("New?", "new")

    async def test_out_of_order_edit_activates_when_its_target_arrives(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Reconciling the incoming original instead of the visible row loses the held edit."""
        await admit(alice, "$turn", sender=BOB, thread_id="$thread")
        await admit(
            alice,
            "$edit",
            sender="alice",
            ts=2_000,
            content=interactive_edit("$target", "Held?", "held", source_event_id="$turn"),
        )
        await admit(
            alice,
            "$target",
            sender="alice",
            thread_id="$thread",
            content=interactive_prompt("Original?", "original", source_event_id="$turn"),
        )
        await admit(
            alice,
            "$reaction",
            sender=BOB,
            kind=EventKind.REACTION,
            content=reaction_content("$target", "1"),
            ts=3_000,
        )

        selection = await alice.claim_interactive_reaction(
            source_event_id="$reaction",
        )

        assert selection is not None
        assert (selection.question_text, selection.selected_value) == ("Held?", "held")

    async def test_a_held_sidecar_edit_activates_when_its_target_arrives(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A winning held edit carries prompt metadata even while its preview body stays unreadable."""
        await admit(alice, "$turn", sender=BOB, thread_id="$thread")
        await admit(
            alice,
            "$edit",
            sender="alice",
            ts=2_000,
            content=sidecar(interactive_edit("$target", "Held large?", "held", source_event_id="$turn")),
        )
        await admit(
            alice,
            "$target",
            sender="alice",
            thread_id="$thread",
            content=interactive_prompt("Original?", "original", source_event_id="$turn"),
        )
        await admit(
            alice,
            "$reaction",
            sender=BOB,
            kind=EventKind.REACTION,
            content=reaction_content("$target", "1"),
            ts=3_000,
        )

        selection = await alice.claim_interactive_reaction(
            source_event_id="$reaction",
        )

        assert selection is not None
        assert (selection.question_text, selection.selected_value) == ("Held large?", "held")

    async def test_plain_edit_clears_the_active_prompt(
        self,
        alice: PrincipalStore,
        journal_store: EventJournalStore,
    ) -> None:
        """Leaving the old row active would let numeric text answer invisible options."""
        await admit(alice, "$turn", sender=BOB, thread_id="$thread")
        await admit(
            alice,
            "$target",
            sender="alice",
            thread_id="$thread",
            content=interactive_prompt("Choose?", "yes", source_event_id="$turn"),
        )

        await admit(alice, "$plain-edit", sender="alice", ts=2_000, content=edit("$target", "No question"))

        assert await _interactive_question_rows(journal_store) == []

    async def test_redacting_a_prompt_revision_erases_its_pending_selection(
        self,
        alice: PrincipalStore,
        journal_store: EventJournalStore,
    ) -> None:
        """A deleted prompt cannot survive in a source snapshot waiting to run."""
        await admit(alice, "$turn", sender=BOB)
        await admit(alice, "$target", sender="alice", content=text("Plain"))
        await admit(
            alice,
            "$edit",
            sender="alice",
            ts=2_000,
            content=interactive_edit("$target", "Secret?", "secret", source_event_id="$turn"),
        )
        await admit(
            alice,
            "$reaction",
            sender=BOB,
            kind=EventKind.REACTION,
            content=reaction_content("$target", "1"),
            ts=2_500,
        )
        assert await _interactive_selection_rows(journal_store)

        await admit(
            alice,
            "$redaction",
            sender=BOB,
            ts=3_000,
            kind=EventKind.REDACTION,
            redacts="$edit",
        )

        assert await alice.claim_interactive_reaction(source_event_id="$reaction") is None
        rows = await journal_store.backend.read(
            lambda transaction: transaction.fetchall(
                "SELECT question_json FROM interactive_questions WHERE revision_event_id = ?",
                ("$edit",),
            ),
        )
        assert rows == ()

    async def test_another_sender_cannot_forge_a_prompt_for_this_principal(
        self,
        alice: PrincipalStore,
        journal_store: EventJournalStore,
    ) -> None:
        """Trusting namespaced content without its Matrix sender would create user-owned prompts."""
        await admit(alice, "$turn", sender=BOB)
        await admit(
            alice,
            "$forged",
            sender=BOB,
            content=interactive_prompt("Forged?", "forged", source_event_id="$turn"),
        )

        assert await _interactive_question_rows(journal_store) == []

    async def test_old_source_proof_cannot_borrow_a_current_membership(
        self,
        alice: PrincipalStore,
        journal_store: EventJournalStore,
    ) -> None:
        """A stale turn cannot authorize a prompt after the room membership changes."""
        await admit(alice, "$old-turn", sender=BOB)
        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)
        await admit_room_membership(alice, ROOM, "join")

        await admit(
            alice,
            "$stale-question",
            sender="alice",
            content=interactive_prompt(
                "Stale?",
                "stale",
                source_event_id="$old-turn",
            ),
        )

        assert await _interactive_question_rows(journal_store) == []

    async def test_button_check_requires_the_same_visible_prompt(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Post-effects cannot put regenerated buttons on a different visible event."""
        await admit(alice, "$turn", sender=BOB)
        expected = InteractivePrompt(
            creator_agent="agent",
            question_text="Choose?",
            options={"1": "yes"},
            option_labels={"1": "Yes"},
            source_event_id="$turn",
        )
        await admit(
            alice,
            "$question",
            sender="alice",
            ts=1_000,
            content=interactive_prompt("Choose?", "yes", source_event_id="$turn"),
        )
        assert await alice.interactive_prompt_is_current(
            room_id=ROOM,
            question_event_id="$question",
            expected=expected,
        )

        await admit(
            alice,
            "$plain-edit",
            sender="alice",
            ts=2_000,
            content=edit("$question", "Plain replacement"),
        )

        assert not await alice.interactive_prompt_is_current(
            room_id=ROOM,
            question_event_id="$question",
            expected=expected,
        )

    async def test_button_check_rejects_a_fenced_prompt(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Post-transport button delivery must obey the same fence as projection."""
        await admit(alice, "$turn", sender=BOB)
        expected = InteractivePrompt(
            creator_agent="agent",
            question_text="Choose?",
            options={"1": "yes"},
            option_labels={"1": "Yes"},
            source_event_id="$turn",
        )
        await admit(
            alice,
            "$question",
            sender="alice",
            content=interactive_prompt("Choose?", "yes", source_event_id="$turn"),
        )
        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)

        assert not await alice.interactive_prompt_is_current(
            room_id=ROOM,
            question_event_id="$question",
            expected=expected,
        )

    @pytest.mark.parametrize("installer", ["hydration", "recovery"])
    async def test_history_install_activates_the_projected_prompt(
        self,
        alice: PrincipalStore,
        installer: str,
    ) -> None:
        """Every projection entry point must install the same prompt revision."""
        await admit(alice, "$turn", sender=BOB, thread_id="$thread")
        epoch = await alice.membership_epoch(ROOM)
        prompt = projection(
            "$historical-question",
            sender="alice",
            thread_id="$thread",
            content=interactive_prompt("Historical?", "yes", source_event_id="$turn"),
        )

        if installer == "hydration":
            assert await alice.install_hydrated_conversation(
                room_id=ROOM,
                thread_id="$thread",
                events=(prompt,),
                complete=True,
                expected_membership_epoch=epoch,
            )
        else:
            recovery = await record_room_history_recovery(alice, ROOM)
            assert recovery is not None
            assert await alice.install_room_history_recovery_chunk(
                recovery,
                events=(prompt,),
                expected_membership_epoch=epoch,
            )

        await admit(
            alice,
            "$reaction",
            sender=BOB,
            kind=EventKind.REACTION,
            content=reaction_content("$historical-question", "1"),
            ts=2_000,
        )

        selection = await alice.claim_interactive_reaction(
            source_event_id="$reaction",
        )

        assert selection is not None
        assert (selection.question_text, selection.selected_value) == ("Historical?", "yes")

    async def test_refetch_restores_an_unconsumed_visible_prompt(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Returning to an older visible prompt revision makes that revision active again."""
        await admit(alice, "$turn", sender=BOB)
        original = interactive_prompt("Original?", "original", source_event_id="$turn")
        await admit(alice, "$target", sender="alice", content=original)
        await admit(alice, "$plain", sender="alice", ts=2_000, content=edit("$target", "Plain"))
        await admit(alice, "$redaction", ts=3_000, kind=EventKind.REDACTION, redacts="$plain")
        request = (await refreshes(alice))[0]

        assert await alice.install_refetched_revision(
            request,
            revision_event_id="$target",
            revision_ts=1_000,
            revision_sender="alice",
            content=original,
        )
        await admit(
            alice,
            "$reaction",
            sender=BOB,
            kind=EventKind.REACTION,
            content=reaction_content("$target", "1"),
            ts=4_000,
        )

        selection = await alice.claim_interactive_reaction(
            source_event_id="$reaction",
        )

        assert selection is not None
        assert selection.selected_value == "original"

    async def test_refetch_cannot_resurrect_a_consumed_prompt_revision(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Consumption is durable even when projection repair shows the old revision again."""
        await admit(alice, "$turn", sender=BOB)
        original = interactive_prompt("Original?", "original", source_event_id="$turn")
        await admit(alice, "$target", sender="alice", content=original)
        await admit(
            alice,
            "$first-reaction",
            sender=BOB,
            kind=EventKind.REACTION,
            content=reaction_content("$target", "1"),
            ts=1_500,
        )
        assert await alice.claim_interactive_reaction(
            source_event_id="$first-reaction",
        )
        await alice.settle("$first-reaction")

        await admit(alice, "$plain", sender="alice", ts=2_000, content=edit("$target", "Plain"))
        await admit(alice, "$redaction", ts=3_000, kind=EventKind.REDACTION, redacts="$plain")
        request = (await refreshes(alice))[0]
        assert await alice.install_refetched_revision(
            request,
            revision_event_id="$target",
            revision_ts=1_000,
            revision_sender="alice",
            content=original,
        )
        await admit(
            alice,
            "$second-reaction",
            sender=BOB,
            kind=EventKind.REACTION,
            content=reaction_content("$target", "1"),
            ts=4_000,
        )

        assert (
            await alice.claim_interactive_reaction(
                source_event_id="$second-reaction",
            )
            is None
        )

    @pytest.mark.parametrize("ack_before_refetch", [False, True])
    async def test_refetch_discards_a_delivery_from_an_older_membership(
        self,
        alice: PrincipalStore,
        *,
        ack_before_refetch: bool,
    ) -> None:
        """Server fallback cannot restore an edit owned by an old membership."""
        await admit(alice, "$turn", sender=BOB)
        old_edit = edit("$target", "Old membership")
        assert (
            await alice.enqueue_matrix_delivery(
                delivery_id="$turn",
                stage=DeliveryStage.FINAL,
                room_id=ROOM,
                thread_id=None,
                payload=old_edit,
                edits_event_id="$target",
            )
            is not None
        )
        stored = await alice.claim_matrix_delivery(delivery_id="$turn", stage=DeliveryStage.FINAL)
        assert stored is not None
        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)
        await admit_room_membership(alice, ROOM, "join")

        await admit(alice, "$target", sender="alice", content=text("Current membership"))
        await admit(alice, "$new-edit", sender="alice", ts=3_000, content=edit("$target", "New edit"))
        epoch = await alice.membership_epoch(ROOM)
        assert await alice.install_hydrated_conversation(
            room_id=ROOM,
            thread_id=None,
            events=(),
            complete=True,
            expected_membership_epoch=epoch,
        )
        assert await alice.conversation_is_hydrated(room_id=ROOM, thread_id=None)
        if ack_before_refetch:
            await alice.acknowledge_matrix_delivery(
                delivery_id="$turn",
                stage=DeliveryStage.FINAL,
                event_id="$old-edit",
                delivered_projections=(),
            )
        await admit(alice, "$redaction", ts=4_000, kind=EventKind.REDACTION, redacts="$new-edit")
        request = (await refreshes(alice))[0]

        installed = await alice.install_refetched_revision(
            request,
            revision_event_id="$old-edit",
            revision_ts=2_000,
            revision_sender="alice",
            revision_transaction_id=stored.transaction_id,
            content=text("Old membership"),
        )

        assert installed == 0
        page = await alice.read_conversation(room_id=ROOM, thread_id=None, limit=50)
        assert page.messages == ()
        assert page.refresh_pending == ()
        assert not await alice.conversation_is_hydrated(room_id=ROOM, thread_id=None)

    async def test_marker_fences_a_refetched_edit_without_a_device_transaction(
        self,
        alice: PrincipalStore,
    ) -> None:
        """The stable marker survives reduction to an edit's replacement content."""
        await admit(alice, "$turn", sender=BOB)
        old_edit = edit("$target", "Old membership")
        assert (
            await alice.enqueue_matrix_delivery(
                delivery_id="$turn",
                stage=DeliveryStage.FINAL,
                room_id=ROOM,
                thread_id=None,
                payload=old_edit,
                edits_event_id="$target",
            )
            is not None
        )
        stored = await alice.claim_matrix_delivery(delivery_id="$turn", stage=DeliveryStage.FINAL)
        assert stored is not None
        replacement = cast("dict[str, object]", stored.payload["m.new_content"])
        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)
        await admit_room_membership(alice, ROOM, "join")

        await admit(alice, "$target", sender="alice", content=text("Current membership"))
        await admit(alice, "$new-edit", sender="alice", ts=3_000, content=edit("$target", "New edit"))
        await admit(alice, "$redaction", ts=4_000, kind=EventKind.REDACTION, redacts="$new-edit")
        request = (await refreshes(alice))[0]

        installed = await alice.install_refetched_revision(
            request,
            revision_event_id="$old-edit",
            revision_ts=2_000,
            revision_sender="alice",
            content=replacement,
        )

        assert installed == 0
        page = await alice.read_conversation(room_id=ROOM, thread_id=None, limit=50)
        assert page.messages == ()
        assert page.refresh_pending == ()

    async def test_stale_ack_invalidates_hydration_after_discarding_an_edit(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Deleting a stale revision also revokes its reconstruction proof."""
        await admit(alice, "$turn", sender=BOB)
        old_edit = edit("$target", "Old membership")
        assert (
            await alice.enqueue_matrix_delivery(
                delivery_id="$turn",
                stage=DeliveryStage.FINAL,
                room_id=ROOM,
                thread_id=None,
                payload=old_edit,
                edits_event_id="$target",
            )
            is not None
        )
        assert await alice.claim_matrix_delivery(delivery_id="$turn", stage=DeliveryStage.FINAL) is not None
        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)
        await admit_room_membership(alice, ROOM, "join")
        epoch = await alice.membership_epoch(ROOM)
        assert await alice.install_hydrated_conversation(
            room_id=ROOM,
            thread_id=None,
            events=(
                projection("$target", sender="alice", content=text("Base message")),
                projection("$old-edit", sender="alice", ts=2_000, content=old_edit),
            ),
            complete=True,
            expected_membership_epoch=epoch,
        )
        assert await bodies(alice) == ["Old membership"]
        assert await alice.conversation_is_hydrated(room_id=ROOM, thread_id=None)

        await alice.acknowledge_matrix_delivery(
            delivery_id="$turn",
            stage=DeliveryStage.FINAL,
            event_id="$old-edit",
            delivered_projections=(),
        )

        assert await bodies(alice) == []
        assert not await alice.conversation_is_hydrated(room_id=ROOM, thread_id=None)

    async def test_refetch_and_stale_ack_serialize_before_reinstalling_a_revision(
        self,
        rival_stores: RivalStores,
    ) -> None:
        """A refetch cannot publish after an ACK has already discarded its owner."""
        principal_id = "agent@alice"
        refetch_store = rival_stores.first.principal(principal_id)
        ack_store = rival_stores.second.principal(principal_id)
        await admit(refetch_store, "$turn", sender=BOB)
        old_edit = edit("$target", "Old membership")
        assert (
            await refetch_store.enqueue_matrix_delivery(
                delivery_id="$turn",
                stage=DeliveryStage.FINAL,
                room_id=ROOM,
                thread_id=None,
                payload=old_edit,
                edits_event_id="$target",
            )
            is not None
        )
        assert (
            await refetch_store.claim_matrix_delivery(
                delivery_id="$turn",
                stage=DeliveryStage.FINAL,
            )
            is not None
        )
        await admit_room_membership(refetch_store, ROOM, "leave", source=DepartureSource.LOCAL)
        await admit_room_membership(refetch_store, ROOM, "join")
        await admit(refetch_store, "$target", sender="alice", content=text("Current membership"))
        await admit(refetch_store, "$new-edit", sender="alice", ts=3_000, content=edit("$target", "New edit"))
        await admit(refetch_store, "$redaction", ts=4_000, kind=EventKind.REDACTION, redacts="$new-edit")
        request = (await refreshes(refetch_store))[0]

        ownership_claimed = threading.Event()
        release_refetch = threading.Event()

        def pause_after_membership_claim() -> None:
            ownership_claimed.set()
            assert release_refetch.wait(SETTLE_TIMEOUT_SECONDS), "the refetch transaction was never released"

        racing_refetch = EventJournalStore(
            backend=_PausingBackend(
                rival_stores.first.backend,
                pause_after_membership_claim,
                statement_matches=lambda sql: "INSERT INTO room_membership" in sql,
            ),
            approval_signals=rival_stores.first.approval_signals,
        ).principal(principal_id)
        refetch = asyncio.create_task(
            racing_refetch.install_refetched_revision(
                request,
                revision_event_id="$old-edit",
                revision_ts=2_000,
                revision_sender="alice",
                content=text("Old membership"),
            ),
        )
        await asyncio.to_thread(ownership_claimed.wait, SETTLE_TIMEOUT_SECONDS)
        assert ownership_claimed.is_set(), "the refetch never claimed the membership row"

        acknowledgement = asyncio.create_task(
            ack_store.acknowledge_matrix_delivery(
                delivery_id="$turn",
                stage=DeliveryStage.FINAL,
                event_id="$old-edit",
                delivered_projections=(),
            ),
        )
        queued = asyncio.create_task(
            _await_queued_racers(
                rival_stores.database_url,
                application_name=rival_stores.racer_application_name,
                expected=1,
            ),
        )
        done, _pending = await asyncio.wait((acknowledgement, queued), return_when=asyncio.FIRST_COMPLETED)
        acknowledgement_waited = queued in done and queued.exception() is None
        release_refetch.set()
        if not queued.done():
            queued.cancel()
            with suppress(asyncio.CancelledError):
                await queued
        installed, acknowledged = await asyncio.gather(refetch, acknowledgement)

        assert acknowledgement_waited, "acknowledgement bypassed the refetch membership claim"
        assert installed
        assert acknowledged == DeliveryAcknowledgement(settled_event_id="$old-edit")
        page = await refetch_store.read_conversation(room_id=ROOM, thread_id=None, limit=50)
        assert page.messages == ()
        assert page.refresh_pending == ()

    async def test_dropping_a_refetched_message_removes_its_prompt_from_discovery(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A sidecar message absent from the server cannot keep accepting answers."""
        await admit(alice, "$turn", sender=BOB)
        content = interactive_prompt("Large?", "large", source_event_id="$turn")
        content["io.mindroom.long_text"] = {
            "version": 2,
            "encoding": "matrix_event_content_json",
        }
        content["url"] = "mxc://example.org/body"
        await admit(alice, "$target", sender="alice", content=content)
        request = (await refreshes(alice))[0]

        assert await alice.drop_refetched_message(request)
        await admit(
            alice,
            "$reaction",
            sender=BOB,
            kind=EventKind.REACTION,
            content=reaction_content("$target", "1"),
            ts=2_000,
        )

        assert (
            await alice.claim_interactive_reaction(
                source_event_id="$reaction",
            )
            is None
        )


class TestInteractiveQuestionClaims:
    """A journal source owns an immutable replayable selection."""

    async def test_a_replacement_question_does_not_overwrite_its_source_owned_selection(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A visible replacement and the older source selection have independent owners."""
        await admit(alice, "$turn")
        await _activate_interactive_question(alice, "$question")
        await admit(
            alice,
            "$reaction",
            kind=EventKind.REACTION,
            content=reaction_content("$question", "1"),
            ts=2_500,
        )
        original = InteractiveSelection(
            question_event_id="$question",
            question_text="Choose",
            selection_key="1",
            selected_label="One",
            selected_value="one",
            thread_id="$thread",
        )
        assert (
            await alice.claim_interactive_reaction(
                source_event_id="$reaction",
            )
            == original
        )

        await _activate_interactive_question(
            alice,
            "$question",
            revision_event_id="$question-edit",
            question_text="Choose again",
            options={"2": "two"},
            option_labels={"2": "Two"},
        )
        assert (
            await alice.claim_interactive_reaction(
                source_event_id="$reaction",
            )
            == original
        )

        await alice.settle("$reaction")
        await admit(
            alice,
            "$replacement-reaction",
            kind=EventKind.REACTION,
            content=reaction_content("$question", "2"),
            ts=3_500,
        )
        selected_replacement = await alice.claim_interactive_reaction(
            source_event_id="$replacement-reaction",
        )

        assert selected_replacement == InteractiveSelection(
            question_event_id="$question",
            question_text="Choose again",
            selection_key="2",
            selected_label="Two",
            selected_value="two",
            thread_id="$thread",
        )

    async def test_reaction_admission_preserves_the_prompt_seen_before_an_edit(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A queued reaction cannot be reinterpreted through a later prompt revision."""
        await admit(alice, "$turn")
        await _activate_interactive_question(alice, "$question")
        reaction, _ = message(
            "$reaction",
            kind=EventKind.REACTION,
            ts=2_500,
            content=reaction_content("$question", "1"),
        )
        await alice.admit(reaction)

        await _activate_interactive_question(
            alice,
            "$question",
            revision_event_id="$question-edit",
            question_text="Choose again",
            options={"1": "new"},
            option_labels={"1": "New"},
        )

        selected = await alice.claim_interactive_reaction(
            source_event_id="$reaction",
        )

        assert selected is not None
        assert (selected.question_text, selected.selected_value) == ("Choose", "one")

        await alice.settle("$reaction")
        replacement_reaction, _ = message(
            "$replacement-reaction",
            kind=EventKind.REACTION,
            ts=3_500,
            content=reaction_content("$question", "1"),
        )
        await alice.admit(replacement_reaction)
        replacement_selection = await alice.claim_interactive_reaction(
            source_event_id="$replacement-reaction",
        )

        assert replacement_selection is not None
        assert (replacement_selection.question_text, replacement_selection.selected_value) == (
            "Choose again",
            "new",
        )

    async def test_text_admission_preserves_the_prompt_seen_before_an_edit(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A queued numeric answer cannot be reinterpreted through a later prompt revision."""
        await admit(alice, "$turn")
        await _activate_interactive_question(alice, "$question")
        await admit(alice, "$answer", thread_id="$thread", content=text("1"), ts=2_500)
        await _activate_interactive_question(
            alice,
            "$question",
            revision_event_id="$question-edit",
            question_text="Choose again",
            options={"1": "replacement"},
            option_labels={"1": "Replacement"},
        )

        selection = await alice.claim_interactive_text(
            source_event_id="$answer",
        )

        assert selection is not None
        assert (selection.question_text, selection.selected_value) == ("Choose", "one")

    async def test_interactive_reaction_claim_is_atomic_and_replayable(
        self,
        alice: PrincipalStore,
        journal_store: EventJournalStore,
    ) -> None:
        """Replaying one reaction returns the same selection instead of losing its claim."""
        await admit(alice, "$turn")
        await _activate_interactive_question(alice, "$question")
        await admit(
            alice,
            "$reaction",
            kind=EventKind.REACTION,
            content=reaction_content("$question", "👍"),
            ts=2_500,
        )
        expected = InteractiveSelection(
            question_event_id="$question",
            question_text="Choose",
            selection_key="👍",
            selected_label="One",
            selected_value="one",
            thread_id="$thread",
        )

        assert (
            await alice.claim_interactive_reaction(
                source_event_id="$reaction",
            )
            == expected
        )
        assert (
            await alice.claim_interactive_reaction(
                source_event_id="$reaction",
            )
            == expected
        )

        reaction = await alice.load_event("$reaction")
        assert reaction is not None
        assert reaction.semantic_consumer is SemanticConsumer.INTERACTIVE_REACTION
        assert await _interactive_question_rows(journal_store) == []
        rows = await _interactive_selection_rows(journal_store)
        assert [row["source_event_id"] for row in rows] == ["$reaction"]

    async def test_another_reaction_cannot_steal_an_interactive_claim(
        self,
        alice: PrincipalStore,
        journal_store: EventJournalStore,
    ) -> None:
        """A losing reaction keeps no semantic claim that would hide other routing."""
        await admit(alice, "$turn")
        await _activate_interactive_question(alice, "$question")
        for timestamp, event_id in enumerate(("$winner", "$loser"), start=2_500):
            reaction, _ = message(
                event_id,
                kind=EventKind.REACTION,
                ts=timestamp,
                content=reaction_content("$question", "1"),
            )
            await alice.admit(reaction)
        assert await alice.claim_interactive_reaction(
            source_event_id="$winner",
        )

        assert (
            await alice.claim_interactive_reaction(
                source_event_id="$loser",
            )
            is None
        )

        loser = await alice.load_event("$loser")
        assert loser is not None
        assert loser.semantic_consumer is None
        assert await _interactive_question_rows(journal_store) == []
        rows = await _interactive_selection_rows(journal_store)
        assert [row["source_event_id"] for row in rows] == ["$winner"]

    async def test_interactive_text_claim_chooses_the_oldest_question_and_replays_it(
        self,
        alice: PrincipalStore,
        journal_store: EventJournalStore,
    ) -> None:
        """Database order replaces process-dictionary insertion order deterministically."""
        await admit(alice, "$turn")
        await _activate_interactive_question(alice, "$z-first", ts=1_000)
        await _activate_interactive_question(alice, "$a-second", ts=2_000)
        await admit(alice, "$answer", thread_id="$thread", content=text("1"), ts=2_500)
        expected = InteractiveSelection(
            question_event_id="$z-first",
            question_text="Choose",
            selection_key="1",
            selected_label="One",
            selected_value="one",
            thread_id="$thread",
        )

        assert (
            await alice.claim_interactive_text(
                source_event_id="$answer",
            )
            == expected
        )
        assert (
            await alice.claim_interactive_text(
                source_event_id="$answer",
            )
            == expected
        )

        rows = await _interactive_question_rows(journal_store)
        assert [row["question_event_id"] for row in rows] == ["$a-second"]
        selection_rows = await _interactive_selection_rows(journal_store)
        assert [row["source_event_id"] for row in selection_rows] == ["$answer"]

    async def test_text_prompt_read_matches_the_oldest_and_honors_a_frozen_selection(
        self,
        alice: PrincipalStore,
        journal_store: EventJournalStore,
    ) -> None:
        """A steward must not check options beyond the oldest prompt or lose a frozen answer after an edit."""
        await admit(alice, "$turn")
        await _activate_interactive_question(alice, "$first", options={"2": "two"}, ts=1_000)
        await _activate_interactive_question(alice, "$second", ts=2_000)

        async def check(
            selection_key: str,
            *,
            source_event_id: str = "$answer",
            thread_id: str = "$thread",
            owners: tuple[str, ...] = ("agent@alice",),
        ) -> bool:
            return await journal_store.has_open_interactive_text_prompt(
                room_id=ROOM,
                thread_id=thread_id,
                selection_key=selection_key,
                source_event_id=source_event_id,
                eligible_principal_ids=owners,
            )

        assert not await check("1")
        assert not await check("2", thread_id="$other")
        assert await check("2")
        assert not await check("2", owners=("agent@bob", "agent@carol"))

        await admit(alice, "$answer", thread_id="$thread", content=text("2"), ts=2_500)
        await _activate_interactive_question(alice, "$first", revision_event_id="$edited", options={"1": "one"})

        assert not await check("2", source_event_id="$other")
        assert await check("2")
        assert not await check("2", owners=("agent@bob", "agent@carol"))
        assert not await check("2", owners=())

        assert await alice.claim_interactive_text(source_event_id="$answer") is not None
        await alice.settle("$answer")
        assert await check("2", owners=("agent@bob", "agent@carol"))
        assert await check("2", owners=())
        assert not await check("2", source_event_id="$other", owners=())

    async def test_room_level_text_claim_matches_a_room_level_question(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Canonical room-level thread identity must preserve numeric answers."""
        await admit(alice, "$turn")
        await _activate_interactive_question(alice, "$question", thread_id=None)
        await admit(alice, "$answer", content=text("1"), ts=2_500)

        selection = await alice.claim_interactive_text(
            source_event_id="$answer",
        )

        assert selection is not None
        assert selection.question_event_id == "$question"
        assert selection.thread_id is None

    async def test_concurrent_text_answers_cannot_both_claim_one_question(
        self,
        alice: PrincipalStore,
    ) -> None:
        """The journal chooses one source owner when two numeric answers race."""
        await admit(alice, "$turn")
        await _activate_interactive_question(alice, "$question")
        await admit(alice, "$first-answer", thread_id="$thread", content=text("1"), ts=2_500)
        await admit(alice, "$second-answer", thread_id="$thread", content=text("1"), ts=2_600)

        claims = await asyncio.gather(
            alice.claim_interactive_text(
                source_event_id="$first-answer",
            ),
            alice.claim_interactive_text(
                source_event_id="$second-answer",
            ),
        )

        assert sum(selection is not None for selection in claims) == 1


class TestInteractiveQuestionConsumption:
    """Terminal sources and membership changes retire derived interactive state."""

    async def test_settling_a_selected_source_consumes_only_its_selection(
        self,
        alice: PrincipalStore,
        journal_store: EventJournalStore,
    ) -> None:
        """Selection consumption commits with the source's terminal journal fact."""
        await admit(alice, "$turn")
        for event_id in ("$claimed", "$active"):
            await _activate_interactive_question(alice, event_id)
        await admit(
            alice,
            "$reaction",
            kind=EventKind.REACTION,
            content=reaction_content("$claimed", "1"),
            ts=2_500,
        )
        assert await alice.claim_interactive_reaction(
            source_event_id="$reaction",
        )

        await alice.settle_many(("$reaction",))

        rows = await _interactive_question_rows(journal_store)
        assert [row["question_event_id"] for row in rows] == ["$active"]
        assert await _interactive_selection_rows(journal_store) == []

    async def test_settling_an_unrelated_source_keeps_active_questions(
        self,
        alice: PrincipalStore,
        journal_store: EventJournalStore,
    ) -> None:
        """Settling an unrelated source leaves active questions unchanged."""
        await admit(alice, "$turn")
        await _activate_interactive_question(alice, "$question")
        await admit(alice, "$other")

        await alice.settle("$other")

        rows = await _interactive_question_rows(journal_store)
        assert [row["question_event_id"] for row in rows] == ["$question"]

    async def test_departure_drops_active_questions_and_owned_selections_for_the_room(
        self,
        alice: PrincipalStore,
        journal_store: EventJournalStore,
    ) -> None:
        """The membership fence and its interactive-state deletion are one transaction."""
        await admit(alice, "$turn")
        await _activate_interactive_question(alice, "$active")
        await _activate_interactive_question(alice, "$claimed")
        await admit(alice, "$other-turn", room_id=OTHER_ROOM)
        await _activate_interactive_question(
            alice,
            "$other-room",
            room_id=OTHER_ROOM,
            source_event_id="$other-turn",
        )
        await admit(
            alice,
            "$reaction",
            kind=EventKind.REACTION,
            content=reaction_content("$claimed", "1"),
            ts=2_500,
        )
        assert await alice.claim_interactive_reaction(
            source_event_id="$reaction",
        )

        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)

        rows = await _interactive_question_rows(journal_store)
        assert [row["question_event_id"] for row in rows] == ["$other-room"]
        assert await _interactive_selection_rows(journal_store) == []


class TestDeliveryIsScopedToTheMembershipThatAuthorizedIt:
    """A turn that outlived its membership must not answer into the next one.

    The fence retires what the previous membership derived. Without this a
    turn still running when the fence committed could write some of it straight
    back after the fence had been and gone.
    """

    async def test_a_turn_admitted_under_an_ended_membership_cannot_enqueue(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Fence first, then enqueue: the enqueue is refused."""
        await admit(alice, "$turn")
        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)

        transaction_id = await alice.enqueue_matrix_delivery(
            delivery_id="$turn",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("answer"),
        )

        assert transaction_id is None
        assert await alice.load_matrix_delivery(delivery_id="$turn", stage=DeliveryStage.FINAL) is None

    async def test_an_admitted_turn_cannot_borrow_another_rooms_equal_epoch(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Membership epochs are room-local and cannot prove the target room."""
        await admit(alice, "$turn", room_id=ROOM)

        assert not await alice.turn_membership_is_current(turn_id="$turn", room_id=OTHER_ROOM)
        transaction_id = await alice.enqueue_matrix_delivery(
            delivery_id="$turn",
            stage=DeliveryStage.FINAL,
            room_id=OTHER_ROOM,
            thread_id=None,
            payload=text("misrouted answer"),
        )

        assert transaction_id is None
        assert await alice.load_matrix_delivery(delivery_id="$turn", stage=DeliveryStage.FINAL) is None

    async def test_departure_retires_claimed_interactive_reactions_but_keeps_hooks(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Only reactions that would start an answer become stale at departure."""
        await admit(alice, "$interactive", kind=EventKind.REACTION)
        await admit(alice, "$hook", kind=EventKind.REACTION)
        await alice.claim_semantic_consumer("$interactive", SemanticConsumer.INTERACTIVE_REACTION)
        await alice.claim_semantic_consumer("$hook", SemanticConsumer.REACTION_HOOKS)

        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)

        assert [event.event_id for event in await alice.pending()] == ["$hook"]

    async def test_interactive_claim_after_departure_retires_the_stale_reaction(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A departure that wins the race prevents a later model-backed claim."""
        await admit(alice, "$interactive", kind=EventKind.REACTION)
        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)

        claimed = await alice.claim_semantic_consumer(
            "$interactive",
            SemanticConsumer.INTERACTIVE_REACTION,
        )

        assert claimed is None
        assert await alice.pending() == ()

    async def test_an_unattempted_row_enqueued_before_the_fence_is_retired_by_it(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Enqueue first, then fence: the row remains only as its old owner."""
        await admit(alice, "$turn")
        assert (
            await alice.enqueue_matrix_delivery(
                delivery_id="$turn",
                stage=DeliveryStage.FINAL,
                room_id=ROOM,
                thread_id=None,
                payload=text("answer"),
            )
            is not None
        )

        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)

        retired = await alice.load_matrix_delivery(delivery_id="$turn", stage=DeliveryStage.FINAL)
        assert retired is not None
        assert retired.retired

    async def test_an_attempted_row_still_retries_after_a_fence_under_its_first_transaction(
        self,
        alice: PrincipalStore,
    ) -> None:
        """An attempted delivery is a different object, and refusing it is worse.

        Its outcome is unknown and the homeserver may hold it already. Only
        presenting the identical transaction ID again collapses the retry onto
        the same event; refusing it would strand the row unacknowledged while
        leaving whatever it sent visible, and re-deriving a fresh transaction
        for it would guarantee the second answer rather than prevent it.
        """
        await admit(alice, "$turn")
        first = await alice.enqueue_matrix_delivery(
            delivery_id="$turn",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("answer"),
        )
        await alice.claim_matrix_delivery(delivery_id="$turn", stage=DeliveryStage.FINAL)

        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)

        retried = await alice.enqueue_matrix_delivery(
            delivery_id="$turn",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("regenerated"),
        )
        claimed = await alice.claim_matrix_delivery(delivery_id="$turn", stage=DeliveryStage.FINAL)

        assert retried == first
        assert claimed is not None
        assert claimed.transaction_id == first
        assert claimed.payload["body"] == "answer"

    async def test_source_less_delivery_waits_for_an_active_membership(self, alice: PrincipalStore) -> None:
        """A schedule may deliver after rejoin, but not while no membership owns it."""
        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)

        while_departed = await alice.enqueue_matrix_delivery(
            delivery_id="scheduled-task-7",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("reminder"),
        )
        await admit_room_membership(alice, ROOM, "join")
        after_rejoin = await alice.enqueue_matrix_delivery(
            delivery_id="scheduled-task-7",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("reminder"),
        )

        assert while_departed is None
        assert after_rejoin is not None

    async def test_source_less_delivery_stages_share_one_membership(self, alice: PrincipalStore) -> None:
        """A final edit cannot adopt a later membership than its placeholder."""
        assert (
            await alice.enqueue_matrix_delivery(
                delivery_id="scheduled-task-7",
                stage=DeliveryStage.INITIAL,
                room_id=ROOM,
                thread_id=None,
                payload=text("Thinking..."),
            )
            is not None
        )
        await alice.claim_matrix_delivery(delivery_id="scheduled-task-7", stage=DeliveryStage.INITIAL)
        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)
        await admit_room_membership(alice, ROOM, "join")

        final = await alice.enqueue_matrix_delivery(
            delivery_id="scheduled-task-7",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("reminder"),
            edits_event_id="$placeholder",
        )

        assert final is None
        assert await alice.load_matrix_delivery(delivery_id="scheduled-task-7", stage=DeliveryStage.FINAL) is None

    async def test_a_turn_under_the_current_membership_enqueues(self, alice: PrincipalStore) -> None:
        """The ordinary case still delivers."""
        await admit(alice, "$turn")

        transaction_id = await alice.enqueue_matrix_delivery(
            delivery_id="$turn",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("answer"),
        )

        assert transaction_id == delivery_transaction_id("agent@alice", "$turn", "final")

    async def test_source_less_transport_keeps_its_outbox_membership_after_rejoin(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A stream without a journal source still stops with its frozen owner."""
        await alice.enqueue_matrix_delivery(
            delivery_id="scheduled-stream",
            stage=DeliveryStage.INITIAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("Thinking..."),
        )
        assert await alice.turn_membership_is_current(turn_id="scheduled-stream", room_id=ROOM)

        await alice.claim_matrix_delivery(delivery_id="scheduled-stream", stage=DeliveryStage.INITIAL)
        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)
        await admit_room_membership(alice, ROOM, "join")

        assert not await alice.turn_membership_is_current(turn_id="scheduled-stream", room_id=ROOM)

    async def test_departure_retires_an_unclaimed_source_less_stream_owner(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A fence cannot erase the INITIAL owner before transport claims it."""
        await alice.enqueue_matrix_delivery(
            delivery_id="scheduled-stream",
            stage=DeliveryStage.INITIAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("Thinking..."),
        )

        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)
        await admit_room_membership(alice, ROOM, "join")

        initial = await alice.load_matrix_delivery(delivery_id="scheduled-stream", stage=DeliveryStage.INITIAL)
        assert initial is not None
        assert initial.retired
        assert not await alice.turn_membership_is_current(turn_id="scheduled-stream", room_id=ROOM)
        assert (
            await alice.enqueue_matrix_delivery(
                delivery_id="scheduled-stream",
                stage=DeliveryStage.FINAL,
                room_id=ROOM,
                thread_id=None,
                payload=text("Done"),
            )
            is None
        )

    async def test_in_flight_transport_learns_the_membership_ended(self, alice: PrincipalStore) -> None:
        """Streaming edits never reach the outbox, so they ask this directly."""
        await admit(alice, "$turn")

        assert await alice.turn_membership_is_current(turn_id="$turn", room_id=ROOM)

        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)

        assert not await alice.turn_membership_is_current(turn_id="$turn", room_id=ROOM)

    async def test_one_rooms_fence_does_not_silence_another_room(self, alice: PrincipalStore) -> None:
        """Leaving one room says nothing about a turn running in a different one."""
        await admit(alice, "$turn")

        await admit_room_membership(alice, OTHER_ROOM, "leave", source=DepartureSource.LOCAL)

        assert await alice.turn_membership_is_current(turn_id="$turn", room_id=ROOM)
        assert (
            await alice.enqueue_matrix_delivery(
                delivery_id="$turn",
                stage=DeliveryStage.FINAL,
                room_id=ROOM,
                thread_id=None,
                payload=text("answer"),
            )
            is not None
        )


class TestReportedDeparture:
    """A reported departure invalidates application work from its ended tenure."""

    async def test_a_reported_departure_invalidates(self, alice: PrincipalStore) -> None:
        """A departure the bot never initiated drops what the old membership built."""
        await admit(alice, "$stale", ts=5_000)

        outcome = await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.REPORTED)

        assert outcome == 1
        page = await alice.read_conversation(room_id=ROOM, thread_id=None, limit=5)
        assert page.messages == ()


class TestByteOrderPinning:
    """Ordering that a cursor depends on must not vary with the server locale."""

    async def test_the_cursor_comparison_is_pinned_to_byte_order(self) -> None:
        """delivery_id and stage are pinned to byte ordering on both backends.

        A PostgreSQL locale whose collation is not byte order would sort them
        differently from the cursor's own comparison, and recovery would skip
        rows or revisit them. CI cannot catch that: its PostgreSQL image uses
        musl locales, which all behave like C, so the two orderings agree there
        and diverge in a glibc deployment.
        """
        ordering = "ORDER BY created_at_ns, delivery_id/*bytes*/, stage/*bytes*/"

        assert render(ordering, SQLITE_DIALECT) == "ORDER BY created_at_ns, delivery_id, stage"
        assert render(ordering, POSTGRES_DIALECT) == (
            'ORDER BY created_at_ns, delivery_id COLLATE "C", stage COLLATE "C"'
        )

    async def test_a_marker_inside_a_literal_is_refused(self) -> None:
        """Substitution is a plain rewrite and cannot tell a literal from an identifier.

        No statement embeds one today, and values are bound separately by both
        backends, so nothing user-controlled reaches the rewriter. The guard is
        there because the rewriter has no way to check that for itself.
        """
        with pytest.raises(ValueError, match="byte-order marker"):
            render("SELECT '/*bytes*/'", SQLITE_DIALECT)

    async def test_a_statement_without_the_marker_is_untouched(self) -> None:
        """The rewrite must not perturb the statements that do not opt in."""
        assert render("SELECT 1", SQLITE_DIALECT) == "SELECT 1"
        assert render("SELECT 1", POSTGRES_DIALECT) == "SELECT 1"


class TestMembershipEpoch:
    """Leaving and rejoining invalidates what the previous membership saw."""

    @pytest.mark.parametrize("legacy_echo_state", [False, True])
    async def test_batch_membership_preserves_tenure_without_echo_bookkeeping(
        self,
        journal_database: Callable[[], EventJournalStore],
        legacy_echo_state: bool,
    ) -> None:
        """Fresh and upgraded schemas retain delivery fencing under nio-owned membership."""
        store = journal_database()

        def install_membership(transaction: Transaction) -> None:
            transaction.execute("DROP TABLE room_membership")
            transaction.execute("DROP TABLE IF EXISTS reported_departures")
            transaction.execute(
                """
                CREATE TABLE room_membership (
                    principal_id TEXT NOT NULL, room_id TEXT NOT NULL,
                    membership_epoch BIGINT NOT NULL,
                    departure_fenced INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (principal_id, room_id)
                )
                """,
            )
            if legacy_echo_state:
                transaction.execute(
                    "ALTER TABLE room_membership ADD COLUMN owed_departure_reports BIGINT NOT NULL DEFAULT 0",
                )
                transaction.execute(
                    """
                    CREATE TABLE reported_departures (
                        report_order BIGINT PRIMARY KEY, principal_id TEXT NOT NULL,
                        observation_id TEXT NOT NULL, room_id TEXT NOT NULL,
                        journal_order BIGINT NOT NULL, run_epoch BIGINT NOT NULL,
                        run_closed INTEGER NOT NULL DEFAULT 0,
                        UNIQUE (principal_id, observation_id)
                    )
                    """,
                )
                transaction.execute(
                    "INSERT INTO reported_departures VALUES (1, ?, '$old-leave', ?, 1, 7, 0)",
                    ("agent@alice", ROOM),
                )
            transaction.execute(
                "INSERT INTO room_membership (principal_id, room_id, membership_epoch, departure_fenced) "
                "VALUES (?, ?, 7, 1)",
                ("agent@alice", ROOM),
            )
            if legacy_echo_state:
                transaction.execute("UPDATE room_membership SET owed_departure_reports = 3")

        await store.backend.write(install_membership)
        await store.close()
        reopened = journal_database()
        alice = reopened.principal("agent@alice")
        assert await alice.ingestion_membership_position(ROOM) is None
        assert await admit_room_membership(alice, ROOM, "join") == 7
        await admit(alice, "$fresh")
        assert (
            await alice.enqueue_matrix_delivery(
                delivery_id="fresh-notice",
                stage=DeliveryStage.FINAL,
                event_type="m.room.message",
                room_id=ROOM,
                thread_id=None,
                payload=text("notice"),
            )
            is not None
        )

        assert await admit_room_membership(alice, ROOM, "leave") == 8
        assert await bodies(alice) == []
        assert await alice.pending() == ()
        retired = await alice.load_matrix_delivery(delivery_id="fresh-notice", stage=DeliveryStage.FINAL)
        assert retired is not None
        assert retired.retired
        assert retired.membership_epoch == 7
        assert await admit_room_membership(alice, ROOM, "join") == 8
        producer = await alice.ingestion_membership_position(ROOM)
        assert producer is not None
        assert producer.membership_epoch == 1

    async def test_membership_position_exposes_current_journal_tenure(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Absent, joined, and departed rows expose one exact prior position."""
        absent = await membership_position(alice, ROOM)
        assert (absent.membership, absent.membership_epoch) == ("leave", 0)

        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)
        departed = await membership_position(alice, ROOM)
        assert (departed.membership, departed.membership_epoch) == ("leave", 1)

        await admit_room_membership(alice, ROOM, "join")
        joined = await membership_position(alice, ROOM)
        assert (joined.membership, joined.membership_epoch) == ("join", 1)

    async def test_hydration_is_recorded_per_membership(self, alice: PrincipalStore) -> None:
        """Hydration is recorded per membership."""
        epoch = await alice.membership_epoch(ROOM)
        installed = await alice.install_hydrated_conversation(
            room_id=ROOM,
            thread_id=None,
            events=(projection("$hydrated"),),
            complete=True,
            expected_membership_epoch=epoch,
        )

        assert installed
        assert await alice.conversation_is_hydrated(room_id=ROOM, thread_id=None)
        assert await bodies(alice) == ["$hydrated"]

    async def test_rejoining_invalidates_hydration(self, alice: PrincipalStore) -> None:
        """Rejoining invalidates hydration."""
        epoch = await alice.membership_epoch(ROOM)
        await alice.install_hydrated_conversation(
            room_id=ROOM,
            thread_id=None,
            events=(projection("$hydrated"),),
            complete=True,
            expected_membership_epoch=epoch,
        )

        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)

        assert not await alice.conversation_is_hydrated(room_id=ROOM, thread_id=None)

    async def test_rejoining_clears_a_conversation_the_last_membership_proved_whole(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Coverage carries forward inside a membership and never across one.

        Inside one, a walk that ran out of conversation proved something about
        the conversation rather than about itself, so a later narrower walk
        cannot take it back. A rejoin is a different membership over a slice of
        history the bot may never have seen, and nothing the previous one
        proved is allowed to speak for it.
        """
        await alice.install_hydrated_conversation(
            room_id=ROOM,
            thread_id=None,
            events=(projection("$whole"),),
            complete=True,
            expected_membership_epoch=await alice.membership_epoch(ROOM),
        )

        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)
        await admit_room_membership(alice, ROOM, "join")
        await alice.install_hydrated_conversation(
            room_id=ROOM,
            thread_id=None,
            events=(projection("$suffix"),),
            complete=False,
            expected_membership_epoch=await alice.membership_epoch(ROOM),
        )

        assert not await alice.conversation_is_complete(room_id=ROOM, thread_id=None)
        assert (await alice.read_conversation(room_id=ROOM, thread_id=None, limit=1)).hydration_truncated

    async def test_rejoining_drops_answers_the_previous_membership_never_sent(
        self,
        alice: PrincipalStore,
    ) -> None:
        """An unsent answer belongs to the conversation it was written for.

        Delivering it after a leave and rejoin would drop a reply to the old
        membership into the new one, where nothing asked for it.
        """
        await alice.enqueue_matrix_delivery(
            delivery_id="turn-1",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("answer"),
        )

        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)

        assert await alice.unacknowledged_matrix_deliveries() == ()
        retired = await alice.load_matrix_delivery(delivery_id="turn-1", stage=DeliveryStage.FINAL)
        assert retired is not None
        assert retired.retired is True

    async def test_rejoining_keeps_an_answer_that_may_already_be_visible(
        self,
        alice: PrincipalStore,
    ) -> None:
        """An attempted delivery has an outcome only the homeserver knows.

        Deleting it would free the turn to run again and post a second answer.
        The row is what makes the retry converge instead: it still holds the
        frozen payload and the transaction that goes with it.
        """
        transaction_id = await alice.enqueue_matrix_delivery(
            delivery_id="turn-1",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("answer"),
        )
        await alice.claim_matrix_delivery(delivery_id="turn-1", stage=DeliveryStage.FINAL)

        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)

        kept = await alice.load_matrix_delivery(delivery_id="turn-1", stage=DeliveryStage.FINAL)
        assert kept is not None
        assert kept.transaction_id == transaction_id
        assert kept.payload["body"] == "answer"
        assert [delivery.delivery_id for delivery in await alice.unacknowledged_matrix_deliveries()] == ["turn-1"]

    async def test_rejoining_keeps_an_answer_matrix_already_accepted(
        self,
        alice: PrincipalStore,
    ) -> None:
        """That row is the record that the message is already visible."""
        await alice.enqueue_matrix_delivery(
            delivery_id="turn-1",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("answer"),
        )
        await alice.claim_matrix_delivery(delivery_id="turn-1", stage=DeliveryStage.FINAL)
        await alice.acknowledge_matrix_delivery(
            delivery_id="turn-1",
            stage=DeliveryStage.FINAL,
            event_id="$sent",
            delivered_projections=(),
        )

        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)

        stored = await alice.load_matrix_delivery(delivery_id="turn-1", stage=DeliveryStage.FINAL)
        assert stored is not None
        assert stored.acknowledged_event_id == "$sent"

    async def test_context_only_events_keep_no_payload(self, alice: PrincipalStore) -> None:
        """Otherwise the journal becomes the raw-event cache it replaces.

        A context-only event is projected at admission and never replayed, so
        it is admitted already settled — which means settlement, the step that
        clears a payload, never runs for it. Storing the source anyway retains
        every message the bot has ever seen, forever.
        """
        body = "x" * 500
        admission, projected = message("$history", content=text(body), event_class=EventClass.CONTEXT_ONLY)
        await alice.admit(admission, projected)

        stored = await alice.load_event("$history")

        assert stored is not None
        assert stored.source == {}
        assert await bodies(alice) == [body]

    async def test_actionable_events_keep_their_replay_payload(self, alice: PrincipalStore) -> None:
        """Compaction must not reach the events a crash has to replay."""
        admission, projected = message("$live", content=text("answer me"))
        await alice.admit(admission, projected)

        stored = await alice.load_event("$live")

        assert stored is not None
        assert stored.source != {}

    async def test_rejoining_removes_what_the_previous_membership_projected(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Otherwise the two memberships merge into one conversation.

        Dropping only the hydration marker leaves the old messages readable,
        so the next hydration adds the new membership's view on top of a
        history this membership may not be entitled to see at all.
        """
        epoch = await alice.membership_epoch(ROOM)
        await alice.install_hydrated_conversation(
            room_id=ROOM,
            thread_id=None,
            events=(projection("$before"),),
            complete=True,
            expected_membership_epoch=epoch,
        )
        assert await bodies(alice) == ["$before"]

        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)

        assert await bodies(alice) == []

    async def test_rejoining_keeps_the_proof_that_an_event_was_answered(
        self,
        alice: PrincipalStore,
    ) -> None:
        """The dedup record has to outlive any rejoin, or the turn runs twice."""
        admission, projected = message("$answered")
        await alice.admit(admission, projected)
        await alice.settle("$answered")

        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)

        assert await alice.load_event("$answered") is not None
        assert await alice.admit(*message("$answered")) is AdmissionResult.DUPLICATE

    async def test_hydration_racing_a_rejoin_installs_nothing(self, alice: PrincipalStore) -> None:
        """A partly applied hydration would look complete to the next reader."""
        stale_epoch = await alice.membership_epoch(ROOM)
        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)

        installed = await alice.install_hydrated_conversation(
            room_id=ROOM,
            thread_id=None,
            events=(projection("$hydrated"),),
            complete=True,
            expected_membership_epoch=stale_epoch,
        )

        assert not installed
        assert await bodies(alice) == []
        assert not await alice.conversation_is_hydrated(room_id=ROOM, thread_id=None)


class TestBoundedHydrationInstallation:
    """Strict walks never monopolize one backend write for their full result."""

    @staticmethod
    def _assert_bounded_projection_writes(shapes: list[_HydrationWriteShape], *, expected_events: int) -> None:
        """Assert the externally relevant transaction shape of a hydration install."""
        projection_shapes = [shape for shape in shapes if shape.projected_messages]
        assert sum(shape.projected_messages for shape in projection_shapes) == expected_events
        assert len(projection_shapes) >= 2
        assert max(shape.projected_messages for shape in projection_shapes) <= _HYDRATION_TRANSACTION_EVENT_LIMIT
        assert all(shape.membership_claims == 1 for shape in projection_shapes)

    @staticmethod
    async def _install_recovery_events(
        store: PrincipalStore,
        recovery: RoomHistoryRecovery,
        events: tuple[ProjectedEvent, ...],
        *,
        expected_membership_epoch: int,
    ) -> None:
        """Install test recovery events through independently fenced chunks."""
        for offset in range(0, len(events), _HYDRATION_TRANSACTION_EVENT_LIMIT):
            assert await store.install_room_history_recovery_chunk(
                recovery,
                events=events[offset : offset + _HYDRATION_TRANSACTION_EVENT_LIMIT],
                expected_membership_epoch=expected_membership_epoch,
            )

    async def test_ordinary_hydration_projects_in_bounded_writes_then_publishes(
        self,
        journal_store: EventJournalStore,
    ) -> None:
        """Putting the complete projection loop back in one write breaks this test."""
        observed = _ObservedHydrationBackend(journal_store.backend)
        alice = EventJournalStore(backend=observed, approval_signals=journal_store.approval_signals).principal(
            "agent@alice",
        )
        events = hydration_messages(_EVENTS_SPANNING_TWO_HYDRATION_CHUNKS)

        installed = await alice.install_hydrated_conversation(
            room_id=ROOM,
            thread_id=None,
            events=events,
            complete=True,
            attempted_policy_rank=2,
            expected_membership_epoch=await alice.membership_epoch(ROOM),
        )

        assert installed
        self._assert_bounded_projection_writes(observed.write_shapes, expected_events=len(events))
        publication_shapes = [shape for shape in observed.write_shapes if shape.hydration_markers]
        assert publication_shapes == [observed.write_shapes[-1]]
        assert publication_shapes[0].projected_messages == 0
        assert publication_shapes[0].membership_claims == 1
        assert await alice.conversation_is_hydrated(room_id=ROOM, thread_id=None)
        assert await alice.conversation_is_complete(room_id=ROOM, thread_id=None)
        coverage = await alice.conversation_hydration_coverage(room_id=ROOM, thread_id=None)
        assert coverage is not None
        assert coverage.attempted_policy_rank == 2

    async def test_empty_hydration_still_claims_the_epoch_when_it_publishes(
        self,
        journal_store: EventJournalStore,
    ) -> None:
        """Skipping the final write when there are no chunks breaks this test."""
        observed = _ObservedHydrationBackend(journal_store.backend)
        alice = EventJournalStore(backend=observed, approval_signals=journal_store.approval_signals).principal(
            "agent@alice",
        )

        installed = await alice.install_hydrated_conversation(
            room_id=ROOM,
            thread_id=None,
            events=(),
            complete=True,
            attempted_policy_rank=2,
            expected_membership_epoch=await alice.membership_epoch(ROOM),
        )

        assert installed
        assert observed.write_shapes == [
            _HydrationWriteShape(membership_claims=1, hydration_markers=1),
        ]
        assert await alice.conversation_is_hydrated(room_id=ROOM, thread_id=None)

    async def test_recovery_chunk_claims_both_fences_before_projection(
        self,
        journal_store: EventJournalStore,
    ) -> None:
        """A recovery page must not enter a different gap or membership."""
        alice = journal_store.principal("agent@alice")
        recovery = await record_room_history_recovery(alice, ROOM)
        assert recovery is not None
        observed = _ObservedHydrationBackend(journal_store.backend)
        recovering = EventJournalStore(backend=observed, approval_signals=journal_store.approval_signals).principal(
            "agent@alice",
        )
        events = hydration_messages(3)

        installed = await recovering.install_room_history_recovery_chunk(
            recovery,
            events=events,
            expected_membership_epoch=await recovering.membership_epoch(ROOM),
        )

        assert installed
        assert observed.write_shapes == [
            _HydrationWriteShape(
                membership_claims=1,
                recovery_claims=1,
                projected_messages=len(events),
            ),
        ]
        assert not await recovering.conversation_is_hydrated(room_id=ROOM, thread_id=None)
        assert await recovering.room_history_recovery(ROOM) == recovery

    async def test_recovery_chunk_refuses_a_superseded_exact_recovery(
        self,
        journal_store: EventJournalStore,
    ) -> None:
        """A later gap must fence every remaining page of an older walk."""
        alice = journal_store.principal("agent@alice")
        stale = await record_room_history_recovery(alice, ROOM)
        current = await record_room_history_recovery(alice, ROOM)
        assert stale is not None
        assert current is not None
        observed = _ObservedHydrationBackend(journal_store.backend)
        recovering = EventJournalStore(backend=observed, approval_signals=journal_store.approval_signals).principal(
            "agent@alice",
        )

        installed = await recovering.install_room_history_recovery_chunk(
            stale,
            events=hydration_messages(3),
            expected_membership_epoch=await recovering.membership_epoch(ROOM),
        )

        assert not installed
        assert observed.write_shapes == [
            _HydrationWriteShape(membership_claims=1, recovery_claims=1),
        ]
        assert await recovering.room_history_recovery(ROOM) == current
        assert await bodies(recovering) == []

    async def test_recovery_chunk_refuses_a_stale_membership_epoch(
        self,
        journal_store: EventJournalStore,
    ) -> None:
        """Membership invalidation must fence projection before recovery lookup."""
        alice = journal_store.principal("agent@alice")
        recovery = await record_room_history_recovery(alice, ROOM)
        assert recovery is not None
        stale_epoch = await alice.membership_epoch(ROOM)
        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)
        observed = _ObservedHydrationBackend(journal_store.backend)
        recovering = EventJournalStore(backend=observed, approval_signals=journal_store.approval_signals).principal(
            "agent@alice",
        )

        installed = await recovering.install_room_history_recovery_chunk(
            recovery,
            events=hydration_messages(3),
            expected_membership_epoch=stale_epoch,
        )

        assert not installed
        assert observed.write_shapes == [_HydrationWriteShape(membership_claims=1)]
        assert await bodies(recovering) == []

    async def test_recovery_chunk_rejects_more_than_the_transaction_bound(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Callers cannot turn the page API back into one unbounded write."""
        recovery = await record_room_history_recovery(alice, ROOM)
        assert recovery is not None

        with pytest.raises(ValueError, match="at most 256"):
            await alice.install_room_history_recovery_chunk(
                recovery,
                events=hydration_messages(_HYDRATION_TRANSACTION_EVENT_LIMIT + 1),
                expected_membership_epoch=await alice.membership_epoch(ROOM),
            )

        assert await bodies(alice, limit=_HYDRATION_TRANSACTION_EVENT_LIMIT + 1) == []
        assert await alice.room_history_recovery(ROOM) == recovery

    async def test_history_recovery_projects_in_bounded_writes_then_settles(
        self,
        journal_store: EventJournalStore,
    ) -> None:
        """Combining recovery projection and settlement into one giant write breaks this test."""
        alice = journal_store.principal("agent@alice")
        recovery = await record_room_history_recovery(alice, ROOM)
        assert recovery is not None
        events = hydration_messages(_EVENTS_SPANNING_TWO_HYDRATION_CHUNKS)
        observed = _ObservedHydrationBackend(journal_store.backend)
        recovering = EventJournalStore(backend=observed, approval_signals=journal_store.approval_signals).principal(
            "agent@alice",
        )
        epoch = await recovering.membership_epoch(ROOM)

        await self._install_recovery_events(
            recovering,
            recovery,
            events,
            expected_membership_epoch=epoch,
        )

        outcome = await recovering.settle_room_history_recovery(
            recovery,
            exhausted_server=True,
            unreadable=False,
            attempted_policy_rank=2,
            expected_membership_epoch=epoch,
        )

        assert outcome is HistoryRecoveryOutcome.REPAIRED
        self._assert_bounded_projection_writes(observed.write_shapes, expected_events=len(events))
        final_shape = observed.write_shapes[-1]
        assert final_shape.hydration_markers == 1
        assert final_shape.recovery_settlements == 1
        assert final_shape.projected_messages == 0
        assert final_shape.membership_claims == 1
        assert final_shape.recovery_claims == 1
        assert await recovering.room_history_recovery(ROOM) is None
        assert await recovering.conversation_is_hydrated(room_id=ROOM, thread_id=None)

    async def test_failure_after_a_recovery_chunk_leaves_the_obligation_retryable(
        self,
        journal_store: EventJournalStore,
    ) -> None:
        """Publishing or settling before every chunk lands breaks this retry."""
        alice = journal_store.principal("agent@alice")
        recovery = await record_room_history_recovery(alice, ROOM)
        assert recovery is not None
        events = hydration_messages(_EVENTS_SPANNING_TWO_HYDRATION_CHUNKS)

        async def fail_second_write(write_number: int) -> None:
            if write_number == 2:
                msg = "injected failure after a committed hydration chunk"
                raise RuntimeError(msg)

        observed = _ObservedHydrationBackend(journal_store.backend, before_write=fail_second_write)
        recovering = EventJournalStore(backend=observed, approval_signals=journal_store.approval_signals).principal(
            "agent@alice",
        )
        epoch = await recovering.membership_epoch(ROOM)

        with pytest.raises(RuntimeError, match="injected failure"):
            await self._install_recovery_events(
                recovering,
                recovery,
                events,
                expected_membership_epoch=epoch,
            )

        assert observed.write_shapes[0].projected_messages == _HYDRATION_TRANSACTION_EVENT_LIMIT
        assert not await alice.conversation_is_hydrated(room_id=ROOM, thread_id=None)
        assert await alice.conversation_hydration_coverage(room_id=ROOM, thread_id=None) is None
        assert await alice.room_history_recovery(ROOM) == recovery

        await self._install_recovery_events(
            alice,
            recovery,
            events,
            expected_membership_epoch=epoch,
        )
        outcome = await alice.settle_room_history_recovery(
            recovery,
            exhausted_server=True,
            unreadable=False,
            attempted_policy_rank=2,
            expected_membership_epoch=epoch,
        )

        assert outcome is HistoryRecoveryOutcome.REPAIRED
        assert await alice.room_history_recovery(ROOM) is None
        page = await alice.read_conversation(room_id=ROOM, thread_id=None, limit=len(events) + 1)
        assert {message.logical_event_id for message in page.messages} == {event.event_id for event in events}

    async def test_truncated_recovery_finalization_does_not_scan_conversation_markers(
        self,
        journal_store: EventJournalStore,
    ) -> None:
        """The final bounded transaction must not rewrite every thread marker."""
        alice = journal_store.principal("agent@alice")
        recovery = await record_room_history_recovery(alice, ROOM)
        assert recovery is not None
        observed = _ObservedHydrationBackend(journal_store.backend)
        recovering = EventJournalStore(backend=observed, approval_signals=journal_store.approval_signals).principal(
            "agent@alice",
        )

        outcome = await recovering.settle_room_history_recovery(
            recovery,
            exhausted_server=False,
            unreadable=False,
            attempted_policy_rank=2,
            expected_membership_epoch=await recovering.membership_epoch(ROOM),
        )

        assert outcome is HistoryRecoveryOutcome.TRUNCATED
        assert observed.write_shapes == [
            _HydrationWriteShape(membership_claims=1, recovery_claims=1, hydration_markers=1),
        ]

    async def test_cancellation_after_a_chunk_leaves_ordinary_hydration_retryable(
        self,
        journal_store: EventJournalStore,
    ) -> None:
        """Publishing in a projection chunk would make cancellation look complete."""
        first_chunk_committed = asyncio.Event()
        release = asyncio.Event()

        async def pause_after_first_write(write_number: int) -> None:
            if write_number == 1:
                first_chunk_committed.set()
                await release.wait()

        observed = _ObservedHydrationBackend(journal_store.backend, after_write=pause_after_first_write)
        hydrating = EventJournalStore(backend=observed, approval_signals=journal_store.approval_signals).principal(
            "agent@alice",
        )
        alice = journal_store.principal("agent@alice")
        events = hydration_messages(_EVENTS_SPANNING_TWO_HYDRATION_CHUNKS)
        epoch = await alice.membership_epoch(ROOM)
        install = asyncio.create_task(
            hydrating.install_hydrated_conversation(
                room_id=ROOM,
                thread_id=None,
                events=events,
                complete=True,
                attempted_policy_rank=2,
                expected_membership_epoch=epoch,
            ),
        )
        await first_chunk_committed.wait()
        install.cancel()
        with pytest.raises(asyncio.CancelledError):
            await install
        release.set()

        assert not await alice.conversation_is_hydrated(room_id=ROOM, thread_id=None)
        assert await alice.conversation_hydration_coverage(room_id=ROOM, thread_id=None) is None
        partial = await alice.read_conversation(room_id=ROOM, thread_id=None, limit=len(events))
        assert len(partial.messages) == _HYDRATION_TRANSACTION_EVENT_LIMIT

        assert await alice.install_hydrated_conversation(
            room_id=ROOM,
            thread_id=None,
            events=events,
            complete=True,
            attempted_policy_rank=2,
            expected_membership_epoch=epoch,
        )
        page = await alice.read_conversation(room_id=ROOM, thread_id=None, limit=len(events))
        assert {message.logical_event_id for message in page.messages} == {event.event_id for event in events}

    async def test_membership_fence_between_chunks_supersedes_the_whole_install(
        self,
        journal_store: EventJournalStore,
    ) -> None:
        """Omitting the per-chunk epoch claim resurrects rows behind this fence."""
        alice = journal_store.principal("agent@alice")
        stale_epoch = await alice.membership_epoch(ROOM)

        async def fence_after_first_write(write_number: int) -> None:
            if write_number == 1:
                await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)

        observed = _ObservedHydrationBackend(journal_store.backend, after_write=fence_after_first_write)
        hydrating = EventJournalStore(backend=observed, approval_signals=journal_store.approval_signals).principal(
            "agent@alice",
        )
        installed = await hydrating.install_hydrated_conversation(
            room_id=ROOM,
            thread_id=None,
            events=hydration_messages(_EVENTS_SPANNING_TWO_HYDRATION_CHUNKS),
            complete=True,
            attempted_policy_rank=2,
            expected_membership_epoch=stale_epoch,
        )

        assert not installed
        assert await alice.membership_epoch(ROOM) == stale_epoch + 1
        assert await bodies(alice, limit=_EVENTS_SPANNING_TWO_HYDRATION_CHUNKS) == []
        assert not await alice.conversation_is_hydrated(room_id=ROOM, thread_id=None)

    async def test_membership_fence_during_recovery_does_not_settle_a_newer_obligation(
        self,
        journal_store: EventJournalStore,
    ) -> None:
        """Settling recovery outside final epoch validation erases this newer obligation."""
        alice = journal_store.principal("agent@alice")
        old_recovery = await record_room_history_recovery(alice, ROOM)
        assert old_recovery is not None
        stale_epoch = await alice.membership_epoch(ROOM)
        newer_recovery: RoomHistoryRecovery | None = None

        async def fence_and_record_new_recovery(write_number: int) -> None:
            nonlocal newer_recovery
            if write_number == 1:
                await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.LOCAL)
                await admit_room_membership(alice, ROOM, "join")
                await admit(alice, "$new-anchor", ts=10_000)
                newer_recovery = await record_room_history_recovery(alice, ROOM)

        observed = _ObservedHydrationBackend(journal_store.backend, after_write=fence_and_record_new_recovery)
        recovering = EventJournalStore(backend=observed, approval_signals=journal_store.approval_signals).principal(
            "agent@alice",
        )
        events = hydration_messages(_EVENTS_SPANNING_TWO_HYDRATION_CHUNKS)

        installed = await recovering.install_room_history_recovery_chunk(
            old_recovery,
            events=events[:_HYDRATION_TRANSACTION_EVENT_LIMIT],
            expected_membership_epoch=stale_epoch,
        )
        assert installed
        refused = await recovering.install_room_history_recovery_chunk(
            old_recovery,
            events=events[_HYDRATION_TRANSACTION_EVENT_LIMIT:],
            expected_membership_epoch=stale_epoch,
        )
        assert not refused
        outcome = await recovering.settle_room_history_recovery(
            old_recovery,
            exhausted_server=True,
            unreadable=False,
            attempted_policy_rank=2,
            expected_membership_epoch=stale_epoch,
        )

        assert outcome is HistoryRecoveryOutcome.SUPERSEDED
        assert newer_recovery is not None
        assert await alice.room_history_recovery(ROOM) == newer_recovery
        assert await bodies(alice, limit=len(events)) == ["$new-anchor"]
        assert not await alice.conversation_is_hydrated(room_id=ROOM, thread_id=None)


# How often a racer queued behind the held row is checked for.
_QUEUE_POLL_SECONDS = 0.01

# Racer connections parked on a heavyweight lock. `pg_stat_activity` is
# cluster-wide, so the count is scoped by the application name the two rival
# stores connect under, minted per fixture and shared by nothing else -- not
# the connection holding the row, not the one running this query, not another
# xdist worker. Scoping by database would work today -- `postgres_journal_url`
# gives each worker its own `mindroom_<worker_id>` and a master run its own
# container -- but it would read isolation off the fixture's topology rather
# than off the connections being counted. Should that topology ever narrow to
# one shared database, an unrelated waiter would inflate the count, the row
# would be released before both racers were behind it, and the late one would
# decline against an already-bound row: the test passing for the one reason it
# exists to rule out, and passing silently.
_QUEUED_RACERS = """
    SELECT count(*) FROM pg_stat_activity
    WHERE application_name = %s AND wait_event_type = 'Lock'
"""


@dataclass(frozen=True, slots=True)
class RivalStores:
    """Two stores over one PostgreSQL database, and the DSN that reaches it.

    Two stores rather than two coroutines, because a store serializes its own
    writes behind one connection and one lock. Anything sharing that has
    already been made to take turns, which is the opposite of the situation
    worth testing.
    """

    first: EventJournalStore
    second: EventJournalStore
    database_url: str
    # What both stores report as their `application_name`, and the only handle
    # that tells their connections apart from every other one on the server.
    racer_application_name: str


@pytest_asyncio.fixture
async def rival_stores(postgres_journal_url: str) -> AsyncGenerator[RivalStores]:
    """Open two independently connected stores onto one database.

    PostgreSQL only, and deliberately not part of the backend parity sweep.
    Two SQLite stores in one process are two queues onto the same serialized
    write, so racing them here would only prove something about the fixture.

    SQLite contention between independent processes needs a second interpreter,
    which the sibling subprocess tests spawn.

    Only the stores carry the application name. The connection that holds the
    row and the one that watches for waiters use the bare DSN, so neither can
    be mistaken for a racer it is supposed to be observing.
    """
    database_url = postgres_journal_schema_url(postgres_journal_url)
    application_name = f"mindroom-journal-race-{uuid.uuid4().hex}"
    racer_url = f"{database_url}&application_name={application_name}"
    first = EventJournalStore.open_postgres(racer_url)
    second = EventJournalStore.open_postgres(racer_url)
    try:
        yield RivalStores(
            first=first,
            second=second,
            database_url=database_url,
            racer_application_name=application_name,
        )
    finally:
        await first.close()
        await second.close()


@contextmanager
def _outbox_row_held(database_url: str, *, principal_id: str, turn_id: str) -> Iterator[None]:
    """Lock one outbox row from a third connection until the block exits.

    The hold point has to be the row rather than anything in Python, because
    the row is the one place both implementations of the write must pass
    through. A caller parked here has finished whatever reading it does and
    has not yet written, which is exactly the interleaving that decides who
    owns the acknowledgement -- and it is the same point whether the caller
    read first or is reading and writing in one statement.
    """
    import psycopg  # noqa: PLC0415 - psycopg ships in the optional postgres extra

    with psycopg.connect(database_url) as connection:
        held = connection.execute(
            "SELECT 1 FROM matrix_delivery_outbox WHERE principal_id = %s AND delivery_id = %s FOR UPDATE",
            (principal_id, turn_id),
        ).fetchone()
        assert held is not None, "there is no enqueued delivery to hold"
        try:
            yield
        finally:
            connection.rollback()


async def _await_queued_racers(database_url: str, *, application_name: str, expected: int) -> None:
    """Wait until ``expected`` of that application's connections are parked on a lock.

    A condition, not a delay. The row may only be released once every racer is
    behind it, because a racer that has not started yet would read the bound
    row and decline on its own -- which is the losing implementation passing
    for a reason that has nothing to do with what it does under contention.
    """
    await asyncio.to_thread(_watch_queued_racers, database_url, application_name, expected)


def _watch_queued_racers(database_url: str, application_name: str, expected: int) -> None:
    """Poll until enough racers are waiting, or say how many turned up."""
    import psycopg  # noqa: PLC0415 - psycopg ships in the optional postgres extra

    deadline = time.monotonic() + SETTLE_TIMEOUT_SECONDS
    with psycopg.connect(database_url, autocommit=True) as connection:
        while True:
            row = connection.execute(_QUEUED_RACERS, (application_name,)).fetchone()
            queued = 0 if row is None else int(row[0])
            if queued >= expected:
                return
            if time.monotonic() > deadline:
                msg = f"only {queued} of {expected} racers queued on the held outbox row"
                raise AssertionError(msg)
            time.sleep(_QUEUE_POLL_SECONDS)


def _watch_until_queued_or_finished(
    database_url: str,
    application_name: str,
    finished: threading.Event,
) -> None:
    """Block until the other writer is parked on a lock, or got past without one.

    Either answer is the interleaving this is opening a window for, which is
    why both end the wait. A writer that queued was ordered behind the row this
    transaction holds; a writer that finished was not ordered at all, and the
    caller resuming here is precisely the one whose rows then outlive it. The
    wait exists so neither outcome depends on which thread the scheduler
    happens to run first.
    """
    import psycopg  # noqa: PLC0415 - psycopg ships in the optional postgres extra

    deadline = time.monotonic() + SETTLE_TIMEOUT_SECONDS
    with psycopg.connect(database_url, autocommit=True) as connection:
        while not finished.is_set():
            row = connection.execute(_QUEUED_RACERS, (application_name,)).fetchone()
            if row is not None and int(row[0]) > 0:
                return
            if time.monotonic() > deadline:
                msg = "the second writer neither queued behind the first nor ran to completion"
                raise AssertionError(msg)
            time.sleep(_QUEUE_POLL_SECONDS)


class TestDeliveryRetirementAndEchoAreCrossProcessOrdered:
    """Retirement and projection share the room-membership row lock."""

    async def test_retirement_blocks_a_late_echo_until_the_tombstone_commits(
        self,
        rival_stores: RivalStores,
    ) -> None:
        """An echo queued behind retirement observes the tombstone and stays hidden."""
        principal_id = "agent@alice"
        first = rival_stores.first.principal(principal_id)
        second = rival_stores.second.principal(principal_id)
        await admit(first, "$target", sender="alice", content=text("Thinking..."), ts=1_000)
        assert (
            await first.enqueue_matrix_delivery(
                delivery_id="$turn",
                stage=DeliveryStage.FINAL,
                room_id=ROOM,
                thread_id=None,
                payload=edit("$target", "old answer"),
                edits_event_id="$target",
            )
            is not None
        )
        stored = await first.claim_matrix_delivery(delivery_id="$turn", stage=DeliveryStage.FINAL)
        assert stored is not None
        retirement_claimed = threading.Event()
        release_retirement = threading.Event()

        def pause_after_claim() -> None:
            retirement_claimed.set()
            assert release_retirement.wait(SETTLE_TIMEOUT_SECONDS), "retirement was never released"

        retiring = EventJournalStore(
            backend=_PausingBackend(
                rival_stores.first.backend,
                pause_after_claim,
                statement_matches=lambda sql: "INSERT INTO room_membership" in sql,
            ),
            approval_signals=rival_stores.first.approval_signals,
        ).principal(principal_id)
        retirement = asyncio.create_task(
            retiring.retire_matrix_delivery(
                delivery_id="$turn",
                stage=DeliveryStage.FINAL,
                room_id=ROOM,
                membership_epoch=0,
            ),
        )
        await asyncio.to_thread(retirement_claimed.wait, SETTLE_TIMEOUT_SECONDS)
        assert retirement_claimed.is_set(), "retirement never claimed the membership row"

        inbound, projected = message(
            "$physical-edit",
            sender="alice",
            content=stored.payload,
            event_class=EventClass.CONTEXT_ONLY,
            ts=2_000,
        )
        echo = asyncio.create_task(second.admit(inbound, projected))
        try:
            await _await_queued_racers(
                rival_stores.database_url,
                application_name=rival_stores.racer_application_name,
                expected=1,
            )
            assert not echo.done()
            release_retirement.set()
            retired, accepted = await asyncio.gather(retirement, echo)
        finally:
            release_retirement.set()
            await asyncio.gather(retirement, echo, return_exceptions=True)

        assert retired is None
        assert accepted is AdmissionResult.ADMITTED
        assert await bodies(first) == []


class TestInteractiveActivationAndDepartureAreCrossProcessOrdered:
    """Prompt activation and departure share one PostgreSQL membership-row lock."""

    async def test_departure_waits_for_a_current_turn_registration(
        self,
        rival_stores: RivalStores,
    ) -> None:
        """An activation that wins the row claim is subsequently removed by the fence."""
        principal_id = "agent@alice"
        first = rival_stores.first.principal(principal_id)
        second = rival_stores.second.principal(principal_id)
        await admit_room_membership(first, ROOM, "join")
        await admit(first, "$turn")
        registration_claimed = threading.Event()
        release_registration = threading.Event()

        def pause_after_claim() -> None:
            registration_claimed.set()
            assert release_registration.wait(SETTLE_TIMEOUT_SECONDS), "the registration was never released"

        registering = EventJournalStore(
            backend=_PausingBackend(
                rival_stores.first.backend,
                pause_after_claim,
                statement_matches=lambda sql: "INSERT INTO room_membership" in sql,
            ),
            approval_signals=rival_stores.first.approval_signals,
        ).principal(principal_id)
        inbound, projected = message(
            "$question",
            sender="alice",
            thread_id="$thread",
            content=interactive_prompt("Choose", "one", source_event_id="$turn"),
        )
        registration = asyncio.create_task(registering.admit(inbound, projected))
        try:
            await asyncio.to_thread(registration_claimed.wait, SETTLE_TIMEOUT_SECONDS)
            assert registration_claimed.is_set(), "the registration never claimed the membership row"

            departure = asyncio.create_task(
                admit_room_membership(second, ROOM, "leave", source=DepartureSource.REPORTED),
            )
            await _await_queued_racers(
                rival_stores.database_url,
                application_name=rival_stores.racer_application_name,
                expected=1,
            )
            assert not departure.done()

            release_registration.set()
            accepted, _ = await asyncio.gather(registration, departure)
        finally:
            release_registration.set()
            await asyncio.gather(registration, return_exceptions=True)

        assert accepted is AdmissionResult.ADMITTED
        assert await _interactive_question_rows(rival_stores.first) == []


class TestAFenceCannotBeSteppedOverByAConcurrentWalk:
    """What a hydrating writer and a fencing writer do to one PostgreSQL database.

    PostgreSQL only, for the reason the acknowledgement race is: SQLite holds a
    write lock across the whole transaction, so a second store over the same
    file is a second queue onto the same serialized write and there is no
    interleaving left to produce.
    """

    async def test_a_walk_that_read_the_epoch_first_cannot_outlive_the_fence(
        self,
        rival_stores: RivalStores,
    ) -> None:
        """A hydration's epoch decision has to be a claim, not an observation.

        `test_hydration_racing_a_rejoin_installs_nothing` proves the other half
        of this rule and cannot reach this one: by the time it installs, the
        fence has already committed, so the epoch it reads is the new one and
        any implementation declines. This half is what happens when the fence
        has not committed yet.

        Independent writer connections must preserve the epoch boundary even
        without a process-local lock. Under ``READ COMMITTED``, a plain ``SELECT`` saw the
        membership it expected, the fence then deleted every row committed at
        that instant, and the walk's rows landed behind it -- a conversation
        from a membership the bot has left, projected under an epoch no reader
        of `visible_messages` filters on, and served into every prompt from then
        on. Nothing takes them back out: the walk that runs under the new
        membership projects over them with `ON CONFLICT DO NOTHING`, so the two
        memberships end up merged into one conversation.

        Modelled with two stores over one database rather than two operating
        system processes: what makes the race possible is two writer connections
        with no lock between them, which is exactly what two stores are. The
        window is opened by pausing the walk after its first statement -- the
        real transaction, the real SQL, only held open -- and the fence is a
        real membership batch admission on the second store.

        The walk commits its chunk and its final marker in separate
        transactions, and the marker waits for the fence to commit. Otherwise
        the queued fence and the marker's own claim race for the row the chunk
        releases, and a marker that wins publishes first and is erased by the
        fence after it: a correct ordering, but not the one under test.
        """
        principal_id = "agent@alice"
        reader = rival_stores.first.principal(principal_id)
        fencing = rival_stores.second.principal(principal_id)
        await admit_room_membership(reader, ROOM, "join")
        inside_the_walk = threading.Event()
        fence_finished = threading.Event()

        def hold_the_walk_open() -> None:
            inside_the_walk.set()
            _watch_until_queued_or_finished(
                rival_stores.database_url,
                rival_stores.racer_application_name,
                fence_finished,
            )

        async def after_the_fence() -> None:
            committed = await asyncio.to_thread(fence_finished.wait, SETTLE_TIMEOUT_SECONDS)
            assert committed, "the fence never committed"

        hydrating = EventJournalStore(
            backend=_WritesAfterTheFirstWait(
                _PausingBackend(rival_stores.first.backend, hold_the_walk_open),
                after_the_fence,
            ),
            approval_signals=rival_stores.first.approval_signals,
        ).principal(principal_id)
        epoch = await reader.membership_epoch(ROOM)

        walk = asyncio.create_task(
            hydrating.install_hydrated_conversation(
                room_id=ROOM,
                thread_id=None,
                events=(projection("$resurrected"),),
                complete=True,
                expected_membership_epoch=epoch,
            ),
        )
        await asyncio.to_thread(inside_the_walk.wait, SETTLE_TIMEOUT_SECONDS)
        assert inside_the_walk.is_set(), "the walk never reached its epoch decision"
        fence = asyncio.create_task(admit_room_membership(fencing, ROOM, "leave", source=DepartureSource.REPORTED))
        fence.add_done_callback(lambda _: fence_finished.set())
        installed, outcome = await asyncio.gather(walk, fence)

        assert not installed, "the final publication trusted the epoch the fence superseded"
        assert outcome == 1
        assert outcome == epoch + 1
        assert await bodies(reader) == [], "the walk's messages survived the departure that was supposed to erase them"
        assert not await reader.conversation_is_hydrated(room_id=ROOM, thread_id=None)


class TestRecoveryFinalizesOnlyItsExactObligation:
    """The final recovery commit cannot consume a later process's obligation."""

    async def test_replaced_recovery_is_locked_and_refused_before_publication(
        self,
        rival_stores: RivalStores,
    ) -> None:
        """A new gap waits behind the exact recovery claim and survives settlement."""
        principal_id = "agent@alice"
        reader = rival_stores.first.principal(principal_id)
        old_recovery = await record_room_history_recovery(reader, ROOM)
        assert old_recovery is not None
        inside_final = threading.Event()
        release_final = threading.Event()

        def pause_after_recovery_claim() -> None:
            inside_final.set()
            assert release_final.wait(SETTLE_TIMEOUT_SECONDS), "the recovery transaction was never released"

        recovering = EventJournalStore(
            backend=_PausingBackend(
                rival_stores.first.backend,
                pause_after_recovery_claim,
                statement_matches=lambda sql: "UPDATE room_history_recovery SET state = state" in sql,
            ),
            approval_signals=rival_stores.first.approval_signals,
        ).principal(principal_id)
        settlement = asyncio.create_task(
            recovering.settle_room_history_recovery(
                old_recovery,
                exhausted_server=True,
                unreadable=False,
                attempted_policy_rank=2,
                expected_membership_epoch=await reader.membership_epoch(ROOM),
            ),
        )
        await asyncio.to_thread(inside_final.wait, SETTLE_TIMEOUT_SECONDS)
        assert inside_final.is_set(), "the repayment never claimed its exact recovery row"
        replacement = asyncio.create_task(
            record_room_history_recovery(rival_stores.second.principal(principal_id), ROOM),
        )
        try:
            await _await_queued_racers(
                rival_stores.database_url,
                application_name=rival_stores.racer_application_name,
                expected=1,
            )
        finally:
            release_final.set()

        outcome, newer_recovery = await asyncio.gather(settlement, replacement)

        assert outcome is HistoryRecoveryOutcome.REPAIRED
        assert newer_recovery is not None
        assert newer_recovery.revision == old_recovery.revision + 1
        assert await reader.room_history_recovery(ROOM) == newer_recovery
        assert not await reader.conversation_is_hydrated(room_id=ROOM, thread_id=None)


class TestOutbox:
    """Delivery survives a crash at every point around the network call."""

    async def test_a_losing_acknowledgement_writes_neither_the_row_nor_the_turn(
        self,
        journal_store: EventJournalStore,
    ) -> None:
        """First-writer-wins covers the turn the acknowledgement completes beside the row.

        The acknowledgement is the proof of which event is visible, and the
        bound turn is completed from that same proof. If a second caller loses
        the row but still writes its answer, the outbox names one event and the
        turn another. Against a real store on both backends, because the guard
        is a property of the SQL statement.
        """
        alice = journal_store.principal("agent@alice")
        turn = await journal_store.backend.write(
            lambda tx: turn_rows.record_pending_turn(
                tx,
                "agent",
                TurnRecord.create(["$source"], completed=False),
                room_id=ROOM,
            ),
        )
        assert isinstance(turn, turn_rows.PendingTurn)
        await alice.enqueue_final_answer(
            delivery_id="$source",
            room_id=ROOM,
            thread_id=None,
            payload=text("answer"),
            turn_key=turn.record.turn_key,
        )

        for event_id in ("$first", "$second"):
            await alice.acknowledge_matrix_delivery(
                delivery_id="$source",
                stage=DeliveryStage.FINAL,
                event_id=event_id,
                delivered_projections=(),
                terminal_response_event_id=event_id,
            )

        stored = await alice.load_matrix_delivery(delivery_id="$source", stage=DeliveryStage.FINAL)
        assert stored is not None
        assert stored.acknowledged_event_id == "$first", "the row was rebound by a losing caller"
        answered = await journal_store.backend.read(lambda tx: turn_rows.get_turn_record(tx, "agent", "$source"))
        assert answered is not None
        assert answered.completed
        assert answered.response_event_id == "$first", "the losing caller rewrote the answer beside the row"

    async def test_two_connections_that_both_find_the_row_unbound_produce_one_winner(
        self,
        rival_stores: RivalStores,
    ) -> None:
        """Ownership of the acknowledgement has to come from the write itself.

        Two connections against one PostgreSQL database can both observe an
        unbound row, and an implementation that reads the column and then
        updates it hands each of them a win: the outbox keeps whichever event
        landed last, while the caller that committed first goes on reporting its
        own, and the turn ends up naming an event the outbox does not. Both
        racers are parked on the row before either may write, so the
        interleaving is produced rather than hoped for.
        """
        principal_id = "agent@alice"
        first = rival_stores.first.principal(principal_id)
        second = rival_stores.second.principal(principal_id)
        turn = await rival_stores.first.backend.write(
            lambda tx: turn_rows.record_pending_turn(
                tx,
                "agent",
                TurnRecord.create(["turn-1"], completed=False),
                room_id=ROOM,
            ),
        )
        assert isinstance(turn, turn_rows.PendingTurn)
        await first.enqueue_final_answer(
            delivery_id="turn-1",
            room_id=ROOM,
            thread_id=None,
            payload=text("answer"),
            turn_key=turn.record.turn_key,
        )

        async def acknowledge(store: PrincipalStore, event_id: str) -> DeliveryAcknowledgement:
            return await store.acknowledge_matrix_delivery(
                delivery_id="turn-1",
                stage=DeliveryStage.FINAL,
                event_id=event_id,
                delivered_projections=(),
                terminal_response_event_id=event_id,
            )

        with _outbox_row_held(rival_stores.database_url, principal_id=principal_id, turn_id="turn-1"):
            racers = [
                asyncio.create_task(acknowledge(first, "$first")),
                asyncio.create_task(acknowledge(second, "$second")),
            ]
            await _await_queued_racers(
                rival_stores.database_url,
                application_name=rival_stores.racer_application_name,
                expected=len(racers),
            )
        reported = await asyncio.gather(*racers)

        stored = await first.load_matrix_delivery(delivery_id="turn-1", stage=DeliveryStage.FINAL)
        assert stored is not None
        winner = stored.acknowledged_event_id
        assert winner in {"$first", "$second"}, "the row names an event neither caller sent"
        assert [acknowledged.settled_event_id for acknowledged in reported] == [winner, winner], (
            "a caller reported an event it did not bind the row to"
        )
        answered = await rival_stores.first.backend.read(lambda tx: turn_rows.get_turn_record(tx, "agent", "turn-1"))
        assert answered is not None
        assert answered.response_event_id == winner, "the turn names an event the outbox row does not"

    async def test_the_transaction_id_is_derived_not_random(self) -> None:
        """The transaction id is derived not random."""
        first = delivery_transaction_id("agent@alice", "turn-1", "final")
        second = delivery_transaction_id("agent@alice", "turn-1", "final")
        other_stage = delivery_transaction_id("agent@alice", "turn-1", "initial")

        assert first == second
        assert first != other_stage

    async def test_enqueue_returns_the_same_transaction_across_restarts(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Enqueue returns the same transaction across restarts."""
        first = await alice.enqueue_matrix_delivery(
            delivery_id="turn-1",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("answer"),
        )
        second = await alice.enqueue_matrix_delivery(
            delivery_id="turn-1",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("answer"),
        )

        assert first == second

    async def test_an_unattempted_delivery_can_still_change(self, alice: PrincipalStore) -> None:
        """An unattempted delivery can still change."""
        await alice.enqueue_matrix_delivery(
            delivery_id="turn-1",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("draft"),
        )
        await alice.enqueue_matrix_delivery(
            delivery_id="turn-1",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("final"),
        )

        claimed = await alice.claim_matrix_delivery(delivery_id="turn-1", stage=DeliveryStage.FINAL)
        assert claimed is not None
        assert claimed.payload["body"] == "final"

    async def test_an_unattempted_delivery_replaces_its_local_result(self, alice: PrincipalStore) -> None:
        """Wire content and its local semantic result change atomically before claim."""
        await alice.enqueue_matrix_delivery(
            delivery_id="turn-1",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("draft preview"),
            result={"body": "draft full result"},
        )
        await alice.enqueue_matrix_delivery(
            delivery_id="turn-1",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("final preview"),
            result={"body": "final full result"},
        )

        claimed = await alice.claim_matrix_delivery(delivery_id="turn-1", stage=DeliveryStage.FINAL)

        assert claimed is not None
        assert claimed.payload["body"] == "final preview"
        assert claimed.result == {"body": "final full result"}

    async def test_claiming_freezes_the_payload(self, alice: PrincipalStore) -> None:
        """Claiming freezes the payload and its live delivery state.

        The case this closes: Matrix accepted the old text, and the regenerated
        text could never become visible under the same transaction ID.
        """
        await alice.enqueue_matrix_delivery(
            delivery_id="turn-1",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("sent"),
        )
        await alice.claim_matrix_delivery(delivery_id="turn-1", stage=DeliveryStage.FINAL)

        await alice.enqueue_matrix_delivery(
            delivery_id="turn-1",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("regenerated"),
        )

        stored = await alice.load_matrix_delivery(delivery_id="turn-1", stage=DeliveryStage.FINAL)
        assert stored is not None
        assert stored.payload["body"] == "sent"
        assert not stored.permanently_failed

    async def test_claiming_freezes_the_local_result_with_the_payload(self, alice: PrincipalStore) -> None:
        """A regenerated turn cannot pair old wire bytes with new recovery facts."""
        await alice.enqueue_matrix_delivery(
            delivery_id="turn-1",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("sent preview"),
            result={"body": "sent full result"},
        )
        await alice.claim_matrix_delivery(delivery_id="turn-1", stage=DeliveryStage.FINAL)

        await alice.enqueue_matrix_delivery(
            delivery_id="turn-1",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("regenerated preview"),
            result={"body": "regenerated full result"},
        )

        stored = await alice.load_matrix_delivery(delivery_id="turn-1", stage=DeliveryStage.FINAL)
        assert stored is not None
        assert stored.payload["body"] == "sent preview"
        assert stored.result == {"body": "sent full result"}

    async def test_reclaiming_sends_the_identical_delivery(self, alice: PrincipalStore) -> None:
        """The payload and the transaction ID are the reason claiming exists, so a second claim reproduces them exactly."""
        await alice.enqueue_matrix_delivery(
            delivery_id="turn-1",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("sent"),
        )
        first = await alice.claim_matrix_delivery(
            delivery_id="turn-1",
            stage=DeliveryStage.FINAL,
        )
        second = await alice.claim_matrix_delivery(
            delivery_id="turn-1",
            stage=DeliveryStage.FINAL,
        )
        assert first is not None
        assert second is not None

        assert first == second
        assert first.attempted

    async def test_unacknowledged_matrix_deliveries_are_replayable(self, alice: PrincipalStore) -> None:
        """Unacknowledged deliveries are replayable."""
        await alice.enqueue_matrix_delivery(
            delivery_id="turn-1",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("sent"),
        )
        await alice.claim_matrix_delivery(delivery_id="turn-1", stage=DeliveryStage.FINAL)

        assert [d.delivery_id for d in await alice.unacknowledged_matrix_deliveries()] == ["turn-1"]

        await alice.acknowledge_matrix_delivery(
            delivery_id="turn-1",
            stage=DeliveryStage.FINAL,
            event_id="$sent",
            delivered_projections=(),
        )

        assert await alice.unacknowledged_matrix_deliveries() == ()

    async def test_permanently_failed_matrix_delivery_is_not_replayable(self, alice: PrincipalStore) -> None:
        """A deterministic refusal remains inspectable without becoming recovery work."""
        await alice.enqueue_matrix_delivery(
            delivery_id="turn-1",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("sent"),
        )
        await alice.claim_matrix_delivery(delivery_id="turn-1", stage=DeliveryStage.FINAL)

        failure = await alice.record_permanent_matrix_delivery_failure(
            delivery_id="turn-1",
            stage=DeliveryStage.FINAL,
            reason="matrix event exceeds the hard size limit",
        )

        stored = await alice.load_matrix_delivery(delivery_id="turn-1", stage=DeliveryStage.FINAL)
        assert failure.acknowledged_event_id is None
        assert stored is not None
        assert stored.permanent_failure_reason == "matrix event exceeds the hard size limit"
        assert await alice.unacknowledged_matrix_deliveries() == ()
        assert await alice.claim_matrix_delivery(delivery_id="turn-1", stage=DeliveryStage.FINAL) is None

    async def test_refusing_an_unattempted_final_answer_keeps_its_sources_settled(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A final answer refused before any attempt stays refused, and its turn is not replayed."""
        await admit(alice, "$turn")

        enqueued = await alice.enqueue_final_answer(
            delivery_id="$turn",
            room_id=ROOM,
            thread_id=None,
            payload=text("unrepresentable"),
            turn_key=None,
        )
        assert enqueued is not None
        assert enqueued.settled_event_ids == ("$turn",)
        assert not await alice.is_pending("$turn")

        await alice.record_permanent_matrix_delivery_failure(
            delivery_id="$turn",
            stage=DeliveryStage.FINAL,
            reason="matrix event exceeds the hard size limit",
        )

        stored = await alice.load_matrix_delivery(delivery_id="$turn", stage=DeliveryStage.FINAL)
        assert stored is not None
        assert stored.permanent_failure_reason == "matrix event exceeds the hard size limit"
        assert not stored.attempted
        assert not await alice.is_pending("$turn")
        assert await alice.unacknowledged_matrix_deliveries() == ()
        assert await alice.claim_matrix_delivery(delivery_id="$turn", stage=DeliveryStage.FINAL) is None

        await alice.enqueue_matrix_delivery(
            delivery_id="$turn",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("regenerated"),
        )

        retained = await alice.load_matrix_delivery(delivery_id="$turn", stage=DeliveryStage.FINAL)
        assert retained is not None
        assert retained.payload["body"] == "unrepresentable"
        assert retained.permanent_failure_reason == "matrix event exceeds the hard size limit"

    async def test_permanently_failed_initial_does_not_block_standalone_final(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A refused placeholder cannot strand a final that does not need it."""
        await alice.enqueue_matrix_delivery(
            delivery_id="turn-1",
            stage=DeliveryStage.INITIAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("Thinking..."),
        )
        await alice.claim_matrix_delivery(delivery_id="turn-1", stage=DeliveryStage.INITIAL)
        await alice.record_permanent_matrix_delivery_failure(
            delivery_id="turn-1",
            stage=DeliveryStage.INITIAL,
            reason="matrix event exceeds the hard size limit",
        )
        await alice.enqueue_matrix_delivery(
            delivery_id="turn-1",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("finished"),
        )

        final = await alice.claim_matrix_delivery(delivery_id="turn-1", stage=DeliveryStage.FINAL)

        assert final is not None
        assert final.edits_event_id is None

    async def test_acknowledgement_supersedes_a_concurrent_permanent_failure(self, alice: PrincipalStore) -> None:
        """A visible event is stronger evidence than a racing refusal."""
        await alice.enqueue_matrix_delivery(
            delivery_id="turn-1",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("sent"),
        )
        await alice.claim_matrix_delivery(delivery_id="turn-1", stage=DeliveryStage.FINAL)
        await alice.record_permanent_matrix_delivery_failure(
            delivery_id="turn-1",
            stage=DeliveryStage.FINAL,
            reason="matrix event exceeds the hard size limit",
        )

        await alice.acknowledge_matrix_delivery(
            delivery_id="turn-1",
            stage=DeliveryStage.FINAL,
            event_id="$sent",
            delivered_projections=(),
        )

        stored = await alice.load_matrix_delivery(delivery_id="turn-1", stage=DeliveryStage.FINAL)
        assert stored is not None
        assert stored.acknowledged_event_id == "$sent"
        assert stored.permanent_failure_reason is None

    async def test_acknowledgement_keeps_the_first_event_id(self, alice: PrincipalStore) -> None:
        """Acknowledgement keeps the first event id."""
        await alice.enqueue_matrix_delivery(
            delivery_id="turn-1",
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id=None,
            payload=text("sent"),
        )
        await alice.claim_matrix_delivery(delivery_id="turn-1", stage=DeliveryStage.FINAL)
        await alice.acknowledge_matrix_delivery(
            delivery_id="turn-1",
            stage=DeliveryStage.FINAL,
            event_id="$first",
            delivered_projections=(),
        )
        await alice.acknowledge_matrix_delivery(
            delivery_id="turn-1",
            stage=DeliveryStage.FINAL,
            event_id="$second",
            delivered_projections=(),
        )

        stored = await alice.load_matrix_delivery(delivery_id="turn-1", stage=DeliveryStage.FINAL)
        assert stored is not None
        assert stored.acknowledged_event_id == "$first"


# The two messages of the coalesced turn the approval tests pause, and the name of its reply's rows, its answer's included.
_RUN_SOURCES = ResponseSources(("$source-1", "$source-2"), ("$source-1", "$source-2"))
_RUN_DELIVERY = _RUN_SOURCES.delivery_id


class TestApprovalContinuations:
    """A paused run remains owned by its original journal sources."""

    @pytest.mark.parametrize("final_written", [False, True], ids=["paused", "settling"])
    async def test_approval_held_schedule_is_pending(
        self,
        journal_store: EventJournalStore,
        final_written: bool,
    ) -> None:
        """A coalesced schedule counts until the approval no longer owns its sources."""
        principal_id = "agent@shared"
        store = journal_store.principal(principal_id)
        await admit(store, "$source-1")
        await admit(
            store,
            "$source-2",
            sender=BOB,
            content={
                SOURCE_KIND_KEY: SCHEDULED_SOURCE_KIND,
                SCHEDULED_TASK_ID_KEY: "daily",
            },
        )
        overlap = partial(
            journal_store.has_pending_scheduled_task,
            room_id=ROOM,
            task_id="daily",
            principal_ids=(principal_id,),
            owner_sender=BOB,
        )
        if not final_written:
            await paused_for_approval(store, replace(self.continuation(state="waiting"), runtime_generation="current"))
            assert not await store.pending(limit=10, runtime_generation="current")
            assert await overlap()
        else:
            resumed = await paused_for_approval(
                store,
                replace(self.continuation(), state="claimed", runtime_generation="current"),
            )
            assert resumed is not None
            assert resumed.claim_span_id is not None
            span = await store.replies.span(resumed.claim_span_id)
            assert span is not None
            await _finish_schedule_reply(store, span)
            assert await store.is_pending("$source-2")
            assert await overlap()
            assert await store.approvals.finish_approval_continuation(resumed.approval_id) is not None
            assert not await overlap()

    async def test_every_continuation_fact_round_trips_with_the_previous_wire_format(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Cover every fact and pin the preceding writer's context_json, including nested records."""
        await self.admit_sources(alice)
        base = self.continuation()
        original = replace(
            base,
            generation=2,
            entity_kind="team",
            show_tool_calls=False,
            origin=replace(base.origin, _human_authored=True, restrictions=TurnRestrictions(no_tools=True)),
            runtime_model_name="large",
            budget_fallback_from="small",
            routing_metadata={"route": ["large"]},
            team_member_names=("helper",),
            team_member_model_names=(("helper", "large"),),
            team_mode="coordinate",
            attachment_ids=("att_input",),
            runtime_attachment_ids=("att_output",),
            memory_exposures=(("plugin:notes", "token"),),
            memory_destination="plugin:notes",
            mentioned_agents=("helper",),
            hook_source="message",
            message_received_depth=1,
            dispatch_policy_source_kind="message",
            correlation_id="correlation",
            reply_to_event_id="$original",
            history_scope=HistoryScope(kind="team", scope_id="agent"),
            scheduled_history_budget=ScheduledHistoryBudget(limit=3, source_event_id="$source-2"),
            silent_schedule={"name": "morning"},
            participation_turn=True,
            memory_prompt="remember this",
            memory_thread_history=(ApprovalMemoryTurn(sender="Alice", body="Draft."),),
            thread_summary_message_count_hint=4,
            cli_call={"arguments": {"items": ["notes"]}},
            continuation_count=2,
        )
        paused = await paused_for_approval(alice, original)
        assert paused is not None
        assert paused.span_id is not None
        # Seed an already decided generation alongside the generation that just paused.
        earlier = (replace(base.calls[0], tool_call_id="earlier"),)
        await alice._backend.write(
            lambda transaction: approval_calls.insert_reply_generation(
                transaction,
                alice.principal_id,
                approval_id=original.approval_id,
                generation=1,
                calls=earlier,
            ),
        )
        claimed = await claim_continuation(alice, original.approval_id, runtime_generation="runtime-live")
        assert claimed is not None
        assert claimed.claim_span_id is not None
        expected = replace(
            original,
            earlier_calls=earlier,
            state="claimed",
            runtime_generation="runtime-live",
            span_id=paused.span_id,
            claim_span_id=claimed.claim_span_id,
        )
        assert asdict(claimed) == asdict(expected)
        failure = ApprovalFailure(ApprovalFailureKind.ERROR, "The model ended.")
        assert (
            await alice.approvals.request_approval_failure(
                claimed.approval_id,
                failure,
                expected_state="claimed",
                expected_generation=2,
                expected_runtime_generation="runtime-live",
            )
            is not None
        )
        loaded = await alice.approvals.approval_continuation(claimed.approval_id)
        assert loaded is not None
        assert asdict(loaded) == asdict(replace(expected, state="failing", failure=failure, runtime_generation=None))
        for fact in fields(ApprovalContinuation):
            default = fact.default_factory() if fact.default_factory is not MISSING else fact.default
            value = failure if fact.name == "failure" else getattr(expected, fact.name)
            assert value is not None, fact.name
            assert value != default, fact.name

        assert await self.stored_context(alice) == {
            "attachment_ids": ["att_input"],
            "budget_fallback_from": "small",
            "cli_call": {"arguments": {"items": ["notes"]}},
            "continuation_count": 2,
            "correlation_id": "correlation",
            "dispatch_policy_source_kind": "message",
            "entity_kind": "team",
            "execution_identity": {
                "channel": "matrix",
                "agent_name": "agent",
                "requester_id": ALICE,
                "room_id": ROOM,
                "thread_id": "$thread",
                "resolved_thread_id": "$thread",
                "session_id": "session-1",
                "tenant_id": None,
                "account_id": None,
                "transport_agent_name": None,
            },
            "history_scope": {"kind": "team", "scope_id": "agent"},
            "hook_source": "message",
            "memory_destination": "plugin:notes",
            "memory_exposures": [["plugin:notes", "token"]],
            "memory_prompt": "remember this",
            "memory_thread_history": [{"sender": "Alice", "body": "Draft."}],
            "mentioned_agents": ["helper"],
            "message_received_depth": 1,
            "origin": {
                "transport_sender_id": ALICE,
                "requester_id": ALICE,
                "sender_entity_name": None,
                "requester_entity_name": None,
                "sender_kind": "user",
                "requester_kind": "user",
                "intent": "user_message",
                "source_kind": "message",
                "trust": "external",
                "acts_for_requester": False,
                "automation_origin": None,
                "silent": False,
                "restrictions": {"denied": [], "no_tools": True},
                "direct_human_authored": True,
            },
            "participation_turn": True,
            "reply_to_event_id": "$original",
            "request_body": "run it",
            "requester_id": ALICE,
            "routing_metadata": {"route": ["large"]},
            "run_id": "run-1",
            "runtime_attachment_ids": ["att_output"],
            "runtime_model_name": "large",
            "scheduled_history_budget": {"limit": 3, "source_event_id": "$source-2"},
            "session_id": "session-1",
            "silent_schedule": {"name": "morning"},
            "team_member_names": ["helper"],
            "team_member_model_names": [["helper", "large"]],
            "team_mode": "coordinate",
            "thread_summary_message_count_hint": 4,
            "turn_id": "turn-paused",
        }

    @pytest.mark.parametrize("next_count", [None, 3])
    async def test_continuation_count_survives_reopen_and_advance(
        self,
        journal_database: Callable[[], EventJournalStore],
        next_count: int | None,
    ) -> None:
        """Approval checkpoints retain the budget already spent by the logical response."""
        first = journal_database().principal("agent@alice")
        await self.admit_sources(first)
        original = self.continuation()
        continuation = replace(
            original,
            continuation_count=2,
            calls=tuple(replace(call, toolkit_name="shell") for call in original.calls),
        )
        await paused_for_approval(first, continuation)
        reopened = journal_database().principal("agent@alice")
        loaded = await reopened.approvals.approval_continuation("approval-1")
        assert loaded is not None
        assert loaded.continuation_count == 2
        assert loaded.state == "ready", loaded.failure
        claimed = await claim_continuation(reopened, "approval-1", runtime_generation="runtime-a")
        assert claimed is not None
        advanced = await advance_continuation(
            reopened,
            "approval-1",
            claimant_generation=claimed.generation,
            run_id="run-next",
            session_id=claimed.session_id,
            calls=claimed.calls,
            **({"continuation_count": next_count} if next_count is not None else {}),
        )
        assert advanced is not None
        assert advanced.continuation_count == (3 if next_count is not None else 2)
        saved = await journal_database().principal("agent@alice").approvals.approval_continuation("approval-1")
        assert saved is not None
        assert saved.continuation_count == advanced.continuation_count

    async def test_memory_exposures_survive_reopen_and_chained_pause(
        self,
        journal_database: Callable[[], EventJournalStore],
    ) -> None:
        """Each pause replaces the complete prefix; an earlier span can never rewrite the next pause."""
        alice = journal_database().principal("agent@alice")
        await self.admit_sources(alice)
        recall = ("plugin:notes", "recall")
        read = ("plugin:notes", "read")
        await paused_for_approval(alice, replace(self.continuation(), memory_exposures=(recall,)))
        assert (await self.stored_context(alice))["memory_exposures"] == [["plugin:notes", "recall"]]
        reopened = journal_database().principal("agent@alice")
        claimed = await claim_continuation(reopened, "approval-1", runtime_generation="runtime-a")
        assert claimed is not None
        assert claimed.memory_exposures == (recall,)
        checkpoint = reopened.approvals.checkpoint_memory_exposures
        assert not await checkpoint(replace(claimed, claim_span_id="other"), (read,), "plugin:notes")
        assert not await checkpoint(replace(claimed, generation=claimed.generation + 1), (read,), "plugin:notes")
        bob = journal_database().principal("agent@bob")
        assert not await bob.approvals.checkpoint_memory_exposures(claimed, (read,), "plugin:notes")
        advanced = await advance_continuation(
            reopened,
            "approval-1",
            claimant_generation=claimed.generation,
            run_id="run-next",
            session_id=claimed.session_id,
            calls=claimed.calls,
            memory_exposures=(recall, read, read),
        )
        assert advanced is not None
        assert not await checkpoint(claimed, (read,), "plugin:notes")
        saved = await journal_database().principal("agent@alice").approvals.approval_continuation("approval-1")
        assert saved is not None
        assert saved.memory_exposures == (recall, read, read)

    async def test_legacy_continuation_has_no_memory_exposures(self, alice: PrincipalStore) -> None:
        """No references are inferred from a legacy row's prompt or tool calls."""
        await self.admit_sources(alice)
        await paused_for_approval(alice, self.continuation())
        context = await self.stored_context(alice)
        context.pop("memory_exposures", None)
        context.pop("memory_destination", None)
        await self.store_context(alice, context)
        loaded = await alice.approvals.approval_continuation("approval-1")
        assert loaded is not None
        assert loaded.memory_exposures == ()
        assert loaded.memory_destination is None

    async def test_runtime_attachment_ids_survive_reopen_and_chained_pause(
        self,
        journal_database: Callable[[], EventJournalStore],
    ) -> None:
        """The journal restores turn-scoped IDs separately and retains them in order on the next pause."""
        alice = journal_database().principal("agent@alice")
        await self.admit_sources(alice)
        initial = replace(
            self.continuation(),
            attachment_ids=("att_input",),
            runtime_attachment_ids=("att_first", "att_second"),
        )
        await paused_for_approval(alice, initial)
        reopened = journal_database().principal("agent@alice")
        claimed = await claim_continuation(reopened, "approval-1", runtime_generation="runtime-a")
        assert claimed is not None
        assert claimed.attachment_ids == initial.attachment_ids
        assert claimed.runtime_attachment_ids == initial.runtime_attachment_ids
        await advance_continuation(
            reopened,
            "approval-1",
            claimant_generation=claimed.generation,
            run_id="run-next",
            session_id=claimed.session_id,
            calls=claimed.calls,
            runtime_attachment_ids=("att_second", "att_third", "att_first"),
        )
        saved = await journal_database().principal("agent@alice").approvals.approval_continuation("approval-1")
        assert saved is not None
        assert saved.attachment_ids == ("att_input",)
        assert saved.runtime_attachment_ids == ("att_first", "att_second", "att_third")

    async def test_legacy_continuation_has_no_runtime_attachments(self, alice: PrincipalStore) -> None:
        """An older paused row still loads with its incoming attachments and no runtime grants."""
        await self.admit_sources(alice)
        await paused_for_approval(alice, replace(self.continuation(), attachment_ids=("att_input",)))
        context = await self.stored_context(alice)
        del context["runtime_attachment_ids"]
        await self.store_context(alice, context)
        loaded = await alice.approvals.approval_continuation("approval-1")
        assert loaded is not None
        assert loaded.attachment_ids == ("att_input",)
        assert loaded.runtime_attachment_ids == ()

    async def test_legacy_delegation_bindings_are_ignored(self, alice: PrincipalStore) -> None:
        """Old approval context keys must not change how ordinary continuations load."""
        await self.admit_sources(alice)
        await paused_for_approval(alice, self.continuation())
        expected = await alice.approvals.approval_continuation("approval-1")
        assert expected is not None
        context = await self.stored_context(alice)
        context["delegation_storage_bindings"] = {"helper": {"route": ["local"]}}
        await self.store_context(alice, context)
        assert await alice.approvals.approval_continuation("approval-1") == expected

    @staticmethod
    async def stored_context(store: PrincipalStore) -> dict[str, Any]:
        """Return the context continuation ``approval-1`` stores beside its routing facts."""
        row = await store._backend.read(
            lambda transaction: transaction.fetchone(
                "SELECT context_json FROM approval_continuations WHERE approval_id = ?",
                ("approval-1",),
            ),
        )
        assert row is not None
        return json.loads(str(row["context_json"]))

    @staticmethod
    async def store_context(store: PrincipalStore, context: dict[str, Any]) -> None:
        """Replace the context continuation ``approval-1`` stores, as an earlier release could have written it."""
        await store._backend.write(
            lambda transaction: transaction.execute(
                "UPDATE approval_continuations SET context_json = ? WHERE approval_id = ?",
                (json.dumps(context), "approval-1"),
            ),
        )

    @staticmethod
    def continuation(*, state: str = "ready") -> ApprovalContinuation:
        """Return one exact paused-run owner."""
        return approval_continuation(
            approval_id="approval-1",
            entity_name="agent",
            room_id=ROOM,
            requester_id=ALICE,
            sources=_RUN_SOURCES,
            calls=(
                ApprovalCall(
                    tool_call_id="call-1",
                    tool_name="shell",
                    invoking_agent="agent",
                    expires_at_ns=time.time_ns() + 60_000_000_000,
                    decision=ApprovalDecision.APPROVED if state == "ready" else None,
                    human_approval_required=True,
                    arguments_digest=approval_arguments_digest({"command": "run it"}),
                ),
            ),
            request_body="run it",
            state=state,
        )

    @staticmethod
    async def admit_sources(store: PrincipalStore) -> None:
        """Admit the two sources one coalesced approval turn owns."""
        await admit(store, "$source-1", ts=1_001)
        await admit(store, "$source-2", ts=1_002)

    async def test_cli_payload_survives_claim_and_advance(self, alice: PrincipalStore) -> None:
        """Hidden arguments remain exact inside the existing continuation snapshot."""
        await self.admit_sources(alice)
        payload = {
            "kind": "agent_cli",
            "toolkit": "shell",
            "arguments": {"args": "exact\nbytes"},
            "call_id": "call-1",
            "parent_bash_call_id": "bash-1",
        }
        created = await paused_for_approval(alice, replace(self.continuation(), cli_call=payload))
        assert created.cli_call == payload
        claimed = await claim_continuation(alice, "approval-1", runtime_generation="live")
        assert claimed.cli_call == payload
        advanced = await advance_continuation(
            alice,
            "approval-1",
            claimant_generation=0,
            run_id="run-2",
            session_id="session-1",
            calls=claimed.calls,
            cli_call=payload | {"call_id": "call-2"},
        )
        assert advanced.cli_call["call_id"] == "call-2"

    @staticmethod
    async def remember_card(store: PrincipalStore, sender: str | None = None) -> None:
        """Persist one current-format card for the first continuation generation, posted as ``$approval``."""
        await TestApprovalContinuations.reserve_card(store, sender)
        await store.acknowledge_matrix_delivery(
            delivery_id="approval-card-1",
            stage=DeliveryStage.INITIAL,
            event_id="$approval",
            delivered_projections=(),
        )

    @staticmethod
    async def reserve_card(store: PrincipalStore, sender: str | None = None) -> None:
        """Reserve one current-format card for the first continuation generation, and claim its post."""
        reserved = await store.approvals.reserve_reply_cards(
            continuation_principal_id="agent@alice",
            continuation_id="approval-1",
            expected_generation=0,
            cards=(
                ApprovalCardReservation(
                    delivery_id="approval-card-1",
                    tool_call_id="call-1",
                    event_type="io.mindroom.tool_approval",
                    approver_user_id="@user:example.org",
                    approvable=True,
                    payload={
                        "approval_id": "approval-card-1",
                        "continuation_id": "approval-1",
                        "continuation_generation": 0,
                        "tool_call_id": "call-1",
                        "status": "pending",
                        "tool_name": "shell",
                    },
                    sender_principal_id=sender,
                ),
            ),
        )
        assert reserved
        assert (
            await store.claim_matrix_delivery(
                delivery_id="approval-card-1",
                stage=DeliveryStage.INITIAL,
            )
            is not None
        )

    async def test_background_call_uses_shared_card_dispatch_and_retirement(
        self,
        journal_store: EventJournalStore,
    ) -> None:
        """Both database backends preserve the extracted exact-call transaction."""
        router = journal_store.principal("router@shared")
        assert await router.approvals.reserve_detached_card(
            call=CallKey.detached("background-run-1", "background-call-1"),
            owner_kind="script",
            tool_name="shell",
            toolkit_name="shell",
            invoking_agent="agent",
            room_id=ROOM,
            thread_id="$thread",
            expires_at_ns=time.time_ns() + 60_000_000_000,
            card=ApprovalCardReservation(
                delivery_id="background-card-1",
                tool_call_id="background-call-1",
                event_type="io.mindroom.tool_approval",
                approver_user_id="@user:example.org",
                approvable=True,
                payload={
                    "approval_target": "background_script",
                    "background_run_id": "background-run-1",
                    "background_call_id": "background-call-1",
                    "status": "pending",
                },
            ),
        )
        assert await router.claim_matrix_delivery(
            delivery_id="background-card-1",
            stage=DeliveryStage.INITIAL,
        )
        await router.acknowledge_matrix_delivery(
            delivery_id="background-card-1",
            stage=DeliveryStage.INITIAL,
            event_id="$background-approval",
            delivered_projections=(),
        )

        recorded = await resolve_card_event(
            router.approvals,
            room_id=ROOM,
            card_event_id="$background-approval",
            requested_status="approved",
            reason=None,
            metadata=ApprovalDecisionMetadata(resolved_by=ALICE),
        )

        assert recorded.recorded is True
        assert recorded.continuation_ready is False
        decision = await router.approvals.detached_decision(CallKey.detached("background-run-1", "background-call-1"))
        assert decision is not None
        assert decision.status == "approved"
        assert await router.approvals.prune_detached_calls(owner_id="background-run-1") is False

        assert await router.claim_matrix_delivery(
            delivery_id="background-card-1",
            stage=DeliveryStage.FINAL,
        )
        await router.acknowledge_matrix_delivery(
            delivery_id="background-card-1",
            stage=DeliveryStage.FINAL,
            event_id="$background-terminal",
            delivered_projections=(),
        )
        assert await router.approvals.retire_approval_card(
            delivery_id="background-card-1",
        )
        assert await router.approvals.prune_detached_calls(owner_id="background-run-1") is True

    async def test_continuation_is_reachable_from_every_owned_source(self, alice: PrincipalStore) -> None:
        """A coalesced source cannot replay outside its one paused-run owner."""
        await self.admit_sources(alice)
        continuation = self.continuation()

        created = await paused_for_approval(alice, continuation)

        assert created == continuation
        assert await alice.approvals.approval_continuation_for_source("$source-1") == continuation
        assert await alice.approvals.approval_continuation_for_source("$source-2") == continuation

    @pytest.mark.parametrize("state", ["waiting", "ready", "claimed", "failing"])
    async def test_deleted_source_cleanup_preserves_approval_owner(self, alice: PrincipalStore, state: str) -> None:
        """Deleting source text cannot steal the response owned by an approval."""
        await self.admit_sources(alice)
        await alice.enqueue_matrix_delivery(
            delivery_id=_RUN_DELIVERY,
            stage=DeliveryStage.INITIAL,
            room_id=ROOM,
            thread_id="$thread",
            payload=text("Waiting for approval"),
        )
        await paused_for_approval(alice, self.continuation(state="ready" if state == "claimed" else state))
        if state == "claimed":
            assert await claim_continuation(alice, "approval-1", runtime_generation="runtime-a") is not None
        for index in (1, 2):
            await admit(alice, f"$redact-{index}", redacts=f"$source-{index}", kind=EventKind.REDACTION)

        assert await alice.is_pending("$source-1")
        initial = await alice.load_matrix_delivery(delivery_id=_RUN_DELIVERY, stage=DeliveryStage.INITIAL)
        assert initial is not None
        assert not initial.retired

    @pytest.mark.parametrize("approval_first", [True, False])
    async def test_approval_creation_serializes_with_source_redaction(
        self,
        rival_stores: RivalStores,
        *,
        approval_first: bool,
    ) -> None:
        """Neither admission order can create an approval owning a settled source."""
        principal = rival_stores.first.principal("agent@alice")
        await self.admit_sources(principal)
        reached, release, racer_finished = threading.Event(), threading.Event(), threading.Event()

        def pause() -> None:
            reached.set()
            assert release.wait(SETTLE_TIMEOUT_SECONDS)

        holding = EventJournalStore(
            backend=_PausingBackend(
                rival_stores.first.backend,
                pause,
                statement_matches=lambda sql: (
                    "SELECT 1 AS present FROM journal_events" in sql
                    if approval_first
                    else "UPDATE journal_events" in sql and "NOT EXISTS" in sql
                ),
            ),
            approval_signals=rival_stores.first.approval_signals,
        ).principal("agent@alice")
        racing = rival_stores.second.principal("agent@alice")

        async def redact(store: PrincipalStore) -> None:
            await admit(store, "$redact", redacts="$source-1", kind=EventKind.REDACTION)

        # The response showed its reply before it pauses; only the pause races the redaction.
        shown = await reply_shown_for_approval(principal, self.continuation())
        assert shown is not None
        first = asyncio.create_task(
            pause_shown_reply(holding, self.continuation(), shown) if approval_first else redact(holding),
        )
        try:
            await asyncio.to_thread(reached.wait, SETTLE_TIMEOUT_SECONDS)
            assert reached.is_set()
            second = asyncio.create_task(
                redact(racing) if approval_first else pause_shown_reply(racing, self.continuation(), shown),
            )
            second.add_done_callback(lambda _: racer_finished.set())
            await asyncio.to_thread(
                _watch_until_queued_or_finished,
                rival_stores.database_url,
                rival_stores.racer_application_name,
                racer_finished,
            )
        finally:
            release.set()
        await asyncio.gather(first, second)

        assert (await principal.approvals.approval_continuation("approval-1") is not None) is approval_first
        assert await principal.is_pending("$source-1") is approval_first

    async def test_continuation_round_trips_frozen_visibility_without_its_presentation(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A restart restores frozen visibility without current config; the reply's records keep what it showed."""
        await self.admit_sources(alice)
        continuation = replace(self.continuation(), show_tool_calls=False)

        await paused_for_approval(alice, continuation)
        restored = await alice.approvals.approval_continuation("approval-1")
        stored = await self.stored_context(alice)

        assert restored == continuation
        assert restored is not None
        assert restored.show_tool_calls is False
        assert {"response_text", "response_tool_trace", "response_presentation_state"}.isdisjoint(stored)

    async def test_continuation_origin_without_the_acts_for_requester_flag_loads_with_it_unset(
        self,
        alice: PrincipalStore,
    ) -> None:
        """An origin keeps whether its sender spoke for the requester; one stored before the flag existed reads as not."""
        await self.admit_sources(alice)
        continuation = self.continuation()
        continuation = replace(continuation, origin=replace(continuation.origin, acts_for_requester=True))
        await paused_for_approval(alice, continuation)
        assert await alice.approvals.approval_continuation("approval-1") == continuation

        stored = await self.stored_context(alice)
        del stored["origin"]["acts_for_requester"]
        await self.store_context(alice, stored)
        restored = await alice.approvals.approval_continuation("approval-1")
        assert restored is not None
        assert restored.origin == replace(continuation.origin, acts_for_requester=False)

    async def test_continuation_preserves_human_authorship_without_inventing_it_for_old_pauses(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Exact approval can resume a verified prompt, but attribution on its own is not authorship."""
        await self.admit_sources(alice)
        continuation = self.continuation()
        continuation = replace(continuation, origin=replace(continuation.origin, _human_authored=True))
        await paused_for_approval(alice, continuation)
        assert await alice.approvals.approval_continuation("approval-1") == continuation

        stored = await self.stored_context(alice)
        assert stored["origin"].pop("direct_human_authored") is True
        stored["origin"]["human_authored"] = True  # Older evidence did not bind the whole batch to one author.
        await self.store_context(alice, stored)
        restored = await alice.approvals.approval_continuation("approval-1")
        assert restored is not None
        assert not restored.origin._human_authored

    @pytest.mark.parametrize(
        ("intent", "automation_origin", "local_only"),
        [
            (TurnIntent.SCHEDULED_FIRE, None, True),
            (TurnIntent.ROUTER_HANDOFF, SILENT_SCHEDULE_SOURCE_KIND, True),
            (TurnIntent.ROUTER_HANDOFF, None, False),
            (TurnIntent.USER_MESSAGE, None, False),
        ],
    )
    async def test_legacy_scheduled_approval_disables_history(
        self,
        alice: PrincipalStore,
        intent: TurnIntent,
        automation_origin: str | None,
        *,
        local_only: bool,
    ) -> None:
        """A missing budget fences legacy scheduled rows; an explicit null still means unlimited."""
        await self.admit_sources(alice)
        continuation = self.continuation()
        restrictions = TurnRestrictions(denied=frozenset({AUTOMATION_WRITE_CAPABILITY}))
        continuation = replace(
            continuation,
            origin=replace(
                continuation.origin,
                intent=intent,
                automation_origin=automation_origin,
                restrictions=restrictions,
            ),
        )
        expected = (
            TurnRestrictions(restrictions.denied | {SCRIPT_CHECK_WRITE_CAPABILITY}) if local_only else restrictions
        )
        await paused_for_approval(alice, continuation)
        assert await alice.approvals.approval_continuation("approval-1") == replace(
            continuation,
            origin=replace(continuation.origin, restrictions=expected),
        )

        stored = await self.stored_context(alice)
        assert stored.pop("scheduled_history_budget") is None
        await self.store_context(alice, stored)
        restored = await alice.approvals.approval_continuation("approval-1")
        assert restored is not None
        assert restored.origin.restrictions == expected
        assert restored.history_replay_disabled is local_only
        assert restored.scheduled_history_budget == (
            ScheduledHistoryBudget(limit=0, source_event_id="$source-2") if local_only else None
        )

    @pytest.mark.parametrize(
        ("intent", "source_kind", "automation_origin"),
        [
            (TurnIntent.ROUTER_HANDOFF, SCHEDULED_SOURCE_KIND, None),
            (TurnIntent.SCHEDULED_FIRE, MESSAGE_SOURCE_KIND, None),
            (TurnIntent.ROUTER_HANDOFF, MESSAGE_SOURCE_KIND, SCHEDULED_SOURCE_KIND),
            (TurnIntent.JOB_FOLLOW_UP, MESSAGE_SOURCE_KIND, None),
        ],
    )
    async def test_pre_upgrade_unattended_approval_restores_script_check_denial(
        self,
        alice: PrincipalStore,
        intent: TurnIntent,
        source_kind: str,
        automation_origin: str | None,
    ) -> None:
        """A paused unattended turn resumes without ingress, even if its stored policy was null."""
        await self.admit_sources(alice)
        pause = self.continuation()
        pause = replace(
            pause,
            origin=replace(pause.origin, intent=intent, source_kind=source_kind, automation_origin=automation_origin),
        )
        assert await paused_for_approval(alice, pause) is not None
        assert (await self.stored_context(alice))["origin"]["restrictions"] is None
        restored = await alice.approvals.approval_continuation(pause.approval_id)
        assert restored is not None
        assert restored.origin.restrictions == TurnRestrictions(frozenset({SCRIPT_CHECK_WRITE_CAPABILITY}))

    @pytest.mark.parametrize(
        ("codec", "source_kind"),
        [
            ("exact", MESSAGE_SOURCE_KIND),
            ("exact", REACTIVE_TRIGGER_SOURCE_KIND),
            ("null", MESSAGE_SOURCE_KIND),
            ("legacy", MESSAGE_SOURCE_KIND),
            ("malformed", MESSAGE_SOURCE_KIND),
        ],
    )
    async def test_continuation_restores_turn_restrictions(
        self,
        journal_database: Callable[[], EventJournalStore],
        codec: str,
        source_kind: str,
    ) -> None:
        """Only a snapshot of the same turn retains the exception; explicit null overrides legacy provenance."""
        principal = journal_database().principal("agent@alice")
        await self.admit_sources(principal)
        pause = self.continuation()
        plugin = "plugin:charge"
        scope = GitHubPRScope("gh", pause.requester_id, pause.entity_name, pause.room_id, pause.thread_id, "1" * 64)
        expected = (
            UNRESTRICTED
            if codec == "null"
            else TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY, plugin}), scope)
        )
        pause = replace(
            pause,
            origin=replace(pause.origin, source_kind=source_kind, restrictions=expected),
            hook_source="event_source:github:gh",
        )
        assert await paused_for_approval(principal, pause) is not None
        stored = await self.stored_context(principal)
        if codec == "null":
            assert stored["origin"]["restrictions"] is None
        elif codec == "legacy":
            del stored["origin"]["restrictions"]
            expected = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}))
            await self.store_context(principal, stored)
        elif codec == "malformed":
            stored["origin"]["restrictions"] = []
            expected = _MALFORMED_TURN_RESTRICTIONS
            await self.store_context(principal, stored)
        restored = await journal_database().principal("agent@alice").approvals.approval_continuation(pause.approval_id)
        assert restored is not None
        if source_kind == REACTIVE_TRIGGER_SOURCE_KIND:
            expected = replace(expected, denied=expected.denied | {SCRIPT_CHECK_WRITE_CAPABILITY})
        assert restored.origin.restrictions == expected
        assert restored.origin.restrictions.denies(plugin) is (codec in {"exact", "malformed"})

    async def test_continuation_without_a_turn_id_loads_with_its_approval_id(self, alice: PrincipalStore) -> None:
        """A continuation keeps its paused turn's ID; one stored before continuations kept it reads its approval's ID."""
        await self.admit_sources(alice)
        continuation = self.continuation()
        await paused_for_approval(alice, continuation)
        assert await alice.approvals.approval_continuation("approval-1") == continuation

        stored = await self.stored_context(alice)
        del stored["turn_id"]
        await self.store_context(alice, stored)
        assert await alice.approvals.approval_continuation("approval-1") == replace(continuation, turn_id="approval-1")

    @pytest.mark.parametrize("follow_up", [False, True])
    async def test_continuation_without_a_reply_target_loads_with_the_event_its_resume_answered(
        self,
        alice: PrincipalStore,
        *,
        follow_up: bool,
    ) -> None:
        """A continuation keeps the event its reply answers; one stored before it did answers its newest source.

        A job follow-up is a runtime source, not a Matrix event, so a follow-up's stored before answers none.
        """
        await self.admit_sources(alice)
        continuation = replace(self.continuation(), reply_to_event_id="$person")
        if follow_up:
            continuation = replace(
                continuation,
                origin=replace(
                    continuation.origin,
                    intent=TurnIntent.JOB_FOLLOW_UP,
                    restrictions=TurnRestrictions(frozenset({SCRIPT_CHECK_WRITE_CAPABILITY})),
                ),
            )
        await paused_for_approval(alice, continuation)
        assert await alice.approvals.approval_continuation("approval-1") == continuation

        stored = await self.stored_context(alice)
        del stored["reply_to_event_id"]
        await self.store_context(alice, stored)
        assert await alice.approvals.approval_continuation("approval-1") == replace(
            continuation,
            reply_to_event_id=None if follow_up else "$source-2",
        )

    async def test_continuation_loads_the_execution_identity_its_run_paused_under(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A restored continuation carries its typed identity, and an unreadable stored identity fails its load."""
        await self.admit_sources(alice)
        continuation = self.continuation()
        await paused_for_approval(alice, continuation)
        restored = await alice.approvals.approval_continuation("approval-1")
        assert restored is not None
        assert restored.execution_identity == continuation.execution_identity

        stored = await self.stored_context(alice)
        stored["execution_identity"]["agent_name"] = ""
        await self.store_context(alice, stored)
        with pytest.raises(
            TypeError,
            match=r"^Approval continuation execution_identity\.agent_name must be a non-empty string$",
        ):
            await alice.approvals.approval_continuation("approval-1")

    async def test_ready_continuation_has_one_claim_winner(self, alice: PrincipalStore) -> None:
        """Only one response lifecycle may continue the exact persisted run."""
        await self.admit_sources(alice)
        await paused_for_approval(alice, self.continuation())

        winner = await claim_continuation(alice, "approval-1", runtime_generation="runtime-a")
        loser = await claim_continuation(alice, "approval-1", runtime_generation="runtime-b")

        assert winner is not None
        assert winner.state == "claimed"
        assert winner.runtime_generation == "runtime-a"
        assert loser is None

    @pytest.mark.parametrize("room_id", [None, ROOM])
    async def test_pending_page_exposes_only_runnable_primary_source(
        self,
        alice: PrincipalStore,
        room_id: str | None,
    ) -> None:
        """Waiting and live claims stay hidden while ready and old claims re-enter once."""
        await self.admit_sources(alice)
        waiting = self.continuation(state="waiting")
        await paused_for_approval(alice, waiting)

        assert list(await alice.pending(room_id=room_id, runtime_generation="runtime-a")) == []

        await alice.approvals.request_approval_failure(
            waiting.approval_id,
            ApprovalFailure(ApprovalFailureKind.ERROR, "make it runnable"),
            expected_state="waiting",
        )
        failing = await alice.pending(room_id=room_id, runtime_generation="runtime-a")
        assert [event.event_id for event in failing] == ["$source-1"]

    async def test_pending_card_page_reads_the_call_not_the_card_payload(self, alice: PrincipalStore) -> None:
        """A card's frozen payload only renders its terminal edit; what it shows and decides comes from its call."""
        await self.admit_sources(alice)
        await paused_for_approval(
            alice,
            replace(self.continuation(state="waiting"), runtime_generation="runtime-a"),
        )
        await self.remember_card(alice)
        await alice._backend.write(
            lambda transaction: transaction.execute(
                """
                UPDATE matrix_delivery_outbox SET payload_json = ?
                WHERE principal_id = ? AND delivery_id = ? AND stage = 'initial'
                """,
                (
                    json.dumps(
                        {
                            "approval_id": "approval-card-1",
                            "continuation_id": "approval-1",
                            "continuation_generation": 0,
                            "tool_call_id": "different-call",
                            "status": "pending",
                        },
                    ),
                    alice.principal_id,
                    "approval-card-1",
                ),
            ),
        )

        page = await alice.approvals.pending_approval_cards(room_id=ROOM)

        assert len(page) == 1
        card = page[0]
        assert card.delivery_id == "approval-card-1"
        assert card.call == CallKey("approval-1", 0, "call-1")
        assert card.owner_kind == "reply"
        assert card.approver_user_id == "@user:example.org"
        assert not card.decided
        continuation = await alice.approvals.approval_continuation("approval-1")
        assert continuation is not None
        assert continuation.state == "waiting"

    async def test_abandoned_publication_exposes_its_primary_source_for_failure_cleanup(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A crash before every card is durable cannot hide the paused source forever."""
        await self.admit_sources(alice)
        await paused_for_approval(
            alice,
            replace(self.continuation(state="waiting"), runtime_generation="runtime-a"),
        )

        recovered = await alice.pending(runtime_generation="runtime-b")

        assert [event.event_id for event in recovered] == ["$source-1"]

    async def test_current_claim_is_hidden_and_old_runtime_claim_is_recoverable(self, alice: PrincipalStore) -> None:
        """A restart recovers delivery debt without replaying the coalesced source twice."""
        await self.admit_sources(alice)
        await paused_for_approval(alice, self.continuation())
        await claim_continuation(alice, "approval-1", runtime_generation="runtime-a")

        assert list(await alice.pending(runtime_generation="runtime-a")) == []
        recovered = await alice.pending(runtime_generation="runtime-b")
        assert [event.event_id for event in recovered] == ["$source-1"]

    async def test_current_claim_with_final_delivery_debt_is_recoverable(self, alice: PrincipalStore) -> None:
        """A transient FINAL failure re-enters only to reconcile its frozen outbox payload."""
        await self.admit_sources(alice)
        await paused_for_approval(alice, self.continuation())
        await claim_continuation(alice, "approval-1", runtime_generation="runtime-a")
        await alice.enqueue_matrix_delivery(
            delivery_id=_RUN_DELIVERY,
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id="$thread",
            payload=text("finished"),
        )

        recovered = await alice.pending(runtime_generation="runtime-a")

        assert [event.event_id for event in recovered] == ["$source-1"]

    async def test_claimed_continuation_advances_only_from_its_current_generation(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A stale lifecycle cannot replace a newer chained approval pause."""
        await self.admit_sources(alice)
        await paused_for_approval(alice, self.continuation())
        await claim_continuation(alice, "approval-1", runtime_generation="runtime-a")
        calls = (
            ApprovalCall(
                tool_call_id="call-2",
                tool_name="write_file",
                invoking_agent="agent",
                expires_at_ns=time.time_ns() + 60_000_000_000,
            ),
        )

        stale = await advance_continuation(
            alice,
            "approval-1",
            claimant_generation=1,
            run_id="run-2",
            session_id="session-1",
            calls=calls,
        )
        advanced = await advance_continuation(
            alice,
            "approval-1",
            claimant_generation=0,
            run_id="run-2",
            session_id="session-1",
            calls=calls,
        )

        assert stale is None
        assert advanced is not None
        assert advanced.state == "waiting"
        assert advanced.generation == 1
        assert advanced.run_id == "run-2"
        assert advanced.runtime_generation == "runtime-a"
        assert advanced.calls == calls

    async def test_advanced_continuation_keeps_every_earlier_generation_s_decided_calls(
        self,
        journal_store: EventJournalStore,
    ) -> None:
        """Every loader returns the calls each earlier approval decided, in pause order, beside the current generation's."""
        alice = journal_store.principal("agent@alice")
        await self.admit_sources(alice)

        def call(tool_call_id: str, decision: ApprovalDecision | None = ApprovalDecision.APPROVED) -> ApprovalCall:
            return ApprovalCall(
                tool_call_id=tool_call_id,
                tool_name="write_file",
                invoking_agent="agent",
                expires_at_ns=time.time_ns() + 60_000_000_000,
                decision=decision,
            )

        async def advance(claimant_generation: int, calls: tuple[ApprovalCall, ...]) -> ApprovalContinuation:
            advanced = await advance_continuation(
                alice,
                "approval-1",
                claimant_generation=claimant_generation,
                run_id=f"run-{claimant_generation + 2}",
                session_id="session-1",
                calls=calls,
            )
            assert advanced is not None
            return advanced

        initial = self.continuation()
        first = await paused_for_approval(alice, replace(initial, calls=(*initial.calls, call("call-1b"))))
        assert first is not None
        assert first.earlier_calls == ()
        claimed = await claim_continuation(alice, "approval-1", runtime_generation="runtime-a")
        assert claimed is not None
        second = await advance(claimed.generation, (call("call-2"),))
        assert second.earlier_calls == first.calls
        assert await alice.approvals.activate_approval_continuation("approval-1", expected_generation=second.generation)
        claimed = await claim_continuation(alice, "approval-1", runtime_generation="runtime-a")
        assert claimed is not None
        latest = (call("call-3", decision=None),)

        third = await advance(claimed.generation, latest)

        [paged] = [continuation for _principal, continuation in await journal_store.approval_continuations()]
        assert [
            (continuation.calls, continuation.earlier_calls)
            for continuation in (third, await alice.approvals.approval_continuation("approval-1"), paged)
            if continuation is not None
        ] == [(latest, (*first.calls, *second.calls))] * 3

    async def test_automatically_decided_chained_generation_stays_fenced_until_activation(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A restart cannot execute a chained generation before its presentation is acknowledged."""
        await self.admit_sources(alice)
        await paused_for_approval(alice, self.continuation())
        claimed = await claim_continuation(alice, "approval-1", runtime_generation="runtime-a")
        assert claimed is not None
        calls = (
            ApprovalCall(
                tool_call_id="call-2",
                tool_name="read_file",
                invoking_agent="agent",
                expires_at_ns=time.time_ns() + 60_000_000_000,
                decision=ApprovalDecision.APPROVED,
            ),
        )

        publishing = await advance_continuation(
            alice,
            "approval-1",
            claimant_generation=claimed.generation,
            run_id="run-2",
            session_id="session-1",
            calls=calls,
        )

        assert publishing is not None
        assert publishing.state == "waiting"
        assert publishing.runtime_generation == "runtime-a"
        assert await claim_continuation(alice, "approval-1", runtime_generation="runtime-b") is None

        activated = await alice.approvals.activate_approval_continuation(
            "approval-1",
            expected_generation=publishing.generation,
        )
        assert activated is not None
        assert activated.state == "ready"
        assert activated.runtime_generation is None

    async def test_every_card_is_reserved_before_publication_activates(
        self,
        journal_store: EventJournalStore,
    ) -> None:
        """One commit owns every exact call and its frozen Matrix delivery."""
        responder = journal_store.principal("agent@alice")
        router = journal_store.principal("router")
        await self.admit_sources(responder)
        second_call = ApprovalCall(
            tool_call_id="call-2",
            tool_name="write_file",
            invoking_agent="agent",
            expires_at_ns=time.time_ns() + 60_000_000_000,
        )
        publishing = replace(
            self.continuation(state="waiting"),
            calls=(*self.continuation(state="waiting").calls, second_call),
            runtime_generation="runtime-a",
        )
        await paused_for_approval(responder, publishing)

        reserved = await router.approvals.reserve_reply_cards(
            continuation_principal_id="agent@alice",
            continuation_id=publishing.approval_id,
            expected_generation=0,
            cards=(
                ApprovalCardReservation(
                    delivery_id="approval-card-1",
                    tool_call_id="call-1",
                    event_type="io.mindroom.tool_approval",
                    approver_user_id="@user:example.org",
                    approvable=True,
                    payload={
                        "approval_id": "approval-card-1",
                        "continuation_id": publishing.approval_id,
                        "continuation_generation": publishing.generation,
                        "tool_call_id": "call-1",
                        "status": "pending",
                    },
                ),
                ApprovalCardReservation(
                    delivery_id="approval-card-2",
                    tool_call_id="call-2",
                    event_type="io.mindroom.tool_approval",
                    approver_user_id="@user:example.org",
                    approvable=True,
                    payload={
                        "approval_id": "approval-card-2",
                        "continuation_id": publishing.approval_id,
                        "continuation_generation": publishing.generation,
                        "tool_call_id": "call-2",
                        "status": "pending",
                    },
                ),
            ),
        )

        assert reserved is True
        activated = await responder.approvals.approval_continuation(publishing.approval_id)
        assert activated is not None
        assert activated.state == "waiting"
        assert activated.runtime_generation is None
        first = await router.load_matrix_delivery(
            delivery_id="approval-card-1",
            stage=DeliveryStage.INITIAL,
        )
        second = await router.load_matrix_delivery(
            delivery_id="approval-card-2",
            stage=DeliveryStage.INITIAL,
        )
        assert first is not None
        assert first.event_type == "io.mindroom.tool_approval"
        assert second is not None
        assert second.event_type == "io.mindroom.tool_approval"

    async def test_card_reservation_fails_closed_without_every_exact_call(
        self,
        journal_store: EventJournalStore,
    ) -> None:
        """A malformed multi-card batch owns no delivery and leaves publication fenced."""
        responder = journal_store.principal("agent@alice")
        router = journal_store.principal("router")
        await self.admit_sources(responder)
        publishing = replace(
            self.continuation(state="waiting"),
            runtime_generation="runtime-a",
        )
        await paused_for_approval(responder, publishing)

        reserved = await router.approvals.reserve_reply_cards(
            continuation_principal_id="agent@alice",
            continuation_id=publishing.approval_id,
            expected_generation=0,
            cards=(
                ApprovalCardReservation(
                    delivery_id="approval-card-1",
                    tool_call_id="call-1",
                    event_type="io.mindroom.tool_approval",
                    approver_user_id="@user:example.org",
                    approvable=True,
                    payload={"approval_id": "approval-card-1", "status": "pending"},
                ),
                ApprovalCardReservation(
                    delivery_id="approval-card-2",
                    tool_call_id="missing-call",
                    event_type="io.mindroom.tool_approval",
                    approver_user_id="@user:example.org",
                    approvable=True,
                    payload={"approval_id": "approval-card-2", "status": "pending"},
                ),
            ),
        )

        assert reserved is False
        retained = await responder.approvals.approval_continuation(publishing.approval_id)
        assert retained is not None
        assert retained.runtime_generation == "runtime-a"
        assert (
            await router.load_matrix_delivery(
                delivery_id="approval-card-1",
                stage=DeliveryStage.INITIAL,
            )
            is None
        )
        assert (
            await router.load_matrix_delivery(
                delivery_id="approval-card-2",
                stage=DeliveryStage.INITIAL,
            )
            is None
        )

    async def test_card_reservation_rejects_payload_identity_that_disagrees_with_its_owner(
        self,
        journal_store: EventJournalStore,
    ) -> None:
        """A clickable payload cannot name a different exact call than its domain row."""
        responder = journal_store.principal("agent@alice")
        router = journal_store.principal("router@shared")
        await self.admit_sources(responder)
        publishing = replace(self.continuation(state="waiting"), runtime_generation="runtime-a")
        await paused_for_approval(responder, publishing)

        with pytest.raises(ValueError, match="changed exact-call identity"):
            await router.approvals.reserve_reply_cards(
                continuation_principal_id=responder.principal_id,
                continuation_id=publishing.approval_id,
                expected_generation=publishing.generation,
                cards=(
                    ApprovalCardReservation(
                        delivery_id="approval-card-1",
                        tool_call_id="call-1",
                        event_type="io.mindroom.tool_approval",
                        approver_user_id="@user:example.org",
                        approvable=True,
                        payload={
                            "approval_id": "approval-card-1",
                            "continuation_id": publishing.approval_id,
                            "continuation_generation": publishing.generation,
                            "tool_call_id": "different-call",
                            "status": "pending",
                        },
                    ),
                ),
            )

        retained = await responder.approvals.approval_continuation(publishing.approval_id)
        assert retained is not None
        assert retained.runtime_generation == "runtime-a"
        assert (
            await router.load_matrix_delivery(
                delivery_id="approval-card-1",
                stage=DeliveryStage.INITIAL,
            )
            is None
        )

    async def test_card_reservation_after_its_senders_departure_keeps_the_pause_recoverable(
        self,
        journal_store: EventJournalStore,
    ) -> None:
        """A departed sender cannot reserve cards after its cleanup fence already ran."""
        responder = journal_store.principal("agent@alice")
        router = journal_store.principal("router@shared")
        await self.admit_sources(responder)
        await paused_for_approval(
            responder,
            replace(self.continuation(state="waiting"), runtime_generation="runtime-a"),
        )
        await admit_room_membership(
            journal_store.principal(CARD_SENDER),
            ROOM,
            "leave",
            source=DepartureSource.REPORTED,
        )

        reserved = await router.approvals.reserve_reply_cards(
            continuation_principal_id="agent@alice",
            continuation_id="approval-1",
            expected_generation=0,
            cards=(
                ApprovalCardReservation(
                    delivery_id="approval-card-1",
                    tool_call_id="call-1",
                    event_type="io.mindroom.tool_approval",
                    approver_user_id="@user:example.org",
                    approvable=True,
                    payload={
                        "continuation_id": "approval-1",
                        "continuation_generation": 0,
                        "tool_call_id": "call-1",
                        "status": "pending",
                    },
                    sender_principal_id=CARD_SENDER,
                ),
            ),
        )

        assert reserved is False
        assert (
            await router.load_matrix_delivery(
                delivery_id="approval-card-1",
                stage=DeliveryStage.INITIAL,
            )
            is None
        )
        continuation = await responder.approvals.approval_continuation("approval-1")
        assert continuation is not None
        assert continuation.runtime_generation == "runtime-a"
        assert [event.event_id for event in await responder.pending(runtime_generation="runtime-b")] == ["$source-1"]

    async def test_card_reservation_serializes_with_a_cross_process_failure_fence(
        self,
        rival_stores: RivalStores,
    ) -> None:
        """Publication and failure choose one continuation state before delivery rows commit."""
        principal_id = "agent@alice"
        responder = rival_stores.first.principal(principal_id)
        await self.admit_sources(responder)
        await paused_for_approval(
            responder,
            replace(self.continuation(state="waiting"), runtime_generation="runtime-a"),
        )
        reservation_read = threading.Event()
        release_reservation = threading.Event()
        failure_finished = threading.Event()

        def pause_after_continuation_read() -> None:
            reservation_read.set()
            assert release_reservation.wait(SETTLE_TIMEOUT_SECONDS), "the reservation was never released"

        reserving = EventJournalStore(
            backend=_PausingBackend(
                rival_stores.first.backend,
                pause_after_continuation_read,
                statement_matches=lambda sql: "SELECT" in sql and "FROM approval_continuations" in sql,
            ),
            approval_signals=rival_stores.first.approval_signals,
        ).principal("router@shared")
        reservation = asyncio.create_task(
            reserving.approvals.reserve_reply_cards(
                continuation_principal_id=principal_id,
                continuation_id="approval-1",
                expected_generation=0,
                cards=(
                    ApprovalCardReservation(
                        delivery_id="approval-card-1",
                        tool_call_id="call-1",
                        event_type="io.mindroom.tool_approval",
                        approver_user_id="@user:example.org",
                        approvable=True,
                        payload={
                            "approval_id": "approval-card-1",
                            "continuation_id": "approval-1",
                            "continuation_generation": 0,
                            "tool_call_id": "call-1",
                            "status": "pending",
                        },
                    ),
                ),
            ),
        )
        try:
            await asyncio.to_thread(reservation_read.wait, SETTLE_TIMEOUT_SECONDS)
            assert reservation_read.is_set(), "the reservation never read its continuation"
            failure = asyncio.create_task(
                rival_stores.second.principal(principal_id).approvals.request_approval_failure(
                    "approval-1",
                    ApprovalFailure(ApprovalFailureKind.ERROR, "publication failed"),
                    expected_state="waiting",
                    expected_generation=0,
                    expected_runtime_generation="runtime-a",
                ),
            )
            failure.add_done_callback(lambda _: failure_finished.set())
            await asyncio.to_thread(
                _watch_until_queued_or_finished,
                rival_stores.database_url,
                rival_stores.racer_application_name,
                failure_finished,
            )
        finally:
            release_reservation.set()

        reserved, failed = await asyncio.gather(reservation, failure)

        assert reserved
        assert failed is None
        current = await responder.approvals.approval_continuation("approval-1")
        assert current is not None
        assert current.state == "waiting"
        assert current.runtime_generation is None
        assert (
            await rival_stores.first.principal("router@shared").load_matrix_delivery(
                delivery_id="approval-card-1",
                stage=DeliveryStage.INITIAL,
            )
            is not None
        )

    async def test_exact_call_decision_serializes_with_a_cross_process_failure_fence(
        self,
        rival_stores: RivalStores,
    ) -> None:
        """A click and failure fence cannot commit contradictory continuation facts."""
        principal_id = "agent@alice"
        responder = rival_stores.first.principal(principal_id)
        router = rival_stores.first.principal("router@shared")
        await self.admit_sources(responder)
        await paused_for_approval(
            responder,
            replace(self.continuation(state="waiting"), runtime_generation="runtime-a"),
        )
        await self.remember_card(router)
        decision_read = threading.Event()
        release_decision = threading.Event()
        failure_finished = threading.Event()

        def pause_after_continuation_read() -> None:
            decision_read.set()
            assert release_decision.wait(SETTLE_TIMEOUT_SECONDS), "the decision was never released"

        deciding = EventJournalStore(
            backend=_PausingBackend(
                rival_stores.first.backend,
                pause_after_continuation_read,
                statement_matches=lambda sql: "AS continuation_principal_id" in sql,
            ),
            approval_signals=rival_stores.first.approval_signals,
        ).principal("router@shared")
        decision = asyncio.create_task(
            resolve_card_event(
                deciding.approvals,
                room_id=ROOM,
                card_event_id="$approval",
                requested_status="approved",
                reason=None,
                metadata=ApprovalDecisionMetadata(),
            ),
        )
        try:
            await asyncio.to_thread(decision_read.wait, SETTLE_TIMEOUT_SECONDS)
            assert decision_read.is_set(), "the decision never read its continuation"
            failure = asyncio.create_task(
                rival_stores.second.principal(principal_id).approvals.request_approval_failure(
                    "approval-1",
                    ApprovalFailure(ApprovalFailureKind.ERROR, "response failed"),
                    expected_state="waiting",
                    expected_generation=0,
                    expected_runtime_generation=None,
                ),
            )
            failure.add_done_callback(lambda _: failure_finished.set())
            await asyncio.to_thread(
                _watch_until_queued_or_finished,
                rival_stores.database_url,
                rival_stores.racer_application_name,
                failure_finished,
            )
        finally:
            release_decision.set()

        recorded, failed = await asyncio.gather(decision, failure)

        assert recorded.recorded
        assert recorded.resolution is not None
        assert recorded.resolution["status"] == "approved"
        assert recorded.continuation_ready
        assert failed is None
        current = await responder.approvals.approval_continuation("approval-1")
        assert current is not None
        assert current.state == "ready"
        assert current.calls[0].decision is ApprovalDecision.APPROVED

    async def test_exact_call_decision_serializes_with_responder_departure(
        self,
        rival_stores: RivalStores,
    ) -> None:
        """A click and responder departure lock continuation before card delivery."""
        responder = rival_stores.first.principal("agent@alice")
        router = rival_stores.first.principal("router@shared")
        await admit_room_membership(responder, ROOM, "join")
        await self.admit_sources(responder)
        await paused_for_approval(
            responder,
            replace(self.continuation(state="waiting"), runtime_generation="runtime-a"),
        )
        await self.remember_card(router)
        continuation_locked = threading.Event()
        release_decision = threading.Event()
        departure_finished = threading.Event()

        def pause_after_continuation_lock() -> None:
            continuation_locked.set()
            assert release_decision.wait(SETTLE_TIMEOUT_SECONDS), "the decision was never released"

        deciding = EventJournalStore(
            backend=_PausingBackend(
                rival_stores.first.backend,
                pause_after_continuation_lock,
                statement_matches=lambda sql: (
                    "UPDATE approval_continuations SET state = state WHERE approval_id" in sql
                ),
            ),
            approval_signals=rival_stores.first.approval_signals,
        ).principal("router@shared")
        decision = asyncio.create_task(
            resolve_card_event(
                deciding.approvals,
                room_id=ROOM,
                card_event_id="$approval",
                requested_status="approved",
                reason=None,
                metadata=ApprovalDecisionMetadata(),
            ),
        )
        try:
            await asyncio.to_thread(continuation_locked.wait, SETTLE_TIMEOUT_SECONDS)
            assert continuation_locked.is_set(), "the decision never locked its continuation"
            departure = asyncio.create_task(
                admit_room_membership(
                    rival_stores.second.principal("agent@alice"),
                    ROOM,
                    "leave",
                    source=DepartureSource.REPORTED,
                ),
            )
            departure.add_done_callback(lambda _: departure_finished.set())
            await asyncio.to_thread(
                _watch_until_queued_or_finished,
                rival_stores.database_url,
                rival_stores.racer_application_name,
                departure_finished,
            )
        finally:
            release_decision.set()

        recorded, departed = await asyncio.gather(decision, departure)

        assert recorded.recorded
        assert recorded.resolution is not None
        assert recorded.resolution["status"] == "approved"
        assert departed == 1
        assert await responder.approvals.approval_continuation("approval-1") is None
        terminal = await router.load_matrix_delivery(
            delivery_id="approval-card-1",
            stage=DeliveryStage.FINAL,
        )
        assert terminal is not None
        assert terminal.payload["status"] == "approved"

    async def test_failure_request_is_guarded_by_observed_state(self, alice: PrincipalStore) -> None:
        """A stale failure observer cannot fence work that already made progress."""
        await self.admit_sources(alice)
        await paused_for_approval(alice, self.continuation())

        stale = await alice.approvals.request_approval_failure(
            "approval-1",
            ApprovalFailure(ApprovalFailureKind.ERROR, "stale recovery"),
            expected_state="waiting",
        )
        failing = await alice.approvals.request_approval_failure(
            "approval-1",
            ApprovalFailure(ApprovalFailureKind.ERROR, "entity is unavailable"),
            expected_state="ready",
        )

        assert stale is None
        assert failing is not None
        assert failing.state == "failing"
        assert failing.failure == ApprovalFailure(ApprovalFailureKind.ERROR, "entity is unavailable")

    async def test_failure_request_cannot_fence_a_claim_after_final_delivery_is_enqueued(
        self,
        alice: PrincipalStore,
    ) -> None:
        """The successful FINAL debt atomically outranks a concurrent failure request."""
        await self.admit_sources(alice)
        await paused_for_approval(alice, self.continuation())
        claimed = await claim_continuation(alice, "approval-1", runtime_generation="runtime-a")
        assert claimed is not None
        await alice.enqueue_matrix_delivery(
            delivery_id=_RUN_DELIVERY,
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id="$thread",
            payload={"msgtype": "m.text", "body": "finished"},
        )

        refused = await alice.approvals.request_approval_failure(
            "approval-1",
            ApprovalFailure(ApprovalFailureKind.ERROR, "entity is unavailable"),
            expected_state="claimed",
            expected_generation=claimed.generation,
            expected_runtime_generation="runtime-a",
        )

        assert refused is None
        retained = await alice.approvals.approval_continuation("approval-1")
        assert retained is not None
        assert retained.state == "claimed"

    async def test_permanently_failed_final_can_settle_approval_ownership(self, alice: PrincipalStore) -> None:
        """A definitive Matrix refusal is terminal for its paused-run owner too."""
        await self.admit_sources(alice)
        await paused_for_approval(alice, self.continuation())
        claimed = await claim_continuation(alice, "approval-1", runtime_generation="runtime-a")
        assert claimed is not None
        await alice.enqueue_matrix_delivery(
            delivery_id=_RUN_DELIVERY,
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id="$thread",
            payload={"msgtype": "m.text", "body": "finished"},
        )
        await alice.claim_matrix_delivery(delivery_id=_RUN_DELIVERY, stage=DeliveryStage.FINAL)
        await alice.record_permanent_matrix_delivery_failure(
            delivery_id=_RUN_DELIVERY,
            stage=DeliveryStage.FINAL,
            reason="matrix event exceeds the hard size limit",
        )

        failing = await alice.approvals.request_approval_failure(
            "approval-1",
            ApprovalFailure(ApprovalFailureKind.ERROR, "final Matrix delivery was permanently refused"),
            expected_state="claimed",
            expected_generation=claimed.generation,
            expected_runtime_generation="runtime-a",
        )

        assert failing is not None
        assert failing.state == "failing"
        assert await alice.approvals.finish_approval_continuation("approval-1") is not None
        assert await alice.approvals.approval_continuation("approval-1") is None
        assert not await alice.is_pending("$source-1")
        assert not await alice.is_pending("$source-2")

    async def test_card_decision_atomically_readies_the_exact_call(self, alice: PrincipalStore) -> None:
        """The card and final call decision become durable in one transaction."""
        await self.admit_sources(alice)
        await paused_for_approval(
            alice,
            replace(self.continuation(state="waiting"), runtime_generation="runtime-a"),
        )
        await self.remember_card(alice)

        recorded = await resolve_card_event(
            alice.approvals,
            room_id=ROOM,
            card_event_id="$approval",
            requested_status="approved",
            reason="Looks safe.",
            metadata=ApprovalDecisionMetadata(),
        )

        assert recorded.recorded is True
        assert recorded.resolution == {
            "approval_id": "approval-card-1",
            "tool_name": "shell",
            "approvable": False,
            "resolved_by": None,
            "body": "Approved: shell",
            "approval_provenance": {"kind": "once"},
            "status": "approved",
            "resolution_reason": "Looks safe.",
            "continuation_id": "approval-1",
            "continuation_generation": 0,
            "tool_call_id": "call-1",
        }
        assert recorded.continuation_ready is True
        assert recorded.source_event_ids == ("$source-1", "$source-2")
        continuation = await alice.approvals.approval_continuation_for_source("$source-1")
        assert continuation is not None
        assert continuation.state == "ready"
        assert continuation.calls[0].decision is ApprovalDecision.APPROVED
        assert continuation.calls[0].reason == "Looks safe."

        terminal = await alice.load_matrix_delivery(
            delivery_id="approval-card-1",
            stage=DeliveryStage.FINAL,
        )
        assert terminal is not None
        assert terminal.event_type == "io.mindroom.tool_approval"
        assert terminal.edits_event_id == "$approval"
        assert terminal.payload == {
            **recorded.resolution,
            "io.mindroom.delivery_id": {
                "principal": "agent@alice",
                "delivery_id": "approval-card-1",
                "stage": "final",
            },
        }
        assert terminal.attempted is False

    async def test_terminal_edit_acknowledgement_retires_card_and_completed_delivery(
        self,
        alice: PrincipalStore,
    ) -> None:
        """The tombstone replaces completed approval-domain and transport ownership."""
        await self.admit_sources(alice)
        await paused_for_approval(
            alice,
            replace(self.continuation(state="waiting"), runtime_generation="runtime-a"),
        )
        await self.remember_card(alice)
        await resolve_card_event(
            alice.approvals,
            room_id=ROOM,
            card_event_id="$approval",
            requested_status="denied",
            reason="Unsafe.",
            metadata=ApprovalDecisionMetadata(),
        )

        assert (
            await alice.approvals.retire_approval_card(
                delivery_id="approval-card-1",
            )
            is False
        )
        assert (
            await alice.claim_matrix_delivery(
                delivery_id="approval-card-1",
                stage=DeliveryStage.FINAL,
            )
            is not None
        )
        await alice.acknowledge_matrix_delivery(
            delivery_id="approval-card-1",
            stage=DeliveryStage.FINAL,
            event_id="$terminal-edit",
            delivered_projections=(),
        )

        assert (
            await alice.approvals.retire_approval_card(
                delivery_id="approval-card-1",
            )
            is True
        )
        assert await pending_card(alice.approvals, room_id=ROOM, card_event_id="$approval") is None
        assert await card_is_terminal(alice.approvals, room_id=ROOM, card_event_id="$approval") is True
        initial = await alice.load_matrix_delivery(
            delivery_id="approval-card-1",
            stage=DeliveryStage.INITIAL,
        )
        terminal = await alice.load_matrix_delivery(
            delivery_id="approval-card-1",
            stage=DeliveryStage.FINAL,
        )
        assert initial is None
        assert terminal is None

    async def test_late_approval_atomically_expires_the_call_and_card(self, alice: PrincipalStore) -> None:
        """A click at or after the exact deadline cannot authorize execution."""
        await self.admit_sources(alice)
        expired = replace(
            self.continuation(state="waiting"),
            calls=(replace(self.continuation(state="waiting").calls[0], expires_at_ns=1),),
            runtime_generation="runtime-a",
        )
        await paused_for_approval(alice, expired)
        await self.remember_card(alice)

        recorded = await resolve_card_event(
            alice.approvals,
            room_id=ROOM,
            card_event_id="$approval",
            requested_status="approved",
            reason=None,
            metadata=ApprovalDecisionMetadata(resolved_by=ALICE),
        )

        assert recorded.recorded is True
        assert recorded.resolution == {
            "approval_id": "approval-card-1",
            "tool_name": "shell",
            "approvable": False,
            "status": "expired",
            "body": "Expired: shell",
            "resolution_reason": "Tool approval request timed out.",
            "resolved_by": None,
            "continuation_id": "approval-1",
            "continuation_generation": 0,
            "tool_call_id": "call-1",
        }
        continuation = await alice.approvals.approval_continuation_for_source("$source-1")
        assert continuation is not None
        assert continuation.state == "ready"
        assert continuation.calls[0].decision is ApprovalDecision.EXPIRED

    async def test_late_denial_atomically_expires_the_call_and_visible_card(self, alice: PrincipalStore) -> None:
        """A denial crossing the exact deadline must display the durable expiry winner."""
        await self.admit_sources(alice)
        expired = replace(
            self.continuation(state="waiting"),
            calls=(replace(self.continuation(state="waiting").calls[0], expires_at_ns=1),),
            runtime_generation="runtime-a",
        )
        await paused_for_approval(alice, expired)
        await self.remember_card(alice)

        recorded = await resolve_card_event(
            alice.approvals,
            room_id=ROOM,
            card_event_id="$approval",
            requested_status="denied",
            reason="Unsafe.",
            metadata=ApprovalDecisionMetadata(resolved_by=ALICE),
        )

        assert recorded.recorded is True
        assert recorded.resolution == {
            "approval_id": "approval-card-1",
            "tool_name": "shell",
            "approvable": False,
            "status": "expired",
            "body": "Expired: shell",
            "resolution_reason": "Tool approval request timed out.",
            "resolved_by": None,
            "continuation_id": "approval-1",
            "continuation_generation": 0,
            "tool_call_id": "call-1",
        }

    async def test_unacknowledged_card_deadline_expires_without_abandoning_unknown_send(
        self,
        journal_store: EventJournalStore,
        alice: PrincipalStore,
    ) -> None:
        """A card whose send has an unknown outcome cannot strand the call or lose its terminal edit."""
        router = journal_store.principal("router@shared")
        await self.admit_sources(alice)
        expired = replace(
            self.continuation(state="waiting"),
            calls=(replace(self.continuation(state="waiting").calls[0], expires_at_ns=1),),
            runtime_generation="runtime-a",
        )
        await paused_for_approval(alice, expired)
        assert await router.approvals.reserve_reply_cards(
            continuation_principal_id="agent@alice",
            continuation_id="approval-1",
            expected_generation=0,
            cards=(
                ApprovalCardReservation(
                    delivery_id="approval-card-1",
                    tool_call_id="call-1",
                    event_type="io.mindroom.tool_approval",
                    approver_user_id="@user:example.org",
                    approvable=True,
                    payload={
                        "approval_id": "approval-card-1",
                        "continuation_id": "approval-1",
                        "continuation_generation": 0,
                        "tool_call_id": "call-1",
                        "tool_name": "shell",
                        "status": "pending",
                    },
                ),
            ),
        )
        assert await router.claim_matrix_delivery(
            delivery_id="approval-card-1",
            stage=DeliveryStage.INITIAL,
        )

        recorded = await router.approvals.resolve_approval_call(
            CallKey("approval-1", 0, "call-1"),
            requested_status="expired",
            reason=None,
        )

        assert recorded.recorded is True
        assert recorded.resolution is not None
        assert recorded.resolution["status"] == "expired"
        continuation = await alice.approvals.approval_continuation("approval-1")
        assert continuation is not None
        assert continuation.state == "ready"
        assert continuation.calls[0].decision is ApprovalDecision.EXPIRED
        initial = await router.load_matrix_delivery(
            delivery_id="approval-card-1",
            stage=DeliveryStage.INITIAL,
        )
        assert initial is not None
        assert initial.attempted is True
        assert initial.acknowledged_event_id is None
        assert (
            await router.claim_matrix_delivery(
                delivery_id="approval-card-1",
                stage=DeliveryStage.FINAL,
            )
            is None
        )

        await router.acknowledge_matrix_delivery(
            delivery_id="approval-card-1",
            stage=DeliveryStage.INITIAL,
            event_id="$approval",
            delivered_projections=(),
        )
        terminal = await router.claim_matrix_delivery(
            delivery_id="approval-card-1",
            stage=DeliveryStage.FINAL,
        )
        assert terminal is not None
        assert terminal.edits_event_id == "$approval"

    async def test_approval_cannot_authorize_a_failure_fenced_continuation(self, alice: PrincipalStore) -> None:
        """A late click terminalizes the card but cannot approve work fenced for failure."""
        await self.admit_sources(alice)
        waiting = replace(self.continuation(state="waiting"), runtime_generation="runtime-a")
        await paused_for_approval(alice, waiting)
        await self.remember_card(alice)
        failing = await alice.approvals.request_approval_failure(
            waiting.approval_id,
            ApprovalFailure(ApprovalFailureKind.ERROR, "Approval publication failed safely."),
            expected_state="waiting",
        )
        assert failing is not None

        recorded = await resolve_card_event(
            alice.approvals,
            room_id=ROOM,
            card_event_id="$approval",
            requested_status="approved",
            reason=None,
            metadata=ApprovalDecisionMetadata(resolved_by=ALICE),
        )

        assert recorded.recorded is True
        assert recorded.continuation_ready is False
        assert recorded.resolution == {
            "approval_id": "approval-card-1",
            "tool_name": "shell",
            "approvable": False,
            "status": "denied",
            "body": "Denied: shell",
            "resolution_reason": "Approval publication failed safely.",
            "resolved_by": None,
            "continuation_id": "approval-1",
            "continuation_generation": 0,
            "tool_call_id": "call-1",
        }
        continuation = await alice.approvals.approval_continuation_for_source("$source-1")
        assert continuation is not None
        assert continuation.state == "failing"
        assert continuation.calls[0].decision is ApprovalDecision.DENIED
        assert continuation.calls[0].reason == "Approval publication failed safely."

    async def test_duplicate_card_decision_preserves_the_first_winner(self, alice: PrincipalStore) -> None:
        """A later reaction can redeliver but never reverse the stored decision."""
        await self.admit_sources(alice)
        await paused_for_approval(
            alice,
            replace(self.continuation(state="waiting"), runtime_generation="runtime-a"),
        )
        await self.remember_card(alice)
        await resolve_card_event(
            alice.approvals,
            room_id=ROOM,
            card_event_id="$approval",
            requested_status="approved",
            reason=None,
            metadata=ApprovalDecisionMetadata(),
        )

        duplicate = await resolve_card_event(
            alice.approvals,
            room_id=ROOM,
            card_event_id="$approval",
            requested_status="denied",
            reason="Changed my mind.",
            metadata=ApprovalDecisionMetadata(),
        )

        assert duplicate.recorded is False
        assert duplicate.resolution == {
            "approval_id": "approval-card-1",
            "tool_name": "shell",
            "approvable": False,
            "resolved_by": None,
            "body": "Approved: shell",
            "approval_provenance": {"kind": "once"},
            "status": "approved",
            "continuation_id": "approval-1",
            "continuation_generation": 0,
            "tool_call_id": "call-1",
        }

    async def test_finish_requires_acknowledged_final_before_releasing_sources(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A paused run cannot disappear before its frozen final answer is visible."""
        await self.admit_sources(alice)
        paused = await paused_for_approval(alice, self.continuation())
        assert paused is not None
        assert paused.span_id is not None
        await claim_continuation(alice, "approval-1", runtime_generation="runtime-a")

        assert await alice.approvals.finish_approval_continuation("approval-1") is None
        assert await alice.is_pending("$source-1")
        assert await alice.is_pending("$source-2")

        await alice.enqueue_matrix_delivery(
            delivery_id=_RUN_DELIVERY,
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id="$thread",
            payload=text("finished"),
            edits_event_id="$waiting",
        )
        await alice.claim_matrix_delivery(delivery_id=_RUN_DELIVERY, stage=DeliveryStage.FINAL)
        await alice.acknowledge_matrix_delivery(
            delivery_id=_RUN_DELIVERY,
            stage=DeliveryStage.FINAL,
            event_id="$finished",
            delivered_projections=(),
        )

        effects = await alice.approvals.finish_approval_continuation("approval-1")
        assert effects is not None
        # A claim that waited for the approval to end, such as an edit's regeneration, retries.
        span = await alice.replies.span(paused.span_id)
        assert span is not None
        assert ApprovalEnded(span.reply_id) in effects
        assert await alice.approvals.approval_continuation_for_source("$source-1") is None
        assert not await alice.is_pending("$source-1")
        assert not await alice.is_pending("$source-2")

    async def test_release_hands_interrupted_sources_back_to_replay(self, alice: PrincipalStore) -> None:
        """A run a restart cut short gives its still-pending sources back to ordinary replay as a fresh attempt."""
        await self.admit_sources(alice)
        paused = await paused_for_approval(alice, self.continuation())
        assert paused is not None
        assert paused.span_id is not None
        claimed = await claim_continuation(alice, "approval-1", runtime_generation="runtime-a")
        assert claimed is not None

        # Only a fenced continuation can be released; a live claim may still be running.
        assert (
            await alice.approvals.release_approval_continuation("approval-1", expected_generation=claimed.generation)
            is None
        )
        failing = await alice.approvals.request_approval_failure(
            "approval-1",
            ApprovalFailure(ApprovalFailureKind.INTERRUPTED),
            expected_state="claimed",
            expected_generation=claimed.generation,
            expected_runtime_generation="runtime-a",
        )
        assert failing is not None

        effects = await alice.approvals.release_approval_continuation(
            "approval-1",
            expected_generation=failing.generation,
        )
        assert effects is not None
        span = await alice.replies.span(paused.span_id)
        assert span is not None
        assert ApprovalEnded(span.reply_id) in effects

        assert await alice.approvals.approval_continuation("approval-1") is None
        assert await alice.approvals.approval_continuation_for_source("$source-1") is None
        # No card shows its calls, so they went with it.
        assert (
            await alice._backend.read(
                lambda transaction: transaction.fetchall("SELECT owner_id FROM approval_calls"),
            )
            == ()
        )
        # Both sources are ordinary pending work again, even for the runtime that claimed them.
        replayable = await alice.pending(runtime_generation="runtime-a")
        assert [event.event_id for event in replayable] == ["$source-1", "$source-2"]

    async def test_release_refuses_once_a_final_exists(self, alice: PrincipalStore) -> None:
        """A FINAL already owes the reply its terminal text, so the continuation settles instead."""
        await self.admit_sources(alice)
        await paused_for_approval(alice, self.continuation())
        claimed = await claim_continuation(alice, "approval-1", runtime_generation="runtime-a")
        assert claimed is not None
        failing = await alice.approvals.request_approval_failure(
            "approval-1",
            ApprovalFailure(ApprovalFailureKind.INTERRUPTED),
            expected_state="claimed",
            expected_generation=claimed.generation,
            expected_runtime_generation="runtime-a",
        )
        assert failing is not None
        await alice.enqueue_matrix_delivery(
            delivery_id=_RUN_DELIVERY,
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id="$thread",
            payload=text("interrupted"),
            edits_event_id="$waiting",
        )

        assert (
            await alice.approvals.release_approval_continuation("approval-1", expected_generation=failing.generation)
            is None
        )
        assert await alice.approvals.approval_continuation("approval-1") is not None

    async def test_finish_serializes_with_responder_departure(
        self,
        rival_stores: RivalStores,
    ) -> None:
        """Terminal completion locks its continuation before settling sources."""
        responder = rival_stores.first.principal("agent@alice")
        await admit_room_membership(responder, ROOM, "join")
        await self.admit_sources(responder)
        await paused_for_approval(responder, self.continuation())
        await claim_continuation(responder, "approval-1", runtime_generation="runtime-a")
        await responder.enqueue_matrix_delivery(
            delivery_id=_RUN_DELIVERY,
            stage=DeliveryStage.FINAL,
            room_id=ROOM,
            thread_id="$thread",
            payload=text("finished"),
            edits_event_id="$waiting",
        )
        await responder.claim_matrix_delivery(delivery_id=_RUN_DELIVERY, stage=DeliveryStage.FINAL)
        await responder.acknowledge_matrix_delivery(
            delivery_id=_RUN_DELIVERY,
            stage=DeliveryStage.FINAL,
            event_id="$finished",
            delivered_projections=(),
        )
        source_settled = threading.Event()
        release_finish = threading.Event()
        departure_finished = threading.Event()

        def pause_after_source_settlement() -> None:
            source_settled.set()
            assert release_finish.wait(SETTLE_TIMEOUT_SECONDS), "continuation completion was never released"

        finishing = EventJournalStore(
            backend=_PausingBackend(
                rival_stores.first.backend,
                pause_after_source_settlement,
                statement_matches=lambda sql: "UPDATE journal_events" in sql and "event_id =" in sql,
            ),
            approval_signals=rival_stores.first.approval_signals,
        ).principal("agent@alice")
        finish = asyncio.create_task(finishing.approvals.finish_approval_continuation("approval-1"))
        try:
            await asyncio.to_thread(source_settled.wait, SETTLE_TIMEOUT_SECONDS)
            assert source_settled.is_set(), "completion never settled its first source"
            departure = asyncio.create_task(
                admit_room_membership(
                    rival_stores.second.principal("agent@alice"),
                    ROOM,
                    "leave",
                    source=DepartureSource.REPORTED,
                ),
            )
            departure.add_done_callback(lambda _: departure_finished.set())
            await asyncio.to_thread(
                _watch_until_queued_or_finished,
                rival_stores.database_url,
                rival_stores.racer_application_name,
                departure_finished,
            )
        finally:
            release_finish.set()

        completed, departed = await asyncio.gather(finish, departure)

        assert completed is not None
        assert departed == 1
        assert await responder.approvals.approval_continuation("approval-1") is None
        assert not await responder.is_pending("$source-1")
        assert not await responder.is_pending("$source-2")

    async def test_permanently_unavailable_owner_can_discard_fenced_sources(
        self,
        journal_store: EventJournalStore,
        alice: PrincipalStore,
    ) -> None:
        """Permanent-unavailability cleanup requires its durable terminal notice, answers nothing, and ends the turn."""
        ended: list[EndedApproval] = []
        stop = journal_store.approval_signals.follow_ended_approvals(ended.append)
        await self.admit_sources(alice)
        pending = TurnRecord.create(["$source-1", "$source-2"], completed=False)
        await journal_store.backend.write(
            lambda tx: turn_rows.record_pending_turn(tx, "agent", pending, room_id=ROOM),
        )
        await paused_for_approval(alice, self.continuation(state="waiting"))

        owners = await journal_store.approval_continuations()
        assert [
            (principal, continuation.entity_name, continuation.approval_id) for principal, continuation in owners
        ] == [
            ("agent@alice", "agent", "approval-1"),
        ]

        failing = await alice.approvals.request_approval_failure(
            "approval-1",
            ApprovalFailure(ApprovalFailureKind.ERROR, "agent removed"),
            expected_state="waiting",
        )
        assert failing is not None
        assert (
            await alice.approvals.discard_unavailable_approval_continuation(
                "approval-1",
            )
            is None
        )
        assert await alice.is_pending("$source-1")
        assert await alice.is_pending("$source-2")

        router = journal_store.principal("router@alice")
        delivery_id = await router.approvals.enqueue_unavailable_approval_notice(
            approval_id="approval-1",
            room_id=ROOM,
            thread_id="$thread",
            payload=text("agent removed"),
        )
        assert delivery_id == "approval-unavailable:approval-1:0"
        await router.claim_matrix_delivery(
            delivery_id=delivery_id,
            stage=DeliveryStage.FINAL,
        )
        await router.acknowledge_matrix_delivery(
            delivery_id=delivery_id,
            stage=DeliveryStage.FINAL,
            event_id="$unavailable",
            delivered_projections=(),
        )

        assert (
            await alice.approvals.discard_unavailable_approval_continuation(
                "approval-1",
            )
            is not None
        )
        assert await alice.approvals.approval_continuation("approval-1") is None
        assert not await alice.is_pending("$source-1")
        assert not await alice.is_pending("$source-2")
        record = await journal_store.backend.read(lambda tx: turn_rows.get_turn_record(tx, "agent", "$source-1"))
        assert record is not None
        assert not record.completed
        # The approval's end names the paused turn and the state the discard left its reply in.
        await asyncio.sleep(0)
        stop()
        assert [(approval.continuation.turn_id, approval.reply_state) for approval in ended] == [
            ("turn-paused", ReplyState.FAILED),
        ]

    async def test_unavailable_cleanup_does_not_wait_for_the_departure_of_the_notice_poster(
        self,
        rival_stores: RivalStores,
    ) -> None:
        """Cleanup after an acknowledged notice neither waits for nor is undone by the departure of its poster."""
        responder = rival_stores.first.principal("agent@alice")
        router = rival_stores.first.principal("poster@alice")
        await admit_room_membership(router, ROOM, "join")
        await self.admit_sources(responder)
        await paused_for_approval(
            responder,
            replace(self.continuation(state="waiting"), runtime_generation="runtime-a"),
        )
        await self.remember_card(router)
        assert (
            await responder.approvals.request_approval_failure(
                "approval-1",
                ApprovalFailure(ApprovalFailureKind.ERROR, "agent removed"),
                expected_state="waiting",
                expected_runtime_generation=None,
            )
            is not None
        )
        delivery_id = await router.approvals.enqueue_unavailable_approval_notice(
            approval_id="approval-1",
            room_id=ROOM,
            thread_id="$thread",
            payload=text("agent removed"),
        )
        assert delivery_id is not None
        assert await router.claim_matrix_delivery(delivery_id=delivery_id, stage=DeliveryStage.FINAL) is not None
        await router.acknowledge_matrix_delivery(
            delivery_id=delivery_id,
            stage=DeliveryStage.FINAL,
            event_id="$unavailable",
            delivered_projections=(),
        )

        membership_locked = threading.Event()
        release_departure = threading.Event()
        cleanup_finished = threading.Event()

        def pause_after_membership_lock() -> None:
            membership_locked.set()
            assert release_departure.wait(SETTLE_TIMEOUT_SECONDS), "router departure was never released"

        departing = EventJournalStore(
            backend=_PausingBackend(
                rival_stores.second.backend,
                pause_after_membership_lock,
                statement_matches=lambda sql: "INSERT INTO room_membership" in sql,
            ),
            approval_signals=rival_stores.second.approval_signals,
        ).principal("poster@alice")
        departure = asyncio.create_task(admit_room_membership(departing, ROOM, "leave", source=DepartureSource.LOCAL))
        try:
            await asyncio.to_thread(membership_locked.wait, SETTLE_TIMEOUT_SECONDS)
            assert membership_locked.is_set(), "departure never locked router membership"
            cleanup = asyncio.create_task(
                responder.approvals.discard_unavailable_approval_continuation(
                    "approval-1",
                ),
            )
            cleanup.add_done_callback(lambda _: cleanup_finished.set())
            await asyncio.to_thread(
                _watch_until_queued_or_finished,
                rival_stores.database_url,
                rival_stores.racer_application_name,
                cleanup_finished,
            )
        finally:
            release_departure.set()

        departed, discarded = await asyncio.gather(departure, cleanup)

        assert departed == 1
        assert discarded is not None

    async def test_notice_acknowledged_in_an_earlier_membership_still_discards_sources(
        self,
        journal_store: EventJournalStore,
        alice: PrincipalStore,
    ) -> None:
        """An acknowledged notice stands after the account that posted it left and rejoined the room."""
        await self.admit_sources(alice)
        await paused_for_approval(alice, self.continuation(state="waiting"))
        assert (
            await alice.approvals.request_approval_failure(
                "approval-1",
                ApprovalFailure(ApprovalFailureKind.ERROR, "agent removed"),
                expected_state="waiting",
            )
            is not None
        )

        router = journal_store.principal("poster@alice")
        delivery_id = "approval-unavailable:approval-1:0"
        assert (
            await router.enqueue_matrix_delivery(
                delivery_id=delivery_id,
                stage=DeliveryStage.FINAL,
                room_id=ROOM,
                thread_id="$thread",
                payload=text("agent removed"),
            )
            is not None
        )
        assert (
            await router.claim_matrix_delivery(
                delivery_id=delivery_id,
                stage=DeliveryStage.FINAL,
            )
            is not None
        )
        await admit_room_membership(router, ROOM, "leave", source=DepartureSource.LOCAL)
        await admit_room_membership(router, ROOM, "join")
        await router.acknowledge_matrix_delivery(
            delivery_id=delivery_id,
            stage=DeliveryStage.FINAL,
            event_id="$stale-unavailable",
            delivered_projections=(),
        )

        assert (
            await alice.approvals.discard_unavailable_approval_continuation(
                "approval-1",
            )
            is not None
        )
        assert await alice.approvals.approval_continuation("approval-1") is None
        assert not await alice.is_pending("$source-1")
        assert not await alice.is_pending("$source-2")

    async def test_continuation_owner_scans_are_cursor_paginated(
        self,
        journal_store: EventJournalStore,
        alice: PrincipalStore,
    ) -> None:
        """Unavailable-owner scans visit a bounded page and resume after its final approval."""
        for index in range(5):
            source_event_id = f"$page-source-{index}"
            await admit(alice, source_event_id, ts=2_000 + index)
            continuation = replace(
                self.continuation(state="waiting"),
                approval_id=f"approval-page-{index}",
                entity_name="removed" if index != 2 else "configured",
                response_event_id=f"$waiting-{index}",
                sources=ResponseSources((source_event_id,), (source_event_id,)),
                final_delivery_id=source_event_id,
            )
            assert await paused_for_approval(alice, continuation) == continuation

        first = await journal_store.approval_continuations(limit=2)
        second = await journal_store.approval_continuations(limit=2, after=first[-1][1].approval_id)
        third = await journal_store.approval_continuations(limit=2, after=second[-1][1].approval_id)
        pages = [[continuation.approval_id for _principal, continuation in page] for page in (first, second, third)]
        assert pages == [
            ["approval-page-0", "approval-page-1"],
            ["approval-page-2", "approval-page-3"],
            ["approval-page-4"],
        ]
        # Each continuation's entity is its paused reply's.
        assert [continuation.entity_name for page in (first, second, third) for _principal, continuation in page] == [
            "removed",
            "removed",
            "configured",
            "removed",
            "removed",
        ]

    async def test_room_departure_discards_a_paused_reply_with_the_calls_no_card_shows(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A paused reply the responder's departure deletes takes the calls no live card shows with it."""
        await self.admit_sources(alice)
        await paused_for_approval(
            alice,
            replace(self.continuation(state="waiting"), runtime_generation="runtime-a"),
        )

        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.REPORTED)

        assert await alice.approvals.approval_continuation("approval-1") is None
        assert (
            await alice._backend.read(
                lambda transaction: transaction.fetchall("SELECT owner_id FROM approval_calls"),
            )
            == ()
        )

    async def test_the_approval_signals_follow_a_paused_reply_from_its_pause_to_its_departure(
        self,
        journal_store: EventJournalStore,
        alice: PrincipalStore,
    ) -> None:
        """A pause reports its paused reply as it commits, and the responder's departure reports its end as it commits."""
        changes: list[object] = []
        stop = journal_store.approval_signals.follow_paused_replies(
            alice.principal_id,
            paused=changes.append,
            ended=changes.append,
        )
        await self.admit_sources(alice)
        await paused_for_approval(
            alice,
            replace(self.continuation(state="waiting"), runtime_generation="runtime-a"),
        )
        assert changes == [PausedReply(alice.principal_id, "approval-1", ROOM, "$thread")]

        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.REPORTED)

        assert changes[1:] == ["approval-1"]
        stop()

    async def test_a_store_loads_the_paused_replies_the_journal_holds(
        self,
        journal_database: Callable[[], EventJournalStore],
    ) -> None:
        """A store opened over a journal reports the replies paused there once it loads them, as a restart does."""
        alice = journal_database().principal("agent@alice")
        await self.admit_sources(alice)
        await paused_for_approval(alice, self.continuation(state="waiting"))
        reopened = journal_database()
        await reopened.load_approval_signals()
        paused: list[PausedReply] = []

        reopened.approval_signals.follow_paused_replies(
            "agent@alice",
            paused=paused.append,
            ended=lambda _approval_id: None,
        )

        assert paused == [PausedReply("agent@alice", "approval-1", ROOM, "$thread")]

    async def test_room_departure_discards_continuation_and_cards_with_its_sources(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A membership fence cannot leave a continuation pointing at settled room work."""
        await self.admit_sources(alice)
        await paused_for_approval(
            alice,
            replace(self.continuation(state="waiting"), runtime_generation="runtime-a"),
        )
        await self.remember_card(alice)

        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.REPORTED)

        assert await alice.approvals.approval_continuation("approval-1") is None
        assert not await alice.is_pending("$source-1")
        assert not await alice.is_pending("$source-2")
        assert await alice.approvals.pending_approval_cards(room_id=ROOM) == ()

    async def test_room_departure_terminalizes_router_owned_cards_before_discarding_the_continuation(
        self,
        journal_store: EventJournalStore,
        alice: PrincipalStore,
    ) -> None:
        """The responder's membership fence must preserve the router's visible card cleanup debt."""
        router = journal_store.principal("router@shared")
        await self.admit_sources(alice)
        await paused_for_approval(
            alice,
            replace(self.continuation(state="waiting"), runtime_generation="runtime-a"),
        )
        await self.remember_card(router)

        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.REPORTED)

        assert await alice.approvals.approval_continuation("approval-1") is None
        stored = await pending_card(router.approvals, room_id=ROOM, card_event_id="$approval")
        assert stored is not None
        assert stored.decided
        resolution = await terminal_edit(router, stored.delivery_id)
        assert resolution["status"] == "expired"
        assert resolution["resolution_reason"] == "Requesting agent left the room."

    async def test_a_decided_card_retires_once_matrix_refused_its_terminal_edit(self, alice: PrincipalStore) -> None:
        """No edit can ever reach a card whose terminal edit Matrix refused for good, so the card retires."""
        await self.admit_sources(alice)
        await paused_for_approval(alice, replace(self.continuation(state="waiting"), runtime_generation="runtime-a"))
        await self.remember_card(alice)
        await resolve_card_event(
            alice.approvals,
            room_id=ROOM,
            card_event_id="$approval",
            requested_status="denied",
            reason="Unsafe.",
            metadata=ApprovalDecisionMetadata(),
        )
        assert await alice.claim_matrix_delivery(delivery_id="approval-card-1", stage=DeliveryStage.FINAL)
        assert await alice.approvals.retire_approval_card(delivery_id="approval-card-1") is False

        await alice.record_permanent_matrix_delivery_failure(
            delivery_id="approval-card-1",
            stage=DeliveryStage.FINAL,
            reason="matrix event exceeds the hard size limit",
        )

        assert await alice.approvals.retire_approval_card(delivery_id="approval-card-1") is True
        assert await card_is_terminal(alice.approvals, room_id=ROOM, card_event_id="$approval") is True

    async def test_a_decided_card_retires_once_matrix_refused_the_card(self, alice: PrincipalStore) -> None:
        """A decided card Matrix refused to post can never be edited, so it retires instead of holding its reply."""
        await self.admit_sources(alice)
        await paused_for_approval(alice, replace(self.continuation(state="waiting"), runtime_generation="runtime-a"))
        await self.reserve_card(alice)
        await alice.approvals.resolve_approval_call(
            CallKey("approval-1", 0, "call-1"),
            requested_status="denied",
            reason="Unsafe.",
            metadata=ApprovalDecisionMetadata(),
        )
        assert await alice.approvals.retire_approval_card(delivery_id="approval-card-1") is False

        await alice.record_permanent_matrix_delivery_failure(
            delivery_id="approval-card-1",
            stage=DeliveryStage.INITIAL,
            reason="matrix event exceeds the hard size limit",
        )

        assert await alice.approvals.retire_approval_card(delivery_id="approval-card-1") is True
        assert await alice.approvals.pending_approval_cards(room_id=ROOM) == ()

    async def test_a_departed_responders_call_lives_until_its_card_retires(
        self,
        journal_store: EventJournalStore,
        alice: PrincipalStore,
    ) -> None:
        """The router's card keeps the decision a departure gave its call until the card retires, then the call goes."""
        router = journal_store.principal("router@shared")
        await self.admit_sources(alice)
        await paused_for_approval(alice, replace(self.continuation(state="waiting"), runtime_generation="runtime-a"))
        await self.remember_card(router)
        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.REPORTED)

        async def calls() -> list[tuple[object, object]]:
            rows = await router._backend.read(
                lambda transaction: transaction.fetchall("SELECT owner_id, decision FROM approval_calls"),
            )
            return [(row["owner_id"], row["decision"]) for row in rows]

        assert await alice.approvals.approval_continuation("approval-1") is None
        assert await calls() == [("approval-1", "expired")]
        assert await router.claim_matrix_delivery(delivery_id="approval-card-1", stage=DeliveryStage.FINAL)
        await router.acknowledge_matrix_delivery(
            delivery_id="approval-card-1",
            stage=DeliveryStage.FINAL,
            event_id="$terminal-edit",
            delivered_projections=(),
        )

        assert await router.approvals.retire_approval_card(delivery_id="approval-card-1") is True
        assert await calls() == []

    async def test_room_departure_retires_router_card_after_terminal_ack_crash(
        self,
        journal_store: EventJournalStore,
        alice: PrincipalStore,
    ) -> None:
        """A responder departure preserves a terminal card whose domain retirement crashed."""
        router = journal_store.principal("router@shared")
        await self.admit_sources(alice)
        await paused_for_approval(
            alice,
            replace(self.continuation(state="waiting"), runtime_generation="runtime-a"),
        )
        await self.remember_card(router)
        await resolve_card_event(
            router.approvals,
            room_id=ROOM,
            card_event_id="$approval",
            requested_status="denied",
            reason="Unsafe.",
            metadata=ApprovalDecisionMetadata(),
        )
        assert await router.claim_matrix_delivery(
            delivery_id="approval-card-1",
            stage=DeliveryStage.FINAL,
        )
        await router.acknowledge_matrix_delivery(
            delivery_id="approval-card-1",
            stage=DeliveryStage.FINAL,
            event_id="$terminal-edit",
            delivered_projections=(),
        )

        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.REPORTED)

        assert await alice.approvals.approval_continuation("approval-1") is None
        assert await router.approvals.pending_approval_cards(room_id=ROOM) == ()
        assert await card_is_terminal(router.approvals, room_id=ROOM, card_event_id="$approval") is True

    async def test_room_departure_retires_router_cards_that_were_never_attempted(
        self,
        journal_store: EventJournalStore,
        alice: PrincipalStore,
    ) -> None:
        """A provably invisible card cannot turn into a standalone terminal event after departure."""
        router = journal_store.principal("router@shared")
        await self.admit_sources(alice)
        await paused_for_approval(
            alice,
            replace(self.continuation(state="waiting"), runtime_generation="runtime-a"),
        )
        assert await router.approvals.reserve_reply_cards(
            continuation_principal_id="agent@alice",
            continuation_id="approval-1",
            expected_generation=0,
            cards=(
                ApprovalCardReservation(
                    delivery_id="approval-card-1",
                    tool_call_id="call-1",
                    event_type="io.mindroom.tool_approval",
                    approver_user_id="@user:example.org",
                    approvable=True,
                    payload={
                        "approval_id": "approval-card-1",
                        "continuation_id": "approval-1",
                        "continuation_generation": 0,
                        "tool_call_id": "call-1",
                        "status": "pending",
                    },
                ),
            ),
        )

        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.REPORTED)

        assert await alice.approvals.approval_continuation("approval-1") is None
        assert await router.approvals.pending_approval_cards(room_id=ROOM) == ()
        assert (
            await router.load_matrix_delivery(
                delivery_id="approval-card-1",
                stage=DeliveryStage.INITIAL,
            )
            is None
        )
        assert (
            await router.load_matrix_delivery(
                delivery_id="approval-card-1",
                stage=DeliveryStage.FINAL,
            )
            is None
        )

    async def test_responder_departure_discards_a_predecided_card_that_never_became_visible(
        self,
        journal_store: EventJournalStore,
        alice: PrincipalStore,
    ) -> None:
        """A reserved INITIAL and FINAL that Matrix never saw cannot outlive their continuation."""
        router = journal_store.principal("router@shared")
        await self.admit_sources(alice)
        await paused_for_approval(
            alice,
            replace(self.continuation(state="waiting"), runtime_generation="runtime-a"),
        )
        assert await router.approvals.reserve_reply_cards(
            continuation_principal_id="agent@alice",
            continuation_id="approval-1",
            expected_generation=0,
            cards=(
                ApprovalCardReservation(
                    delivery_id="approval-card-1",
                    tool_call_id="call-1",
                    event_type="io.mindroom.tool_approval",
                    approver_user_id="@user:example.org",
                    approvable=True,
                    payload={
                        "approval_id": "approval-card-1",
                        "continuation_id": "approval-1",
                        "continuation_generation": 0,
                        "tool_call_id": "call-1",
                        "status": "pending",
                    },
                ),
            ),
        )
        await router.enqueue_matrix_delivery(
            delivery_id="approval-card-1",
            stage=DeliveryStage.FINAL,
            event_type="io.mindroom.tool_approval",
            room_id=ROOM,
            thread_id="$thread",
            payload={"status": "expired"},
        )

        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.REPORTED)

        assert await alice.approvals.approval_continuation("approval-1") is None
        assert await router.approvals.pending_approval_cards(room_id=ROOM) == ()
        assert (
            await router.load_matrix_delivery(
                delivery_id="approval-card-1",
                stage=DeliveryStage.INITIAL,
            )
            is None
        )
        assert (
            await router.load_matrix_delivery(
                delivery_id="approval-card-1",
                stage=DeliveryStage.FINAL,
            )
            is None
        )

    async def test_initial_acknowledgement_revives_a_target_dependent_final(
        self,
        journal_store: EventJournalStore,
        alice: PrincipalStore,
    ) -> None:
        """A late visible card outranks its refusal and restores its terminal edit."""
        router = journal_store.principal("router@shared")
        await self.admit_sources(alice)
        await paused_for_approval(
            alice,
            replace(self.continuation(state="waiting"), runtime_generation="runtime-a"),
        )
        assert await router.approvals.reserve_reply_cards(
            continuation_principal_id="agent@alice",
            continuation_id="approval-1",
            expected_generation=0,
            cards=(
                ApprovalCardReservation(
                    delivery_id="approval-card-1",
                    tool_call_id="call-1",
                    event_type="io.mindroom.tool_approval",
                    approver_user_id="@user:example.org",
                    approvable=True,
                    payload={
                        "approval_id": "approval-card-1",
                        "continuation_id": "approval-1",
                        "continuation_generation": 0,
                        "tool_call_id": "call-1",
                        "tool_name": "shell",
                        "status": "pending",
                    },
                ),
            ),
        )
        assert await router.claim_matrix_delivery(
            delivery_id="approval-card-1",
            stage=DeliveryStage.INITIAL,
        )
        await router.record_permanent_matrix_delivery_failure(
            delivery_id="approval-card-1",
            stage=DeliveryStage.INITIAL,
            reason="matrix event exceeds the hard size limit",
        )

        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.REPORTED)

        terminal = await router.load_matrix_delivery(
            delivery_id="approval-card-1",
            stage=DeliveryStage.FINAL,
        )
        assert terminal is not None
        assert terminal.edits_event_id is None
        assert terminal.permanently_failed
        assert (
            await router.claim_matrix_delivery(
                delivery_id="approval-card-1",
                stage=DeliveryStage.FINAL,
            )
            is None
        )

        await router.acknowledge_matrix_delivery(
            delivery_id="approval-card-1",
            stage=DeliveryStage.INITIAL,
            event_id="$approval",
            delivered_projections=(),
        )

        bound = await router.load_matrix_delivery(
            delivery_id="approval-card-1",
            stage=DeliveryStage.FINAL,
        )
        assert bound is not None
        assert bound.edits_event_id == "$approval"
        assert not bound.permanently_failed
        assert await router.claim_matrix_delivery(
            delivery_id="approval-card-1",
            stage=DeliveryStage.FINAL,
        )

    async def test_sender_departure_wakes_the_responder_continuation_to_fail_closed(
        self,
        journal_store: EventJournalStore,
        alice: PrincipalStore,
    ) -> None:
        """Denying a departed sender's cards must not leave their responder-owned pause hidden forever."""
        router = journal_store.principal("router@shared")
        await self.admit_sources(alice)
        await paused_for_approval(
            alice,
            replace(self.continuation(state="waiting"), runtime_generation="runtime-a"),
        )
        await self.remember_card(router, CARD_SENDER)

        await admit_room_membership(
            journal_store.principal(CARD_SENDER),
            ROOM,
            "leave",
            source=DepartureSource.REPORTED,
        )

        continuation = await alice.approvals.approval_continuation("approval-1")
        assert continuation is not None
        assert continuation.state == "failing"
        assert continuation.failure == ApprovalFailure(ApprovalFailureKind.ERROR, "Approval transport left the room.")
        assert continuation.calls[0].decision is ApprovalDecision.DENIED
        assert continuation.calls[0].reason == "Approval transport left the room."
        assert [event.event_id for event in await alice.pending(runtime_generation="replacement-runtime")] == [
            "$source-1",
        ]
        assert await router.approvals.pending_approval_cards(room_id=ROOM) == ()
        initial = await router.load_matrix_delivery(
            delivery_id="approval-card-1",
            stage=DeliveryStage.INITIAL,
        )
        terminal = await router.load_matrix_delivery(
            delivery_id="approval-card-1",
            stage=DeliveryStage.FINAL,
        )
        assert initial is not None
        assert initial.acknowledged_event_id == "$approval"
        assert terminal is not None
        assert terminal.edits_event_id == "$approval"
        assert terminal.payload["status"] == "denied"
        assert terminal.payload["resolution_reason"] == "Approval transport left the room."

    async def test_card_owner_departure_retires_card_after_terminal_ack_crash(
        self,
        alice: PrincipalStore,
    ) -> None:
        """A card-owner departure completes domain retirement after Matrix already acknowledged it."""
        await self.admit_sources(alice)
        await paused_for_approval(
            alice,
            replace(self.continuation(state="waiting"), runtime_generation="runtime-a"),
        )
        await self.remember_card(alice)
        await resolve_card_event(
            alice.approvals,
            room_id=ROOM,
            card_event_id="$approval",
            requested_status="denied",
            reason="Unsafe.",
            metadata=ApprovalDecisionMetadata(),
        )
        assert await alice.claim_matrix_delivery(
            delivery_id="approval-card-1",
            stage=DeliveryStage.FINAL,
        )
        await alice.acknowledge_matrix_delivery(
            delivery_id="approval-card-1",
            stage=DeliveryStage.FINAL,
            event_id="$terminal-edit",
            delivered_projections=(),
        )

        await admit_room_membership(alice, ROOM, "leave", source=DepartureSource.REPORTED)

        assert await alice.approvals.pending_approval_cards(room_id=ROOM) == ()
        assert await card_is_terminal(alice.approvals, room_id=ROOM, card_event_id="$approval") is True

    async def test_sender_departure_denies_a_card_that_was_never_attempted(
        self,
        journal_store: EventJournalStore,
        alice: PrincipalStore,
    ) -> None:
        """An invisible card is retired while its exact call still records the fail-closed decision."""
        router = journal_store.principal("router@shared")
        await self.admit_sources(alice)
        await paused_for_approval(
            alice,
            replace(self.continuation(state="waiting"), runtime_generation="runtime-a"),
        )
        assert await router.approvals.reserve_reply_cards(
            continuation_principal_id="agent@alice",
            continuation_id="approval-1",
            expected_generation=0,
            cards=(
                ApprovalCardReservation(
                    delivery_id="approval-card-1",
                    tool_call_id="call-1",
                    event_type="io.mindroom.tool_approval",
                    approver_user_id="@user:example.org",
                    approvable=True,
                    payload={
                        "approval_id": "approval-card-1",
                        "continuation_id": "approval-1",
                        "continuation_generation": 0,
                        "tool_call_id": "call-1",
                        "status": "pending",
                    },
                    sender_principal_id=CARD_SENDER,
                ),
            ),
        )

        await admit_room_membership(
            journal_store.principal(CARD_SENDER),
            ROOM,
            "leave",
            source=DepartureSource.REPORTED,
        )

        continuation = await alice.approvals.approval_continuation("approval-1")
        assert continuation is not None
        assert continuation.state == "failing"
        assert continuation.calls[0].decision is ApprovalDecision.DENIED
        assert continuation.calls[0].reason == "Approval transport left the room."
        assert await router.approvals.pending_approval_cards(room_id=ROOM) == ()
        assert (
            await router.load_matrix_delivery(
                delivery_id="approval-card-1",
                stage=DeliveryStage.INITIAL,
            )
            is None
        )
        assert (
            await router.load_matrix_delivery(
                delivery_id="approval-card-1",
                stage=DeliveryStage.FINAL,
            )
            is None
        )


class TestConcurrency:
    """Concurrent conversations must not produce lock failures."""

    async def test_fifty_concurrent_conversations_admit_cleanly(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Fifty concurrent conversations admit cleanly."""

        async def conversation(index: int) -> None:
            for step in range(10):
                inbound, projected = message(
                    f"$c{index:02d}-{step}",
                    ts=1_000 + step,
                    thread_id=f"$thread-{index:02d}",
                )
                await alice.admit(inbound, projected)

        await asyncio.gather(*(conversation(index) for index in range(50)))

        for index in range(50):
            assert len(await bodies(alice, thread_id=f"$thread-{index:02d}")) == 10

    async def test_concurrent_admissions_of_one_event_yield_one_pending(
        self,
        alice: PrincipalStore,
    ) -> None:
        """Concurrent admissions of one event yield one pending."""
        inbound, projected = message("$contended")
        results = await asyncio.gather(*(alice.admit(inbound, projected) for _ in range(8)))

        assert results.count(AdmissionResult.ADMITTED) == 1
        assert [event.event_id for event in await alice.pending()] == ["$contended"]


class TestOffloadedStatementsOutliveTheAwaitThatStartedThem:
    """A cancelled await cannot stop a worker thread, so it must not hand on what that thread is using.

    Every backend statement runs on an owned worker thread no cancellation can
    reach. What each rule below pins is one thing the await was holding while
    the thread ran -- the writer lock, a pooled connection, a connection about
    to be closed -- and that none of them may change hands until the statement
    has actually stopped.

    Nothing here substitutes anything for ``to_thread``: the crash these guard
    against is a real connection being taken away from a real statement, and a
    faked worker has no connection to take away.
    """

    async def test_default_pool_bounds_worker_threads_under_backlog(self) -> None:
        """Blocked journal statements cannot make the pool grow with the backlog."""
        offload = ThreadOffload()
        release = threading.Event()
        work = [offload.submit(release.wait) for _ in range(16)]
        try:
            assert len(offload._executor._threads) <= 8
        finally:
            release.set()
            await offload.drain()
            offload.shutdown()
        assert all(future.result() for future in work)

    async def test_sqlite_connections_use_role_specific_page_caches(self, tmp_path: Path) -> None:
        """Writers keep full durability and readers keep a smaller page cache per worker."""
        backend = SqliteBackend.open(tmp_path / "page-caches.db", publish=ApprovalSignals().publish)

        def settings(transaction: Transaction) -> tuple[str | int, ...]:
            return tuple(
                transaction.fetchall(f"PRAGMA {pragma}")[0][0]
                for pragma in ("cache_size", "synchronous", "journal_mode", "foreign_keys", "busy_timeout")
            )

        try:
            assert await backend.write(settings) == (-65536, 2, "wal", 1, 10_000)
            assert await backend.read(settings) == (-16384, 1, "wal", 1, 10_000)
        finally:
            await backend.close()

    async def test_sqlite_write_commits_while_all_reader_workers_are_busy(self, tmp_path: Path) -> None:
        """A read burst cannot make a journal batch wait for a free worker."""
        backend = SqliteBackend.open(tmp_path / "busy-readers.db", publish=ApprovalSignals().publish)
        reader_workers = 8
        all_reading = threading.Barrier(reader_workers + 1)
        release = threading.Event()

        def read(transaction: Transaction) -> None:
            transaction.fetchall("SELECT 1 FROM room_membership LIMIT 1")
            all_reading.wait(SETTLE_TIMEOUT_SECONDS)
            release.wait()

        try:
            async with asyncio.TaskGroup() as tasks:
                for _ in range(reader_workers):
                    tasks.create_task(backend.read(read))
                try:
                    await asyncio.to_thread(all_reading.wait, SETTLE_TIMEOUT_SECONDS)
                    writing = tasks.create_task(
                        backend.write(lambda tx: tx.execute(_INSERT_MEMBERSHIP, ("agent@alice", ROOM, 1))),
                    )
                    finished, _ = await asyncio.wait({writing}, timeout=SETTLE_TIMEOUT_SECONDS)
                finally:
                    release.set()
            assert writing in finished, "the write waited for a reader worker to become free"
        finally:
            await backend.close()

    async def test_finished_statement_is_released_before_its_completion_is_reported(self) -> None:
        """A worker thread that has not yet dropped its work item keeps nothing the statement used.

        The pool holds each work item until its thread gets back to it, and a
        thread starved of the GIL can take a while. A recovery walk that holds
        one page per install used to find the previous page still alive behind
        that item, a third page where the walk promises two.
        """

        class _Payload:
            pass

        class _RetainingExecutor(ThreadPoolExecutor):
            """Keep every work item, as a thread that has not dropped its own yet does."""

            def __init__(self) -> None:
                super().__init__(max_workers=1)
                self.retained: list[tuple[object, ...]] = []

            def submit(self, fn, /, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
                self.retained.append((fn, args, kwargs))
                return super().submit(fn, *args, **kwargs)

        executor = _RetainingExecutor()
        offload = ThreadOffload(_executor=executor)
        payload = _Payload()
        released = weakref.ref(payload)
        await offload.run(partial(id, payload))
        del payload
        offload.shutdown()

        assert executor.retained
        assert released() is None, "the finished statement's data outlived it behind the pool's work item"

    async def test_cancellation_retrieves_a_completed_worker_failure(self) -> None:
        """The caller keeps cancellation while the worker's failure remains observable."""
        work: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        waiting = asyncio.create_task(settled(work))
        await asyncio.sleep(0)
        waiting.cancel()
        await asyncio.sleep(0)
        worker_error = RuntimeError("worker failed after cancellation")
        work.set_exception(worker_error)

        with pytest.raises(asyncio.CancelledError) as cancellation:
            await waiting

        assert cancellation.value.__cause__ is worker_error

    async def test_closing_the_store_waits_for_a_write_already_on_a_worker_thread(
        self,
        journal_store: EventJournalStore,
    ) -> None:
        """Closing the store must not close the connection a write is executing on.

        Closing is not only a shutdown path -- a bot closes its store on every
        config reload -- so this is a routine edit landing while a turn is
        being written. SQLite answers a connection closed underneath a live
        statement with a segmentation fault rather than an exception, which
        takes the whole process with it.
        """
        running = threading.Event()
        release = threading.Event()

        def busy(transaction: Transaction) -> str:
            transaction.execute(_INSERT_MEMBERSHIP, ("agent@alice", ROOM, 1))
            _hold_the_connection(transaction, running, release)
            return "landed"

        writing = asyncio.create_task(journal_store.backend.write(busy))
        await asyncio.to_thread(running.wait, SETTLE_TIMEOUT_SECONDS)
        closing = asyncio.create_task(journal_store.close())
        closed_early = await _finished_within_grace(closing)
        release.set()
        await closing

        assert not closed_early, "close() returned while a write was still executing on the connection"
        assert await writing == "landed"

    async def test_closing_the_store_waits_for_a_read_already_on_a_worker_thread(
        self,
        journal_store: EventJournalStore,
    ) -> None:
        """A close that drains only the writer leaves the same crash reachable from a read.

        Reads run on their own connections, which ``close()`` closes too, so
        the reader path owns this rule separately from the writer path.
        """
        running = threading.Event()
        release = threading.Event()

        def busy(transaction: Transaction) -> str:
            _hold_the_connection(transaction, running, release)
            return "read"

        reading = asyncio.create_task(journal_store.backend.read(busy))
        await asyncio.to_thread(running.wait, SETTLE_TIMEOUT_SECONDS)
        closing = asyncio.create_task(journal_store.close())
        closed_early = await _finished_within_grace(closing)
        release.set()
        await closing

        assert not closed_early, "close() returned while a read was still executing on the connection"
        assert await reading == "read"

    async def test_reads_keep_one_snapshot_across_a_concurrent_commit(
        self,
        journal_store: EventJournalStore,
    ) -> None:
        """One read cannot combine facts from different commits."""
        await journal_store.backend.write(
            lambda transaction: transaction.execute(
                _INSERT_MEMBERSHIP,
                ("agent@alice", ROOM, 1),
            ),
        )
        first_read = threading.Event()
        writer_committed = threading.Event()

        def read_epoch(transaction: Transaction) -> int:
            row = transaction.fetchone(
                "SELECT membership_epoch FROM room_membership WHERE principal_id = ? AND room_id = ?",
                ("agent@alice", ROOM),
            )
            assert row is not None
            return int(row["membership_epoch"])

        def interleaved_snapshot(transaction: Transaction) -> tuple[int, int]:
            before = read_epoch(transaction)
            first_read.set()
            assert writer_committed.wait(SETTLE_TIMEOUT_SECONDS), "concurrent journal write did not commit"
            assert transaction.fetchset(
                "SELECT principal_id, membership_epoch FROM room_membership WHERE principal_id = ? AND room_id = ?",
                ("agent@alice", ROOM),
            ) == {("agent@alice", before)}
            return before, read_epoch(transaction)

        reading = asyncio.create_task(journal_store.backend.read(interleaved_snapshot))
        try:
            assert await asyncio.to_thread(first_read.wait, SETTLE_TIMEOUT_SECONDS), "the read did not start"
            await journal_store.backend.write(
                lambda transaction: transaction.execute(
                    "UPDATE room_membership SET membership_epoch = ? WHERE principal_id = ? AND room_id = ?",
                    (2, "agent@alice", ROOM),
                ),
            )
        finally:
            writer_committed.set()

        assert await reading == (1, 1)

    async def test_sqlite_close_does_not_borrow_the_saturated_default_executor(
        self,
        tmp_path: Path,
    ) -> None:
        """Shared application workers cannot keep a journal connection open at shutdown."""
        backend = SqliteBackend.open(tmp_path / "dedicated-offload.db", publish=ApprovalSignals().publish)
        await backend.write(lambda transaction: transaction.fetchall("SELECT 1 AS one"))
        await backend.read(lambda transaction: transaction.fetchall("SELECT 1 AS one"))

        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=2))
        release_workers = threading.Event()
        workers_started = (asyncio.Event(), asyncio.Event())

        def occupy_worker(index: int) -> None:
            loop.call_soon_threadsafe(workers_started[index].set)
            release_workers.wait()

        blockers = tuple(loop.run_in_executor(None, occupy_worker, index) for index in range(2))
        await asyncio.gather(*(started.wait() for started in workers_started))
        closing = asyncio.create_task(backend.close())
        try:
            finished, _ = await asyncio.wait({closing}, timeout=SETTLE_TIMEOUT_SECONDS)
        finally:
            release_workers.set()
            await asyncio.gather(*blockers)
            await closing

        assert finished == {closing}, "SQLite close waited for an unrelated default-executor worker"

    async def test_cancelled_sqlite_close_still_finishes_owned_teardown(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Cancelling one waiter cannot abandon the backend's connection close."""
        backend = SqliteBackend.open(tmp_path / "cancelled-close.db", publish=ApprovalSignals().publish)
        running = threading.Event()
        release = threading.Event()
        close_started = asyncio.Event()
        real_drain = ThreadOffload.drain

        async def observe_drain(offload: ThreadOffload) -> None:
            if offload is backend._offload:
                close_started.set()
            await real_drain(offload)

        monkeypatch.setattr(ThreadOffload, "drain", observe_drain)

        def busy(transaction: Transaction) -> str:
            _hold_the_connection(transaction, running, release)
            return "read"

        reading = asyncio.create_task(backend.read(busy))
        await asyncio.to_thread(running.wait, SETTLE_TIMEOUT_SECONDS)
        closing = asyncio.create_task(backend.close())
        await close_started.wait()
        closing.cancel()
        returned_early = await _finished_within_grace(closing)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await closing
        assert await reading == "read"
        await backend.close()

        try:
            backend._writer.execute("SELECT 1")
        except sqlite3.ProgrammingError:
            writer_closed = True
        else:
            writer_closed = False
            backend._writer.close()

        assert not returned_early, "the cancelled close waiter returned before owned teardown finished"
        assert writer_closed, "a cancelled close left the SQLite writer connection open"

    async def test_concurrent_sqlite_close_waits_for_owned_teardown(
        self,
        tmp_path: Path,
    ) -> None:
        """Every close caller waits for the one teardown already in progress."""
        backend = SqliteBackend.open(tmp_path / "concurrent-close.db", publish=ApprovalSignals().publish)
        running = threading.Event()
        release = threading.Event()

        def busy(transaction: Transaction) -> str:
            _hold_the_connection(transaction, running, release)
            return "read"

        reading = asyncio.create_task(backend.read(busy))
        await asyncio.to_thread(running.wait, SETTLE_TIMEOUT_SECONDS)
        first_close = asyncio.create_task(backend.close())
        second_close = asyncio.create_task(backend.close())
        second_returned_early = await _finished_within_grace(second_close)
        release.set()
        await asyncio.gather(first_close, second_close)

        assert await reading == "read"
        assert not second_returned_early, "a concurrent close returned before the owned teardown finished"

    async def test_a_cancelled_write_does_not_return_while_its_statement_runs(
        self,
        journal_store: EventJournalStore,
    ) -> None:
        """A cancelled write owns its transaction until the transaction ends.

        Returning early is what lets the caller's next act -- releasing the
        writer lock, or closing the connection -- happen behind a statement
        that is still running.
        """
        running = threading.Event()
        release = threading.Event()
        finished = threading.Event()

        def slow(transaction: Transaction) -> str:
            transaction.execute(_INSERT_MEMBERSHIP, ("agent@alice", ROOM, 1))
            running.set()
            release.wait(SETTLE_TIMEOUT_SECONDS)
            finished.set()
            return "landed"

        writing = asyncio.create_task(journal_store.backend.write(slow))
        await asyncio.to_thread(running.wait, SETTLE_TIMEOUT_SECONDS)
        writing.cancel()
        returned_early = await _finished_within_grace(writing)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await writing

        assert not returned_early, "the cancelled write returned while its statement was still running"
        assert finished.is_set()

    async def test_a_cancelled_read_does_not_return_while_its_statement_runs(
        self,
        journal_store: EventJournalStore,
    ) -> None:
        """A cancelled read owns its connection until its statement ends.

        On a pooled backend the connection goes back to the pool the moment
        this returns, so returning early hands a live connection to whoever
        reads next.
        """
        running = threading.Event()
        release = threading.Event()
        finished = threading.Event()

        def slow(transaction: Transaction) -> str:
            transaction.fetchall("SELECT 1 AS one")
            running.set()
            release.wait(SETTLE_TIMEOUT_SECONDS)
            finished.set()
            return "read"

        reading = asyncio.create_task(journal_store.backend.read(slow))
        await asyncio.to_thread(running.wait, SETTLE_TIMEOUT_SECONDS)
        reading.cancel()
        returned_early = await _finished_within_grace(reading)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await reading

        assert not returned_early, "the cancelled read returned while its statement was still running"
        assert finished.is_set()

    async def test_a_cancelled_write_keeps_the_next_write_out_of_its_transaction(
        self,
        journal_store: EventJournalStore,
    ) -> None:
        """The next write must not execute inside a cancelled write's open transaction.

        Two writes sharing one transaction corrupt each other in both
        directions, and both were observed: the second write committed the
        first one's statements along with its own, and the first write's
        ``rollback`` threw away a second write that had already reported
        success to its caller. On durable turn rows either one means a
        message answered twice or an answer that was never recorded.
        """
        first_running = threading.Event()
        release_first = threading.Event()
        second_started = threading.Event()

        def first(transaction: Transaction) -> str:
            transaction.execute(_INSERT_MEMBERSHIP, ("agent@alice", ROOM, 1))
            first_running.set()
            release_first.wait(SETTLE_TIMEOUT_SECONDS)
            msg = "the cancelled write fails"
            raise RuntimeError(msg)

        def second(transaction: Transaction) -> str:
            second_started.set()
            transaction.execute(_INSERT_MEMBERSHIP, ("agent@bob", OTHER_ROOM, 1))
            return "second landed"

        cancelled = asyncio.create_task(journal_store.backend.write(first))
        await asyncio.to_thread(first_running.wait, SETTLE_TIMEOUT_SECONDS)
        cancelled.cancel()
        following = asyncio.create_task(journal_store.backend.write(second))
        await _finished_within_grace(following)
        trespassed = second_started.is_set()
        release_first.set()
        with pytest.raises(asyncio.CancelledError):
            await cancelled

        assert not trespassed, "the next write ran inside the cancelled write's still-open transaction"
        assert await following == "second landed"
        assert await _membership_principals(journal_store) == ["agent@bob"], (
            "the failed write's rows survived, or the successful write's rows did not"
        )


class TestClosingAnswersEveryWriteItWillNotRun:
    """A write is run or refused, never abandoned -- however many are in flight.

    Both backends run their writes through the same queue, so this SQLite run
    covers the rule for both.
    """

    async def test_no_write_is_left_waiting_when_the_store_closes_under_load(
        self,
        tmp_path: Path,
    ) -> None:
        """Every write outstanding at a close is answered by that close.

        Closing is routine -- a bot closes its store on every config reload --
        so this is an ordinary edit landing while the journal is busy. The
        writer queue was bounded, and ``close()`` freed one slot per entry it
        drained: producers parked in ``put`` woke afterwards, enqueued onto a
        queue whose consumer had already been cancelled, and waited on a future
        nothing would ever settle. Producers past the bound were never woken at
        all, so re-checking the closed flag after the ``put`` would not have
        reached them either. Both outcomes are a reload the bot never returns
        from, holding a turn that Matrix has already been told was accepted.
        """
        backend = SqliteBackend.open(tmp_path / "closing.db", publish=ApprovalSignals().publish)
        running = threading.Event()
        release = threading.Event()

        def busy(transaction: Transaction) -> str:
            transaction.execute(_INSERT_MEMBERSHIP, ("agent@alice", ROOM, 1))
            _hold_the_connection(transaction, running, release)
            return "landed"

        def queued(transaction: Transaction) -> str:
            transaction.fetchall("SELECT 1 AS one")
            return "landed"

        held = asyncio.create_task(backend.write(busy))
        await asyncio.to_thread(running.wait, SETTLE_TIMEOUT_SECONDS)
        outstanding = [
            asyncio.create_task(backend.write(queued)) for _ in range(_WRITES_OUTNUMBERING_THE_OLD_QUEUE_BOUND)
        ]
        # One pass of the loop, so every producer has reached the point where
        # it is either queued or parked before the close starts.
        await asyncio.sleep(0)

        closing = asyncio.create_task(backend.close())
        await _finished_within_grace(closing)
        release.set()
        await closing
        answered, abandoned = await asyncio.wait(outstanding, timeout=SETTLE_TIMEOUT_SECONDS)
        # Read eagerly rather than inside the assertion below, which stops at
        # the first answer it dislikes and would leave the rest reported as
        # exceptions nobody retrieved.
        refusals = [task.exception() for task in answered]
        await _release_writes_the_store_abandoned(backend, abandoned)

        assert not abandoned, f"{len(abandoned)} writes were left waiting on a store that had closed"
        assert await held == "landed"
        assert all(isinstance(refusal, RuntimeError) for refusal in refusals), (
            "a write the closed store never ran reported something other than a refusal"
        )

    @pytest.mark.parametrize("writer_started", [True, False], ids=["idle-writer", "unstarted-writer"])
    async def test_no_write_is_left_waiting_when_the_writer_is_cancelled_without_close(
        self,
        tmp_path: Path,
        writer_started: bool,
    ) -> None:
        """A writer cancelled outside ``close()`` refuses the write still in its queue.

        ``close()`` is not the only thing that cancels the writer task: a loop
        shutting down, as ``asyncio.run`` and pytest-asyncio do, cancels every
        task at once. Cancelled after a write is queued but before the writer
        takes it, the task used to end with the write still queued, and
        ``settled`` held its caller forever -- the loop's own shutdown then
        never finished. A writer that never ran its first step never enters its
        coroutine at all, so the refusal cannot live there.
        """
        backend = SqliteBackend.open(tmp_path / "cancelled-writer.db", publish=ApprovalSignals().publish)
        ran = threading.Event()

        def operation(_transaction: Transaction) -> str:
            ran.set()
            return "landed"

        if writer_started:
            await backend.write(lambda _transaction: None)
        writing = asyncio.create_task(backend.write(operation))
        # The write enqueues, and the writer has not resumed (or started) yet.
        await asyncio.sleep(0)
        writer = backend._writes._writer_task
        assert writer is not None
        writer.cancel()
        answered, abandoned = await asyncio.wait({writing}, timeout=SETTLE_TIMEOUT_SECONDS)
        refusals = [task.exception() for task in answered]
        await _release_writes_the_store_abandoned(backend, abandoned)
        await backend.close()

        assert not abandoned, "a write stayed queued behind a writer that had been cancelled"
        assert not ran.is_set()
        assert len(refusals) == 1
        assert isinstance(refusals[0], RuntimeError)
        assert str(refusals[0]) == "The event-journal writer stopped before running this write"


class TestQueuedWritesCommitTogether:
    """Writes queued behind a commit share the next one, each still atomic on its own."""

    async def test_a_failing_write_rolls_back_alone_in_a_shared_commit(
        self,
        journal_database: Callable[[], EventJournalStore],
        tmp_path: Path,
    ) -> None:
        """One commit covers the writes queued behind another; one that fails leaves the rest committed."""
        backend = cast("SqliteBackend | PostgresBackend", journal_database().backend)
        # The PostgreSQL backend imports an optional dependency; the cast has just these two variants.
        postgres = not isinstance(backend, SqliteBackend)
        await backend.write(lambda transaction: transaction.execute("CREATE TABLE probe (n INTEGER PRIMARY KEY)"))
        writes = backend._writes
        apply, path = writes.apply, tmp_path / "batch-wire"
        batches: list[int] = []

        def counted(operations: list[Operation[Any]]) -> list[WriteOutcome]:
            batches.append(len(operations))
            if len(operations) > 1 and postgres:
                with trace_protocol(backend._writer, path):
                    return apply(operations)
            return apply(operations)

        writes.apply = counted
        started, release = threading.Event(), threading.Event()

        def hold(_transaction: Transaction) -> None:
            started.set()
            release.wait()

        def insert(n: int) -> Operation[int]:
            def operation(transaction: Transaction) -> int:
                transaction.execute("INSERT INTO probe (n) VALUES (?)", (n,))
                if n == 2 and postgres:
                    from psycopg.errors import UniqueViolation  # noqa: PLC0415 - optional postgres extra

                    with suppress(UniqueViolation):
                        transaction.execute("INSERT INTO probe (n) VALUES (?)", (n,))
                elif n == 2:
                    message = "abandon this write"
                    raise RuntimeError(message)
                return n

            return operation

        try:
            holding = asyncio.create_task(backend.write(hold))
            assert await asyncio.to_thread(started.wait, SETTLE_TIMEOUT_SECONDS), "the held write never ran"
            queued = [asyncio.create_task(backend.write(insert(n))) for n in (1, 2, 3)]
            # Each write is queued once its task first runs.
            await asyncio.sleep(0)
        finally:
            release.set()
        await holding
        outcomes = await asyncio.gather(*queued, return_exceptions=True)
        rows = await backend.read(lambda transaction: transaction.fetchall("SELECT n FROM probe ORDER BY n"))

        assert outcomes[0] == 1
        assert outcomes[2] == 3
        assert [row["n"] for row in rows] == [1, 3]
        assert batches == [1, 3], "the writes queued behind the held one did not share one commit"
        if postgres:
            from psycopg.errors import InFailedSqlTransaction  # noqa: PLC0415 - optional postgres extra

            assert isinstance(outcomes[1], InFailedSqlTransaction)
            wire = path.read_bytes()
            assert wire.count(b'"SAVEPOINT journal_write"') == 3
            assert wire.count(b'"ROLLBACK TO SAVEPOINT journal_write"') == 1
            assert wire.count(b'"RELEASE SAVEPOINT journal_write"') == 4  # Includes the release that failed.
        else:
            assert isinstance(outcomes[1], RuntimeError)


async def test_postgres_single_write_uses_no_savepoint(tmp_path: Path, postgres_journal_url: str) -> None:
    """An SQL error rolls back the whole single-operation transaction and leaves the writer reusable."""
    from psycopg.errors import UniqueViolation  # noqa: PLC0415 - optional postgres extra

    from mindroom.event_journal.postgres_backend import PostgresBackend  # noqa: PLC0415

    store = EventJournalStore.open_postgres(postgres_journal_schema_url(postgres_journal_url))
    try:
        backend = store.backend
        assert isinstance(backend, PostgresBackend)
        await backend.write(lambda tx: tx.execute("CREATE TABLE probe (n INTEGER PRIMARY KEY)"))

        def insert(tx: Transaction) -> None:
            tx.execute("INSERT INTO probe VALUES (1)")

        def failing(tx: Transaction) -> None:
            insert(tx)
            insert(tx)

        failure = tmp_path / "failure-wire"
        with trace_protocol(backend._writer, failure), pytest.raises(UniqueViolation):
            await backend.write(failing)
        wire = failure.read_bytes()
        assert b'"ROLLBACK"' in wire
        assert b'"COMMIT"' not in wire
        assert b"SAVEPOINT" not in wire

        success = tmp_path / "success-wire"
        with trace_protocol(backend._writer, success):
            await backend.write(insert)
        wire = success.read_bytes()
        assert wire.count(b"ReadyForQuery") == 3  # BEGIN, INSERT, COMMIT.
        assert b"SAVEPOINT" not in wire
    finally:
        await store.close()


async def test_postgres_single_write_fails_if_callback_swallows_sql_error(postgres_journal_url: str) -> None:
    """An aborted transaction cannot return success or publish its signals, even if its callback returns normally."""
    from psycopg.errors import InFailedSqlTransaction, UniqueViolation  # noqa: PLC0415 - optional postgres extra

    from mindroom.event_journal.postgres_backend import PostgresBackend  # noqa: PLC0415

    published: list[object] = []
    backend = PostgresBackend.open(postgres_journal_schema_url(postgres_journal_url), publish=published.extend)
    try:
        await backend.write(lambda tx: tx.execute("CREATE TABLE probe (n INTEGER PRIMARY KEY)"))

        def insert(tx: Transaction) -> None:
            tx.execute("INSERT INTO probe VALUES (1)")
            tx.signal("inserted")

        def swallow_error(tx: Transaction) -> None:
            insert(tx)
            with suppress(UniqueViolation):
                tx.execute("INSERT INTO probe VALUES (1)")

        with pytest.raises(InFailedSqlTransaction, match="current transaction is aborted"):
            await backend.write(swallow_error)
        assert published == []
        assert await backend.read(lambda tx: tx.fetchall("SELECT n FROM probe")) == ()

        await backend.write(insert)
        assert published == ["inserted"]
    finally:
        await backend.close()


async def test_postgres_read_modes_are_in_every_begin(
    tmp_path: Path,
    postgres_journal_url: str,
) -> None:
    """A pooled reader sends the isolation and access modes in each BEGIN, not in a separate statement."""
    from psycopg.conninfo import conninfo_to_dict, make_conninfo  # noqa: PLC0415 - optional postgres extra
    from psycopg.errors import ReadOnlySqlTransaction  # noqa: PLC0415

    from mindroom.event_journal.postgres_backend import PostgresBackend  # noqa: PLC0415

    scoped = postgres_journal_schema_url(postgres_journal_url)
    options = conninfo_to_dict(scoped)["options"]
    dsn = make_conninfo(
        scoped,
        options=options + r" -c default_transaction_isolation=read\ committed -c default_transaction_read_only=off",
    )
    store = EventJournalStore.open_postgres(dsn)
    try:
        backend = store.backend
        assert isinstance(backend, PostgresBackend)
        path = tmp_path / "reader-wire"
        with trace_protocol(backend._pool[0], path):
            # The pooled reader rotates; trace two transactions on the same connection.
            for _ in range(len(backend._pool) + 1):
                with pytest.raises(ReadOnlySqlTransaction):
                    await backend.read(lambda tx: tx.execute("CREATE TABLE forbidden (n INTEGER)"))
        wire = path.read_bytes()
        assert wire.count(b'"BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY"') == 2
        assert b"SET TRANSACTION" not in wire
        assert wire.count(b"ReadyForQuery") == 6  # Two times (BEGIN, failed statement, ROLLBACK).
    finally:
        await store.close()


class TestTheJournalIsAtLeastAsDurableAsWhatCertifiesIt:
    """A committed row must survive every crash the checkpoint naming it survives.

    SQLite-only because the setting is. PostgreSQL commits durably by default
    and nothing here relaxes that, so its half of this rule is not configured
    but inherited.
    """

    async def test_the_writer_commits_reach_the_disk_and_the_readers_do_not_pay_for_it(
        self,
        tmp_path: Path,
    ) -> None:
        """The one connection that commits fsyncs; the ones that never commit do not.

        A Matrix sync checkpoint goes to disk through ``write_json_file_durable``,
        which fsyncs the record and the directory holding it. Under
        ``synchronous = NORMAL`` the WAL frames that checkpoint certifies do
        not, so a host reset can leave a fsynced token that resumes past events
        the journal no longer holds. Nothing asks for them again: the token
        says they were consumed, its store generation still matches, and a
        history debt is only recorded for a recovery gap the certifier can
        still see. The events are simply never answered.

        Readers are excluded rather than overlooked. Every statement that
        writes runs inside ``write``, on the writer connection, so a reader
        would pay an fsync it has nothing to flush.
        """
        backend = SqliteBackend.open(tmp_path / "durable.db", publish=ApprovalSignals().publish)
        try:
            writer = await backend.write(_synchronous_mode)
            reader = await backend.read(_synchronous_mode)
            wal = await backend.write(_journal_mode)
        finally:
            await backend.close()

        assert writer == _SQLITE_SYNCHRONOUS_FULL, "the journal writer does not fsync the commits it reports as landed"
        assert reader == _SQLITE_SYNCHRONOUS_NORMAL, "a reader is paying for durability it cannot use"
        assert wal == "wal", "the durability this pins is the durability of WAL mode"


class TestConnectionSecretsStayOutOfLogs:
    """A DSN carries a password, so it must not ride along in a repr."""

    async def test_the_postgres_backend_repr_omits_its_connection_string(self) -> None:
        """The Postgres backend repr omits its connection string."""
        pytest.importorskip("psycopg")
        from mindroom.event_journal.postgres_backend import PostgresBackend  # noqa: PLC0415 - keeps psycopg optional

        backend = PostgresBackend(database_url="postgresql://someone:hunter2@db.example:5432/journal")

        rendered = repr(backend)

        assert "hunter2" not in rendered
        assert "someone" not in rendered
        assert "db.example" not in rendered


def _plan_database(path: Path) -> sqlite3.Connection:
    """Return an empty SQLite journal schema to ask for query plans."""
    with sqlite_plan_database(path) as _:
        pass
    return sqlite3.connect(path)


class TestHotQueriesAreIndexCovered:
    """Every scan a running bot repeats must come from an index, ordering included."""

    # The shapes the code actually issues, ORDER BY included. An earlier
    # measurement of this dropped the trailing ORDER BY terms and reported all
    # of them clean; two were building a temporary b-tree on every pass. An
    # index that matches only the prefix of an ORDER BY cannot satisfy it, on
    # either backend.
    _QUERIES: ClassVar[dict[str, str]] = {
        "replay guard thread scan": (
            "SELECT * FROM journal_events WHERE principal_id=? AND room_id=? AND thread_id=? "
            "AND state='pending' AND origin_server_ts>? AND event_id<>?"
        ),
        "projection page": (
            "SELECT * FROM visible_messages WHERE principal_id=? AND room_id=? AND thread_id=? "
            "ORDER BY created_ts DESC, logical_event_id DESC LIMIT 50"
        ),
        "projection page after a cursor": (
            "SELECT * FROM visible_messages WHERE principal_id=? AND room_id=? AND thread_id=?"  # noqa: S608 - the production clause, not input
            f"{_CONVERSATION_CURSOR_CLAUSE} ORDER BY created_ts DESC, logical_event_id DESC LIMIT 50"
        ),
        "room page after a cursor": (
            "SELECT * FROM visible_messages WHERE principal_id=? AND room_id=?"  # noqa: S608 - the production clause, not input
            f"{_ROOM_CURSOR_CLAUSE}{_ROOM_UNTIL_CLAUSE} ORDER BY created_ts, logical_event_id LIMIT 50"
        ),
        "room activity window": reads._ROOM_ACTIVITY_ROWS_SQL,
        "room activity thread tail": reads._ROOM_ACTIVITY_TAIL_SQL,
        "room's newest message": (
            "SELECT created_ts, logical_event_id FROM visible_messages WHERE principal_id=? AND room_id=? "
            "ORDER BY created_ts DESC, logical_event_id DESC LIMIT 1"
        ),
        "projection page content": (
            "SELECT * FROM visible_messages WHERE principal_id=? AND room_id=? AND logical_event_id IN (?, ?, ?)"
        ),
        "revision point lookup": (
            "SELECT * FROM visible_messages WHERE principal_id=? AND room_id=? AND revision_event_id=?"
        ),
        "refresh-owing scan": (
            "SELECT * FROM visible_messages WHERE principal_id=? AND room_id=? AND thread_id=? "
            "AND refresh_token IS NOT NULL"
        ),
        "outbox recovery scan": (
            "SELECT * FROM matrix_delivery_outbox WHERE principal_id=? AND event_type=? "
            "AND acknowledged_event_id IS NULL AND retired=0 "
            "ORDER BY created_at_ns, delivery_id, stage LIMIT 50"
        ),
        "approval card scan": (
            "SELECT * FROM matrix_delivery_outbox AS initial "
            "JOIN approval_cards AS cards ON cards.principal_id=initial.principal_id "
            "AND cards.delivery_id=initial.delivery_id "
            "WHERE initial.principal_id=? AND initial.room_id=? AND initial.stage='initial' "
            "AND cards.kind='request' AND cards.retired=0 "
            "ORDER BY initial.created_at_ns, initial.delivery_id LIMIT 50"
        ),
        "approval card point lookup": (
            "SELECT * FROM approval_card_events AS events "
            "JOIN approval_cards AS cards ON cards.principal_id=events.principal_id "
            "AND cards.delivery_id=events.delivery_id "
            "WHERE events.principal_id=? AND events.card_event_id=? AND cards.room_id=?"
        ),
        "approval call's request card": (
            "SELECT * FROM approval_cards WHERE owner_id=? AND generation=? AND tool_call_id=? "
            "AND kind='request' AND retired=0"
        ),
        "approval card event of a delivery": (
            "SELECT MIN(card_event_id) FROM approval_card_events WHERE principal_id=? AND delivery_id=?"
        ),
        "timed grant scope candidates": ("SELECT * FROM approval_card_scopes WHERE principal_id=? AND scope_key=?"),
        "continuation owner page": (
            "SELECT * FROM approval_continuations WHERE approval_id > ? ORDER BY approval_id LIMIT 50"
        ),
    }

    async def test_pending_schedule_reads_by_principal_and_room(self, tmp_path: Path) -> None:
        """The overlap probe seeks pending candidates and their exact ownership, without scans or sorts."""
        with sqlite_plan_database(tmp_path / "overlap-plan.db") as db:
            recorder = PlanRecorder(db)
            plans = recorder.record(
                partial(
                    journal.has_pending_scheduled_task,
                    room_id=ROOM,
                    task_id="daily",
                    principal_ids=("p1", "p2"),
                    owner_sender=BOB,
                ),
            )
            witnesses = recorder.record(
                partial(
                    journal._scheduled_reply_witnesses,
                    room_id=ROOM,
                    principal_ids=("p1", "p2"),
                    event_ids=("$one", "$two"),
                ),
            )
        assert len(plans) == 1
        assert any(
            f"journal_events_pending_{index} (principal_id=? AND room_id=?)" in plans[0] for index in ("room", "thread")
        )
        assert len(witnesses) == 1
        assert "reply_span_sources_event_lookup (principal_id=? AND event_id=?)" in witnesses[0]
        assert "SEARCH span " in witnesses[0]
        assert "SEARCH reply " in witnesses[0]
        assert "SEARCH holder " in witnesses[0]
        for plan in (*plans, *witnesses):
            assert "SCAN " not in plan
            assert "TEMP B-TREE" not in plan

    async def test_no_hot_query_falls_back_to_a_scan_or_a_temporary_sort(self, tmp_path: Path) -> None:
        """No hot query falls back to a table scan or a temporary sort."""
        database = _plan_database(tmp_path / "plans.db")

        offenders = {}
        for name, sql in self._QUERIES.items():
            params = tuple("x" for _ in range(sql.count("?")))
            plan = " | ".join(row[-1] for row in database.execute("EXPLAIN QUERY PLAN " + sql, params))
            if "TEMP B-TREE" in plan or "SCAN " in plan:
                offenders[name] = plan

        assert offenders == {}

    async def test_a_deep_page_seeks_its_cursor_instead_of_filtering_down_to_it(self, tmp_path: Path) -> None:
        """A deep page seeks its cursor rather than rescanning the conversation to reach it.

        Being on an index is not the same as being bounded by one, and the test
        above cannot tell the two apart: it rejects `SCAN` and `TEMP B-TREE`,
        and a cursor the backend cannot position on is neither. Spelled as the
        disjunction `created_ts < ? OR (created_ts = ? AND logical_event_id <
        ?)`, the cursor is a filter, so every page re-enters the conversation at
        its tip and walks forward through everything newer than it. The plan
        still says SEARCH, the index is still covering, and a full walk is
        quadratic.

        That walk is what an export runs, and its ceiling is 1,000,000
        messages. Measured on this schema at 500 messages a page: 0.75 s
        against 0.037 s at 100,000 messages and 77.1 s against 0.38 s at
        1,000,000, the disjunction growing 102.9x for the last 10x of messages
        where the row value grows 10.1x.

        So the plan has to name the cursor column. Under the disjunction the
        index is entered on the three equality columns alone and `created_ts`
        appears nowhere in it, which is what makes this assertion fail the
        moment the spelling drifts back.
        """
        database = _plan_database(tmp_path / "cursor-plan.db")
        sql = self._QUERIES["projection page after a cursor"]

        plan = " | ".join(
            row[-1] for row in database.execute("EXPLAIN QUERY PLAN " + sql, tuple("x" for _ in range(sql.count("?"))))
        )

        assert "created_ts" in plan, plan

    async def test_a_pending_page_reads_only_the_holds_on_its_own_rows(self, tmp_path: Path) -> None:
        """The worker's pending page looks up the continuations holding its rows, not every held source there is.

        SQLite cannot flatten a join on the right of a LEFT JOIN, so held
        sources joined that way are built for every principal, with an automatic
        index over them, on each page that has a pending row.
        """
        with closing(_plan_database(tmp_path / "pending-plan.db")) as database:
            recorder = PlanRecorder(database)
            for room_id in (None, ROOM):
                for after_receipt_order in (None, 1):
                    journal.pending(
                        cast("Transaction", recorder),
                        "principal",
                        limit=50,
                        room_id=room_id,
                        after_receipt_order=after_receipt_order,
                    )

        assert len(recorder.plans) == 4
        for plan in recorder.plans:
            assert (
                "held_source USING INDEX reply_span_sources_event_lookup (principal_id=? AND event_id=? AND role=?)"
                in plan
            ), plan
            assert not any(step in plan for step in ("SCAN ", "TEMP B-TREE", "AUTOMATIC", "MATERIALIZE")), plan

    async def test_newest_reply_id_for_sources_uses_covering_lookup_index_without_stat1(self, tmp_path: Path) -> None:
        """Without sqlite_stat1, newest_reply_id_for_sources uses the covering lookup index and drops the old index."""
        db_path = tmp_path / "reply-sources-plan.db"
        with closing(sqlite3.connect(db_path)) as raw:
            for statement in schema_statements(SQLITE_DIALECT):
                if "reply_span_sources_event_lookup" not in statement:
                    raw.execute(statement)
            raw.execute("CREATE INDEX reply_span_sources_event ON reply_span_sources (principal_id, event_id)")
            raw.commit()

        spans = (
            ("reply-old", "span-old", "$shared", "pending", 1_000),
            ("reply-other", "span-other", "$other", "logical", 1_001),
            ("reply-new", "span-new", "$shared", "logical", 1_002),
        )
        backend = SqliteBackend.open(db_path, publish=ApprovalSignals().publish)
        try:
            await backend.write(
                lambda tx: [
                    (
                        tx.execute(
                            "INSERT INTO reply_messages (principal_id, reply_id, entity_name, room_id, "
                            "membership_epoch, state, last_span_id, presentation_json, confirmed_seq, revision, "
                            "placeholder_only, reply_sequence, created_at_ns, updated_at_ns) "
                            "VALUES ('principal', ?, 'agent', ?, 1, 'completed', ?, '{}', 1, 1, FALSE, 1, ?, ?)",
                            (rid, ROOM, sid, ts, ts),
                        ),
                        tx.execute(
                            "INSERT INTO reply_spans (principal_id, span_id, reply_id, kind, delivery_id, "
                            "bot_generation, base_sequence, claimed_at_ns) "
                            "VALUES ('principal', ?, ?, 'turn', ?, 'gen', 0, ?)",
                            (sid, rid, src, ts),
                        ),
                        tx.execute(
                            "INSERT INTO reply_span_sources (principal_id, span_id, event_id, role, ordinal) "
                            "VALUES ('principal', ?, ?, ?, 0)",
                            (sid, src, role),
                        ),
                    )
                    for rid, sid, src, role, ts in spans
                ],
            )
            assert (
                await backend.read(
                    lambda tx: reply_spans.newest_reply_id_for_sources(tx, "principal", ("$missing", "$shared")),
                )
                == "reply-new"
            )
            assert (
                await backend.read(lambda tx: reply_spans.newest_reply_id_for_sources(tx, "principal", ("$missing",)))
                is None
            )
        finally:
            await backend.close()

        with closing(sqlite3.connect(db_path)) as database:
            assert database.execute("SELECT 1 FROM sqlite_master WHERE name = 'sqlite_stat1'").fetchone() is None
            indexes = {row[0] for row in database.execute("SELECT name FROM sqlite_master WHERE type = 'index'")}
            assert "reply_span_sources_event_lookup" in indexes
            assert "reply_span_sources_event" not in indexes
            recorder = PlanRecorder(database)
            for event_ids in (("$shared",), ("$missing", "$shared")):
                reply_spans.newest_reply_id_for_sources(cast("Transaction", recorder), "principal", event_ids)

        assert len(recorder.plans) == 2
        for plan in recorder.plans:
            assert (
                "SEARCH source USING COVERING INDEX reply_span_sources_event_lookup "
                "(principal_id=? AND event_id=? AND role=?)" in plan
            ), plan
            assert "SCAN " not in plan, plan

    @pytest.mark.skipif(sqlite3.sqlite_version_info < (3, 43), reason="octet_length arrived in SQLite 3.43")
    async def test_a_page_is_sized_without_loading_its_content(self, tmp_path: Path) -> None:
        """Sizing a page reads each row's byte length from its record header.

        ``length`` counts the characters of a text value, so SQLite loads every
        value in the window to size it, which is the cost sizing exists to
        avoid. ``octet_length`` marks its column read as length-only.
        """
        database = _plan_database(tmp_path / "size-plan.db")
        sql = (
            f"SELECT {reads._PAGE_SIZE_COLUMNS} FROM visible_messages "  # noqa: S608 - the production columns, not input
            "WHERE principal_id=? AND room_id=? AND thread_id=? "
            "ORDER BY created_ts DESC, logical_event_id DESC LIMIT 50"
        )

        column_reads = {row[6] for row in database.execute("EXPLAIN " + sql, ("x", "x", "x")) if row[1] == "Column"}

        assert _SQLITE_BYTE_LENGTH_ONLY_COLUMN_READ in column_reads, column_reads

    async def test_fingerprinting_does_not_build_named_rows_for_every_reply(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A fingerprint already needs all the triples; don't hold a second set of row wrappers too."""
        named_rows = 0
        row_factory = sqlite3.Row

        def count_rows(cursor: sqlite3.Cursor, values: tuple[object, ...]) -> sqlite3.Row:
            nonlocal named_rows
            named_rows += 1
            return row_factory(cursor, values)

        monkeypatch.setattr(sqlite3, "Row", count_rows)
        store = EventJournalStore.open_sqlite(tmp_path / "fingerprint.db")
        try:
            principal = store.principal("agent@alice")
            replies = tuple(projection(f"$reply{i}", thread_id="$root") for i in range(50))
            assert await principal.install_hydrated_conversation(
                room_id=ROOM,
                thread_id="$root",
                events=(projection("$root"), *replies),
                complete=True,
                expected_membership_epoch=0,
            )
            named_rows = 0
            result = await principal.thread_fingerprint(room_id=ROOM, thread_id="$root")
            assert result is not None
            assert result[1] == {("$root", "$root", None), *((r.event_id, r.event_id, None) for r in replies)}
            assert named_rows <= 1  # Only the hydration marker.
        finally:
            await store.close()

    async def test_a_thread_fingerprint_seeks_the_thread_instead_of_walking_the_room(self, tmp_path: Path) -> None:
        """Each read of a thread's fingerprint is entered on the thread or the root's ID, never on the room alone.

        A plan entered on the primary key's room prefix and filtered down to the thread, which ordering the rows by
        `logical_event_id` makes SQLite choose, still says SEARCH, so the scan and temporary sort test passes while
        every export pass reads the whole room once per thread. The thread's rows also come from an index alone: a
        table row of a long message spills into overflow pages, which SQLite walks to reach `refresh_token`.
        """
        # A standing hydration marker, so the thread's rows are read too.
        marker = {
            "hydrated_epoch": 1,
            "current_epoch": 1,
            "walk_version": reads._THREAD_WALK_VERSION,
            "recovery_state": None,
            "complete": 1,
            "attempted_policy_rank": 1,
        }
        with closing(_plan_database(tmp_path / "fingerprint-plan.db")) as database:
            recorder = PlanRecorder(database, fetchone_result=marker)
            reads.thread_fingerprint(cast("Transaction", recorder), "principal", room_id=ROOM, thread_id="$t")
        steps = [step for plan in recorder.plans for step in plan.split(" | ")]

        visible = [step for step in steps if "visible_messages" in step]
        assert any("thread_id=?" in step for step in visible), steps
        assert any("logical_event_id=?" in step for step in visible), steps
        assert all("thread_id=?" in step or "logical_event_id=?" in step for step in visible), steps
        assert any("COVERING INDEX" in step and "thread_id=?" in step for step in visible), steps
        assert not any(marker in step for step in steps for marker in ("SCAN ", "TEMP B-TREE")), steps

    async def test_per_event_lookups_seek_their_own_column_instead_of_walking_the_room(self, tmp_path: Path) -> None:
        """Each lookup the journal writer runs per event is entered on the column it matches, not the room prefix.

        Entered on the room or principal prefix alone, the plan still says SEARCH while every call reads each row of
        the room, payload included.
        """
        with closing(_plan_database(tmp_path / "lookup-plan.db")) as database:
            plan_recorder = PlanRecorder(database)
            recorder = cast("Transaction", plan_recorder)
            principal = "agent@@agent:example.org"
            outbox.event_belongs_to_membership(
                recorder,
                principal,
                room_id=ROOM,
                event_id="$echo",
                membership_epoch=1,
                sender="@agent:example.org",
                transaction_id="txn",
            )
            outbox.has_attempted_unacknowledged_prompt_delivery(recorder, principal, room_id=ROOM, membership_epoch=1)
            reply_messages.event_ids_of_spans(recorder, principal, ROOM, ("span-1", "span-2"))
            reply_messages.waiting_to_replay(recorder, principal, ("$a", "$b"))
        steps = plan_recorder.plans

        columns = ("acknowledged_event_id=?", "transaction_id=?", "membership_epoch=?", "current_span_id=?", "state=?")
        assert len(steps) == len(columns), steps
        for column, plan in zip(columns, steps, strict=True):
            assert column in plan, plan
            if column == "membership_epoch=?":
                assert "question_event_id=?" in plan, plan
                assert "SCAN " not in plan, plan

    @pytest.mark.parametrize("target", ["$prompt", None], ids=["reaction", "text"])
    async def test_scoped_prompt_delivery_seeks_the_membership_and_exact_events(
        self,
        tmp_path: Path,
        target: str | None,
    ) -> None:
        """Both the edited prompt and its visible target are looked up by event ID, not a room scan."""
        with closing(_plan_database(tmp_path / "prompt-delivery-plan.db")) as database:
            recorder = PlanRecorder(database)
            outbox.has_attempted_unacknowledged_prompt_delivery(
                cast("Transaction", recorder),
                "principal",
                room_id=ROOM,
                membership_epoch=1,
                target_event_id=target,
                thread_id="$thread",
                oldest_question_event_id="$prompt" if target is None else None,
            )
        [plan] = recorder.plans
        assert "membership_epoch=?" in plan, plan
        assert "question_event_id=?" in plan, plan
        assert "logical_event_id=?" in plan, plan
        assert "SCAN " not in plan, plan

    async def test_room_activity_titles_load_by_primary_key(self, tmp_path: Path) -> None:
        """Roots and summary notices are loaded by their IDs, not by walking the room's index to find them."""
        database = _plan_database(tmp_path / "summary-plan.db")
        sql = reads._rows_by_id_sql(3)

        plan = " | ".join(row[-1] for row in database.execute("EXPLAIN QUERY PLAN " + sql, ("x",) * sql.count("?")))

        assert "logical_event_id=?" in plan, plan

    async def test_a_redaction_seeks_the_held_edit_it_names(self, tmp_path: Path) -> None:
        """A redaction finds the held edit it blanks by ID instead of walking every held edit in the room.

        Any room member can leave edits waiting on targets that never arrive,
        and every later redaction in that room runs this update on the journal
        writer every bot shares. Entered on the primary key's room prefix alone,
        the plan still says SEARCH, so it has to name `edit_event_id`.
        """
        database = _plan_database(tmp_path / "redaction-plan.db")
        sql = "UPDATE unresolved_edits SET content_json = '{}' WHERE principal_id=? AND room_id=? AND edit_event_id=?"

        plan = " | ".join(row[-1] for row in database.execute("EXPLAIN QUERY PLAN " + sql, ("x", "x", "x")))

        assert "edit_event_id=?" in plan, plan

    async def test_a_redaction_deletes_its_questions_through_their_revision(self, tmp_path: Path) -> None:
        """A redaction finds the questions of the revision it deletes by that revision, not by every question held."""
        database = _plan_database(tmp_path / "question-plan.db")
        sql = "DELETE FROM interactive_questions WHERE principal_id=? AND room_id=? AND revision_event_id=?"

        plan = " | ".join(row[-1] for row in database.execute("EXPLAIN QUERY PLAN " + sql, ("x", "x", "x")))

        assert "interactive_questions_revision" in plan, plan

    async def test_every_ordered_index_column_carries_the_byte_order_pin_on_postgres(self) -> None:
        """Every ordered index column carries the byte-order pin on PostgreSQL.

        A query-plan test can only measure the backend it runs on, and SQLite's
        default text collation is already byte order -- so an index whose pin
        failed to render looks perfect there and is silently unusable for
        ordering on PostgreSQL, which declines it and sorts instead. This checks
        the rendered DDL rather than a plan, because that is the part that
        differs.
        """
        rendered = [" ".join(s.split()) for s in schema_statements(POSTGRES_DIALECT)]
        indexes = [s for s in rendered if "CREATE INDEX" in s]

        assert not [s for s in rendered if "/*bytes*/" in s], "byte-order marker left unexpanded"
        # A card's events are only ever looked up by their delivery, in the default collation those equality queries
        # use; a pin there would make PostgreSQL decline the index for them. `final_delivery_id` is looked up by
        # equality only, so it is not one of them either.
        ordered_text_indexes = [
            s
            for s in indexes
            if (re.search(r"\bdelivery_id\b", s) or "approval_continuations_owner_scan" in s)
            and "approval_card_events_delivery" not in s
        ]
        assert ordered_text_indexes, "expected indexes over the unpinned text columns"
        for statement in ordered_text_indexes:
            assert 'COLLATE "C"' in statement, statement
        [card_events] = [s for s in indexes if "approval_card_events_delivery" in s]
        assert 'COLLATE "C"' not in card_events, card_events


async def test_one_runtime_holds_a_journal_at_a_time(journal_database: Callable[[], EventJournalStore]) -> None:
    """A second runtime on the same database is refused until the first one's store closes."""
    first = journal_database()
    second = journal_database()
    assert await first.hold_exclusively("journal-identity")
    assert await first.hold_exclusively("journal-identity")
    assert await first.still_usable()
    assert not await second.hold_exclusively("journal-identity")
    assert not await second.still_usable()

    await first.close()

    assert await second.hold_exclusively("journal-identity")
    assert await second.still_usable()


async def test_a_postgres_journal_hold_lets_the_server_drop_a_vanished_holder(postgres_journal_url: str) -> None:
    """The lock's session keeps short TCP keepalives, so a runtime lost without closing it frees the journal soon."""
    from mindroom.event_journal.postgres_backend import PostgresBackend  # noqa: PLC0415 - keeps psycopg optional

    store = EventJournalStore.open_postgres(postgres_journal_schema_url(postgres_journal_url))
    try:
        assert await store.hold_exclusively("keepalive-identity")
        backend = store.backend
        assert isinstance(backend, PostgresBackend)
        session = backend._hold
        assert session is not None
        shown = {}
        for setting in ("tcp_keepalives_idle", "tcp_keepalives_interval", "tcp_keepalives_count"):
            row = session.execute(f"SHOW {setting}").fetchone()
            assert row is not None
            shown[setting] = row[0]
        assert shown == {"tcp_keepalives_idle": "30", "tcp_keepalives_interval": "10", "tcp_keepalives_count": "3"}
    finally:
        await store.close()


async def test_every_postgres_journal_connection_detects_a_silent_drop(postgres_journal_url: str) -> None:
    """Each connection keeps client keepalives, so one cut off without a reset fails within a minute and stops the runtime."""
    from mindroom.event_journal.postgres_backend import PostgresBackend  # noqa: PLC0415 - keeps psycopg optional

    store = EventJournalStore.open_postgres(postgres_journal_schema_url(postgres_journal_url))
    try:
        assert await store.hold_exclusively("keepalive-identity")
        backend = store.backend
        assert isinstance(backend, PostgresBackend)
        assert backend._hold is not None
        for connection in (backend._hold, backend._writer, *backend._pool):
            parameters = connection.info.get_parameters()
            assert {key: parameters.get(key) for key in ("keepalives_idle", "tcp_user_timeout")} == {
                "keepalives_idle": "30",
                "tcp_user_timeout": "60000",
            }
    finally:
        await store.close()


def _lose_the_writer(backend: PostgresBackend, principal: PrincipalStore) -> tuple[list[int], Awaitable[object]]:
    return [backend._writer.info.backend_pid], admit(principal, "$after")


def _lose_the_readers(backend: PostgresBackend, principal: PrincipalStore) -> tuple[list[int], Awaitable[object]]:
    return [connection.info.backend_pid for connection in backend._pool], principal.is_pending("$before")


@pytest.mark.parametrize("lose", [_lose_the_writer, _lose_the_readers])
async def test_a_postgres_journal_that_lost_a_connection_is_no_longer_usable(
    postgres_journal_url: str,
    lose: Callable[[PostgresBackend, PrincipalStore], tuple[list[int], Awaitable[object]]],
) -> None:
    """Journal connections never reconnect, so losing one stops the runtime as losing the lock's session does."""
    import psycopg  # noqa: PLC0415 - psycopg ships in the optional postgres extra

    from mindroom.event_journal.postgres_backend import PostgresBackend  # noqa: PLC0415 - keeps psycopg optional

    database_url = postgres_journal_schema_url(postgres_journal_url)
    store = EventJournalStore.open_postgres(database_url)
    try:
        assert await store.hold_exclusively("connection-identity")
        principal = store.principal(ALICE)
        assert await admit(principal, "$before") is AdmissionResult.ADMITTED
        backend = store.backend
        assert isinstance(backend, PostgresBackend)
        backend_pids, use = lose(backend, principal)
        with psycopg.connect(database_url, autocommit=True) as admin:
            for backend_pid in backend_pids:
                admin.execute("SELECT pg_terminate_backend(%s)", (backend_pid,))

        with pytest.raises(psycopg.OperationalError):
            await use

        assert backend._hold is not None
        assert backend._hold.execute("SELECT 1").fetchone() == (1,)
        assert not await store.still_usable()
    finally:
        await store.close()


_CLAIM_ROOM = "!claims:localhost"


@pytest.mark.asyncio
async def test_claim_room_event_first_writer_wins(journal_store: EventJournalStore) -> None:
    """The first owner saved for a room event and purpose stays; other purposes and rooms have their own claims."""
    assert await journal_store.claim_room_event(_CLAIM_ROOM, "$e1", "member_joined", "alpha") == "alpha"
    assert await journal_store.claim_room_event(_CLAIM_ROOM, "$e1", "member_joined", "beta") == "alpha"
    assert await journal_store.claim_room_event(_CLAIM_ROOM, "$e1", "member_left", "beta") == "beta"
    assert await journal_store.claim_room_event("!other:localhost", "$e1", "member_joined", "gamma") == "gamma"
    assert await journal_store.room_event_owner(_CLAIM_ROOM, "$e1", "member_joined") == "alpha"
    assert await journal_store.room_event_owner(_CLAIM_ROOM, "$e2", "member_joined") is None


@pytest.mark.asyncio
async def test_claim_room_event_same_owner_retry(journal_store: EventJournalStore) -> None:
    """The owner that holds a claim gets itself back on every retry."""
    for _ in range(2):
        assert await journal_store.claim_room_event(_CLAIM_ROOM, "$e1", "member_joined", "alpha") == "alpha"


@pytest.mark.asyncio
async def test_transient_claims_expire_but_commands_are_kept(journal_store: EventJournalStore) -> None:
    """Housekeeping removes seven-day-old transient claims but does not change historical routing."""
    week_ns = 7 * 24 * 60 * 60 * 10**9
    now_ns = time.time_ns()
    claims = (
        ("$old", "member_joined", week_ns + 10**9),
        ("$recent", "member_joined", week_ns - 60 * 10**9),
        ("$command", room_claims.COMMAND_CLAIM_PURPOSE, week_ns + 10**9),
    )
    for event_id, purpose, age_ns in claims:
        await journal_store.backend.write(
            lambda transaction, event_id=event_id, purpose=purpose, age_ns=age_ns: room_claims.claim(
                transaction,
                _CLAIM_ROOM,
                event_id,
                purpose,
                "alpha",
                now_ns=now_ns - age_ns,
            ),
        )
    assert await journal_store.claim_room_event(_CLAIM_ROOM, "$old", "member_joined", "beta") == "beta"
    assert await journal_store.claim_room_event(_CLAIM_ROOM, "$recent", "member_joined", "beta") == "alpha"
    event_ids = ("$old", "$recent", "$command")
    assert await journal_store.command_events_among(_CLAIM_ROOM, event_ids) == {"$command"}
    assert not await journal_store.command_events_among("!other:localhost", event_ids)


@pytest.mark.parametrize("stale_write", ["install", "drop"])
async def test_a_point_refetch_from_before_the_owner_account_left_leaves_the_rehydrated_row(
    journal_store: EventJournalStore,
    stale_write: str,
) -> None:
    """A refetch asked for under one membership neither fills nor drops the row the next membership projected.

    The owner account keeps one membership epoch, and a walk after the rejoin projects the same message again, with
    the same revision and refresh token, so only the projection generation the request carries tells the two apart.
    """
    owner = journal_store.principal(journal_principal_id("router", "@mindroom_router:example.org"))
    long_text = {"io.mindroom.long_text": {"version": 2, "encoding": "matrix_event_content_json"}}
    preview = projection("$long", content=text("preview") | long_text | {"url": "mxc://example.org/body"})

    async def hydrate() -> RefreshRequest:
        assert await owner.install_hydrated_conversation(
            room_id=ROOM,
            thread_id=None,
            events=(preview,),
            complete=True,
            expected_membership_epoch=await owner.membership_epoch(ROOM),
        )
        (request,) = await refreshes(owner)
        return request

    await admit_room_membership(owner, ROOM, "join")
    stale = await hydrate()
    await admit_room_membership(owner, ROOM, "leave", source=DepartureSource.LOCAL)
    await admit_room_membership(owner, ROOM, "join")
    current = await hydrate()
    assert (current.revision_event_id, current.refresh_token, current.membership_epoch) == (
        stale.revision_event_id,
        stale.refresh_token,
        stale.membership_epoch,
    )

    refetched = {"revision_event_id": "$long", "revision_ts": 1_000, "revision_sender": ALICE}
    if stale_write == "install":
        assert await owner.install_refetched_revision(stale, **refetched, content=text("the membership before")) is None
    else:
        assert not await owner.drop_refetched_message(stale)

    assert await refreshes(owner) == (current,)
    assert await owner.install_refetched_revision(current, **refetched, content=text("this membership"))
    assert await bodies(owner) == ["this membership"]
